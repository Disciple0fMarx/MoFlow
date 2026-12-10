"""Efficient agent-centric crop fetching aligned with LOSO trajectory windows.

This module bridges the flat trajectory window index (``SDDGlobalDataset`` /
``SDDWindowIndex`` in ``data/dataloader_sdd_global.py``) and the agent-centric
crop machinery (``data/agent_crop_sdd.py``).

Why a dedicated fetcher instead of ``SDDAgentCropDataset``?
------------------------------------------------------------
``SDDAgentCropDataset`` re-derives its own sliding windows and decodes *each*
window with its own sequential-video seek.  For training over tens of
thousands of windows this is prohibitively I/O-bound.  Here we instead:

* reuse the *exact* ``SDDWindowIndex`` rows (scene / video / track / anchor),
  so crop windows are perfectly aligned with the trajectory windows that feed
  the CFM pipeline (strict trajectory/video coordinate synchronization);
* decode each video with a *single* forward pass (cheap ``grab()`` stepping +
  ``retrieve()`` only on the frames a window actually needs), caching decoded
  frames per ``(scene, video_id, frame_id)`` key.

The fetched tensor for a window is ``[T_obs, C, crop_size, crop_size]`` uint8,
identical to what ``SDDAgentCropDataset`` returns, so ``CropExtractor`` /
``AgentVideoEncoder`` expectations are preserved.  The crop bbox is taken from
the track's own annotations (centered on the SDD box that the trajectory branch
already consumes).

Every trajectory window is guaranteed a real, non-black crop:

* ``lost`` frames keep a crop centered on the *same* annotation box the
  trajectory branch uses (``drop_lost`` is opt-in strict mode);
* an isolated undecodable frame falls back to the nearest decoded frame;
* a group whose raw video is missing falls back to the directory's
  ``reference.jpg`` still image;
* a group with **no pixel source at all** (no video AND no still image) raises
  instead of silently black-filling the catalog.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from video_encoder.sdd_adapter import (
    expand_sdd_root,
    find_video_path,
    reference_image_path,
)
from data.agent_crop_sdd import (
    AgentTrack,
    CropExtractor,
    DEFAULT_CROP_SIZE,
    DEFAULT_OBS_FRAMES,
    DEFAULT_PADDING,
    build_tracks,
    parse_annotations,
)

SDD_CROP_CACHE_FORMAT = "sdd_agent_crop_cache_v1"
SDD_CACHE_MANIFEST = "manifest.json"
SDD_CACHE_KEYS = "keys.npy"
SDD_CACHE_CROPS = "crops.dat"
SDD_CACHE_VALID = "valid.npy"
# Key excludes scene_idx because scene_idx depends on the scene list ordering
# (train split passes multiple scenes). video_idx/track_id/anchor_frame are
# stable for a given scene's window index.
SDD_KEY_FIELDS = ("video_idx", "track_id", "anchor_frame")


class SDDCropCacheError(RuntimeError):
    pass



def _ordinal_for_frames(
    track: AgentTrack, frame_ids: np.ndarray, drop_lost: bool = False
) -> np.ndarray | None:
    """Return the ordinal index into ``track.frames`` for each observed frame.

    Returns ``None`` only when a requested frame id is absent from the track
    (or, in strict ``drop_lost`` mode, flagged ``lost``).  By default ``lost``
    frames are kept: the crop is centered on the same annotation box the
    trajectory branch uses for that frame, keeping coordinates synchronized.
    """
    pos = np.searchsorted(track.frames, frame_ids)
    found = pos < track.frames.size
    found &= track.frames[np.clip(pos, 0, track.frames.size - 1)] == frame_ids
    safe = np.where(found, pos, 0)
    if drop_lost:
        found &= track.lost[safe] == 0
    if not bool(np.all(found)):
        return None
    return pos


def _window_key(rows, idx: int) -> tuple[int, int, int]:
    # scene is implicit (per-scene cache dir); scene_idx varies by split.
    return (
        int(rows["video_idx"][idx]),
        int(rows["track_id"][idx]),
        int(rows["anchor_frame"][idx]),
    )


def _make_key_array(rows) -> np.ndarray:
    keys = np.empty(len(rows), dtype=[(name, "<i8") for name in SDD_KEY_FIELDS])
    for i in range(len(rows)):
        key = _window_key(rows, i)
        for name, value in zip(SDD_KEY_FIELDS, key):
            keys[name][i] = int(value)
    return keys


def _load_key_index(keys_path: str | Path) -> dict[tuple[int, int, int, int], int]:
    arr = np.load(keys_path, allow_pickle=False)
    if arr.dtype.names != tuple(SDD_KEY_FIELDS):
        raise SDDCropCacheError(
            f"{keys_path}: expected fields {SDD_KEY_FIELDS}, got {arr.dtype.names}."
        )
    index: dict[tuple[int, int, int, int], int] = {}
    for i, row in enumerate(arr):
        key = tuple(int(row[name]) for name in SDD_KEY_FIELDS)
        if key in index:
            raise SDDCropCacheError(f"{keys_path}: duplicate cache key {key}.")
        index[key] = i
    return index


def _scene_cache_dir(cache_root: str | Path, scene: str) -> Path:
    return Path(cache_root) / str(scene)


def _scene_digest(scene: str, rows) -> str:
    payload = {
        "scene": str(scene),
        "n": int(len(rows)),
        "rows": [
            [int(rows["video_idx"][i]), int(rows["track_id"][i]), int(rows["anchor_frame"][i])]
            for i in range(len(rows))
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def load_sdd_scene_crop_cache(
    cache_root: str | Path,
    *,
    scene: str,
    crop_size: int,
    obs_frames: int,
    rows,
) -> tuple[np.memmap, np.memmap, dict[tuple[int, int, int], int], dict]:
    directory = _scene_cache_dir(cache_root, scene)
    manifest_path = directory / SDD_CACHE_MANIFEST
    if not manifest_path.is_file():
        raise SDDCropCacheError(f"Missing SDD crop cache manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != SDD_CROP_CACHE_FORMAT:
        raise SDDCropCacheError(
            f"{manifest_path}: unsupported format {manifest.get('format')!r} "
            f"(expected {SDD_CROP_CACHE_FORMAT!r})."
        )
    expected = {
        "scene": str(scene),
        "crop_size": int(crop_size),
        "obs_frames": int(obs_frames),
        "dtype": "uint8",
    }
    for k, v in expected.items():
        if manifest.get(k) != v:
            raise SDDCropCacheError(
                f"{manifest_path}: {k}={manifest.get(k)!r} does not match {v!r}."
            )
    n = int(manifest.get("num_samples", -1))
    if n != len(rows):
        raise SDDCropCacheError(
            f"{manifest_path}: num_samples={n} does not match current window index ({len(rows)})."
        )
    digest = _scene_digest(scene, rows)
    if manifest.get("window_index_sha256") != digest:
        raise SDDCropCacheError(
            f"{manifest_path}: window index digest mismatch for scene '{scene}'. "
            "Rebuild the SDD crop cache for the current dataset/index."
        )
    crops_path = directory / SDD_CACHE_CROPS
    valid_path = directory / SDD_CACHE_VALID
    keys_path = directory / SDD_CACHE_KEYS
    for pth in (crops_path, valid_path, keys_path):
        if not pth.is_file():
            raise SDDCropCacheError(f"Missing SDD crop cache file: {pth}")
    crops = np.memmap(crops_path, dtype=np.uint8, mode="r",
                      shape=(n, int(obs_frames), 3, int(crop_size), int(crop_size)))
    valid = np.memmap(valid_path, dtype=np.uint8, mode="r", shape=(n,))
    index = _load_key_index(keys_path)
    return crops, valid, index, manifest


class SDDAgentWindowDataset:
    """Agent crops for every window in an ``SDDWindowIndex``.

    Default mode eagerly decodes videos once per (scene, video) group (legacy).
    When ``cache_dir`` is provided, crops are memory-mapped from a persistent
    per-scene cache built by ``video_encoder.scripts.build_sdd_crop_cache``.
    ``__getitem__`` returns ``(crops [T_obs,C,S,S] uint8, valid bool)``.
    """

    def __init__(
        self,
        sdd_root: str | Path | None,
        windows,
        crop_size: int = DEFAULT_CROP_SIZE,
        obs_frames: int = DEFAULT_OBS_FRAMES,
        padding: int = DEFAULT_PADDING,
        drop_lost: bool = True,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.root = expand_sdd_root(sdd_root)
        self.windows = windows
        self.crop_size = int(crop_size)
        self.obs_frames = int(obs_frames)
        self.padding = int(padding)
        self.drop_lost = bool(drop_lost)
        self.cache_dir = str(Path(cache_dir).expanduser()) if cache_dir else None
        self.extractor = CropExtractor(
            crop_size=self.crop_size, padding=self.padding, pad_value=0
        )
        self._scene_caches: dict[str, tuple[np.memmap, np.memmap, dict]] | None = None

        if self.cache_dir:
            self._init_cache()
            self.crops = None
            self.valid = self._valid_view()
        else:
            self.crops, self.valid = self._build_all()

    # ------------------------------------------------------------------ #
    # Persistent memmap cache
    # ------------------------------------------------------------------ #
    def _init_cache(self) -> None:
        caches: dict[str, tuple[np.memmap, np.memmap, dict]] = {}
        rows = self.windows.rows
        # group indices by scene
        scene_to_indices: dict[str, list[int]] = {}
        for i in range(len(rows)):
            scene_to_indices.setdefault(self.windows.scene_id(i), []).append(i)
        for scene, idxs in scene_to_indices.items():
            scene_rows = rows[np.asarray(idxs, dtype=np.int64)]
            crops, valid, index, _manifest = load_sdd_scene_crop_cache(
                self.cache_dir, scene=scene, crop_size=self.crop_size,
                obs_frames=self.obs_frames, rows=scene_rows,
            )
            # map global row index -> local row index in scene cache
            local_by_global = {int(g): int(li) for li, g in enumerate(idxs)}
            caches[scene] = (crops, valid, index, local_by_global)
        self._scene_caches = caches
        print(f"[fm_sdd_agent] loaded SDD crop cache from {self.cache_dir} "
              f"({len(scene_to_indices)} scene(s), {len(rows)} windows)")

    def _valid_view(self) -> np.ndarray:
        if self._scene_caches is None:
            return np.zeros(len(self.windows), dtype=bool)
        out = np.zeros(len(self.windows), dtype=bool)
        rows = self.windows.rows
        for i in range(len(rows)):
            scene = self.windows.scene_id(i)
            crops, valid, index, local_by_global = self._scene_caches[scene]
            key = _window_key(rows, i)
            local = index.get(key)
            if local is None:
                raise SDDCropCacheError(
                    f"SDD crop cache missing key {key} for scene '{scene}'. "
                    f"Rebuild cache: python -m video_encoder.scripts.build_sdd_crop_cache "
                    f"--sdd-root <SDD_ROOT> --out {self.cache_dir} --overwrite"
                )
            out[i] = bool(valid[local])
        return out

    def _get_cached(self, idx: int) -> tuple[np.ndarray, bool]:
        assert self._scene_caches is not None
        rows = self.windows.rows
        scene = self.windows.scene_id(idx)
        crops, valid, index, _local_by_global = self._scene_caches[scene]
        key = _window_key(rows, idx)
        local = index.get(key)
        if local is None:
            raise SDDCropCacheError(
                f"SDD crop cache missing key {key} for scene '{scene}'. "
                f"Rebuild cache: python -m video_encoder.scripts.build_sdd_crop_cache "
                f"--sdd-root <SDD_ROOT> --out {self.cache_dir} --overwrite"
            )
        return crops[local], bool(valid[local])

    # ------------------------------------------------------------------ #
    # Build (legacy eager decode)
    # ------------------------------------------------------------------ #
    def _build_all(self) -> tuple[np.ndarray, np.ndarray]:
        N = len(self.windows)
        crops = np.zeros(
            (N, self.obs_frames, 3, self.crop_size, self.crop_size),
            dtype=np.uint8,
        )
        valid = np.zeros(N, dtype=bool)

        # Group window indices by (scene, video_id) for single-pass decoding.
        groups: dict[tuple[str, str], list[int]] = {}
        for i in range(N):
            groups.setdefault(
                (self.windows.scene_id(i), self.windows.video_id(i)), []
            ).append(i)

        unresolvable: list[tuple[str, str, str]] = []
        for (scene, video_id), idx_ls in groups.items():
            annotations = parse_annotations(self.root, scene, video_id)
            tracks = build_tracks(annotations)
            # Dynamic resolution across layouts/extensions; logs a WARNING with
            # the attempted absolute paths on failure. When no raw video exists,
            # fall back to the directory's still image (reference.jpg) so a
            # partial mirror cannot black-out a group.
            video_path = find_video_path(self.root, scene, video_id)
            still = (
                None
                if video_path is not None
                else reference_image_path(self.root, scene, video_id)
            )
            if video_path is None and still is None:
                unresolvable.append(
                    (scene, video_id, "no raw video and no reference still image")
                )
                continue

            # Collect the union of frames this group's windows need, decode each
            # exactly once per group with a single forward scan of the video.
            needed = set()
            for i in idx_ls:
                needed.update(self.windows.past_frame_ids(i).tolist())
            frames_cache: dict[int, np.ndarray] = {}
            self._decode_needed(video_path, still, sorted(needed), frames_cache)
            if not frames_cache:
                unresolvable.append(
                    (scene, video_id, "pixel source present but zero frames decoded")
                )
                continue

            for i in idx_ls:
                tid = int(self.windows.rows["track_id"][i])
                track = tracks.get(tid)
                if track is None:
                    unresolvable.append(
                        (
                            scene,
                            video_id,
                            f"track_id={tid} missing from parsed annotations",
                        )
                    )
                    continue
                past_fids = self.windows.past_frame_ids(i).astype(np.int32)
                if past_fids.size != self.obs_frames:
                    unresolvable.append(
                        (
                            scene,
                            video_id,
                            f"window {i} asks for {past_fids.size} frames, expected "
                            f"{self.obs_frames}",
                        )
                    )
                    continue
                ords = _ordinal_for_frames(
                    track, past_fids, drop_lost=self.drop_lost
                )
                if ords is None:
                    valid[i] = False  # strict drop_lost policy
                    continue

                stack = np.empty(
                    (self.obs_frames, 3, self.crop_size, self.crop_size),
                    dtype=np.uint8,
                )
                for t, (fid, pos) in enumerate(zip(past_fids.tolist(), ords.tolist())):
                    frame = frames_cache.get(fid)
                    if frame is None:
                        unresolvable.append(
                            (
                                scene,
                                video_id,
                                f"frame id {fid} undecodable and no nearest-frame "
                                "fallback available",
                            )
                        )
                        break
                    box = track.bbox[pos]
                    stack[t] = self.extractor.frame_crop(frame, box)
                else:
                    crops[i] = stack
                    valid[i] = True

        if unresolvable:
            details = "; ".join(
                f"{s}/{v} ({reason})" for s, v, reason in unresolvable
            )
            raise RuntimeError(
                f"Cannot extract agent-centric crops for {len(unresolvable)} "
                f"(scene/video) group(s): {details}. "
                f"Trajectory windows exist, but their (scene, video_id) has no "
                f"decodable pixel source under {self.root}. Verify every annotated "
                f"video directory ships a raw video (videos/…, video/…) or a "
                f"reference.jpg still image."
            )

        return crops, valid

    def _decode_needed(
        self,
        video_path: Path | None,
        still: Path | None,
        needed: Sequence[int],
        cache: dict[int, np.ndarray],
    ) -> None:
        """Fill ``cache`` with one frame array per id in ``needed`` (ascending)."""
        import logging
        import cv2

        if not needed:
            return
        if still is not None:
            img = cv2.imread(str(still))
            if img is None:
                logging.getLogger("agent_crop_window").warning(
                    "reference-image fallback failed to decode: %s", still
                )
                return
            frame = np.asarray(img)
            for target in needed:
                cache.setdefault(target, frame)
            return
        if video_path is None:
            return
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logging.getLogger("agent_crop_window").warning(
                "cv2.VideoCapture failed to open video at absolute path %s",
                str(Path(video_path).resolve()),
            )
            cap.release()
            return
        try:
            cursor = -1
            last_frame: np.ndarray | None = None
            for target in needed:
                # Forward-step the capture to ``target`` with cheap grab().
                while cursor < target:
                    ok = cap.grab()
                    cursor += 1
                    if not ok:
                        break
                if cursor == target:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        arr = np.asarray(frame)
                        cache[target] = arr
                        last_frame = arr
                        continue
                # Nearest-frame fallback: reuse the latest decoded frame so one
                # undecodable frame cannot black-out the whole window.
                if last_frame is not None:
                    cache[target] = last_frame
        finally:
            cap.release()

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, bool]:
        """Return ``(crops [T_obs, C, S, S] uint8, valid bool)`` for ``idx``."""
        if self._scene_caches is not None:
            return self._get_cached(idx)
        assert self.crops is not None
        return self.crops[idx], bool(self.valid[idx])


__all__ = [
    "SDDAgentWindowDataset",
    "SDDCropCacheError",
    "_ordinal_for_frames",
    "_window_key",
    "_make_key_array",
    "_scene_digest",
    "load_sdd_scene_crop_cache",
    "SDD_CROP_CACHE_FORMAT",
    "SDD_CACHE_MANIFEST",
    "SDD_CACHE_KEYS",
    "SDD_CACHE_CROPS",
    "SDD_CACHE_VALID",
]
