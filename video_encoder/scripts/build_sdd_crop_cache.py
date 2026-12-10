"""Build a persistent per-scene agent-crop memmap cache for SDD.

Why
---
SDD agent-centric training decodes video frames on-the-fly via
``SDDAgentWindowDataset``. A persistent cache stores the exact uint8 crops
``[N, T_obs, 3, crop_size, crop_size]`` per scene so training can memory-map
them (no repeated video decode / no large host-RAM crop tensor).

Layout (per scene)
------------------
    <out>/<scene>/manifest.json
    <out>/<scene>/keys.npy      # structured (scene_idx,video_idx,track_id,anchor_frame)
    <out>/<scene>/crops.dat     # uint8 memmap [N, T_obs, 3, H, W]
    <out>/<scene>/valid.npy     # uint8 [N] (1=usable crop window)

The cache is keyed by the SDD window-index row identity (scene/video/track/anchor)
and validated against the index digest on load.

Example
-------
    python -m video_encoder.scripts.build_sdd_crop_cache \
        --sdd-root /path/to/SDD --out cache/sdd_crops_96 --crop-size 96
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.agent_crop_window import (  # noqa: E402
    SDD_CACHE_CROPS,
    SDD_CACHE_KEYS,
    SDD_CACHE_MANIFEST,
    SDD_CACHE_VALID,
    SDD_CROP_CACHE_FORMAT,
    _make_key_array,
    _scene_digest,
)
from data.dataloader_sdd_global import SDD_SCENES, build_window_index  # noqa: E402
from data.agent_crop_sdd import (  # noqa: E402
    CropExtractor,
    build_tracks,
    parse_annotations,
)
from video_encoder.sdd_adapter import (  # noqa: E402
    expand_sdd_root,
    find_video_path,
    reference_image_path,
)


def _ordinal_for_frames(track, frame_ids: np.ndarray, drop_lost: bool = False):
    pos = np.searchsorted(track.frames, frame_ids)
    found = pos < track.frames.size
    found &= track.frames[np.clip(pos, 0, track.frames.size - 1)] == frame_ids
    safe = np.where(found, pos, 0)
    if drop_lost:
        found &= track.lost[safe] == 0
    if not bool(np.all(found)):
        return None
    return pos


def _decode_needed(video_path: Path | None, still: Path | None, needed, cache: dict[int, np.ndarray]) -> None:
    import logging
    import cv2

    if not needed:
        return
    if still is not None:
        img = cv2.imread(str(still))
        if img is None:
            logging.getLogger("build_sdd_crop_cache").warning(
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
        logging.getLogger("build_sdd_crop_cache").warning(
            "cv2.VideoCapture failed to open video at absolute path %s",
            str(Path(video_path).resolve()),
        )
        cap.release()
        return
    try:
        cursor = -1
        last_frame = None
        for target in needed:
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
            if last_frame is not None:
                cache[target] = last_frame
    finally:
        cap.release()


def build_scene_cache(
    *,
    sdd_root: str | Path,
    scene: str,
    out_root: str | Path,
    crop_size: int,
    obs_frames: int = 8,
    padding: int = 0,
    drop_lost: bool = False,
    overwrite: bool = False,
) -> dict:
    root = expand_sdd_root(sdd_root)
    windows = build_window_index(root, [scene])
    rows = windows.rows
    n = len(rows)
    scene_dir = Path(out_root) / scene
    scene_dir.mkdir(parents=True, exist_ok=True)
    crops_path = scene_dir / SDD_CACHE_CROPS
    valid_path = scene_dir / SDD_CACHE_VALID
    keys_path = scene_dir / SDD_CACHE_KEYS
    manifest_path = scene_dir / SDD_CACHE_MANIFEST

    if manifest_path.exists() and not overwrite:
        raise FileExistsError(
            f"{manifest_path} exists. Pass --overwrite to rebuild scene '{scene}'."
        )
    for pth in (crops_path, valid_path, keys_path, manifest_path):
        if pth.exists():
            pth.unlink()

    crops = np.memmap(crops_path, dtype=np.uint8, mode="w+", shape=(n, obs_frames, 3, crop_size, crop_size))
    valid = np.memmap(valid_path, dtype=np.uint8, mode="w+", shape=(n,))
    extractor = CropExtractor(crop_size=int(crop_size), padding=int(padding), pad_value=0)

    # group by (scene,video_id)
    groups: dict[tuple[str, str], list[int]] = {}
    for i in range(n):
        groups.setdefault((windows.scene_id(i), windows.video_id(i)), []).append(i)

    unresolvable: list[str] = []
    for (sc, video_id), idx_ls in tqdm(groups.items(), desc=f"[sdd-crop-cache] {scene}", unit="video"):
        annotations = parse_annotations(root, sc, video_id)
        tracks = build_tracks(annotations)
        video_path = find_video_path(root, sc, video_id)
        still = None if video_path is not None else reference_image_path(root, sc, video_id)
        if video_path is None and still is None:
            unresolvable.append(f"{sc}/{video_id} (no raw video and no reference still image)")
            continue
        needed = set()
        for i in idx_ls:
            needed.update(windows.past_frame_ids(i).tolist())
        frames_cache: dict[int, np.ndarray] = {}
        _decode_needed(video_path, still, sorted(needed), frames_cache)
        if not frames_cache:
            unresolvable.append(f"{sc}/{video_id} (pixel source present but zero frames decoded)")
            continue
        for i in idx_ls:
            tid = int(rows["track_id"][i])
            track = tracks.get(tid)
            if track is None:
                unresolvable.append(f"{sc}/{video_id} (track_id={tid} missing)")
                continue
            past_fids = windows.past_frame_ids(i).astype(np.int32)
            if past_fids.size != obs_frames:
                unresolvable.append(f"{sc}/{video_id} (window {i} bad frame count {past_fids.size})")
                continue
            ords = _ordinal_for_frames(track, past_fids, drop_lost=drop_lost)
            if ords is None:
                valid[i] = 0
                continue
            stack = np.empty((obs_frames, 3, crop_size, crop_size), dtype=np.uint8)
            ok = True
            for t, (fid, pos) in enumerate(zip(past_fids.tolist(), ords.tolist())):
                frame = frames_cache.get(fid)
                if frame is None:
                    unresolvable.append(f"{sc}/{video_id} (frame {fid} undecodable)")
                    ok = False
                    break
                stack[t] = extractor.frame_crop(frame, track.bbox[pos])
            if ok:
                crops[i] = stack
                valid[i] = 1

    if unresolvable:
        # do not leave a partial cache behind
        for pth in (crops_path, valid_path, keys_path):
            if pth.exists():
                pth.unlink()
        details = "; ".join(unresolvable[:20])
        more = "" if len(unresolvable) <= 20 else f" ... (+{len(unresolvable)-20} more)"
        raise RuntimeError(
            f"Cannot build SDD crop cache for scene '{scene}' ({len(unresolvable)} issues): {details}{more}"
        )

    crops.flush(); valid.flush()
    del crops, valid
    np.save(keys_path, _make_key_array(rows))
    manifest = {
        "format": SDD_CROP_CACHE_FORMAT,
        "scene": scene,
        "crop_size": int(crop_size),
        "obs_frames": int(obs_frames),
        "padding": int(padding),
        "drop_lost": bool(drop_lost),
        "num_samples": int(n),
        "dtype": "uint8",
        "crops_file": SDD_CACHE_CROPS,
        "keys_file": SDD_CACHE_KEYS,
        "valid_file": SDD_CACHE_VALID,
        "window_index_sha256": _scene_digest(scene, rows),
        "sdd_root": str(root),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def build_cache(
    *,
    sdd_root: str | Path,
    out: str | Path,
    scenes: list[str],
    crop_size: int,
    obs_frames: int = 8,
    padding: int = 0,
    drop_lost: bool = False,
    overwrite: bool = False,
) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for scene in scenes:
        manifests[scene] = build_scene_cache(
            sdd_root=sdd_root,
            scene=scene,
            out_root=out,
            crop_size=crop_size,
            obs_frames=obs_frames,
            padding=padding,
            drop_lost=drop_lost,
            overwrite=overwrite,
        )
        print(f"[sdd-crop-cache] {scene}: {manifests[scene]['num_samples']} windows -> {out / scene}")
    top = {
        "format": SDD_CROP_CACHE_FORMAT,
        "crop_size": int(crop_size),
        "obs_frames": int(obs_frames),
        "padding": int(padding),
        "drop_lost": bool(drop_lost),
        "scenes": {k: {"num_samples": v["num_samples"], "window_index_sha256": v["window_index_sha256"]} for k, v in manifests.items()},
    }
    (out / "manifest.json").write_text(json.dumps(top, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return top


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build persistent SDD agent-crop memmap cache.")
    ap.add_argument("--sdd-root", default=None, help="SDD dataset root (annotations/videos layout).")
    ap.add_argument("--out", required=True, help="Output cache root directory.")
    ap.add_argument("--scenes", nargs="+", default=list(SDD_SCENES), choices=list(SDD_SCENES))
    ap.add_argument("--crop-size", type=int, default=96)
    ap.add_argument("--obs-frames", type=int, default=8)
    ap.add_argument("--padding", type=int, default=0)
    ap.add_argument("--drop-lost", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    top = build_cache(
        sdd_root=args.sdd_root,
        out=args.out,
        scenes=list(args.scenes),
        crop_size=args.crop_size,
        obs_frames=args.obs_frames,
        padding=args.padding,
        drop_lost=args.drop_lost,
        overwrite=args.overwrite,
    )
    total = sum(v["num_samples"] for v in top["scenes"].values())
    bytes_total = total * args.obs_frames * 3 * args.crop_size * args.crop_size
    print(f"[sdd-crop-cache] done: scenes={list(top['scenes'])} samples={total} bytes={bytes_total} GiB={bytes_total/1024**3:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
