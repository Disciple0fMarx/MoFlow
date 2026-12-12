"""Bit-exact agent-centric crop geometry and persistent memmap-cache helpers.

This module is the single source of truth for the RGB crop extracted around a
projected pedestrian centre.  Both the online :class:`data.dataloader_eth_ucy.ETHDataset`
path and the offline ``video_encoder.scripts.build_ethucy_crop_cache`` builder
call :func:`crop_agents_window`, so integer rounding, the crop origin
(``px - w // 2``) and the zero-padding at frame borders can never drift between
the two code paths.

The persistent cache stores ``uint8`` crops, exactly the bytes that were
written into the online ``canvas`` before the old code divided by 255.  Loading
a cached row and applying :func:`to_float_crops` (``.float() / 255.0``) is
element-wise identical to the online extraction, so cached training runs are
bit-for-bit gradient-compatible with online runs.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from utils.eth_ucy_geometry import annotation_step, canonical_scene, video_homography

#: On-disk cache schema.  Bump when the layout or invariants change.
CACHE_FORMAT = "ethucy_agent_crop_cache_v1"
CACHE_BUILDER_VERSION = 1
CACHE_MANIFEST = "manifest.json"
CACHE_KEYS = "keys.npy"
CACHE_CROPS = "crops.dat"

#: Column order of ``keys.npy`` (a structured int64 array).
KEY_FIELDS: tuple[str, ...] = ("start_frame", "ped_id", "agent_slot")

#: Geometry sources hashed into the manifest.  Editing any of them invalidates
#: existing caches instead of silently reusing crops built by older geometry.
DEFAULT_CODE_FILES: tuple[str, ...] = (
    "utils/agent_crops.py",
    "utils/eth_ucy_geometry.py",
    "data/tu_clausthal_eth_ucy_parser.py",
    "video_encoder/scripts/build_ethucy_crop_cache.py",
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


class AgentCropCacheError(RuntimeError):
    """The persistent agent-crop cache is missing or does not match this run."""


# ---------------------------------------------------------------------------
# Pure crop geometry (shared by online and offline paths)
# ---------------------------------------------------------------------------
def normalize_crop_size(crop_size: Sequence[int]) -> tuple[int, int]:
    """Return ``(height, width)`` as positive ints."""
    if len(crop_size) != 2:
        raise ValueError(f"crop_size must be [height, width], got {crop_size!r}")
    h, w = int(crop_size[0]), int(crop_size[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"crop_size must be positive, got {crop_size!r}")
    return h, w


def crop_agent_at(
    frame_rgb: np.ndarray,
    px: float,
    py: float,
    crop_size: Sequence[int],
) -> np.ndarray:
    """Extract one zero-padded RGB crop, returning ``[3, H, W]`` ``uint8``.

    This is a verbatim extraction of the loop body that used to live inside
    ``ETHDataset._extract_agent_crops``; keep the arithmetic unchanged.
    """
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"frame_rgb must be [H, W, 3], got {frame_rgb.shape}")
    if frame_rgb.dtype != np.uint8:
        raise ValueError(f"frame_rgb must be uint8, got {frame_rgb.dtype}")

    h, w = normalize_crop_size(crop_size)
    native_h, native_w = frame_rgb.shape[0], frame_rgb.shape[1]

    px = int(round(float(px)))
    py = int(round(float(py)))
    x1, y1 = px - w // 2, py - h // 2
    x2, y2 = x1 + w, y1 + h

    canvas = np.zeros((h, w, 3), dtype=frame_rgb.dtype)
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(native_w, x2), min(native_h, y2)
    if sx2 > sx1 and sy2 > sy1:
        dx1, dy1 = sx1 - x1, sy1 - y1
        canvas[dy1 : dy1 + (sy2 - sy1), dx1 : dx1 + (sx2 - sx1)] = frame_rgb[
            sy1:sy2, sx1:sx2
        ]
    return np.ascontiguousarray(canvas.transpose(2, 0, 1))


def crop_agents_window(
    read_frame: Callable[[int], np.ndarray],
    pixel_centers: np.ndarray,
    frame_ids: Sequence[int],
    crop_size: Sequence[int],
    *,
    expected_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Extract an ``[A, P, 3, H, W]`` ``uint8`` crop window.

    Parameters
    ----------
    read_frame:
        Callable returning an RGB ``uint8`` frame for a video/annotation frame
        id.  The online path passes ``reader.read``; the cache builder passes a
        lookup into its rolling frame buffer.
    pixel_centers:
        ``[A, P, 2]`` projected ``(x, y)`` pixel centres in the native video.
    frame_ids:
        Length-``P`` annotation frame ids, in temporal order.
    crop_size:
        ``(height, width)`` in pixels.
    expected_size:
        Optional native ``(width, height)``; raises on a decoded frame whose
        shape differs (mirrors the old explicit shape check).
    """
    centers = np.asarray(pixel_centers, dtype=np.float64)
    if centers.ndim != 3 or centers.shape[2] != 2:
        raise ValueError(f"pixel_centers must be [A, P, 2], got {centers.shape}")
    fids = [int(f) for f in frame_ids]
    A, P, _ = centers.shape
    if len(fids) != P:
        raise ValueError(f"frame_ids must have length P={P}, got {len(fids)}")

    h, w = normalize_crop_size(crop_size)
    out = np.empty((A, P, 3, h, w), dtype=np.uint8)
    for p, fid in enumerate(fids):
        frame = read_frame(fid)
        if not isinstance(frame, np.ndarray):
            frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"Decoded frame {fid} must be [H, W, 3], got {frame.shape}"
            )
        if expected_size is not None:
            native_w, native_h = int(expected_size[0]), int(expected_size[1])
            if frame.shape[0] != native_h or frame.shape[1] != native_w:
                raise ValueError(
                    f"Decoded frame {fid} has shape {frame.shape[:2]}, "
                    f"expected {(native_h, native_w)}"
                )
        for a in range(A):
            out[a, p] = crop_agent_at(frame, centers[a, p, 0], centers[a, p, 1], (h, w))
    return out


def to_float_crops(crops_uint8: np.ndarray):
    """Convert cached/uint8 crops to the model's float32 contract.

    Identical to the legacy ``torch.from_numpy(canvas).permute(...).float() /
    255.0`` element-wise arithmetic.
    """
    import torch

    arr = np.asarray(crops_uint8)
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 crops, got {arr.dtype}")
    arr = np.ascontiguousarray(arr)
    if not arr.flags.writeable:
        # Read-only memmap rows: copy so torch.from_numpy does not warn.
        arr = arr.copy()
    return torch.from_numpy(arr).float() / 255.0


# ---------------------------------------------------------------------------
# Path resolution (shared with ETHDataset so build/online cannot diverge)
# ---------------------------------------------------------------------------
def resolve_scene_video(
    data_dir: str | os.PathLike | None,
    scene: str,
    video_dir: str | os.PathLike | None = None,
) -> str:
    """Resolve a scene's native video, honouring a ``<scene>.avi`` override dir."""
    from utils.eth_ucy_geometry import scene_video_path

    sc = canonical_scene(scene)
    if video_dir:
        for name in (f"{sc}.avi", f"{sc.upper()}.avi", f"{scene}.avi"):
            candidate = os.path.join(str(video_dir), name)
            if os.path.isfile(candidate):
                return candidate
    if not data_dir:
        raise FileNotFoundError(
            f"No data_dir or video_dir given; cannot resolve video for scene '{sc}'."
        )
    return str(scene_video_path(data_dir, scene))


def resolve_scene_homography(
    data_dir: str | os.PathLike | None,
    scene: str,
    homography_dir: str | os.PathLike | None = None,
) -> np.ndarray:
    """Resolve a scene's raw ``H.txt`` matrix, honouring an override directory."""
    sc = canonical_scene(scene)
    if homography_dir:
        for name in (f"{sc}_H.txt", f"{sc}.txt", f"H_{sc}.txt", "H.txt"):
            candidate = os.path.join(str(homography_dir), name)
            if os.path.isfile(candidate):
                return np.loadtxt(candidate)
    from data.tu_clausthal_eth_ucy_parser import load_scene_data

    return load_scene_data(data_dir, scene)["H"]


# ---------------------------------------------------------------------------
# Digests / manifests
# ---------------------------------------------------------------------------
def homography_digest(scene: str, homography: np.ndarray) -> str:
    """Hash the *effective* world->pixel matrix actually used for cropping."""
    M = video_homography(
        canonical_scene(scene), np.asarray(homography, dtype=np.float64)
    )
    return hashlib.sha256(
        np.ascontiguousarray(M, dtype=np.float64).tobytes()
    ).hexdigest()


def code_digest(paths: Iterable[str | os.PathLike] | None = None) -> str:
    """Hash the geometry sources (repo-relative by default)."""
    rel_paths = DEFAULT_CODE_FILES if paths is None else tuple(paths)
    hasher = hashlib.sha256()
    for rel in sorted(str(p) for p in rel_paths):
        path = Path(rel)
        if not path.is_absolute():
            path = _REPO_ROOT / rel
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def cache_manifest_digest(root: str | os.PathLike) -> str | None:
    """Digest the top-level manifest plus every per-scene manifest.

    Returns ``None`` when the cache has no top-level manifest yet (the dataset
    will then raise a strict error).
    """
    base = Path(root)
    top = base / CACHE_MANIFEST
    if not base.is_dir() or not top.is_file():
        return None
    hasher = hashlib.sha256()
    hasher.update(top.read_bytes())
    for child in sorted(base.iterdir()):
        manifest = child / CACHE_MANIFEST
        if child.is_dir() and manifest.is_file():
            hasher.update(child.name.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(manifest.read_bytes())
            hasher.update(b"\0")
    return hasher.hexdigest()


def rebuild_command(root: str | os.PathLike) -> str:
    """Copy-pasteable rebuild command included in every cache error."""
    return (
        "python -m video_encoder.scripts.build_ethucy_crop_cache "
        f"--data-root <TU_CLAUSTHAL_ROOT> --out {root} --overwrite"
    )


def _utm_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def scene_manifest_payload(
    *,
    scene: str,
    crop_size: Sequence[int],
    past_frames: int,
    future_frames: int,
    stride: int,
    rotate: bool,
    rotate_time_frame: int,
    num_samples: int,
    video_path: str | os.PathLike,
    video_dir: str | os.PathLike | None,
    homography: np.ndarray,
    homography_dir: str | os.PathLike | None,
    code_hash: str,
) -> dict:
    """Build the per-scene ``manifest.json`` payload."""
    sc = canonical_scene(scene)
    h, w = normalize_crop_size(crop_size)
    video = Path(video_path)
    stat = video.stat()
    return {
        "format": CACHE_FORMAT,
        "builder_version": CACHE_BUILDER_VERSION,
        "scene": sc,
        "crop_size": [h, w],
        "past_frames": int(past_frames),
        "future_frames": int(future_frames),
        "stride": int(stride),
        "num_samples": int(num_samples),
        "dtype": "uint8",
        "crops_file": CACHE_CROPS,
        "keys_file": CACHE_KEYS,
        "key_fields": list(KEY_FIELDS),
        "bytes_per_sample": int(past_frames) * 3 * h * w,
        "rotate": bool(rotate),
        "rotate_time_frame": int(rotate_time_frame),
        "video_name": video.name,
        "video_path": str(video),
        "video_size": int(stat.st_size),
        "video_mtime_ns": int(stat.st_mtime_ns),
        "video_dir": str(video_dir) if video_dir else None,
        "homography_dir": str(homography_dir) if homography_dir else None,
        "homography_sha256": homography_digest(sc, homography),
        "code_hash": str(code_hash),
    }


def top_manifest_payload(
    *,
    crop_size: Sequence[int],
    past_frames: int,
    future_frames: int,
    rotate: bool,
    rotate_time_frame: int,
    scenes: Mapping[str, Mapping],
    code_hash: str,
) -> dict:
    """Build the top-level ``manifest.json`` that lists every scene."""
    h, w = normalize_crop_size(crop_size)
    summaries = {}
    for scene, manifest in scenes.items():
        summaries[canonical_scene(scene)] = {
            "num_samples": int(manifest["num_samples"]),
            "manifest_sha256": hashlib.sha256(
                json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "video_name": manifest["video_name"],
            "video_size": int(manifest["video_size"]),
            "video_mtime_ns": int(manifest["video_mtime_ns"]),
            "homography_sha256": manifest["homography_sha256"],
        }
    return {
        "format": CACHE_FORMAT,
        "builder_version": CACHE_BUILDER_VERSION,
        "crop_size": [h, w],
        "past_frames": int(past_frames),
        "future_frames": int(future_frames),
        "rotate": bool(rotate),
        "rotate_time_frame": int(rotate_time_frame),
        "code_hash": str(code_hash),
        "scenes": summaries,
        "generated_at": _utm_now(),
    }


# ---------------------------------------------------------------------------
# Keys / loading
# ---------------------------------------------------------------------------
def make_key_array(rows: Sequence[Sequence[int]]) -> np.ndarray:
    """Build the structured ``keys.npy`` array from ``(start, ped, slot)`` rows."""
    keys = np.empty(len(rows), dtype=[(name, "<i8") for name in KEY_FIELDS])
    for i, row in enumerate(rows):
        if len(row) != len(KEY_FIELDS):
            raise ValueError(
                f"Key rows must have {len(KEY_FIELDS)} fields, got {row!r}"
            )
        for name, value in zip(KEY_FIELDS, row):
            keys[name][i] = int(value)
    return keys


def load_key_index(keys_path: str | os.PathLike) -> dict[tuple[int, int, int], int]:
    """Load ``keys.npy`` into a ``(start_frame, ped_id, agent_slot) -> row`` map."""
    arr = np.load(keys_path, allow_pickle=False)
    if arr.dtype.names != tuple(KEY_FIELDS):
        raise AgentCropCacheError(
            f"{keys_path}: expected structured fields {KEY_FIELDS}, "
            f"got {arr.dtype.names}."
        )
    index: dict[tuple[int, int, int], int] = {}
    for i, row in enumerate(arr):
        key = (int(row["start_frame"]), int(row["ped_id"]), int(row["agent_slot"]))
        if key in index:
            raise AgentCropCacheError(f"{keys_path}: duplicate cache key {key}.")
        index[key] = i
    return index


def load_scene_cache(
    scene_dir: str | os.PathLike,
    *,
    scene: str,
    crop_size: Sequence[int],
    past_frames: int,
    stride: int,
    rotate: bool,
    rotate_time_frame: int,
    video_path: str | os.PathLike,
    homography: np.ndarray,
    check_code: bool = True,
    check_video_mtime: bool = True,
) -> tuple[np.memmap, dict[tuple[int, int, int], int]]:
    """Strictly open one scene's cache, returning ``(memmap, key_index)``.

    Every mismatch raises :class:`AgentCropCacheError` with a copy-pasteable
    rebuild command; the loader never silently falls back to online decode.
    """
    directory = Path(scene_dir)
    sc = canonical_scene(scene)
    hint = rebuild_command(directory)
    manifest_path = directory / CACHE_MANIFEST
    if not manifest_path.is_file():
        raise AgentCropCacheError(
            f"Missing agent-crop cache manifest for scene '{sc}': {manifest_path}. "
            f"Build it first: {hint}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AgentCropCacheError(
            f"Unreadable agent-crop cache manifest {manifest_path}: {exc}. Rebuild: {hint}"
        ) from exc

    if manifest.get("format") != CACHE_FORMAT:
        raise AgentCropCacheError(
            f"{manifest_path}: unsupported cache format {manifest.get('format')!r} "
            f"(expected {CACHE_FORMAT!r}). Rebuild: {hint}"
        )

    h, w = normalize_crop_size(crop_size)
    if manifest.get("dtype") != "uint8":
        raise AgentCropCacheError(
            f"{manifest_path}: unsupported dtype {manifest.get('dtype')!r} "
            f"(expected 'uint8'). Rebuild: {hint}"
        )
    if tuple(manifest.get("key_fields", ())) != KEY_FIELDS:
        raise AgentCropCacheError(
            f"{manifest_path}: key_fields={manifest.get('key_fields')!r} do not "
            f"match {KEY_FIELDS}. Rebuild: {hint}"
        )
    expected = {
        "scene": sc,
        "crop_size": [h, w],
        "past_frames": int(past_frames),
        "stride": int(stride),
        "rotate": bool(rotate),
        "rotate_time_frame": int(rotate_time_frame),
        "bytes_per_sample": int(past_frames) * 3 * h * w,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise AgentCropCacheError(
                f"{manifest_path}: {field}={manifest.get(field)!r} does not match "
                f"this run ({value!r}). Rebuild: {hint}"
            )

    if check_code:
        current = code_digest()
        if manifest.get("code_hash") != current:
            raise AgentCropCacheError(
                f"{manifest_path}: crop geometry code changed since this cache was "
                f"built (cache={manifest.get('code_hash')!r}, current={current!r}). "
                f"Rebuild: {hint}"
            )

    video = Path(video_path)
    if not video.is_file():
        raise AgentCropCacheError(
            f"Scene video for '{sc}' does not exist: {video}. Rebuild: {hint}"
        )
    stat = video.stat()
    if int(manifest.get("video_size", -1)) != int(stat.st_size):
        raise AgentCropCacheError(
            f"{manifest_path}: video size changed for {video} "
            f"(cache={manifest.get('video_size')}, current={stat.st_size}). "
            f"Rebuild: {hint}"
        )
    if check_video_mtime and int(manifest.get("video_mtime_ns", -1)) != int(stat.st_mtime_ns):
        raise AgentCropCacheError(
            f"{manifest_path}: video mtime changed for {video}. Rebuild: {hint}"
        )

    homography_sha = homography_digest(sc, homography)
    if manifest.get("homography_sha256") != homography_sha:
        raise AgentCropCacheError(
            f"{manifest_path}: homography changed for scene '{sc}' "
            f"(cache={manifest.get('homography_sha256')!r}, "
            f"current={homography_sha!r}). Rebuild: {hint}"
        )

    num_samples = int(manifest.get("num_samples", -1))
    if num_samples <= 0:
        raise AgentCropCacheError(
            f"{manifest_path}: invalid num_samples. Rebuild: {hint}"
        )
    bytes_per_sample = int(past_frames) * 3 * h * w
    crops_path = directory / CACHE_CROPS
    keys_path = directory / CACHE_KEYS
    if not crops_path.is_file():
        raise AgentCropCacheError(f"Missing crop memmap {crops_path}. Rebuild: {hint}")
    if not keys_path.is_file():
        raise AgentCropCacheError(f"Missing crop keys {keys_path}. Rebuild: {hint}")
    expected_bytes = num_samples * bytes_per_sample
    actual_bytes = crops_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise AgentCropCacheError(
            f"{crops_path}: size {actual_bytes} != expected {expected_bytes} "
            f"({num_samples} samples x {bytes_per_sample} bytes). Rebuild: {hint}"
        )

    index = load_key_index(keys_path)
    if len(index) != num_samples:
        raise AgentCropCacheError(
            f"{keys_path}: {len(index)} unique keys != manifest num_samples "
            f"{num_samples}. Rebuild: {hint}"
        )

    crops = np.memmap(
        crops_path,
        dtype=np.uint8,
        mode="r",
        shape=(num_samples, int(past_frames), 3, h, w),
    )
    return crops, index
