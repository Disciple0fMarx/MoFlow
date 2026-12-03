"""Build the persistent per-scene agent-crop memmap cache for ETH/UCY.

Why this exists
---------------
Training with ``--global_video_mode off`` still decodes 8 full ``video.avi``
frames per sample (8 x 32 x 404 ~= 103k random seeks per epoch).  On the
720x576 ETH/UCY AVIs a ``CAP_PROP_POS_FRAMES`` seek costs ~12 ms, which makes
the agent-centric epoch decode-bound (~11 min/epoch at ``num_workers=2``).
The same annotation frame is also decoded ~8 times per epoch because every
history window overlaps its neighbours by 7 frames.

This script decodes each scene's video **once, sequentially**, extracts the
exact ``uint8`` crops the online loader would produce, and stores them in a
memory-mappable array.  Training then reads 216 KiB/sample from page cache
instead of seeking through the AVI.

Layout
------
::

    <out>/manifest.json                  # top-level: params + per-scene digests
    <out>/<scene>/manifest.json          # scene, crop size, video/homography, hash
    <out>/<scene>/keys.npy               # structured (start_frame, ped_id, agent_slot)
    <out>/<scene>/crops.dat              # uint8 [N, P, 3, H, W] memmap

Coverage
--------
Each scene is built over its full ``test`` partition.  The committed splits are
exact partitions (``train U val == test``) for all five scenes, so a single
build serves every leave-one-scene-out fold.  ``--verify`` (default on) replays
``load_loso_windows`` for all five held-out scenes and asserts every train/test
key is present.

Example
-------
::

    python -m video_encoder.scripts.build_ethucy_crop_cache \
        --data-root /path/to/tu_clausthal/datasets \
        --out cache/ethucy_crops_96 --crop-size 96
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from tqdm.auto import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.tu_clausthal_eth_ucy_parser import (  # noqa: E402
    find_tu_clausthal_root,
    load_loso_windows,
    load_split_ranges,
    load_trajectories,
    window_trajectories,
)
from utils.agent_crops import CACHE_FORMAT  # noqa: E402
from utils.agent_crops import (
    CACHE_CROPS,
    CACHE_KEYS,
    CACHE_MANIFEST,
    AgentCropCacheError,
    code_digest,
    crop_agents_window,
    load_key_index,
    make_key_array,
    normalize_crop_size,
    rebuild_command,
    resolve_scene_homography,
    resolve_scene_video,
    scene_manifest_payload,
    top_manifest_payload,
)
from utils.eth_ucy_geometry import annotation_step  # noqa: E402
from utils.eth_ucy_geometry import (
    canonical_scene,
    observed_frame_ids,
    video_index_for_frame,
    world_to_pixel,
)
from utils.video_reader import clear_video_reader_cache, get_video_reader  # noqa: E402

#: Allowed cache scenes (order is stable for manifests/reports).
SCENES: tuple[str, ...] = ("eth", "hotel", "univ", "zara1", "zara2")


@dataclass(frozen=True)
class CropItem:
    """One cached sample: a pedestrian's observed world track in a window."""

    start_frame: int
    ped_id: int
    world_xy: np.ndarray  # [P, 2] absolute world metres
    agent_slot: int = 0


# ---------------------------------------------------------------------------
# Scene enumeration
# ---------------------------------------------------------------------------
def scene_items(
    data_root: str | Path,
    scene: str,
    *,
    past_frames: int,
    future_frames: int,
    split_file: str | Path | None = None,
    video_dir: str | Path | None = None,
    homography_dir: str | Path | None = None,
) -> tuple[list[CropItem], np.ndarray, str]:
    """Enumerate the scene's full-range windows from the same raw parser.

    Returns ``(items, homography, video_path)``.  Windows come from
    ``window_trajectories`` over the scene's ``test`` range: because
    ``train U val == test`` for every committed split, this is a superset of
    every LOSO fold's train and test windows for the scene.
    """
    sc = canonical_scene(scene)
    splits = load_split_ranges(split_file)
    lo, hi = splits[sc]["test"]
    traj = load_trajectories(str(data_root), sc)["traj"]
    windows, starts, pids = window_trajectories(
        traj,
        int(past_frames),
        int(future_frames),
        [[int(lo), int(hi)]],
    )
    if len(windows) == 0:
        raise ValueError(
            f"No windows produced for scene '{sc}' over test range [{lo}, {hi}]."
        )
    items = [
        CropItem(
            start_frame=int(starts[i]),
            ped_id=int(pids[i]),
            world_xy=np.asarray(windows[i, : int(past_frames), :2], dtype=np.float64),
        )
        for i in range(len(windows))
    ]
    homography = resolve_scene_homography(data_root, sc, homography_dir=homography_dir)
    video = resolve_scene_video(data_root, sc, video_dir=video_dir)
    return items, homography, video


# ---------------------------------------------------------------------------
# Single-scene builder
# ---------------------------------------------------------------------------
def build_scene_crops(
    items: Sequence[CropItem],
    *,
    scene: str,
    video_path: str | Path,
    homography: np.ndarray,
    crop_size: Sequence[int],
    past_frames: int = 8,
    future_frames: int = 12,
    stride: int | None = None,
    out_dir: str | Path,
    rotate: bool = False,
    rotate_time_frame: int = 0,
    video_dir: str | Path | None = None,
    homography_dir: str | Path | None = None,
    code_hash: str | None = None,
    progress: bool = False,
) -> dict:
    """Decode ``video_path`` once sequentially and write one scene's cache.

    The rolling buffer holds only the frames still needed by an un-emitted
    window (``(P - 1) * stride + 1`` indices, ~71 frames / ~88 MB at 720x576),
    so RAM stays flat while every video frame is decoded exactly once.
    """
    sc = canonical_scene(scene)
    if rotate:
        raise AgentCropCacheError(
            "Refusing to build a crop cache for --rotate runs: the deterministic "
            "rotation changes the projected crop centres, so a cache built from "
            "raw world coordinates would be wrong. Use the online path instead."
        )
    h, w = normalize_crop_size(crop_size)
    P = int(past_frames)
    if P <= 0:
        raise ValueError(f"past_frames must be positive, got {P}")
    step = annotation_step(sc) if stride is None else int(stride)
    if step != annotation_step(sc):
        raise ValueError(
            f"stride={step} does not match scene '{sc}' annotation step "
            f"{annotation_step(sc)}."
        )
    if not items:
        raise ValueError(f"No crop items supplied for scene '{sc}'.")

    ordered = sorted(
        items,
        key=lambda it: (int(it.start_frame), int(it.ped_id), int(it.agent_slot)),
    )
    for it in ordered:
        xy = np.asarray(it.world_xy, dtype=np.float64)
        if xy.shape != (P, 2):
            raise ValueError(
                f"Item (start={it.start_frame}, ped={it.ped_id}) has world_xy "
                f"shape {xy.shape}, expected {(P, 2)}."
            )
        if not np.isfinite(xy).all():
            raise ValueError(
                f"Non-finite world coordinates for (start={it.start_frame}, "
                f"ped={it.ped_id})."
            )

    keys = [(it.start_frame, it.ped_id, it.agent_slot) for it in ordered]
    if len(set(keys)) != len(keys):
        raise AgentCropCacheError(
            f"Duplicate (start_frame, ped_id, agent_slot) keys for scene '{sc}'."
        )

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    crops_path = directory / CACHE_CROPS
    keys_path = directory / CACHE_KEYS
    manifest_path = directory / CACHE_MANIFEST

    reader = get_video_reader(str(video_path))
    native_size = reader.size
    if native_size is None:
        raise ValueError(f"Could not determine native size for {video_path}")
    native_w, native_h = int(native_size[0]), int(native_size[1])

    frame_ids = [observed_frame_ids(int(it.start_frame), sc, P) for it in ordered]
    anchors = [ids[-1] for ids in frame_ids]
    by_anchor: dict[int, list[int]] = {}
    for row, anchor in enumerate(anchors):
        by_anchor.setdefault(int(anchor), []).append(row)

    world = np.stack([np.asarray(it.world_xy, dtype=np.float64) for it in ordered])
    pixels = world_to_pixel(
        world, homography, scene=sc, target_res=(native_w, native_h)
    )
    pixels = np.asarray(pixels, dtype=np.float64).reshape(len(ordered), P, 2)

    num_samples = len(ordered)
    bytes_per_sample = P * 3 * h * w
    crops = np.memmap(
        crops_path,
        dtype=np.uint8,
        mode="w+",
        shape=(num_samples, P, 3, h, w),
    )

    first = min(int(it.start_frame) for it in ordered)
    last = max(anchors)
    buffer: "OrderedDict[int, np.ndarray]" = OrderedDict()
    keep = (P - 1) * step

    try:
        frames = range(first, last + 1)
        for fid in tqdm(
            frames,
            total=last - first + 1,
            desc=f"[crop-cache] {sc}",
            unit="frame",
            disable=not progress,
        ):
            frame = reader.read(video_index_for_frame(sc, fid), color="rgb")
            if frame.shape[0] != native_h or frame.shape[1] != native_w:
                raise ValueError(
                    f"Decoded frame {fid} has shape {frame.shape[:2]}, expected "
                    f"{(native_h, native_w)} for {video_path}"
                )
            buffer[fid] = frame

            for row in by_anchor.get(fid, ()):
                window = crop_agents_window(
                    lambda f: buffer[f],
                    pixels[row][None, :, :],
                    frame_ids[row],
                    (h, w),
                    expected_size=(native_w, native_h),
                )
                crops[row] = window[0]

            cutoff = fid - keep
            for old in [k for k in buffer if k < cutoff]:
                del buffer[old]
    finally:
        crops.flush()
        del crops

    np.save(keys_path, make_key_array(keys))

    digest = code_hash if code_hash is not None else code_digest()
    manifest = scene_manifest_payload(
        scene=sc,
        crop_size=(h, w),
        past_frames=P,
        future_frames=int(future_frames),
        stride=step,
        rotate=False,
        rotate_time_frame=int(rotate_time_frame),
        num_samples=num_samples,
        video_path=video_path,
        video_dir=video_dir,
        homography=homography,
        homography_dir=homography_dir,
        code_hash=digest,
    )
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


# ---------------------------------------------------------------------------
# All-scene build + fold coverage verification
# ---------------------------------------------------------------------------
def verify_fold_coverage(
    data_root: str | Path,
    cache_root: str | Path,
    scenes: Iterable[str],
    *,
    past_frames: int,
    future_frames: int,
) -> None:
    """Assert every LOSO fold's train/test key exists in the built cache."""
    base = Path(cache_root)
    indexes = {
        sc: load_key_index(base / sc / CACHE_KEYS)
        for sc in map(canonical_scene, scenes)
    }
    for held_out in map(canonical_scene, scenes):
        raw = load_loso_windows(
            str(data_root), held_out, int(past_frames), int(future_frames)
        )
        for split_name in ("train", "test"):
            split = raw[split_name]
            for fid, pid, sc in zip(
                split["start_frames"], split["ped_ids"], split["scenes"]
            ):
                sc = str(sc)
                if sc not in indexes:
                    continue
                key = (int(fid), int(pid), 0)
                if key not in indexes[sc]:
                    raise AgentCropCacheError(
                        f"Fold held_out='{held_out}' {split_name} key {key} for "
                        f"scene '{sc}' is missing from {base / sc}. Rebuild: "
                        f"{rebuild_command(base)}"
                    )


def build_cache(
    data_root: str | Path,
    out: str | Path,
    *,
    scenes: Sequence[str] = SCENES,
    crop_size: Sequence[int] = (96, 96),
    past_frames: int = 8,
    future_frames: int = 12,
    video_dir: str | Path | None = None,
    homography_dir: str | Path | None = None,
    overwrite: bool = False,
    verify: bool = True,
    progress: bool = True,
) -> dict:
    """Build (or reuse) the full per-scene cache and return its manifest."""
    resolved_root = find_tu_clausthal_root(str(data_root))
    canonical = [canonical_scene(s) for s in scenes]
    unknown = [s for s in canonical if s not in SCENES]
    if unknown:
        raise ValueError(f"Unknown scenes {unknown}; expected a subset of {SCENES}")
    h, w = normalize_crop_size(crop_size)
    base = Path(out)
    base.mkdir(parents=True, exist_ok=True)
    digest = code_digest()

    top_path = base / CACHE_MANIFEST
    if top_path.is_file() and not overwrite:
        try:
            existing = json.loads(top_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise AgentCropCacheError(
                f"Unreadable cache manifest {top_path}: {exc}. "
                f"Rebuild: {rebuild_command(base)}"
            ) from exc
        params_match = (
            existing.get("format") == CACHE_FORMAT
            and existing.get("crop_size") == [h, w]
            and existing.get("past_frames") == int(past_frames)
            and existing.get("code_hash") == digest
            and set(existing.get("scenes", {})) == set(canonical)
        )
        if not params_match:
            raise AgentCropCacheError(
                f"{top_path} already exists with different parameters. "
                f"Rebuild with --overwrite: {rebuild_command(base)}"
            )
        all_present = all((base / sc / CACHE_MANIFEST).is_file() for sc in canonical)
        if all_present:
            if verify:
                verify_fold_coverage(
                    resolved_root,
                    base,
                    canonical,
                    past_frames=past_frames,
                    future_frames=future_frames,
                )
            print(f"[crop-cache] up to date: {base}")
            return existing
        raise AgentCropCacheError(
            f"{top_path} lists scenes with missing per-scene caches. "
            f"Rebuild with --overwrite: {rebuild_command(base)}"
        )

    manifests: dict[str, dict] = {}
    for sc in canonical:
        print(f"[crop-cache] scene '{sc}': enumerating windows", flush=True)
        items, homography, video = scene_items(
            resolved_root,
            sc,
            past_frames=past_frames,
            future_frames=future_frames,
            video_dir=video_dir,
            homography_dir=homography_dir,
        )
        print(
            f"[crop-cache] scene '{sc}': {len(items)} windows, video={video}",
            flush=True,
        )
        manifests[sc] = build_scene_crops(
            items,
            scene=sc,
            video_path=video,
            homography=homography,
            crop_size=(h, w),
            past_frames=past_frames,
            future_frames=future_frames,
            out_dir=base / sc,
            video_dir=video_dir,
            homography_dir=homography_dir,
            code_hash=digest,
            progress=progress,
        )

    top = top_manifest_payload(
        crop_size=(h, w),
        past_frames=past_frames,
        future_frames=future_frames,
        rotate=False,
        rotate_time_frame=0,
        scenes=manifests,
        code_hash=digest,
    )
    top_path.write_text(
        json.dumps(top, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if verify:
        verify_fold_coverage(
            resolved_root,
            base,
            canonical,
            past_frames=past_frames,
            future_frames=future_frames,
        )
    clear_video_reader_cache()
    total = sum(int(m["num_samples"]) for m in manifests.values())
    size_gib = sum(
        int(m["num_samples"]) * int(m["bytes_per_sample"]) for m in manifests.values()
    ) / (1024**3)
    print(
        f"[crop-cache] built {len(manifests)} scenes, {total} windows, "
        f"{size_gib:.2f} GiB at {base}"
    )
    return top


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build the persistent per-scene agent-crop memmap cache."
    )
    p.add_argument(
        "--data-root",
        "--data_dir",
        "--frames-root",
        dest="data_root",
        required=True,
        type=str,
        help="Strict TU-Clausthal root containing ETH/ and UCY/.",
    )
    p.add_argument(
        "--out",
        default="cache/ethucy_crops_96",
        type=str,
        help="Output cache directory (default: cache/ethucy_crops_96).",
    )
    p.add_argument("--crop-size", default=96, type=int)
    p.add_argument("--past-frames", default=8, type=int)
    p.add_argument("--future-frames", default=12, type=int)
    p.add_argument("--scenes", nargs="+", default=list(SCENES), choices=list(SCENES))
    p.add_argument("--video-dir", default=None, type=str)
    p.add_argument("--homography-dir", default=None, type=str)
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild even if a manifest already exists.",
    )
    p.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip replaying every LOSO fold's key coverage.",
    )
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.crop_size <= 0:
        raise SystemExit(f"--crop-size must be positive, got {args.crop_size}")
    build_cache(
        args.data_root,
        args.out,
        scenes=tuple(args.scenes),
        crop_size=(args.crop_size, args.crop_size),
        past_frames=args.past_frames,
        future_frames=args.future_frames,
        video_dir=args.video_dir,
        homography_dir=args.homography_dir,
        overwrite=args.overwrite,
        verify=not args.no_verify,
        progress=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
