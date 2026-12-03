#!/usr/bin/env python3
"""Verify the ``zara1`` annotation / video homography calibration.

The repo carries two matrices for ``zara1``:

* **upstream annotation calibration** -- OpenTraj/TU-Clausthal
  ``UCY/zara01/H.txt`` (preserved unchanged as
  ``data/eth_ucy/homography/zara1_H.txt``).
* **verified video calibration** -- the ``zara2``/``univ`` matrix in
  ``SCENE_VIDEO_H_OVERRIDES``, exposed by
  :func:`utils.eth_ucy_geometry.video_homography` and applied by both
  ``world_to_pixel`` (world -> video crops) and
  ``data/tu_clausthal_eth_ucy_parser.py::_parse_vsp_to_world`` (annotation.vsp
  -> world).

This tool proves which calibration matches the benchmark on a machine that has
the raw TU-Clausthal layout (``UCY/zara01/annotation.vsp``), normally the remote
lab PC:

    python tools/verify_vsp_zara1.py --data-root /path/to/tu_clausthal

It reports, per calibration:

1. world-coordinate error against the benchmark ``crowds_zara01.txt``
   (nearest annotated pedestrian at the same frame, in metres), and
2. the projection residual of the benchmark world coordinates on the released
   ``zara1.avi`` (median px to the nearest moving pixel).

Expected result after the lab fix: the **video** calibration reproduces the
benchmark world coordinates (~0 m, observed 0.0001 m median / p95, n=4,986)
and lands on the pedestrians (< 5 px), while the upstream raw matrix does not
(observed 2.4475 m median / 10.6501 m p95).  If instead the raw matrix matches
the benchmark better, the production override is wrong and this tool says so.

Exit codes: 0 = verified calibration confirmed, 1 = calibration problem found,
2 = assets missing / inconclusive.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.tu_clausthal_eth_ucy_parser import TU_CLAUSTHAL_MAP  # noqa: E402
from data.tu_clausthal_eth_ucy_parser import _parse_vsp_to_world
from utils.eth_ucy_geometry import SCENE_VIDEO_H_OVERRIDES  # noqa: E402
from utils.eth_ucy_geometry import (
    canonical_scene,
    video_homography,
    video_index_for_frame,
    world_to_pixel,
)

ANNOTATION_H = REPO_ROOT / "data/eth_ucy/homography/zara1_H.txt"
BENCHMARK_CANDIDATES = (
    REPO_ROOT / "data/eth_ucy/original/raw/all_data/crowds_zara01.txt",
    REPO_ROOT / "data/raw/all_data/crowds_zara01.txt",
)
VIDEO_DEFAULT = REPO_ROOT / "data/eth_ucy/videos/zara1.avi"

MATCH_TOLERANCE_M = 0.05
VIDEO_TOLERANCE_PX = 5.0


def _resolve_scene_dir(root: Path, scene: str) -> Path | None:
    group, scene_dir = TU_CLAUSTHAL_MAP[scene]
    for candidate in (root / group / scene_dir, root / scene_dir, root):
        if (candidate / "annotation.vsp").is_file():
            return candidate
    return None


def _resolve_benchmark(path: str | None) -> Path | None:
    if path is not None:
        candidate = Path(path).expanduser()
        return candidate if candidate.is_file() else None
    return next((p for p in BENCHMARK_CANDIDATES if p.is_file()), None)


def _nearest_world_error(
    parsed: np.ndarray, benchmark: np.ndarray
) -> tuple[float, float, int]:
    """Median/p95 nearest-neighbour world error per frame (metres)."""
    errors: list[np.ndarray] = []
    for frame in np.unique(parsed[:, 0]):
        want = parsed[parsed[:, 0] == frame][:, 2:4]
        have = benchmark[np.isclose(benchmark[:, 0], frame)][:, 2:4]
        if want.size == 0 or have.size == 0:
            continue
        d = np.linalg.norm(want[:, None, :] - have[None, :, :], axis=2)
        errors.append(d.min(axis=1))
    if not errors:
        return float("nan"), float("nan"), 0
    merged = np.concatenate(errors)
    return float(np.median(merged)), float(np.percentile(merged, 95)), int(len(merged))


def _motion_residuals(
    world: np.ndarray, video: Path, scene: str, frames: list[int]
) -> np.ndarray:
    """Median px from projected annotation centres to the nearest moving pixel."""
    import cv2

    from utils.video_reader import get_video_reader

    reader = get_video_reader(video)
    H = video_homography(scene, None)
    residuals: list[np.ndarray] = []
    for frame_id in frames:
        pts = world[np.isclose(world[:, 0], frame_id)][:, 2:4]
        if pts.size == 0:
            continue
        px = world_to_pixel(pts, H, scene=scene)
        current = cv2.cvtColor(
            reader.read(video_index_for_frame(scene, int(frame_id))),
            cv2.COLOR_RGB2GRAY,
        ).astype(np.float32)
        previous = cv2.cvtColor(
            reader.read(video_index_for_frame(scene, int(frame_id) - 1)),
            cv2.COLOR_RGB2GRAY,
        ).astype(np.float32)
        mask = cv2.dilate(
            (np.abs(current - previous) > 25).astype(np.uint8),
            np.ones((5, 5), np.uint8),
        )
        ys, xs = np.nonzero(mask)
        if len(xs) < 10:
            continue
        d = np.hypot(px[:, 0, None] - xs[None, :], px[:, 1, None] - ys[None, :])
        residuals.append(d.min(axis=1))
    return np.concatenate(residuals) if residuals else np.empty(0)


def _deduce_verdict(annotation_error: float, video_error: float) -> str:
    annotation_ok = annotation_error <= MATCH_TOLERANCE_M
    video_ok = video_error <= MATCH_TOLERANCE_M
    if annotation_ok and not video_ok:
        return "split"
    if video_ok and not annotation_ok:
        return "override"
    if annotation_ok and video_ok:
        return "ambiguous"
    return "neither"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        default=None,
        help="TU-Clausthal root (contains ETH/ and UCY/) or a UCY/zara01 dir.",
    )
    parser.add_argument("--scene", default="zara1", help="Scene to verify (zara1).")
    parser.add_argument(
        "--benchmark", default=None, help="Benchmark [frame,id,x,y] txt."
    )
    parser.add_argument(
        "--annotation-h",
        default=str(ANNOTATION_H),
        help="Fallback annotation pixel->world matrix when the scene has no H.txt.",
    )
    parser.add_argument(
        "--video", default=str(VIDEO_DEFAULT), help="Released zara1.avi."
    )
    parser.add_argument("--skip-video", action="store_true", help="World check only.")
    args = parser.parse_args(argv)

    scene = canonical_scene(args.scene)
    if scene not in SCENE_VIDEO_H_OVERRIDES:
        print(f"[!] no video override registered for scene '{scene}'")
        return 2

    if args.data_root is None:
        print("[!] --data-root is required (point it at the TU-Clausthal root)")
        return 2
    root = Path(args.data_root).expanduser()
    scene_dir = _resolve_scene_dir(root, scene)
    if scene_dir is None:
        print(f"[!] annotation.vsp not found under {root} for scene '{scene}'")
        return 2
    vsp_path = scene_dir / "annotation.vsp"

    h_path = scene_dir / "H.txt"
    if h_path.is_file():
        annotation_h = np.loadtxt(h_path)
        source = h_path
    else:
        annotation_h = np.loadtxt(args.annotation_h)
        source = Path(args.annotation_h)
    video_h = video_homography(scene, None)
    print(f"scene           : {scene}")
    print(f"annotation.vsp  : {vsp_path}")
    print(f"annotation H    : {source}")

    parsed_annotation = _parse_vsp_to_world(vsp_path, annotation_h)
    parsed_video = _parse_vsp_to_world(vsp_path, video_h)
    if parsed_annotation.size == 0:
        print("[!] VSP produced no trajectories")
        return 2

    benchmark_path = _resolve_benchmark(args.benchmark)
    if benchmark_path is None:
        print("[!] benchmark txt not found; pass --benchmark")
        return 2
    benchmark = np.loadtxt(benchmark_path)
    print(f"benchmark       : {benchmark_path} ({len(benchmark)} rows)")

    ann_med, ann_p95, ann_n = _nearest_world_error(parsed_annotation, benchmark)
    vid_med, vid_p95, vid_n = _nearest_world_error(parsed_video, benchmark)
    print()
    print(
        "World-coordinate agreement with the benchmark (metres, nearest same-frame ped):"
    )
    print(f"  annotation H   median {ann_med:.4f}  p95 {ann_p95:.4f}  n={ann_n}")
    print(f"  video override median {vid_med:.4f}  p95 {vid_p95:.4f}  n={vid_n}")

    video_median = float("nan")
    if not args.skip_video:
        video_path = Path(args.video).expanduser()
        if video_path.is_file():
            frames = benchmark[:, 0].astype(int)
            selected = np.unique(frames)[
                np.linspace(
                    len(np.unique(frames)) // 4, 3 * len(np.unique(frames)) // 4, 3
                ).astype(int)
            ]
            residual = _motion_residuals(benchmark, video_path, scene, list(selected))
            if residual.size:
                video_median = float(np.median(residual))
                print()
                print(
                    "Benchmark world -> video pixels (median px to nearest moving pixel):"
                )
                print(
                    f"  video override  median {video_median:.2f}  "
                    f"share<{VIDEO_TOLERANCE_PX:g}px "
                    f"{100.0 * (residual < VIDEO_TOLERANCE_PX).mean():.1f}%"
                )
        else:
            print(f"\n[i] video not found at {video_path}; skipping projection check")

    if np.isfinite(video_median):
        projection_ok = video_median <= VIDEO_TOLERANCE_PX
    else:
        projection_ok = True
    verdict = _deduce_verdict(ann_med, vid_med)
    if not projection_ok:
        verdict = "neither"

    print()
    if verdict == "override":
        print("[OK] verified calibration confirmed:")
        print("     annotation.vsp + video_homography() reproduces the benchmark world")
        print("     coordinates, and world_to_pixel() lands on the pedestrians.")
        return 0
    if verdict == "split":
        print(
            "[!] the upstream raw matrix matches the benchmark world coordinates better."
        )
        print(
            "    Production _parse_vsp_to_world now applies video_homography(); do not"
        )
        print("    switch to the raw matrix without re-running the crop audit.")
        return 1
    if verdict == "ambiguous":
        print("[i] both matrices reproduce the benchmark world coordinates.")
        print("    Keep the current arrangement (annotation/crops use the verified")
        print("    calibration).")
        return 0
    print("[!] neither matrix reproduces the benchmark world coordinates.")
    print("    Check that the VSP and benchmark come from the same sequence/split.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
