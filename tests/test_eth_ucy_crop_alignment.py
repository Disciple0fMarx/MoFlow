"""Crop-alignment regression tests for the ETH/UCY agent-centric video branch.

The agent-centric encoder crops a fixed window around the *projected* pedestrian
centre, so a wrong homography silently trains the branch on background.  The
audit that motivated these tests measured, per scene, the distance in pixels
from each projected annotation centre to the nearest moving pixel:

* a pixel is "moving" when its grey level differs from the previous frame by
  more than 25 levels (then dilated by 5x5), and
* the metric is the median distance over the deterministic sample below.

Healthy scenes sit below 2 px; the upstream ``zara1`` matrix sat at 40.8 px
because it is the ``zara2`` calibration mis-shipped under the ``zara1`` name.
``utils.eth_ucy_geometry.SCENE_VIDEO_H_OVERRIDES`` fixes that for the
world -> video direction only (see ``tools/verify_vsp_zara1.py`` for the
annotation -> world direction, which must stay on the raw ``H.txt``).

These tests skip when the native videos / raw annotations are unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from utils.eth_ucy_geometry import SCENE_RESOLUTIONS  # noqa: E402
from utils.eth_ucy_geometry import (
    SCENE_VIDEO_H_OVERRIDES,
    scene_resolution,
    video_homography,
    video_index_for_frame,
    world_to_pixel,
)
from utils.video_reader import get_video_reader  # noqa: E402

REPO = _REPO_ROOT
RAW_DIR = REPO / "data" / "eth_ucy" / "original" / "raw" / "all_data"
H_DIR = REPO / "data" / "eth_ucy" / "homography"
VIDEO_DIR = REPO / "data" / "eth_ucy" / "videos"

CANONICAL_SEQUENCES = {
    "eth": "biwi_eth",
    "hotel": "biwi_hotel",
    "univ": "students003",
    "zara1": "crowds_zara01",
    "zara2": "crowds_zara02",
}

#: Median projected-centre residual must stay under this many pixels.
MAX_MEDIAN_RESIDUAL_PX = 5.0
#: A wrongly calibrated scene (the old zara1) sits far above this.
WRONG_CALIBRATION_RESIDUAL_PX = 20.0
#: Grey-level difference that counts as motion between consecutive frames.
MOTION_THRESHOLD = 25
#: Frames sampled per scene, at 1/4, 1/2 and 3/4 of the sequence.
SAMPLES_PER_SCENE = 3


def _require_assets() -> None:
    missing = [p for p in (RAW_DIR, H_DIR, VIDEO_DIR) if not p.is_dir()]
    if missing:
        pytest.skip(f"ETH/UCY assets missing: {missing}")


def _load_annotations(scene: str) -> np.ndarray:
    return np.loadtxt(RAW_DIR / f"{CANONICAL_SEQUENCES[scene]}.txt")


def _load_annotation_h(scene: str) -> np.ndarray:
    """Raw ``H.txt`` (annotation pixels -> world metres) for a scene."""
    return np.loadtxt(H_DIR / f"{scene}_H.txt")


def _sample_frames(frames: np.ndarray, count: int = SAMPLES_PER_SCENE) -> list[int]:
    """Deterministic interior samples so every frame has a predecessor."""
    unique = np.unique(frames.astype(int))
    if unique.size < 2:
        return []
    idx = np.linspace(unique.size // 4, 3 * unique.size // 4, count).astype(int)
    return [int(unique[i]) for i in idx]


def _project_with_matrix(world: np.ndarray, H: np.ndarray, scene: str) -> np.ndarray:
    """Reference projection that bypasses :func:`world_to_pixel` overrides."""
    width, height = scene_resolution(scene)
    homog = np.hstack([world[:, :2], np.ones((len(world), 1))])
    proj = homog @ np.linalg.inv(np.asarray(H, dtype=np.float64)).T
    a = proj[:, 0] / proj[:, 2]
    b = proj[:, 1] / proj[:, 2]
    if scene in ("eth", "hotel"):
        return np.column_stack([b, a])
    return np.column_stack([a + width / 2.0, height / 2.0 - b])


def _motion_mask(reader, scene: str, frame_id: int) -> np.ndarray:
    current = cv2.cvtColor(
        reader.read(video_index_for_frame(scene, int(frame_id))), cv2.COLOR_RGB2GRAY
    ).astype(np.float32)
    previous = cv2.cvtColor(
        reader.read(video_index_for_frame(scene, int(frame_id) - 1)), cv2.COLOR_RGB2GRAY
    ).astype(np.float32)
    diff = np.abs(current - previous)
    return cv2.dilate(
        (diff > MOTION_THRESHOLD).astype(np.uint8), np.ones((5, 5), np.uint8)
    )


def _residuals(
    scene: str,
    pixels_for_frame: Callable[[int], np.ndarray | None],
    frames: list[int],
) -> np.ndarray:
    """Distances from projected centres to the nearest moving pixel."""
    reader = get_video_reader(VIDEO_DIR / f"{scene}.avi")
    residuals: list[np.ndarray] = []
    for frame_id in frames:
        px = pixels_for_frame(frame_id)
        if px is None or len(px) == 0:
            continue
        width, height = SCENE_RESOLUTIONS[scene]
        inside = (
            (px[:, 0] >= 0) & (px[:, 0] < width) & (px[:, 1] >= 0) & (px[:, 1] < height)
        )
        px = px[inside]
        if len(px) == 0:
            continue
        mask = _motion_mask(reader, scene, frame_id)
        ys, xs = np.nonzero(mask)
        if len(xs) < 10:
            continue
        dist = np.hypot(px[:, 0, None] - xs[None, :], px[:, 1, None] - ys[None, :])
        residuals.append(dist.min(axis=1))
    return np.concatenate(residuals) if residuals else np.empty(0)


@pytest.mark.parametrize("scene", list(CANONICAL_SEQUENCES))
def test_projected_centres_land_on_moving_pedestrians(scene: str) -> None:
    """Every scene's production projection must centre on moving people."""
    _require_assets()
    data = _load_annotations(scene)
    H = _load_annotation_h(scene)
    player = get_video_reader(VIDEO_DIR / f"{scene}.avi")
    frames = [
        f
        for f in _sample_frames(data[:, 0])
        if 0 <= video_index_for_frame(scene, f) < player.frame_count
    ]

    def pixels_for_frame(frame_id: int) -> np.ndarray | None:
        rows = data[data[:, 0].astype(int) == int(frame_id)]
        if len(rows) == 0:
            return None
        return world_to_pixel(rows[:, 2:4], H, scene=scene)

    residual = _residuals(scene, pixels_for_frame, frames)
    if residual.size == 0:
        pytest.skip(f"no decodable motion frames for scene '{scene}'")

    median = float(np.median(residual))
    share = float((residual < MAX_MEDIAN_RESIDUAL_PX).mean())
    assert median < MAX_MEDIAN_RESIDUAL_PX, (
        f"{scene}: median crop-centre residual {median:.2f} px "
        f"(share < {MAX_MEDIAN_RESIDUAL_PX:g} px: {100 * share:.0f}%). "
        "Check the world->pixel homography / SCENE_VIDEO_H_OVERRIDES."
    )


@pytest.mark.parametrize("scene", ["zara1"])
def test_zara1_override_is_used_and_raw_matrix_is_wrong(scene: str) -> None:
    """The zara1 crop path must use the override, not the raw H.txt.

    The raw file is the upstream annotation calibration and is deliberately
    wrong for the released video.  This test pins both halves of that split:
    the production projection is well aligned, and the raw file is not.
    """
    _require_assets()
    assert scene in SCENE_VIDEO_H_OVERRIDES, "zara1 override disappeared"
    raw_H = _load_annotation_h(scene)
    assert not np.allclose(raw_H, SCENE_VIDEO_H_OVERRIDES[scene]), (
        "zara1_H.txt was replaced by the video override; the upstream "
        "annotation matrix must stay intact for annotation.vsp parsing"
    )

    data = _load_annotations(scene)
    frames = _sample_frames(data[:, 0])
    player = get_video_reader(VIDEO_DIR / f"{scene}.avi")
    frames = [
        f for f in frames if 0 <= video_index_for_frame(scene, f) < player.frame_count
    ]

    def rows(frame_id: int) -> np.ndarray | None:
        selected = data[data[:, 0].astype(int) == int(frame_id)]
        return selected[:, 2:4] if len(selected) else None

    def production(frame_id: int) -> np.ndarray | None:
        world = rows(frame_id)
        return None if world is None else world_to_pixel(world, raw_H, scene=scene)

    def raw_matrix(frame_id: int) -> np.ndarray | None:
        world = rows(frame_id)
        return None if world is None else _project_with_matrix(world, raw_H, scene)

    good = _residuals(scene, production, frames)
    bad = _residuals(scene, raw_matrix, frames)
    if good.size == 0 or bad.size == 0:
        pytest.skip("no decodable zara1 motion frames")

    assert (
        float(np.median(good)) < MAX_MEDIAN_RESIDUAL_PX
    ), f"zara1 override residual {np.median(good):.2f} px is too high"
    assert float(np.median(bad)) > WRONG_CALIBRATION_RESIDUAL_PX, (
        f"raw zara1_H.txt unexpectedly aligned ({np.median(bad):.2f} px); "
        "the override may no longer be needed, re-run the audit before "
        "removing it"
    )


def test_parse_vsp_to_world_uses_zara1_video_homography(tmp_path: Path) -> None:
    """``annotation.vsp`` parsing must route zara1 through ``video_homography``.

    The lab check showed the upstream raw matrix gives a 2.4475 m median world
    error against ``crowds_zara01.txt`` while the video calibration matches to
    0.0001 m.  This test pins the code path without needing ``annotation.vsp``
    from the dataset: a synthetic two-point spline is parsed with the raw
    matrix and with the override, and production (``scene="zara1"``) must match
    the override.
    """
    from data.tu_clausthal_eth_ucy_parser import _parse_vsp_to_world

    h_path = H_DIR / "zara1_H.txt"
    if not h_path.is_file():
        pytest.skip(f"missing homography: {h_path}")
    raw_H = np.loadtxt(h_path)

    vsp_path = tmp_path / "annotation.vsp"
    vsp_path.write_text(
        "- Num of control points: 2\n" "100.0 200.0 1 0\n" "140.0 220.0 21 0\n",
        encoding="utf-8",
    )

    via_scene = _parse_vsp_to_world(vsp_path, raw_H, scene="zara1")
    via_override = _parse_vsp_to_world(vsp_path, video_homography("zara1", raw_H))
    via_raw = _parse_vsp_to_world(vsp_path, raw_H)

    assert via_scene.size > 0
    assert np.allclose(
        via_scene, via_override
    ), "_parse_vsp_to_world(scene='zara1') did not use video_homography"
    assert not np.allclose(
        via_scene, via_raw
    ), "raw zara1_H.txt should not reproduce the override world coordinates"
