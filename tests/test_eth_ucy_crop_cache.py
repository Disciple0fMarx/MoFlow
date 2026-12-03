"""Parity and strictness tests for the persistent ETH/UCY agent-crop cache.

The cache exists purely to remove AVI decode cost from training, so it must be
*bit-exact*: a cached crop has to be element-wise identical to the crop the
online ``ETHDataset`` path extracts from ``video.avi``.  The tests here pin that
invariant down at three levels:

1. ``crop_agents_window`` (shared geometry) reproduces the exact ``uint8``
   window that was written to the memmap, byte for byte.
2. ``ETHDataset._init_agent_crop_cache`` refuses an incompatible cache
   (rotation, crop-size mismatch) and rejects a split with missing keys.
3. On a machine with the strict TU-Clausthal tree, the real ``eth`` / ``zara1``
   / ``zara2`` videos replay identically through the online and cached paths.

The synthetic test runs everywhere (no dataset required); the real-data test
skips when the strict root is unavailable.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.dataloader_eth_ucy import ETHDataset  # noqa: E402
from utils.agent_crops import AgentCropCacheError  # noqa: E402
from utils.agent_crops import (
    crop_agents_window,
    load_scene_cache,
    to_float_crops,
)
from utils.eth_ucy_geometry import observed_frame_ids  # noqa: E402
from utils.eth_ucy_geometry import (
    video_index_for_frame,
    world_to_pixel,
)
from utils.video_reader import get_video_reader  # noqa: E402
from video_encoder.scripts.build_ethucy_crop_cache import (  # noqa: E402
    CropItem,
    build_scene_crops,
    scene_items,
)

SCENE = "zara2"
CROP = (96, 96)
H_PATH = _REPO_ROOT / "data" / "eth_ucy" / "homography" / "zara2_H.txt"


def _write_video(path: Path, n_frames: int, size=(720, 576)) -> Path:
    """Write a deterministic MJPG AVI so online and cached decode the same bytes."""
    width, height = size
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (width, height)
    )
    assert writer.isOpened(), f"Could not open VideoWriter for {path}"
    try:
        row = np.arange(width, dtype=np.uint16)[None, :, None]
        col = np.arange(height, dtype=np.uint16)[:, None, None]
        for i in range(n_frames):
            img = ((row * 7 + col * 3 + i * 5) % 256).astype(np.uint8)
            writer.write(np.repeat(img, 3, axis=2))
    finally:
        writer.release()
    return path


def _items(start_frames=(0, 10, 20), ped_ids=(1, 2, 3)) -> list[CropItem]:
    items = []
    for start, ped in zip(start_frames, ped_ids):
        steps = np.arange(8, dtype=np.float64)
        xy = np.stack([8.0 + 0.2 * steps, 8.0 + 0.1 * steps], axis=1)
        items.append(CropItem(start_frame=int(start), ped_id=int(ped), world_xy=xy))
    return sorted(items, key=lambda it: (it.start_frame, it.ped_id, it.agent_slot))


def _build_synthetic_cache(tmp_path: Path):
    """Build a tiny cache for scene ``zara2`` from a synthetic AVI."""
    video_dir = tmp_path / "videos"
    video_path = _write_video(video_dir / f"{SCENE}.avi", n_frames=140)
    homography = np.loadtxt(H_PATH)
    items = _items()
    out_dir = tmp_path / "cache" / SCENE
    manifest = build_scene_crops(
        items,
        scene=SCENE,
        video_path=video_path,
        homography=homography,
        crop_size=CROP,
        out_dir=out_dir,
        video_dir=video_dir,
    )
    return out_dir, video_path, homography, items, manifest


def _fake_dataset(
    cache_dir: Path,
    video_path: Path,
    homography: np.ndarray,
    items: list[CropItem],
    *,
    rotate: bool = False,
    crop_size=CROP,
    frame_ids=None,
    ped_ids=None,
) -> ETHDataset:
    """Construct just enough ETHDataset state to exercise cache validation."""
    dset = ETHDataset.__new__(ETHDataset)
    dset.crop_cache_dir = str(cache_dir.parent)
    dset.use_agent_video = True
    dset.rotate = bool(rotate)
    dset.rotate_aug = bool(rotate)
    dset.agent_crop_size = list(crop_size)
    dset.cfg = SimpleNamespace(past_frames=8)
    dset.data_dir = str(video_path.parent)
    dset.video_dir = str(video_path.parent)
    dset.homography_dir = None
    dset.scene_H = {SCENE: homography}
    dset.frame_ids = np.asarray(
        frame_ids if frame_ids is not None else [it.start_frame for it in items],
        dtype=np.int64,
    )
    dset.ped_ids = np.asarray(
        ped_ids if ped_ids is not None else [it.ped_id for it in items],
        dtype=np.int64,
    )
    dset.scene_by_sample = np.asarray([SCENE] * len(dset.frame_ids), dtype=object)
    return dset


def _online_crops(video_path: Path, homography: np.ndarray, item: CropItem):
    """Exactly the online ``ETHDataset`` crop computation for one window."""
    reader = get_video_reader(str(video_path))
    width, height = reader.size
    frame_ids = observed_frame_ids(item.start_frame, SCENE, 8)
    pixels = world_to_pixel(
        np.asarray(item.world_xy, dtype=np.float64),
        homography,
        scene=SCENE,
        target_res=(width, height),
    ).reshape(1, 8, 2)
    crops = crop_agents_window(
        lambda fid: reader.read(video_index_for_frame(SCENE, fid), color="rgb"),
        pixels,
        frame_ids,
        CROP,
        expected_size=(width, height),
    )
    return to_float_crops(crops)


def test_cached_crops_are_bit_exact_to_online(tmp_path: Path) -> None:
    cache_dir, video_path, homography, items, manifest = _build_synthetic_cache(
        tmp_path
    )
    crops, index = load_scene_cache(
        cache_dir,
        scene=SCENE,
        crop_size=CROP,
        past_frames=8,
        stride=10,
        rotate=False,
        rotate_time_frame=0,
        video_path=video_path,
        homography=homography,
    )
    assert int(manifest["num_samples"]) == len(items)
    for item in items:
        row = index[(item.start_frame, item.ped_id, 0)]
        cached = to_float_crops(crops[row])
        online = _online_crops(video_path, homography, item)[0]
        assert cached.shape == online.shape == (8, 3, *CROP)
        assert torch.equal(cached, online), (
            f"cached crop differs from online decode for "
            f"(start={item.start_frame}, ped={item.ped_id})"
        )


def test_cache_refuses_rotation(tmp_path: Path) -> None:
    cache_dir, video_path, homography, items, _ = _build_synthetic_cache(tmp_path)
    dset = _fake_dataset(cache_dir, video_path, homography, items, rotate=True)
    with pytest.raises(AgentCropCacheError, match="rotate"):
        dset._init_agent_crop_cache()


def test_cache_rejects_crop_size_mismatch(tmp_path: Path) -> None:
    cache_dir, video_path, homography, items, _ = _build_synthetic_cache(tmp_path)
    dset = _fake_dataset(cache_dir, video_path, homography, items, crop_size=(64, 64))
    with pytest.raises(AgentCropCacheError, match="crop_size"):
        dset._init_agent_crop_cache()


def test_cache_rejects_missing_key(tmp_path: Path) -> None:
    cache_dir, video_path, homography, items, _ = _build_synthetic_cache(tmp_path)
    dset = _fake_dataset(
        cache_dir,
        video_path,
        homography,
        items,
        frame_ids=[it.start_frame for it in items] + [9990],
        ped_ids=[it.ped_id for it in items] + [4242],
    )
    with pytest.raises(AgentCropCacheError, match="missing"):
        dset._init_agent_crop_cache()


def test_cache_opens_for_matching_split(tmp_path: Path) -> None:
    cache_dir, video_path, homography, items, _ = _build_synthetic_cache(tmp_path)
    dset = _fake_dataset(cache_dir, video_path, homography, items)
    dset._init_agent_crop_cache()
    assert set(dset._crop_caches) == {SCENE}


def test_cached_extraction_matches_online_tensor(tmp_path: Path) -> None:
    cache_dir, video_path, homography, items, _ = _build_synthetic_cache(tmp_path)
    dset = _fake_dataset(cache_dir, video_path, homography, items)
    dset._init_agent_crop_cache()
    for item in items:
        dset.current_scene = SCENE
        dset.current_ped_id = item.ped_id
        cached = dset._extract_agent_crops(
            torch.zeros(1, 8, 6),
            start_frame=item.start_frame,
            scene=SCENE,
        )
        online = _online_crops(video_path, homography, item)
        assert cached.shape == online.shape == (1, 8, 3, *CROP)
        assert torch.equal(cached, online)


# ---------------------------------------------------------------------------
# Real-data parity (skips unless the strict TU-Clausthal tree is present)
# ---------------------------------------------------------------------------
def _strict_root():
    from data.tu_clausthal_eth_ucy_parser import find_tu_clausthal_root

    try:
        return find_tu_clausthal_root(None)
    except FileNotFoundError:
        pytest.skip("Strict TU-Clausthal dataset root is unavailable")


@pytest.mark.parametrize("scene", ["eth", "zara1", "zara2"])
def test_real_scene_cached_matches_online(tmp_path: Path, scene: str) -> None:
    root = _strict_root()
    items, homography, video_path = scene_items(
        root, scene, past_frames=8, future_frames=12
    )
    chosen = sorted(items, key=lambda it: (it.start_frame, it.ped_id, it.agent_slot))[
        :3
    ]
    out_dir = tmp_path / scene
    build_scene_crops(
        chosen,
        scene=scene,
        video_path=video_path,
        homography=homography,
        crop_size=CROP,
        out_dir=out_dir,
    )
    crops, index = load_scene_cache(
        out_dir,
        scene=scene,
        crop_size=CROP,
        past_frames=8,
        stride=10,
        rotate=False,
        rotate_time_frame=0,
        video_path=video_path,
        homography=homography,
    )
    reader = get_video_reader(str(video_path))
    width, height = reader.size
    for item in chosen:
        row = index[(item.start_frame, item.ped_id, 0)]
        frame_ids = observed_frame_ids(item.start_frame, scene, 8)
        pixels = world_to_pixel(
            np.asarray(item.world_xy, dtype=np.float64),
            homography,
            scene=scene,
            target_res=(width, height),
        ).reshape(1, 8, 2)
        online = to_float_crops(
            crop_agents_window(
                lambda fid: reader.read(video_index_for_frame(scene, fid), color="rgb"),
                pixels,
                frame_ids,
                CROP,
                expected_size=(width, height),
            )
        )[0]
        cached = to_float_crops(crops[row])
        assert torch.equal(cached, online), (
            f"{scene}: cached crop differs for "
            f"(start={item.start_frame}, ped={item.ped_id})"
        )
