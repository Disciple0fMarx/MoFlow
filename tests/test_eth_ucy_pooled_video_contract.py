"""Tests for the unified SDD-parity pooled global-video contract."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import data.dataloader_eth_ucy as dataloader
from data.dataloader_eth_ucy import ETHDataset, pool_video_window, seq_collate_eth
from fm_eth import apply_diversity_params
from models.context_encoder.eth_encoder import ETHEncoder
from scripts.run_eth_ucy_loso_matrix import _artifact_variant, _suffix
from utils.config import Config
from utils.eth_ucy_geometry import annotation_step
from video_encoder.sdd_adapter import temporal_smooth

_BOUNDS = dict(
    past_traj_min=-10.254,
    past_traj_max=17.144,
    fut_traj_min=-11.598,
    fut_traj_max=10.603,
)


def _cfg(video_mode: str, features_root: Path, pool: bool = True, sigma: float = 0.0):
    ctx = SimpleNamespace(
        USE_VIDEO=video_mode != "off",
        USE_AGENT_VIDEO=False,
        AGENT_CROP_SIZE=[8, 8],
        AGENTS=1,
        VIDEO_MODE=video_mode,
        VIDEO_FEATURES_ROOT=str(features_root),
        VIDEO_DIM_RAW=512,
        VIDEO_DIM=32,
        PAST_FRAMES=8,
        TRAJ_CHANNELS=6,
        FULL_VIDEO_POOL=pool,
        VIDEO_SMOOTH_SIGMA=sigma,
    )
    cfg = SimpleNamespace(
        past_frames=8,
        future_frames=12,
        agents=1,
        rotate=False,
        data_norm="min_max",
        VIDEO_MODE=video_mode,
        MODEL=SimpleNamespace(CONTEXT_ENCODER=ctx, MODEL_OUT_DIM=24),
        **_BOUNDS,
    )
    return cfg


def _make_dataset(tmp_path: Path, monkeypatch, mode: str, pool=True, sigma=0.0):
    features_root = tmp_path / "features"
    features_root.mkdir(parents=True, exist_ok=True)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    start_frame = 100
    ids = np.asarray(
        [start_frame + i * annotation_step("eth") for i in range(8)], dtype=np.int64
    )
    feats = np.random.default_rng(7).normal(size=(8, 512)).astype(np.float32)
    np.save(features_root / "eth.npy", feats)
    pd.DataFrame(
        {
            "scene": ["eth"] * len(ids),
            "frame_id": ids,
            "path": [f"eth/{fid}.npy" for fid in ids],
            "row_idx": np.arange(len(ids)),
        }
    ).to_parquet(features_root / "eth.manifest.parquet")

    window = np.zeros((1, 20, 2), dtype=np.float32)
    split = {
        "windows": window,
        "start_frames": np.asarray([start_frame], dtype=np.int64),
        "ped_ids": np.asarray([1], dtype=np.int64),
        "scenes": np.asarray(["eth"], dtype=object),
    }
    monkeypatch.setattr(
        dataloader, "load_loso_windows", lambda **_: {"train": split, "test": split}
    )
    monkeypatch.setattr(
        dataloader, "load_scene_data", lambda *_a, **_k: {"H": np.eye(3)}
    )

    cfg = _cfg(mode, features_root, pool=pool, sigma=sigma)
    dset = ETHDataset(
        cfg,
        training=False,
        data_dir=str(data_dir),
        subset="eth",
        rotate_time_frame=0,
        type="original",
        video_mode=mode,
    )
    return dset, feats


def test_pool_video_window_is_exact_sdd_temporal_pooling():
    window = np.random.default_rng(11).normal(size=(8, 512)).astype(np.float32)
    for sigma in (0.0, 1.0, 2.0):
        pooled = pool_video_window(window, sigma=sigma)
        expected = temporal_smooth(window, sigma=sigma).mean(axis=0, dtype=np.float32)
        assert pooled.shape == (512,)
        assert pooled.dtype == np.float32
        assert np.array_equal(pooled, np.ascontiguousarray(expected, dtype=np.float32))


def test_full_mode_emits_sdd_pooled_b512_and_static_off_stay_legacy(
    tmp_path: Path, monkeypatch
):
    full, feats = _make_dataset(tmp_path, monkeypatch, "full")
    assert full.z_video_global.shape == (1, 512)
    expected = temporal_smooth(feats, sigma=0.0).mean(axis=0, dtype=np.float32)
    assert np.allclose(full.z_video_global[0].numpy(), expected, atol=1e-6)
    batch = seq_collate_eth([full[0]])
    assert batch["z_video_global"].shape == (1, 512)

    smoothed, feats_s = _make_dataset(
        tmp_path / "smooth", monkeypatch, "full", sigma=1.0
    )
    expected_s = temporal_smooth(feats_s, sigma=1.0).mean(axis=0, dtype=np.float32)
    assert np.allclose(smoothed.z_video_global[0].numpy(), expected_s, atol=1e-6)

    static, _ = _make_dataset(tmp_path / "static", monkeypatch, "static")
    assert static.z_video_global.shape == (1, 8, 512)
    tiled = static.z_video_global[0].numpy()
    assert np.array_equal(tiled, np.repeat(tiled[:1], 8, axis=0))
    assert seq_collate_eth([static[0]])["z_video_global"].shape == (1, 8, 512)

    off, _ = _make_dataset(tmp_path / "off", monkeypatch, "off")
    assert off.z_video_global is None
    assert off.cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO is False
    assert "z_video_global" not in seq_collate_eth([off[0]])


def test_encoder_broadcasts_pooled_video_after_projection():
    cfg = Config(str(_REPO_ROOT / "cfg" / "eth_ucy" / "cor_fm.yml"), "pooled_encoder")
    ctx_cfg = cfg.MODEL.CONTEXT_ENCODER
    ctx_cfg.AGENTS = 1
    encoder = ETHEncoder(ctx_cfg, use_pre_norm=False).eval()
    past_traj = torch.randn(2, 1, 8, 6)
    z_video = torch.randn(2, ctx_cfg.VIDEO_DIM_RAW)

    with torch.inference_mode():
        out = encoder(past_traj, z_video)
    assert out.shape == (2, 1, ctx_cfg.D_MODEL)
    assert encoder.video_proj.in_features == 512
    assert encoder.video_proj.out_features == ctx_cfg.VIDEO_DIM


def test_diversity_flags_stamp_sdd_parity_values():
    cfg = Config(str(_REPO_ROOT / "cfg" / "eth_ucy" / "cor_fm.yml"), "diversity")
    assert cfg.OPTIMIZATION.LOSS_WEIGHTS["div"] == 0.0

    patched, tag = apply_diversity_params(
        SimpleNamespace(diversity_weight=0.1, diversity_margin=0.25), cfg, "_base"
    )
    assert patched.OPTIMIZATION.LOSS_WEIGHTS["div"] == 0.1
    assert patched.OPTIMIZATION.DIVERSITY_MARGIN == 0.25
    assert "div0.1" in tag

    fresh = Config(str(_REPO_ROOT / "cfg" / "eth_ucy" / "cor_fm.yml"), "diversity")
    unchanged, tag = apply_diversity_params(
        SimpleNamespace(diversity_weight=None, diversity_margin=None), fresh, "_base"
    )
    assert unchanged.OPTIMIZATION.LOSS_WEIGHTS["div"] == 0.0
    assert tag == "_base"


def test_matrix_selection_namespaces_gate_artifacts():
    selected = SimpleNamespace(
        variant="pooled_div",
        scenes=("zara2", "eth"),
        modes=("full",),
        diversity_weight=0.1,
        diversity_margin=0.25,
    )
    assert _artifact_variant(selected) == "pooled_div"
    assert _suffix(_artifact_variant(selected)) == "_pooled_div"

    selected.variant = ""
    assert _artifact_variant(selected) == "selected"
    assert _suffix(_artifact_variant(selected)) == "_selected"

    selected.scenes = ("eth", "hotel", "univ", "zara1", "zara2")
    selected.modes = ("off", "static", "full")
    assert _artifact_variant(selected) == ""
    assert _suffix(_artifact_variant(selected)) == ""


def test_remote_pipeline_script_exposes_gate_flags():
    script = (_REPO_ROOT / "scripts" / "run_remote_fullframe_pipeline.sh").read_text(
        encoding="utf-8"
    )
    for flag in (
        "--scenes",
        "--modes",
        "--variant",
        "--diversity-weight",
        "--gate",
        "tools/eval_eth_phase0.py",
    ):
        assert flag in script
