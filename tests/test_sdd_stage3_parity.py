from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.agent_crop_window import (
    SDD_CACHE_CROPS,
    SDD_CACHE_KEYS,
    SDD_CACHE_MANIFEST,
    SDD_CACHE_VALID,
    SDD_CROP_CACHE_FORMAT,
    SDDAgentWindowDataset,
    _make_key_array,
    _scene_digest,
)
from fm_sdd_agent import (
    SDDAgentCentricDataset,
    build_network,
    build_provenance,
    parse_args,
)
from utils.config import Config


class FakeWindows:
    """Minimal SDDWindowIndex-like object for synthetic cache/loader tests."""

    def __init__(self, scene="bookstore", video_id="video0", n=4):
        self._scene = scene
        self._video = video_id
        self.rows = np.zeros(
            n,
            dtype=[
                ("scene_idx", np.uint8),
                ("video_idx", np.uint16),
                ("track_id", np.int32),
                ("anchor_frame", np.int32),
                ("scene", "S16"),
                ("video_id", "S16"),
            ],
        )
        for i in range(n):
            self.rows[i]["scene_idx"] = 0
            self.rows[i]["video_idx"] = 0
            self.rows[i]["track_id"] = 100 + i
            self.rows[i]["anchor_frame"] = 7 + i  # past ids [i .. 7+i]
            self.rows[i]["scene"] = scene.encode()
            self.rows[i]["video_id"] = video_id.encode()
        self.scenes = [scene]
        self.videos = [[video_id]]

    def __len__(self):
        return int(self.rows.shape[0])

    def scene_id(self, i):
        return self._scene

    def video_id(self, i):
        return self._video

    def anchor_frame(self, i):
        return int(self.rows["anchor_frame"][i])

    def track_id(self, i):
        return int(self.rows["track_id"][i])

    def past_frame_ids(self, i):
        a = self.anchor_frame(i)
        return np.arange(a - 7, a + 1, dtype=np.int32)

    def future_frame_ids(self, i):
        a = self.anchor_frame(i)
        return np.arange(a + 1, a + 13, dtype=np.int32)


def _write_sdd_crop_cache(cache_root: Path, windows: FakeWindows, crop_size=16, obs_frames=8):
    scene = windows.scene_id(0)
    scene_dir = cache_root / scene
    scene_dir.mkdir(parents=True, exist_ok=True)
    rows = windows.rows
    n = len(rows)
    crops = np.arange(n * obs_frames * 3 * crop_size * crop_size, dtype=np.uint8).reshape(
        n, obs_frames, 3, crop_size, crop_size
    )
    valid = np.ones((n,), dtype=np.uint8)
    np.save(scene_dir / SDD_CACHE_KEYS, _make_key_array(rows))
    np.memmap(scene_dir / SDD_CACHE_CROPS, dtype=np.uint8, mode="w+", shape=crops.shape)[:] = crops
    np.memmap(scene_dir / SDD_CACHE_VALID, dtype=np.uint8, mode="w+", shape=valid.shape)[:] = valid
    manifest = {
        "format": SDD_CROP_CACHE_FORMAT,
        "scene": scene,
        "crop_size": crop_size,
        "obs_frames": obs_frames,
        "padding": 0,
        "drop_lost": False,
        "num_samples": n,
        "dtype": "uint8",
        "crops_file": SDD_CACHE_CROPS,
        "keys_file": SDD_CACHE_KEYS,
        "valid_file": SDD_CACHE_VALID,
        "window_index_sha256": _scene_digest(scene, rows),
        "sdd_root": "/fake/sdd",
    }
    (scene_dir / SDD_CACHE_MANIFEST).write_text(json.dumps(manifest))
    return crops


def _minimal_cfg(video_mode="off"):
    cfg = Config("cfg/sdd/cor_fm.yml", "")
    cfg.device = "cpu"
    cfg.data_norm = "min_max"
    cfg.past_traj_min = -1.0
    cfg.past_traj_max = 1.0
    cfg.fut_traj_min = -1.0
    cfg.fut_traj_max = 1.0
    cfg.sampling_steps = 2
    cfg.t_schedule = "uniform"
    cfg.fm_wrapper = "direct"
    cfg.fm_rew_sqrt = False
    cfg.fm_in_scaling = False
    cfg.drop_method = "None"
    cfg.drop_logi_k = 20.0
    cfg.drop_logi_m = 0.5
    cfg.tied_noise = False
    cfg.LOSS_NN_MODE = "agent"
    cfg.LOSS_REG_REDUCTION = "mean"
    cfg.LOSS_REG_SQUARED = False
    cfg.LOSS_VELOCITY = False
    cfg.OPTIMIZATION.NUM_EPOCHS = 1
    cfg.train_batch_size = 2
    cfg.test_batch_size = 2
    cfg.OPTIMIZATION.LR = 1e-4
    cfg.OPTIMIZATION.WEIGHT_DECAY = 0.0
    cfg.OPTIMIZATION.LOSS_WEIGHTS["div"] = 0.1
    cfg.OPTIMIZATION.DIVERSITY_MARGIN = 0.25

    ctx = cfg.MODEL.CONTEXT_ENCODER
    ctx.VIDEO_MODE = video_mode
    ctx.USE_VIDEO = video_mode != "off"
    ctx.USE_AGENT_VIDEO = True
    ctx.USE_TRI_MODAL_FUSION = True
    ctx.USE_CAUSAL_TEMPORAL_FUSION = True
    ctx.AGENT_ENCODER_TYPE = "compact"  # no pretrained weights download
    ctx.AGENT_CROP_SIZE = [16, 16]
    ctx.VIDEO_DIM_RAW = 512
    ctx.VIDEO_DIM = 32
    ctx.PAST_FRAMES = 8
    ctx.SDD_ROOT = "/fake/sdd"
    ctx.HELD_OUT_SCENE = "bookstore"
    ctx.VIDEO_FEATURES_ROOT = "features/resnet18"
    return cfg


def test_sdd_crop_cache_memmap_roundtrip(tmp_path: Path):
    windows = FakeWindows(n=3)
    expected = _write_sdd_crop_cache(tmp_path / "cache", windows, crop_size=16, obs_frames=8)

    ds = SDDAgentWindowDataset(
        sdd_root=None,
        windows=windows,
        crop_size=16,
        obs_frames=8,
        padding=0,
        drop_lost=False,
        cache_dir=tmp_path / "cache",
    )
    assert len(ds) == 3
    for i in range(len(ds)):
        crops, valid = ds[i]
        assert valid is True
        assert crops.shape == (8, 3, 16, 16)
        np.testing.assert_array_equal(np.asarray(crops), expected[i])


def test_stage3_parity_cli_flags():
    args = parse_args.__wrapped__() if hasattr(parse_args, "__wrapped__") else None
    # parse via argv
    import argparse as _ap
    # simulate parse
    old = sys.argv
    try:
        sys.argv = [
            "fm_sdd_agent.py",
            "--cfg", "cfg/sdd/cor_fm.yml",
            "--held_out_scene", "coupa",
            "--global_video_mode", "full",
            "--video_features_root", "features/resnet18",
            "--crop_cache_dir", "cache/sdd_crops_96",
            "--eval_batch_size", "64",
            "--diversity-weight", "0.2",
            "--diversity-margin", "0.3",
            "--exp_name", "myexp",
            "--eval_only",
            "--use_causal_temporal_fusion_flag_placeholder_ignored",  # not a real flag
        ]
    except Exception:
        pass
    finally:
        sys.argv = old

    # direct parse with known args
    p = parse_args
    # call by constructing argv through monkeypatch-like approach
    old = sys.argv
    try:
        sys.argv = [
            "fm_sdd_agent.py",
            "--cfg", "cfg/sdd/cor_fm.yml",
            "--held_out_scene", "coupa",
            "--global_video_mode", "full",
            "--video_features_root", "features/resnet18",
            "--crop_cache_dir", "cache/sdd_crops_96",
            "--eval_batch_size", "64",
            "--diversity-weight", "0.2",
            "--diversity-margin", "0.3",
            "--exp_name", "myexp",
            "--eval_only",
        ]
        args = parse_args()
    finally:
        sys.argv = old
    assert args.global_video_mode == "full"
    assert args.video_features_root == "features/resnet18"
    assert args.crop_cache_dir == "cache/sdd_crops_96"
    assert args.eval_batch_size == 64
    assert args.diversity_weight == 0.2
    assert args.diversity_margin == 0.3
    assert args.exp_name == "myexp"
    assert args.eval is True


def _make_synthetic_item(crop_size=16, video_mode="off"):
    past = torch.zeros(1, 8, 6, dtype=torch.float32)
    fut = torch.zeros(1, 12, 2, dtype=torch.float32)
    item = {
        "index": torch.tensor([0], dtype=torch.int32),
        "past_traj": past,
        "fut_traj": fut,
        "past_traj_original_scale": past.clone(),
        "fut_traj_original_scale": fut.clone(),
        "fut_traj_vel": torch.zeros(1, 12, 2),
        "scene": "bookstore",
        "video_id": "video0",
        "anchor_frame": 7,
        "agent_crops": torch.zeros(8, 3, crop_size, crop_size, dtype=torch.uint8),
        "agent_crops_valid": True,
    }
    if video_mode in ("static", "full"):
        item["z_video_global"] = torch.zeros(512, dtype=torch.float32)
    else:
        item["z_video_global"] = torch.zeros(1)
    return item


def test_forward_loss_off_and_full_modes(tmp_path: Path):
    for mode in ("off", "full"):
        cfg = _minimal_cfg(video_mode=mode)
        model = build_network(cfg, logger=SimpleNamespace(info=print, warning=print))
        batch = {
            "batch_size": torch.tensor(2),
            "past_traj": torch.randn(2, 1, 8, 6),
            "fut_traj": torch.randn(2, 1, 12, 2),
            "past_traj_original_scale": torch.randn(2, 1, 8, 6),
            "fut_traj_original_scale": torch.randn(2, 1, 12, 2),
            "fut_traj_vel": torch.randn(2, 1, 12, 2),
            "agent_crops": torch.randint(0, 255, (2, 1, 8, 3, 16, 16), dtype=torch.uint8).float(),
        }
        if mode in ("static", "full"):
            batch["z_video_global"] = torch.randn(2, 512)
        else:
            batch["z_video_global"] = None

        loss, loss_reg, loss_cls, loss_vel = model.p_losses(batch, log_dict={"cur_epoch": 0})
        assert torch.isfinite(loss).item()
        assert loss.ndim == 0
        # causal fusion flag should be enabled in config as required
        assert cfg.MODEL.CONTEXT_ENCODER.USE_CAUSAL_TEMPORAL_FUSION is True
        if mode == "off":
            assert cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO is False
            assert cfg.MODEL.CONTEXT_ENCODER.USE_TRI_MODAL_FUSION is True
        else:
            assert cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO is True
            assert cfg.MODEL.CONTEXT_ENCODER.USE_TRI_MODAL_FUSION is True
