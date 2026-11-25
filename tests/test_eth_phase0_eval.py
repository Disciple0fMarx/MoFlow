"""Regression tests for the zero-training ETH/UCY Phase 0 diagnostic."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from models.flow_matching import FlowMatcher
from tools.eval_eth_phase0 import (
    HORIZONS_S,
    METRIC_NAMES,
    Arm,
    apply_video_probe,
    build_arms,
    fieldnames,
    smoothness,
)
from utils.config import Config


class _NullLogger:
    def info(self, *args, **kwargs) -> None:
        return None

    def warning(self, *args, **kwargs) -> None:
        return None

    def debug(self, *args, **kwargs) -> None:
        return None


class _ZeroModel(torch.nn.Module):
    """Minimal deterministic stand-in for the denoiser network."""

    def forward(self, y_t, t, x_data=None):
        out = torch.zeros_like(y_t)
        return out, out[..., :1]


def _arm(tmp_path: Path, **overrides) -> Arm:
    values = dict(
        scene="eth",
        mode="full",
        arm_id="probe",
        probe="A",
        sampling_steps=10,
        smooth_sigma=0.0,
        pool_video=False,
        ckpt_dir=tmp_path,
    )
    values.update(overrides)
    return Arm(**values)


def test_phase0_arm_matrix_is_complete_and_deterministic(tmp_path):
    arms = build_arms(
        ["eth", "zara2"], ["baseline", "pooled", "smooth", "steps"], tmp_path
    )
    assert len(arms) == 18

    baselines = [a for a in arms if a.probe == "baseline"]
    assert [(a.scene, a.mode, a.sampling_steps) for a in baselines] == [
        ("eth", "off", 10),
        ("eth", "static", 10),
        ("eth", "full", 10),
        ("zara2", "off", 10),
        ("zara2", "static", 10),
        ("zara2", "full", 10),
    ]

    pooled = [a for a in arms if a.probe == "A"]
    assert [(a.scene, a.mode, a.pool_video) for a in pooled] == [
        ("eth", "full", True),
        ("zara2", "full", True),
    ]

    smoothed = [a for a in arms if a.probe == "B"]
    assert [a.smooth_sigma for a in smoothed] == [1.0, 2.0, 1.0, 2.0]

    steps = [a for a in arms if a.probe == "C"]
    assert [(a.mode, a.sampling_steps) for a in steps] == [
        ("off", 20),
        ("off", 40),
        ("static", 20),
        ("static", 40),
        ("full", 20),
        ("full", 40),
    ]
    assert all(a.scene == "zara2" for a in steps)

    arm = pooled[0]
    assert arm.checkpoint_path() == tmp_path / "eth_full.pt"
    assert arm.bounds_path() == tmp_path / "eth_full_norm_bounds.json"


def test_phase0_arm_tag_namespaces_gate_checkpoints(tmp_path):
    arms = build_arms(["eth", "zara2"], ["baseline"], tmp_path, variant="pooled_div")
    assert all(arm.variant == "pooled_div" for arm in arms)
    assert arms[0].checkpoint_path() == tmp_path / "eth_off_pooled_div.pt"
    assert arms[0].bounds_path() == tmp_path / "eth_off_pooled_div_norm_bounds.json"


def test_phase0_mode_filter_matches_gate_checkpoints(tmp_path):
    arms = build_arms(
        ["eth", "zara2"],
        ["baseline"],
        tmp_path,
        variant="pooled",
        modes=["full"],
    )
    assert [(a.scene, a.mode, a.variant) for a in arms] == [
        ("eth", "full", "pooled"),
        ("zara2", "full", "pooled"),
    ]


def test_video_probe_pools_and_smooths_inference_batch(tmp_path):
    z = torch.zeros(2, 8, 4)
    z[0, :, 0] = torch.arange(8, dtype=torch.float32)
    batch = {"z_video_global": z.clone()}
    arm = _arm(tmp_path, pool_video=True)
    pooled = apply_video_probe(batch, arm)["z_video_global"]
    expected = z.mean(dim=1, keepdim=True).expand_as(z)
    assert torch.allclose(pooled, expected)
    assert z.shape == (2, 8, 4)

    noisy = torch.randn(1, 8, 4, generator=torch.Generator().manual_seed(0))
    batch = {"z_video_global": noisy.clone()}
    arm = _arm(tmp_path, smooth_sigma=2.0)
    smoothed = apply_video_probe(batch, arm)["z_video_global"]

    def adjacent_energy(x: torch.Tensor) -> float:
        return float((x[:, 1:] - x[:, :-1]).square().mean())

    assert adjacent_energy(smoothed) < adjacent_energy(noisy)
    assert smoothed.shape == noisy.shape

    batch = {"z_video_global": noisy.clone()}
    identity = apply_video_probe(batch, _arm(tmp_path))
    assert identity["z_video_global"] is batch["z_video_global"]


def test_best_of_k_smoothness_metrics_distinguish_zigzag(tmp_path):
    x = np.linspace(0.0, 1.0, 12)
    line = np.stack([x, np.zeros_like(x)], axis=1)[None, ...]
    zigzag = np.stack([x, 0.1 * np.where(np.arange(12) % 2 == 0, 1.0, -1.0)], axis=1)[
        None, ...
    ]
    straight = smoothness(line)
    jagged = smoothness(zigzag)

    assert straight["straightness"][0] == pytest.approx(1.0, abs=1e-6)
    assert jagged["jerk"][0] > straight["jerk"][0]
    assert jagged["turn_deg"][0] > straight["turn_deg"][0]
    assert jagged["straightness"][0] < straight["straightness"][0]
    assert all(values.shape == (1,) for values in jagged.values())


def test_phase0_csv_schema_covers_every_native_metric():
    names = fieldnames()
    for metric in METRIC_NAMES:
        for horizon in HORIZONS_S:
            assert f"{metric}_{horizon}s" in names
    assert "variant" in names
    assert names[-4:] == ["acc", "jerk", "turn_deg", "straightness"]
    assert len(names) == 12 + len(METRIC_NAMES) * len(HORIZONS_S) + 4


def test_euler_sampling_supports_more_than_ten_steps():
    """S=20/40 probes must not fail while preparing print timestamps."""
    cfg = Config(str(_REPO_ROOT / "cfg" / "eth_ucy" / "cor_fm.yml"), "euler_probe")
    cfg.device = torch.device("cpu")
    cfg.agents = 1
    cfg.future_frames = 12
    cfg.MODEL.MODEL_OUT_DIM = 24
    cfg.objective = "pred_data"
    cfg.sampling_steps = 20
    cfg.denoising_head_preds = 2
    cfg.fm_wrapper = "direct"
    cfg.fm_in_scaling = False
    cfg.tied_noise = False
    cfg.data_norm = "min_max"
    cfg.fut_traj_min = -1.0
    cfg.fut_traj_max = 1.0

    denoiser = FlowMatcher(cfg, _ZeroModel(), _NullLogger()).eval()
    x_data = {
        "batch_size": 1,
        "fut_traj": torch.zeros(1, 1, 12, 2),
    }
    y_t, y_data, t_ls, _, _ = denoiser.sample(x_data, num_trajs=2)
    assert t_ls.shape == (20,)
    assert y_t.shape == (1, 2, 1, 24)
    assert y_data.shape == (1, 20, 2, 1, 24)
    assert torch.isfinite(y_t).all()
