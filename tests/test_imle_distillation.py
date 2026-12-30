"""Unit tests for MoFlow Algorithm-1 teacher-sample IMLE distillation.

Covers the Chamfer IMLE objective, student architecture contract (no flow-time
conditioning, warm-start key counts), and the content-addressed teacher rollout
cache.  Run with::

    python -m pytest tests/test_imle_distillation.py -v
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch

from models.backbone_eth_ucy import ETHIMLETransformer
from models.imle import IMLE
from trainer.imle_trainers import IMLETrainer
from utils.imle_parity import (
    apply_imle_mode,
    build_distillation_teacher,
    copy_teacher_weights_to_imle,
    load_teacher_checkpoint,
)
from utils.imle_rollout_cache import (
    TeacherRolloutCache,
    batch_context_keys,
    rollout_cache_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("test_imle_distillation")

TEACHERS = {
    "arm_a": (
        ROOT / "results_canary_v2/cor_fm_canary_v2/"
        "canary_v2_eth_agent_off_cc_div0.1_dm0.25_emb190s_blockb5_"
        "ETH_hoeth_agent_vmoff_C96_BS32_EP64/models/checkpoint_best.pt",
        410,
        338,
    ),
    "arm_b": (
        ROOT / "results_canary_v2/cor_fm_canary_v2/"
        "canary_v2_eth_trimodal_full_cc_div0.1_dm0.25_emb190s_blockb5_"
        "ETH_hoeth_agent_vmfull_C96_BS32_EP64/models/checkpoint_best.pt",
        414,
        342,
    ),
}


def _cfg(mode: str, m: int = 3, k: int = 4, gt_w: float = 0.0):
    from utils.config import Config

    cfg = Config(str(ROOT / "cfg/eth_ucy/imle_canary_v2.yml"), "")
    apply_imle_mode(cfg, mode)
    cfg.denoising_method = "imle"
    cfg.objective = "set"
    cfg.latent_tau = 0
    cfg.device = "cpu"
    cfg.num_to_gen = m
    cfg.denoising_head_preds = k
    cfg.k_preds = k
    cfg.distillation_mode = "teacher_imle_chamfer"
    cfg.loss_reg_chamfer_weight = 1.0
    cfg.loss_reg_gt_weight = gt_w
    cfg.loss_reg_reduction = "sum"
    cfg.fut_traj_min = -10.0
    cfg.fut_traj_max = 10.0
    cfg.past_traj_min = -10.0
    cfg.past_traj_max = 20.0
    return cfg


def _batch(cfg, b: int = 2, seed: int = 0):
    torch.manual_seed(seed)
    a, p, f, k = int(cfg.agents), int(cfg.past_frames), int(cfg.future_frames), int(cfg.denoising_head_preds)
    past = torch.randn(b, a, p, 6)
    teacher_rollouts = torch.randn(b, k, a, f, 2)
    return {
        "batch_size": b,
        "past_traj_original_scale": past,
        "y_t": teacher_rollouts,
        "fut_traj_original_scale": torch.randn(b, a, f, 2),
        "fut_traj": torch.randn(b, a, f, 2),
    }


def test_teacher_sample_chamfer_loss_exact_and_argmin():
    """Loss matches symmetric Chamfer to the teacher set, selecting best m."""
    cfg = _cfg("arm_a", m=3, k=4)
    data = _batch(cfg, b=2, seed=7)
    # Deterministic student generator returning a fixed set of hypotheses.
    class ConstantGenerator(torch.nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x_data, num_to_gen=None):
            return self.out

    b, k, a, f, d = data["y_t"].shape
    m = cfg.num_to_gen
    # Hypotheses in normalized future scale [B, M, K, A, F*2].
    gen = torch.randn(b, m, k, a, f, 2, requires_grad=True)
    imle = IMLE(cfg=cfg, model=ConstantGenerator(gen), logger=LOGGER)
    imle.train()
    loss, loss_chamfer, loss_gt = imle(data)
    assert torch.isfinite(loss) and float(loss_gt) == 0.0
    assert torch.allclose(loss, loss_chamfer)

    # Recompute expected symmetric Chamfer on metric scale.
    lo, hi = cfg.fut_traj_min, cfg.fut_traj_max
    target = (data["y_t"] - (-1)) * (hi - lo) / 2 + lo
    pred = (gen.detach() - (-1)) * (hi - lo) / 2 + lo  # [B, M, K, A, F, 2]
    gen_ = pred.permute(0, 3, 1, 2, 4, 5).unsqueeze(4)          # [B, A, M, K, 1, T, 2]
    tar_ = target.permute(0, 2, 1, 3, 4).unsqueeze(2).unsqueeze(3)  # [B, A, 1, 1, K, T, 2]
    pair = torch.norm(gen_ - tar_, dim=-1).sum(dim=-1)          # [B, A, M, K, K]
    chamfer_m = pair.min(dim=-1)[0].mean(dim=-1) + pair.min(dim=-2)[0].mean(dim=-1)
    expected = chamfer_m.mean(dim=1).min(dim=-1)[0].mean()
    assert torch.allclose(loss_chamfer, expected, atol=1e-5)
    loss.backward()
    assert gen.grad is not None and torch.isfinite(gen.grad).all()


def test_gt_term_gated_by_weight():
    cfg = _cfg("arm_a", m=2, k=3, gt_w=0.5)
    data = _batch(cfg, b=1, seed=3)
    gen = torch.randn(1, 2, 3, 1, 24, requires_grad=True)

    class ConstantGenerator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x_data, num_to_gen=None):
            return gen

    imle = IMLE(cfg=cfg, model=ConstantGenerator(), logger=LOGGER)
    imle.train()
    loss, lc, lg = imle(data)
    assert float(lg.detach()) > 0 and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(gen.grad).all()


def test_rollout_cache_roundtrip_and_shuffle():
    cfg = _cfg("arm_a", k=4)
    data = _batch(cfg, b=3, seed=11)
    keys = batch_context_keys(data)
    rollouts = data["y_t"]
    meta = {
        "fingerprint": rollout_cache_fingerprint(
            teacher_ckpt="/tmp/fake_teacher.pt", mode="arm_a", split="train",
            scene="eth", sampling_steps=10, num_rollouts=4, num_windows=3,
        ),
        "num_rollouts": 4,
    }
    cache_file = Path("/tmp/opencode/test_rollout_cache.pt")
    TeacherRolloutCache.save(cache_file, keys, rollouts, meta)
    cache = TeacherRolloutCache(cache_file, expected_fingerprint=meta["fingerprint"])
    # Shuffled sub-batch must still resolve by context hash.
    perm = torch.tensor([2, 0])
    shuffled = {k: (v[perm] if torch.is_tensor(v) else v) for k, v in data.items()}
    shuffled["batch_size"] = 2
    fetched = cache.get(shuffled)
    assert torch.allclose(fetched, rollouts[perm])
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        TeacherRolloutCache(cache_file, expected_fingerprint="deadbeef")
    cache_file.unlink(missing_ok=True)


@pytest.mark.parametrize("mode,expected_keys,expected_loaded", [
    ("arm_a", 410, 338),
    ("arm_b", 414, 342),
])
def test_student_instantiation_and_teacher_targets(mode, expected_keys, expected_loaded):
    ckpt_path, expected_sd_keys, expected_loaded_keys = TEACHERS[mode]
    if not ckpt_path.is_file():
        pytest.skip(f"Teacher checkpoint not present locally: {ckpt_path}")
    cfg = _cfg(mode, m=3, k=4)
    teacher_sd, _ = load_teacher_checkpoint(ckpt_path)
    assert len(teacher_sd) == expected_keys

    student = ETHIMLETransformer(model_config=cfg.MODEL, logger=LOGGER, config=cfg)
    stats = copy_teacher_weights_to_imle(student, teacher_sd, logger=LOGGER)
    assert stats["loaded"] == expected_loaded_keys
    assert stats["skipped_adaLN"] == 8
    assert stats["missing_in_student"] == 0 and stats["shape_mismatches"] == 0
    assert stats["student_has_time_mlp"] is False
    assert stats["student_adaLN_keys"] == 0
    assert stats["student_decoder_use_adaln"] is False
    assert stats["omitted_time_conditioning"] is True

    teacher, tinfo = build_distillation_teacher(cfg, mode, teacher_sd, LOGGER)
    assert tinfo["state_dict_keys"] == expected_sd_keys

    # Online teacher rollouts + student IMLE forward + backward.
    trainer = object.__new__(IMLETrainer)
    trainer.cfg = cfg
    trainer.teacher = teacher
    batch = _batch(cfg, b=2, seed=42)
    out = IMLETrainer.teacher_targets(trainer, batch)
    assert out["y_t"].shape == (2, 4, 1, 12, 2)
    imle = IMLE(cfg=cfg, model=student, logger=LOGGER)
    imle.train()
    loss, _, loss_gt = imle(out)
    assert torch.isfinite(loss) and float(loss_gt) == 0.0
    loss.backward()
    imle.eval()
    with torch.no_grad():
        samples = imle(out, num_to_gen=1)
    assert samples.shape == (2, 1, 4, 1, 24)
