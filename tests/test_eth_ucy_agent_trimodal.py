"""End-to-end tests for the ETH/UCY agent-centric (tri-modal) entry point.

``fm_eth_agent.py`` is the runner that forces ``USE_AGENT_VIDEO`` +
``USE_TRI_MODAL_FUSION`` and exposes ``--global_video_mode`` as the ablation
switch.  These tests cover the three things a broken wiring would hide:

1.  A forward + backward pass through the full ``ETHEncoder`` for both the
    pure agent-centric (``off``) and tri-modal (``full``) arms, checking that
    gradients reach the trainable parts of ``AgentVideoEncoder`` and the
    ``CausalTemporalCrossAttention`` fusion block.
2.  Zero cross-agent visual leakage: perturbing agent ``j``'s crop must leave
    every other agent's context bit-identical, even though the scene-level
    attention mask in ``ETHEncoder`` is built from ``torch.ones``.
3.  CLI/config parity without touching a dataset or a GPU: ``--help`` works,
    the crop size resolves to the 96 px default, and the diversity loss uses
    the SDD-parity 0.1 weight / 0.25 margin.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fm_eth_agent import build_cfg, build_provenance, parse_args  # noqa: E402
from models.context_encoder.eth_encoder import ETHEncoder  # noqa: E402

MODES = ("off", "full")

#: Crops are resized to 224x224 inside the encoder, so a small source crop keeps
#: the test fast while exercising the real ResNet-18 path.
CROP_PX = 16
#: Per-agent isolation tolerance on the context tensor (float32 arithmetic).
LEAK_TOL = 1e-6


def _args(monkeypatch: pytest.MonkeyPatch, *extra: str):
    """Parse the entry-point CLI lazily (no dirs, no data, no CUDA)."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["fm_eth_agent.py", "--subset", "eth", *extra],
    )
    return parse_args()


def _build_encoder(args):
    cfg, tag = build_cfg(args)
    ctx = cfg.MODEL.CONTEXT_ENCODER
    # Deterministic forward: the spatial dropout is not what we are testing.
    ctx.SPATIAL_DROPOUT_RATE = 0.0
    return cfg, tag, ETHEncoder(ctx, use_pre_norm=False)


@pytest.mark.parametrize("mode", MODES)
def test_forward_backward_reaches_agent_branch_and_fusion(
    monkeypatch: pytest.MonkeyPatch, mode: str
):
    args = _args(monkeypatch, "--global_video_mode", mode, "--crop_size", str(CROP_PX))
    cfg, _, encoder = _build_encoder(args)
    ctx = cfg.MODEL.CONTEXT_ENCODER
    encoder.train()

    batch, agents, steps = 1, 2, int(cfg.past_frames)
    past_traj = torch.randn(batch, agents, steps, 6)
    crops = torch.rand(batch, agents, steps, 3, CROP_PX, CROP_PX)
    z_video = None if mode == "off" else torch.randn(batch, int(ctx.VIDEO_DIM_RAW))

    z_ctx = encoder(past_traj, z_video, crops)

    assert z_ctx.shape == (batch, agents, int(ctx.D_MODEL))
    assert torch.isfinite(z_ctx).all()

    z_ctx.square().mean().backward()

    def _finite_nonzero(grad: torch.Tensor | None) -> bool:
        return grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0

    # Projection head of the agent encoder is always trainable.
    assert _finite_nonzero(encoder.agent_video_encoder.token_projection.weight.grad)
    # Unfrozen ResNet blocks: backbone[6] is layer3 (freeze_blocks=2 freezes
    # conv1/bn1 + layer1/layer2, i.e. backbone[0..5]).
    assert _finite_nonzero(encoder.agent_video_encoder.backbone[6][0].conv1.weight.grad)
    # Frozen early blocks must not receive gradients at all.
    frozen = encoder.agent_video_encoder.backbone[4][0].conv1.weight
    assert frozen.requires_grad is False
    assert frozen.grad is None
    # The per-agent temporal cross-attention is part of the graph.
    assert encoder.use_causal_temporal_fusion is True
    assert _finite_nonzero(encoder.agent_video_fusion.attn.in_proj_weight.grad)

    if mode == "full":
        # Scene-level projection exists only when the global stream is on, and
        # it must be trained by the scene cross-attention path.
        assert encoder.scene_video_proj is not None
        assert _finite_nonzero(encoder.scene_video_proj.weight.grad)
    else:
        assert encoder.scene_video_proj is None


@pytest.mark.parametrize("mode", MODES)
def test_agent_crop_perturbation_cannot_leak_between_agents(
    monkeypatch: pytest.MonkeyPatch, mode: str
):
    args = _args(monkeypatch, "--global_video_mode", mode, "--crop_size", str(CROP_PX))
    cfg, _, encoder = _build_encoder(args)
    ctx = cfg.MODEL.CONTEXT_ENCODER
    encoder.eval()

    batch, agents, steps = 2, 3, int(cfg.past_frames)
    perturbed = 1

    past_traj = torch.randn(batch, agents, steps, 6)
    crops = torch.rand(batch, agents, steps, 3, CROP_PX, CROP_PX)
    perturbed_crops = crops.clone()
    perturbed_crops[:, perturbed] = torch.rand_like(perturbed_crops[:, perturbed])
    assert (perturbed_crops - crops).abs().max() > 0, "perturbation was a no-op"

    z_video = None if mode == "off" else torch.randn(batch, int(ctx.VIDEO_DIM_RAW))

    # The scene-level identity mask is built from ``torch.ones`` (so the
    # key padding mask passed to MultiheadAttention is all-False).  Capture it
    # to prove isolation comes from the per-(batch, agent) flattening and not
    # from a hidden cross-agent mask.
    captured: dict[str, torch.Tensor] = {}

    def _capture_mask(module, inputs, kwargs):
        captured["mask"] = kwargs.get("key_padding_mask")

    handle = encoder.cross_attn_scene.register_forward_pre_hook(
        _capture_mask, with_kwargs=True
    )
    try:
        with torch.no_grad():
            before = encoder(past_traj, z_video, crops)
            after = encoder(past_traj, z_video, perturbed_crops)
    finally:
        handle.remove()

    if mode == "full":
        mask = captured.get("mask")
        assert mask is not None
        assert mask.shape == (batch * agents, steps)
        assert not mask.any(), "expected the all-ones identity mask (no padding)"

    for agent in range(agents):
        diff = (before[:, agent] - after[:, agent]).abs().max().item()
        if agent == perturbed:
            # Guard against a dead visual branch: the perturbed agent's context
            # MUST move, otherwise the invariance below is vacuous.
            assert diff > 1e-4, f"agent {agent} ignored its own crop (diff={diff})"
        else:
            assert diff < LEAK_TOL, (
                f"agent {agent} changed when agent {perturbed}'s crop was "
                f"perturbed (diff={diff})"
            )


def test_help_lists_agent_centric_switches(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(sys, "argv", ["fm_eth_agent.py", "--help"])
    with pytest.raises(SystemExit) as excinfo:
        parse_args()
    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    for flag in (
        "--global_video_mode",
        "--crop_size",
        "--diversity-weight",
        "--diversity-margin",
        "--eval_only",
        "--ckpt",
    ):
        assert flag in help_text


def test_defaults_are_96px_agent_centric_with_sdd_diversity(
    monkeypatch: pytest.MonkeyPatch,
):
    args = _args(monkeypatch)
    # Unspecified on the CLI: resolved from the config (96 px) by build_cfg.
    assert args.crop_size is None
    assert args.global_video_mode is None
    assert args.diversity_weight == pytest.approx(0.1)
    assert args.diversity_margin == pytest.approx(0.25)
    assert args.seed == 42

    cfg, tag = build_cfg(args)
    ctx = cfg.MODEL.CONTEXT_ENCODER

    assert ctx.AGENT_CROP_SIZE == [96, 96]
    assert args.crop_size == 96
    assert "C96" in tag
    # Agent-centric branch is always on; the global stream defaults to off so
    # the default matches ``fm_sdd_agent.py`` (``USE_VIDEO = False``).
    assert ctx.USE_AGENT_VIDEO is True
    assert ctx.USE_TRI_MODAL_FUSION is True
    assert ctx.USE_CAUSAL_TEMPORAL_FUSION is True
    assert ctx.USE_VIDEO is False
    assert cfg.VIDEO_MODE == "off"
    assert cfg.OPTIMIZATION.LOSS_WEIGHTS["div"] == pytest.approx(0.1)
    assert cfg.OPTIMIZATION.DIVERSITY_MARGIN == pytest.approx(0.25)


@pytest.mark.parametrize(
    "extra, expected_mode, expected_video",
    [
        (("--global_video_mode", "off"), "off", False),
        (("--global_video_mode", "static"), "static", True),
        (("--global_video_mode", "full"), "full", True),
        (("--use_global_video",), "full", True),
    ],
)
def test_global_video_modes_and_crop_override(
    monkeypatch: pytest.MonkeyPatch,
    extra: tuple[str, ...],
    expected_mode: str,
    expected_video: bool,
):
    args = _args(monkeypatch, *extra, "--crop_size", "64")
    cfg, _ = build_cfg(args)
    ctx = cfg.MODEL.CONTEXT_ENCODER
    assert ctx.VIDEO_MODE == expected_mode
    assert ctx.USE_VIDEO is expected_video
    assert ctx.AGENT_CROP_SIZE == [64, 64]
    assert args.crop_size == 64


def test_provenance_records_ablation_metadata(monkeypatch: pytest.MonkeyPatch):
    args = _args(monkeypatch, "--global_video_mode", "off")
    cfg, _ = build_cfg(args)
    prov = build_provenance(args, cfg)

    for key in (
        "git_commit",
        "crop_size",
        "global_video_mode",
        "diversity_weight",
        "diversity_margin",
        "seed",
        "held_out_scene",
    ):
        assert key in prov

    assert prov["crop_size"] == [96, 96]
    assert prov["global_video_mode"] == "off"
    assert prov["diversity_weight"] == pytest.approx(0.1)
    assert prov["diversity_margin"] == pytest.approx(0.25)
    assert prov["seed"] == 42
    assert prov["held_out_scene"] == "eth"
    assert prov["use_agent_video"] is True
    assert prov["use_tri_modal_fusion"] is True
