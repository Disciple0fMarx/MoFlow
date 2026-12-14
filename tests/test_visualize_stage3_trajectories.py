import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.visualize_stage3_trajectories import (  # noqa: E402
    _apply_agents_to_cfg,
    _get_eth_scene_frame_and_H,
    _infer_agents_from_state,
    _load_state_into_denoiser,
    absolutize_future,
    build_argparser,
    candidate_window_indices,
    choose_representative_windows,
    compute_crop_boxes,
    compute_masd,
    compute_window_metrics,
    make_synthetic_records,
    plan_eval_indices,
    random_window_indices,
    render_master_figure,
    render_scene_figure,
    render_selection,
    save_json,
    select_records,
    to_bkafd,
)


def test_compute_window_metrics_shapes():
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(2, 12, 2))
    preds = gt[:, None, :, :] + rng.normal(scale=0.1, size=(2, 20, 12, 2))
    preds[:, 3] = gt  # make one best
    m = compute_window_metrics(preds, gt)
    assert m["num_agents"] == 2
    assert m["ADE_min"] >= 0.0
    assert m["FDE_min"] >= 0.0
    assert m["MASD"] >= 0.0
    assert len(m["per_agent"]) == 2


def test_masd_zero_when_identical():
    gt = np.zeros((1, 12, 2))
    preds = np.repeat(gt[:, None, :, :], 5, axis=1)
    assert compute_masd(preds)[0] == 0.0


def test_selection_returns_four_reasons():
    data = make_synthetic_records("sdd", ["bookstore"], n_windows=6, seed=42)
    recs = data["bookstore"]
    sel = choose_representative_windows(recs, num_samples=4)
    assert len(sel) == 4
    reasons = [s["selection_reason"] for s in sel]
    assert "b_improves_most" in reasons
    assert "a_beats_b" in reasons
    assert "high_diversity_or_turning" in reasons
    assert "dense_multi_agent" in reasons
    assert len({s["window_index"] for s in sel}) == 4


def test_render_scene_and_master(tmp_path: Path):
    data = make_synthetic_records("eth_ucy", ["eth"], n_windows=5, seed=1)
    recs = data["eth"]
    sel = choose_representative_windows(recs, num_samples=4)
    out = tmp_path / "eth_ucy"
    paths = render_scene_figure("eth", "eth_ucy", recs, sel, out)
    assert Path(paths["png"]).exists()
    assert Path(paths["pdf"]).exists()
    master = render_master_figure(
        "eth_ucy",
        ["eth"],
        {"eth": recs[sel[0]["window_index"]]},
        out,
        "master_eth_ucy_comparison",
    )
    assert Path(master["png"]).exists()
    assert Path(master["pdf"]).exists()


def test_selection_modes_are_deterministic_and_respect_num_samples():
    data = make_synthetic_records("sdd", ["bookstore"], n_windows=14, seed=7)
    recs = data["bookstore"]
    for mode in ("best", "worst", "random", "mixed"):
        first = select_records(
            recs, num_samples=10, selection=mode, seed=123, rank_arm="B"
        )
        second = select_records(
            recs, num_samples=10, selection=mode, seed=123, rank_arm="B"
        )
        assert len(first) == 10, mode
        assert [s["window_index"] for s in first] == [s["window_index"] for s in second]
        assert len({s["window_index"] for s in first}) == 10

    best_ade = [
        s["metrics_arm_b"]["ADE_min"] for s in select_records(recs, 6, "best", 0)
    ]
    worst_ade = [
        s["metrics_arm_b"]["ADE_min"] for s in select_records(recs, 6, "worst", 0)
    ]
    assert best_ade == sorted(best_ade)
    assert worst_ade == sorted(worst_ade, reverse=True)


def test_random_mode_fast_path_plans_only_selected_windows():
    from types import SimpleNamespace

    args = SimpleNamespace(
        selection="random", num_samples=10, seed=42, max_eval_windows=256
    )
    planned = plan_eval_indices(5000, args)
    assert len(planned) == 10
    assert planned == plan_eval_indices(5000, args)
    assert planned == random_window_indices(5000, 10, 42)

    ranked = SimpleNamespace(
        selection="best", num_samples=10, seed=42, max_eval_windows=20
    )
    assert len(plan_eval_indices(5000, ranked)) == 20
    assert candidate_window_indices(5000, 0, 42) == list(range(5000))
    assert candidate_window_indices(5000, 9999, 42) == list(range(5000))


def test_compute_crop_boxes():
    centers = np.array([[10.0, 20.0], [30.0, 40.0]])
    boxes = compute_crop_boxes(centers, 96)
    assert boxes.shape == (2, 4)
    np.testing.assert_allclose(boxes[0], [-38.0, -28.0, 58.0, 68.0])
    np.testing.assert_allclose((boxes[:, 2] - boxes[:, 0]), [96.0, 96.0])


def test_argparser_defaults_and_aliases():
    parser = build_argparser()
    a = parser.parse_args([])
    assert a.num_samples == 10
    assert a.selection == "mixed"
    assert a.max_eval_windows == 256
    assert a.eval_batch_size == 32
    assert a.arm == "B"
    assert a.rank_arm == "B"

    b = parser.parse_args(
        ["--num_samples", "3", "--max_eval_windows", "0", "--eval_batch_size", "8"]
    )
    assert (b.num_samples, b.max_eval_windows, b.eval_batch_size) == (3, 0, 8)

    c = parser.parse_args(
        ["--num-samples", "4", "--max-eval-windows", "12", "--eval-batch-size", "16"]
    )
    assert (c.num_samples, c.max_eval_windows, c.eval_batch_size) == (4, 12, 16)


def test_render_selection_writes_dual_panel_samples(tmp_path: Path):
    data = make_synthetic_records("eth_ucy", ["eth"], n_windows=6, seed=3)
    recs = data["eth"]
    selected = select_records(recs, num_samples=3, selection="best", seed=4)
    out = tmp_path / "eth_ucy" / "eth"
    paths = render_selection(
        "eth", "eth_ucy", recs, selected, out, selection="best", rank_arm="B"
    )
    assert len(paths) == 3
    for i in range(3):
        assert (out / f"sample_{i:02d}.png").exists()
        assert (out / f"sample_{i:02d}.pdf").exists()
        assert selected[i]["images"]["png"].endswith(f"sample_{i:02d}.png")


def _dry_args(**overrides):
    from types import SimpleNamespace

    defaults = dict(
        dataset="eth_ucy",
        num_samples=10,
        selection="random",
        seed=7,
        rank_arm="B",
        arm="B",
        max_eval_windows=256,
        eval_batch_size=32,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_dry_run_cli(tmp_path: Path, monkeypatch):
    import tools.visualize_stage3_trajectories as viz

    monkeypatch.setattr(viz, "ETH_SCENES", ("eth",))
    out = tmp_path / "dry"
    # Exercise the full CLI/main path in-process on a single scene for speed.
    viz.main(
        [
            "--dry_run",
            "--dataset",
            "eth_ucy",
            "--out_dir",
            str(out),
            "--num_samples",
            "3",
            "--selection",
            "best",
            "--seed",
            "42",
        ]
    )
    scene_dir = out / "eth_ucy" / "eth"
    for i in range(3):
        assert (scene_dir / f"sample_{i:02d}.png").exists()
        assert (scene_dir / f"sample_{i:02d}.pdf").exists()
    assert (out / "eth_ucy" / "metrics_per_sample.json").exists()
    assert (out / "eth_ucy" / "selected_windows.json").exists()
    assert (out / "eth_ucy" / "master_eth_ucy_comparison.png").exists()
    manifest = json.loads((out / "dry_run_manifest.json").read_text())
    assert manifest["mode"] == "dry_run"
    scene_manifest = json.loads((scene_dir / "selection_manifest.json").read_text())
    assert scene_manifest["selection"] == "best"
    assert len(scene_manifest["selected"]) == 3
    assert scene_manifest["selected"][0]["selection_reason"] == "best_b"
    metrics = json.loads((out / "eth_ucy" / "metrics_per_sample.json").read_text())
    assert (
        metrics["scenes"]["eth"]["num_windows_evaluated"]
        == scene_manifest["num_windows_evaluated"]
    )


def test_dry_run_random_num_samples_10(tmp_path: Path, monkeypatch):
    import tools.visualize_stage3_trajectories as viz

    monkeypatch.setattr(viz, "SDD_SCENES", ("bookstore",))
    out = tmp_path / "dry_random"
    viz.run_dry_run(
        out, _dry_args(dataset="sdd", num_samples=10, selection="random", seed=7)
    )
    scene_dir = out / "sdd" / "bookstore"
    for i in range(10):
        assert (scene_dir / f"sample_{i:02d}.png").exists()
    scene_manifest = json.loads((scene_dir / "selection_manifest.json").read_text())
    assert len(scene_manifest["selected"]) == 10
    assert {s["selection_reason"] for s in scene_manifest["selected"]} == {"random"}
    assert scene_manifest["num_windows_evaluated"] == 10
    # Same-seed determinism is checked against the pure planner.
    expected = random_window_indices(scene_manifest["num_windows_total"], 10, 7)
    assert [s["window_index"] for s in scene_manifest["selected"]] == expected


def test_absolutize_future_reconstructs_last_observed_anchor():
    obs_abs = np.array([[[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]]])  # [1,3,2]
    gt_rel = np.array([[[0.5, -0.5], [1.5, -1.0]]])  # [1,2,2]
    preds_rel = np.array(
        [[[[0.5, -0.5], [1.5, -1.0]], [[0.0, 0.0], [2.0, -1.0]]]]
    )  # [1,2,2,2]

    gt_abs, preds_abs = absolutize_future(obs_abs, gt_rel, preds_rel)

    anchor = obs_abs[:, -1, :]
    np.testing.assert_allclose(gt_abs[:, 0] - anchor, gt_rel[:, 0])
    np.testing.assert_allclose(
        preds_abs[:, :, 0] - anchor[:, None, :], preds_rel[:, :, 0]
    )
    np.testing.assert_allclose(gt_abs, gt_rel + anchor[:, None, :])
    np.testing.assert_allclose(preds_abs, preds_rel + anchor[:, None, None, :])

    # ADE/FDE are translation-invariant; reconstruction must not change them.
    rel_metrics = compute_window_metrics(preds_rel, gt_rel)
    abs_metrics = compute_window_metrics(preds_abs, gt_abs)
    for key in ("ADE_min", "FDE_min", "MASD"):
        assert abs_metrics[key] == pytest.approx(rel_metrics[key], abs=1e-9)


def test_absolutize_future_multi_agent_per_agent_anchor():
    obs_abs = np.array(
        [
            [[0.0, 0.0], [1.0, 1.0]],
            [[10.0, -2.0], [12.0, -1.0]],
        ]
    )  # [2,2,2]
    gt_rel = np.zeros((2, 3, 2))
    preds_rel = np.ones((2, 4, 3, 2)) * np.array([2.0, -3.0])

    gt_abs, preds_abs = absolutize_future(obs_abs, gt_rel, preds_rel)

    np.testing.assert_allclose(gt_abs[0], np.full((3, 2), [1.0, 1.0]))
    np.testing.assert_allclose(gt_abs[1], np.full((3, 2), [12.0, -1.0]))
    np.testing.assert_allclose(preds_abs[0, :, 0], np.full((4, 2), [3.0, -2.0]))
    np.testing.assert_allclose(preds_abs[1, :, -1], np.full((4, 2), [14.0, -4.0]))


def test_eth_record_uses_absolute_future_not_relative():
    # ETH/UCY world coords are meters (small range) while pixel-projected coords
    # are in the frame; this checks the reconstruction anchors futures at the
    # last observed position instead of leaving them near the world origin.
    obs_abs = np.array([[[5.0, 5.0], [6.0, 5.5], [7.0, 6.0]]])  # [1,3,2]
    gt_rel = np.array([[[0.2, 0.1], [0.4, 0.2], [0.6, 0.3]]])
    preds_rel = gt_rel[:, None, :, :] + np.array(
        [[[[0.0, 0.0], [0.05, -0.02], [0.1, -0.03]]]]
    )

    gt_abs, preds_abs = absolutize_future(obs_abs, gt_rel, preds_rel)

    # Relative coords would stay near origin (~0.2-0.7); absolute must stay near anchor (~7,6).
    assert np.linalg.norm(gt_rel[:, 0] - obs_abs[:, -1]) > 5.0
    assert np.linalg.norm(gt_abs[:, 0] - obs_abs[:, -1]) < 0.25
    assert np.linalg.norm(preds_abs[0, 0, 0] - obs_abs[0, -1]) < 0.25
    # Future should be a continuation from the observed end.
    np.testing.assert_allclose(gt_abs[:, 0], obs_abs[:, -1] + gt_rel[:, 0])


def test_sdd_absolute_reconstruction_matches_pixels():
    obs_abs = np.array([[[100.0, 200.0], [110.0, 210.0], [120.0, 220.0]]])
    gt_rel = np.array([[[5.0, 2.0], [10.0, 4.0]]])
    preds_rel = np.array([[[[5.0, 2.0], [10.0, 4.0]], [[6.0, 1.0], [12.0, 2.0]]]])

    gt_abs, preds_abs = absolutize_future(obs_abs, gt_rel, preds_rel)

    np.testing.assert_allclose(gt_abs[0, 0], [125.0, 222.0])
    np.testing.assert_allclose(preds_abs[0, 1, 1], [132.0, 222.0])
    # Still anchored at the last observed pixel, not the raw displacement.
    assert np.all(np.abs(gt_abs - obs_abs[:, -1:, :]) < 50.0)


def test_real_flowmatcher_sampling_interface():
    """Guard against regressing to trainer-only sampling method names."""
    import torch

    from models.flow_matching import FlowMatcher

    class _Logger:
        def info(self, *a, **k):
            pass

        def warning(self, *a, **k):
            pass

        def debug(self, *a, **k):
            pass

    class _Cfg:
        agents = 1
        objective = "pred_data"
        sampling_steps = 10
        solver = "euler"
        t_schedule = "logit_normal"
        logit_norm_mean = -0.5
        logit_norm_std = 1.5
        fm_wrapper = "direct"
        fm_rew_sqrt = False
        fm_in_scaling = False
        sigma_data = 0.5
        weight_c = 0.0
        LOSS_VELOCITY = False
        future_frames = 12
        past_frames = 8
        denoising_head_preds = 20
        tied_noise = False
        device = "cpu"
        MODEL = type("M", (), {"MODEL_OUT_DIM": 24})()

        def get(self, k, d=None):
            return getattr(self, k, d)

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, y_t, t, x_data, **kwargs):
            # FlowMatcher expects (model_out, pred_score)
            return torch.zeros_like(y_t) + self.dummy, None

    cfg = _Cfg()
    den = FlowMatcher(cfg, _DummyModel(), _Logger())

    assert isinstance(den, FlowMatcher)
    assert callable(den.sample)
    assert not hasattr(den, "sample_from_denoising_model")

    x_data = {
        "batch_size": 1,
        "past_traj": torch.zeros(1, 1, 8, 6),
        "fut_traj": torch.zeros(1, 1, 12, 2),
        "past_traj_original_scale": torch.zeros(1, 1, 8, 6),
        "fut_traj_original_scale": torch.zeros(1, 1, 12, 2),
    }

    # Stub internals to exercise FlowMatcher.sample()'s real signature/flow
    # without depending on a full backbone/model_predictions stack.
    def _fake_model_predictions(y_t, x, t, flag_print):
        from models.flow_matching import ModelPrediction

        return ModelPrediction(
            pred_vel=torch.zeros_like(y_t),
            pred_data=torch.zeros_like(y_t),
            pred_score=None,
        )

    den.model_predictions = _fake_model_predictions

    with torch.inference_mode():
        pred_traj, pred_traj_at_t, t_seq, y_t_seq, pred_score = den.sample(
            x_data, num_trajs=20, return_all_states=False
        )
    assert pred_traj.shape == (1, 20, 1, 24)
    assert pred_traj_at_t.shape[0] == 1
    assert pred_traj_at_t.shape[2] == 20
    assert t_seq.numel() == 10
    assert y_t_seq == []


def test_to_bkafd_handles_flat_flowmatcher_output():
    import torch

    # FlowMatcher.sample() returns [B, K, A, F*D]
    pred = torch.arange(1 * 20 * 1 * 24, dtype=torch.float32).reshape(1, 20, 1, 24)
    out = to_bkafd(pred, B=1, K=20, A=1, F=12, D=2)
    assert out.shape == (1, 20, 1, 12, 2)
    # first two coords of first frame map correctly
    assert torch.allclose(out[0, 0, 0, 0], torch.tensor([0.0, 1.0]))
    assert torch.allclose(out[0, 0, 0, 1], torch.tensor([2.0, 3.0]))

    # also handle [B, A, K, F*D]
    pred2 = pred.permute(0, 2, 1, 3)
    out2 = to_bkafd(pred2, B=1, K=20, A=1, F=12, D=2)
    assert out2.shape == (1, 20, 1, 12, 2)
    assert torch.allclose(out2, out)


def test_infer_and_apply_agents_from_ckpt_state():
    import torch

    state = {
        "model.context_encoder.agent_query_embedding.weight": torch.zeros(1, 128),
        "model.agent_order_embedding.weight": torch.zeros(1, 128),
    }
    n = _infer_agents_from_state(state)
    assert n == 1

    # minimal cfg-like object
    class _CE:
        pass

    class _Model:
        pass

    class _Cfg:
        pass

    cfg = _Cfg()
    cfg.agents = 2
    cfg.MODEL = _Model()
    cfg.MODEL.CONTEXT_ENCODER = _CE()
    cfg.MODEL.CONTEXT_ENCODER.AGENTS = 2

    _apply_agents_to_cfg(cfg, n)
    assert cfg.agents == 1
    assert cfg.MODEL.CONTEXT_ENCODER.AGENTS == 1


def test_load_state_into_denoiser_accepts_single_agent_embeddings():
    import torch
    import torch.nn as nn

    # Simulate checkpoint saved with 1 agent query/order embedding.
    src = nn.Module()
    src.context_encoder = nn.Module()
    src.context_encoder.agent_query_embedding = nn.Embedding(1, 128)
    src.agent_order_embedding = nn.Embedding(1, 128)
    state = {f"model.{k}": v for k, v in src.state_dict().items()}

    # Model built with default config (2 agents) would mismatch; rebuilt with inferred=1 should load.
    n = _infer_agents_from_state(state)
    assert n == 1

    dst = nn.Module()
    dst.context_encoder = nn.Module()
    dst.context_encoder.agent_query_embedding = nn.Embedding(n, 128)
    dst.agent_order_embedding = nn.Embedding(n, 128)

    # mimic FlowMatcher-style `model.` prefix stripping already handled by loader
    cleaned = {k.removeprefix("model."): v for k, v in state.items()}
    dst2, missing, unexpected = _load_state_into_denoiser(dst, cleaned, ckpt_path=None)
    assert missing == []
    assert unexpected == []
    assert dst2.context_encoder.agent_query_embedding.weight.shape == (1, 128)
    assert dst2.agent_order_embedding.weight.shape == (1, 128)


def _write_min_agent_crop_cache(tmp_path, *, video_size=16, mtime_ns=None):
    import json
    import os

    import numpy as np

    from utils.agent_crops import (
        CACHE_CROPS,
        CACHE_KEYS,
        CACHE_MANIFEST,
        code_digest,
        make_key_array,
        scene_manifest_payload,
    )

    scene = "eth"
    past_frames = 2
    crop_size = (4, 4)
    stride = 10
    scene_dir = tmp_path / scene
    scene_dir.mkdir(parents=True, exist_ok=True)

    video_path = tmp_path / "video.avi"
    video_path.write_bytes(b"0" * video_size)
    if mtime_ns is not None:
        os.utime(video_path, ns=(mtime_ns, mtime_ns))

    H = np.eye(3, dtype=np.float64)
    manifest = scene_manifest_payload(
        scene=scene,
        crop_size=crop_size,
        past_frames=past_frames,
        future_frames=12,
        stride=stride,
        rotate=False,
        rotate_time_frame=0,
        num_samples=1,
        video_path=video_path,
        video_dir=None,
        homography=H,
        homography_dir=None,
        code_hash=code_digest(),
    )
    # deterministic tamper-friendly base
    if mtime_ns is not None:
        manifest["video_mtime_ns"] = int(mtime_ns)
        manifest["video_size"] = int(video_size)

    keys = make_key_array([(780, 1, 0)])
    np.save(scene_dir / CACHE_KEYS, keys)
    crops = np.zeros((1, past_frames, 3, crop_size[0], crop_size[1]), dtype=np.uint8)
    crops.tofile(scene_dir / CACHE_CROPS)
    (scene_dir / CACHE_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return {
        "scene_dir": scene_dir,
        "scene": scene,
        "crop_size": crop_size,
        "past_frames": past_frames,
        "stride": stride,
        "video_path": video_path,
        "H": H,
        "manifest_path": scene_dir / CACHE_MANIFEST,
        "crops_path": scene_dir / CACHE_CROPS,
    }


def test_load_scene_cache_mtime_mismatch_opt_in(tmp_path):
    import json
    import os

    import pytest

    from utils.agent_crops import AgentCropCacheError, load_scene_cache

    ctx = _write_min_agent_crop_cache(tmp_path)
    # make actual mtime differ from manifest
    manifest = json.loads(ctx["manifest_path"].read_text(encoding="utf-8"))
    manifest["video_mtime_ns"] = int(os.stat(ctx["video_path"]).st_mtime_ns) - 999
    ctx["manifest_path"].write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(AgentCropCacheError, match="mtime changed"):
        load_scene_cache(
            ctx["scene_dir"],
            scene=ctx["scene"],
            crop_size=ctx["crop_size"],
            past_frames=ctx["past_frames"],
            stride=ctx["stride"],
            rotate=False,
            rotate_time_frame=0,
            video_path=ctx["video_path"],
            homography=ctx["H"],
        )

    # opt-in bypass should succeed when only mtime differs
    crops, index = load_scene_cache(
        ctx["scene_dir"],
        scene=ctx["scene"],
        crop_size=ctx["crop_size"],
        past_frames=ctx["past_frames"],
        stride=ctx["stride"],
        rotate=False,
        rotate_time_frame=0,
        video_path=ctx["video_path"],
        homography=ctx["H"],
        check_video_mtime=False,
    )
    assert crops.shape == (1, 2, 3, 4, 4)
    assert index[(780, 1, 0)] == 0


def test_load_scene_cache_mtime_bypass_still_rejects_size_and_integrity(tmp_path):
    import json
    import os

    import pytest

    from utils.agent_crops import AgentCropCacheError, load_scene_cache

    # size mismatch should still fail even when mtime bypass is enabled
    ctx = _write_min_agent_crop_cache(tmp_path / "size_case")
    manifest = json.loads(ctx["manifest_path"].read_text(encoding="utf-8"))
    manifest["video_mtime_ns"] = int(os.stat(ctx["video_path"]).st_mtime_ns) - 999
    manifest["video_size"] = int(manifest["video_size"]) + 123
    ctx["manifest_path"].write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AgentCropCacheError, match="video size changed"):
        load_scene_cache(
            ctx["scene_dir"],
            scene=ctx["scene"],
            crop_size=ctx["crop_size"],
            past_frames=ctx["past_frames"],
            stride=ctx["stride"],
            rotate=False,
            rotate_time_frame=0,
            video_path=ctx["video_path"],
            homography=ctx["H"],
            check_video_mtime=False,
        )

    # integrity mismatch should still fail even when mtime bypass is enabled
    ctx2 = _write_min_agent_crop_cache(tmp_path / "integrity_case")
    manifest2 = json.loads(ctx2["manifest_path"].read_text(encoding="utf-8"))
    manifest2["video_mtime_ns"] = int(os.stat(ctx2["video_path"]).st_mtime_ns) - 999
    ctx2["manifest_path"].write_text(json.dumps(manifest2), encoding="utf-8")
    # corrupt crops.dat size
    with open(ctx2["crops_path"], "ab") as f:
        f.write(b"\0")
    with pytest.raises(AgentCropCacheError, match="size .*!= expected"):
        load_scene_cache(
            ctx2["scene_dir"],
            scene=ctx2["scene"],
            crop_size=ctx2["crop_size"],
            past_frames=ctx2["past_frames"],
            stride=ctx2["stride"],
            rotate=False,
            rotate_time_frame=0,
            video_path=ctx2["video_path"],
            homography=ctx2["H"],
            check_video_mtime=False,
        )


def test_load_scene_cache_code_hash_mismatch_opt_in(tmp_path):
    import json
    import os

    import pytest

    from utils.agent_crops import AgentCropCacheError, load_scene_cache

    ctx = _write_min_agent_crop_cache(tmp_path / "code_case")
    manifest = json.loads(ctx["manifest_path"].read_text(encoding="utf-8"))
    # simulate transfer/mtime mismatch plus stale code hash (common when tool code changed)
    manifest["video_mtime_ns"] = int(os.stat(ctx["video_path"]).st_mtime_ns) - 999
    manifest["code_hash"] = "0" * 64
    ctx["manifest_path"].write_text(json.dumps(manifest), encoding="utf-8")

    # default strict: code hash mismatch raises
    with pytest.raises(AgentCropCacheError, match="crop geometry code changed"):
        load_scene_cache(
            ctx["scene_dir"],
            scene=ctx["scene"],
            crop_size=ctx["crop_size"],
            past_frames=ctx["past_frames"],
            stride=ctx["stride"],
            rotate=False,
            rotate_time_frame=0,
            video_path=ctx["video_path"],
            homography=ctx["H"],
        )

    # opt-in bypass for code hash (and mtime) should succeed when content/integrity are valid
    crops, index = load_scene_cache(
        ctx["scene_dir"],
        scene=ctx["scene"],
        crop_size=ctx["crop_size"],
        past_frames=ctx["past_frames"],
        stride=ctx["stride"],
        rotate=False,
        rotate_time_frame=0,
        video_path=ctx["video_path"],
        homography=ctx["H"],
        check_code=False,
        check_video_mtime=False,
    )
    assert crops.shape == (1, 2, 3, 4, 4)
    assert index[(780, 1, 0)] == 0

    # but size/homography/integrity must remain strict even with code+mtime bypass
    ctx2 = _write_min_agent_crop_cache(tmp_path / "code_case_size")
    manifest2 = json.loads(ctx2["manifest_path"].read_text(encoding="utf-8"))
    manifest2["video_mtime_ns"] = int(os.stat(ctx2["video_path"]).st_mtime_ns) - 999
    manifest2["code_hash"] = "0" * 64
    manifest2["video_size"] = int(manifest2["video_size"]) + 5
    ctx2["manifest_path"].write_text(json.dumps(manifest2), encoding="utf-8")
    with pytest.raises(AgentCropCacheError, match="video size changed"):
        load_scene_cache(
            ctx2["scene_dir"],
            scene=ctx2["scene"],
            crop_size=ctx2["crop_size"],
            past_frames=ctx2["past_frames"],
            stride=ctx2["stride"],
            rotate=False,
            rotate_time_frame=0,
            video_path=ctx2["video_path"],
            homography=ctx2["H"],
            check_code=False,
            check_video_mtime=False,
        )

    # homography mismatch must still fail
    ctx3 = _write_min_agent_crop_cache(tmp_path / "code_case_h")
    manifest3 = json.loads(ctx3["manifest_path"].read_text(encoding="utf-8"))
    manifest3["video_mtime_ns"] = int(os.stat(ctx3["video_path"]).st_mtime_ns) - 999
    manifest3["code_hash"] = "0" * 64
    manifest3["homography_sha256"] = "f" * 64
    ctx3["manifest_path"].write_text(json.dumps(manifest3), encoding="utf-8")
    with pytest.raises(AgentCropCacheError, match="homography changed"):
        load_scene_cache(
            ctx3["scene_dir"],
            scene=ctx3["scene"],
            crop_size=ctx3["crop_size"],
            past_frames=ctx3["past_frames"],
            stride=ctx3["stride"],
            rotate=False,
            rotate_time_frame=0,
            video_path=ctx3["video_path"],
            homography=ctx3["H"],
            check_code=False,
            check_video_mtime=False,
        )


def test_get_eth_scene_frame_and_h_uses_public_resolvers(tmp_path):
    import cv2
    import numpy as np

    # Build minimal override layout (avoids needing full TU-Clausthal root).
    video_dir = tmp_path / "videos"
    hom_dir = tmp_path / "homs"
    video_dir.mkdir()
    hom_dir.mkdir()

    H = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    np.savetxt(hom_dir / "eth_H.txt", H)

    # Tiny dummy video (3 frames).
    vid_path = video_dir / "eth.avi"
    writer = cv2.VideoWriter(
        str(vid_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (16, 12),
    )
    assert writer.isOpened(), "OpenCV could not open MJPG VideoWriter for test"
    for i in range(3):
        frame = np.full((12, 16, 3), i * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    assert vid_path.exists() and vid_path.stat().st_size > 0

    frame, H_out, orig_res, vid_out = _get_eth_scene_frame_and_H(
        "eth",
        tmp_path / "nonexistent_tu_root",  # should not be used because overrides exist
        anchor_frame=1,
        video_dir=video_dir,
        homography_dir=hom_dir,
    )

    assert frame.shape == (12, 16, 3)
    assert frame.dtype == np.uint8
    # frame 1 was filled with value 40 (BGR written by cv2, read back as RGB by helper)
    assert int(frame.mean()) == 40
    np.testing.assert_allclose(H_out, H)
    assert orig_res == (16, 12)
    assert Path(vid_out) == vid_path
