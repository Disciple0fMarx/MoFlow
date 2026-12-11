import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.visualize_stage3_trajectories import (  # noqa: E402
    compute_masd,
    compute_window_metrics,
    choose_representative_windows,
    make_synthetic_records,
    render_scene_figure,
    render_master_figure,
    save_json,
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
    master = render_master_figure("eth_ucy", ["eth"], { "eth": recs[sel[0]["window_index"]]}, out, "master_eth_ucy_comparison")
    assert Path(master["png"]).exists()
    assert Path(master["pdf"]).exists()


def test_dry_run_cli(tmp_path: Path):
    out = tmp_path / "dry"
    cmd = [sys.executable, "tools/visualize_stage3_trajectories.py", "--dry_run", "--out_dir", str(out), "--num_samples", "4", "--seed", "42"]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + "\n" + r.stderr
    assert (out / "eth_ucy" / "eth_stage3_AvsB.png").exists()
    assert (out / "eth_ucy" / "eth_stage3_AvsB.pdf").exists()
    assert (out / "sdd" / "bookstore_stage3_AvsB.png").exists()
    assert (out / "eth_ucy" / "metrics_per_sample.json").exists()
    assert (out / "eth_ucy" / "selected_windows.json").exists()
    assert (out / "sdd" / "metrics_per_sample.json").exists()
    assert (out / "eth_ucy" / "master_eth_ucy_comparison.png").exists()
    assert (out / "sdd" / "master_sdd_comparison.pdf").exists()
    manifest = json.loads((out / "dry_run_manifest.json").read_text())
    assert manifest["mode"] == "dry_run"
    metrics = json.loads((out / "eth_ucy" / "metrics_per_sample.json").read_text())
    assert metrics["scenes"]["eth"]["selected_windows"][0]["selection_reason"] == "b_improves_most"
