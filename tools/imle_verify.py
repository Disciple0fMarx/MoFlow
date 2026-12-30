#!/usr/bin/env python3
"""Audit an IMLE distillation run: teacher contract, provenance and eval CSVs.

Writes ``imle_audit.json`` inside the IMLE run directory only (never into
teacher/historical dirs or ``reports/``) and exits non-zero on any integrity
failure, so a launcher fails loudly on incomplete cells.

Example::

    python tools/imle_verify.py results_eth_ucy/imle/imle_canary_v2/_imle_eth_hoeth_imle_arm_a_...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from tools.canary_v2_verify import _sha256, check_eval_csv
from utils.imle_parity import IMLE_MODES, MODE_FLAGS
from utils.norm_bounds import load_norm_bounds_from_file

EXPECTED_TEST_TRAJS: Dict[str, int] = {
    "eth": 147,
    "hotel": 1053,
    "univ": 9630,
    "zara1": 2090,
    "zara2": 5616,
}
VALID_TEACHER_KEY_COUNTS = (410, 414)
VALID_DISTILLATION_MODES = (
    "teacher_imle_chamfer",
    "teacher_imle_chamfer_with_gt",
    "legacy_gt_imle",
)
VALID_TEACHER_SAMPLE_SOURCES = ("cache", "online")


def audit_run(run_dir: Path, out_path: Optional[Path] = None) -> Dict[str, Any]:
    """Validate a single IMLE run and persist ``imle_audit.json``."""
    errors: List[str] = []
    prov_path = run_dir / "provenance.json"
    bounds_path = run_dir / "norm_bounds.json"
    diag_path = run_dir / "val_split_diagnostics.json"

    prov = json.loads(prov_path.read_text()) if prov_path.is_file() else None
    bounds = None
    if bounds_path.is_file():
        try:
            bounds = load_norm_bounds_from_file(bounds_path).as_dict()
        except Exception as exc:
            errors.append(f"invalid norm_bounds.json: {exc}")
    else:
        errors.append("missing norm_bounds.json")

    if prov is None:
        errors.append("missing provenance.json")
    else:
        if prov.get("pipeline") != "imle_canary_v2":
            errors.append(f"provenance.pipeline={prov.get('pipeline')!r}, expected 'imle_canary_v2'")
        mode = prov.get("mode")
        if mode not in IMLE_MODES:
            errors.append(f"provenance.mode={mode!r} not in {IMLE_MODES}")
        else:
            flags = MODE_FLAGS[mode]
            for prov_key, flag_key in (
                ("use_global_video", "USE_VIDEO"),
                ("global_video_mode", "VIDEO_MODE"),
                ("use_agent_video", "USE_AGENT_VIDEO"),
                ("use_tri_modal_fusion", "USE_TRI_MODAL_FUSION"),
                ("use_causal_temporal_fusion", "USE_CAUSAL_TEMPORAL_FUSION"),
                ("use_video_gating", "USE_VIDEO_GATING"),
            ):
                if prov.get(prov_key) != flags[flag_key]:
                    errors.append(
                        f"provenance.{prov_key}={prov.get(prov_key)!r}, "
                        f"expected {flags[flag_key]!r} for mode={mode!r}"
                    )
        if prov.get("agents") != 1:
            errors.append(f"provenance.agents={prov.get('agents')!r}, expected 1")
        if not prov.get("teacher_ckpt"):
            errors.append("provenance.teacher_ckpt is empty")
        tinfo = prov.get("teacher_info") or {}
        if tinfo.get("state_dict_keys") not in VALID_TEACHER_KEY_COUNTS:
            errors.append(
                f"teacher_info.state_dict_keys={tinfo.get('state_dict_keys')!r}, "
                f"expected one of {VALID_TEACHER_KEY_COUNTS}"
            )
        warm = prov.get("student_key_load_summary") or (tinfo.get("warm_start") or {})
        if warm.get("loaded", 0) <= 0 or warm.get("missing_in_student", 0) or warm.get("shape_mismatches", 0):
            errors.append(f"invalid teacher warm-start stats: {warm}")
        # ---- MoFlow Algorithm-1 distillation contract ------------------------
        dm = prov.get("distillation_mode")
        if dm not in VALID_DISTILLATION_MODES:
            errors.append(f"provenance.distillation_mode={dm!r} not in {VALID_DISTILLATION_MODES}")
        source = prov.get("teacher_sample_source")
        if source not in VALID_TEACHER_SAMPLE_SOURCES:
            errors.append(
                f"provenance.teacher_sample_source={source!r} not in "
                f"{VALID_TEACHER_SAMPLE_SOURCES}"
            )
        steps = prov.get("teacher_sampling_steps")
        if not isinstance(steps, int) or steps <= 0:
            errors.append(f"invalid provenance.teacher_sampling_steps={steps!r}")
        m = prov.get("imle_num_samples_m")
        if not isinstance(m, int) or m <= 1:
            errors.append(f"invalid provenance.imle_num_samples_m={m!r} (paper requires m>1)")
        k = prov.get("teacher_num_rollouts_k")
        if k != 20:
            errors.append(f"provenance.teacher_num_rollouts_k={k!r}, expected 20")
        gt_w = prov.get("gt_loss_weight", prov.get("loss_reg_gt_weight"))
        if not isinstance(gt_w, (int, float)) or float(gt_w) < 0:
            errors.append(f"invalid provenance.gt_loss_weight={gt_w!r}")
        elif dm == "teacher_imle_chamfer" and float(gt_w) != 0.0:
            errors.append(
                f"pure teacher_imle_chamfer requires gt_loss_weight=0.0, got {gt_w}"
            )
        if prov.get("omitted_time_conditioning") is not True:
            errors.append("provenance.omitted_time_conditioning must be true")
        for key, expected in (
            ("student_has_time_mlp", False),
            ("student_adaLN_keys", 0),
            ("student_decoder_use_adaln", False),
        ):
            if key in warm and warm[key] != expected:
                errors.append(f"student key-load summary {key}={warm[key]!r}, expected {expected!r}")
        if int(prov.get("val_embargo_frames", 0) or 0) > 0 and diag_path is None:
            errors.append("missing val_split_diagnostics.json (embargo active)")

    diag = json.loads(diag_path.read_text()) if diag_path.is_file() else None
    if diag is not None:
        if diag.get("num_effective_train_windows", 0) <= 0:
            errors.append(f"invalid val_split_diagnostics: {diag}")
        embargo = int(prov.get("val_embargo_frames", 0) or 0) if prov else 0
        if embargo > 0 and diag.get("embargo_frames") != embargo:
            errors.append(
                f"diagnostics.embargo_frames={diag.get('embargo_frames')!r}, "
                f"expected {embargo}"
            )

    run_updated = sorted(run_dir.glob("*_updated.yml"))
    cfg_yml = yaml.safe_load(run_updated[0].read_text()) if run_updated else None
    if cfg_yml is None:
        errors.append("missing *_updated.yml")
    else:
        ctx = (cfg_yml.get("MODEL") or {}).get("CONTEXT_ENCODER") or {}
        if cfg_yml.get("agents") != 1 or ctx.get("AGENTS") != 1:
            errors.append("config must enforce AGENTS=1")
        for key, expected in (
            ("denoising_method", "imle"),
            ("objective", "set"),
            ("latent_tau", 0),
            ("denoising_head_preds", 20),
            ("distillation_mode", prov.get("distillation_mode") if prov else "teacher_imle_chamfer"),
        ):
            if cfg_yml.get(key) != expected:
                errors.append(f"config {key}={cfg_yml.get(key)!r}, expected {expected!r}")

    scene = prov.get("held_out_scene") if prov else None
    is_smoke = "_smoketrain" in run_dir.name
    expected_trajs = None if is_smoke else (
        EXPECTED_TEST_TRAJS.get(str(scene)) if scene else None
    )
    val = check_eval_csv(run_dir / "log" / "eval_val_metrics.csv", "val", None)
    test = check_eval_csv(
        run_dir / "log" / "eval_test_metrics.csv",
        "test",
        None if is_smoke else (str(scene) if scene else None),
    )
    if not val["ok"]:
        errors.append(f"val CSV: {val.get('failures', val.get('error'))}")
    if not test["ok"]:
        errors.append(f"test CSV: {test.get('failures', test.get('error'))}")
    if expected_trajs is not None and test.get("num_trajs") not in (None, expected_trajs):
        errors.append(
            f"test num_trajs={test.get('num_trajs')} != expected {expected_trajs} for {scene}"
        )

    ckpts = {
        name: (run_dir / "models" / f"{name}.pt").is_file()
        for name in ("checkpoint_best", "checkpoint_last")
    }
    if not all(ckpts.values()):
        errors.append(f"missing checkpoints: {[k for k, v in ckpts.items() if not v]}")

    report = {
        "run_dir": str(run_dir),
        "ok": not errors,
        "errors": errors,
        "provenance": prov,
        "norm_bounds": bounds,
        "norm_bounds_sha256": _sha256(bounds_path) if bounds_path.is_file() else None,
        "val_split_diagnostics": diag,
        "val": val,
        "test": test,
        "checkpoints": ckpts,
    }
    target = out_path if out_path is not None else run_dir / "imle_audit.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="IMLE run directory to audit")
    p.add_argument("--out", type=Path, default=None,
                   help="audit JSON path (default: <run_dir>/imle_audit.json)")
    args = p.parse_args(argv)
    out = args.out if args.out is not None else args.run_dir / "imle_audit.json"
    rep = audit_run(args.run_dir, out)
    t, v = rep["test"], rep["val"]
    print(f"[imle_verify] {rep['run_dir']}: {'OK' if rep['ok'] else 'FAIL'}")
    print(f"  test: partial={t.get('partial')} failed_batches={t.get('failed_batches')} "
          f"num_trajs={t.get('num_trajs')} "
          f"ADE_min_4s={t.get('metrics_4s', {}).get('ADE_min_4s')} "
          f"FDE_min_4s={t.get('metrics_4s', {}).get('FDE_min_4s')}")
    print(f"  val : partial={v.get('partial')} failed_batches={v.get('failed_batches')} "
          f"num_trajs={v.get('num_trajs')} "
          f"ADE_min_4s={v.get('metrics_4s', {}).get('ADE_min_4s')}")
    for e in rep["errors"]:
        print(f"  ERROR: {e}", file=sys.stderr)
    print(f"  audit written: {out}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
