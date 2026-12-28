#!/usr/bin/env python3
"""Audit a canary_v2 run: integrity, provenance, norm bounds and config diffs.

Writes ``canary_v2_audit.json`` inside the *canary* run directory only (never
into historical run dirs or ``reports/``) and exits non-zero on any integrity
failure, so the launcher fails loudly on incomplete cells.

Example::

    python tools/canary_v2_verify.py \
        results_canary_v2/cor_fm/canary_v2_eth_agent_off_... \
        --history results_eth_ucy/cor_fm/stage3_eth_agent_off_eth_cc_...
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

EXPECTED_TEST_TRAJS = {"eth": 147, "zara1": 2090}
PATH_KEY_HINTS = ("dir", "path", "root", "device", "tag", "cfg_name", "train_mode", "model_files")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _flatten(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def _is_path_like(key: str) -> bool:
    return any(h in key.lower() for h in PATH_KEY_HINTS)


def config_diff(run_dir: Path, ref_dir: Path) -> Dict[str, Any]:
    """Exact flattened YAML diff between the run and a reference run."""
    def pick_updated(d: Path) -> Optional[Path]:
        found = sorted(d.glob("*_updated.yml"))
        return found[0] if found else None

    run_yml, ref_yml = pick_updated(run_dir), pick_updated(ref_dir)
    if run_yml is None or ref_yml is None:
        return {
            "run_yml": str(run_yml) if run_yml else None,
            "ref_yml": str(ref_yml) if ref_yml else None,
            "error": "missing updated YAML",
        }
    a = _flatten(yaml.safe_load(run_yml.read_text()))
    b = _flatten(yaml.safe_load(ref_yml.read_text()))
    diffs: List[Dict[str, Any]] = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, "<ABSENT>"), b.get(k, "<ABSENT>")
        if va != vb:
            diffs.append(
                {
                    "key": k,
                    "canary": va,
                    "history": vb,
                    "path_only": _is_path_like(k),
                }
            )
    return {
        "run_yml": str(run_yml),
        "ref_yml": str(ref_yml),
        "run_yml_sha256": _sha256(run_yml),
        "ref_yml_sha256": _sha256(ref_yml),
        "num_diffs": len(diffs),
        "num_semantic_diffs": sum(1 for d in diffs if not d["path_only"]),
        "diffs": diffs,
    }


def check_eval_csv(csv_path: Path, status: str, scene: Optional[str]) -> Dict[str, Any]:
    """Validate the final complete row and compute 4.8s horizon metrics."""
    if not csv_path.is_file():
        return {"ok": False, "error": f"missing {csv_path}"}
    with csv_path.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("num_trajs")]
    if not rows:
        return {"ok": False, "error": f"no data rows in {csv_path}"}
    complete = [r for r in rows if str(r.get("partial", "")).strip() == "0"]
    if not complete:
        return {"ok": False, "error": f"no partial==0 row in {csv_path}"}
    row = complete[-1]
    failures: List[str] = []
    num_trajs = int(float(row["num_trajs"]))
    failed_batches = int(float(row.get("failed_batches", 0) or 0))
    if failed_batches != 0:
        failures.append(f"failed_batches={failed_batches}")
    if num_trajs <= 0:
        failures.append(f"num_trajs={num_trajs}")
    if status == "test" and scene in EXPECTED_TEST_TRAJS and num_trajs != EXPECTED_TEST_TRAJS[scene]:
        failures.append(
            f"test num_trajs={num_trajs} != expected {EXPECTED_TEST_TRAJS[scene]} for {scene}"
        )
    metrics: Dict[str, float] = {}
    for k, v in row.items():
        if k in ("dataset", "held_out_scene", "status", "num_trajs", "failed_batches", "partial"):
            continue
        try:
            val = float(v)
        except (TypeError, ValueError):
            failures.append(f"non-numeric cell {k}={v!r}")
            continue
        if not math.isfinite(val):
            failures.append(f"non-finite cell {k}={v}")
    if not failures and num_trajs > 0:
        for metric in ("ADE_min", "FDE_min", "ADE_avg", "FDE_avg", "A_var", "F_var", "MASD"):
            metrics[f"{metric}_4s"] = float(row[f"{metric}_4s"]) / num_trajs
    return {
        "ok": not failures,
        "csv": str(csv_path),
        "csv_sha256": _sha256(csv_path),
        "all_rows": len(rows),
        "complete_rows": len(complete),
        "partial": int(row["partial"]),
        "failed_batches": failed_batches,
        "num_trajs": num_trajs,
        "metrics_4s": metrics,
        "failures": failures,
    }


def audit_run(run_dir: Path, history_dirs: List[Path], out_path: Optional[Path]) -> Dict[str, Any]:
    errors: List[str] = []
    prov_path = run_dir / "provenance.json"
    bounds_path = run_dir / "norm_bounds.json"
    diag_path = run_dir / "val_split_diagnostics.json"

    prov = json.loads(prov_path.read_text()) if prov_path.is_file() else None
    bounds = json.loads(bounds_path.read_text()) if bounds_path.is_file() else None
    diag = json.loads(diag_path.read_text()) if diag_path.is_file() else None

    if prov is None:
        errors.append("missing provenance.json")
    else:
        checks = {
            "use_video_gating": True,
            "val_embargo_frames": 190,
            "val_embargo_scope": "scene",
            "val_split_mode": "block",
            "epochs": 64,
            "seed": 42,
        }
        for k, expected in checks.items():
            if prov.get(k) != expected:
                errors.append(f"provenance.{k}={prov.get(k)!r}, expected {expected!r}")
    if bounds is None:
        errors.append("missing norm_bounds.json")
    if diag is None:
        errors.append("missing val_split_diagnostics.json")
    elif diag.get("embargo_frames") != 190 or diag.get("num_effective_train_windows", 0) <= 0:
        errors.append(f"invalid val_split_diagnostics: {diag}")

    run_updated = sorted(run_dir.glob("*_updated.yml"))
    if run_updated:
        cfg_yml = yaml.safe_load(run_updated[0].read_text())
        for key, expected in (
            ("k_preds", 20),
            ("denoising_head_preds", 20),
            ("sampling_steps", 10),
        ):
            if cfg_yml.get(key) != expected:
                errors.append(f"config {key}={cfg_yml.get(key)!r}, expected {expected!r}")
    else:
        errors.append("missing *_updated.yml")

    scene = prov.get("held_out_scene") if prov else None
    val = check_eval_csv(run_dir / "log" / "eval_val_metrics.csv", "val", scene)
    test = check_eval_csv(run_dir / "log" / "eval_test_metrics.csv", "test", scene)
    if not val["ok"]:
        errors.append(f"val CSV: {val.get('failures', val.get('error'))}")
    if not test["ok"]:
        errors.append(f"test CSV: {test.get('failures', test.get('error'))}")

    history = []
    for hdir in history_dirs:
        entry: Dict[str, Any] = {"history_dir": str(hdir)}
        bpath = hdir / "norm_bounds.json"
        if bounds_path.is_file() and bpath.is_file():
            entry["norm_bounds_match"] = _sha256(bounds_path) == _sha256(bpath)
            if not entry["norm_bounds_match"]:
                errors.append(f"norm_bounds.json differs from {hdir}")
        else:
            entry["norm_bounds_match"] = None
            errors.append(f"missing norm_bounds.json in {hdir} or {run_dir}")
        entry["config_diff"] = config_diff(run_dir, hdir)
        history.append(entry)

    base_cfg = Path("cfg/eth_ucy/cor_fm.yml")
    base_cfg_diff: Optional[Dict[str, Any]] = None
    if base_cfg.is_file():
        a = _flatten(yaml.safe_load(base_cfg.read_text()))
        if run_updated:
            b = _flatten(yaml.safe_load(run_updated[0].read_text()))
            base_cfg_diff = {
                "key": str(base_cfg),
                "diffs": [
                    {"key": k, "base": a.get(k, "<ABSENT>"), "canary": b.get(k, "<ABSENT>")}
                    for k in sorted(set(a) | set(b))
                    if a.get(k, "<ABSENT>") != b.get(k, "<ABSENT>")
                ],
            }

    report = {
        "run_dir": str(run_dir),
        "ok": not errors,
        "errors": errors,
        "provenance": prov,
        "norm_bounds": bounds,
        "val_split_diagnostics": diag,
        "val": val,
        "test": test,
        "history": history,
        "base_cfg_diff": base_cfg_diff,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="canary_v2 run directory to audit")
    p.add_argument("--history", type=Path, action="append", default=[],
                   help="historical Arm A/B run directory to diff against (repeatable)")
    p.add_argument("--out", type=Path, default=None,
                   help="audit JSON output path (default: <run_dir>/canary_v2_audit.json)")
    args = p.parse_args(argv)
    out = args.out if args.out is not None else args.run_dir / "canary_v2_audit.json"
    rep = audit_run(args.run_dir, args.history, out)
    t = rep["test"]
    v = rep["val"]
    print(f"[canary_v2_verify] {rep['run_dir']}: {'OK' if rep['ok'] else 'FAIL'}")
    print(f"  test: partial={t.get('partial')} failed_batches={t.get('failed_batches')} "
          f"num_trajs={t.get('num_trajs')} ADE_min_4s={t.get('metrics_4s', {}).get('ADE_min_4s')} "
          f"FDE_min_4s={t.get('metrics_4s', {}).get('FDE_min_4s')} "
          f"ADE_avg_4s={t.get('metrics_4s', {}).get('ADE_avg_4s')} "
          f"A_var_4s={t.get('metrics_4s', {}).get('A_var_4s')}")
    print(f"  val : partial={v.get('partial')} failed_batches={v.get('failed_batches')} "
          f"num_trajs={v.get('num_trajs')} ADE_min_4s={v.get('metrics_4s', {}).get('ADE_min_4s')}")
    for h in rep["history"]:
        cd = h["config_diff"]
        print(f"  vs {h['history_dir'].name}: norm_bounds_match={h['norm_bounds_match']} "
              f"config_diffs={cd.get('num_diffs')} (semantic={cd.get('num_semantic_diffs')})")
    for e in rep["errors"]:
        print(f"  ERROR: {e}", file=sys.stderr)
    print(f"  audit written: {out}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
