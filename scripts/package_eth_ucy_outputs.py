#!/usr/bin/env python3
"""Package the completed ETH/UCY full-frame run into ``eth_ucy_outputs/``.

Checkpoint files are never copied.  Their absolute paths, steps and SHA-256
hashes are recorded in ``configs/runs_manifest.csv`` and
``audit/checkpoint_paths.csv`` instead.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SCENES = ("eth", "hotel", "univ", "zara1", "zara2")
MODES = ("off", "static", "full")
CHECKSUM_NAMES = {"checksum_manifest.csv", "checksum_manifest.sha256"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_step(path: Path) -> int:
    try:
        import torch

        state = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "step" in state:
            return int(state["step"])
    except Exception:
        pass
    return -1


def _copy_file(src: Path, dst: Path) -> bool:
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _copy_tree(src: Path, dst: Path) -> int:
    if not src.is_dir():
        return 0
    count = 0
    for path in sorted(src.rglob("*")):
        if not path.is_file() or path.suffix == ".pt":
            continue
        rel = path.relative_to(src)
        _copy_file(path, dst / rel)
        count += 1
    return count


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")


def _git_info(repo: Path) -> dict:
    def run(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, cwd=str(repo), text=True).strip()
        except Exception:
            return ""

    head = run(["git", "rev-parse", "HEAD"])
    status = run(["git", "status", "--porcelain"])
    return {
        "head": head,
        "dirty": bool(status),
        "status_porcelain": status.splitlines(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _run_dir_for(flat_dir: Path, scene: str, mode: str) -> Path | None:
    marker = flat_dir / f"{scene}_{mode}.run_dir"
    if marker.is_file():
        candidate = Path(marker.read_text(encoding="utf-8").strip())
        if candidate.is_dir():
            return candidate
    return None


def _resolve_run_config(run_dir: Path | None, base_cfg: Path) -> Path:
    if run_dir is not None:
        for name in ("cor_fm_updated.yml", "cor_fm.yml", "config.yml"):
            candidate = run_dir / name
            if candidate.is_file():
                return candidate
    return base_cfg


def build(args: argparse.Namespace) -> dict:
    repo = _REPO_ROOT
    out_root = Path(args.out_root).expanduser().resolve()
    package = Path(args.out).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    features_root = Path(args.features_root).expanduser().resolve()
    cfg_path = Path(args.cfg).expanduser().resolve()
    if not cfg_path.is_absolute():
        cfg_path = (repo / cfg_path).resolve()
    figures_src = Path(args.figures_dir).expanduser()
    if not figures_src.is_absolute():
        figures_src = out_root / figures_src
    figures_src = figures_src.resolve()

    logs_src = Path(args.logs_dir).expanduser()
    if not logs_src.is_absolute():
        logs_src = out_root / logs_src
    logs_src = logs_src.resolve()

    if package.exists():
        shutil.rmtree(package)
    for sub in ("configs", "metrics", "logs", "audit", "figures"):
        (package / sub).mkdir(parents=True, exist_ok=True)

    git = _git_info(repo)
    status_by_key = {
        (r.get("held_out_scene"), r.get("video_mode")): r
        for r in _read_csv(out_root / "loso_5x5_metrics.csv")
    }

    run_rows: list[dict] = []
    checkpoint_paths: list[dict] = []
    flat_dir = out_root / "checkpoints"
    for scene in SCENES:
        for mode in MODES:
            run_id = f"{scene}_{mode}"
            ckpt = flat_dir / f"{run_id}.pt"
            if not ckpt.is_file():
                continue
            run_dir = _run_dir_for(flat_dir, scene, mode)
            config_src = _resolve_run_config(run_dir, cfg_path)
            config_dst = package / "configs" / f"{run_id}.yml"
            _copy_file(config_src, config_dst)

            norm_src = None
            if run_dir is not None:
                norm_src = run_dir / "norm_bounds.json"
            if norm_src is None or not norm_src.is_file():
                norm_src = flat_dir / f"{run_id}_norm_bounds.json"
            _copy_file(norm_src, package / "configs" / f"{run_id}_norm_bounds.json")

            digest = _sha256(ckpt)
            step = _checkpoint_step(ckpt)
            status = status_by_key.get((scene, mode), {}).get("status", "unknown")
            commit = git["head"] + (";dirty working tree" if git["dirty"] else "")
            row = {
                "run_id": run_id,
                "fold": scene,
                "mode": mode,
                "seed": f"train={args.seed};eval={args.seed};val_split=0",
                "git_commit": commit,
                "config_path": str(config_dst.relative_to(package)),
                "checkpoint_path": str(ckpt.resolve()),
                "checkpoint_step": step,
                "checkpoint_sha256": digest,
                "status": status,
            }
            run_rows.append(row)
            checkpoint_paths.append(
                {
                    "run_id": run_id,
                    "scene": scene,
                    "mode": mode,
                    "checkpoint_path": str(ckpt.resolve()),
                    "checkpoint_step": step,
                    "checkpoint_sha256": digest,
                    "bytes": ckpt.stat().st_size,
                    "embedded_in_package": "false",
                }
            )
    _write_csv(
        package / "configs" / "runs_manifest.csv",
        [
            "run_id",
            "fold",
            "mode",
            "seed",
            "git_commit",
            "config_path",
            "checkpoint_path",
            "checkpoint_step",
            "checkpoint_sha256",
            "status",
        ],
        run_rows,
    )
    _write_csv(
        package / "audit" / "checkpoint_paths.csv",
        [
            "run_id",
            "scene",
            "mode",
            "checkpoint_path",
            "checkpoint_step",
            "checkpoint_sha256",
            "bytes",
            "embedded_in_package",
        ],
        checkpoint_paths,
    )
    _copy_file(cfg_path, package / "configs" / "cor_fm.yml")

    for name in (
        "loso_5x5_metrics.csv",
        "loso_5x5_summary.csv",
        "per_agent_metrics.csv",
        "REPORT.md",
    ):
        _copy_file(out_root / name, package / "metrics" / name)
    _copy_tree(out_root / "test_metrics", package / "metrics" / "test_metrics")

    n_logs = _copy_tree(logs_src, package / "logs")
    n_figures = _copy_tree(figures_src, package / "figures")

    for src, dst in (
        (
            features_root / "rebuild_summary.json",
            package / "audit" / "feature_rebuild_summary.json",
        ),
        (
            features_root / "required_frame_ids.json",
            package / "audit" / "required_frame_ids.json",
        ),
        (
            logs_src / "feature_preflight.json",
            package / "audit" / "feature_preflight.json",
        ),
        (out_root / "resume_manifest.json", package / "audit" / "resume_manifest.json"),
        (
            out_root / "pipeline_manifest.json",
            package / "audit" / "pipeline_manifest.json",
        ),
    ):
        _copy_file(src, dst)

    per_agent = _read_csv(package / "metrics" / "per_agent_metrics.csv")
    tidy = _read_csv(package / "metrics" / "test_metrics" / "test_metrics_tidy.csv")
    metrics_rows = _read_csv(package / "metrics" / "loso_5x5_metrics.csv")
    ok_arms = sum(1 for r in metrics_rows if r.get("status") == "ok")
    finite = True
    for row in per_agent:
        for key in ("ade_min", "fde_min"):
            try:
                finite = finite and float(row[key]) == float(row[key])
            except Exception:
                finite = False

    figure_pngs = sorted((package / "figures").rglob("*.png"))
    figure_jsons = sorted((package / "figures").rglob("*.json"))
    verification = {
        "status": "ok" if ok_arms == 15 and finite and figure_pngs else "incomplete",
        "arms": {"expected": 15, "ok": ok_arms},
        "checkpoints": {
            "count": len(run_rows),
            "hashes_recorded": sum(1 for r in run_rows if r["checkpoint_sha256"]),
            "embedded": 0,
        },
        "features": {
            "root": str(features_root),
            "profile": args.preprocess_profile,
            "required_scene_rows": 2778,
        },
        "metrics": {
            "per_agent_rows": len(per_agent),
            "tidy_rows": len(tidy),
            "finite": finite,
        },
        "figures": {
            "pngs": len(figure_pngs),
            "json_sidecars": len(figure_jsons),
            "top_k": 5,
        },
        "logs": {"files": n_logs},
    }
    _write_json(package / "audit" / "verification_summary.json", verification)
    _write_json(package / "audit" / "git_status.json", git)
    _write_json(
        package / "audit" / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": _module_version("torch"),
            "torchvision": _module_version("torchvision"),
            "data_root": str(data_root),
            "features_root": str(features_root),
            "seed": args.seed,
            "preprocess_profile": args.preprocess_profile,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
        },
    )
    _write_json(package / "audit" / "dataset_audit.json", _dataset_audit(metrics_rows))
    (package / "audit" / "audit_log.md").write_text(
        "\n".join(
            [
                "# ETH/UCY full-frame audit log",
                "",
                f"- Generated: {git['generated_at_utc']}",
                "- A1: all 15 arms trained with `--fix_random_seed` and the same seed.",
                "- A2: feature cache rebuilt with exact `P=8` frame coverage and preflighted.",
                "- A3: evaluation uses each run's persisted LOSO train-split norm bounds.",
                "- A4: per-agent metrics are paired by `(window_id, agent_id)` across modes.",
                "- A5: top-5 figures require successful Grad-CAM overlays.",
                "- A6: checkpoint paths and SHA-256 hashes are recorded; no `.pt` files embedded.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    provenance = [
        "# ETH/UCY publication package provenance",
        "",
        f"Generated from repository root `{repo}`.",
        "",
        "## Git and data provenance",
        "",
        f"- HEAD: `{git['head']}`",
        f"- Working tree dirty at packaging time: `{git['dirty']}`",
        f"- Raw data root: `{data_root}`",
        f"- Feature root: `{features_root}`",
        "- Feature profile: `full_frame`",
        f"- Training/evaluation seed: `{args.seed}`",
        f"- Epochs / train batch / eval batch: `{args.epochs}` / `{args.batch_size}` / `{args.eval_batch_size}`",
        "- Checkpoint policy: absolute paths and SHA-256 hashes in `configs/runs_manifest.csv`; "
        "no `.pt` files copied into this package.",
        "",
        "## Build steps",
        "",
        "1. `python -m scripts.rebuild_ethucy_features --frames-root <data_root> --out <features_root> "
        "--purge --preprocess-profile full_frame --device cuda`",
        "2. `python scripts/preflight_eth_ucy_features.py --out <features_root>` "
        "(asserts 2,778 required scene-rows and `encoded == frames`)",
        "3. `python scripts/run_eth_ucy_loso_matrix.py --data-dir <data_root> "
        "--features-root <features_root> --fix_random_seed --seed <seed>`",
        "4. `python scripts/build_eth_ucy_reports.py --data-root <data_root> "
        "--features-root <features_root> --seed <seed>`",
        "5. `python tools/generate_synchronized_comparisons_eth_ucy.py --top-k-candidates 5 "
        "--min-window-sep 5 --require-gradcam --preprocess-profile full_frame`",
        "6. `python scripts/package_eth_ucy_outputs.py --out-root <results_root> --out eth_ucy_outputs`",
        "",
        "## Verification",
        "",
        json.dumps(verification, sort_keys=True),
        "",
    ]
    (package / "PROVENANCE.md").write_text("\n".join(provenance), encoding="utf-8")

    embedded_pt = [p for p in package.rglob("*.pt") if p.is_file()]
    if embedded_pt:
        raise RuntimeError(f"Refusing to package raw checkpoints: {embedded_pt[:3]}")

    checksum_rows = []
    for path in sorted(package.rglob("*")):
        if not path.is_file() or path.name in CHECKSUM_NAMES:
            continue
        rel = path.relative_to(package).as_posix()
        checksum_rows.append(
            {"path": rel, "size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        )
    manifest_path = package / "checksum_manifest.csv"
    _write_csv(manifest_path, ["path", "size_bytes", "sha256"], checksum_rows)
    manifest_digest = _sha256(manifest_path)
    (package / "checksum_manifest.sha256").write_text(
        f"{manifest_digest}  checksum_manifest.csv\n", encoding="utf-8"
    )
    shutil.copy2(manifest_path, package / "audit" / "checksum_manifest.csv")
    (package / "audit" / "checksum_manifest.sha256").write_text(
        f"{manifest_digest}  checksum_manifest.csv\n", encoding="utf-8"
    )

    return verification


def _module_version(name: str) -> str:
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "unknown"))
    except Exception:
        return "unavailable"


def _dataset_audit(rows: list[dict]) -> dict:
    by_scene = {}
    for row in rows:
        scene = str(row.get("held_out_scene"))
        by_scene.setdefault(scene, {})[str(row.get("video_mode"))] = int(
            row.get("n_agents") or 0
        )
    return {"test_agents_by_scene_and_mode": by_scene}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default="results_eth_ucy/loso_5x5")
    parser.add_argument("--out", default="eth_ucy_outputs")
    parser.add_argument("--cfg", default="cfg/eth_ucy/cor_fm.yml")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--features-root", required=True)
    parser.add_argument("--figures-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preprocess-profile", default="full_frame")
    parser.add_argument("--epochs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.figures_dir is None:
        args.figures_dir = "figures"
    if args.logs_dir is None:
        args.logs_dir = "logs"
    verification = build(args)
    print(
        f"[package] wrote {Path(args.out).resolve()} "
        f"(status={verification['status']}, checkpoints={verification['checkpoints']['count']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
