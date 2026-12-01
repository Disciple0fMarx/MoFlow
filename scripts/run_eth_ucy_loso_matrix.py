#!/usr/bin/env python3
"""Train/evaluate the deterministic ETH/UCY scene x video-mode matrix.

The full 5x3 matrix stays resumable from ``loso_5x5_metrics.csv``. Filtered or
variant gate runs (e.g. ``--scenes zara2,eth --modes full --variant pooled``)
get their own namespaced checkpoints/CSV/manifest, so the 10 legacy ``off`` and
``static`` checkpoints are never overwritten. Rows are complete only when
``status=ok`` and the checkpoint exists; the protocol fingerprint prevents
stale rows from a different seed/profile/data root from being reused.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SCENES = ("eth", "hotel", "univ", "zara1", "zara2")
MODES = ("off", "static", "full")
METRIC_FIELDS = (
    "held_out_scene",
    "video_mode",
    "split",
    "ade_min",
    "fde_min",
    "ade_avg",
    "fde_avg",
    "n_agents",
    "status",
    "checkpoint",
)


def _log(message: str) -> None:
    print(
        f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {message}",
        flush=True,
    )


def _parse_csv_list(value: str, choices: tuple[str, ...], flag: str) -> tuple[str, ...]:
    """Parse and validate a comma-separated CLI selection."""
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    if not items:
        raise ValueError(f"{flag} must contain at least one item")
    invalid = [item for item in items if item not in choices]
    if invalid:
        raise ValueError(
            f"{flag} contains unknown values: {invalid}; choose from {choices}"
        )
    return items


def _artifact_variant(args: argparse.Namespace) -> str:
    """Namespace for checkpoints/metrics so gate runs never touch the 15-arm baseline."""
    if args.variant:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.variant):
            raise ValueError("--variant must match [A-Za-z0-9][A-Za-z0-9_-]*")
        return args.variant
    if sorted(args.scenes) != sorted(SCENES) or sorted(args.modes) != sorted(MODES):
        return "selected"
    return ""


def _suffix(variant: str) -> str:
    return f"_{variant}" if variant else ""


def _run(cmd: list[str], log_path: Path, cwd: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    _log(f"run: {' '.join(cmd)}")
    with log_path.open("w", encoding="utf-8") as log_fh:
        log_fh.write(f"$ {' '.join(cmd)}\n")
        log_fh.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log_fh.write(line)
            log_fh.flush()
        rc = proc.wait()
    if rc != 0:
        _log(f"command failed with rc={rc}; see {log_path}")
    return rc


def _sha256(path: Path) -> str:
    import hashlib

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


def _atomic_write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _protocol(args: argparse.Namespace, variant: str = "") -> dict:
    protocol = {
        "seed": int(args.seed),
        "fix_random_seed": True,
        "preprocess_profile": "full_frame",
        "cfg": str(Path(args.cfg).resolve()),
        "data_root": str(Path(args.data_dir).resolve()),
        "features_root": str(Path(args.features_root).resolve()),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "eval_batch_size": int(args.eval_batch_size),
    }
    # Keep the legacy 15-arm fingerprint byte-compatible so existing results
    # still resume. Gate/variant runs get their own files and stricter marker.
    if variant:
        protocol.update(
            {
                "variant": variant,
                "scenes": list(args.scenes),
                "modes": list(args.modes),
                "full_video_contract": "pooled_512",
                "diversity_weight": (
                    None
                    if args.diversity_weight is None
                    else float(args.diversity_weight)
                ),
                "diversity_margin": (
                    None
                    if args.diversity_margin is None
                    else float(args.diversity_margin)
                ),
            }
        )
    return protocol


def _load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _prepare_resume(
    args: argparse.Namespace, out_root: Path, variant: str
) -> dict[tuple[str, str], dict]:
    suffix = _suffix(variant)
    metrics_path = out_root / f"loso_5x5_metrics{suffix}.csv"
    marker_path = out_root / f"resume_manifest{suffix}.json"
    wanted = _protocol(args, variant)
    marker_ok = False
    if marker_path.is_file():
        try:
            with marker_path.open("r", encoding="utf-8") as fh:
                marker_ok = json.load(fh) == wanted
        except Exception:
            marker_ok = False
    rows = _load_rows(metrics_path)
    if rows and not marker_ok:
        backup = metrics_path.with_name(
            f"loso_5x5_metrics{suffix}.preexisting.{int(time.time())}.csv"
        )
        shutil.move(str(metrics_path), str(backup))
        _log(f"protocol mismatch; moved old metrics to {backup}")
        rows = []
    with marker_path.open("w", encoding="utf-8") as fh:
        json.dump(wanted, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return {(str(r.get("held_out_scene")), str(r.get("video_mode"))): r for r in rows}


def _find_training_checkpoint(
    run_root: Path, scene: str, mode: str, since: float
) -> Path | None:
    run_root = run_root.resolve()
    if not run_root.is_dir():
        return None
    candidates: list[tuple[float, Path]] = []
    for run_dir in run_root.glob(f"*_{scene}_vm{mode}_*"):
        if not run_dir.is_dir():
            continue
        for name in ("checkpoint_best.pt", "checkpoint_last.pt"):
            ckpt = run_dir / "models" / name
            if not ckpt.is_file():
                continue
            mtime = ckpt.stat().st_mtime
            if mtime + 2.0 < since:
                continue
            candidates.append((mtime, ckpt))
            break
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], str(item[1])))
    return candidates[-1][1]


def _publish_checkpoint(
    src: Path, flat_dir: Path, scene: str, mode: str, variant_suffix: str = ""
) -> dict:
    flat_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{scene}_{mode}{variant_suffix}"
    dst = flat_dir / f"{stem}.pt"
    if dst.resolve() != src.resolve():
        shutil.copy2(src, dst)
    run_dir = src.parent.parent
    marker = flat_dir / f"{stem}.run_dir"
    marker.write_text(str(run_dir.resolve()) + "\n", encoding="utf-8")
    for name in ("norm_bounds.json", "cor_fm_updated.yml", "cor_fm.yml", "config.yml"):
        source = run_dir / name
        if source.is_file():
            source_suffix = source.suffix
            if source_suffix == ".json":
                target = flat_dir / f"{stem}_norm_bounds.json"
            else:
                target = flat_dir / f"{stem}{source_suffix}"
            shutil.copy2(source, target)
            break
    return {
        "checkpoint": str(dst.resolve()),
        "checkpoint_source": str(src.resolve()),
        "run_dir": str(run_dir.resolve()),
        "step": _checkpoint_step(dst),
        "sha256": _sha256(dst),
    }


def _read_eval_row(eval_csv: Path, checkpoint: str) -> dict:
    with eval_csv.open("r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError(f"empty evaluation CSV: {eval_csv}")
    row = rows[0]
    return {
        "ade_min": row.get("ade_min", ""),
        "fde_min": row.get("fde_min", ""),
        "ade_avg": row.get("ade_avg", ""),
        "fde_avg": row.get("fde_avg", ""),
        "n_agents": row.get("n_agents", ""),
        "status": "ok",
        "checkpoint": checkpoint,
    }


def _write_metrics(
    out_root: Path, rows: dict[tuple[str, str], dict], variant_suffix: str = ""
) -> None:
    ordered = []
    for scene in SCENES:
        for mode in MODES:
            row = rows.get((scene, mode))
            if row is None:
                row = {
                    "held_out_scene": scene,
                    "video_mode": mode,
                    "split": "test",
                    "ade_min": "nan",
                    "fde_min": "nan",
                    "ade_avg": "nan",
                    "fde_avg": "nan",
                    "n_agents": "0",
                    "status": "pending",
                    "checkpoint": "",
                }
            ordered.append({key: row.get(key, "") for key in METRIC_FIELDS})
    _atomic_write_csv(
        out_root / f"loso_5x5_metrics{variant_suffix}.csv", list(METRIC_FIELDS), ordered
    )


def _write_per_agent(out_root: Path, variant_suffix: str = "") -> int:
    raw_dir = out_root / "per_agent_raw"
    fields = ["fold", "mode", "window_id", "agent_id", "ade_min", "fde_min"]
    rows: list[dict] = []
    for scene in SCENES:
        for mode in MODES:
            path = raw_dir / f"{scene}_{mode}{variant_suffix}.csv"
            if path.is_file():
                with path.open("r", newline="", encoding="utf-8") as fh:
                    rows.extend(csv.DictReader(fh))
    rows.sort(
        key=lambda r: (
            r.get("fold", ""),
            r.get("mode", ""),
            int(r.get("window_id", -1)),
        )
    )
    _atomic_write_csv(out_root / f"per_agent_metrics{variant_suffix}.csv", fields, rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", default="cfg/eth_ucy/cor_fm.yml")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--features-root", required=True)
    parser.add_argument("--run-root", default="results_eth_ucy/cor_fm")
    parser.add_argument("--out-root", default="results_eth_ucy/loso_5x5")
    parser.add_argument("--epochs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--scenes",
        default=",".join(SCENES),
        help="Comma-separated held-out scenes to run (default: all five).",
    )
    parser.add_argument(
        "--modes",
        default=",".join(MODES),
        help="Comma-separated video modes to run (default: off,static,full).",
    )
    parser.add_argument(
        "--variant",
        default="",
        help="Artifact namespace for gate runs (e.g. pooled, pooled_div).",
    )
    parser.add_argument("--diversity-weight", type=float, default=None)
    parser.add_argument("--diversity-margin", type=float, default=None)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    args.scenes = _parse_csv_list(args.scenes, SCENES, "--scenes")
    args.modes = _parse_csv_list(args.modes, MODES, "--modes")

    repo = _REPO_ROOT
    data_dir = Path(args.data_dir).expanduser().resolve()
    features_root = Path(args.features_root).expanduser().resolve()
    run_root = (
        (repo / args.run_root).resolve()
        if not Path(args.run_root).is_absolute()
        else Path(args.run_root).resolve()
    )
    out_root = (
        (repo / args.out_root).resolve()
        if not Path(args.out_root).is_absolute()
        else Path(args.out_root).resolve()
    )
    cfg_path = (
        (repo / args.cfg).resolve()
        if not Path(args.cfg).is_absolute()
        else Path(args.cfg).resolve()
    )
    for name, path in (
        ("data dir", data_dir),
        ("features root", features_root),
        ("config", cfg_path),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{name} does not exist: {path}")

    for sub in ("checkpoints", "logs", "test_metrics", "per_agent_raw"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    variant = _artifact_variant(args)
    suffix = _suffix(variant)
    scenes = args.scenes
    modes = args.modes
    _log(
        f"selection: scenes={','.join(scenes)} modes={','.join(modes)} "
        f"variant={variant or 'baseline'} suffix={suffix or '(none)'}"
    )

    resume = _prepare_resume(args, out_root, variant)
    rows: dict[tuple[str, str], dict] = {}
    for key, row in resume.items():
        if key[0] in scenes and key[1] in modes:
            rows[key] = row

    for scene in scenes:
        for mode in modes:
            key = (scene, mode)
            stem = f"{scene}_{mode}{suffix}"
            ckpt = out_root / "checkpoints" / f"{stem}.pt"
            eval_csv = out_root / "test_metrics" / f"{stem}.csv"
            per_agent_csv = out_root / "per_agent_raw" / f"{stem}.csv"
            done = (
                not args.retrain
                and rows.get(key, {}).get("status") == "ok"
                and ckpt.is_file()
                and eval_csv.is_file()
                and per_agent_csv.is_file()
            )
            if done:
                rows[key]["checkpoint"] = str(ckpt.resolve())
                _log(f"RESUME {scene}/{mode}: complete")
                continue

            need_train = args.retrain or not ckpt.is_file()
            if need_train:
                started = time.time()
                train_cmd = [
                    sys.executable,
                    str(repo / "fm_eth.py"),
                    "--cfg",
                    str(cfg_path),
                    "--subset",
                    scene,
                    "--video_mode",
                    mode,
                    "--epochs",
                    str(args.epochs),
                    "--batch_size",
                    str(args.batch_size),
                    "--data_dir",
                    str(data_dir),
                    "--video_features_root",
                    str(features_root),
                    "--fix_random_seed",
                    "--seed",
                    str(args.seed),
                ]
                if variant:
                    train_cmd += ["--exp", variant]
                if args.diversity_weight is not None:
                    train_cmd += ["--diversity-weight", str(args.diversity_weight)]
                if args.diversity_margin is not None:
                    train_cmd += ["--diversity-margin", str(args.diversity_margin)]
                rc = _run(train_cmd, out_root / "logs" / f"{stem}_train.log", repo)
                if rc != 0:
                    rows[key] = {
                        "held_out_scene": scene,
                        "video_mode": mode,
                        "split": "test",
                        "ade_min": "nan",
                        "fde_min": "nan",
                        "ade_avg": "nan",
                        "fde_avg": "nan",
                        "n_agents": "0",
                        "status": "train_failed",
                        "checkpoint": "",
                    }
                    _write_metrics(out_root, rows, suffix)
                    continue
                source = _find_training_checkpoint(run_root, scene, mode, started)
                if source is None:
                    raise RuntimeError(
                        f"Training finished but no checkpoint found for {scene}/{mode} "
                        f"under {run_root} (newer than run start)"
                    )
                info = _publish_checkpoint(
                    source, out_root / "checkpoints", scene, mode, suffix
                )
                _log(
                    f"checkpoint {scene}/{mode}: {info['checkpoint']} "
                    f"step={info['step']} sha256={info['sha256'][:12]}"
                )
            else:
                info = {
                    "checkpoint": str(ckpt.resolve()),
                    "step": _checkpoint_step(ckpt),
                    "sha256": _sha256(ckpt),
                }

            eval_cmd = [
                sys.executable,
                str(repo / "tools" / "eval_eth_transfer.py"),
                "--cfg",
                str(cfg_path),
                "--ckpt",
                info["checkpoint"],
                "--data-dir",
                str(data_dir),
                "--features-root",
                str(features_root),
                "--norm-scene",
                scene,
                "--eval-scene",
                scene,
                "--split",
                "test",
                "--video-mode",
                mode,
                "--batch-size",
                str(args.eval_batch_size),
                "--seed",
                str(args.seed),
                "--condition",
                "baseline",
                "--out",
                str(out_root / "test_metrics" / stem),
                "--per-agent-out",
                str(per_agent_csv),
            ]
            rc = _run(eval_cmd, out_root / "logs" / f"{stem}_eval.log", repo)
            if rc != 0:
                rows[key] = {
                    "held_out_scene": scene,
                    "video_mode": mode,
                    "split": "test",
                    "ade_min": "nan",
                    "fde_min": "nan",
                    "ade_avg": "nan",
                    "fde_avg": "nan",
                    "n_agents": "0",
                    "status": "eval_failed",
                    "checkpoint": info["checkpoint"],
                }
                _write_metrics(out_root, rows, suffix)
                continue

            row = _read_eval_row(eval_csv, info["checkpoint"])
            row.update(
                {
                    "held_out_scene": scene,
                    "video_mode": mode,
                    "split": "test",
                }
            )
            rows[key] = row
            _write_metrics(out_root, rows, suffix)
            _write_per_agent(out_root, suffix)
            _log(f"DONE {scene}/{mode}: ADE={row['ade_min']} FDE={row['fde_min']}")

    _write_metrics(out_root, rows, suffix)
    n_rows = _write_per_agent(out_root, suffix)
    ok = sum(1 for row in rows.values() if row.get("status") == "ok")
    selected = len(scenes) * len(modes)
    _log(f"matrix complete: {ok}/{selected} ok, {n_rows} per-agent rows")


if __name__ == "__main__":
    main()
