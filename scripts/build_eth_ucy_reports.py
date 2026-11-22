#!/usr/bin/env python3
"""Build ETH/UCY report artifacts from the completed LOSO matrix.

Writes ``loso_5x5_summary.csv``, ``metrics/test_metrics_tidy.csv`` and
``REPORT.md`` inside the run output root.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SCENES = ("eth", "hotel", "univ", "zara1", "zara2")
MODES = ("off", "static", "full")
HORIZONS = (1.2, 2.4, 3.6, 4.8)


def _read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _atomic_write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _float(value: object, default: float = float("nan")) -> float:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return default


def _fmt(value: float) -> str:
    return f"{value:.4f}" if value == value else "nan"


def build(out_root: Path, data_root: Path, features_root: Path, seed: int, k: int) -> dict:
    metrics_path = out_root / "loso_5x5_metrics.csv"
    rows = _read_rows(metrics_path)
    by_key = {(r.get("held_out_scene"), r.get("video_mode")): r for r in rows}

    summary_fields = [
        "video_mode",
        "n_scenes",
        "ade_min_mean",
        "fde_min_mean",
        "ade_avg_mean",
        "fde_avg_mean",
    ]
    summary_rows = []
    for mode in MODES:
        mode_rows = [r for r in rows if r.get("video_mode") == mode and r.get("status") == "ok"]
        if not mode_rows:
            continue
        summary_rows.append(
            {
                "video_mode": mode,
                "n_scenes": len(mode_rows),
                "ade_min_mean": f"{sum(_float(r['ade_min']) for r in mode_rows) / len(mode_rows):.6f}",
                "fde_min_mean": f"{sum(_float(r['fde_min']) for r in mode_rows) / len(mode_rows):.6f}",
                "ade_avg_mean": f"{sum(_float(r['ade_avg']) for r in mode_rows) / len(mode_rows):.6f}",
                "fde_avg_mean": f"{sum(_float(r['fde_avg']) for r in mode_rows) / len(mode_rows):.6f}",
            }
        )
    _atomic_write_csv(out_root / "loso_5x5_summary.csv", summary_fields, summary_rows)

    tidy_fields = [
        "run_id",
        "fold",
        "mode",
        "seed",
        "split",
        "n_agents",
        "n_windows",
        "K",
        "horizon_s",
        "metric",
        "value",
        "unit",
    ]
    tidy_rows = []
    metrics_dir = out_root / "test_metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for eval_path in sorted(metrics_dir.glob("*.csv")):
        if eval_path.name.startswith("test_metrics_tidy"):
            continue
        for row in _read_rows(eval_path):
            scene = row.get("eval_scene")
            mode = row.get("video_mode")
            if scene not in SCENES or mode not in MODES:
                continue
            n_agents = int(row.get("n_agents") or 0)
            for horizon_index, horizon in enumerate(HORIZONS, start=1):
                suffix = f"_{horizon_index}s"
                for key, value in row.items():
                    if not key.endswith(suffix):
                        continue
                    metric = key[: -len(suffix)]
                    tidy_rows.append(
                        {
                            "run_id": f"{scene}_{mode}",
                            "fold": scene,
                            "mode": mode,
                            "seed": f"train={seed};eval={seed}",
                            "split": row.get("split", "test"),
                            "n_agents": n_agents,
                            "n_windows": n_agents,
                            "K": k,
                            "horizon_s": f"{horizon:.1f}",
                            "metric": metric,
                            "value": value,
                            "unit": "m^2" if metric in {"A_var", "F_var"} else "m",
                        }
                    )
    _atomic_write_csv(metrics_dir / "test_metrics_tidy.csv", tidy_fields, tidy_rows)

    lines = [
        "# MoFlow ETH/UCY full-frame LOSO test report",
        "",
        "## Scope",
        "",
        f"- Data root: `{data_root}`",
        f"- Feature root: `{features_root}`",
        "- Preprocessing profile: `full_frame` (aspect-ratio-preserving Resize(224))",
        f"- Training and evaluation seed: `{seed}` (`--fix_random_seed --seed {seed}`)",
        "- Matrix: 5 held-out scenes x 3 video modes (`off`, `static`, `full`)",
        "- Test data: complete held-out scene test split, all windows/agents",
        f"- Sampling trajectories per window (K): `{k}`",
        "- Feature cache: exact `P=8` observed-frame union; preflight enforces "
        "`encoded == frames` for every scene",
        "",
        "## Test results at 4.8 s",
        "",
        "| Scene | Video | ADE_min | FDE_min | ADE_avg | FDE_avg | n |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        for mode in MODES:
            row = by_key.get((scene, mode))
            if not row:
                lines.append(f"| {scene} | {mode} | missing | missing | missing | missing | 0 |")
                continue
            lines.append(
                f"| {scene} | {mode} | {_fmt(_float(row.get('ade_min')))} | "
                f"{_fmt(_float(row.get('fde_min')))} | "
                f"{_fmt(_float(row.get('ade_avg')))} | "
                f"{_fmt(_float(row.get('fde_avg')))} | "
                f"{row.get('n_agents', '0')} |"
            )
    lines.extend(["", "## Equal-scene averages", "", "| Video | ADE_min | FDE_min |", "|---|---:|---:|"])
    for summary in summary_rows:
        lines.append(
            f"| {summary['video_mode']} | {_fmt(_float(summary['ade_min_mean']))} | "
            f"{_fmt(_float(summary['fde_min_mean']))} |"
        )
    lines.extend(
        [
            "",
            "## Artifacts and reproduction",
            "",
            "- `loso_5x5_metrics.csv`: one row per held-out scene and video mode.",
            "- `per_agent_metrics.csv`: paired per-window ADE/FDE for all three modes.",
            "- `test_metrics/`: raw evaluator CSVs plus the tidy 11-metric x 4-horizon table.",
            "- `logs/`: per-arm training/evaluation logs.",
            "- `checkpoints/`: deterministic seed-42 checkpoints (hashes recorded in the package).",
            "",
            "Regenerate with:",
            "",
            "```bash",
            "scripts/run_remote_fullframe_pipeline.sh --data-dir <TU_CLAUSTHAL_ROOT>",
            "```",
            "",
        ]
    )
    report_path = out_root / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "status": "ok",
        "summary_rows": len(summary_rows),
        "tidy_rows": len(tidy_rows),
        "per_mode": {s["video_mode"]: s for s in summary_rows},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default="results_eth_ucy/loso_5x5")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--features-root", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=20)
    args = parser.parse_args()
    out_root = Path(args.out_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    features_root = Path(args.features_root).expanduser().resolve()
    result = build(out_root, data_root, features_root, int(args.seed), int(args.k))
    print(
        f"[report] wrote {out_root / 'REPORT.md'}, "
        f"{result['tidy_rows']} tidy rows, {result['summary_rows']} summary rows",
        flush=True,
    )


if __name__ == "__main__":
    main()
