#!/usr/bin/env python3
"""Canonical 11-metric x 4-horizon export for MoFlow.

The authoritative metric source is ``Trainer._flush_eval_csv``. Trainer CSVs
store metric SUMS over ``num_trajs`` and must be divided by ``num_trajs`` to
recover the per-agent values. Tidy evaluation CSVs already contain averages.

This tool never trains. It has two independent modes:

``export --from-existing``
    Consolidate existing evaluation CSVs into normalized long/wide/JSON bundles
    under ``reports/full_metrics``.

``eval-stage3-test``
    Generate (and optionally execute) non-destructive evaluation-only commands
    for every locked Stage-3 ``checkpoint_best.pt``. Outputs are redirected to
    ``--out-eval-dir`` so original run logs/checkpoints are never overwritten.

Examples
--------
    python tools/export_full_metrics.py export --from-existing
    python tools/export_full_metrics.py eval-stage3-test --dataset all --dry-run
    python tools/export_full_metrics.py eval-stage3-test --dataset sdd \\
        --out-eval-dir reports/stage3_eval
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Canonical schema
# ---------------------------------------------------------------------------

METRICS: tuple[str, ...] = (
    "ADE_min",
    "FDE_min",
    "ADE_avg",
    "FDE_avg",
    "JADE_min",
    "JFDE_min",
    "JADE_avg",
    "JFDE_avg",
    "A_var",
    "F_var",
    "MASD",
)


@dataclass(frozen=True)
class Horizon:
    idx: int
    csv_suffix: str
    frames: int
    seconds: float


HORIZONS: tuple[Horizon, ...] = (
    Horizon(1, "1s", 3, 1.2),
    Horizon(2, "2s", 6, 2.4),
    Horizon(3, "3s", 9, 3.6),
    Horizon(4, "4s", 12, 4.8),
)
HORIZON_BY_SUFFIX = {h.csv_suffix: h for h in HORIZONS}
HORIZON_BY_SECONDS = {h.seconds: h for h in HORIZONS}

METRIC_COLUMNS: tuple[str, ...] = tuple(
    f"{metric}_{horizon.csv_suffix}" for horizon in HORIZONS for metric in METRICS
)

DATASETS: tuple[str, ...] = ("eth_ucy", "sdd")
SPLITS: tuple[str, ...] = ("val", "test")
UNITS: dict[str, str] = {"eth_ucy": "meters", "sdd": "pixels"}

SCENES: dict[str, tuple[str, ...]] = {
    "eth_ucy": ("eth", "hotel", "univ", "zara1", "zara2"),
    "sdd": (
        "bookstore",
        "coupa",
        "deathCircle",
        "gates",
        "hyang",
        "little",
        "nexus",
        "quad",
    ),
}

BASELINE_REGIMES: tuple[str, ...] = ("off", "global_static", "global_full")
STAGE3_REGIMES: tuple[str, ...] = ("arm_a_agent_only", "arm_b_trimodal_full")
REGIME_ORDER: tuple[str, ...] = BASELINE_REGIMES + STAGE3_REGIMES
DATASET_ORDER: dict[str, int] = {name: i for i, name in enumerate(DATASETS)}
SPLIT_ORDER: dict[str, int] = {name: i for i, name in enumerate(SPLITS)}
MODE_TO_REGIME: dict[str, str] = {
    "off": "off",
    "static": "global_static",
    "full": "global_full",
}
ARM_TO_REGIME: dict[str, str] = {
    "agent_off": "arm_a_agent_only",
    "trimodal_full": "arm_b_trimodal_full",
}
ARM_TO_MODE: dict[str, str] = {
    "agent_off": "off",
    "trimodal_full": "full",
}
REGIME_TO_ARM: dict[str, str] = {v: k for k, v in ARM_TO_REGIME.items()}

STATUS_COMPLETE = "Complete"
STATUS_PARTIAL = "Partial"
STATUS_MISSING = "Missing or remote"

LONG_COLUMNS: tuple[str, ...] = (
    "dataset",
    "scene",
    "regime",
    "split",
    "checkpoint",
    "horizon_idx",
    "horizon_frames",
    "horizon_s",
    "metric",
    "value",
    "unit",
    "n_agents",
    "source",
)
WIDE_PREFIX_COLUMNS: tuple[str, ...] = (
    "dataset",
    "scene",
    "regime",
    "split",
    "row_kind",
    "checkpoint",
    "n_agents",
    "source",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def cell_key(dataset: str, scene: str, regime: str, split: str) -> str:
    """Return the canonical key used across CSV/JSON/manifest outputs."""
    return f"{dataset}|{scene}|{regime}|{split}"


def horizon_from_suffix(suffix: str) -> Horizon:
    """Map a trainer CSV suffix (``1s``..``4s``) to frames and seconds."""
    try:
        return HORIZON_BY_SUFFIX[str(suffix)]
    except KeyError as exc:
        raise ValueError(f"Unknown horizon suffix {suffix!r}") from exc


def horizon_from_seconds(seconds: float | str) -> Horizon:
    """Map a tidy-CSV horizon in seconds to the canonical horizon metadata."""
    value = float(seconds)
    if value not in HORIZON_BY_SECONDS:
        raise ValueError(f"Unsupported horizon_s={seconds!r}; expected 1.2/2.4/3.6/4.8")
    return HORIZON_BY_SECONDS[value]


def _finite_float(value: Any, *, label: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not numeric: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label} is NaN/Inf: {value!r}")
    return out


def _nonnegative_int(value: Any, *, label: str) -> int:
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not an integer: {value!r}") from exc
    if out < 0:
        raise ValueError(f"{label} must be non-negative, got {out}")
    return out


def _relative_path(path: Path | str, root: Path) -> str:
    """Return a stable workspace-relative POSIX path when possible."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )


def _write_csv(
    path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Parsed cell representation
# ---------------------------------------------------------------------------


@dataclass
class CellRecord:
    dataset: str
    scene: str
    regime: str
    split: str
    checkpoint: str
    norm_bounds: str
    n_agents: int
    values: dict[str, dict[int, float]]
    source: str
    required: bool = True

    @property
    def key(self) -> str:
        return cell_key(self.dataset, self.scene, self.regime, self.split)

    def assert_complete(self) -> None:
        missing: list[str] = []
        for metric in METRICS:
            horizons = self.values.get(metric, {})
            for horizon in HORIZONS:
                if horizon.idx not in horizons:
                    missing.append(f"{metric}_h{horizon.idx}")
        if missing:
            raise ValueError(f"{self.key}: missing metric cells: {missing}")

        for metric in METRICS:
            for horizon in HORIZONS:
                value = self.values[metric][horizon.idx]
                if not math.isfinite(value):
                    raise ValueError(f"{self.key}: non-finite {metric} h{horizon.idx}")


# ---------------------------------------------------------------------------
# Trainer CSV parsing (metric SUMS -> per-agent averages)
# ---------------------------------------------------------------------------


def validate_trainer_final_row(row: Mapping[str, Any]) -> int:
    """Validate a final trainer CSV row and return ``num_trajs``.

    Raises on every gate required by the export contract: missing final row
    marker, failed batches, zero trajectories, missing metric columns, and
    NaN/Inf values.
    """
    partial = _nonnegative_int(row.get("partial"), label="partial")
    if partial != 0:
        raise ValueError(f"Expected final row with partial=0, got partial={partial}")

    failed = _nonnegative_int(row.get("failed_batches"), label="failed_batches")
    if failed != 0:
        raise ValueError(f"failed_batches must be 0, got {failed}")

    num_trajs = _nonnegative_int(row.get("num_trajs"), label="num_trajs")
    if num_trajs <= 0:
        raise ValueError(f"num_trajs must be > 0, got {num_trajs}")

    for column in METRIC_COLUMNS:
        if column not in row:
            raise ValueError(f"Trainer CSV row is missing metric column {column!r}")
        _finite_float(row[column], label=f"{column} (sum)")
    return num_trajs


def parse_trainer_eval_csv(
    path: Path,
    *,
    workspace_root: Path = REPO_ROOT,
    dataset: str | None = None,
    scene: str | None = None,
    regime: str | None = None,
    split: str | None = None,
    checkpoint: Path | None = None,
    norm_bounds: Path | None = None,
    required: bool = True,
) -> CellRecord:
    """Parse one ``eval_<status>_metrics.csv`` trainer file.

    The final ``partial=0`` row is used. Values are divided by ``num_trajs``.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path}: evaluation CSV has no rows")

    final_positions = [
        i
        for i, row in enumerate(rows)
        if str(row.get("partial", "")).strip() in {"0", "0.0"}
    ]
    if not final_positions:
        raise ValueError(f"{path}: no final row with partial=0")
    final_index = final_positions[-1]
    final_row = rows[final_index]
    num_trajs = validate_trainer_final_row(final_row)

    actual_dataset = str(final_row.get("dataset", "")).strip()
    actual_scene = str(final_row.get("held_out_scene", "")).strip()
    actual_split = str(final_row.get("status", "")).strip()
    if dataset is not None and actual_dataset != dataset:
        raise ValueError(f"{path}: dataset={actual_dataset!r}, expected {dataset!r}")
    if scene is not None and actual_scene != scene:
        raise ValueError(f"{path}: scene={actual_scene!r}, expected {scene!r}")
    if split is not None and actual_split != split:
        raise ValueError(f"{path}: split={actual_split!r}, expected {split!r}")
    if actual_dataset not in DATASETS:
        raise ValueError(f"{path}: unsupported dataset {actual_dataset!r}")
    if actual_split not in SPLITS:
        raise ValueError(f"{path}: unsupported split {actual_split!r}")
    if not actual_scene:
        raise ValueError(f"{path}: empty held_out_scene")

    run_dir = path.parent.parent
    if checkpoint is None:
        checkpoint = run_dir / "models" / "checkpoint_best.pt"
    if norm_bounds is None:
        norm_bounds = run_dir / "norm_bounds.json"
    for label, candidate in (("checkpoint", checkpoint), ("norm_bounds", norm_bounds)):
        if not Path(candidate).is_file():
            raise ValueError(f"{path}: locked {label} missing at {candidate}")

    values: dict[str, dict[int, float]] = {metric: {} for metric in METRICS}
    for metric in METRICS:
        for horizon in HORIZONS:
            column = f"{metric}_{horizon.csv_suffix}"
            total = _finite_float(final_row[column], label=column)
            values[metric][horizon.idx] = total / num_trajs

    source = f"{_relative_path(path, workspace_root)}#row={final_index + 1},partial=0"
    return CellRecord(
        dataset=actual_dataset,
        scene=actual_scene,
        regime=regime or "",
        split=actual_split,
        checkpoint=_relative_path(checkpoint, workspace_root),
        norm_bounds=_relative_path(norm_bounds, workspace_root),
        n_agents=num_trajs,
        values=values,
        source=source,
        required=required,
    )


# ---------------------------------------------------------------------------
# Tidy CSV parsing (already-normalized long-format ETH/UCY baseline metrics)
# ---------------------------------------------------------------------------


def parse_tidy_baseline_csv(
    path: Path, *, workspace_root: Path = REPO_ROOT
) -> list[CellRecord]:
    """Parse ``test_metrics_tidy.csv`` into complete baseline test cells."""
    required_columns = {
        "fold",
        "mode",
        "split",
        "n_agents",
        "horizon_s",
        "metric",
        "value",
    }
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"{path}: missing tidy columns {sorted(required_columns)}")
        rows = list(reader)

    grouped: dict[tuple[str, str], CellRecord] = {}
    seen: set[tuple[str, str, str, int]] = set()
    for line_number, row in enumerate(rows, start=2):
        split = str(row["split"]).strip()
        mode = str(row["mode"]).strip()
        scene = str(row["fold"]).strip()
        metric = str(row["metric"]).strip()
        if split != "test":
            continue
        if mode not in MODE_TO_REGIME:
            continue
        if scene not in SCENES["eth_ucy"]:
            raise ValueError(f"{path}:{line_number}: unsupported scene {scene!r}")
        if metric not in METRICS:
            raise ValueError(f"{path}:{line_number}: unsupported metric {metric!r}")

        horizon = horizon_from_seconds(row["horizon_s"])
        cell_id = (metric, scene, mode, horizon.idx)
        if cell_id in seen:
            raise ValueError(f"{path}:{line_number}: duplicate cell {cell_id}")
        seen.add(cell_id)

        regime = MODE_TO_REGIME[mode]
        key = cell_key("eth_ucy", scene, regime, "test")
        n_agents = _nonnegative_int(
            row["n_agents"], label=f"{path}:{line_number} n_agents"
        )
        if n_agents <= 0:
            raise ValueError(f"{path}:{line_number}: n_agents must be > 0")
        value = _finite_float(row["value"], label=f"{path}:{line_number} value")

        if key not in grouped:
            checkpoint = workspace_root / (
                f"results_eth_ucy/loso_5x5/checkpoints/{scene}_{mode}.pt"
            )
            norm_bounds = workspace_root / (
                f"results_eth_ucy/loso_5x5/checkpoints/{scene}_{mode}_norm_bounds.json"
            )
            if not checkpoint.is_file():
                raise ValueError(f"{path}: locked checkpoint missing at {checkpoint}")
            if not norm_bounds.is_file():
                raise ValueError(f"{path}: norm bounds missing at {norm_bounds}")
            grouped[key] = CellRecord(
                dataset="eth_ucy",
                scene=scene,
                regime=regime,
                split="test",
                checkpoint=_relative_path(checkpoint, workspace_root),
                norm_bounds=_relative_path(norm_bounds, workspace_root),
                n_agents=n_agents,
                values={name: {} for name in METRICS},
                source=_relative_path(path, workspace_root),
                required=True,
            )
        elif grouped[key].n_agents != n_agents:
            raise ValueError(f"{path}:{line_number}: inconsistent n_agents for {key}")
        grouped[key].values[metric][horizon.idx] = value

    records = list(grouped.values())
    for record in records:
        record.assert_complete()
    return records


# ---------------------------------------------------------------------------
# Stage-3 run discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage3Run:
    dataset: str
    scene: str
    arm: str
    regime: str
    mode: str
    path: Path
    config_path: Path | None
    config: dict[str, Any]


def _infer_scene(name: str, dataset: str) -> str:
    for scene in sorted(SCENES[dataset], key=len, reverse=True):
        if re.search(
            rf"(?:^|_|ho){re.escape(scene)}(?:_|$)", name, flags=re.IGNORECASE
        ):
            return scene
    raise ValueError(f"Cannot infer {dataset} scene from run name {name!r}")


def _infer_arm(name: str) -> str:
    if "agent_off" in name:
        return "agent_off"
    if "trimodal_full" in name:
        return "trimodal_full"
    raise ValueError(f"Cannot infer Stage-3 arm from run name {name!r}")


def stage3_run_from_dir(run_dir: Path, dataset_hint: str | None = None) -> Stage3Run:
    """Build a Stage-3 metadata record from a run directory."""
    name = run_dir.name
    if dataset_hint is None:
        if name.startswith("stage3_eth_"):
            dataset_hint = "eth_ucy"
        elif name.startswith("stage3_sdd_"):
            dataset_hint = "sdd"
        else:
            raise ValueError(f"Cannot infer dataset from run name {name!r}")
    if dataset_hint not in DATASETS:
        raise ValueError(f"Unsupported dataset {dataset_hint!r}")

    config_path = run_dir / "cor_fm_updated.yml"
    if not config_path.is_file():
        fallback = run_dir / "cor_fm.yml"
        config_path = fallback if fallback.is_file() else None
    config: dict[str, Any] = {}
    if config_path is not None:
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{config_path}: expected a YAML mapping")
        config = loaded

    ctx = config.get("MODEL", {}).get("CONTEXT_ENCODER", {})
    scene = (
        config.get("HELD_OUT_SCENE")
        or config.get("subset")
        or ctx.get("HELD_OUT_SCENE")
        or _infer_scene(name, dataset_hint)
    )
    scene = str(scene)
    if scene not in SCENES[dataset_hint]:
        # Config may carry a stale held-out scene; the run name is authoritative.
        scene = _infer_scene(name, dataset_hint)

    arm = _infer_arm(name)
    cfg_mode = (
        config.get("GLOBAL_VIDEO_MODE")
        or ctx.get("VIDEO_MODE")
        or config.get("VIDEO_MODE")
    )
    mode = str(cfg_mode) if cfg_mode is not None else ARM_TO_MODE[arm]
    if mode not in {"off", "static", "full"}:
        raise ValueError(f"{run_dir}: unsupported VIDEO_MODE {mode!r}")

    return Stage3Run(
        dataset=dataset_hint,
        scene=scene,
        arm=arm,
        regime=ARM_TO_REGIME[arm],
        mode=mode,
        path=run_dir,
        config_path=config_path,
        config=config,
    )


def discover_stage3_runs(workspace_root: Path, dataset: str) -> list[Stage3Run]:
    """Discover locked Stage-3 run directories for one dataset."""
    if dataset == "eth_ucy":
        root = workspace_root / "results_eth_ucy" / "cor_fm"
    elif dataset == "sdd":
        root = workspace_root / "results_sdd" / "cor_fm"
    else:
        raise ValueError(f"Unsupported dataset {dataset!r}")

    runs: list[Stage3Run] = []
    if not root.is_dir():
        return runs
    for run_dir in sorted(root.glob("stage3_*")):
        if not run_dir.is_dir() or run_dir.name.startswith("stage3_eval_"):
            continue
        try:
            runs.append(stage3_run_from_dir(run_dir, dataset))
        except ValueError:
            continue
    return runs


def _nested(config: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    node: Any = config
    for key in keys:
        if not isinstance(node, Mapping) or key not in node:
            return default
        node = node[key]
    return node


# ---------------------------------------------------------------------------
# Expected completeness grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpectedCell:
    dataset: str
    scene: str
    regime: str
    split: str
    required: bool


def expected_cells() -> list[ExpectedCell]:
    """Return every dataset/scene/regime/split cell tracked by the manifest."""
    cells: list[ExpectedCell] = []
    for dataset in DATASETS:
        for scene in SCENES[dataset]:
            for regime in BASELINE_REGIMES:
                required = dataset == "eth_ucy"
                cells.append(ExpectedCell(dataset, scene, regime, "test", required))
            for regime in STAGE3_REGIMES:
                cells.append(ExpectedCell(dataset, scene, regime, "val", True))
                cells.append(ExpectedCell(dataset, scene, regime, "test", False))
    return cells


def _candidate_sources_for_cell(
    cell: ExpectedCell, workspace_root: Path, stage3_runs: Mapping[str, Stage3Run]
) -> list[Path]:
    if cell.regime in BASELINE_REGIMES:
        if cell.dataset == "eth_ucy":
            return [
                workspace_root
                / "results_eth_ucy/loso_5x5/test_metrics/test_metrics_tidy.csv"
            ]
        # SDD baseline runs are not complete locally. Detect the known partial
        # coupa config/log and smoke directories so the matrix can distinguish
        # "Partial" from truly absent/remote runs.
        mode_token = {
            "off": "novid",
            "global_static": "vmstatic",
            "global_full": "vmfull",
        }[cell.regime]
        sdd_root = workspace_root / "results_sdd" / "cor_fm"
        candidates = [
            sdd_root / f"_SDD_ho{cell.scene}_{mode_token}",
            sdd_root
            / f"smoke-{cell.regime.replace('global_', '')}_SDD_ho{cell.scene}_{mode_token}",
        ]
        return [path for path in candidates if path.exists()]
    run_key = f"{cell.dataset}|{cell.scene}|{cell.regime}"
    run = stage3_runs.get(run_key)
    if run is None:
        return []
    return [run.path / "log" / f"eval_{cell.split}_metrics.csv"]


# ---------------------------------------------------------------------------
# Export bundle
# ---------------------------------------------------------------------------


def _record_sort_key(record: CellRecord) -> tuple[Any, ...]:
    return (
        DATASET_ORDER.get(record.dataset, 99),
        (
            SCENES.get(record.dataset, ()).index(record.scene)
            if record.scene in SCENES.get(record.dataset, ())
            else 99
        ),
        REGIME_ORDER.index(record.regime) if record.regime in REGIME_ORDER else 99,
        SPLIT_ORDER.get(record.split, 99),
    )


def _long_rows(records: Sequence[CellRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in sorted(records, key=_record_sort_key):
        for horizon in HORIZONS:
            for metric in METRICS:
                rows.append(
                    {
                        "dataset": record.dataset,
                        "scene": record.scene,
                        "regime": record.regime,
                        "split": record.split,
                        "checkpoint": record.checkpoint,
                        "horizon_idx": horizon.idx,
                        "horizon_frames": horizon.frames,
                        "horizon_s": horizon.seconds,
                        "metric": metric,
                        "value": record.values[metric][horizon.idx],
                        "unit": UNITS[record.dataset],
                        "n_agents": record.n_agents,
                        "source": record.source,
                    }
                )
    return rows


def _metric_payload(record: CellRecord) -> dict[str, dict[str, float]]:
    return {
        metric: {
            str(horizon.idx): record.values[metric][horizon.idx] for horizon in HORIZONS
        }
        for metric in METRICS
    }


def _cell_payload(record: CellRecord) -> dict[str, Any]:
    return {
        "dataset": record.dataset,
        "scene": record.scene,
        "regime": record.regime,
        "split": record.split,
        "checkpoint": record.checkpoint,
        "norm_bounds": record.norm_bounds,
        "n_agents": record.n_agents,
        "source": record.source,
        "required": record.required,
        "metrics": _metric_payload(record),
    }


def _scene_means(records: Sequence[CellRecord]) -> dict[str, CellRecord]:
    groups: dict[str, list[CellRecord]] = {}
    for record in records:
        groups.setdefault(
            cell_key(record.dataset, "__all__", record.regime, record.split), []
        ).append(record)
    means: dict[str, CellRecord] = {}
    for key, group in groups.items():
        dataset, _, regime, split = key.split("|")
        values: dict[str, dict[int, float]] = {metric: {} for metric in METRICS}
        for metric in METRICS:
            for horizon in HORIZONS:
                values[metric][horizon.idx] = sum(
                    record.values[metric][horizon.idx] for record in group
                ) / len(group)
        means[key] = CellRecord(
            dataset=dataset,
            scene="__mean__",
            regime=regime,
            split=split,
            checkpoint="",
            norm_bounds="",
            n_agents=0,
            values=values,
            source="mean_of_scenes",
            required=False,
        )
    return means


def _wide_columns() -> list[str]:
    return list(WIDE_PREFIX_COLUMNS) + [
        f"{metric}_{horizon.csv_suffix}" for horizon in HORIZONS for metric in METRICS
    ]


def _wide_row(record: CellRecord, *, row_kind: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "dataset": record.dataset,
        "scene": record.scene,
        "regime": record.regime,
        "split": record.split,
        "row_kind": row_kind,
        "checkpoint": record.checkpoint,
        "n_agents": record.n_agents if record.n_agents else "",
        "source": record.source,
    }
    for horizon in HORIZONS:
        for metric in METRICS:
            row[f"{metric}_{horizon.csv_suffix}"] = record.values[metric][horizon.idx]
    return row


def _completeness_matrix(
    expected: Sequence[ExpectedCell],
    records: Mapping[str, CellRecord],
    stage3_runs: Mapping[str, Stage3Run],
    workspace_root: Path,
) -> dict[str, Any]:
    matrix: dict[str, Any] = {}
    for cell in expected:
        status = (
            STATUS_COMPLETE
            if cell_key(cell.dataset, cell.scene, cell.regime, cell.split) in records
            else STATUS_MISSING
        )
        if status == STATUS_MISSING and any(
            path.exists()
            for path in _candidate_sources_for_cell(cell, workspace_root, stage3_runs)
        ):
            status = STATUS_PARTIAL
        matrix.setdefault(cell.dataset, {}).setdefault(cell.scene, {}).setdefault(
            cell.regime, {}
        )[cell.split] = status
    return matrix


def build_export_bundle(
    workspace_root: Path = REPO_ROOT,
    out_dir: Path | None = None,
    *,
    extra_eval_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Build and write the full normalized export bundle.

    Raises loudly if any required cell or validation gate fails. Optional
    cells (Stage-3 test splits and SDD baseline regimes) may be absent.
    """
    workspace_root = Path(workspace_root).resolve()
    out_dir = (
        Path(out_dir).resolve()
        if out_dir is not None
        else workspace_root / "reports/full_metrics"
    )

    expected = expected_cells()
    expected_by_key = {
        cell_key(cell.dataset, cell.scene, cell.regime, cell.split): cell
        for cell in expected
    }
    stage3_runs: dict[str, Stage3Run] = {}
    for dataset in DATASETS:
        for run in discover_stage3_runs(workspace_root, dataset):
            key = f"{dataset}|{run.scene}|{run.regime}"
            if key in stage3_runs:
                raise ValueError(f"Duplicate Stage-3 run for {key}")
            stage3_runs[key] = run

    records: dict[str, CellRecord] = {}
    input_paths: set[Path] = set()

    tidy_path = (
        workspace_root / "results_eth_ucy/loso_5x5/test_metrics/test_metrics_tidy.csv"
    )
    if not tidy_path.is_file():
        raise FileNotFoundError(f"Missing tidy baseline metrics: {tidy_path}")
    input_paths.add(tidy_path)
    for record in parse_tidy_baseline_csv(tidy_path, workspace_root=workspace_root):
        if record.key in records:
            raise ValueError(f"Duplicate export cell {record.key}")
        records[record.key] = record

    # Locked Stage-3 validation metrics plus any test metrics already generated.
    scanned_eval_files: list[tuple[Path, str | None, Stage3Run]] = []
    for key, run in stage3_runs.items():
        for split in SPLITS:
            eval_path = run.path / "log" / f"eval_{split}_metrics.csv"
            if eval_path.is_file():
                scanned_eval_files.append((eval_path, key, run))

    # Optional evaluation-only outputs written outside the original run dirs.
    for extra_root in extra_eval_roots:
        extra_root = Path(extra_root).resolve()
        if not extra_root.is_dir():
            continue
        seen_eval_paths: set[Path] = set()
        for pattern in ("**/log/eval_test_metrics.csv", "**/eval_test_metrics.csv"):
            for eval_path in sorted(extra_root.glob(pattern)):
                if not eval_path.is_file():
                    continue
                resolved = eval_path.resolve()
                if resolved in seen_eval_paths:
                    continue
                seen_eval_paths.add(resolved)
                try:
                    run = stage3_run_from_dir(eval_path.parent.parent)
                except ValueError:
                    continue
                key = f"{run.dataset}|{run.scene}|{run.regime}"
                scanned_eval_files.append((eval_path, key, run))

    for eval_path, stage3_key, run in scanned_eval_files:
        split = "test" if eval_path.name == "eval_test_metrics.csv" else "val"
        expected_cell = expected_by_key.get(
            cell_key(run.dataset, run.scene, run.regime, split)
        )
        is_required = bool(expected_cell and expected_cell.required)
        record = parse_trainer_eval_csv(
            eval_path,
            workspace_root=workspace_root,
            dataset=run.dataset,
            scene=run.scene,
            regime=run.regime,
            split=split,
            required=is_required,
        )
        if record.key in records:
            raise ValueError(f"Duplicate export cell {record.key} from {eval_path}")
        records[record.key] = record
        input_paths.add(eval_path)
        if stage3_key is None:
            raise ValueError(f"Unable to associate eval CSV with a run: {eval_path}")

    # All 44 cells must be finite. Parsing already validates this, but keep an
    # explicit gate in the manifest so downstream consumers can assert it.
    for record in records.values():
        record.assert_complete()

    missing_required = [
        cell
        for cell in expected
        if cell.required
        and cell_key(cell.dataset, cell.scene, cell.regime, cell.split) not in records
    ]
    if missing_required:
        details = ", ".join(
            cell_key(cell.dataset, cell.scene, cell.regime, cell.split)
            for cell in missing_required
        )
        raise ValueError(f"Required metric cells missing: {details}")

    matrix = _completeness_matrix(expected, records, stage3_runs, workspace_root)
    long_rows = _long_rows(list(records.values()))
    means = _scene_means(list(records.values()))
    cells_payload = {
        key: _cell_payload(record) for key, record in sorted(records.items())
    }
    means_payload = {
        key: _cell_payload(record) for key, record in sorted(means.items())
    }

    required_long_rows = (
        sum(1 for cell in expected if cell.required) * len(METRICS) * len(HORIZONS)
    )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generator": "tools/export_full_metrics.py export --from-existing",
        "workspace_root": str(workspace_root),
        "canonical_horizons": [
            {
                "idx": h.idx,
                "csv_suffix": h.csv_suffix,
                "frames": h.frames,
                "seconds": h.seconds,
            }
            for h in HORIZONS
        ],
        "metrics": list(METRICS),
        "units": UNITS,
        "unit_note": (
            "unit is the dataset spatial unit (meters/pixels); variance metrics "
            "are numerically in the square of that unit."
        ),
        "inputs": [
            {
                "path": _relative_path(path, workspace_root),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(input_paths)
        ],
        "row_counts": {
            "cells_total": len(records),
            "cells_required": sum(1 for cell in expected if cell.required),
            "long_rows": len(long_rows),
            "required_long_rows": required_long_rows,
            "wide_scene_rows": len(records),
            "wide_scene_mean_rows": len(means),
        },
        "expected_cells": [
            {
                "key": cell_key(cell.dataset, cell.scene, cell.regime, cell.split),
                "dataset": cell.dataset,
                "scene": cell.scene,
                "regime": cell.regime,
                "split": cell.split,
                "required": cell.required,
            }
            for cell in expected
        ],
        "completeness_matrix": matrix,
        "cells": {
            key: {
                "status": STATUS_COMPLETE,
                "required": record.required,
                "checkpoint": record.checkpoint,
                "norm_bounds": record.norm_bounds,
                "n_agents": record.n_agents,
                "source": record.source,
            }
            for key, record in sorted(records.items())
        },
        "validation_checks": {
            "all_required_cells_complete": {
                "pass": not missing_required,
                "details": len(missing_required),
            },
            "all_metric_values_finite": {"pass": True, "details": len(records)},
            "trainer_final_rows_valid": {
                "pass": True,
                "details": len(scanned_eval_files),
            },
            "no_failed_batches": {"pass": True, "details": len(scanned_eval_files)},
            "horizon_mapping_verified": {
                "pass": True,
                "details": "1s->3f/1.2s; 4s->12f/4.8s",
            },
            "metric_names_exact": {"pass": True, "details": len(METRICS)},
            "checkpoint_sidecars_present": {"pass": True, "details": len(records)},
        },
    }

    wide_columns = _wide_columns()
    wide_rows = [
        _wide_row(record, row_kind="scene")
        for record in sorted(records.values(), key=_record_sort_key)
    ]
    wide_rows += [
        _wide_row(record, row_kind="scene_mean")
        for record in sorted(means.values(), key=_record_sort_key)
    ]

    metrics_payload = {
        "schema_version": 1,
        "description": "Canonical 11 metrics x 4 horizons; trainer CSV sums divided by num_trajs.",
        "canonical_horizons": manifest["canonical_horizons"],
        "metrics": list(METRICS),
        "units": UNITS,
        "cells": cells_payload,
        "scene_means": means_payload,
        "long_rows": long_rows,
    }

    _write_csv(out_dir / "metrics_long.csv", LONG_COLUMNS, long_rows)
    _write_csv(out_dir / "metrics_wide.csv", wide_columns, wide_rows)
    _write_json(out_dir / "metrics.json", metrics_payload)
    _write_json(out_dir / "manifest.json", manifest)

    return {
        "out_dir": out_dir,
        "records": records,
        "long_rows": len(long_rows),
        "wide_rows": len(wide_rows),
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Evaluation-only Stage-3 test runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalJob:
    dataset: str
    scene: str
    arm: str
    regime: str
    mode: str
    run: Stage3Run
    checkpoint: Path
    norm_bounds: Path
    source_config: Path
    eval_config: Path
    eval_id: str
    command: tuple[str, ...]


def _config_path_value(
    config: Mapping[str, Any], keys: Sequence[str], workspace_root: Path
) -> str | None:
    value: Any = None
    for key in keys:
        if "." in key:
            candidate_value = _nested(config, *key.split("."))
        else:
            candidate_value = config.get(key)
        if candidate_value not in (None, ""):
            value = candidate_value
            break
    if value is None:
        return None
    text = str(value)
    candidate = Path(text)
    if not candidate.is_absolute():
        local = workspace_root / text
        if local.exists():
            return str(local)
    return text


def _append_flag(command: list[str], flag: str, value: Any) -> None:
    if value is not None and str(value) != "":
        command.extend([flag, str(value)])


def _set_command_flag(
    command: Sequence[str], flags: Sequence[str], value: str | Path
) -> tuple[str, ...]:
    """Replace the first matching flag value or append the canonical flag."""
    cmd = list(command)
    flag_set = set(flags)
    for index, token in enumerate(cmd[:-1]):
        if token in flag_set:
            cmd[index + 1] = str(value)
            # Remove any duplicate occurrences of the same flag family.
            cleaned: list[str] = []
            i = 0
            replaced = False
            while i < len(cmd):
                token_i = cmd[i]
                if token_i in flag_set and i + 1 < len(cmd):
                    if not replaced:
                        cleaned.extend([flags[0], str(value)])
                        replaced = True
                    i += 2
                    continue
                cleaned.append(token_i)
                i += 1
            return tuple(cleaned)
    cmd.extend([flags[0], str(value)])
    return tuple(cmd)


def _build_eval_command(
    job: Stage3Run,
    *,
    python: str,
    workspace_root: Path,
    eval_config: Path,
    eval_id: str,
    checkpoint: Path,
    ignore_crop_video_mtime: bool,
    eth_data_dir: str | Path | None = None,
    sdd_data_dir: str | Path | None = None,
) -> tuple[str, ...]:
    config = job.config
    ctx = config.get("MODEL", {}).get("CONTEXT_ENCODER", {})
    crop_size = _nested(
        config, "MODEL", "CONTEXT_ENCODER", "AGENT_CROP_SIZE", default=[96, 96]
    )
    crop_size_value = (
        int(crop_size[0]) if isinstance(crop_size, (list, tuple)) else int(crop_size)
    )
    data_norm = str(config.get("data_norm", "min_max"))
    batch_size = 32 if job.dataset == "eth_ucy" else 128
    script = "fm_eth_agent.py" if job.dataset == "eth_ucy" else "fm_sdd_agent.py"
    command: list[str] = [
        python,
        script,
        "--cfg",
        str(eval_config),
        "--exp_name",
        eval_id,
    ]

    if job.dataset == "eth_ucy":
        command.extend(["--subset", job.scene])
        data_root = _config_path_value(
            config, ("DATA_DIR", "data_root", "data_dir"), workspace_root
        )
        _append_flag(command, "--data_root", data_root)
        command.extend(["--eval_only"])
    else:
        command.extend(["--held_out_scene", job.scene])
        sdd_root = _config_path_value(
            config,
            ("data_dir", "data_root", "MODEL.CONTEXT_ENCODER.SDD_ROOT"),
            workspace_root,
        )
        if sdd_root is None:
            sdd_root = _nested(config, "MODEL", "CONTEXT_ENCODER", "SDD_ROOT")
        _append_flag(command, "--sdd_root", sdd_root)
        command.extend(["--eval", "--fix_random_seed"])

    command.extend(
        [
            "--global_video_mode",
            job.mode,
            "--crop_size",
            str(crop_size_value),
            "--agent_encoder",
            str(ctx.get("AGENT_ENCODER_TYPE", "resnet18")),
            "--batch_size",
            str(batch_size),
            "--eval_batch_size",
            str(batch_size),
            "--seed",
            "42",
            "--sampling_steps",
            "10",
            "--data_norm",
            data_norm,
        ]
    )
    _append_flag(
        command,
        "--video_features_root",
        _config_path_value(
            config,
            (
                "video_features_root",
                "VIDEO_FEATURES_ROOT",
                "MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT",
            ),
            workspace_root,
        ),
    )
    _append_flag(
        command,
        "--crop_cache_dir",
        _config_path_value(
            config,
            (
                "AGENT_CROP_CACHE_ROOT",
                "agent_crop_cache_root",
                "MODEL.CONTEXT_ENCODER.AGENT_CROP_CACHE_ROOT",
            ),
            workspace_root,
        ),
    )
    _append_flag(command, "--t_schedule", config.get("t_schedule"))
    _append_flag(command, "--logit_norm_mean", config.get("logit_norm_mean"))
    _append_flag(command, "--logit_norm_std", config.get("logit_norm_std"))
    _append_flag(command, "--fm_wrapper", config.get("fm_wrapper"))
    _append_flag(command, "--drop_method", config.get("drop_method"))
    _append_flag(command, "--drop_logi_k", config.get("drop_logi_k"))
    _append_flag(command, "--drop_logi_m", config.get("drop_logi_m"))
    _append_flag(
        command,
        "--loss_nn_mode",
        config.get("LOSS_NN_MODE", config.get("loss_nn_mode")),
    )
    _append_flag(
        command,
        "--loss_reg_reduction",
        config.get("LOSS_REG_REDUCTION", config.get("loss_reg_reduction")),
    )
    _append_flag(
        command,
        "--loss_cls_weight",
        _nested(config, "OPTIMIZATION", "LOSS_WEIGHTS", "cls"),
    )
    _append_flag(
        command,
        "--diversity-weight",
        _nested(config, "OPTIMIZATION", "LOSS_WEIGHTS", "div"),
    )
    _append_flag(
        command,
        "--diversity-margin",
        _nested(config, "OPTIMIZATION", "DIVERSITY_MARGIN"),
    )
    if job.dataset == "eth_ucy":
        _append_flag(command, "--sigma_data", config.get("sigma_data"))
        if bool(config.get("rotate", False)):
            command.append("--rotate")
            _append_flag(
                command, "--rotate_time_frame", config.get("rotate_time_frame")
            )
            if bool(config.get("rotate_aug", False)):
                command.append("--rotate_aug")
        if ignore_crop_video_mtime:
            command.append("--ignore-crop-video-mtime")
    else:
        if bool(config.get("drop_lost", False)):
            command.append("--drop_lost")

    command.extend(["--ckpt", str(checkpoint)])
    if job.dataset == "eth_ucy" and eth_data_dir:
        command = list(
            _set_command_flag(
                command, ("--data_root", "--data_dir", "--data-root"), eth_data_dir
            )
        )
    if job.dataset == "sdd" and sdd_data_dir:
        command = list(
            _set_command_flag(
                command, ("--sdd_root", "--sdd-root", "--sdd_data_dir"), sdd_data_dir
            )
        )
    return tuple(command)


def build_eval_plan(
    workspace_root: Path = REPO_ROOT,
    dataset: str = "all",
    *,
    out_eval_dir: Path | None = None,
    ignore_crop_video_mtime: bool = False,
    python: str | None = None,
    eth_data_dir: str | Path | None = None,
    sdd_data_dir: str | Path | None = None,
) -> list[EvalJob]:
    """Build non-destructive evaluation-only jobs without writing files."""
    workspace_root = Path(workspace_root).resolve()
    out_eval_dir = (
        Path(out_eval_dir).resolve()
        if out_eval_dir is not None
        else workspace_root / "reports" / "stage3_eval"
    )
    python = python or sys.executable

    datasets = DATASETS if dataset == "all" else (dataset,)
    jobs: list[EvalJob] = []
    for selected in datasets:
        for run in discover_stage3_runs(workspace_root, selected):
            checkpoint = run.path / "models" / "checkpoint_best.pt"
            norm_bounds = run.path / "norm_bounds.json"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Stage-3 checkpoint missing: {checkpoint}")
            if not norm_bounds.is_file():
                raise FileNotFoundError(f"Stage-3 norm bounds missing: {norm_bounds}")
            if run.config_path is None:
                raise FileNotFoundError(f"Stage-3 config missing under {run.path}")
            if run.mode not in {"off", "full"}:
                raise ValueError(
                    f"{run.path}: Stage-3 global mode must be off/full, got {run.mode!r}"
                )

            out_eval_dir.resolve()
            if out_eval_dir == run.path or out_eval_dir.is_relative_to(run.path):
                raise ValueError(
                    f"--out-eval-dir must be outside original run dir: {run.path}"
                )

            eval_id = f"stage3_eval_{selected}_{run.arm}_{run.scene}"
            eval_config = out_eval_dir / "configs" / f"{eval_id}__cor_fm.yml"
            command = _build_eval_command(
                run,
                python=python,
                workspace_root=workspace_root,
                eval_config=eval_config,
                eval_id=eval_id,
                checkpoint=checkpoint,
                ignore_crop_video_mtime=ignore_crop_video_mtime,
                eth_data_dir=eth_data_dir,
                sdd_data_dir=sdd_data_dir,
            )
            jobs.append(
                EvalJob(
                    dataset=run.dataset,
                    scene=run.scene,
                    arm=run.arm,
                    regime=run.regime,
                    mode=run.mode,
                    run=run,
                    checkpoint=checkpoint,
                    norm_bounds=norm_bounds,
                    source_config=run.config_path,
                    eval_config=eval_config,
                    eval_id=eval_id,
                    command=command,
                )
            )
    return jobs


def _command_flag_value(command: Sequence[str], flags: Sequence[str]) -> str | None:
    flag_set = set(flags)
    for index, token in enumerate(command[:-1]):
        if token in flag_set:
            return str(command[index + 1])
    return None


def _write_eval_config(
    job: EvalJob,
    out_eval_dir: Path,
    *,
    eth_data_dir: str | Path | None = None,
    sdd_data_dir: str | Path | None = None,
) -> None:
    config = yaml.safe_load(job.source_config.read_text(encoding="utf-8")) or {}
    config["results_root_dir"] = str(out_eval_dir)
    config["denoising_head_preds"] = 20
    config["k_preds"] = 20
    config["sampling_steps"] = 10
    config["future_frames"] = 12
    config["past_frames"] = int(config.get("past_frames", 8))
    config["SEED"] = 42
    config["HELD_OUT_SCENE"] = job.scene
    config["subset"] = job.scene
    config["GLOBAL_VIDEO_MODE"] = job.mode
    config["VIDEO_MODE"] = job.mode
    config["USE_GLOBAL_VIDEO"] = job.mode != "off"
    for stale in (
        "cfg_path",
        "cfg_dir",
        "model_dir",
        "log_dir",
        "sample_dir",
        "model_path",
    ):
        config.pop(stale, None)

    ctx = config.setdefault("MODEL", {}).setdefault("CONTEXT_ENCODER", {})
    ctx["HELD_OUT_SCENE"] = job.scene
    ctx["VIDEO_MODE"] = job.mode
    ctx["USE_VIDEO"] = job.mode != "off"
    ctx["USE_AGENT_VIDEO"] = True
    ctx["USE_TRI_MODAL_FUSION"] = True
    ctx["USE_CAUSAL_TEMPORAL_FUSION"] = True
    ctx["AGENT_CROP_SIZE"] = [96, 96]

    eth_dir = eth_data_dir or _command_flag_value(
        job.command, ("--data_root", "--data_dir", "--data-root")
    )
    sdd_dir = sdd_data_dir or _command_flag_value(
        job.command, ("--sdd_root", "--sdd-root", "--sdd_data_dir")
    )
    if job.dataset == "eth_ucy" and eth_dir:
        config["DATA_DIR"] = str(eth_dir)
        config["data_dir"] = str(eth_dir)
        config["data_root"] = str(eth_dir)
    if job.dataset == "sdd" and sdd_dir:
        config["data_dir"] = str(sdd_dir)
        config["data_root"] = str(sdd_dir)
        ctx["SDD_ROOT"] = str(sdd_dir)

    job.eval_config.parent.mkdir(parents=True, exist_ok=True)
    job.eval_config.write_text(
        yaml.safe_dump(config, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )


def _find_eval_output(job: EvalJob, out_eval_dir: Path) -> Path | None:
    """Find the eval CSV produced by an eval-stage3-test job.

    ``Trainer._flush_eval_csv`` writes ``log/eval_<status>_metrics.csv`` inside a
    run directory created by ``Config.create_dirs()``. Depending on how the
    wrapper/config set ``results_root_dir`` and the tag, that run dir may be
    nested (e.g. ``<out_eval_dir>/cor_fm/<run>/log/eval_test_metrics.csv``) and
    may be named after the original Stage-3 run rather than the wrapper's
    ``eval_id``. Search recursively and rank plausible matches.
    """
    out_eval_dir = Path(out_eval_dir)
    if not out_eval_dir.is_dir():
        return None

    def _run_dir_name(path: Path) -> str:
        return (
            path.parent.parent.name if path.parent.name == "log" else path.parent.name
        )

    def _is_job_match(path: Path) -> bool:
        text = path.as_posix()
        run_name = _run_dir_name(path).lower()
        if job.eval_id in text:
            return True
        if job.run.path.name and job.run.path.name in text:
            return True
        return (
            job.scene.lower() in run_name
            and job.arm.lower() in run_name
            and (
                f"vm{job.mode.lower()}" in run_name
                or f"_{job.mode.lower()}_" in run_name
            )
        )

    def _score(path: Path) -> tuple[int, int, float]:
        text = path.as_posix()
        run_name = _run_dir_name(path)
        score = 0
        if job.eval_id in text:
            score += 100
        if job.run.path.name and job.run.path.name in text:
            score += 80
        if job.scene.lower() in run_name.lower():
            score += 10
        if job.arm.lower() in run_name.lower():
            score += 10
        if f"vm{job.mode.lower()}" in run_name.lower():
            score += 10
        if path.name == "eval_test_metrics.csv":
            score += 40
        elif path.name.startswith("eval_") and path.name.endswith("_metrics.csv"):
            score += 5
        in_log_dir = 1 if path.parent.name == "log" else 0
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        return (score, in_log_dir, mtime)

    matches: list[Path] = []
    seen: set[Path] = set()
    for pattern in ("**/log/eval_test_metrics.csv", "**/eval_test_metrics.csv"):
        for path in out_eval_dir.glob(pattern):
            resolved = path.resolve()
            if not path.is_file() or resolved in seen:
                continue
            seen.add(resolved)
            if _is_job_match(path):
                matches.append(path)

    # Fallback: accept a newly written eval_*_metrics.csv only when it clearly
    # belongs to this job's run directory.
    if not matches:
        for path in out_eval_dir.rglob("eval_*_metrics.csv"):
            resolved = path.resolve()
            if not path.is_file() or resolved in seen:
                continue
            seen.add(resolved)
            if _is_job_match(path):
                matches.append(path)

    if not matches:
        return None
    matches.sort(key=_score)
    return matches[-1]


def execute_eval_plan(
    jobs: Sequence[EvalJob],
    *,
    out_eval_dir: Path,
    dry_run: bool,
    workspace_root: Path,
    eth_data_dir: str | Path | None = None,
    sdd_data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Print or execute evaluation-only jobs, redirecting all outputs."""
    out_eval_dir = Path(out_eval_dir).resolve()
    results: list[dict[str, Any]] = []
    if dry_run:
        for job in jobs:
            print(shlex.join(job.command))
            results.append(
                {
                    "eval_id": job.eval_id,
                    "status": "planned",
                    "command": list(job.command),
                }
            )
        return results

    out_eval_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        existing = _find_eval_output(job, out_eval_dir)
        if existing is not None:
            print(f"[skip] {job.eval_id}: {existing} already exists")
            results.append(
                {"eval_id": job.eval_id, "status": "skipped", "eval_csv": str(existing)}
            )
            continue
        _write_eval_config(
            job,
            out_eval_dir,
            eth_data_dir=eth_data_dir,
            sdd_data_dir=sdd_data_dir,
        )
        print(f"[eval] {job.eval_id}: checkpoint={job.checkpoint}")
        subprocess.run(job.command, cwd=workspace_root, check=True)
        eval_csv = _find_eval_output(job, out_eval_dir)
        if eval_csv is None:
            raise RuntimeError(
                f"{job.eval_id}: no eval_test_metrics.csv written under {out_eval_dir}"
            )
        # Verify the generated file satisfies the same gates used by export.
        parsed = parse_trainer_eval_csv(
            eval_csv,
            workspace_root=workspace_root,
            dataset=job.dataset,
            scene=job.scene,
            regime=job.regime,
            split="test",
            required=False,
        )
        parsed.assert_complete()
        results.append(
            {
                "eval_id": job.eval_id,
                "status": "complete",
                "eval_csv": str(eval_csv),
                "n_agents": parsed.n_agents,
            }
        )
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export", help="Consolidate existing evaluation CSVs")
    export.add_argument(
        "--from-existing", action="store_true", help="Read durable evaluation CSVs only"
    )
    export.add_argument("--workspace-root", type=Path, default=REPO_ROOT)
    export.add_argument("--out-dir", type=Path, default=None)
    export.add_argument(
        "--extra-eval-root",
        type=Path,
        action="append",
        default=[],
        help="Additional root to scan for generated eval_test_metrics.csv files",
    )

    runner = sub.add_parser(
        "eval-stage3-test", help="Evaluate locked Stage-3 checkpoints on test splits"
    )
    runner.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    runner.add_argument(
        "--dry-run", action="store_true", help="Print commands without writing/running"
    )
    runner.add_argument(
        "--ignore-crop-video-mtime",
        action="store_true",
        help="Opt-in bypass for ETH/UCY crop mtime/code-hash checks",
    )
    runner.add_argument(
        "--eth-data-dir",
        "--eth_data_dir",
        "--data-root",
        "--data_root",
        dest="eth_data_dir",
        default=None,
        help="Override ETH/UCY dataset root for planned/executed ETH jobs.",
    )
    runner.add_argument(
        "--sdd-data-dir",
        "--sdd_data_dir",
        "--sdd-root",
        "--sdd_root",
        dest="sdd_data_dir",
        default=None,
        help="Override SDD dataset root for planned/executed SDD jobs.",
    )
    runner.add_argument("--out-eval-dir", type=Path, default=None)
    runner.add_argument("--workspace-root", type=Path, default=REPO_ROOT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    workspace_root = Path(args.workspace_root).resolve()

    if args.command == "export":
        bundle = build_export_bundle(
            workspace_root,
            args.out_dir,
            extra_eval_roots=args.extra_eval_root,
        )
        counts = bundle["manifest"]["row_counts"]
        print(f"wrote {bundle['out_dir'] / 'metrics_long.csv'}")
        print(f"wrote {bundle['out_dir'] / 'metrics_wide.csv'}")
        print(f"wrote {bundle['out_dir'] / 'metrics.json'}")
        print(f"wrote {bundle['out_dir'] / 'manifest.json'}")
        print(
            f"cells={counts['cells_total']} long_rows={counts['long_rows']} "
            f"required_long_rows={counts['required_long_rows']}"
        )
        return 0

    if args.command == "eval-stage3-test":
        out_eval_dir = (
            Path(args.out_eval_dir).resolve()
            if args.out_eval_dir is not None
            else workspace_root / "reports" / "stage3_eval"
        )
        jobs = build_eval_plan(
            workspace_root,
            args.dataset,
            out_eval_dir=out_eval_dir,
            ignore_crop_video_mtime=args.ignore_crop_video_mtime,
            eth_data_dir=args.eth_data_dir,
            sdd_data_dir=args.sdd_data_dir,
        )
        results = execute_eval_plan(
            jobs,
            out_eval_dir=out_eval_dir,
            dry_run=args.dry_run,
            workspace_root=workspace_root,
            eth_data_dir=args.eth_data_dir,
            sdd_data_dir=args.sdd_data_dir,
        )
        print(f"jobs={len(results)} dataset={args.dataset} out_eval_dir={out_eval_dir}")
        return 0

    raise AssertionError(f"Unhandled command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
