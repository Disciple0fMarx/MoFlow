import csv
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools.export_full_metrics import (  # noqa: E402
    HORIZONS,
    METRICS,
    build_argparser,
    build_eval_plan,
    build_export_bundle,
    horizon_from_suffix,
    parse_trainer_eval_csv,
    validate_trainer_final_row,
)


def _trainer_header() -> list[str]:
    return [
        "dataset",
        "held_out_scene",
        "status",
        "num_trajs",
        "failed_batches",
        "partial",
    ] + [f"{metric}_{horizon.csv_suffix}" for horizon in HORIZONS for metric in METRICS]


def _write_trainer_csv(
    path: Path, *, num_trajs: int, expected: dict[str, dict[int, float]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for partial in (1, 0):
        row = {
            "dataset": "eth_ucy",
            "held_out_scene": "eth",
            "status": "val",
            "num_trajs": str(num_trajs),
            "failed_batches": "0",
            "partial": str(partial),
        }
        # The partial row contains the same accumulated totals; the exporter
        # must always select the final row instead of averaging rows.
        for metric in METRICS:
            for horizon in HORIZONS:
                row[f"{metric}_{horizon.csv_suffix}"] = str(
                    expected[metric][horizon.idx] * num_trajs
                )
        rows.append(row)
    run_dir = path.parent.parent
    (run_dir / "models").mkdir(parents=True, exist_ok=True)
    (run_dir / "models" / "checkpoint_best.pt").write_bytes(b"ckpt")
    (run_dir / "norm_bounds.json").write_text("{}", encoding="utf-8")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_trainer_header())
        writer.writeheader()
        writer.writerows(rows)


def test_trainer_csv_divides_all_44_sums_by_num_trajs(tmp_path: Path):
    expected = {
        metric: {
            horizon.idx: 0.25 + 0.01 * metric_index + 0.001 * horizon.idx
            for horizon in HORIZONS
        }
        for metric_index, metric in enumerate(METRICS)
    }
    eval_csv = tmp_path / "run" / "log" / "eval_val_metrics.csv"
    _write_trainer_csv(eval_csv, num_trajs=8, expected=expected)

    record = parse_trainer_eval_csv(
        eval_csv,
        workspace_root=tmp_path,
        dataset="eth_ucy",
        scene="eth",
        regime="arm_a_agent_only",
        split="val",
    )
    record.assert_complete()
    assert record.n_agents == 8
    assert record.split == "val"
    assert record.values == expected


def test_horizon_suffixes_map_to_explicit_frames_and_seconds():
    assert horizon_from_suffix("1s") == HORIZONS[0]
    assert (HORIZONS[0].frames, HORIZONS[0].seconds) == (3, 1.2)
    assert (HORIZONS[1].frames, HORIZONS[1].seconds) == (6, 2.4)
    assert (HORIZONS[2].frames, HORIZONS[2].seconds) == (9, 3.6)
    assert (HORIZONS[3].frames, HORIZONS[3].seconds) == (12, 4.8)
    assert [h.csv_suffix for h in HORIZONS] == ["1s", "2s", "3s", "4s"]


def test_trainer_validation_gates_fail_loudly():
    base = {
        "partial": "0",
        "failed_batches": "0",
        "num_trajs": "4",
    }
    base.update({f"{m}_{h.csv_suffix}": "1.0" for h in HORIZONS for m in METRICS})
    assert validate_trainer_final_row(base) == 4

    with pytest.raises(ValueError, match="partial=1"):
        validate_trainer_final_row({**base, "partial": "1"})

    with pytest.raises(ValueError, match="failed_batches"):
        validate_trainer_final_row({**base, "failed_batches": "2"})

    with pytest.raises(ValueError, match="num_trajs"):
        validate_trainer_final_row({**base, "num_trajs": "0"})

    with pytest.raises(ValueError, match="NaN/Inf"):
        validate_trainer_final_row({**base, "ADE_min_1s": "nan"})

    with pytest.raises(ValueError, match="Inf"):
        validate_trainer_final_row({**base, "MASD_4s": "inf"})


def test_export_from_existing_real_workspace_writes_bundle():
    out_dir = REPO / "reports" / "full_metrics"
    bundle = build_export_bundle(REPO, out_dir)

    assert (out_dir / "metrics_long.csv").is_file()
    assert (out_dir / "metrics_wide.csv").is_file()
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "manifest.json").is_file()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["validation_checks"]["all_required_cells_complete"]["pass"] is True
    assert manifest["row_counts"]["required_long_rows"] == 41 * 44
    assert bundle["long_rows"] >= 41 * 44

    with (out_dir / "metrics_long.csv").open(newline="", encoding="utf-8") as handle:
        long_rows = list(csv.DictReader(handle))
    assert len(long_rows) >= 41 * 44
    assert all(float(row["value"]) == float(row["value"]) for row in long_rows)
    assert {row["horizon_idx"] for row in long_rows} == {"1", "2", "3", "4"}
    assert {row["metric"] for row in long_rows} == set(METRICS)


def test_eval_stage3_test_dry_run_is_non_destructive(tmp_path: Path):
    out_eval_dir = tmp_path / "stage3_eval"
    jobs = build_eval_plan(REPO, "eth_ucy", out_eval_dir=out_eval_dir)

    assert len(jobs) == 10
    assert not out_eval_dir.exists()

    command = list(jobs[0].command)
    assert "--eval_only" in command
    assert "--eval_on_train" not in command
    assert command[command.index("--eval_batch_size") + 1] == "32"
    assert command[command.index("--ckpt") + 1].endswith("checkpoint_best.pt")
    assert command[command.index("--seed") + 1] == "42"
    assert command[command.index("--sampling_steps") + 1] == "10"
    assert "fm_eth_agent.py" in command

    ignored = build_eval_plan(
        REPO,
        "eth_ucy",
        out_eval_dir=out_eval_dir,
        ignore_crop_video_mtime=True,
    )
    assert "--ignore-crop-video-mtime" in ignored[0].command


def test_eval_stage3_test_sdd_plan_uses_eval_flag_and_batch_128(tmp_path: Path):
    jobs = build_eval_plan(REPO, "sdd", out_eval_dir=tmp_path / "eval_sdd")
    assert len(jobs) == 16
    command = list(jobs[0].command)
    assert "--eval" in command
    assert "--eval_only" not in command
    assert "--eval_on_train" not in command
    assert command[command.index("--eval_batch_size") + 1] == "128"
    assert "--fix_random_seed" in command
    assert "fm_sdd_agent.py" in command


def test_cli_exposes_required_subcommands():
    parser = build_argparser()
    export_args = parser.parse_args(["export", "--from-existing"])
    assert export_args.command == "export"
    assert export_args.from_existing is True

    eval_args = parser.parse_args(
        [
            "eval-stage3-test",
            "--dataset",
            "all",
            "--dry-run",
            "--ignore-crop-video-mtime",
        ]
    )
    assert eval_args.command == "eval-stage3-test"
    assert eval_args.dataset == "all"
    assert eval_args.dry_run is True
    assert eval_args.ignore_crop_video_mtime is True


def _write_fake_stage3_test_eval_csv(
    run_dir: Path, *, dataset: str, scene: str
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "models").mkdir(parents=True, exist_ok=True)
    (run_dir / "models" / "checkpoint_best.pt").write_bytes(b"ckpt")
    (run_dir / "norm_bounds.json").write_text("{}", encoding="utf-8")
    eval_csv = run_dir / "log" / "eval_test_metrics.csv"
    eval_csv.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "dataset": dataset,
        "held_out_scene": scene,
        "status": "test",
        "num_trajs": "10",
        "failed_batches": "0",
        "partial": "0",
    }
    for metric_index, metric in enumerate(METRICS):
        for horizon in HORIZONS:
            row[f"{metric}_{horizon.csv_suffix}"] = str(
                (1.0 + 0.01 * metric_index + 0.001 * horizon.idx) * 10
            )
    with eval_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_trainer_header())
        writer.writeheader()
        # partial row then final row (same accumulated totals) mirrors trainer.
        writer.writerow({**row, "partial": "1"})
        writer.writerow(row)
    return eval_csv


def test_execute_eval_plan_finds_nested_cor_fm_eval_csv(tmp_path: Path, monkeypatch):
    from tools.export_full_metrics import execute_eval_plan

    out_eval_dir = tmp_path / "reports" / "stage3_eval"
    jobs = build_eval_plan(REPO, "sdd", out_eval_dir=out_eval_dir)
    job = next(j for j in jobs if j.scene == "bookstore" and j.arm == "agent_off")

    nested_run_dir = (
        out_eval_dir
        / "cor_fm"
        / "stage3_sdd_agent_off_bookstore_ccSDD_hobookstore_agent_vmoff_C96_BS128_EP150"
    )

    def fake_run(command, cwd, check):
        assert list(command) == list(job.command)
        assert Path(cwd) == REPO
        assert check is True
        _write_fake_stage3_test_eval_csv(
            nested_run_dir, dataset=job.dataset, scene=job.scene
        )
        return object()

    monkeypatch.setattr("tools.export_full_metrics.subprocess.run", fake_run)

    results = execute_eval_plan(
        [job], out_eval_dir=out_eval_dir, dry_run=False, workspace_root=REPO
    )

    assert results == [
        {
            "eval_id": job.eval_id,
            "status": "complete",
            "eval_csv": str(nested_run_dir / "log" / "eval_test_metrics.csv"),
            "n_agents": 10,
        }
    ]
    assert (nested_run_dir / "log" / "eval_test_metrics.csv").is_file()


def test_export_from_existing_discovers_nested_stage3_eval_test_csv(tmp_path: Path):
    nested_run_dir = (
        tmp_path
        / "reports"
        / "stage3_eval"
        / "cor_fm"
        / "stage3_sdd_agent_off_bookstore_ccSDD_hobookstore_agent_vmoff_C96_BS128_EP150"
    )
    _write_fake_stage3_test_eval_csv(nested_run_dir, dataset="sdd", scene="bookstore")

    bundle = build_export_bundle(
        REPO,
        out_dir=tmp_path / "out",
        extra_eval_roots=[tmp_path / "reports" / "stage3_eval"],
    )

    key = "sdd|bookstore|arm_a_agent_only|test"
    assert key in bundle["records"]
    record = bundle["records"][key]
    assert record.split == "test"
    assert record.n_agents == 10
    assert record.source.endswith("eval_test_metrics.csv#row=2,partial=0")
    assert (
        bundle["manifest"]["completeness_matrix"]["sdd"]["bookstore"][
            "arm_a_agent_only"
        ]["test"]
        == "Complete"
    )


def test_eval_stage3_test_eth_data_dir_override_replaces_data_root(tmp_path: Path):
    jobs = build_eval_plan(
        REPO,
        "eth_ucy",
        out_eval_dir=tmp_path / "eval_eth",
        eth_data_dir="/custom/eth/path",
    )
    assert len(jobs) == 10
    command = list(jobs[0].command)
    assert command.count("--data_root") == 1
    assert command[command.index("--data_root") + 1] == "/custom/eth/path"
    assert "--data_dir" not in command
    assert "--data-root" not in command
    assert "/home/efrei_stage/Desktop/tu-clausthal/datasets/" not in command


def test_eval_stage3_test_sdd_data_dir_override_replaces_sdd_root(tmp_path: Path):
    jobs = build_eval_plan(
        REPO,
        "sdd",
        out_eval_dir=tmp_path / "eval_sdd",
        sdd_data_dir="/custom/sdd/path",
    )
    assert len(jobs) == 16
    command = list(jobs[0].command)
    assert command.count("--sdd_root") == 1
    assert command[command.index("--sdd_root") + 1] == "/custom/sdd/path"
    assert "--sdd-root" not in command
    assert "--sdd_data_dir" not in command
    assert "/home/efrei_stage/Desktop/Datasets/SDD" not in command


def test_cli_accepts_data_dir_aliases():
    parser = build_argparser()
    args = parser.parse_args(
        [
            "eval-stage3-test",
            "--dataset",
            "all",
            "--dry-run",
            "--data-root",
            "/tmp/eth",
            "--sdd-root",
            "/tmp/sdd",
        ]
    )
    assert args.eth_data_dir == "/tmp/eth"
    assert args.sdd_data_dir == "/tmp/sdd"
