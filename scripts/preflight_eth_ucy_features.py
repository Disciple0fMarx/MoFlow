#!/usr/bin/env python3
"""Preflight exact ETH/UCY full-frame feature coverage before training.

The strict ``full`` dataloader requires every observed frame id
``start + k * annotation_step`` for ``k = 0..past_frames-1``.  This script
checks the artifacts written by ``scripts.rebuild_ethucy_features.py`` and
refuses to continue unless the rebuilt cache exactly matches the required ids.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

CANONICAL = ("eth", "hotel", "univ", "zara1", "zara2")
EXPECTED_TOTAL = 2778


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    with path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def preflight(features_root: Path, expected_total: int) -> dict:
    required = _load_json(features_root / "required_frame_ids.json")
    summary = _load_json(features_root / "rebuild_summary.json")
    reports = summary.get("scenes")
    if not isinstance(reports, list):
        raise ValueError("rebuild_summary.json has no 'scenes' list")

    report_by_scene = {str(row.get("scene")): row for row in reports}
    scenes = list(CANONICAL)
    missing_scenes = [scene for scene in scenes if scene not in required]
    if missing_scenes:
        raise RuntimeError(f"required_frame_ids.json missing scenes: {missing_scenes}")

    rows = []
    total_required = 0
    total_scene_rows = 0
    for scene in scenes:
        ids = [int(value) for value in required[scene]]
        total_required += len(set(ids))
        total_scene_rows += len(ids)
        report = report_by_scene.get(scene)
        if report is None:
            raise RuntimeError(f"rebuild_summary.json missing scene: {scene}")

        encoded = int(report.get("encoded", -1))
        frames = int(report.get("frames", -1))
        if encoded < 0 or frames < 0:
            raise RuntimeError(f"{scene}: invalid encoded/frames in rebuild summary")
        if encoded != frames:
            raise RuntimeError(
                f"{scene}: rebuild encoded {encoded} frames but summary reports "
                f"{frames}; refusing to train on an incomplete cache"
            )
        if frames != len(ids):
            raise RuntimeError(
                f"{scene}: cache has {frames} rows but required_frame_ids.json "
                f"lists {len(ids)} unique ids"
            )

        import pandas as pd

        manifest_path = features_root / f"{scene}.manifest.parquet"
        features_path = features_root / f"{scene}.npy"
        if not manifest_path.is_file() or not features_path.is_file():
            raise FileNotFoundError(
                f"Missing rebuilt feature artifacts for {scene}: "
                f"{manifest_path}, {features_path}"
            )
        manifest = pd.read_parquet(manifest_path)
        if "frame_id" not in manifest.columns:
            raise RuntimeError(f"{scene}: manifest has no frame_id column")
        got = [int(value) for value in manifest["frame_id"].tolist()]
        if sorted(got) != sorted(ids):
            raise RuntimeError(
                f"{scene}: manifest frame ids differ from required ids "
                f"(manifest={len(got)}, required={len(ids)})"
            )

        features = np.load(features_path, mmap_mode="r")
        if features.shape[0] != len(manifest):
            raise RuntimeError(
                f"{scene}: feature rows {features.shape[0]} != manifest rows "
                f"{len(manifest)}"
            )
        sample = np.asarray(features[: min(16, features.shape[0])])
        if not np.isfinite(sample).all():
            raise RuntimeError(f"{scene}: non-finite values in rebuilt features")

        rows.append(
            {
                "scene": scene,
                "required_ids": len(ids),
                "manifest_rows": len(manifest),
                "encoded": encoded,
                "frames": frames,
                "dim": int(features.shape[1]),
                "status": "ok",
            }
        )

    unique_total = sum(len(set(int(v) for v in required[s])) for s in scenes)
    if expected_total and unique_total != int(expected_total):
        raise RuntimeError(
            f"Expected {expected_total} unique required ids, found {unique_total}"
        )
    if expected_total and total_scene_rows != int(expected_total):
        raise RuntimeError(
            f"Expected {expected_total} scene-rows of required ids, found "
            f"{total_scene_rows}"
        )

    return {
        "status": "ok",
        "features_root": str(features_root),
        "unique_required_ids": unique_total,
        "scene_required_rows": total_scene_rows,
        "expected_total": int(expected_total),
        "scenes": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Feature root to validate.")
    parser.add_argument("--scenes", nargs="*", default=list(CANONICAL))
    parser.add_argument(
        "--expected-total", type=int, default=EXPECTED_TOTAL,
        help="Expected union of required frame ids (default: 2778).",
    )
    parser.add_argument("--report", default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    features_root = Path(args.out).expanduser().resolve()
    result = preflight(features_root, int(args.expected_total))
    if args.report:
        report_path = Path(args.report).expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print(f"[preflight] report -> {report_path}", flush=True)
    print(
        "[preflight] OK: "
        f"{result['unique_required_ids']} required ids, "
        f"{result['scene_required_rows']} scene-rows, "
        "encoded == frames for all scenes",
        flush=True,
    )


if __name__ == "__main__":
    main()
