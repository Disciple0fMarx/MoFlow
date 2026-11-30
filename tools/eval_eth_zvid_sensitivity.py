"""Inference-only ``z_video_global`` sensitivity probe for ETH/UCY.

For every held-out scene this evaluates the published ``full`` checkpoint under
three conditions with identical sampling noise:

* ``intact``   -- the released pooled descriptor (mean over 8 frames, broadcast);
* ``zeroed``   -- the descriptor replaced by zeros;
* ``permuted`` -- the pooled descriptors shuffled across window--agent rows in
  the evaluation batch, preserving the row multiset but breaking the
  window-to-video correspondence (the same semantics as
  ``tools/attrib_video_conditioning.py``).

Defaults match the released evaluation: seed 42, K=20, S=10, eval batch 64,
four horizons (1.2/2.4/3.6/4.8 s). No training or file rewrites are performed.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

import torch
from einops import rearrange
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataloader_eth_ucy import ETHDataset, seq_collate_eth
from models.backbone_eth_ucy import ETHMotionTransformer
from models.flow_matching import FlowMatcher
from tools.eval_eth_phase0 import (
    HORIZON_FRAMES,
    HORIZONS_S,
    Arm,
    load_state,
    make_cfg,
)
from trainer.denoising_model_trainers import Trainer
from utils.normalization import unnormalize_min_max
from utils.utils import set_random_seed

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_CFG = _REPO / "cfg" / "eth_ucy" / "cor_fm.yml"
_DEFAULT_CKPT = _REPO / "results_eth_ucy" / "loso_5x5" / "checkpoints"
_DEFAULT_FEATURES = _REPO / "features" / "resnet18"
_DEFAULT_DATA = Path(
    "/home/dhya/Downloads/Datasets/Trajectory-Prediction-Pedestrian/datasets"
)
_DEFAULT_OUT = _REPO / "results_eth_ucy" / "loso_5x5" / "zvid_sensitivity.csv"
_SCENES = ("eth", "hotel", "univ", "zara1", "zara2")
_CONDITIONS = ("intact", "zeroed", "permuted")
_SUMMARY_METRICS = ("ADE_min", "FDE_min", "ADE_avg", "FDE_avg")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", type=Path, default=_DEFAULT_CFG)
    p.add_argument("--ckpt-dir", type=Path, default=_DEFAULT_CKPT)
    p.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA)
    p.add_argument("--features-root", type=Path, default=_DEFAULT_FEATURES)
    p.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenes", nargs="+", default=list(_SCENES), choices=_SCENES)
    p.add_argument("--limit-batches", type=int, default=0)
    return p.parse_args()


def pooled_descriptor(z: torch.Tensor) -> torch.Tensor:
    """Return the published [B, D] pooled descriptor from either batch shape."""
    if z.dim() == 3:
        return z.mean(dim=1).contiguous()
    if z.dim() == 2:
        return z.contiguous()
    raise ValueError(
        f"expected [B, D] or [B, P, D] z_video_global, got {tuple(z.shape)}"
    )


def perturb_batch(
    batch: dict[str, Any], condition: str, generator: torch.Generator
) -> dict[str, Any]:
    """Apply one inference-only condition to a collated batch."""
    z = batch.get("z_video_global")
    if not torch.is_tensor(z) or z.dim() not in (2, 3):
        raise ValueError(
            f"full arm requires [B, D] or [B, P, D] z_video_global, got {z}"
        )
    z_pooled = pooled_descriptor(z)
    if condition == "intact":
        z_cond = z_pooled
    elif condition == "zeroed":
        z_cond = torch.zeros_like(z_pooled)
    elif condition == "permuted":
        z_cond = z_pooled[torch.randperm(z_pooled.shape[0], generator=generator)]
    else:
        raise ValueError(f"unknown condition {condition}")
    return {**batch, "z_video_global": z_cond}


def evaluate_scene(scene: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Evaluate one fold under all three conditions."""
    arm = Arm(scene, "full", "zvid", "baseline", 10, 0.0, False, args.ckpt_dir)
    ckpt_path = arm.checkpoint_path()
    cfg = make_cfg(arm, args)

    dset = ETHDataset(
        cfg=cfg,
        training=False,
        data_dir=str(args.data_dir),
        subset=scene,
        rotate_time_frame=0,
        type="original",
        video_mode="full",
    )
    loader = DataLoader(
        dset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=seq_collate_eth,
        pin_memory=False,
    )
    model = ETHMotionTransformer(
        model_config=cfg.MODEL, logger=_NullLogger(), config=cfg
    )
    denoiser = FlowMatcher(cfg, model, logger=_NullLogger())
    denoiser.load_state_dict(load_state(ckpt_path))
    denoiser.to(cfg.device)
    denoiser.eval()

    metric_impl = Trainer.__new__(Trainer)
    totals = {
        cond: {name: [0.0] * len(HORIZONS_S) for name in _SUMMARY_METRICS}
        for cond in _CONDITIONS
    }
    n_agents = {cond: 0 for cond in _CONDITIONS}
    generator = torch.Generator().manual_seed(args.seed)
    set_random_seed(args.seed)
    print(
        f"[zvid] {scene}: samples={len(dset)} S=10 K=20 seed={args.seed}",
        flush=True,
    )

    for batch_idx, raw_batch in enumerate(loader):
        if args.limit_batches and batch_idx >= args.limit_batches:
            break
        batch = {
            k: (v.to(cfg.device) if torch.is_tensor(v) else v)
            for k, v in raw_batch.items()
        }
        rng_state = torch.get_rng_state()
        for condition in _CONDITIONS:
            torch.set_rng_state(rng_state)
            cond_batch = perturb_batch(batch, condition, generator)
            with torch.inference_mode():
                pred, *_ = denoiser.sample(
                    cond_batch, num_trajs=20, return_all_states=False
                )
            pred = rearrange(pred, "b k a (f d) -> b k a f d", f=12)[..., :2]
            pred = unnormalize_min_max(pred, cfg.fut_traj_min, cfg.fut_traj_max, -1, 1)
            gt = cond_batch["fut_traj_original_scale"][..., :2]
            pred_ba = rearrange(pred, "b k a f d -> (b a) k f d")
            gt_ba = rearrange(gt, "b a f d -> (b a) f d")
            dist = torch.linalg.norm(pred_ba - gt_ba[:, None], dim=-1)

            for h, _ in enumerate(HORIZONS_S):
                end_frame = HORIZON_FRAMES * (h + 1)
                values = metric_impl.compute_ADE_FDE(dist, end_frame)
                for key, value in zip(
                    ("ADE_min", "FDE_min", "ADE_avg", "FDE_avg"), values
                ):
                    totals[condition][key][h] += float(value)
            n_agents[condition] += int(pred_ba.shape[0])

    rows: list[dict[str, Any]] = []
    for condition in _CONDITIONS:
        if n_agents[condition] == 0:
            raise RuntimeError(f"{scene}/{condition}: no agents evaluated")
        row: dict[str, Any] = {
            "scene": scene,
            "checkpoint": str(ckpt_path),
            "condition": condition,
            "seed": args.seed,
            "K": 20,
            "sampling_steps": 10,
            "batch_size": args.batch_size,
            "n_agents": n_agents[condition],
        }
        for name in _SUMMARY_METRICS:
            for h, horizon_s in enumerate(HORIZONS_S):
                row[f"{name}_{horizon_s}s"] = (
                    totals[condition][name][h] / n_agents[condition]
                )
        rows.append(row)
        print(
            f"[zvid] {scene}/{condition}: n={n_agents[condition]} "
            + " ".join(
                f"{name}={row[f'{name}_4.8s']:.4f}" for name in _SUMMARY_METRICS
            ),
            flush=True,
        )
    return rows


class _NullLogger:
    def info(self, *args: Any, **kwargs: Any) -> None:
        return None

    def warning(self, *args: Any, **kwargs: Any) -> None:
        return None

    def debug(self, *args: Any, **kwargs: Any) -> None:
        return None


def fieldnames() -> list[str]:
    names = [
        "scene",
        "checkpoint",
        "condition",
        "seed",
        "K",
        "sampling_steps",
        "batch_size",
        "n_agents",
    ]
    return names + [f"{m}_{h}s" for h in HORIZONS_S for m in _SUMMARY_METRICS]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames())
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (f"{value:.6f}" if isinstance(value, float) else value)
                    for key, value in row.items()
                }
            )
    os.replace(tmp, path)


def main() -> None:
    args = parse_args()
    rows = [row for scene in args.scenes for row in evaluate_scene(scene, args)]
    write_csv(args.out, rows)
    print(f"[zvid] wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
