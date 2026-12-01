"""Zero-training Phase 0 diagnostic for ETH/UCY video conditioning.

Evaluates existing checkpoints under a baseline plus three inference-only probes:

* baseline: the original ``off`` / ``static`` / ``full`` contract at S=10;
* pooled: mean-pool ``z_video_global`` over the 8 observed frames, matching
  the SDD ``full`` contract, then broadcast (no retraining);
* smooth: Gaussian temporal smoothing of ``z_video_global`` before projection;
* steps: Euler integration with S=20 / S=40 to control for ODE discretization.

All arms use the exact per-fold ``*_norm_bounds.json`` sidecars, seed 42,
K=20, the native 11 metrics at 1.2/2.4/3.6/4.8 s, and best-of-K smoothness
(acceleration, jerk, mean turn angle, straightness). No files are trained.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from einops import rearrange
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataloader_eth_ucy import ETHDataset, seq_collate_eth
from models.backbone_eth_ucy import ETHMotionTransformer
from models.flow_matching import FlowMatcher
from trainer.denoising_model_trainers import Trainer
from utils.config import Config
from utils.norm_bounds import apply_bounds_to_cfg, load_norm_bounds_from_file
from utils.normalization import unnormalize_min_max
from utils.utils import set_random_seed
from video_encoder.sdd_adapter import temporal_smooth

METRIC_NAMES = (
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
SMOOTH_NAMES = ("acc", "jerk", "turn_deg", "straightness")
HORIZONS_S = ("1.2", "2.4", "3.6", "4.8")
MODES = ("off", "static", "full")
HORIZON_FRAMES = 3

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_CFG = _REPO / "cfg" / "eth_ucy" / "cor_fm.yml"
_DEFAULT_CKPT = _REPO / "results_eth_ucy" / "loso_5x5" / "checkpoints"
_DEFAULT_FEATURES = _REPO / "features" / "resnet18"
_DEFAULT_DATA = Path(
    "/home/dhya/Downloads/Datasets/Trajectory-Prediction-Pedestrian/datasets"
)
_DEFAULT_OUT = _REPO / "results_eth_ucy" / "loso_5x5" / "phase0_ablation_summary.csv"


class NullLogger:
    """Silent logger compatible with the model constructors."""

    def info(self, *args: Any, **kwargs: Any) -> None:
        return None

    def warning(self, *args: Any, **kwargs: Any) -> None:
        return None

    def debug(self, *args: Any, **kwargs: Any) -> None:
        return None


@dataclass(frozen=True)
class Arm:
    """One inference-only evaluation arm."""

    scene: str
    mode: str
    arm_id: str
    probe: str
    sampling_steps: int
    smooth_sigma: float
    pool_video: bool
    ckpt_dir: Path
    variant: str = ""

    @property
    def stem(self) -> str:
        """Flat checkpoint stem, namespaced for gate/variant retrains."""
        return f"{self.scene}_{self.mode}{self.suffix}"

    @property
    def suffix(self) -> str:
        return f"_{self.variant}" if self.variant else ""

    def checkpoint_path(self) -> Path:
        """Published checkpoint for this scene/mode/variant."""
        return self.ckpt_dir / f"{self.stem}.pt"

    def bounds_path(self) -> Path:
        """Authoritative norm-bound sidecar for this scene/mode/variant."""
        return self.ckpt_dir / f"{self.stem}_norm_bounds.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", type=Path, default=_DEFAULT_CFG)
    p.add_argument("--ckpt-dir", type=Path, default=_DEFAULT_CKPT)
    p.add_argument(
        "--arm-tag",
        default="",
        help="Checkpoint namespace suffix (e.g. pooled, pooled_div).",
    )
    p.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA)
    p.add_argument("--features-root", type=Path, default=_DEFAULT_FEATURES)
    p.add_argument("--out", type=Path, default=_DEFAULT_OUT)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--scenes", nargs="+", default=["eth", "zara2"], choices=["eth", "zara2"]
    )
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    p.add_argument(
        "--probes",
        nargs="+",
        default=["baseline", "pooled", "smooth", "steps"],
        choices=["baseline", "pooled", "smooth", "steps"],
    )
    p.add_argument(
        "--limit-batches",
        type=int,
        default=0,
        help="Debug only: stop after N batches instead of the full test split.",
    )
    return p.parse_args()


def build_arms(
    scenes: list[str],
    probes: list[str],
    ckpt_dir: Path,
    variant: str = "",
    modes: list[str] | None = None,
) -> list[Arm]:
    """Materialize the requested Phase 0 arms in a stable order."""
    selected_modes = tuple(mode for mode in MODES if mode in set(modes or MODES))
    arms: list[Arm] = []
    if "baseline" in probes:
        for scene in scenes:
            for mode in selected_modes:
                arms.append(
                    Arm(
                        scene,
                        mode,
                        "baseline",
                        "baseline",
                        10,
                        0.0,
                        False,
                        ckpt_dir,
                        variant,
                    )
                )
    if "pooled" in probes and "full" in selected_modes:
        for scene in scenes:
            arms.append(
                Arm(
                    scene,
                    "full",
                    "pooled_zvid",
                    "A",
                    10,
                    0.0,
                    True,
                    ckpt_dir,
                    variant,
                )
            )
    if "smooth" in probes and "full" in selected_modes:
        for scene in scenes:
            for sigma in (1.0, 2.0):
                arms.append(
                    Arm(
                        scene,
                        "full",
                        f"smooth_s{sigma:g}",
                        "B",
                        10,
                        sigma,
                        False,
                        ckpt_dir,
                        variant,
                    )
                )
    if "steps" in probes and "zara2" in scenes:
        for mode in selected_modes:
            for steps in (20, 40):
                arms.append(
                    Arm(
                        "zara2",
                        mode,
                        f"steps{steps}",
                        "C",
                        steps,
                        0.0,
                        False,
                        ckpt_dir,
                        variant,
                    )
                )
    return arms


def load_state(path: Path) -> dict[str, Any]:
    """Load the denoiser state dict from a trainer checkpoint."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict", "model_state_dict", "ema_state_dict"):
            value = ckpt.get(key)
            if isinstance(value, dict):
                return value
    return ckpt


def make_cfg(arm: Arm, args: argparse.Namespace) -> Config:
    """Build the exact inference config for one arm."""
    bounds = load_norm_bounds_from_file(arm.bounds_path())
    cfg = Config(str(args.cfg), f"phase0_{arm.scene}_{arm.mode}_{arm.arm_id}")
    cfg.device = torch.device("cpu")
    apply_bounds_to_cfg(cfg, bounds)

    cfg.data_norm = "min_max"
    cfg.subset = arm.scene
    cfg.rotate = False
    cfg.rotate_aug = False
    cfg.denoising_method = "fm"
    cfg.objective = "pred_data"
    cfg.denoising_head_preds = 20
    cfg.k_preds = 20
    cfg.sampling_steps = int(arm.sampling_steps)
    cfg.t_schedule = "logit_normal"
    cfg.logit_norm_mean = -0.5
    cfg.logit_norm_std = 1.5
    cfg.fm_wrapper = "direct"
    cfg.fm_rew_sqrt = False
    cfg.fm_in_scaling = False
    cfg.tied_noise = False
    cfg.perturb_ctx = 0.0
    cfg.drop_method = "emb"
    cfg.drop_logi_k = 20.0
    cfg.drop_logi_m = 0.5
    cfg.MODEL.USE_PRE_NORM = False
    cfg.LOSS_NN_MODE = "agent"
    cfg.LOSS_REG_REDUCTION = "sum"
    cfg.LOSS_REG_SQUARED = False
    cfg.LOSS_VELOCITY = False
    cfg.VIDEO_MODE = arm.mode
    cfg.MODEL.CONTEXT_ENCODER.VIDEO_MODE = arm.mode
    cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO = arm.mode != "off"
    cfg.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT = str(args.features_root)
    return cfg


def apply_video_probe(batch: dict[str, Any], arm: Arm) -> dict[str, Any]:
    """Apply mean-pooling / temporal smoothing to a collated video batch."""
    if not (arm.pool_video or arm.smooth_sigma > 0):
        return batch
    z = batch.get("z_video_global")
    if not torch.is_tensor(z) or z.dim() != 3:
        raise ValueError(
            f"{arm.arm_id} expects [B, P, D] z_video_global, got "
            f"{None if z is None else tuple(z.shape)}"
        )
    z_np = z.detach().cpu().numpy().astype(np.float32, copy=False)
    if arm.pool_video:
        pooled = z_np.mean(axis=1, keepdims=True)
        z_np = np.repeat(pooled, z_np.shape[1], axis=1)
    if arm.smooth_sigma > 0:
        z_np = np.stack(
            [temporal_smooth(frame, sigma=arm.smooth_sigma) for frame in z_np], axis=0
        ).astype(np.float32, copy=False)
    batch["z_video_global"] = torch.from_numpy(np.ascontiguousarray(z_np))
    return batch


def smoothness(p: np.ndarray) -> dict[str, np.ndarray]:
    """Best-of-K trajectory smoothness metrics, vectorized over agents."""
    d = p[:, 1:] - p[:, :-1]
    step = np.linalg.norm(d, axis=-1) + 1e-12
    acc = np.linalg.norm(p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2], axis=-1).mean(axis=1)
    jerk = np.linalg.norm(
        p[:, 3:] - 3 * p[:, 2:-1] + 3 * p[:, 1:-2] - p[:, :-3], axis=-1
    ).mean(axis=1)
    v1, v2 = d[:, :-1], d[:, 1:]
    denom = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9
    cos = np.clip((v1 * v2).sum(axis=-1) / denom, -1.0, 1.0)
    turn = np.degrees(np.arccos(cos)).mean(axis=1)
    straight = np.linalg.norm(p[:, -1] - p[:, 0], axis=-1) / step.sum(axis=1)
    return {"acc": acc, "jerk": jerk, "turn_deg": turn, "straightness": straight}


def evaluate_arm(arm: Arm, args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate one arm and return a flat CSV row."""
    ckpt_path = arm.checkpoint_path()

    cfg = make_cfg(arm, args)
    dset = ETHDataset(
        cfg=cfg,
        training=False,
        data_dir=str(args.data_dir),
        subset=arm.scene,
        rotate_time_frame=0,
        type="original",
        video_mode=arm.mode,
    )
    loader = DataLoader(
        dset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=seq_collate_eth,
        pin_memory=False,
    )
    state = load_state(ckpt_path)
    model = ETHMotionTransformer(
        model_config=cfg.MODEL, logger=NullLogger(), config=cfg
    )
    denoiser = FlowMatcher(cfg, model, logger=NullLogger())
    denoiser.load_state_dict(state)
    denoiser.to(cfg.device)
    denoiser.eval()

    metric_impl = Trainer.__new__(Trainer)
    totals = {name: [0.0] * len(HORIZONS_S) for name in METRIC_NAMES}
    smooth_sums = {name: 0.0 for name in SMOOTH_NAMES}
    n_agents = 0
    set_random_seed(args.seed)
    print(
        f"[phase0] {arm.scene}/{arm.mode}/{arm.arm_id}: "
        f"samples={len(dset)} S={arm.sampling_steps} pool={arm.pool_video} "
        f"sigma={arm.smooth_sigma}",
        flush=True,
    )

    for batch_idx, raw_batch in enumerate(loader):
        if args.limit_batches and batch_idx >= args.limit_batches:
            break
        batch = {
            k: (v.to(cfg.device) if torch.is_tensor(v) else v)
            for k, v in raw_batch.items()
        }
        batch = apply_video_probe(batch, arm)
        with torch.inference_mode():
            pred, *_ = denoiser.sample(batch, num_trajs=20, return_all_states=False)
        pred = rearrange(pred, "b k a (f d) -> b k a f d", f=12)[..., :2]
        pred = unnormalize_min_max(pred, cfg.fut_traj_min, cfg.fut_traj_max, -1, 1)
        gt = batch["fut_traj_original_scale"][..., :2]
        pred_ba = rearrange(pred, "b k a f d -> (b a) k f d")
        gt_ba = rearrange(gt, "b a f d -> (b a) f d")
        dist = torch.linalg.norm(pred_ba - gt_ba[:, None], dim=-1)

        best_idx = dist.mean(dim=-1).argmin(dim=1)
        arange = torch.arange(pred_ba.shape[0], device=pred_ba.device)
        best = pred_ba[arange, best_idx].detach().cpu().numpy()

        for h, horizon_s in enumerate(HORIZONS_S):
            end_frame = HORIZON_FRAMES * (h + 1)
            values = metric_impl.compute_ADE_FDE(dist, end_frame)
            for key, value in zip(("ADE_min", "FDE_min", "ADE_avg", "FDE_avg"), values):
                totals[key][h] += float(value)
            values = metric_impl.compute_JADE_JFDE(dist, end_frame)
            for key, value in zip(
                ("JADE_min", "JFDE_min", "JADE_avg", "JFDE_avg"), values
            ):
                totals[key][h] += float(value)
            values = metric_impl.compute_avar_fvar(pred_ba, end_frame)
            for key, value in zip(("A_var", "F_var"), values):
                totals[key][h] += float(value)
            totals["MASD"][h] += float(metric_impl.compute_MASD(pred_ba, end_frame))

        for key, values in smoothness(best).items():
            smooth_sums[key] += float(values.sum())
        n_agents += int(pred_ba.shape[0])

    if n_agents == 0:
        raise RuntimeError(f"{arm.arm_id}: no agents evaluated")

    row: dict[str, Any] = {
        "scene": arm.scene,
        "arm_id": arm.arm_id,
        "mode": arm.mode,
        "probe": arm.probe,
        "variant": arm.variant,
        "checkpoint": str(ckpt_path),
        "seed": args.seed,
        "K": 20,
        "sampling_steps": arm.sampling_steps,
        "smooth_sigma": arm.smooth_sigma,
        "pool_video": int(arm.pool_video),
        "n_agents": n_agents,
    }
    for name in METRIC_NAMES:
        for h, horizon_s in enumerate(HORIZONS_S):
            row[f"{name}_{horizon_s}s"] = totals[name][h] / n_agents
    for name in SMOOTH_NAMES:
        row[name] = smooth_sums[name] / n_agents
    print(
        f"[phase0] {arm.scene}/{arm.mode}/{arm.arm_id}: "
        f"n={n_agents} ADE_min={row['ADE_min_4.8s']:.4f} "
        f"jerk={row['jerk']:.4f}",
        flush=True,
    )
    return row


def fieldnames() -> list[str]:
    """CSV columns for the full 11x4 metric matrix plus smoothness."""
    names = [
        "scene",
        "arm_id",
        "mode",
        "probe",
        "variant",
        "checkpoint",
        "seed",
        "K",
        "sampling_steps",
        "smooth_sigma",
        "pool_video",
        "n_agents",
    ]
    names += [f"{m}_{h}s" for h in HORIZONS_S for m in METRIC_NAMES]
    names += list(SMOOTH_NAMES)
    return names


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically write the Phase 0 comparison table."""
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


def print_table(rows: list[dict[str, Any]]) -> None:
    """Print the requested side-by-side 4.8 s + smoothness table."""
    header = (
        "scene",
        "arm",
        "mode",
        "S",
        "ADE_min",
        "FDE_min",
        "ADE_avg",
        "FDE_avg",
        "MASD",
        "Acc",
        "Jerk",
        "Turn°",
        "Straightness",
    )
    print(
        "{:<6s} {:<12s} {:<6s} {:>3s} {:>8s} {:>8s} {:>8s} {:>8s} {:>8s} {:>7s} {:>7s} {:>7s} {:>12s}".format(
            *header
        )
    )
    for row in rows:
        print(
            "{:<6s} {:<12s} {:<6s} {:>3d} {:8.4f} {:8.4f} {:8.4f} {:8.4f} {:8.4f} {:7.4f} {:7.4f} {:7.1f} {:11.4f}".format(
                row["scene"],
                row["arm_id"],
                row["mode"],
                row["sampling_steps"],
                row["ADE_min_4.8s"],
                row["FDE_min_4.8s"],
                row["ADE_avg_4.8s"],
                row["FDE_avg_4.8s"],
                row["MASD_4.8s"],
                row["acc"],
                row["jerk"],
                row["turn_deg"],
                row["straightness"],
            )
        )


def main() -> None:
    args = parse_args()
    arms = build_arms(args.scenes, args.probes, args.ckpt_dir, args.arm_tag, args.modes)
    rows = [evaluate_arm(arm, args) for arm in arms]
    write_csv(args.out, rows)
    print_table(rows)
    print(f"[phase0] wrote {len(rows)} arms -> {args.out}")


if __name__ == "__main__":
    main()
