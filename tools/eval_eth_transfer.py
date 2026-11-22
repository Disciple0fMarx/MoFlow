"""Evaluate an ETH/UCY checkpoint on another scene's test split.

This is the ETH/UCY analogue of ``tools/attrib_video_conditioning.py``'s
``baseline`` arm, used by the Q2 transfer matrix. It deliberately decouples the
normalization statistics from the evaluation scene: inputs are normalized with
``--norm-scene``'s LOSO train-split statistics (the statistics the checkpoint
was trained with), while the test windows come from ``--eval-scene``.

Output: one CSV row per run with the native MoFlow metrics at 1.2/2.4/3.6/4.8 s
in original (meter) scale, plus the legacy 4.8 s ``ade_min``/``fde_min``/
``ade_avg``/``fde_avg`` aliases. JADE/JFDE, A_var/F_var, and MASD are computed
with the exact ``Trainer`` implementations used during training validation.

Example::

    python tools/eval_eth_transfer.py \
        --cfg cfg/eth_ucy/cor_fm.yml \
        --ckpt checkpoints/eth_full.pt \
        --data-dir /kaggle/working/tu-clausthal/datasets \
        --features-root /kaggle/input/moflow-ethucy-processed/features/resnet18 \
        --norm-scene eth --eval-scene hotel \
        --out q2/eth__eval_hotel__full
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import torch
from einops import rearrange
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.dataloader_eth_ucy import ETHDataset, seq_collate_eth
from models.backbone_eth_ucy import ETHMotionTransformer
from models.flow_matching import FlowMatcher
from tools.visualize_trajectory_comparison import load_checkpoint_state
from trainer.denoising_model_trainers import Trainer
from utils.config import Config
from utils.normalization import unnormalize_min_max
from utils.utils import set_random_seed

_METRIC_NAMES = (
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


class _NullLogger:
    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def debug(self, *args, **kwargs):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="cfg/eth_ucy/cor_fm.yml")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--features-root", default=None)
    p.add_argument("--norm-scene", required=True)
    p.add_argument("--eval-scene", required=True)
    p.add_argument("--split", default="test", choices=["test", "train"])
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Defaults to cfg.train_batch_size so native JADE/JFDE match validation.",
    )
    p.add_argument("--n-batches", type=int, default=0)
    p.add_argument("--sampling-steps", type=int, default=None)
    p.add_argument("--video-mode", choices=["off", "static", "full"], default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--condition", default="baseline")
    p.add_argument(
        "--per-agent-out",
        default=None,
        help=(
            "Optional path for a per-agent CSV with columns "
            "fold,mode,window_id,agent_id,ade_min,fde_min."
        ),
    )
    p.add_argument("--use-ema", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    cfg = Config(args.cfg, "eth-transfer")
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.subset = args.eval_scene
    cfg.rotate = False
    cfg.rotate_aug = False
    cfg.data_norm = "min_max"
    cfg.denoising_head_preds = getattr(cfg, "denoising_head_preds", 20)
    cfg.k_preds = getattr(cfg, "k_preds", 20)
    if args.sampling_steps is not None:
        cfg.sampling_steps = args.sampling_steps
    cfg.tied_noise = False
    cfg.fm_rew_sqrt = False
    cfg.fm_in_scaling = False
    cfg.fm_wrapper = "direct"
    cfg.perturb_ctx = 0.0
    cfg.drop_method = "emb"
    cfg.drop_logi_k = 20.0
    cfg.drop_logi_m = 0.5
    cfg.MODEL.USE_PRE_NORM = False
    cfg.LOSS_NN_MODE = "agent"
    cfg.LOSS_REG_REDUCTION = "sum"
    cfg.LOSS_REG_SQUARED = False
    cfg.LOSS_VELOCITY = False

    state = load_checkpoint_state(Path(args.ckpt), use_ema=args.use_ema)
    has_video = any(
        isinstance(k, str) and k.startswith("model.context_encoder.video_proj.")
        for k in state
    )
    ckpt_video_mode = None
    try:
        raw_ckpt = torch.load(Path(args.ckpt), map_location="cpu", weights_only=False)
        if isinstance(raw_ckpt, dict):
            ckpt_cfg = raw_ckpt.get("cfg")
            if ckpt_cfg is not None:
                ckpt_video_mode = getattr(ckpt_cfg, "VIDEO_MODE", None) or getattr(
                    getattr(ckpt_cfg, "MODEL", None), "VIDEO_MODE", None
                )
    except Exception:
        ckpt_video_mode = None
    video_mode = args.video_mode or ckpt_video_mode or ("full" if has_video else "off")
    if video_mode not in {"off", "static", "full"}:
        video_mode = "full" if has_video else "off"
    if video_mode != "off" and not has_video:
        raise SystemExit(
            f"Checkpoint has no video_proj weights but video_mode={video_mode}"
        )
    if args.features_root:
        cfg.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT = args.features_root

    # Compute LOSO train-split statistics from raw data (no pickle).
    _ = ETHDataset(
        cfg=cfg,
        training=True,
        data_dir=str(data_dir),
        subset=args.norm_scene,
        type="original",
        video_mode="off",
    )
    past_min, past_max = float(cfg.past_traj_min), float(cfg.past_traj_max)
    fut_min, fut_max = float(cfg.fut_traj_min), float(cfg.fut_traj_max)

    # Restore the checkpoint's video mode after the stats-only dataset.
    cfg.VIDEO_MODE = video_mode
    cfg.MODEL.CONTEXT_ENCODER.VIDEO_MODE = video_mode
    cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO = video_mode != "off"
    print(
        f"[eth-transfer] norm={args.norm_scene} eval={args.eval_scene} "
        f"past=[{past_min:.3f},{past_max:.3f}] fut=[{fut_min:.3f},{fut_max:.3f}]",
        flush=True,
    )
    print(f"[eth-transfer] video_mode={video_mode} ckpt={args.ckpt}", flush=True)

    if has_video:
        feat_root = Path(cfg.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT)
        npy = feat_root / f"{args.eval_scene}.npy"
        man = feat_root / f"{args.eval_scene}.manifest.parquet"
        if not npy.exists() or not man.exists():
            raise SystemExit(
                f"[eth-transfer] video features missing for eval scene "
                f"'{args.eval_scene}': expected {npy} and {man}. "
                "Pass --features-root or disable the full checkpoint."
            )
    dset = ETHDataset(
        cfg=cfg,
        training=False,
        data_dir=str(data_dir),
        subset=args.eval_scene,
        type="original",
        video_mode=video_mode,
    )
    batch_size = args.batch_size or int(getattr(cfg, "train_batch_size", 32))
    loader = DataLoader(
        dset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=seq_collate_eth,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ETHMotionTransformer(
        model_config=cfg.MODEL, logger=_NullLogger(), config=cfg
    )
    denoiser = FlowMatcher(cfg, model, logger=_NullLogger())
    denoiser.load_state_dict(state)
    denoiser.to(device)
    denoiser.eval()

    print(
        f"[eth-transfer] batch_size={batch_size} seed={args.seed} "
        f"n_batches={len(loader)}",
        flush=True,
    )

    metric_impl = Trainer.__new__(Trainer)
    totals = {name: [0.0, 0.0, 0.0, 0.0] for name in _METRIC_NAMES}
    set_random_seed(args.seed)
    n_agents = 0
    per_agent_rows: list[dict[str, object]] = []
    for i, batch in enumerate(loader):
        if args.n_batches and i >= args.n_batches:
            break
        batch = {
            k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()
        }
        with torch.no_grad():
            pred, *_ = denoiser.sample(
                batch, num_trajs=int(cfg.denoising_head_preds), return_all_states=False
            )
        pred = rearrange(pred, "b k a (f d) -> (b a) k f d", f=int(cfg.future_frames))[
            ..., :2
        ]
        pred = unnormalize_min_max(pred, cfg.fut_traj_min, cfg.fut_traj_max, -1, 1)
        gt = rearrange(batch["fut_traj_original_scale"], "b a f d -> (b a) f d")
        dist = torch.linalg.norm(pred - gt[:, None], dim=-1)  # [BA, K, F]
        if args.per_agent_out:
            idx_tensor = batch.get("index")
            ped_ids = getattr(dset, "ped_ids", None)
            best_ade = dist.mean(dim=-1).min(dim=1).values
            best_fde = dist[..., -1].min(dim=1).values
            for sample in range(dist.shape[0]):
                window_id = (
                    int(idx_tensor[sample].item())
                    if idx_tensor is not None
                    else int(n_agents + sample)
                )
                agent_id = (
                    int(ped_ids[window_id])
                    if ped_ids is not None and 0 <= window_id < len(ped_ids)
                    else -1
                )
                per_agent_rows.append(
                    {
                        "fold": args.eval_scene,
                        "mode": video_mode,
                        "window_id": window_id,
                        "agent_id": agent_id,
                        "ade_min": f"{float(best_ade[sample]):.9f}",
                        "fde_min": f"{float(best_fde[sample]):.9f}",
                    }
                )
        for t in range(4):
            end_frame = 3 * (t + 1)
            ade, fde, ade_avg, fde_avg = metric_impl.compute_ADE_FDE(dist, end_frame)
            jade, jfde, jade_avg, jfde_avg = metric_impl.compute_JADE_JFDE(
                dist, end_frame
            )
            a_var, f_var = metric_impl.compute_avar_fvar(pred, end_frame)
            masd = metric_impl.compute_MASD(pred, end_frame)
            totals["ADE_min"][t] += float(ade)
            totals["FDE_min"][t] += float(fde)
            totals["ADE_avg"][t] += float(ade_avg)
            totals["FDE_avg"][t] += float(fde_avg)
            totals["JADE_min"][t] += float(jade)
            totals["JFDE_min"][t] += float(jfde)
            totals["JADE_avg"][t] += float(jade_avg)
            totals["JFDE_avg"][t] += float(jfde_avg)
            totals["A_var"][t] += float(a_var)
            totals["F_var"][t] += float(f_var)
            totals["MASD"][t] += float(masd)
        n_agents += dist.shape[0]
        if (i + 1) % 10 == 0:
            print(f"[eth-transfer] batch {i + 1}/{len(loader)}", flush=True)

    if n_agents == 0:
        raise SystemExit("No test agents evaluated.")

    if args.per_agent_out:
        per_agent_path = Path(args.per_agent_out)
        per_agent_path.parent.mkdir(parents=True, exist_ok=True)
        with per_agent_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "fold",
                    "mode",
                    "window_id",
                    "agent_id",
                    "ade_min",
                    "fde_min",
                ],
            )
            writer.writeheader()
            writer.writerows(per_agent_rows)
        print(
            f"[eth-transfer] per-agent rows -> {per_agent_path} ({len(per_agent_rows)})",
            flush=True,
        )

    metrics = {name: [value / n_agents for value in totals[name]] for name in totals}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "condition",
        "eval_scene",
        "norm_scene",
        "video_mode",
        "split",
        "n_agents",
        "ade_min",
        "fde_min",
        "ade_avg",
        "fde_avg",
    ]
    header += [f"{name}_{t}s" for t in range(1, 5) for name in _METRIC_NAMES]
    row = [
        args.condition,
        args.eval_scene,
        args.norm_scene,
        video_mode,
        args.split,
        n_agents,
        f"{metrics['ADE_min'][3]:.6f}",
        f"{metrics['FDE_min'][3]:.6f}",
        f"{metrics['ADE_avg'][3]:.6f}",
        f"{metrics['FDE_avg'][3]:.6f}",
    ]
    row += [f"{metrics[name][t]:.6f}" for t in range(4) for name in _METRIC_NAMES]
    with open(f"{out}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerow(row)
    print(
        f"[eth-transfer] scene={args.eval_scene} norm={args.norm_scene} "
        f"ADE_min={metrics['ADE_min'][3]:.4f} FDE_min={metrics['FDE_min'][3]:.4f} "
        f"ADE_avg={metrics['ADE_avg'][3]:.4f} FDE_avg={metrics['FDE_avg'][3]:.4f} "
        f"JADE_min={metrics['JADE_min'][3]:.4f} "
        f"JFDE_min={metrics['JFDE_min'][3]:.4f} n={n_agents}",
        flush=True,
    )


if __name__ == "__main__":
    main()
