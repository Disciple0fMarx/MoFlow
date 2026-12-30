"""Stage-3-parity IMLE distillation entry point for SDD (LOSO).

Companion to ``fm_sdd_agent.py``: reuses its exact ``SDDAgentCentricDataset`` +
``collate_sdd_agent`` + ``ETHMotionTransformer`` visual contract, freezes the
Stage-3 teacher, and per MoFlow Algorithm 1 samples $K=20$ teacher trajectory
rollouts with 10-step Euler (online or via ``--teacher_rollout_cache``) to
train an ``ETHIMLETransformer`` student warm-started on
``context_encoder`` / ``motion_decoder`` with flow-time/adaLN omitted.

Five locked modes (``--mode``): ``off``, ``static``, ``full``, ``arm_a``
(agent_off), ``arm_b`` (trimodal_full).

Example::

    python imle_sdd_agent.py --cfg cfg/sdd/imle_canary_v2.yml \
        --held_out_scene bookstore --mode arm_a \
        --teacher_ckpt results_sdd/cor_fm/<run>/models/checkpoint_best.pt \
        --crop_cache_dir cache/sdd_crops_96
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

from data.dataloader_sdd_global import SDD_SCENES
from fm_sdd_agent import SDDAgentCentricDataset, collate_sdd_agent
from models.backbone_eth_ucy import ETHIMLETransformer
from models.imle import IMLE
from utils.config import Config
from utils.norm_bounds import maybe_persist_bounds_from_cfg
from utils.imle_parity import (
    IMLE_MODES,
    apply_imle_mode,
    build_distillation_teacher,
    build_imle_provenance,
    copy_teacher_weights_to_imle,
    load_teacher_checkpoint,
    load_teacher_provenance,
    resolve_and_copy_norm_bounds,
    imle_run_dir,
    resolve_mode,
    resolve_teacher_rollout_cache,
    validate_teacher_provenance,
    write_provenance,
    write_run_manifest,
    write_val_split_diagnostics,
)
from utils.utils import back_up_code_git, log_config_to_file, set_random_seed
from trainer.imle_trainers import IMLETrainer
from video_encoder.sdd_adapter import DEFAULT_SDD_ROOT, expand_sdd_root, is_kaggle

MODES = IMLE_MODES


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default="cfg/sdd/imle_canary_v2.yml", type=str)
    p.add_argument("--exp", "--exp_name", dest="exp_name", default="", type=str)
    p.add_argument("--held_out_scene", "--subset", dest="held_out_scene",
                   default=None, choices=SDD_SCENES,
                   help="LOSO held-out scene (required for training).")
    p.add_argument("--mode", default=None, choices=IMLE_MODES,
                   help="Locked 5-mode convention (off/static/full/arm_a/arm_b).")
    p.add_argument("--global_video_mode", default=None, choices=IMLE_MODES,
                   help="Legacy alias for --mode.")
    p.add_argument("--sdd_root", default=None, type=str,
                   help=f"SDD dataset root (default: {DEFAULT_SDD_ROOT}; auto-Kaggle).")

    # ---- Visual conditioning (Stage-3 parity) --------------------------------
    p.add_argument("--video_features_root", default=None, type=str)
    p.add_argument("--crop_size", default=None, type=int)
    p.add_argument("--padding", default=0, type=int)
    p.add_argument("--drop_lost", action="store_true")
    p.add_argument("--crop_cache_dir", default=None, type=str)
    p.add_argument("--ignore-crop-video-mtime", dest="ignore_crop_video_mtime",
                   action="store_true",
                   help="Accepted for ETH/UCY CLI parity (SDD crop cache has no "
                   "video-mtime check).")

    # ---- Opt-in de-leaked validation split -----------------------------------
    p.add_argument("--val_split_mode", default=None, choices=["random", "block"])
    p.add_argument("--val_block_index", default=None, type=int)
    p.add_argument("--val_embargo_frames", "--val_temporal_embargo",
                   dest="val_embargo_frames", default=None, type=int)
    p.add_argument("--val_embargo_scope", default=None, choices=["ped", "scene"])
    p.add_argument("--val_fraction", default=None, type=float)
    p.add_argument("--val_seed", default=None, type=int)

    # ---- Teacher contract ----------------------------------------------------
    p.add_argument("--teacher_ckpt", default=None, type=str)
    p.add_argument("--teacher_provenance", default=None, type=str)
    p.add_argument("--teacher_sampling_steps", default=10, type=int)
    p.add_argument("--teacher_rollout_cache", default=None, type=str,
                   help="Precomputed Algorithm-1 teacher rollout artifact (.pt) "
                   "keyed to teacher ckpt + split + mode; skips online ODE passes.")
    p.add_argument("--build_teacher_rollout_cache", default=None, type=str,
                   help="Sample the frozen teacher once over the train split and "
                   "write this .pt artifact, then train from it.")

    # ---- IMLE / optimization -------------------------------------------------
    p.add_argument("--distillation_mode", default=None,
                   choices=["teacher_imle_chamfer", "teacher_imle_chamfer_with_gt",
                            "legacy_gt_imle"])
    p.add_argument("--num_to_gen", "--imle_num_samples_m", dest="num_to_gen",
                   default=None, type=int,
                   help="m: number of one-step student hypotheses per context.")
    p.add_argument("--loss_reg_gt_weight", default=None, type=float)
    p.add_argument("--loss_reg_chamfer_weight", default=None, type=float)
    p.add_argument("--loss_reg_reduction", default=None, choices=["mean", "sum"])
    p.add_argument("--loss_reg_squared", default=None, type=lambda s: s.lower() == "true")
    p.add_argument("--epochs", default=None, type=int)
    p.add_argument("--batch_size", default=None, type=int)
    p.add_argument("--eval_batch_size", default=None, type=int)
    p.add_argument("--checkpt_freq", default=5, type=int)
    p.add_argument("--max_num_ckpts", default=5, type=int)
    p.add_argument("--init_lr", default=None, type=float)
    p.add_argument("--weight_decay", default=None, type=float)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--no_fix_random_seed", action="store_true")
    p.add_argument("--num_workers", default=2, type=int)
    p.add_argument("--prefetch_factor", default=2, type=int)
    p.add_argument("--save_samples", action="store_true")
    p.add_argument("--eval", "--eval_only", dest="eval_only", action="store_true")
    p.add_argument("--eval_on_train", action="store_true")
    p.add_argument("--smoke_max_train", default=None, type=int,
                   help="Smoke-test only: cap train windows after loading.")
    p.add_argument("--smoke_max_test", default=None, type=int,
                   help="Smoke-test only: cap test windows after loading.")
    p.add_argument("--print_run_dir", action="store_true",
                   help="Print the exact run directory (cfg_dir) that would be "
                   "created by this config and exit before touching checkpoints/data.")
    return p.parse_args()


def build_cfg(args: argparse.Namespace, sdd_root: str) -> tuple[Config, str, str]:
    """Apply CLI overrides without creating any directories."""
    cfg = Config(args.cfg, args.exp_name)
    tag = "_"

    cfg.denoising_method = "imle"
    cfg.objective = "set"
    cfg.latent_tau = 0
    cfg.dataset = "sdd"
    cfg.data_norm = str(getattr(cfg, "data_norm", "min_max"))
    cfg.rotate = False
    cfg.seed = int(args.seed)
    cfg.teacher_sampling_steps = int(args.teacher_sampling_steps)
    cfg.data_dir = sdd_root
    cfg.data_root = sdd_root

    mode = resolve_mode(args, cfg)
    ctx = cfg.MODEL.CONTEXT_ENCODER
    ctx.NAME = "ETHEncoder"
    ctx.SDD_ROOT = sdd_root
    ctx.HELD_OUT_SCENE = args.held_out_scene
    ctx.AGENT_ENCODER_TYPE = "resnet18"
    ctx.PAST_FRAMES = int(getattr(cfg, "past_frames", 8))
    ctx.VIDEO_DIM_RAW = int(ctx.get("VIDEO_DIM_RAW", 512))
    ctx.VIDEO_DIM = int(ctx.get("VIDEO_DIM", 32))
    ctx.TRAJ_CHANNELS = int(ctx.get("TRAJ_CHANNELS", 6))
    ctx.FULL_VIDEO_POOL = True
    ctx.VIDEO_SMOOTH_SIGMA = float(ctx.get("VIDEO_SMOOTH_SIGMA", 0.0))
    ctx.RESNET_FREEZE_BLOCKS = int(ctx.get("RESNET_FREEZE_BLOCKS", 2))
    ctx.SPATIAL_DROPOUT_RATE = float(ctx.get("SPATIAL_DROPOUT_RATE", 0.5))

    crop_size = args.crop_size if args.crop_size is not None else int(ctx.AGENT_CROP_SIZE[0])
    if crop_size <= 0:
        raise ValueError(f"--crop_size must be positive, got {crop_size}")
    ctx.AGENT_CROP_SIZE = [int(crop_size), int(crop_size)]
    args.crop_size = int(crop_size)

    crop_cache_dir = args.crop_cache_dir if args.crop_cache_dir is not None else ctx.get("AGENT_CROP_CACHE_ROOT", None)
    if crop_cache_dir is not None:
        crop_cache_dir = os.path.expanduser(str(crop_cache_dir))
        ctx.AGENT_CROP_CACHE_ROOT = crop_cache_dir
        tag += "_cc"
    args.crop_cache_dir = crop_cache_dir
    cfg.AGENT_CROP_CACHE_ROOT = crop_cache_dir

    if args.video_features_root is not None:
        ctx.VIDEO_FEATURES_ROOT = str(args.video_features_root)
    cfg.video_features_root = str(ctx.get("VIDEO_FEATURES_ROOT", ""))

    for arg_name, cfg_name in (
        ("val_split_mode", "VAL_SPLIT_MODE"),
        ("val_block_index", "VAL_BLOCK_INDEX"),
        ("val_embargo_frames", "VAL_TEMPORAL_EMBARGO_FRAMES"),
        ("val_embargo_scope", "VAL_EMBARGO_SCOPE"),
        ("val_fraction", "VAL_FRACTION"),
        ("val_seed", "VAL_SEED"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            setattr(cfg, cfg_name, value)
    embargo = int(cfg.get("VAL_TEMPORAL_EMBARGO_FRAMES", 0) or 0)
    if embargo < 0:
        raise ValueError(f"VAL_TEMPORAL_EMBARGO_FRAMES must be >= 0, got {embargo}")
    if embargo > 0:
        tag += (
            f"_emb{embargo}{str(cfg.get('VAL_EMBARGO_SCOPE', 'ped'))[0]}"
            f"_{cfg.get('VAL_SPLIT_MODE', 'random')}"
        )
        if cfg.get("VAL_SPLIT_MODE", "random") == "block":
            tag += f"b{int(cfg.get('VAL_BLOCK_INDEX', 5))}"

    for arg_name, cfg_name in (
        ("num_to_gen", "num_to_gen"),
        ("loss_reg_gt_weight", "loss_reg_gt_weight"),
        ("loss_reg_chamfer_weight", "loss_reg_chamfer_weight"),
        ("loss_reg_reduction", "loss_reg_reduction"),
        ("loss_reg_squared", "loss_reg_squared"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            setattr(cfg, cfg_name, value)
    cfg.num_to_gen = int(cfg.get("num_to_gen", 20))
    cfg.loss_reg_reduction = str(cfg.get("loss_reg_reduction", "sum"))
    cfg.loss_reg_squared = bool(cfg.get("loss_reg_squared", False))
    cfg.loss_reg_gt_weight = float(cfg.get("loss_reg_gt_weight", 0.0))
    cfg.loss_reg_chamfer_weight = float(cfg.get("loss_reg_chamfer_weight", 1.0))
    cfg.denoising_head_preds = int(cfg.get("denoising_head_preds", 20))
    cfg.k_preds = int(cfg.get("k_preds", 20))
    cfg.distillation_mode = str(
        args.distillation_mode
        or cfg.get("distillation_mode", "teacher_imle_chamfer")
    )
    if cfg.distillation_mode == "teacher_imle_chamfer" and cfg.loss_reg_gt_weight > 0:
        cfg.distillation_mode = "teacher_imle_chamfer_with_gt"

    if args.init_lr is not None:
        cfg.OPTIMIZATION.LR = args.init_lr
    if args.weight_decay is not None:
        cfg.OPTIMIZATION.WEIGHT_DECAY = args.weight_decay
    if args.epochs is not None:
        cfg.OPTIMIZATION.NUM_EPOCHS = args.epochs
    if args.batch_size is not None:
        cfg.train_batch_size = args.batch_size
        if args.eval_batch_size is None:
            cfg.test_batch_size = args.batch_size * 2
    if args.eval_batch_size is not None:
        cfg.test_batch_size = args.eval_batch_size
    if args.checkpt_freq is not None:
        cfg.checkpt_freq = args.checkpt_freq
    cfg.max_num_ckpts = args.max_num_ckpts

    tag += f"SDD_ho{args.held_out_scene}_imle_{mode}_C{args.crop_size}"
    tag += f"_BS{cfg.train_batch_size}_EP{cfg.OPTIMIZATION.NUM_EPOCHS}"
    if args.smoke_max_train or args.smoke_max_test:
        tag += f"_smoketrain{args.smoke_max_train or 0}_test{args.smoke_max_test or 0}"
    tag = tag.replace("__", "_")
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg, tag, mode


def init_basics(args: argparse.Namespace) -> tuple[Config, object, SummaryWriter, str, str]:
    sdd_root = str(expand_sdd_root(args.sdd_root))
    cfg, tag, mode = build_cfg(args, sdd_root)
    logger = cfg.create_dirs(tag_suffix=tag)
    if not args.no_fix_random_seed:
        set_random_seed(args.seed)
    tb_dir = os.path.abspath(os.path.join(cfg.log_dir, "../tb"))
    os.makedirs(tb_dir, exist_ok=True)
    tb_log = SummaryWriter(log_dir=tb_dir)
    if is_kaggle() and args.sdd_root is None:
        print(f"[imle_sdd_agent] Kaggle detected -> SDD root: {sdd_root}")
    back_up_code_git(cfg, logger=logger)
    log_config_to_file(cfg.yml_dict, logger=logger)
    write_run_manifest(cfg, mode=mode, tag_suffix=tag, args=args)
    print(f"[imle_sdd_agent] run_dir={cfg.cfg_dir}")
    return cfg, logger, tb_log, mode, sdd_root


def _attach_embargo_metadata(dataset) -> None:
    """Expose (frame_ids, ped_ids, scene_by_sample) for build_embargoed_split."""
    rows = dataset.windows.rows
    dataset.frame_ids = np.asarray(rows["anchor_frame"], dtype=np.int64)
    dataset.ped_ids = np.asarray(rows["track_id"], dtype=np.int64)
    dataset.scene_by_sample = np.asarray(
        [str(s.decode("ascii", "ignore")).rstrip("\x00") for s in rows["scene"]],
        dtype=object,
    )


def build_data_loaders(cfg: Config, args: argparse.Namespace, sdd_root: str):
    ctx = cfg.MODEL.CONTEXT_ENCODER
    common = dict(
        cfg=cfg,
        sdd_root=sdd_root,
        held_out_scene=args.held_out_scene,
        crop_size=args.crop_size,
        padding=args.padding,
        drop_lost=args.drop_lost,
        use_video=bool(ctx.USE_VIDEO),
        video_features_root=getattr(ctx, "VIDEO_FEATURES_ROOT", None),
        video_mode=str(getattr(ctx, "VIDEO_MODE", "off")),
        crop_cache_dir=getattr(args, "crop_cache_dir", None),
    )
    train_dset = SDDAgentCentricDataset(training=True, split="train", **common)
    _attach_embargo_metadata(train_dset)
    test_dset = SDDAgentCentricDataset(training=False, split="test", **common)

    bounds_path = maybe_persist_bounds_from_cfg(cfg, run_dir=cfg.cfg_dir)
    if bounds_path is not None:
        print(f"[imle_sdd_agent] norm bounds: {bounds_path}")

    loader_kwargs = dict(
        num_workers=args.num_workers,
        collate_fn=collate_sdd_agent,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    from torch.utils.data import Subset

    train_src = (
        Subset(train_dset, range(min(int(args.smoke_max_train), len(train_dset))))
        if args.smoke_max_train is not None
        else train_dset
    )
    test_src = (
        Subset(test_dset, range(min(int(args.smoke_max_test), len(test_dset))))
        if args.smoke_max_test is not None
        else test_dset
    )
    train_loader = DataLoader(train_src, batch_size=cfg.train_batch_size, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_src, batch_size=cfg.test_batch_size, shuffle=False, **loader_kwargs)
    return train_loader, test_loader


def build_network(cfg: Config, logger, teacher_sd: dict | None):
    model = ETHIMLETransformer(model_config=cfg.MODEL, logger=logger, config=cfg)
    warm_start = None
    if teacher_sd is not None:
        warm_start = copy_teacher_weights_to_imle(model, teacher_sd, logger=logger)
    imle_model = IMLE(cfg=cfg, model=model, logger=logger)
    return imle_model, warm_start


def main() -> None:
    args = parse_args()
    if not args.eval_only and args.held_out_scene is None and not args.print_run_dir:
        raise SystemExit(
            "--held_out_scene is required for training. "
            f"Choose one of: {SDD_SCENES}"
        )
    if args.print_run_dir:
        cfg, tag, _ = build_cfg(args, str(expand_sdd_root(args.sdd_root)))
        print(imle_run_dir(cfg.results_root_dir, cfg.cfg_name, args.exp_name, tag))
        return
    cfg, logger, tb_log, mode, sdd_root = init_basics(args)

    teacher_sd, teacher_path = load_teacher_checkpoint(args.teacher_ckpt)
    teacher_prov = load_teacher_provenance(teacher_path, args.teacher_provenance)
    prov_errors = validate_teacher_provenance(
        teacher_prov, mode, held_out_scene=args.held_out_scene
    )
    if prov_errors:
        raise ValueError("Teacher/student mode mismatch:\n  " + "\n  ".join(prov_errors))

    apply_imle_mode(cfg, mode)
    train_loader, test_loader = build_data_loaders(cfg, args, sdd_root)
    norm_bounds_path = resolve_and_copy_norm_bounds(cfg, teacher_path, logger=logger)
    imle_model, warm_start = build_network(cfg, logger, teacher_sd)
    teacher, teacher_info = build_distillation_teacher(cfg, mode, teacher_sd, logger)
    teacher_info.update({"checkpoint": str(teacher_path), "warm_start": warm_start})
    rollout_cache = resolve_teacher_rollout_cache(
        args, cfg, mode=mode, split="train", scene=args.held_out_scene,
        teacher=teacher, teacher_ckpt=teacher_path, train_loader=train_loader,
        logger=logger,
    )

    provenance = build_imle_provenance(
        args, cfg, mode, teacher_info=teacher_info, data_dir=sdd_root
    )
    for path in write_provenance(cfg, provenance):
        logger.info("provenance written to %s", path)

    trainer = IMLETrainer(
        cfg,
        imle_model,
        train_loader,
        test_loader,
        tb_log=tb_log,
        logger=logger,
        gradient_accumulate_every=1,
        ema_decay=0.995,
        ema_update_every=1,
        save_samples=args.save_samples,
        teacher=teacher,
        rollout_cache=rollout_cache,
    )
    if getattr(cfg, "VAL_SPLIT_DIAGNOSTICS", None):
        write_val_split_diagnostics(cfg, cfg.VAL_SPLIT_DIAGNOSTICS)
    else:
        n_total = len(train_loader.dataset) if hasattr(train_loader, "dataset") else 0
        n_val = max(1, int(round(n_total * float(cfg.get("VAL_FRACTION", 0.1)))))
        write_val_split_diagnostics(
            cfg,
            {
                "val_split_mode": "train_split_random",
                "val_fraction": float(cfg.get("VAL_FRACTION", 0.1)),
                "val_seed": int(cfg.get("VAL_SEED", 0)),
                "embargo_frames": 0,
                "embargo_scope": str(cfg.get("VAL_EMBARGO_SCOPE", "ped")),
                "num_total_windows": int(n_total),
                "num_val_windows": int(n_val),
                "num_train_candidates": int(n_total),
                "num_embargoed_train_windows": 0,
                "num_effective_train_windows": int(max(0, n_total - n_val)),
            },
        )
    if norm_bounds_path is not None:
        logger.info("norm bounds: %s", norm_bounds_path)

    if args.eval_only:
        trainer.test(mode="best", eval_on_train=args.eval_on_train)
    else:
        trainer.train()
        trainer.test(mode="best", eval_on_train=False)
        trainer.test(mode="last", eval_on_train=False)

    from tools.imle_verify import audit_run

    report = audit_run(Path(cfg.cfg_dir))
    logger.info(
        "imle_audit: ok=%s errors=%s", report["ok"], json.dumps(report["errors"])
    )


if __name__ == "__main__":
    main()
