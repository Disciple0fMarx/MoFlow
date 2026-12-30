"""Stage-3-parity IMLE distillation entry point for ETH/UCY (LOSO).

Companion to ``fm_eth_agent.py``: uses the *same* raw TU-Clausthal dataset,
agent-crop memmap cache, ResNet-18 global feature cache, validation embargo and
``AGENTS=1`` contract as the Stage-3 teacher.  The student is an
``ETHIMLETransformer`` (IMLE head) warm-started from the teacher's
``context_encoder`` / ``motion_decoder`` with flow-time/adaLN omitted; per
MoFlow Algorithm 1, training targets ``y_t`` are $K=20$ correlated teacher
rollouts sampled on-the-fly from the frozen 10-step Euler teacher (or loaded
from a content-addressed cache via ``--teacher_rollout_cache``), never legacy
``.pkl`` files or raw GT.

Five locked modes (``--mode``): ``off``, ``static``, ``full``, ``arm_a``
(agent_off), ``arm_b`` (trimodal_full).

Example::

    python imle_eth_agent.py --cfg cfg/eth_ucy/imle_canary_v2.yml --subset eth \
        --mode arm_a \
        --teacher_ckpt results_canary_v2/cor_fm_canary_v2/<run>/models/checkpoint_best.pt \
        --crop_cache_dir cache/ethucy_crops_96
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

from data.dataloader_eth_ucy import ETHDataset, seq_collate_eth
from fm_eth import resolve_data_dir
from models.backbone_eth_ucy import ETHIMLETransformer
from models.imle import IMLE
from utils.config import Config
from utils.imle_parity import (
    IMLE_MODES,
    apply_imle_mode,
    build_distillation_teacher,
    build_imle_provenance,
    copy_teacher_weights_to_imle,
    crop_bypass_flags,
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

SUBSETS = ("eth", "hotel", "univ", "zara1", "zara2")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cfg", default="cfg/eth_ucy/imle_canary_v2.yml", type=str)
    p.add_argument("--exp", "--exp_name", dest="exp_name", default="", type=str)
    p.add_argument("--subset", "--held_out_scene", dest="subset", required=True, choices=SUBSETS)
    p.add_argument(
        "--mode", default=None, choices=IMLE_MODES,
        help="Locked 5-mode convention (off/static/full/arm_a/arm_b); "
        "inferred from config when omitted.",
    )
    p.add_argument("--global_video_mode", default=None, choices=IMLE_MODES,
                   help="Legacy alias for --mode.")
    p.add_argument("--data_root", default=None, type=str)
    p.add_argument("--data_dir", default=None, type=str)
    p.add_argument("--data_source", default="original", type=str)
    p.add_argument("--data_norm", default="min_max", choices=["min_max", "original", "sqrt"])
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--rotate_time_frame", default=0, type=int)
    p.add_argument("--rotate_aug", action="store_true")

    # ---- Visual conditioning (Stage-3 parity) --------------------------------
    p.add_argument("--video_features_root", default=None, type=str)
    p.add_argument("--crop_size", default=None, type=int)
    p.add_argument("--crop_cache_dir", default=None, type=str)
    p.add_argument("--ignore-crop-video-mtime", dest="ignore_crop_video_mtime",
                   action="store_true",
                   help="Bypass ETH/UCY crop video mtime/code-hash checks "
                   "(also enabled by CROP_CACHE_BYPASS=1).")

    # ---- Opt-in de-leaked validation split -----------------------------------
    p.add_argument("--val_split_mode", default=None, choices=["random", "block"])
    p.add_argument("--val_block_index", default=None, type=int)
    p.add_argument("--val_embargo_frames", "--val_temporal_embargo",
                   dest="val_embargo_frames", default=None, type=int)
    p.add_argument("--val_embargo_scope", default=None, choices=["ped", "scene"])
    p.add_argument("--val_fraction", default=None, type=float)
    p.add_argument("--val_seed", default=None, type=int)

    # ---- Teacher contract ----------------------------------------------------
    p.add_argument("--teacher_ckpt", default=None, type=str,
                   help="Stage-3 teacher checkpoint (models/checkpoint_best.pt).")
    p.add_argument("--teacher_provenance", default=None, type=str,
                   help="Optional explicit path to teacher provenance.json.")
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


def build_cfg(args: argparse.Namespace) -> tuple[Config, str, str]:
    """Apply CLI overrides without creating any directories."""
    cfg = Config(args.cfg, args.exp_name)
    tag = "_"

    cfg.denoising_method = "imle"
    cfg.objective = "set"
    cfg.latent_tau = 0
    cfg.dataset = "eth_ucy"
    cfg.data_source = args.data_source
    cfg.data_norm = args.data_norm
    cfg.subset = args.subset
    cfg.held_out_scene = args.subset
    cfg.rotate = bool(args.rotate)
    cfg.rotate_time_frame = int(args.rotate_time_frame)
    cfg.rotate_aug = bool(args.rotate_aug)
    cfg.seed = int(args.seed)
    cfg.teacher_sampling_steps = int(args.teacher_sampling_steps)

    mode = resolve_mode(args, cfg)
    ctx = cfg.MODEL.CONTEXT_ENCODER
    ctx.NAME = "ETHEncoder"
    ctx.HELD_OUT_SCENE = args.subset
    ctx.AGENT_ENCODER_TYPE = "resnet18"
    ctx.VIDEO_DIM_RAW = int(ctx.get("VIDEO_DIM_RAW", 512))
    ctx.VIDEO_DIM = int(ctx.get("VIDEO_DIM", 32))
    ctx.TRAJ_CHANNELS = int(ctx.get("TRAJ_CHANNELS", 6))
    ctx.FULL_VIDEO_POOL = bool(ctx.get("FULL_VIDEO_POOL", True))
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

    # ---- Validation split (defaults from cfg; legacy no-embargo if unset) ----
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

    # ---- IMLE / optimization -------------------------------------------------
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

    tag += f"_ETH_ho{args.subset}_imle_{mode}_C{args.crop_size}"
    tag += f"_BS{cfg.train_batch_size}_EP{cfg.OPTIMIZATION.NUM_EPOCHS}"
    if args.smoke_max_train or args.smoke_max_test:
        tag += f"_smoketrain{args.smoke_max_train or 0}_test{args.smoke_max_test or 0}"
    tag = tag.replace("__", "_")
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg, tag, mode


def init_basics(args: argparse.Namespace, data_dir: str | None) -> tuple[Config, object, SummaryWriter, str]:
    cfg, tag, mode = build_cfg(args)
    logger = cfg.create_dirs(tag_suffix=tag)
    if not args.no_fix_random_seed:
        set_random_seed(args.seed)
    tb_dir = os.path.abspath(os.path.join(cfg.log_dir, "../tb"))
    os.makedirs(tb_dir, exist_ok=True)
    tb_log = SummaryWriter(log_dir=tb_dir)
    back_up_code_git(cfg, logger=logger)
    log_config_to_file(cfg.yml_dict, logger=logger)
    write_run_manifest(cfg, mode=mode, tag_suffix=tag, args=args)
    print(f"[imle_eth_agent] run_dir={cfg.cfg_dir}")
    return cfg, logger, tb_log, mode


def build_data_loaders(cfg: Config, args: argparse.Namespace, data_dir: str):
    ctx = cfg.MODEL.CONTEXT_ENCODER
    common = dict(
        cfg=cfg,
        data_dir=data_dir,
        subset=args.subset,
        rotate_time_frame=args.rotate_time_frame,
        imle=False,  # Stage-3 raw dataset; teacher generates y_t online
        type=args.data_source,
        video_mode=str(ctx.VIDEO_MODE),
        crop_cache_dir=getattr(args, "crop_cache_dir", None),
        **crop_bypass_flags(args),
    )
    train_dset = ETHDataset(training=True, **common)
    test_dset = ETHDataset(training=False, **common)

    loader_kwargs = dict(
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        collate_fn=seq_collate_eth,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    from torch.utils.data import Subset

    train_src = (
        Subset(train_dset, range(min(int(args.smoke_max_train), len(train_dset))))
        if args.smoke_max_train is not None
        else train_dset
    )
    if isinstance(train_src, Subset):
        # Preserve embargo metadata alignment for the capped smoke split.
        for attr in ("frame_ids", "ped_ids", "scene_by_sample"):
            arr = getattr(train_dset, attr, None)
            if arr is not None:
                setattr(train_src, attr, arr[list(train_src.indices)])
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
    if args.print_run_dir:
        cfg, tag, _ = build_cfg(args)
        print(imle_run_dir(cfg.results_root_dir, cfg.cfg_name, args.exp_name, tag))
        return
    data_dir = resolve_data_dir(args)
    cfg, logger, tb_log, mode = init_basics(args, data_dir=data_dir)

    teacher_sd, teacher_path = load_teacher_checkpoint(args.teacher_ckpt)
    teacher_prov = load_teacher_provenance(teacher_path, args.teacher_provenance)
    prov_errors = validate_teacher_provenance(teacher_prov, mode, held_out_scene=args.subset)
    if prov_errors:
        raise ValueError("Teacher/student mode mismatch:\n  " + "\n  ".join(prov_errors))

    # Enforce AGENTS=1 *before* building the student model.
    apply_imle_mode(cfg, mode)
    train_loader, test_loader = build_data_loaders(cfg, args, data_dir)
    norm_bounds_path = resolve_and_copy_norm_bounds(cfg, teacher_path, logger=logger)
    imle_model, warm_start = build_network(cfg, logger, teacher_sd)
    teacher, teacher_info = build_distillation_teacher(cfg, mode, teacher_sd, logger)
    teacher_info.update({"checkpoint": str(teacher_path), "warm_start": warm_start})
    rollout_cache = resolve_teacher_rollout_cache(
        args, cfg, mode=mode, split="train", scene=args.subset,
        teacher=teacher, teacher_ckpt=teacher_path, train_loader=train_loader,
        logger=logger,
    )

    provenance = build_imle_provenance(
        args, cfg, mode, teacher_info=teacher_info, data_dir=data_dir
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

    # Run the strict audit at the end of a full run (never touches teacher dirs).
    from tools.imle_verify import audit_run

    report = audit_run(Path(cfg.cfg_dir))
    logger.info(
        "imle_audit: ok=%s errors=%s", report["ok"], json.dumps(report["errors"])
    )


if __name__ == "__main__":
    main()
