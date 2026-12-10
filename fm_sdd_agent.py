"""Training entry point for SDD with the agent-centric video encoder (LOSO).

Companion to ``fm_sdd_global.py``: the global variant conditions on scene-level
features; this variant drives the **agent-centric** branch.  It reuses the exact
same proven stack (``ETHMotionTransformer`` + ``FlowMatcher`` + ``Trainer``) so
metrics (minADE/minFDE), CFM loss, logging, evaluation (10-step Euler) and the
checkpoint layout are byte-for-byte compatible with the global run.

Stage-3 parity with ``fm_eth_agent.py``:
* ``--global_video_mode {off,static,full}`` controls the global scene stream.
  ``off`` (default) = agent-centric only; ``static``/``full`` enable tri-modal
  fusion (agent crops + global ResNet-18 scene features).
* Persistent ``np.memmap`` crop cache via ``--crop_cache_dir`` (build with
  ``python -m video_encoder.scripts.build_sdd_crop_cache``).
* Causal temporal fusion enabled by default (``USE_CAUSAL_TEMPORAL_FUSION=True``).
* Provenance + norm-bounds artifacts written per run.

Usage:
    python fm_sdd_agent.py --cfg cfg/sdd/cor_fm.yml --held_out_scene coupa
    python fm_sdd_agent.py --cfg cfg/sdd/cor_fm.yml --held_out_scene coupa \
        --global_video_mode full --video_features_root features/resnet18
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

from data.agent_crop_window import SDDAgentWindowDataset
from data.dataloader_sdd_global import (
    SDD_SCENES,
    SDDGlobalDataset,
    collate_sdd_global,
)
from models.backbone_eth_ucy import ETHMotionTransformer
from models.flow_matching import FlowMatcher
from trainer.denoising_model_trainers import Trainer
from utils.agent_crops import cache_manifest_digest
from utils.config import Config
from utils.norm_bounds import (
    apply_bounds_to_cfg,
    bounds_from_cfg,
    load_norm_bounds_from_run,
    maybe_persist_bounds_from_cfg,
    resolve_run_dir_from_checkpoint,
)
from utils.utils import back_up_code_git, log_config_to_file, set_random_seed
from video_encoder.sdd_adapter import (
    DEFAULT_SDD_ROOT,
    expand_sdd_root,
    is_kaggle,
)

VIDEO_MODES = ("off", "static", "full")
_NORM_BOUND_KEYS = ("past_traj_min", "past_traj_max", "fut_traj_min", "fut_traj_max")


# ---------------------------------------------------------------------------
# Dataset: SDDGlobalDataset + aligned agent-centric crops
# ---------------------------------------------------------------------------
class SDDAgentCentricDataset(SDDGlobalDataset):
    """``SDDGlobalDataset`` decorated with per-window agent-centric crops.

    Crops are fetched by :class:`~data.agent_crop_window.SDDAgentWindowDataset`
    using the *same* ``SDDWindowIndex`` rows, so trajectory features and visual
    crops refer to the exact same (scene, video, track, anchor). Each item adds::

        "agent_crops"       : [T_obs, C, S, S] uint8 tensor
        "agent_crops_valid" : bool
    """

    def __init__(
        self,
        cfg,
        training: bool = True,
        sdd_root=None,
        held_out_scene: str | None = None,
        split: str | None = None,
        crop_size: int = 96,
        padding: int = 0,
        drop_lost: bool = False,
        use_video: bool = False,
        video_features_root: str | Path | None = None,
        video_mode: str = "off",
        crop_cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__(
            cfg=cfg,
            training=training,
            sdd_root=sdd_root,
            held_out_scene=held_out_scene,
            split=split,
            use_video=use_video,
            video_features_root=video_features_root,
            video_mode=video_mode,
        )
        self._crop_ds = SDDAgentWindowDataset(
            sdd_root,
            self.windows,
            crop_size=int(crop_size),
            obs_frames=self.past_frames,
            padding=int(padding),
            drop_lost=bool(drop_lost),
            cache_dir=crop_cache_dir,
        )
        n_invalid = int((~self._crop_ds.valid).sum())
        if n_invalid:
            print(
                f"[fm_sdd_agent] {n_invalid:,}/{len(self._crop_ds):,} windows "
                "dropped by the strict drop_lost policy (opt-in)."
            )
        else:
            print(
                f"[fm_sdd_agent] all {len(self._crop_ds):,} windows carry usable "
                "agent-centric crops."
            )

    def __getitem__(self, idx: int) -> dict:
        item = super().__getitem__(idx)
        crops, valid = self._crop_ds[idx]
        item["agent_crops"] = torch.from_numpy(np.array(crops, copy=True))  # [T,C,S,S] uint8
        item["agent_crops_valid"] = bool(valid)
        return item


def collate_sdd_agent(batch: list[dict]) -> dict:
    """Collate trajectory/aux fields plus stacked agent-centric crops."""
    out = collate_sdd_global(batch)
    crops = torch.stack([b["agent_crops"] for b in batch], dim=0)  # [B, T, C, S, S]
    out["agent_crops"] = crops.unsqueeze(1).to(dtype=torch.float32)  # [B, 1, T, C, S, S]
    out["agent_crops_valid"] = torch.tensor(
        [b["agent_crops_valid"] for b in batch], dtype=torch.bool
    )
    return out


# ---------------------------------------------------------------------------
# CLI / config
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", default="cfg/sdd/cor_fm.yml", type=str)
    p.add_argument("--exp", "--exp_name", dest="exp_name", default="", type=str)
    p.add_argument("--eval", "--eval_only", dest="eval", action="store_true")
    p.add_argument("--eval_on_train", action="store_true")

    # ---- SDD-specific -------------------------------------------------------
    p.add_argument(
        "--sdd_root",
        default=None,
        type=str,
        help=(
            "SDD dataset root. Default: the Remote Lab Machine root "
            f"({DEFAULT_SDD_ROOT}); auto-switches to the Kaggle mirror when "
            "/kaggle exists. An explicit value always wins."
        ),
    )
    p.add_argument(
        "--held_out_scene",
        required=False,
        type=str,
        choices=SDD_SCENES,
        help="LOSO held-out scene. Required at training runtime.",
    )
    p.add_argument(
        "--global_video_mode",
        default=None,
        choices=VIDEO_MODES,
        help="off = pure agent-centric (default); static/full = enable the "
        "global scene stream and tri-modal fusion.",
    )
    p.add_argument(
        "--use_global_video",
        action="store_true",
        help="Shorthand for --global_video_mode full (ignored if "
        "--global_video_mode is given explicitly).",
    )
    p.add_argument(
        "--video_features_root",
        default="features/resnet18",
        type=str,
        help="ResNet-18 per-scene feature cache for static/full modes.",
    )
    p.add_argument("--crop_size", default=None, type=int,
                   help="Agent crop size (pixels); defaults to config AGENT_CROP_SIZE.")
    p.add_argument("--padding", default=0, type=int)
    p.add_argument(
        "--drop_lost",
        action="store_true",
        help="Strict opt-in: mark windows containing a 'lost' frame invalid.",
    )
    p.add_argument(
        "--crop_cache_dir",
        default=None,
        type=str,
        help="Persistent per-scene agent-crop memmap cache "
        "(build with video_encoder.scripts.build_sdd_crop_cache).",
    )
    p.add_argument(
        "--agent_encoder",
        default="resnet18",
        choices=["resnet18", "compact"],
        help="Agent-crop backbone: resnet18 (pretrained) | compact.",
    )

    # ---- Standard overrides (mirror fm_eth_agent.py / fm_sdd_global.py) ----
    p.add_argument("--epochs", default=None, type=int)
    p.add_argument("--batch_size", default=None, type=int)
    p.add_argument("--eval_batch_size", default=None, type=int)
    p.add_argument("--n_train", default=None, type=int)
    p.add_argument("--n_test", default=None, type=int)
    p.add_argument("--data_norm", default="min_max", choices=["min_max", "original"])
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--rotate_time_frame", default=0, type=int)
    p.add_argument("--rotate_aug", action="store_true")
    p.add_argument("--checkpt_freq", default=5, type=int)
    p.add_argument("--max_num_ckpts", default=5, type=int)
    p.add_argument("--fix_random_seed", action="store_true")
    p.add_argument("--seed", default=42, type=int)

    # ---- FM / arch / loss / optimization (subset mirror) ---------------------
    p.add_argument("--sampling_steps", default=10, type=int)
    p.add_argument("--t_schedule", default="logit_normal", choices=["uniform", "logit_normal"])
    p.add_argument("--logit_norm_mean", default=-0.5, type=float)
    p.add_argument("--logit_norm_std", default=1.5, type=float)
    p.add_argument("--fm_wrapper", default="direct", choices=["direct", "velocity", "precond"])
    p.add_argument("--fm_rew_sqrt", action="store_true")
    p.add_argument("--fm_in_scaling", action="store_true")
    p.add_argument("--perturb_ctx", default=0.0, type=float)
    p.add_argument("--drop_method", default="emb", choices=["None", "input", "emb"])
    p.add_argument("--drop_logi_k", default=20.0, type=float)
    p.add_argument("--drop_logi_m", default=0.5, type=float)
    p.add_argument("--use_pre_norm", action="store_true")
    p.add_argument("--num_layers", default=None, type=int)
    p.add_argument("--dropout", default=None, type=float)
    p.add_argument("--tied_noise", action="store_true")
    p.add_argument("--loss_nn_mode", default="agent", choices=["agent", "scene"])
    p.add_argument("--loss_reg_reduction", default="sum", choices=["mean", "sum"])
    p.add_argument("--loss_reg_squared", action="store_true")
    p.add_argument("--loss_velocity", action="store_true")
    p.add_argument("--loss_cls_weight", default=1.0, type=float)
    p.add_argument("--diversity_weight", "--diversity-weight", dest="diversity_weight",
                   default=0.1, type=float,
                   help="Override OPTIMIZATION.LOSS_WEIGHTS['div'] (default: 0.1).")
    p.add_argument("--diversity_margin", "--diversity-margin", dest="diversity_margin",
                   default=0.25, type=float,
                   help="Override OPTIMIZATION.DIVERSITY_MARGIN (default: 0.25).")
    p.add_argument("--init_lr", default=None, type=float)
    p.add_argument("--weight_decay", default=None, type=float)

    # ---- VRAM / throughput ---------------------------------------------------
    p.add_argument("--grad_accum_steps", default=1, type=int,
                   help="Gradient accumulation (Trainer.gradient_accumulate_every).")
    p.add_argument("--amp", default="fp16", choices=["no", "fp16", "bf16"],
                   help="Accelerator mixed_precision (fp16 on CUDA).")
    p.add_argument("--num_workers", default=2, type=int)
    p.add_argument("--prefetch_factor", default=2, type=int)
    p.add_argument("--ckpt", default=None, type=str,
                   help="Checkpoint to evaluate with --eval_only.")
    return p.parse_args()


def _resolve_global_video_mode(args: argparse.Namespace, cfg: Config) -> str:
    if args.global_video_mode is not None:
        return str(args.global_video_mode)
    if getattr(args, "use_global_video", False):
        return "full"
    cfg_mode = getattr(cfg.MODEL.CONTEXT_ENCODER, "VIDEO_MODE", None)
    if cfg_mode is not None:
        mode = str(cfg_mode)
        if mode not in VIDEO_MODES:
            raise ValueError(f"Invalid VIDEO_MODE in config: {cfg_mode!r}")
        return mode
    return "off"


def _git_commit() -> str:
    try:
        import git

        return git.Repo(search_parent_directories=True).head.object.hexsha
    except Exception:
        return "unknown"


def build_provenance(args: argparse.Namespace, cfg: Config, data_dir: str | None = None) -> dict:
    ctx = cfg.MODEL.CONTEXT_ENCODER
    return {
        "git_commit": _git_commit(),
        "cfg": str(args.cfg),
        "held_out_scene": str(args.held_out_scene),
        "crop_size": [int(v) for v in ctx.AGENT_CROP_SIZE],
        "global_video_mode": str(ctx.VIDEO_MODE),
        "use_global_video": bool(ctx.USE_VIDEO),
        "use_agent_video": bool(ctx.USE_AGENT_VIDEO),
        "use_tri_modal_fusion": bool(ctx.USE_TRI_MODAL_FUSION),
        "use_causal_temporal_fusion": bool(getattr(ctx, "USE_CAUSAL_TEMPORAL_FUSION", False)),
        "agent_encoder_type": str(getattr(ctx, "AGENT_ENCODER_TYPE", "resnet18")),
        "video_features_root": str(getattr(ctx, "VIDEO_FEATURES_ROOT", "")),
        "crop_cache_dir": str(getattr(args, "crop_cache_dir", "") or ""),
        "crop_cache_manifest_sha256": cache_manifest_digest(args.crop_cache_dir)
        if getattr(args, "crop_cache_dir", None)
        else None,
        "seed": int(args.seed),
        "data_dir": str(data_dir) if data_dir is not None else None,
        "data_norm": str(getattr(cfg, "data_norm", "min_max")),
        "sampling_steps": int(cfg.sampling_steps),
        "t_schedule": str(cfg.t_schedule),
        "drop_method": str(getattr(cfg, "drop_method", "")),
        "fm_wrapper": str(getattr(cfg, "fm_wrapper", "")),
        "objective": str(getattr(cfg, "objective", "")),
        "data_augmentation.rotate": bool(getattr(cfg, "rotate", False)),
        "data_augmentation.rotate_time_frame": int(getattr(cfg, "rotate_time_frame", 0)),
        "data_augmentation.rotate_aug": bool(getattr(cfg, "rotate_aug", False)),
        "epochs": int(cfg.OPTIMIZATION.NUM_EPOCHS),
        "batch_size": int(cfg.train_batch_size),
        "eval_batch_size": int(cfg.test_batch_size),
        "lr": float(cfg.OPTIMIZATION.LR),
        "weight_decay": float(getattr(cfg.OPTIMIZATION, "WEIGHT_DECAY", 0.0)),
        "diversity_weight": float(cfg.OPTIMIZATION.LOSS_WEIGHTS.get("div", 0.0)),
        "diversity_margin": float(getattr(cfg.OPTIMIZATION, "DIVERSITY_MARGIN", 0.0)),
    }


def write_provenance(cfg: Config, provenance: dict) -> list[Path]:
    blob = json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    written: list[Path] = []
    for directory in (cfg.cfg_dir, cfg.model_dir):
        path = Path(directory) / "provenance.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(blob, encoding="utf-8")
        written.append(path)
    return written


def init_basics(args: argparse.Namespace) -> tuple[Config, object, SummaryWriter, str]:
    cfg = Config(args.cfg, args.exp_name)
    tag = "_"

    cfg.denoising_method = "fm"
    cfg.sampling_steps = args.sampling_steps
    cfg.t_schedule = args.t_schedule
    cfg.fm_wrapper = args.fm_wrapper
    cfg.fm_rew_sqrt = args.fm_rew_sqrt
    cfg.fm_in_scaling = args.fm_in_scaling
    if args.t_schedule == "logit_normal":
        cfg.logit_norm_mean = args.logit_norm_mean
        cfg.logit_norm_std = args.logit_norm_std
    cfg.perturb_ctx = args.perturb_ctx
    cfg.drop_method = args.drop_method
    cfg.drop_logi_k = args.drop_logi_k
    cfg.drop_logi_m = args.drop_logi_m
    cfg.MODEL.USE_PRE_NORM = args.use_pre_norm

    if args.num_layers is not None:
        cfg.MODEL.NUM_LAYERS = args.num_layers
        cfg.MODEL.CONTEXT_ENCODER.NUM_ATTN_LAYERS = args.num_layers
        cfg.MODEL.MOTION_DECODER.NUM_DECODER_BLOCKS = args.num_layers
    if args.dropout is not None:
        cfg.MODEL.DROPOUT = args.dropout
        cfg.MODEL.CONTEXT_ENCODER.DROPOUT_OF_ATTN = args.dropout
        cfg.MODEL.MOTION_DECODER.DROPOUT_OF_ATTN = args.dropout

    cfg.tied_noise = args.tied_noise
    cfg.LOSS_NN_MODE = args.loss_nn_mode
    cfg.LOSS_REG_REDUCTION = args.loss_reg_reduction
    cfg.LOSS_REG_SQUARED = args.loss_reg_squared
    cfg.LOSS_VELOCITY = args.loss_velocity

    cfg.rotate = args.rotate
    cfg.rotate_aug = args.rotate_aug
    cfg.data_norm = args.data_norm

    if args.init_lr is not None:
        cfg.OPTIMIZATION.LR = args.init_lr
    if args.weight_decay is not None:
        cfg.OPTIMIZATION.WEIGHT_DECAY = args.weight_decay
    cfg.OPTIMIZATION.LOSS_WEIGHTS["cls"] = args.loss_cls_weight
    cfg.OPTIMIZATION.LOSS_WEIGHTS["div"] = args.diversity_weight
    cfg.OPTIMIZATION.DIVERSITY_MARGIN = args.diversity_margin

    if args.epochs is not None:
        cfg.OPTIMIZATION.NUM_EPOCHS = args.epochs
    if args.batch_size is not None:
        cfg.train_batch_size = args.batch_size
        cfg.test_batch_size = (
            args.eval_batch_size if args.eval_batch_size is not None else args.batch_size * 2
        )
    if args.eval_batch_size is not None:
        cfg.test_batch_size = args.eval_batch_size
    cfg.checkpt_freq = args.checkpt_freq
    cfg.max_num_ckpts = args.max_num_ckpts

    # ---- SDD knobs injected into cfg ----------------------------------------
    sdd_root = str(expand_sdd_root(args.sdd_root))
    cfg.MODEL.CONTEXT_ENCODER.SDD_ROOT = sdd_root
    cfg.data_dir = sdd_root
    cfg.data_root = sdd_root
    if is_kaggle() and args.sdd_root is None:
        print(f"[fm_sdd_agent] Kaggle detected → SDD root: {sdd_root}")
    cfg.MODEL.CONTEXT_ENCODER.HELD_OUT_SCENE = args.held_out_scene

    # ---- Agent-centric branch (Stage-3 parity) ------------------------------
    ctx = cfg.MODEL.CONTEXT_ENCODER
    mode = _resolve_global_video_mode(args, cfg)
    ctx.VIDEO_MODE = mode
    ctx.USE_VIDEO = mode != "off"
    ctx.USE_AGENT_VIDEO = True
    ctx.USE_TRI_MODAL_FUSION = True
    ctx.USE_CAUSAL_TEMPORAL_FUSION = True
    ctx.AGENT_ENCODER_TYPE = args.agent_encoder
    ctx.PAST_FRAMES = int(getattr(cfg, "past_frames", 8))

    crop_size = args.crop_size
    if crop_size is None:
        crop_size = int(ctx.AGENT_CROP_SIZE[0])
    ctx.AGENT_CROP_SIZE = [int(crop_size), int(crop_size)]
    args.crop_size = int(crop_size)

    crop_cache_dir = args.crop_cache_dir
    if crop_cache_dir is None:
        crop_cache_dir = ctx.get("AGENT_CROP_CACHE_ROOT", None)
    if crop_cache_dir is not None:
        crop_cache_dir = os.path.expanduser(str(crop_cache_dir))
        ctx.AGENT_CROP_CACHE_ROOT = crop_cache_dir
    args.crop_cache_dir = crop_cache_dir
    cfg.AGENT_CROP_CACHE_ROOT = crop_cache_dir
    if crop_cache_dir is not None:
        tag += "_cc"

    if args.video_features_root is not None:
        ctx.VIDEO_FEATURES_ROOT = str(args.video_features_root)
    cfg.video_features_root = str(getattr(ctx, "VIDEO_FEATURES_ROOT", args.video_features_root))

    tag += f"SDD_ho{args.held_out_scene}_agent_vm{mode}_C{args.crop_size}"
    tag += f"_BS{cfg.train_batch_size}_EP{cfg.OPTIMIZATION.NUM_EPOCHS}"
    tag = tag.replace("__", "_")

    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    logger = cfg.create_dirs(tag_suffix=tag)
    if args.fix_random_seed:
        set_random_seed(args.seed)

    tb_dir = os.path.abspath(os.path.join(cfg.log_dir, "../tb"))
    os.makedirs(tb_dir, exist_ok=True)
    tb_log = SummaryWriter(log_dir=tb_dir)

    back_up_code_git(cfg, logger=logger)
    log_config_to_file(cfg.yml_dict, logger=logger)
    return cfg, logger, tb_log, sdd_root


# ---------------------------------------------------------------------------
# DataLoaders / network
# ---------------------------------------------------------------------------
def build_data_loaders(cfg, args):
    ctx = cfg.MODEL.CONTEXT_ENCODER
    common = dict(
        cfg=cfg,
        sdd_root=args.sdd_root,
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
    test_dset = SDDAgentCentricDataset(training=False, split="test", **common)

    # Persist resolved norm bounds for eval/repro (strict loader expects them).
    bounds_path = maybe_persist_bounds_from_cfg(cfg, run_dir=cfg.cfg_dir)
    if bounds_path is not None:
        print(f"[fm_sdd_agent] norm bounds: {bounds_path}")

    loader_kwargs = dict(
        num_workers=args.num_workers,
        collate_fn=collate_sdd_agent,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    train_loader = DataLoader(
        train_dset,
        batch_size=cfg.train_batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_dset,
        batch_size=cfg.test_batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, test_loader


def build_network(cfg, logger):
    model = ETHMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg)
    denoiser = FlowMatcher(cfg, model, logger=logger)
    return denoiser


# ---------------------------------------------------------------------------
# Trainer sub-class: VRAM guards + AMP
# ---------------------------------------------------------------------------
class AgentTrainer(Trainer):
    """Add explicit AMP and eval-boundary memory cleanup to the base Trainer."""

    def __init__(self, *args, mixed_precision: str = "no", **kwargs):
        import trainer.denoising_model_trainers as tdt
        from accelerate import Accelerator as _Accelerator

        orig = tdt.Accelerator
        tdt.Accelerator = lambda *a, _mp=mixed_precision, **k: _Accelerator(
            *a, **{**k, "mixed_precision": _mp}
        )
        try:
            super().__init__(*args, **kwargs)
        finally:
            tdt.Accelerator = orig

    @staticmethod
    def _empty_cache():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test(self, mode="best", eval_on_train=False):
        self._empty_cache()
        try:
            super().test(mode=mode, eval_on_train=eval_on_train)
        finally:
            self._empty_cache()


def _ensure_eval_bounds(cfg: Config, ckpt: str | None) -> None:
    if all(hasattr(cfg, key) for key in _NORM_BOUND_KEYS):
        bounds_from_cfg(cfg, source="evaluation config")
        return
    run_dir = resolve_run_dir_from_checkpoint(ckpt) if ckpt else Path(cfg.cfg_dir)
    apply_bounds_to_cfg(cfg, load_norm_bounds_from_run(run_dir))


def _prepare_eval_checkpoint(cfg: Config, ckpt: str) -> Path:
    src = Path(ckpt).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"--ckpt does not exist: {src}")
    dst = Path(cfg.model_dir) / "checkpoint_best.pt"
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
    return dst


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    if not args.eval and args.held_out_scene is None:
        raise SystemExit(
            "--held_out_scene is required for training. "
            f"Choose one of: {SDD_SCENES}"
        )

    cfg, logger, tb_log, sdd_root = init_basics(args)
    train_loader, test_loader = build_data_loaders(cfg, args)
    denoiser = build_network(cfg, logger)

    provenance = build_provenance(args, cfg, data_dir=sdd_root)
    for path in write_provenance(cfg, provenance):
        logger.info("provenance written to %s", path)
    logger.info("provenance: %s", json.dumps(provenance, sort_keys=True))

    if args.ckpt is not None:
        copied = _prepare_eval_checkpoint(cfg, args.ckpt)
        logger.info("evaluation checkpoint: %s -> %s", args.ckpt, copied)
    if args.eval:
        _ensure_eval_bounds(cfg, args.ckpt)

    # AMP: default fp16 on CUDA, bf16 requested explicitly, no on CPU.
    if args.amp != "no" and cfg.device == "cpu":
        print("[fm_sdd_agent] --amp ignored (no CUDA detected).")
        amp = "no"
    else:
        amp = args.amp

    trainer = AgentTrainer(
        cfg,
        denoiser,
        train_loader,
        test_loader,
        tb_log=tb_log,
        logger=logger,
        gradient_accumulate_every=max(1, args.grad_accum_steps),
        ema_decay=0.995,
        ema_update_every=1,
        mixed_precision=amp,
    )
    if args.eval:
        trainer.test(mode="best", eval_on_train=args.eval_on_train)
    else:
        trainer.train()


if __name__ == "__main__":
    main()
