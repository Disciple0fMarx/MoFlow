"""Agent-centric ETH/UCY training entry point (LOSO).

Companion to ``fm_eth.py`` and ``fm_sdd_agent.py``: it drives the
**agent-centric** visual branch on the ETH/UCY benchmark while keeping the
proven ``ETHMotionTransformer`` + ``FlowMatcher`` + ``Trainer`` stack
(metrics, CFM loss, 10-step Euler evaluation and checkpoint layout).

Forced architecture
-------------------
* ``USE_AGENT_VIDEO = True``        — per-agent ``[B, A, P, 3, H, W]`` crops
  are encoded by ``AgentVideoEncoder``;
* ``USE_TRI_MODAL_FUSION = True``   — cascaded trajectory → agent-video →
  scene-video cross-attention in ``ETHEncoder``;
* ``USE_CAUSAL_TEMPORAL_FUSION = True`` — the per-agent
  ``CausalTemporalCrossAttention`` block (zero cross-agent mixing).

Global-video ablation
---------------------
``--global_video_mode`` controls the scene-level stream:

* ``off``  (default) — pure agent-centric conditioning.  Matches
  ``fm_sdd_agent.py``'s ``USE_VIDEO = False`` and needs no feature cache.
* ``static`` / ``full`` — enable the global stream (``USE_VIDEO = True``) and
  therefore the full tri-modal fusion.  These modes require the ResNet-18
  per-scene feature cache built by
  ``python -m video_encoder.scripts.build_ethucy_features``.

``--use_global_video`` is a shorthand for ``--global_video_mode full``.

Usage (remote lab machine)
--------------------------
    python fm_eth_agent.py --cfg cfg/eth_ucy/cor_fm.yml --subset eth
    python fm_eth_agent.py --cfg cfg/eth_ucy/cor_fm.yml --subset eth \\
        --global_video_mode full --video_features_root features/resnet18
    python fm_eth_agent.py --cfg cfg/eth_ucy/cor_fm.yml --subset eth \\
        --eval_only --ckpt results_eth_ucy/cor_fm/<run>/models/checkpoint_best.pt
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

from data.dataloader_eth_ucy import ETHDataset, seq_collate_eth
from fm_eth import apply_diversity_params, resolve_data_dir
from fm_sdd_agent import AgentTrainer
from models.backbone_eth_ucy import ETHMotionTransformer
from models.flow_matching import FlowMatcher
from utils.agent_crops import cache_manifest_digest
from utils.config import Config
from utils.norm_bounds import (
    apply_bounds_to_cfg,
    bounds_from_cfg,
    load_norm_bounds_from_run,
    resolve_run_dir_from_checkpoint,
)
from utils.utils import back_up_code_git, log_config_to_file, set_random_seed

SUBSETS = ("eth", "hotel", "univ", "zara1", "zara2")
VIDEO_MODES = ("off", "static", "full")
_NORM_BOUND_KEYS = ("past_traj_min", "past_traj_max", "fut_traj_min", "fut_traj_max")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Agent-centric (tri-modal) Flow Matching on ETH/UCY."
    )
    p.add_argument("--cfg", default="cfg/eth_ucy/cor_fm.yml", type=str)
    p.add_argument("--exp_name", "--exp", dest="exp_name", default="", type=str)

    # ---- Data / scene -------------------------------------------------------
    p.add_argument(
        "--subset",
        "--held_out_scene",
        dest="subset",
        required=True,
        choices=SUBSETS,
        help="Held-out (LOSO) scene; also the only scene used for evaluation.",
    )
    p.add_argument(
        "--data_dir",
        default=None,
        type=str,
        help="Strict TU-Clausthal root containing ETH/ and UCY/ (no .pkl).",
    )
    p.add_argument(
        "--data_root",
        default=None,
        type=str,
        help="Strict TU-Clausthal root; takes precedence over --data_dir.",
    )
    p.add_argument(
        "--video_dir",
        default=None,
        type=str,
        help="Optional directory containing <scene>.avi overrides.",
    )
    p.add_argument(
        "--homography_dir",
        default=None,
        type=str,
        help="Optional directory containing <scene>_H.txt overrides.",
    )
    p.add_argument("--data_source", default="original", type=str)
    p.add_argument(
        "--data_norm",
        default="min_max",
        choices=["min_max", "original", "sqrt"],
        help="Trajectory normalization.",
    )
    p.add_argument("--rotate", action="store_true")
    p.add_argument("--rotate_time_frame", default=0, type=int)
    p.add_argument("--rotate_aug", action="store_true")

    # ---- Agent-centric branch ----------------------------------------------
    p.add_argument(
        "--global_video_mode",
        default=None,
        choices=VIDEO_MODES,
        help="off = pure agent-centric (default); static/full = enable the "
        "global scene stream and full tri-modal fusion.",
    )
    p.add_argument(
        "--use_global_video",
        action="store_true",
        help="Shorthand for --global_video_mode full (ignored if "
        "--global_video_mode is given explicitly).",
    )
    p.add_argument(
        "--video_features_root",
        default=None,
        type=str,
        help="ResNet-18 per-scene feature cache for static/full modes.",
    )
    p.add_argument(
        "--crop_size",
        default=None,
        type=int,
        help="Agent-crop side in px; defaults to config AGENT_CROP_SIZE (96).",
    )
    p.add_argument(
        "--crop_cache_dir",
        default=None,
        type=str,
        help="Persistent per-scene agent-crop memmap cache "
        "(build with video_encoder.scripts.build_ethucy_crop_cache).",
    )
    p.add_argument(
        "--agent_encoder",
        default="resnet18",
        choices=["resnet18", "compact"],
        help="Agent-crop backbone.",
    )

    # ---- Diversity (SDD parity) --------------------------------------------
    p.add_argument(
        "--diversity-weight",
        dest="diversity_weight",
        default=0.1,
        type=float,
        help="Override OPTIMIZATION.LOSS_WEIGHTS['div'] (default: 0.1).",
    )
    p.add_argument(
        "--diversity-margin",
        dest="diversity_margin",
        default=0.25,
        type=float,
        help="Override OPTIMIZATION.DIVERSITY_MARGIN (default: 0.25).",
    )

    # ---- Validation split (opt-in temporal embargo) ------------------------
    p.add_argument(
        "--val_embargo_frames",
        "--val_temporal_embargo",
        dest="val_embargo_frames",
        default=None,
        type=int,
        help="Override VAL_TEMPORAL_EMBARGO_FRAMES: drop train windows within "
        "±N raw frames of any val window of the same scene/pedestrian "
        "(0 = legacy overlap-preserving split).",
    )
    p.add_argument(
        "--val_embargo_scope",
        default=None,
        choices=["ped", "scene"],
        help="Override VAL_EMBARGO_SCOPE ('ped' or 'scene').",
    )
    p.add_argument(
        "--val_split_mode",
        default=None,
        choices=["random", "block"],
        help="Override VAL_SPLIT_MODE ('random' = legacy val indices + embargo, "
        "'block' = contiguous per-scene held-out frame blocks + embargo).",
    )
    p.add_argument(
        "--val_block_index",
        default=None,
        type=int,
        help="Override VAL_BLOCK_INDEX (contiguous chunk index for 'block' mode).",
    )

    # ---- Training / optimization -------------------------------------------
    p.add_argument("--epochs", default=None, type=int)
    p.add_argument("--batch_size", default=None, type=int)
    p.add_argument("--eval_batch_size", default=None, type=int)
    p.add_argument("--n_train", default=None, type=int)
    p.add_argument("--n_test", default=None, type=int)
    p.add_argument("--checkpt_freq", default=5, type=int)
    p.add_argument("--max_num_ckpts", default=5, type=int)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--no_fix_random_seed", action="store_true")
    p.add_argument("--init_lr", default=None, type=float)
    p.add_argument("--weight_decay", default=None, type=float)
    p.add_argument("--loss_cls_weight", default=1.0, type=float)

    # ---- Flow matching / architecture --------------------------------------
    p.add_argument("--sampling_steps", default=10, type=int)
    p.add_argument(
        "--t_schedule", default="logit_normal", choices=["uniform", "logit_normal"]
    )
    p.add_argument("--logit_norm_mean", default=-0.5, type=float)
    p.add_argument("--logit_norm_std", default=1.5, type=float)
    p.add_argument(
        "--fm_wrapper", default="direct", choices=["direct", "velocity", "precond"]
    )
    p.add_argument("--fm_rew_sqrt", action="store_true")
    p.add_argument("--fm_in_scaling", action="store_true")
    p.add_argument("--sigma_data", default=0.13, type=float)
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

    # ---- VRAM / throughput --------------------------------------------------
    p.add_argument("--grad_accum_steps", default=1, type=int)
    p.add_argument("--amp", default="fp16", choices=["no", "fp16", "bf16"])
    p.add_argument("--num_workers", default=2, type=int)
    p.add_argument("--prefetch_factor", default=2, type=int)

    # ---- Evaluation ---------------------------------------------------------
    p.add_argument("--eval_only", "--eval", dest="eval_only", action="store_true")
    p.add_argument("--eval_on_train", action="store_true")
    p.add_argument(
        "--ignore-crop-video-mtime",
        dest="ignore_crop_video_mtime",
        action="store_true",
        help=(
            "Eval-only opt-in: bypass ETH/UCY agent-crop video mtime and "
            "code-hash checks (size/homography/integrity remain strict)."
        ),
    )
    p.add_argument(
        "--ckpt",
        default=None,
        type=str,
        help="Checkpoint to evaluate with --eval_only; copied into the run's "
        "models/checkpoint_best.pt slot.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def _resolve_global_video_mode(args: argparse.Namespace, cfg: Config) -> str:
    """Resolve the global-video ablation arm (default: off)."""
    if args.global_video_mode is not None:
        return str(args.global_video_mode)
    if getattr(args, "use_global_video", False):
        return "full"
    return "full" if bool(cfg.get("USE_GLOBAL_VIDEO", False)) else "off"


def build_cfg(args: argparse.Namespace) -> tuple[Config, str]:
    """Apply CLI overrides and force the agent-centric branch.

    Returns ``(cfg, tag)`` without creating any directories, so it is safe to
    call from unit tests.
    """
    cfg = Config(args.cfg, args.exp_name)
    tag = "_"

    # ---- Flow matching ------------------------------------------------------
    cfg.denoising_method = "fm"
    cfg.sampling_steps = args.sampling_steps
    cfg.t_schedule = args.t_schedule
    cfg.fm_wrapper = args.fm_wrapper
    cfg.fm_rew_sqrt = args.fm_rew_sqrt
    cfg.fm_in_scaling = args.fm_in_scaling
    cfg.sigma_data = args.sigma_data
    if args.t_schedule == "logit_normal":
        cfg.logit_norm_mean = args.logit_norm_mean
        cfg.logit_norm_std = args.logit_norm_std
    cfg.perturb_ctx = args.perturb_ctx
    cfg.drop_method = args.drop_method
    cfg.drop_logi_k = args.drop_logi_k
    cfg.drop_logi_m = args.drop_logi_m

    # ---- Architecture -------------------------------------------------------
    cfg.MODEL.USE_PRE_NORM = args.use_pre_norm
    if args.num_layers is not None:
        cfg.MODEL.NUM_LAYERS = args.num_layers
        cfg.MODEL.CONTEXT_ENCODER.NUM_ATTN_LAYERS = args.num_layers
        cfg.MODEL.MOTION_DECODER.NUM_DECODER_BLOCKS = args.num_layers
        tag += f"_L{args.num_layers}"
    if args.dropout is not None:
        cfg.MODEL.DROPOUT = args.dropout
        cfg.MODEL.CONTEXT_ENCODER.DROPOUT_OF_ATTN = args.dropout
        cfg.MODEL.MOTION_DECODER.DROPOUT_OF_ATTN = args.dropout
        tag += f"_DO{args.dropout}"
    cfg.tied_noise = args.tied_noise
    cfg.LOSS_NN_MODE = args.loss_nn_mode
    cfg.LOSS_REG_REDUCTION = args.loss_reg_reduction
    cfg.LOSS_REG_SQUARED = args.loss_reg_squared
    cfg.LOSS_VELOCITY = args.loss_velocity

    # ---- Data ---------------------------------------------------------------
    if args.data_norm not in ("min_max", "original", "sqrt"):
        raise ValueError(f"Unsupported --data_norm={args.data_norm!r}")
    cfg.subset = args.subset
    cfg.data_source = args.data_source
    cfg.data_norm = args.data_norm
    cfg.rotate = bool(args.rotate)
    if cfg.rotate:
        cfg.rotate_time_frame = args.rotate_time_frame
        cfg.rotate_aug = bool(args.rotate_aug)
        tag += f"_rot_{args.rotate_time_frame}"
        if args.rotate_aug:
            tag += "_aug"

    # ---- Agent-centric branch (forced) -------------------------------------
    ctx = cfg.MODEL.CONTEXT_ENCODER
    mode = _resolve_global_video_mode(args, cfg)
    ctx.USE_VIDEO = mode != "off"
    ctx.VIDEO_MODE = mode
    ctx.USE_AGENT_VIDEO = True
    ctx.USE_TRI_MODAL_FUSION = True
    ctx.USE_CAUSAL_TEMPORAL_FUSION = True
    ctx.AGENT_ENCODER_TYPE = args.agent_encoder
    ctx.HELD_OUT_SCENE = args.subset
    ctx.PAST_FRAMES = int(cfg.past_frames)

    crop_size = args.crop_size
    if crop_size is None:
        crop_size = int(ctx.AGENT_CROP_SIZE[0])
    if crop_size <= 0:
        raise ValueError(f"--crop_size must be positive, got {crop_size}")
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
        ctx.VIDEO_FEATURES_ROOT = args.video_features_root

    cfg.VIDEO_MODE = mode
    cfg.USE_GLOBAL_VIDEO = mode != "off"
    cfg.GLOBAL_VIDEO_MODE = mode
    cfg.VIDEO_DIR = args.video_dir
    cfg.HOMOGRAPHY_DIR = args.homography_dir
    cfg.AGENT_ENCODER = args.agent_encoder
    cfg.HELD_OUT_SCENE = args.subset
    cfg.SEED = int(args.seed)
    cfg.DATA_DIR = args.data_dir or args.data_root

    if args.n_train is not None:
        tag += f"_ntrain{args.n_train}"
    if args.n_test is not None:
        tag += f"_ntest{args.n_test}"

    # ---- Optimization -------------------------------------------------------
    if args.init_lr is not None:
        cfg.OPTIMIZATION.LR = args.init_lr
    if args.weight_decay is not None:
        cfg.OPTIMIZATION.WEIGHT_DECAY = args.weight_decay
    cfg.OPTIMIZATION.LOSS_WEIGHTS["cls"] = args.loss_cls_weight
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
    if args.max_num_ckpts is not None:
        cfg.max_num_ckpts = args.max_num_ckpts

    cfg, tag = apply_diversity_params(args, cfg, tag)
    cfg.DIVERSITY_WEIGHT = float(cfg.OPTIMIZATION.LOSS_WEIGHTS.get("div", 0.0))
    cfg.DIVERSITY_MARGIN = float(cfg.OPTIMIZATION.get("DIVERSITY_MARGIN", 0.0))

    # ---- Validation split --------------------------------------------------
    if args.val_embargo_frames is not None:
        cfg.VAL_TEMPORAL_EMBARGO_FRAMES = int(args.val_embargo_frames)
    elif cfg.get("VAL_TEMPORAL_EMBARGO_FRAMES", None) is None:
        cfg.VAL_TEMPORAL_EMBARGO_FRAMES = 0
    if cfg.VAL_TEMPORAL_EMBARGO_FRAMES < 0:
        raise ValueError(
            f"VAL_TEMPORAL_EMBARGO_FRAMES must be >= 0, got "
            f"{cfg.VAL_TEMPORAL_EMBARGO_FRAMES}"
        )
    if cfg.get("VAL_SPLIT_MODE", None) is None:
        cfg.VAL_SPLIT_MODE = "random"
    if args.val_split_mode is not None:
        cfg.VAL_SPLIT_MODE = str(args.val_split_mode)
    if cfg.VAL_SPLIT_MODE not in ("random", "block"):
        raise ValueError(f"Unknown VAL_SPLIT_MODE={cfg.VAL_SPLIT_MODE!r}")
    if cfg.get("VAL_BLOCK_INDEX", None) is None:
        cfg.VAL_BLOCK_INDEX = 5
    if args.val_block_index is not None:
        cfg.VAL_BLOCK_INDEX = int(args.val_block_index)
    if cfg.get("VAL_EMBARGO_SCOPE", None) is None:
        cfg.VAL_EMBARGO_SCOPE = "ped" if cfg.VAL_SPLIT_MODE == "random" else "scene"
    if args.val_embargo_scope is not None:
        cfg.VAL_EMBARGO_SCOPE = str(args.val_embargo_scope)
    if cfg.VAL_EMBARGO_SCOPE not in ("ped", "scene"):
        raise ValueError(f"Unknown VAL_EMBARGO_SCOPE={cfg.VAL_EMBARGO_SCOPE!r}")
    if int(cfg.VAL_TEMPORAL_EMBARGO_FRAMES) > 0:
        tag += (
            f"_emb{int(cfg.VAL_TEMPORAL_EMBARGO_FRAMES)}"
            f"{cfg.VAL_EMBARGO_SCOPE[0]}_{cfg.VAL_SPLIT_MODE}"
        )
        if cfg.VAL_SPLIT_MODE == "block":
            tag += f"b{int(cfg.VAL_BLOCK_INDEX)}"

    tag += f"_ETH_ho{args.subset}_agent_vm{mode}_C{args.crop_size}"
    tag += f"_BS{cfg.train_batch_size}_EP{cfg.OPTIMIZATION.NUM_EPOCHS}"
    tag = tag.replace("__", "_")

    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg, tag


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def _git_commit() -> str:
    try:
        import git

        return git.Repo(search_parent_directories=True).head.object.hexsha
    except Exception:
        return "unknown"


def build_provenance(
    args: argparse.Namespace, cfg: Config, data_dir: str | None = None
) -> dict:
    """Collect the run metadata stored next to checkpoints/metrics."""
    ctx = cfg.MODEL.CONTEXT_ENCODER
    return {
        "git_commit": _git_commit(),
        "cfg": str(args.cfg),
        "held_out_scene": str(args.subset),
        "crop_size": [int(v) for v in ctx.AGENT_CROP_SIZE],
        "global_video_mode": str(ctx.VIDEO_MODE),
        "use_global_video": bool(ctx.USE_VIDEO),
        "use_agent_video": bool(ctx.USE_AGENT_VIDEO),
        "use_tri_modal_fusion": bool(ctx.USE_TRI_MODAL_FUSION),
        "use_causal_temporal_fusion": bool(ctx.USE_CAUSAL_TEMPORAL_FUSION),
        "use_video_gating": bool(ctx.get("USE_VIDEO_GATING", False)),
        "val_fraction": float(cfg.get("VAL_FRACTION", 0.1)),
        "val_seed": int(cfg.get("VAL_SEED", 0)),
        "val_embargo_frames": int(cfg.get("VAL_TEMPORAL_EMBARGO_FRAMES", 0)),
        "val_embargo_scope": str(cfg.get("VAL_EMBARGO_SCOPE", "ped")),
        "val_split_mode": str(cfg.get("VAL_SPLIT_MODE", "random")),
        "val_block_index": int(cfg.get("VAL_BLOCK_INDEX", 5)),
        "agent_encoder": str(ctx.AGENT_ENCODER_TYPE),
        "diversity_weight": float(cfg.OPTIMIZATION.LOSS_WEIGHTS.get("div", 0.0)),
        "diversity_margin": float(cfg.OPTIMIZATION.get("DIVERSITY_MARGIN", 0.0)),
        "seed": int(args.seed),
        "epochs": int(cfg.OPTIMIZATION.NUM_EPOCHS),
        "batch_size": int(cfg.train_batch_size),
        "eval_batch_size": int(cfg.test_batch_size),
        "data_dir": str(data_dir) if data_dir else None,
        "video_dir": str(args.video_dir) if args.video_dir else None,
        "homography_dir": str(args.homography_dir) if args.homography_dir else None,
        "video_features_root": str(ctx.get("VIDEO_FEATURES_ROOT", "features/resnet18")),
        "crop_cache_dir": str(args.crop_cache_dir) if args.crop_cache_dir else None,
        "crop_cache_manifest_sha256": (
            cache_manifest_digest(args.crop_cache_dir) if args.crop_cache_dir else None
        ),
    }


def write_provenance(cfg: Config, provenance: dict) -> list[Path]:
    """Write ``provenance.json`` in the run dir and beside the checkpoints."""
    blob = json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    written: list[Path] = []
    for directory in (cfg.cfg_dir, cfg.model_dir):
        path = Path(directory) / "provenance.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(blob, encoding="utf-8")
        written.append(path)
    return written


def init_basics(
    args: argparse.Namespace, data_dir: str | None = None
) -> tuple[Config, object, SummaryWriter]:
    cfg, tag = build_cfg(args)
    logger = cfg.create_dirs(tag_suffix=tag)
    if not args.no_fix_random_seed:
        set_random_seed(args.seed)

    tb_dir = os.path.abspath(os.path.join(cfg.log_dir, "../tb"))
    os.makedirs(tb_dir, exist_ok=True)
    tb_log = SummaryWriter(log_dir=tb_dir)

    back_up_code_git(cfg, logger=logger)
    log_config_to_file(cfg.yml_dict, logger=logger)

    provenance = build_provenance(args, cfg, data_dir=data_dir)
    for path in write_provenance(cfg, provenance):
        logger.info("provenance written to %s", path)
    logger.info("provenance: %s", json.dumps(provenance, sort_keys=True))
    tb_log.add_text("provenance", json.dumps(provenance, indent=2, sort_keys=True))
    return cfg, logger, tb_log


# ---------------------------------------------------------------------------
# DataLoaders / network
# ---------------------------------------------------------------------------
def build_data_loaders(cfg: Config, args: argparse.Namespace, data_dir: str):
    common = dict(
        cfg=cfg,
        data_dir=data_dir,
        subset=args.subset,
        rotate_time_frame=args.rotate_time_frame,
        type=args.data_source,
        video_mode=cfg.MODEL.CONTEXT_ENCODER.VIDEO_MODE,
        video_dir=args.video_dir,
        homography_dir=args.homography_dir,
        crop_cache_dir=getattr(args, "crop_cache_dir", None),
        check_video_mtime=not getattr(args, "ignore_crop_video_mtime", False),
        check_crop_code=not getattr(args, "ignore_crop_video_mtime", False),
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


def build_network(cfg: Config, logger):
    model = ETHMotionTransformer(model_config=cfg.MODEL, logger=logger, config=cfg)
    return FlowMatcher(cfg, model, logger=logger)


def _ensure_eval_bounds(cfg: Config, ckpt: str | None) -> None:
    """Load normalization bounds for ``--eval_only`` (never default to [-1,1])."""
    if all(hasattr(cfg, key) for key in _NORM_BOUND_KEYS):
        bounds_from_cfg(cfg, source="evaluation config")  # validate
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
    data_dir = resolve_data_dir(args)
    cfg, logger, tb_log = init_basics(args, data_dir=data_dir)

    if args.eval_only:
        _ensure_eval_bounds(cfg, args.ckpt)
        if args.ckpt:
            _prepare_eval_checkpoint(cfg, args.ckpt)

    train_loader, test_loader = build_data_loaders(cfg, args, data_dir)
    denoiser = build_network(cfg, logger)

    # AMP: default fp16 on CUDA, bf16 requested explicitly, no on CPU.
    if args.amp != "no" and cfg.device == "cpu":
        print("[fm_eth_agent] --amp ignored (no CUDA detected).")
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
    if args.eval_only:
        trainer.test(mode="best", eval_on_train=args.eval_on_train)
    else:
        trainer.train()


if __name__ == "__main__":
    main()
