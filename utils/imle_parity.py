"""Shared Stage-3 parity/teacher helpers for IMLE distillation entrypoints.

This module is intentionally free of dataset imports so it can be used by both
``imle_eth_agent.py`` and ``imle_sdd_agent.py`` (and by offline smoke tests).

The five locked modes map to the exact Stage-3 ``ETHMotionTransformer``
context-encoder flags, so the teacher checkpoint and the student's copied
``context_encoder`` / ``motion_decoder`` sub-dicts are shape-identical.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from utils.norm_bounds import (
    load_norm_bounds_from_run,
    resolve_run_dir_from_checkpoint,
    save_norm_bounds,
)
from utils.imle_rollout_cache import (
    TeacherRolloutCache,
    rollout_cache_fingerprint,
)

IMLE_MODES: Tuple[str, ...] = ("off", "static", "full", "arm_a", "arm_b")
_NORM_BOUND_KEYS = ("past_traj_min", "past_traj_max", "fut_traj_min", "fut_traj_max")

#: Mode -> context-encoder flags. ``arm_a`` == ``agent_off`` (410 keys),
#: ``arm_b`` == ``trimodal_full`` (414 keys). ``off``/``static``/``full`` are
#: the global-only legacy modes (no agent-video branch).
MODE_FLAGS: Dict[str, Dict[str, Any]] = {
    "off": {
        "USE_VIDEO": False,
        "VIDEO_MODE": "off",
        "USE_AGENT_VIDEO": False,
        "USE_TRI_MODAL_FUSION": False,
        "USE_CAUSAL_TEMPORAL_FUSION": False,
        "USE_VIDEO_GATING": False,
    },
    "static": {
        "USE_VIDEO": True,
        "VIDEO_MODE": "static",
        "USE_AGENT_VIDEO": False,
        "USE_TRI_MODAL_FUSION": False,
        "USE_CAUSAL_TEMPORAL_FUSION": False,
        "USE_VIDEO_GATING": False,
    },
    "full": {
        "USE_VIDEO": True,
        "VIDEO_MODE": "full",
        "USE_AGENT_VIDEO": False,
        "USE_TRI_MODAL_FUSION": False,
        "USE_CAUSAL_TEMPORAL_FUSION": False,
        "USE_VIDEO_GATING": False,
    },
    "arm_a": {
        "USE_VIDEO": False,
        "VIDEO_MODE": "off",
        "USE_AGENT_VIDEO": True,
        "USE_TRI_MODAL_FUSION": True,
        "USE_CAUSAL_TEMPORAL_FUSION": True,
        "USE_VIDEO_GATING": True,
    },
    "arm_b": {
        "USE_VIDEO": True,
        "VIDEO_MODE": "full",
        "USE_AGENT_VIDEO": True,
        "USE_TRI_MODAL_FUSION": True,
        "USE_CAUSAL_TEMPORAL_FUSION": True,
        "USE_VIDEO_GATING": True,
    },
}


def infer_mode(cfg: Any) -> str:
    """Infer the locked mode name from an existing config (legacy fallback)."""
    ctx = cfg.MODEL.CONTEXT_ENCODER
    if bool(ctx.get("USE_AGENT_VIDEO", False)):
        return "arm_b" if bool(ctx.get("USE_VIDEO", False)) else "arm_a"
    mode = str(ctx.get("VIDEO_MODE", "off") or "off")
    if mode in IMLE_MODES:
        return mode
    return "full" if bool(ctx.get("USE_VIDEO", False)) else "off"


def apply_imle_mode(cfg: Any, mode: str, *, agents: int = 1) -> str:
    """Force Stage-3 context-encoder flags for ``mode`` and ``AGENTS=1``.

    Returns the resolved mode string. Never creates directories.
    """
    if mode not in MODE_FLAGS:
        raise ValueError(f"Unknown IMLE mode {mode!r}; expected one of {IMLE_MODES}")
    ctx = cfg.MODEL.CONTEXT_ENCODER
    for key, value in MODE_FLAGS[mode].items():
        setattr(ctx, key, value)
    ctx.AGENTS = int(agents)
    ctx.PAST_FRAMES = int(getattr(cfg, "past_frames", 8))
    cfg.agents = int(agents)
    cfg.VIDEO_MODE = str(ctx.VIDEO_MODE)
    cfg.USE_GLOBAL_VIDEO = bool(ctx.USE_VIDEO)
    cfg.GLOBAL_VIDEO_MODE = str(ctx.VIDEO_MODE)
    return mode


def resolve_mode(args: Any, cfg: Any) -> str:
    """Resolve ``--mode`` (or legacy ``--global_video_mode``) to a locked mode."""
    mode = getattr(args, "mode", None)
    if mode is not None:
        return apply_imle_mode(cfg, str(mode))
    gvm = getattr(args, "global_video_mode", None)
    if gvm is not None:
        if gvm == "arm_a":
            return apply_imle_mode(cfg, "arm_a")
        if gvm == "arm_b":
            return apply_imle_mode(cfg, "arm_b")
        if gvm in ("off", "static", "full"):
            return apply_imle_mode(cfg, gvm)
        raise ValueError(f"Unknown --global_video_mode={gvm!r}")
    return apply_imle_mode(cfg, infer_mode(cfg))


def git_commit() -> str:
    try:
        import git

        return git.Repo(search_parent_directories=True).head.object.hexsha
    except Exception:
        return "unknown"


def load_teacher_checkpoint(teacher_ckpt: str | Path) -> Tuple[Dict[str, torch.Tensor], Path]:
    """Strictly load a teacher checkpoint state dict (``weights_only=False``)."""
    path = Path(teacher_ckpt).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"--teacher_ckpt does not exist: {path}")
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"Teacher checkpoint {path} has no 'model' entry")
    raw_sd = ckpt["model"]
    if not isinstance(raw_sd, dict):
        raise ValueError(f"Teacher checkpoint {path} 'model' is not a state dict")
    # Checkpoints may store either bare ETHMotionTransformer keys or FlowMatcher
    # keys prefixed with ``model.`` (or DDP ``module.``); normalize to bare keys
    # so exact architecture verification works uniformly.
    sd: Dict[str, torch.Tensor] = {}
    for key, val in raw_sd.items():
        bare = key
        for prefix in ("module.", "model."):
            if bare.startswith(prefix):
                bare = bare[len(prefix) :]
        sd[bare] = val
    return sd, path


def load_teacher_provenance(
    teacher_ckpt: str | Path, teacher_provenance: str | Path | None = None
) -> Optional[Dict[str, Any]]:
    """Read teacher ``provenance.json`` from explicit path or teacher run dir."""
    if teacher_provenance is not None:
        path = Path(teacher_provenance).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"--teacher_provenance does not exist: {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    run_dir = resolve_run_dir_from_checkpoint(teacher_ckpt)
    for candidate in (run_dir / "provenance.json", run_dir.parent / "provenance.json"):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return None


def validate_teacher_provenance(
    prov: Optional[Dict[str, Any]], mode: str, held_out_scene: str | None = None
) -> List[str]:
    """Check teacher provenance against the requested student ``mode`` / scene."""
    if prov is None:
        return []
    flags = MODE_FLAGS[mode]
    checks = {
        "use_agent_video": "USE_AGENT_VIDEO",
        "use_global_video": "USE_VIDEO",
        "use_video_gating": "USE_VIDEO_GATING",
        "use_tri_modal_fusion": "USE_TRI_MODAL_FUSION",
    }
    errors: List[str] = []
    for prov_key, flag_key in checks.items():
        if prov_key in prov and prov[prov_key] is not None:
            expected = bool(flags[flag_key])
            got = bool(prov[prov_key])
            if got != expected:
                errors.append(
                    f"teacher provenance {prov_key}={got} is incompatible with "
                    f"mode={mode!r} (expected {expected})"
                )
    gvm = prov.get("global_video_mode")
    if gvm is not None and str(gvm) != str(flags["VIDEO_MODE"]):
        errors.append(
            f"teacher provenance global_video_mode={gvm!r} is incompatible with "
            f"mode={mode!r} (expected {flags['VIDEO_MODE']!r})"
        )
    teacher_scene = prov.get("held_out_scene")
    if (
        held_out_scene
        and teacher_scene
        and str(teacher_scene) != str(held_out_scene)
    ):
        errors.append(
            f"teacher provenance held_out_scene={teacher_scene!r} does not match "
            f"requested scene={held_out_scene!r}"
        )
    return errors


def copy_teacher_weights_to_imle(
    model: torch.nn.Module,
    teacher_sd: Dict[str, torch.Tensor],
    logger: Any = None,
) -> Dict[str, int]:
    """Warm-start student ``context_encoder`` + ``motion_decoder`` from teacher.

    Explicitly skips ``adaLN`` keys, strips the ``model.`` prefix, and reports
    exact loaded / skipped / missing / mismatched / unexpected counts. Shared
    keys with mismatched shapes raise (never silently skip a real mismatch).
    """
    student_sd = model.state_dict()
    # MoFlow paper: the IMLE student shares the teacher's context encoder and
    # motion decoder, but omits all flow-time positional encoding / adaLN layers.
    has_time_mlp = any(k.startswith("time_mlp.") for k in student_sd)
    student_adaLN_keys = sum("adaLN" in k for k in student_sd)
    decoder_use_adaln = bool(getattr(model.motion_decoder, "use_adaln", False))
    if has_time_mlp or student_adaLN_keys or decoder_use_adaln:
        raise ValueError(
            "[imle student] flow-time conditioning must be omitted: "
            f"time_mlp={has_time_mlp}, adaLN_keys={student_adaLN_keys}, "
            f"motion_decoder.use_adaln={decoder_use_adaln}"
        )
    bare_teacher = {
        (k[len("model.") :] if k.startswith("model.") else k): v
        for k, v in teacher_sd.items()
    }
    copied_prefixes = ("context_encoder.", "motion_decoder.")
    loaded: List[str] = []
    skipped: List[str] = []
    missing: List[str] = []
    mismatched: List[str] = []
    for bare, val in bare_teacher.items():
        if not bare.startswith(copied_prefixes):
            continue
        if "adaLN" in bare:
            skipped.append(bare)
            continue
        if bare not in student_sd:
            missing.append(bare)
            continue
        if tuple(student_sd[bare].shape) != tuple(val.shape):
            mismatched.append(
                f"{bare}: student {tuple(student_sd[bare].shape)} != "
                f"teacher {tuple(val.shape)}"
            )
            continue
        student_sd[bare].copy_(val)
        loaded.append(bare)
    student_only = [
        k
        for k in student_sd
        if k.startswith(copied_prefixes)
        and "adaLN" not in k
        and k not in bare_teacher
    ]
    stats = {
        "loaded": len(loaded),
        "skipped_adaLN": len(skipped),
        "missing_in_student": len(missing),
        "shape_mismatches": len(mismatched),
        "unexpected_teacher_only": len(missing) + len(skipped),
        "student_only_in_copied_subset": len(student_only),
        "student_state_dict_keys": len(student_sd),
        "student_has_time_mlp": has_time_mlp,
        "student_adaLN_keys": student_adaLN_keys,
        "student_decoder_use_adaln": decoder_use_adaln,
        "omitted_time_conditioning": True,
    }
    msg = "[imle teacher warm-start] " + json.dumps(stats, sort_keys=True)
    if missing or mismatched:
        raise ValueError(
            msg
            + " problems: "
            + "; ".join((missing + mismatched)[:10])
        )
    if logger is not None:
        logger.info(msg)
    else:
        print(msg)
    return stats


def build_distillation_teacher(
    cfg: Any,
    mode: str,
    teacher_sd: Dict[str, torch.Tensor],
    logger: Any,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Instantiate the exact Stage-3 teacher architecture and load ``teacher_sd``.

    Uses the student's ``cfg`` with ``mode`` forced, so architecture dims and
    gating/fusion flags cannot drift from the verified Stage-3 contract.
    """
    from models.backbone_eth_ucy import ETHMotionTransformer
    from models.flow_matching import FlowMatcher

    teacher_cfg = copy.deepcopy(cfg)
    apply_imle_mode(teacher_cfg, mode)
    teacher_cfg.objective = "pred_data"
    teacher_cfg.denoising_method = "fm"
    teacher_cfg.tied_noise = False
    teacher_cfg.sampling_steps = int(getattr(cfg, "teacher_sampling_steps", 10))
    teacher_cfg.num_to_gen = int(getattr(cfg, "denoising_head_preds", 20))
    teacher_cfg.LOSS_VELOCITY = False
    # FlowMatcher sampling reads these keys directly (never defaulted on Config).
    for key, value in (
        ("fm_wrapper", "direct"),
        ("fm_in_scaling", False),
        ("fm_rew_sqrt", False),
        ("sigma_data", 0.13),
        ("t_schedule", "logit_normal"),
        ("drop_method", "None"),
        ("LOSS_VELOCITY", False),
    ):
        if not hasattr(teacher_cfg, key):
            setattr(teacher_cfg, key, value)

    model = ETHMotionTransformer(
        model_config=teacher_cfg.MODEL, logger=logger, config=teacher_cfg
    )
    model_sd = model.state_dict()
    missing = [k for k in model_sd if k not in teacher_sd]
    extra = [k for k in teacher_sd if k not in model_sd]
    bad_shapes = [
        f"{k}: {tuple(model_sd[k].shape)} != {tuple(teacher_sd[k].shape)}"
        for k in model_sd
        if k in teacher_sd and tuple(model_sd[k].shape) != tuple(teacher_sd[k].shape)
    ]
    if missing or extra or bad_shapes:
        raise ValueError(
            f"Teacher architecture mismatch for mode={mode!r}: "
            f"missing={len(missing)}, extra={len(extra)}, shape_mismatches={len(bad_shapes)}; "
            f"first problems: {(missing[:3] + extra[:3] + bad_shapes[:3])}"
        )
    model.load_state_dict(teacher_sd, strict=True)
    model.to(cfg.device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    teacher = FlowMatcher(teacher_cfg, model, logger=logger)
    teacher.to(cfg.device)
    teacher.eval()
    info = {
        "mode": mode,
        "state_dict_keys": len(teacher_sd),
        "state_dict_numel": sum(int(v.numel()) for v in teacher_sd.values()),
        "sampling_steps": int(teacher_cfg.sampling_steps),
    }
    if logger is not None:
        logger.info("[imle teacher] loaded exact Stage-3 teacher: %s", json.dumps(info, sort_keys=True))
    return teacher, info


def resolve_and_copy_norm_bounds(
    cfg: Any, teacher_ckpt: str | Path | None, logger: Any = None
) -> Optional[Path]:
    """Copy/validate teacher ``norm_bounds.json`` into the student run dir.

    Teacher bounds are authoritative when present: the student dataset's
    computed training bounds must match them exactly (strict, no [-1, 1]).
    Returns the student ``norm_bounds.json`` path if any bounds exist.
    """
    student_dir = getattr(cfg, "cfg_dir", None)
    teacher_dir = resolve_run_dir_from_checkpoint(teacher_ckpt) if teacher_ckpt else None
    teacher_bounds = None
    if teacher_dir is not None:
        try:
            teacher_bounds = load_norm_bounds_from_run(teacher_dir)
        except Exception:
            teacher_bounds = None

    student_bounds = None
    if student_dir is not None:
        try:
            student_bounds = load_norm_bounds_from_run(student_dir)
        except Exception:
            student_bounds = None

    if teacher_bounds is not None and student_bounds is not None:
        a, b = teacher_bounds.as_dict(), student_bounds.as_dict()
        if any(abs(a[k] - b[k]) > 1e-5 for k in _NORM_BOUND_KEYS):
            raise ValueError(
                f"Student/teacher norm bounds disagree: student={b}, teacher={a}"
            )
        return save_norm_bounds(student_dir, teacher_bounds)

    if teacher_bounds is not None and student_dir is not None:
        # Student dataset computed bounds only for its train split (e.g. legacy
        # config without bounds); copy the authoritative teacher bounds.
        return save_norm_bounds(student_dir, teacher_bounds)

    if student_bounds is not None and student_dir is not None:
        return save_norm_bounds(student_dir, student_bounds)
    return None


def build_imle_provenance(
    args: Any,
    cfg: Any,
    mode: str,
    teacher_info: Optional[Dict[str, Any]] = None,
    data_dir: str | None = None,
) -> Dict[str, Any]:
    """Collect the run metadata written next to IMLE checkpoints/metrics."""
    ctx = cfg.MODEL.CONTEXT_ENCODER
    prov: Dict[str, Any] = {
        "pipeline": "imle_canary_v2",
        "git_commit": git_commit(),
        "cfg": str(args.cfg),
        "mode": mode,
        "held_out_scene": str(
            getattr(args, "subset", None) or getattr(args, "held_out_scene", None)
        ),
        "crop_size": [int(v) for v in ctx.AGENT_CROP_SIZE],
        "global_video_mode": str(ctx.VIDEO_MODE),
        "use_global_video": bool(ctx.USE_VIDEO),
        "use_agent_video": bool(ctx.USE_AGENT_VIDEO),
        "use_tri_modal_fusion": bool(ctx.USE_TRI_MODAL_FUSION),
        "use_causal_temporal_fusion": bool(ctx.get("USE_CAUSAL_TEMPORAL_FUSION", False)),
        "use_video_gating": bool(ctx.get("USE_VIDEO_GATING", False)),
        "agents": int(cfg.agents),
        "val_fraction": float(cfg.get("VAL_FRACTION", 0.1)),
        "val_seed": int(cfg.get("VAL_SEED", 0)),
        "val_embargo_frames": int(cfg.get("VAL_TEMPORAL_EMBARGO_FRAMES", 0)),
        "val_embargo_scope": str(cfg.get("VAL_EMBARGO_SCOPE", "ped")),
        "val_split_mode": str(cfg.get("VAL_SPLIT_MODE", "random")),
        "val_block_index": int(cfg.get("VAL_BLOCK_INDEX", 5)),
        "seed": int(args.seed),
        "epochs": int(cfg.OPTIMIZATION.NUM_EPOCHS),
        "batch_size": int(cfg.train_batch_size),
        "eval_batch_size": int(cfg.test_batch_size),
        "data_dir": str(data_dir) if data_dir else None,
        "data_norm": str(cfg.get("data_norm", "min_max")),
        "video_features_root": str(ctx.get("VIDEO_FEATURES_ROOT", "")),
        "crop_cache_dir": str(getattr(args, "crop_cache_dir", None) or ""),
        "crop_cache_manifest_sha256": None,
        "teacher_ckpt": str(getattr(args, "teacher_ckpt", None) or ""),
        "teacher_provenance_path": str(getattr(args, "teacher_provenance", None) or ""),
        "teacher_info": teacher_info,
        # ---- MoFlow Algorithm-1 distillation contract -----------------------
        "distillation_mode": str(cfg.get("distillation_mode", "teacher_imle_chamfer")),
        "teacher_sampling_steps": int(cfg.get("teacher_sampling_steps", 10)),
        "teacher_sample_source": str(cfg.get("teacher_sample_source", "online")),
        "teacher_rollout_cache": str(cfg.get("teacher_rollout_cache", "") or ""),
        "num_to_gen": int(cfg.get("num_to_gen", 20)),
        "imle_num_samples_m": int(cfg.get("num_to_gen", 20)),
        "teacher_num_rollouts_k": int(cfg.get("denoising_head_preds", 20)),
        "loss_reg_chamfer_weight": float(cfg.get("loss_reg_chamfer_weight", 1.0)),
        "loss_reg_gt_weight": float(cfg.get("loss_reg_gt_weight", 0.0)),
        "gt_loss_weight": float(cfg.get("loss_reg_gt_weight", 0.0)),
        "omitted_time_conditioning": True,
        "student_key_load_summary": (teacher_info or {}).get("warm_start") or {},
    }
    if getattr(args, "crop_cache_dir", None):
        from utils.agent_crops import cache_manifest_digest

        prov["crop_cache_manifest_sha256"] = cache_manifest_digest(args.crop_cache_dir)
    return prov


def resolve_teacher_rollout_cache(
    args: Any,
    cfg: Any,
    *,
    mode: str,
    split: str,
    scene: str | None,
    teacher: Any,
    teacher_ckpt: str | Path,
    train_loader: Any,
    logger: Any = None,
) -> Optional[TeacherRolloutCache]:
    """Load (or build) the Algorithm-1 teacher rollout cache for ``train_loader``.

    Returns ``None`` when caching is not requested, in which case the trainer
    samples teacher rollouts online with ``torch.no_grad()``.  Sets
    ``cfg.teacher_sample_source`` and ``cfg.teacher_rollout_cache`` for provenance.
    """
    load_path = getattr(args, "teacher_rollout_cache", None)
    build_path = getattr(args, "build_teacher_rollout_cache", None)
    if not load_path and not build_path:
        cfg.teacher_sample_source = "online"
        cfg.teacher_rollout_cache = ""
        return None

    from tools.canary_v2_verify import _sha256

    bounds_path = Path(cfg.cfg_dir) / "norm_bounds.json"
    fingerprint = rollout_cache_fingerprint(
        teacher_ckpt=teacher_ckpt,
        mode=mode,
        split=split,
        scene=scene,
        sampling_steps=int(cfg.get("teacher_sampling_steps", 10)),
        num_rollouts=int(cfg.get("denoising_head_preds", 20)),
        num_windows=len(train_loader.dataset),
        data_norm_bounds_sha256=_sha256(bounds_path) if bounds_path.is_file() else None,
    )
    meta = {
        "fingerprint": fingerprint,
        "teacher_ckpt": str(teacher_ckpt),
        "mode": mode,
        "split": split,
        "scene": str(scene or ""),
        "teacher_sampling_steps": int(cfg.get("teacher_sampling_steps", 10)),
        "denoising_head_preds": int(cfg.get("denoising_head_preds", 20)),
    }
    if build_path:
        cache = TeacherRolloutCache.build(
            teacher, train_loader, build_path, cfg, meta, logger=logger
        )
        cfg.teacher_rollout_cache = str(cache.path)
    else:
        cache = TeacherRolloutCache(load_path, expected_fingerprint=fingerprint)
        cfg.teacher_rollout_cache = str(cache.path)
    cfg.teacher_sample_source = "cache"
    if logger is not None:
        logger.info("[imle teacher rollouts] source=cache path=%s", cache.path)
    return cache


def write_provenance(cfg: Any, provenance: Dict[str, Any]) -> List[Path]:
    """Write ``provenance.json`` in the run dir and beside the checkpoints."""
    blob = json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    written: List[Path] = []
    for directory in (cfg.cfg_dir, cfg.model_dir):
        path = Path(directory) / "provenance.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(blob, encoding="utf-8")
        written.append(path)
    return written


def write_val_split_diagnostics(cfg: Any, diagnostics: Dict[str, Any]) -> Path:
    path = Path(cfg.cfg_dir) / "val_split_diagnostics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def imle_run_dir(results_root_dir: str, cfg_name: str, exp_name: str, tag_suffix: str) -> str:
    """Exact run directory name used by IMLE entrypoints.

    Mirrors ``Config.create_dirs(tag_suffix=...)``: the final directory name is
    ``<exp_name><tag_suffix>`` (``exp_name`` is the *prefix*; empty by default).
    External scripts should call this (or ``--print_run_dir``) instead of guessing.
    """
    tag = str(exp_name or "") + str(tag_suffix or "")
    return str(Path(results_root_dir) / cfg_name / tag)


def write_run_manifest(cfg: Any, *, mode: str, tag_suffix: str, args: Any = None) -> Path:
    """Write ``run_dir.json`` so launchers can resolve the exact output path."""
    manifest = {
        "schema": "imle_run_dir_v1",
        "cfg_dir": str(cfg.cfg_dir),
        "model_dir": str(cfg.model_dir),
        "log_dir": str(cfg.log_dir),
        "cfg_name": str(cfg.cfg_name),
        "exp_name": str(getattr(cfg, "tag", "") or ""),
        "tag_suffix": str(tag_suffix),
        "mode": str(mode),
    }
    if args is not None:
        manifest["cli_exp"] = str(getattr(args, "exp_name", "") or "")
    path = Path(cfg.cfg_dir) / "run_dir.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def crop_bypass_flags(args: Any) -> Dict[str, bool]:
    """Resolve ``--ignore-crop-video-mtime`` / ``CROP_CACHE_BYPASS=1``."""
    bypass = bool(getattr(args, "ignore_crop_video_mtime", False)) or (
        os.environ.get("CROP_CACHE_BYPASS", "0") == "1"
    )
    return {"check_video_mtime": not bypass, "check_crop_code": not bypass}


__all__ = [
    "IMLE_MODES",
    "MODE_FLAGS",
    "apply_imle_mode",
    "build_distillation_teacher",
    "build_imle_provenance",
    "copy_teacher_weights_to_imle",
    "crop_bypass_flags",
    "git_commit",
    "imle_run_dir",
    "infer_mode",
    "load_teacher_checkpoint",
    "load_teacher_provenance",
    "resolve_and_copy_norm_bounds",
    "resolve_teacher_rollout_cache",
    "resolve_mode",
    "validate_teacher_provenance",
    "write_provenance",
    "write_run_manifest",
    "write_val_split_diagnostics",
]
