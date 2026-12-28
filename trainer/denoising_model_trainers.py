import copy
import csv
import json
import math
import os
import pickle
import time as _time

import numpy as np

try:
    # Plotting is optional: this trainer never calls pyplot, and a broken or
    # absent matplotlib (numpy-2 ABI mismatch, headless GPU server) must not
    # prevent training/eval from starting. Agg backend keeps it headless-safe.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None

from glob import glob
from pathlib import Path

import torch
import torch.nn as nn
from accelerate import Accelerator
from einops import rearrange, reduce
from ema_pytorch import EMA
from tqdm.auto import tqdm

from utils.memory import free_memory
from utils.normalization import unnormalize_min_max, unnormalize_sqrt
from utils.utils import set_random_seed


# helpers functions
def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def identity(t, *args, **kwargs):
    return t


def build_val_loader_from_train(cfg, train_loader, val_fraction=0.1, seed=0):
    """Hold out a deterministic subset of *train* windows as the validation split.

    Historical behavior fell back to the test loader when no ``val_loader``
    was passed: the best checkpoint was selected on the test set and then
    reported on the same test set — a model-selection leak that inflates the
    final ADE/FDE. Here validation is carved from the training split only, so
    selection and reporting are disjoint, while the collate/batching pipeline
    is identical to training.
    """
    from torch.utils.data import DataLoader, random_split

    ds = train_loader.dataset
    n = len(ds)
    n_val = max(1, int(round(n * val_fraction)))
    if n_val >= n:
        raise ValueError(
            f"val_fraction={val_fraction} would hold out every train window "
            f"({n_val}/{n}); reduce it."
        )
    generator = torch.Generator().manual_seed(seed)
    train_sub, val_sub = random_split(ds, [n - n_val, n_val], generator=generator)
    val_loader = DataLoader(
        val_sub,
        batch_size=train_loader.batch_size,
        shuffle=False,
        num_workers=train_loader.num_workers,
        collate_fn=train_loader.collate_fn,
        pin_memory=train_loader.pin_memory,
    )
    return val_loader


def _window_split_metadata(ds, n: int):
    """Return ``(scenes, ped_ids, start_frames)`` for window-level embargoing.

    ETHDataset's ``original`` (raw TU-Clausthal) layout exposes these arrays in
    exact sample order; datasets without them cannot be embargoed and raise a
    clear error instead of silently leaking near-duplicate windows.
    """
    frame_ids = getattr(ds, "frame_ids", None)
    ped_ids = getattr(ds, "ped_ids", None)
    scenes = getattr(ds, "scene_by_sample", None)
    if scenes is None:
        scenes = getattr(ds, "scenes", None)
    if frame_ids is None or ped_ids is None or scenes is None:
        raise ValueError(
            "Temporal embargo requires dataset attributes 'frame_ids', "
            "'ped_ids' and 'scene_by_sample' (ETHDataset 'original' layout)."
        )
    frame_ids = np.asarray(frame_ids, dtype=np.int64)
    ped_ids = np.asarray(ped_ids, dtype=np.int64)
    scenes = np.asarray(scenes, dtype=object)
    if any(len(a) != n for a in (frame_ids, ped_ids, scenes)):
        raise ValueError(
            "Temporal embargo metadata length mismatch: "
            f"n={n}, frame_ids={len(frame_ids)}, ped_ids={len(ped_ids)}, "
            f"scenes={len(scenes)}"
        )
    return scenes, ped_ids, frame_ids


def build_embargoed_split(
    cfg,
    train_loader,
    val_fraction=0.1,
    seed=0,
    embargo_frames=190,
    scope="ped",
    mode="random",
    block_index=5,
    logger=None,
):
    """Opt-in leakage-free train/val split with a temporal embargo.

    Two ways to choose the validation windows (neither is active unless
    ``VAL_TEMPORAL_EMBARGO_FRAMES > 0``):

    * ``mode='random'`` — exact same ``random_split`` indices as
      :func:`build_val_loader_from_train` (legacy parity on the val side), with
      ``scope='ped'`` dropping every candidate training window whose start frame
      is within ``±embargo_frames`` raw frames of any val window of the same
      ``(scene, ped_id)``.  Because a pedestrian's track spans many consecutive
      windows, this removes ~85% of the training set on ETH/UCY.
    * ``mode='block'`` — holds out a deterministic contiguous frame block per
      scene (``1/val_fraction`` equal chunks of sorted unique start frames;
      ``block_index`` selects the chunk), then drops every remaining training
      window within ``±embargo_frames`` raw frames of any val window in the same
      ``scene`` (``scope='scene'`` recommended).  All pedestrians in the held-out
      frame range leave train together, so ~64% of training windows remain while
      still guaranteeing zero shared-frame or nearby-window overlap.

    With ``embargo_frames=190`` on the 10-frame-grid ETH/UCY windows (20-frame
    length), no training window can share frames with, or even sit near, a
    validation trajectory.  This removes the 100% 19/20-frame shifted-window
    overlap that made legacy val ADE an interpolation metric.  The option is OFF
    by default (``VAL_TEMPORAL_EMBARGO_FRAMES=0``) so historical runs remain
    bit-for-bit reproducible.

    Returns ``(train_loader, val_loader)`` with the template loader's
    batching/collate/worker settings preserved.
    """
    from torch.utils.data import DataLoader, Subset, random_split

    if scope not in ("ped", "scene"):
        raise ValueError(f"Unknown embargo scope {scope!r}; expected 'ped' or 'scene'")
    if mode not in ("random", "block"):
        raise ValueError(f"Unknown val split mode {mode!r}; expected 'random' or 'block'")
    embargo_frames = int(embargo_frames)
    if embargo_frames < 0:
        raise ValueError(f"embargo_frames must be >= 0, got {embargo_frames}")
    if val_fraction <= 0 or val_fraction >= 1:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    ds = train_loader.dataset
    n = len(ds)
    scenes, peds, starts = _window_split_metadata(ds, n)

    if mode == "random":
        n_val = max(1, int(round(n * val_fraction)))
        if n_val >= n:
            raise ValueError(
                f"val_fraction={val_fraction} would hold out every train window "
                f"({n_val}/{n}); reduce it."
            )
        generator = torch.Generator().manual_seed(seed)
        train_sub, val_sub = random_split(ds, [n - n_val, n_val], generator=generator)
        val_idx = np.asarray(val_sub.indices, dtype=np.int64)
        cand_idx = np.asarray(train_sub.indices, dtype=np.int64)
    else:
        k_chunks = max(2, int(round(1.0 / val_fraction)))
        bi = max(0, min(k_chunks - 1, int(block_index)))
        val_mask = np.zeros(n, dtype=bool)
        for scene in np.unique(scenes):
            s_idx = np.flatnonzero(scenes == scene)
            if s_idx.size == 0:
                continue
            chunks = np.array_split(np.unique(starts[s_idx]), k_chunks)
            held = chunks[bi]
            val_mask[s_idx[np.isin(starts[s_idx], held)]] = True
        if not val_mask.any() or val_mask.all():
            raise ValueError(
                f"Block split (block_index={bi}, k={k_chunks}) produced an "
                f"empty or complete validation set; adjust val_fraction."
            )
        val_idx = np.flatnonzero(val_mask).astype(np.int64)
        cand_idx = np.flatnonzero(~val_mask).astype(np.int64)

    key = (
        np.array([f"{s}::{p}" for s, p in zip(scenes, peds)], dtype=object)
        if scope == "ped"
        else np.asarray(scenes, dtype=object)
    )
    embargoed = np.zeros(n, dtype=bool)
    for group in np.unique(key):
        group_mask = key == group
        v_starts = np.sort(starts[val_idx[group_mask[val_idx]]])
        if v_starts.size == 0:
            continue
        t_pos = np.flatnonzero(group_mask[cand_idx])
        if t_pos.size == 0:
            continue
        t_starts = starts[cand_idx[t_pos]]
        right = np.searchsorted(v_starts, t_starts)
        dist = np.full(t_pos.size, np.inf)
        left_ok = right > 0
        dist[left_ok] = np.abs(t_starts[left_ok] - v_starts[right[left_ok] - 1])
        right_ok = right < v_starts.size
        dist[right_ok] = np.minimum(
            dist[right_ok], np.abs(t_starts[right_ok] - v_starts[right[right_ok]])
        )
        embargoed[cand_idx[t_pos[dist <= embargo_frames]]] = True

    n_dropped = int(embargoed[cand_idx].sum())
    keep_idx = cand_idx[~embargoed[cand_idx]].tolist()
    if not keep_idx:
        raise ValueError("Temporal embargo removed every training window.")

    def _clone_loader(indices, shuffle):
        kwargs = dict(
            batch_size=train_loader.batch_size,
            shuffle=shuffle,
            num_workers=train_loader.num_workers,
            collate_fn=train_loader.collate_fn,
            pin_memory=train_loader.pin_memory,
            drop_last=train_loader.drop_last,
        )
        if train_loader.num_workers > 0:
            kwargs["persistent_workers"] = train_loader.persistent_workers
            kwargs["prefetch_factor"] = train_loader.prefetch_factor
        return DataLoader(Subset(ds, indices), **kwargs)

    train_out = _clone_loader(keep_idx, shuffle=True)
    val_out = _clone_loader(val_idx.tolist(), shuffle=False)
    diagnostics = {
        "val_split_mode": str(mode),
        "val_block_index": int(block_index),
        "val_fraction": float(val_fraction),
        "val_seed": int(seed),
        "embargo_frames": int(embargo_frames),
        "embargo_scope": str(scope),
        "num_total_windows": int(n),
        "num_val_windows": int(len(val_idx)),
        "num_train_candidates": int(len(cand_idx)),
        "num_embargoed_train_windows": n_dropped,
        "num_effective_train_windows": int(len(keep_idx)),
    }
    cfg.VAL_SPLIT_DIAGNOSTICS = diagnostics
    msg = "[val-split] temporal embargo ON: " + json.dumps(diagnostics, sort_keys=True)
    if logger is not None:
        logger.info(msg)
    else:
        print(msg)
    cfg_dir = getattr(cfg, "cfg_dir", None)
    if cfg_dir:
        Path(cfg_dir).mkdir(parents=True, exist_ok=True)
        (Path(cfg_dir) / "val_split_diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return train_out, val_out


def cycle(dl):
    while True:
        for data in dl:
            yield data


def has_int_squareroot(num):
    return (math.sqrt(num) ** 2) == num


def build_scheduler(optimizer, opt_cfg, total_iters_each_epoch):
    total_epochs = opt_cfg.NUM_EPOCHS
    decay_steps = [
        x * total_iters_each_epoch
        for x in opt_cfg.get("DECAY_STEP_LIST", [5, 10, 15, 20])
    ]

    def lr_lbmd(cur_epoch):
        cur_decay = 1
        for decay_step in decay_steps:
            if cur_epoch >= decay_step:
                cur_decay = cur_decay * opt_cfg.LR_DECAY
        return max(cur_decay, opt_cfg.LR_CLIP / opt_cfg.LR)

    if opt_cfg.get("SCHEDULER", None) == "cosineAnnealingLRwithWarmup":
        # cosine annealing with linear warmup
        total_iterations = total_epochs * total_iters_each_epoch
        warmup_iterations = max(
            1, int(total_iterations * 0.05)
        )  # 5% of total iterations for warmup
        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: max(opt_cfg.LR_CLIP / opt_cfg.LR, step / warmup_iterations),
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_iterations - warmup_iterations,
            eta_min=opt_cfg.LR_CLIP,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_iterations],
        )
    elif opt_cfg.get("SCHEDULER", None) == "lambdaLR":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lbmd)
    elif opt_cfg.get("SCHEDULER", None) == "linearLR":
        total_iters = total_iters_each_epoch * total_epochs
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=opt_cfg.LR_CLIP / opt_cfg.LR,
            total_iters=total_iters,
        )
    elif opt_cfg.get("SCHEDULER", None) == "stepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=opt_cfg.DECAY_STEP, gamma=opt_cfg.DECAY_GAMMA
        )
    elif opt_cfg.get("SCHEDULER", None) == "cosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs, eta_min=opt_cfg.LR_CLIP
        )
    else:
        scheduler = None
    return scheduler


def build_optimizer(model, opt_cfg):
    if opt_cfg.OPTIMIZER == "Adam":
        optimizer = torch.optim.Adam(
            [each[1] for each in model.named_parameters()],
            lr=opt_cfg.LR,
            weight_decay=opt_cfg.get("WEIGHT_DECAY", 0),
        )
    elif opt_cfg.OPTIMIZER == "AdamW":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=opt_cfg.LR,
            weight_decay=opt_cfg.get("WEIGHT_DECAY", 0),
        )
    else:
        assert False
    return optimizer


class Trainer(object):
    def __init__(
        self,
        cfg,
        denoiser,
        train_loader,
        test_loader,
        val_loader=None,
        tb_log=None,
        logger=None,
        gradient_accumulate_every=1,
        ema_decay=0.995,
        ema_update_every=1,
        save_samples=False,
        *awgs,
        **kwargs,
    ):
        super().__init__()

        # init
        self.cfg = cfg
        self.denoiser = denoiser
        self.train_loader = train_loader
        self.test_loader = test_loader
        embargo_frames = int(cfg.get("VAL_TEMPORAL_EMBARGO_FRAMES", 0) or 0)
        if embargo_frames > 0 and val_loader is None:
            train_loader, self.val_loader = build_embargoed_split(
                cfg,
                train_loader,
                val_fraction=cfg.get("VAL_FRACTION", 0.1),
                seed=cfg.get("VAL_SEED", 0),
                embargo_frames=embargo_frames,
                scope=cfg.get("VAL_EMBARGO_SCOPE", "ped"),
                mode=cfg.get("VAL_SPLIT_MODE", "random"),
                block_index=cfg.get("VAL_BLOCK_INDEX", 5),
                logger=logger,
            )
        else:
            if embargo_frames > 0 and logger is not None:
                logger.warning(
                    "VAL_TEMPORAL_EMBARGO_FRAMES=%d ignored because an explicit "
                    "val_loader was supplied.",
                    embargo_frames,
                )
            self.val_loader = (
                build_val_loader_from_train(
                    cfg,
                    train_loader,
                    val_fraction=cfg.get("VAL_FRACTION", 0.1),
                    seed=cfg.get("VAL_SEED", 0),
                )
                if val_loader is None
                else val_loader
            )
        # Keep self.train_loader in sync with the (possibly embargoed) loader so
        # build_scheduler() and train_num_steps use the effective epoch length.
        self.train_loader = train_loader
        self.tb_log = tb_log
        self.logger = logger

        self.gradient_accumulate_every = gradient_accumulate_every
        self.ema_decay = ema_decay
        self.ema_update_every = ema_update_every

        # config fields
        if cfg.denoising_method == "fm":
            self.denoising_steps = cfg.sampling_steps
            self.denoising_schedule = cfg.t_schedule
        else:
            raise NotImplementedError(
                f"Denoising method [{cfg.denoising_method}] is not implemented yet."
            )

        self.save_dir = Path(cfg.cfg_dir)

        # sampling and training hyperparameters
        self.save_and_sample_every = cfg.checkpt_freq * len(train_loader)
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = cfg.OPTIMIZATION.NUM_EPOCHS * len(train_loader)

        self.save_samples = save_samples

        # Disk-budget guards (SDD research pipeline runs on Kaggle's ~20 GB
        # /kaggle/working). ``save_trainer_state`` keeps optimizer/scheduler/
        # scaler buffers in checkpoints (only needed to RESUME training; the SDD
        # pipeline never resumes, so SDD cfg disables it). ``cleanup_ckpt_on_eval``
        # drops the rolling + per-epoch checkpoints immediately after an
        # evaluation pass, keeping only ``checkpoint_best.pt`` that Q1/Q2/Q4 read.
        self.save_trainer_state = bool(cfg.get("save_trainer_state", True))
        self.cleanup_ckpt_on_eval = bool(cfg.get("cleanup_ckpt_on_eval", False))

        # accelerator
        self.accelerator = Accelerator(split_batches=True, mixed_precision="no")

        # EMA model
        if self.accelerator.is_main_process:
            self.ema = EMA(denoiser, beta=ema_decay, update_every=ema_update_every)
            self.ema.to(self.device)

        # optimizer
        self.opt = build_optimizer(self.denoiser, self.cfg.OPTIMIZATION)
        self.scheduler = build_scheduler(
            self.opt, self.cfg.OPTIMIZATION, len(self.train_loader)
        )

        # prepare model, dataloader, optimizer with accelerator
        self.denoiser, self.opt = self.accelerator.prepare(self.denoiser, self.opt)

        # datasets and dataloaders
        train_dl_ = self.accelerator.prepare(train_loader)
        self.train_loader = train_dl_
        self.dl = cycle(train_dl_)

        self.test_loader = self.accelerator.prepare(test_loader)

        # self.val_loader came from build_val_loader_from_train (or the caller's
        # explicit val_loader) in __init__; never fall back to the test loader.
        self.val_loader = self.accelerator.prepare(self.val_loader)

        # set counters and training states
        self.step = 0
        self.best_ade_min = float("inf")

        if self.cfg.get("data_norm", None) == "sqrt":
            self.sqrt_a_ = torch.tensor(
                [self.cfg.sqrt_x_a, self.cfg.sqrt_y_a], device=self.device
            )
            self.sqrt_b_ = torch.tensor(
                [self.cfg.sqrt_x_b, self.cfg.sqrt_y_b], device=self.device
            )

        # print the number of model parameters
        self.print_model_params(self.denoiser, "Stage One Model")

    def print_model_params(self, model: nn.Module, name: str):
        total_num = sum(p.numel() for p in model.parameters())
        trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"[{name}] Trainable/Total: {trainable_num}/{total_num}")

    @property
    def device(self):
        return self.cfg.device

    def save_ckpt(self, ckpt_name):
        if not self.accelerator.is_local_main_process:
            return
        # ``model`` + ``ema`` are the only buffers the eval/attribution paths
        # read; optimizer/scheduler/scaler exist solely to resume training and
        # roughly double the file size. Drop them when save_trainer_state=False
        # (SDD) to protect the Kaggle disk budget.
        data = {
            "step": self.step,
            "model": self.accelerator.get_state_dict(self.denoiser),
            "ema": self.ema.state_dict(),
        }
        if self.save_trainer_state:
            data["opt"] = self.opt.state_dict()
            data["scheduler"] = self.scheduler.state_dict()
            data["scaler"] = (
                self.accelerator.scaler.state_dict()
                if exists(self.accelerator.scaler)
                else None
            )
        path = os.path.join(self.cfg.model_dir, f"{ckpt_name}.pt")
        torch.save(data, path)
        self._save_consolidated_checkpoint(f"{ckpt_name}.pt")

    def save_last_ckpt(self):
        if not self.accelerator.is_local_main_process:
            return
        data = {
            "step": self.step,
            "model": self.accelerator.get_state_dict(self.denoiser),
            "ema": self.ema.state_dict(),
        }
        if self.save_trainer_state:
            data["opt"] = self.opt.state_dict()
            data["scheduler"] = self.scheduler.state_dict()
            data["scaler"] = (
                self.accelerator.scaler.state_dict()
                if exists(self.accelerator.scaler)
                else None
            )
        # also save minimal config snapshot if available
        try:
            data["cfg"] = getattr(self.cfg, "yml_dict", None)
        except Exception:
            pass
        last_path = os.path.join(self.cfg.model_dir, "checkpoint_last.pt")
        torch.save(data, last_path)
        self._save_consolidated_checkpoint("checkpoint_last.pt")

    def _save_consolidated_checkpoint(self, ckpt_name):
        try:
            if not self.accelerator.is_local_main_process:
                return
            src = os.path.join(self.cfg.model_dir, ckpt_name)
            if not os.path.exists(src):
                return
            import shutil

            kaggle_cands = [
                "/kaggle/working/checkpoints",
                os.path.join(os.getcwd(), "checkpoints"),
            ]
            for base in kaggle_cands:
                try:
                    os.makedirs(base, exist_ok=True)
                    dst = os.path.join(base, ckpt_name)
                    try:
                        shutil.copy2(src, dst)
                    except Exception:
                        pass
                except Exception:
                    pass
            # also try to copy with friendly names
            subset = getattr(self.cfg, "subset", None)
            if not subset:
                try:
                    subset = getattr(self.cfg, "dataset_name", None) or getattr(
                        self.cfg, "dataset", None
                    )
                except Exception:
                    pass
            if not subset:
                subset = "eth"
            video_mode = getattr(self.cfg, "VIDEO_MODE", None)
            if (
                not video_mode
                and hasattr(self.cfg, "MODEL")
                and hasattr(self.cfg.MODEL, "CONTEXT_ENCODER")
            ):
                try:
                    video_mode = getattr(
                        self.cfg.MODEL.CONTEXT_ENCODER, "VIDEO_MODE", None
                    )
                except Exception:
                    pass
            if (
                not video_mode
                and hasattr(self.cfg, "MODEL")
                and hasattr(self.cfg.MODEL, "CONTEXT_ENCODER")
            ):
                try:
                    if (
                        getattr(self.cfg.MODEL.CONTEXT_ENCODER, "USE_VIDEO", True)
                        == False
                    ):
                        video_mode = "off"
                    elif getattr(self.cfg.MODEL.CONTEXT_ENCODER, "USE_VIDEO", True):
                        video_mode = "full"
                except Exception:
                    pass
            if video_mode is None:
                video_mode = "full"
            if (
                subset
                and video_mode
                and ckpt_name in ("checkpoint_best.pt", "checkpoint_last.pt")
            ):
                for base in kaggle_cands:
                    try:
                        shutil.copy2(
                            src, os.path.join(base, f"{subset}_{video_mode}.pt")
                        )
                        shutil.copy2(src, os.path.join(base, f"eth_{video_mode}.pt"))
                        shutil.copy2(src, os.path.join(base, f"{video_mode}.pt"))
                    except Exception:
                        pass
        except Exception:
            pass

    def load(self, ckpt_name):
        accelerator = self.accelerator

        data = torch.load(
            os.path.join(self.cfg.model_dir, f"{ckpt_name}.pt"),
            map_location=self.device,
            weights_only=True,
        )

        model = self.accelerator.unwrap_model(self.denoiser)
        model.load_state_dict(data["model"])

        self.step = data["step"]
        # Opt/scheduler are omitted when save_trainer_state=False (nothing to
        # resume from); stay tolerant so a slim checkpoint still loads.
        if "opt" in data:
            self.opt.load_state_dict(data["opt"])
        if "scheduler" in data:
            self.scheduler.load_state_dict(data["scheduler"])
        if self.accelerator.is_main_process and "ema" in data:
            # pass
            self.ema.load_state_dict(data["ema"])

        if "version" in data:
            print(f"loading from version {data['version']}")

        if exists(self.accelerator.scaler) and data.get("scaler") is not None:
            self.accelerator.scaler.load_state_dict(data["scaler"])

    def cleanup_checkpoints(self, keep_best: bool = True):
        """Delete on-disk checkpoint artifacts, optionally keeping the best.

        Q1/Q2/Q4 only ever read ``checkpoint_best.pt``; the rolling
        ``checkpoint_last.pt`` and the ``checkpoint_epoch_*.pt`` snapshots have
        no downstream consumer after an evaluation pass, so they (and their
        EMA/optimizer buffers) are reclaimed immediately. ``keep_best=False``
        removes every checkpoint once a fold's last consumer has run.
        """
        if not self.accelerator.is_local_main_process:
            return
        model_dir = Path(self.cfg.model_dir)
        if not model_dir.is_dir():
            return
        remaining = []
        for f in sorted(model_dir.glob("checkpoint_*")):
            if f.suffix not in (".pt", ".pth"):
                continue
            if keep_best and f.name == "checkpoint_best.pt":
                remaining.append(f.name)
                continue
            try:
                f.unlink()
            except OSError:
                remaining.append(f.name)
        self.logger.info(
            "[cleanup] checkpoints in %s: kept %s",
            model_dir,
            remaining or "none",
        )

    def train(self):
        """
        Training loop
        """

        # init
        accelerator = self.accelerator
        self.logger.info("training start")
        iter_per_epoch = self.train_num_steps // self.cfg.OPTIMIZATION.NUM_EPOCHS

        with tqdm(
            initial=self.step,
            total=self.train_num_steps,
            disable=not accelerator.is_main_process,
        ) as pbar:
            while self.step < self.train_num_steps:
                # init per-iteration variables
                total_loss = 0.0
                self.denoiser.train()
                self.ema.ema_model.train()

                for _ in range(self.gradient_accumulate_every):
                    # Transfer tensors only; lists/strings/None (metadata and
                    # no-video keys) pass through untouched.
                    data = {
                        k: v.to(self.device) if hasattr(v, "to") else v
                        for k, v in next(self.dl).items()
                    }

                    log_dict = {"cur_epoch": self.step // iter_per_epoch}

                    if self.cfg.get("perturb_ctx", 0.0):
                        # used in SDD dataset
                        bs = data["past_traj"].shape[0]
                        scale_ = (
                            torch.randn((bs), device=self.device) * self.cfg.perturb_ctx
                            + 1
                        )
                        data["past_traj_original_scale"] = (
                            data["past_traj_original_scale"]
                            * scale_[:, None, None, None]
                        )

                    # compute the loss
                    with self.accelerator.autocast():
                        loss, loss_reg, loss_cls, loss_vel = self.denoiser(
                            data, log_dict
                        )
                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()

                    self.accelerator.backward(loss)

                    # log to tensorboard
                    if self.tb_log is not None:
                        self.tb_log.add_scalar(
                            "train/loss_total", loss.item(), self.step
                        )
                        self.tb_log.add_scalar(
                            "train/loss_reg", loss_reg.item(), self.step
                        )
                        self.tb_log.add_scalar(
                            "train/loss_cls", loss_cls.item(), self.step
                        )
                        self.tb_log.add_scalar(
                            "train/loss_vel", loss_vel.item(), self.step
                        )
                        self.tb_log.add_scalar(
                            "train/learning_rate",
                            self.opt.param_groups[0]["lr"],
                            self.step,
                        )

                pbar.set_description(
                    f'total loss: {total_loss:.4f}, loss_reg: {loss_reg:.4f}, loss_cls: {loss_cls:.4f}, loss_vel: {loss_vel:.4f}, lr: {self.opt.param_groups[0]["lr"]:.6f}'
                )

                accelerator.wait_for_everyone()
                accelerator.clip_grad_norm_(
                    self.denoiser.parameters(), self.cfg.OPTIMIZATION.GRAD_NORM_CLIP
                )

                self.opt.step()
                self.opt.zero_grad()

                accelerator.wait_for_everyone()

                if accelerator.is_main_process:
                    self.ema.update()
                    # checkpt test and save the best validation model
                    if (self.step + 1) >= self.save_and_sample_every and (
                        self.step + 1
                    ) % self.save_and_sample_every == 0:
                        fut_traj_gt, performance, n_samples = self.eval_dataloader(
                            testing_mode=False, training_err_check=False
                        )

                        # update the best model
                        if performance["ADE_min"][3] < self.best_ade_min:
                            self.best_ade_min = performance["ADE_min"][3]
                            self.logger.info(
                                f"Current best ADE_MIN: {self.best_ade_min/n_samples}"
                            )
                            self.save_ckpt("checkpoint_best")

                        # save the model and remove the old models
                        cur_epoch = self.step // iter_per_epoch

                        ckpt_list = glob(
                            os.path.join(self.cfg.model_dir, "checkpoint_epoch_*.pt*")
                        )
                        ckpt_list.sort(key=os.path.getmtime)

                        if ckpt_list.__len__() >= self.cfg.max_num_ckpts:
                            for cur_file_idx in range(
                                0, len(ckpt_list) - self.cfg.max_num_ckpts + 1
                            ):
                                os.remove(ckpt_list[cur_file_idx])

                        self.save_ckpt("checkpoint_epoch_%d" % cur_epoch)

                self.step += 1
                pbar.update(1)
                self.scheduler.step()

                # end of one training iteration
            # end of training loop

        self.save_last_ckpt()

        self.logger.info("training complete")

    def compute_ADE_FDE(self, distances, end_frame):
        """
        Helper function to compute ADE and FDE
        distances: [b*num_agents, k_preds, future_frames] or [b*num_agents, timestamps, k_preds, future_frames]
        ade_frames: int
        fde_frame: int
        """
        ade_best = (
            (distances[..., :end_frame]).mean(dim=-1).min(dim=-1).values.sum(dim=0)
        )
        fde_best = (distances[..., end_frame - 1]).min(dim=-1).values.sum(dim=0)
        ade_avg = (distances[..., :end_frame]).mean(dim=-1).mean(dim=-1).sum(dim=0)
        fde_avg = (distances[..., end_frame - 1]).mean(dim=-1).sum(dim=0)
        return ade_best, fde_best, ade_avg, fde_avg

    ### TODO: add the eval of JADE/JFDE
    ### Based on https://arxiv.org/abs/2305.06292 Joint metric for ADE and FDE
    def compute_JADE_JFDE(self, distances, end_frame):
        """
        Helper function to compute JADE and JFDE
        distances: [b*num_agents, k_preds, future_frames] or [b*num_agents, timestamps, k_preds, future_frames]
        ade_frames: int
        fde_frame: int
        """
        jade_best = (
            (distances[..., :end_frame]).mean(dim=-1).sum(dim=0).min(dim=-1).values
        )
        jfde_best = (distances[..., end_frame - 1]).sum(dim=0).min(dim=-1).values
        jade_avg = (distances[..., :end_frame]).mean(dim=-1).sum(dim=0).mean(dim=0)
        jfde_avg = (distances[..., end_frame - 1]).sum(dim=0).mean(dim=-1)
        return jade_best, jfde_best, jade_avg, jfde_avg

    def compute_avar_fvar(self, pred_trajs, end_frame):
        """
        Helper function to compute AVar and FVar
        predictions: [b*num_agents,k_preds, future_frames, dim]
        ade_frames: int
        fde_frame: int
        """
        a_var = pred_trajs[..., :end_frame, :].var(dim=(1, 3)).mean(dim=1).sum()
        f_var = pred_trajs[..., end_frame - 1, :].var(dim=(1, 2)).sum()
        return a_var, f_var

    def compute_MASD(self, pred_trajs, end_frame):
        """
        Helper function to compute MASD
        predictions: [b*num_agents,k_preds, future_frames, dim]
        ade_frames: int
        fde_frame: int
        """
        # Reshape for pairwise computation: (B, T, N, D)
        predictions = pred_trajs[:, :, :end_frame, :].permute(
            0, 2, 1, 3
        )  # Shape: (B, T, N, D)

        # Compute pairwise L2 distances among N samples at each (B, T)
        pairwise_distances = torch.cdist(
            predictions, predictions, p=2
        )  # Shape: (B, T, N, N)

        # Get the maximum squared distance among all pairs (excluding diagonal)
        max_squared_distance = pairwise_distances.max(dim=-1)[0].max(dim=-1)[
            0
        ]  # Shape: (B, T)

        # Compute the final MASD metric
        masd = max_squared_distance.mean(dim=-1).sum()
        return masd

    @torch.no_grad()
    def test(self, mode, eval_on_train=False):
        # init
        self.logger.info(f"testing start with the {mode} ckpt")

        set_random_seed(42)

        if mode == "last":
            ckpt_states = torch.load(
                os.path.join(self.cfg.model_dir, "checkpoint_last.pt"),
                map_location=self.device,
                weights_only=True,
            )
        else:
            ckpt_states = torch.load(
                os.path.join(self.cfg.model_dir, "checkpoint_best.pt"),
                map_location=self.device,
                weights_only=True,
            )

        self.denoiser = self.accelerator.unwrap_model(self.denoiser)
        self.denoiser.load_state_dict(ckpt_states["model"])
        if self.accelerator.is_main_process:
            self.ema.load_state_dict(ckpt_states["ema"])

        # testing_mode=False, training_err_check=False
        if eval_on_train:
            fut_traj_gt, _, _ = self.eval_dataloader(training_err_check=True)
        else:
            fut_traj_gt, _, _ = self.eval_dataloader(testing_mode=True)
        # Explicit reclaim at the eval boundary: this pass touches every test
        # window, and CUDA caching blocks plus cyclic references otherwise
        # survive into the next epoch / next run and accumulate.
        free_memory()
        if self.cleanup_ckpt_on_eval:
            # Reclaim checkpoint_last + per-epoch snapshots now that this fold's
            # evaluation is done; keep checkpoint_best for Q1/Q2/Q4.
            self.cleanup_checkpoints(keep_best=True)
        self.logger.info(f"testing complete with the {mode} ckpt")

    def sample_from_denoising_model(self, data):
        """
        Return the samples from denoising model in normal scale
        """

        # [B, K, A, T*F], [B, S, K, A, T*F], [B, S, K, A, T*F], [B, K, A]
        pred_traj, pred_traj_at_t, t_seq, y_t_seq, pred_score = self.denoiser.sample(
            data,
            num_trajs=self.cfg.denoising_head_preds,
            return_all_states=self.save_samples,
        )
        assert list(pred_traj.shape[2:]) == [
            self.cfg.agents,
            self.cfg.MODEL.MODEL_OUT_DIM,
        ]

        pred_traj = rearrange(
            pred_traj, "b k a (f d) -> (b a) k f d", f=self.cfg.future_frames
        )[
            ..., 0:2
        ]  # [B, k_preds, 11, 40] -> [B * 11, k_preds, 20, 2]
        pred_traj_at_t = rearrange(
            pred_traj_at_t, "b t k a (f d) -> (b a) t k f d", f=self.cfg.future_frames
        )[
            ..., 0:2
        ]  # [B, k_preds, 11, 40] -> [B * 11, k_preds, 20, 2]

        if self.cfg.get("data_norm", None) == "min_max":
            pred_traj = unnormalize_min_max(
                pred_traj, self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1
            )
            pred_traj_at_t = unnormalize_min_max(
                pred_traj_at_t, self.cfg.fut_traj_min, self.cfg.fut_traj_max, -1, 1
            )
        elif self.cfg.get("data_norm", None) == "sqrt":
            pred_traj = unnormalize_sqrt(pred_traj, self.sqrt_a_, self.sqrt_b_)
            pred_traj_at_t = unnormalize_sqrt(
                pred_traj_at_t, self.sqrt_a_, self.sqrt_b_
            )
        elif self.cfg.get("data_norm", None) == "original":
            pass
        else:
            raise NotImplementedError(
                f"Data normalization [{self.cfg.data_norm}] is not implemented yet."
            )

        return pred_traj, pred_traj_at_t, t_seq, y_t_seq, pred_score

    def save_latent_states(
        self, t_seq_ls, y_t_seq_ls, y_pred_data_ls, x_data_ls, pred_score_ls, file_name
    ):
        self.logger.info("Begin to save the denoising samples...")

        if self.cfg.dataset in ["nba", "sdd", "eth_ucy"]:
            keys_to_save = [
                "past_traj",
                "fut_traj",
                "past_traj_original_scale",
                "fut_traj_original_scale",
                "fut_traj_vel",
            ]
        else:
            raise NotImplementedError(
                f"Dataset [{self.cfg.dataset}] is not implemented yet."
            )

        states_to_save = {k: [] for k in keys_to_save}

        states_to_save["t"] = []
        states_to_save["y_t"] = []
        states_to_save["y_pred_data"] = []
        states_to_save["pred_score"] = []

        for i_batch, (t_seq, y_t_seq, y_pred_data, x_data, pred_score) in enumerate(
            zip(t_seq_ls, y_t_seq_ls, y_pred_data_ls, x_data_ls, pred_score_ls)
        ):
            try:
                t = t_seq.detach().cpu().numpy().reshape(1, -1)
            except Exception:
                continue
            states_to_save["t"].append(t)

            y_t_seq = y_t_seq.detach().cpu().numpy()
            states_to_save["y_t"].append(y_t_seq)

            y_pred_data = y_pred_data.detach().cpu().numpy()
            states_to_save["y_pred_data"].append(y_pred_data)

            pred_score = pred_score.detach().cpu().numpy()
            states_to_save["pred_score"].append(pred_score)

            for key in keys_to_save:
                x_data_val_ = x_data[key].detach().cpu().numpy()
                assert len(y_t_seq) == len(x_data_val_)
                states_to_save[key].append(x_data_val_)

        for key in states_to_save:
            states_to_save[key] = np.concatenate(states_to_save[key], axis=0)

        # clean up the cfg and remove any path related fields
        cfg_ = copy.deepcopy(self.cfg.yml_dict)

        def _remove_path_fields(cfg):
            for k in list(cfg.keys()):
                if "path" in k or "dir" in k:
                    cfg.pop(k)
                elif isinstance(cfg[k], dict):
                    _remove_path_fields(cfg[k])
                else:
                    try:
                        if os.path.isdir(cfg[k]) or os.path.isfile(cfg[k]):
                            cfg.pop(k)
                    except:
                        pass

        _remove_path_fields(cfg_)

        num_datapoints = len(states_to_save["y_t"])
        meta_data = {"cfg": cfg_, "size": num_datapoints}

        states_to_save["meta_data"] = meta_data

        # save_path = os.path.join(self.cfg.sample_dir, f'{file_name}.npz')
        # np.savez_compressed(save_path, **states_to_save)

        save_path = os.path.join(self.cfg.sample_dir, f"{file_name}.pkl")
        self.logger.info("Saving the denoising samples to {}".format(save_path))
        # Write + fsync atomically: intermediate state logs must survive a
        # crash mid-evaluation, so the file is fully on disk on return.
        with open(save_path, "wb") as f:
            pickle.dump(states_to_save, f)
            f.flush()
            os.fsync(f.fileno())

    #: CSV columns (accumulated metric SUMS + running trajectory count, so a
    #: downstream parser can always recompute the true averages from the most
    #: recently flushed row, even when the run crashed mid-evaluation).
    _EVAL_CSV_COLS = [
        "dataset",
        "held_out_scene",
        "status",
        "num_trajs",
        "failed_batches",
        "partial",
    ] + [
        f"{m}_{t}s"
        for t in range(1, 5)
        for m in (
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
    ]

    def _flush_eval_csv(
        self,
        performance,
        performance_joint,
        num_trajs,
        status,
        failed_batches=0,
        partial=True,
    ):
        """Append a durable CSV row for the CURRENT accumulated metrics.

        Called after every successfully evaluated batch (``partial=True``) and
        once more after the loop finishes (``partial=False``). Every row is
        fsync'd to disk before returning, so a mid-evaluation crash can never
        lose more than the single in-flight batch — the LATEST row on disk is a
        sane partial snapshot that ``tools/parse_evaluation_logs.py``-style
        parsers can consume.

        Values are stored as SUMS over ``num_trajs`` trajectories; divide by
        ``num_trajs`` to recover the exact averages that the logger prints.
        """
        path = os.path.join(self.cfg.log_dir, f"eval_{status}_metrics.csv")
        write_header = not os.path.exists(path)
        row = {
            "dataset": self.cfg.dataset,
            "held_out_scene": str(
                self.cfg.MODEL.CONTEXT_ENCODER.get("HELD_OUT_SCENE", "")
            ),
            "status": str(status),
            "num_trajs": int(num_trajs),
            "failed_batches": int(failed_batches),
            "partial": int(bool(partial)),
        }
        for t in range(4):
            row[f"ADE_min_{t+1}s"] = float(performance["ADE_min"][t])
            row[f"FDE_min_{t+1}s"] = float(performance["FDE_min"][t])
            row[f"ADE_avg_{t+1}s"] = float(performance["ADE_avg"][t])
            row[f"FDE_avg_{t+1}s"] = float(performance["FDE_avg"][t])
            row[f"JADE_min_{t+1}s"] = float(performance_joint["JADE_min"][t])
            row[f"JFDE_min_{t+1}s"] = float(performance_joint["JFDE_min"][t])
            row[f"JADE_avg_{t+1}s"] = float(performance_joint["JADE_avg"][t])
            row[f"JFDE_avg_{t+1}s"] = float(performance_joint["JFDE_avg"][t])
            row[f"A_var_{t+1}s"] = float(performance["A_var"][t])
            row[f"F_var_{t+1}s"] = float(performance["F_var"][t])
            row[f"MASD_{t+1}s"] = float(performance["MASD"][t])

        # stat-mode append + os-level flush guarantees the row hits disk NOW.
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(self._EVAL_CSV_COLS)
            writer.writerow([row[c] for c in self._EVAL_CSV_COLS])
            f.flush()
            os.fsync(f.fileno())
        self.logger.info(
            "[eval {status}] flushed metrics CSV: {path} (partial={partial})".format(
                status=status, path=path, partial=bool(partial)
            )
        )

    def eval_dataloader(self, testing_mode=False, training_err_check=False):
        """
        General API to evaluate the dataloader/dataset
        """
        ### turn on the eval mode
        self.denoiser.eval()
        self.ema.ema_model.eval()
        self.logger.info(f"Record the statistics of samples from the denoising model")

        if testing_mode:
            self.logger.info(f"Start recording test set ADE/FDE...")
            status = "test"
            dl = self.test_loader
        elif training_err_check:
            self.logger.info(f"Start recording training set ADE/FDE...")
            status = "train"
            dl = self.train_loader
        else:
            self.logger.info(f"Start recording validation set ADE/FDE...")
            status = "val"
            dl = self.val_loader

        ### setup the performance dict
        performance = {
            "FDE_min": [0, 0, 0, 0],
            "ADE_min": [0, 0, 0, 0],
            "FDE_avg": [0, 0, 0, 0],
            "ADE_avg": [0, 0, 0, 0],
            "A_var": [0, 0, 0, 0],
            "F_var": [0, 0, 0, 0],
            "MASD": [0, 0, 0, 0],
        }
        performance_joint = {
            "JFDE_min": [0, 0, 0, 0],
            "JADE_min": [0, 0, 0, 0],
            "JFDE_avg": [0, 0, 0, 0],
            "JADE_avg": [0, 0, 0, 0],
        }
        num_trajs = 0
        t_seq_ls, y_t_seq_ls, y_pred_data_ls, x_data_ls = [], [], [], []
        ### record running time
        device = getattr(self, "device", torch.device("cpu"))
        device_type = getattr(device, "type", str(device))
        use_cuda_timing = torch.cuda.is_available() and str(device_type).startswith(
            "cuda"
        )
        if use_cuda_timing:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        else:
            start = end = None
            wall_start = _time.perf_counter()
        # Free VRAM before validation sampling: the sampling loop runs a fresh
        # multi-trajectory denoising pass per batch (with a CNN backbone in the
        # agent-video config) on top of the batching buffers.  Populations the
        # free-memory cache so the OOM from accumulated training buffers is
        # avoided.
        if use_cuda_timing:
            torch.cuda.empty_cache()
        with torch.no_grad():
            failed_batches = 0
            # Pre-initialise loop-scoped names so an evaluation where the FIRST
            # batch fails still reaches the logging/return path below.
            freq = factor_time = 0
            fut_traj_gt = None
            for i_batch, data in enumerate(dl):
                # Robust evaluation: a per-batch guard lets evaluation continue
                # when ONE batch fails.  RuntimeError covers CUDA OOM
                # (torch.cuda.OutOfMemoryError subclasses it) and intra-op
                # launch failures; ValueError covers tensor shape mismatches in
                # this batch (e.g. a lost-frame window producing a short crop).
                # The failed batch is skipped and the remaining batches still
                # accumulate; the CSV flush below never emits a partial-write
                # batch, so totals stay consistent.
                try:
                    bs = int(data["batch_size"])
                    # Transfer tensors only; lists/strings/None pass through untouched.
                    data = {
                        k: v.to(self.device) if hasattr(v, "to") else v
                        for k, v in data.items()
                    }

                    pred_traj, pred_traj_t, t_seq, y_t_seq, pred_score = (
                        self.sample_from_denoising_model(data)
                    )

                    fut_traj = rearrange(
                        data["fut_traj_original_scale"], "b a f d -> (b a) f d"
                    )  # [B, A, T, F] -> [B * A, T, F]
                    fut_traj_gt = fut_traj.unsqueeze(1).repeat(
                        1, self.cfg.denoising_head_preds, 1, 1
                    )  # [B * A, K, T, F]
                    distances = (fut_traj_gt - pred_traj).norm(
                        p=2, dim=-1
                    )  # [B * A, K, T]

                    distances_t = (pred_traj_t - fut_traj_gt.unsqueeze(1)).norm(
                        p=2, dim=-1
                    )  # [B * A, S, K, T]

                    ade_fde_ = self.compute_ADE_FDE(
                        distances_t, self.cfg.future_frames
                    )  # 4 * [S], denoising steps

                    if self.cfg.dataset == "nba":
                        freq = 5
                        factor_time = 1
                    elif self.cfg.dataset == "eth_ucy":
                        freq = 3
                        factor_time = 1.2
                    elif self.cfg.dataset == "sdd":
                        freq = 3
                        factor_time = 1.2

                    # Compute the batch's contribution into LOCAL dicts first,
                    # then commit atomically — a failure anywhere in this batch
                    # leaves the global performance totals untouched.
                    perf_local = {k: list(v) for k, v in performance.items()}
                    joint_local = {k: list(v) for k, v in performance_joint.items()}
                    for time in range(1, 5):
                        ade, fde, ade_avg, fde_avg = self.compute_ADE_FDE(
                            distances, int(time * freq)
                        )
                        jade, jfde, jade_avg, jfde_avg = self.compute_JADE_JFDE(
                            distances, int(time * freq)
                        )
                        a_var, f_var = self.compute_avar_fvar(
                            pred_traj, int(time * freq)
                        )
                        masd = self.compute_MASD(pred_traj, int(time * freq))
                        perf_local["ADE_min"][time - 1] += ade.item()
                        perf_local["FDE_min"][time - 1] += fde.item()
                        perf_local["ADE_avg"][time - 1] += ade_avg.item()
                        perf_local["FDE_avg"][time - 1] += fde_avg.item()
                        perf_local["A_var"][time - 1] += a_var.item()
                        perf_local["F_var"][time - 1] += f_var.item()
                        perf_local["MASD"][time - 1] += masd.item()
                        joint_local["JADE_min"][time - 1] += jade.item()
                        joint_local["JFDE_min"][time - 1] += jfde.item()
                        joint_local["JADE_avg"][time - 1] += jade_avg.item()
                        joint_local["JFDE_avg"][time - 1] += jfde_avg.item()

                    assert (
                        freq * 4 == self.cfg.future_frames
                    ), "Freq {} and number of frames {} do not match".format(
                        freq, self.cfg.future_frames
                    )

                    # commit the fully-successful batch atomically
                    for k in performance:
                        performance[k] = perf_local[k]
                    for k in performance_joint:
                        performance_joint[k] = joint_local[k]
                    num_trajs += fut_traj.shape[0]

                    # save the denoising samples
                    if self.save_samples:
                        cutoff_timesteps = 5  # only save the last 5 timesteps sampling latents to reduce the storage size

                        y_t_seq = y_t_seq[:, -cutoff_timesteps:]
                        y_t_seq = rearrange(
                            y_t_seq,
                            "b s k a (f d) -> b s k a f d",
                            f=self.cfg.future_frames,
                        )

                        pred_traj = rearrange(
                            pred_traj, "(b a) k f d -> b k a f d", b=bs
                        )  # [B, K, A, T, F]

                        num_datapoints = len(y_t_seq)

                        t_seq_ls = [t_seq]
                        y_t_seq_ls = [y_t_seq]
                        y_pred_data_ls = [pred_traj]
                        x_data_ls = [data]
                        pred_score_ls = [pred_score]

                        solver_tag = self.cfg.get("solver_tag", "")
                        save_name = f"denoising_samples_{status}_batch_{i_batch}_{num_datapoints}_{solver_tag}"
                        self.save_latent_states(
                            t_seq_ls,
                            y_t_seq_ls,
                            y_pred_data_ls,
                            x_data_ls,
                            pred_score_ls,
                            save_name,
                        )

                        (
                            t_seq_ls,
                            y_t_seq_ls,
                            y_pred_data_ls,
                            x_data_ls,
                            pred_score_ls,
                        ) = ([], [], [], [], [])

                except (RuntimeError, ValueError) as e:
                    failed_batches += 1
                    self.logger.warning(
                        "Eval batch %d skipped (%s): %s",
                        i_batch,
                        type(e).__name__,
                        e,
                    )
                    # Free VRAM before the next batch so one OOM does not
                    # cascade into all remaining batches.
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue

                # Durable incremental checkpoint: flush the accumulated metrics
                # to the CSV right after this scene/batch completes, so a crash
                # cannot lose everything that was evaluated before it.
                self._flush_eval_csv(
                    performance,
                    performance_joint,
                    num_trajs,
                    status,
                    failed_batches=failed_batches,
                    partial=True,
                )

            # final durable flush of the aggregated totals
            self._flush_eval_csv(
                performance,
                performance_joint,
                num_trajs,
                status,
                failed_batches=failed_batches,
                partial=False,
            )

        if use_cuda_timing:
            end.record()
            torch.cuda.synchronize()
            total_runtime_ms = start.elapsed_time(end)
        else:
            total_runtime_ms = (_time.perf_counter() - wall_start) * 1000.0
        scenes = len(dl.dataset) if len(dl.dataset) else 1
        self.logger.info(f"Total runtime: {total_runtime_ms:5f} ms")
        self.logger.info(f"Runtime per scene: {total_runtime_ms / scenes:5f} ms")
        self.logger.info(f"Number of scenes: {dl.dataset}")
        if num_trajs == 0:
            # Every batch failed: avoid dividing by zero in the metric logs and
            # surface the failure instead of returning NaNs.
            self.logger.warning(
                "Evaluation recorded 0 trajectories (%d/%d batches failed); skipping metric logging.",
                failed_batches,
                len(dl),
            )
            return fut_traj_gt, performance, num_trajs
        cur_epoch = self.step // (
            self.train_num_steps // self.cfg.OPTIMIZATION.NUM_EPOCHS
        )
        if not testing_mode:
            self.logger.info(
                f"{self.step}/{self.train_num_steps}, running inference on {num_trajs} agents (trajectories)"
            )
            for time in range(4):
                if self.tb_log:
                    self.tb_log.add_scalar(
                        f"eval_{status}/ADE_min_{time+1}s",
                        performance["ADE_min"][time] / num_trajs,
                        cur_epoch,
                    )
                    self.tb_log.add_scalar(
                        f"eval_{status}/FDE_min_{time+1}s",
                        performance["FDE_min"][time] / num_trajs,
                        cur_epoch,
                    )
                    self.tb_log.add_scalar(
                        f"eval_{status}/ADE_avg_{time+1}s",
                        performance["ADE_avg"][time] / num_trajs,
                        cur_epoch,
                    )
                    self.tb_log.add_scalar(
                        f"eval_{status}/FDE_avg_{time+1}s",
                        performance["FDE_avg"][time] / num_trajs,
                        cur_epoch,
                    )
                    self.tb_log.add_scalar(
                        f"eval_{status}/JADE_min_{time+1}s",
                        performance_joint["JADE_min"][time] / num_trajs,
                        cur_epoch,
                    )
                    self.tb_log.add_scalar(
                        f"eval_{status}/JFDE_min_{time+1}s",
                        performance_joint["JFDE_min"][time] / num_trajs,
                        cur_epoch,
                    )
                    self.tb_log.add_scalar(
                        f"eval_{status}/JADE_avg_{time+1}s",
                        performance_joint["JADE_avg"][time] / num_trajs,
                        cur_epoch,
                    )
                    self.tb_log.add_scalar(
                        f"eval_{status}/JFDE_avg_{time+1}s",
                        performance_joint["JFDE_avg"][time] / num_trajs,
                        cur_epoch,
                    )

        # print out the performance
        for time in range(4):
            self.logger.info(
                "--ADE_min({:.1f}s): {:.7f}\t--FDE_min({:.1f}s): {:.7f}".format(
                    (time + 1) * factor_time,
                    performance["ADE_min"][time] / num_trajs,
                    time + 1,
                    performance["FDE_min"][time] / num_trajs,
                )
            )

        for time in range(4):
            self.logger.info(
                "--ADE_avg({:.1f}s): {:.7f}\t--FDE_avg({:.1f}s): {:.7f}".format(
                    time + 1,
                    performance["ADE_avg"][time] / num_trajs,
                    time + 1,
                    performance["FDE_avg"][time] / num_trajs,
                )
            )

        for time in range(4):
            self.logger.info(
                "--AVar({:.1f}s): {:.7f}\t--FVar({:.1f}s): {:.7f}".format(
                    time + 1,
                    performance["A_var"][time] / num_trajs,
                    time + 1,
                    performance["F_var"][time] / num_trajs,
                )
            )

        for time in range(4):
            self.logger.info(
                "--MASD({:.1f}s): {:.7f}".format(
                    time + 1, performance["MASD"][time] / num_trajs
                )
            )

        # print out the joint performance
        for time in range(4):
            self.logger.info(
                "--JADE_min({:.1f}s): {:.7f}\t--JFDE_min({:.1f}s): {:.7f}".format(
                    time + 1,
                    performance_joint["JADE_min"][time] / num_trajs,
                    time + 1,
                    performance_joint["JFDE_min"][time] / num_trajs,
                )
            )

        for time in range(4):
            self.logger.info(
                "--JADE_avg({:.1f}s): {:.7f}\t--JFDE_avg({:.1f}s): {:.7f}".format(
                    time + 1,
                    performance_joint["JADE_avg"][time] / num_trajs,
                    time + 1,
                    performance_joint["JFDE_avg"][time] / num_trajs,
                )
            )

        return fut_traj_gt, performance, num_trajs
