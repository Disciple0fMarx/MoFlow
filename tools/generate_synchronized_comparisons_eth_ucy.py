#!/usr/bin/env python3
"""Synchronized 4-panel qualitative comparison for ETH/UCY video-conditioning ablation.

Direct ETH/UCY equivalent of tools/generate_synchronized_comparisons.py.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import traceback
from collections import defaultdict
from pathlib import Path

from einops import rearrange

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 13,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "lines.linewidth": 1.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "standard",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from torch.utils.data import DataLoader

from data.dataloader_eth_ucy import ETHDataset, seq_collate_eth
from data.tu_clausthal_eth_ucy_parser import (TU_CLAUSTHAL_MAP,
                                              load_split_ranges,
                                              load_trajectories,
                                              window_trajectories)
from models.backbone_eth_ucy import ETHMotionTransformer
from models.flow_matching import FlowMatcher
from utils.config import Config
from utils.eth_ucy_geometry import (annotation_step,
                                    assert_pixel_frame_alignment,
                                    observed_frame_ids, scene_video_path,
                                    temporal_anchor_frame,
                                    video_index_for_frame)
from utils.eth_ucy_geometry import world_to_pixel as geo_world_to_pixel
from utils.norm_bounds import (NormBoundsError, apply_bounds_to_cfg,
                               bounds_from_cfg, load_norm_bounds_from_file,
                               load_norm_bounds_from_run,
                               resolve_run_dir_from_checkpoint)
from utils.normalization import unnormalize_min_max
from utils.video_reader import get_video_reader
from video_encoder.moflow_adapter import FrameFeatureLookup

# Optional Grad-CAM support
try:
    from tools import gradcam_eth as gcam_eth
    from tools.gradcam_eth import _apply_jet, _make_backbone, gradcam_pass
    _HAS_GCAM = True
except Exception:
    gcam_eth = None
    _HAS_GCAM = False

SCENES = ("eth", "hotel", "univ", "zara1", "zara2")
VARIANTS = ("off", "static", "full")
PANEL_TITLES = {
    "off": "off  ($z_{vid}=0$)",
    "static": "static  (fixed prior, $P=1$)",
    "full": "full  ($P=8$ frames)",
}
PRED_COLOR = "#d62728"

class NullLogger:
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass

def to_numpy(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().numpy()
    return np.array(x)

def infer_agents_from_ckpt(ckpt_path):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        sd = None
        if isinstance(ckpt, dict):
            for k in ["state_dict", "model_state_dict", "model", "ema_state_dict"]:
                if k in ckpt and isinstance(ckpt[k], dict):
                    sd = ckpt[k]
                    break
            if sd is None and not any(isinstance(v, dict) for v in ckpt.values()):
                sd = ckpt
        else: sd = ckpt
        if sd is None: return None
        for key in sd.keys():
            if 'agent_query_embedding.weight' in key: return int(sd[key].shape[0])
            if 'agent_order_embedding.weight' in key: return int(sd[key].shape[0])
    except: pass
    return None

def force_set_agents(cfg_m, agents):
    for fn in [lambda c,a:setattr(c.MODEL.CONTEXT_ENCODER,'AGENTS',a), lambda c,a:setattr(c,'AGENTS',a)]:
        try: fn(cfg_m,agents)
        except: pass

def _apply_run_bounds(cfg, run_dir=None, ckpt=None):
    """Load exact training bounds from a run artifact onto ``cfg`` (strict).

    Resolution order:
      1. a real training run directory (``norm_bounds.json`` / run YAML);
      2. a flat sidecar ``<ckpt_stem>_norm_bounds.json`` next to a copied
         checkpoint (used when the ``.run_dir`` marker is stale/missing);
      3. the checkpoint's parent run directory.
    Never falls back to ``[-1, 1]``.
    """
    if run_dir is not None and Path(run_dir).is_dir():
        bounds = load_norm_bounds_from_run(run_dir)
    elif ckpt is not None:
        sidecar = Path(ckpt).with_name(f"{Path(ckpt).stem}_norm_bounds.json")
        if sidecar.is_file():
            bounds = load_norm_bounds_from_file(sidecar)
        else:
            bounds = load_norm_bounds_from_run(resolve_run_dir_from_checkpoint(ckpt))
    else:
        raise NormBoundsError(
            "Cannot locate a training run directory for normalization bounds. "
            "Pass a checkpoint inside a run dir or provide a "
            "<ckpt_stem>_norm_bounds.json sidecar."
        )
    apply_bounds_to_cfg(cfg, bounds)
    return bounds


# FM keys that fm_eth.py stamps into the run YAML from its argparse defaults.
# With flat copied checkpoints (no local run directory) only the base cfg YAML
# is available and these keys are absent, so FlowMatcher.model_predictions
# raises AttributeError.  Fill them with the exact training defaults; values
# already present in a run config always take precedence.
_FM_TRAIN_DEFAULTS = {
    'fm_wrapper': 'direct',
    'fm_rew_sqrt': False,
    'fm_in_scaling': False,
    'tied_noise': False,
    'logit_norm_mean': -0.5,
    'logit_norm_std': 1.5,
}


def _ensure_fm_defaults(cfg):
    """Fill training-stamped FM keys missing from a base-only config."""
    for key, value in _FM_TRAIN_DEFAULTS.items():
        if cfg.get(key, None) is None:
            setattr(cfg, key, value)
    return cfg

def load_ckpt_flexible(ckpt_path, model):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = None
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model_state_dict", "model", "ema_state_dict"]:
            if k in ckpt and isinstance(ckpt[k], dict): sd = ckpt[k]; break
        if sd is None: sd = ckpt
    else: sd = ckpt
    from collections import OrderedDict
    nd = OrderedDict()
    for kk,vv in sd.items():
        kk2 = kk[7:] if kk.startswith("module.") else kk
        nd[kk2]=vv
    # no fragile reshaping: instantiate model from the correct run/checkpoint config so
    # embedding shapes (e.g. agent_query_embedding/agent_order_embedding) match natively.
    incompatible = model.load_state_dict(nd, strict=False)
    try:
        missing = getattr(incompatible, "missing_keys", [])
        unexpected = getattr(incompatible, "unexpected_keys", [])
        if missing or unexpected:
            print(f"[ckpt] loaded with missing={len(missing)} unexpected={len(unexpected)} (strict=False)")
    except Exception:
        pass
    return model

def find_checkpoint(scene, mode, cor_fm_root="results_eth_ucy/cor_fm", flat_dir="results_eth_ucy/loso_full_matrix/checkpoints"):
    flat = os.path.join(flat_dir, f"{scene}_{mode}.pt")
    if os.path.exists(flat):
        # The remote runner records the originating training run next to the
        # copied checkpoint so norm bounds/config stay strictly attributable.
        run_dir = None
        marker = Path(f"{flat}.run_dir")
        if marker.is_file():
            candidate = Path(marker.read_text(encoding="utf-8").strip())
            if candidate.is_dir():
                run_dir = str(candidate)
        return flat, run_dir
    vm = f"vm{mode}"
    import glob
    cands = []
    for pat in [os.path.join(cor_fm_root,f"*_{scene}_{vm}*"),os.path.join(cor_fm_root,f"*{scene}*{vm}*")]:
        cands.extend(glob.glob(pat))
    for c in cands:
        if os.path.isdir(c):
            bp=os.path.join(c,'models','checkpoint_best.pt'); lp=os.path.join(c,'models','checkpoint_last.pt')
            ck=bp if os.path.exists(bp) else (lp if os.path.exists(lp) else None)
            if ck: return ck,c
        elif c.endswith('.pt'): return c,None
    return None,None

def load_run_config(run_dir, default_cfg='cfg/eth_ucy/cor_fm.yml'):
    if run_dir and os.path.isdir(run_dir):
        for name in ['cor_fm_updated.yml','cor_fm.yml','config.yml']:
            p=os.path.join(run_dir,name)
            if os.path.exists(p): return p
            p2=os.path.join(run_dir,'code_backup',name)
            if os.path.exists(p2): return p2
    return default_cfg

def _decode_frame_from_video(video_path, frame_index, scene=None):
    """Decode an exact frame from ``video.avi`` (BGR, no offset, no clamping)."""
    reader = get_video_reader(video_path)
    if scene is None:
        for name, (_group, scene_dir) in TU_CLAUSTHAL_MAP.items():
            if Path(video_path).parent.name == scene_dir:
                scene = name
                break
    index = video_index_for_frame(scene, frame_index) if scene else int(frame_index)
    return reader.read(index, color="bgr")


def _resolve_scene_path(data_dir, scene):
    data_dir = Path(data_dir)
    if scene not in TU_CLAUSTHAL_MAP:
        raise ValueError(f"Unknown scene {scene}, valid: {sorted(set(TU_CLAUSTHAL_MAP.keys()))}")
    group, scene_dir = TU_CLAUSTHAL_MAP[scene]
    # nested TU-Clausthal layout
    nested = data_dir / group / scene_dir
    if nested.is_dir():
        return nested
    # compatibility: data_dir already points at group or scene_dir
    if (data_dir / scene_dir).is_dir():
        return data_dir / scene_dir
    if data_dir.name == group and (data_dir / scene_dir).is_dir():
        return data_dir / scene_dir
    raise FileNotFoundError(
        f"TU-Clausthal scene path not found for scene={scene} under external --data-dir={data_dir}. "
        f"Expected nested layout: {group}/{scene_dir} (e.g. /home/efrei_stage/Desktop/tu-clausthal/datasets/{group}/{scene_dir})."
    )


def _decode_scene_frame(data_dir, scene, frame_index):
    vpath = scene_video_path(data_dir, scene)
    frame_bgr = _decode_frame_from_video(vpath, int(frame_index), scene=scene)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _sample_start_frame_ids(ds, batch, chosen_bi):
    """Resolve the first observed frame id for a dataset sample."""
    try:
        fids = getattr(ds, 'frame_ids', None)
        if fids is not None and len(fids) > int(chosen_bi):
            return int(np.asarray(fids).reshape(-1)[int(chosen_bi)])
    except Exception:
        pass
    try:
        if isinstance(batch, dict) and 'index' in batch:
            idx = batch['index']
            if torch.is_tensor(idx):
                idx = int(idx.detach().cpu().reshape(-1)[0].item())
            else:
                idx = int(np.asarray(idx).reshape(-1)[0])
            fids = getattr(ds, 'frame_ids', None)
            if fids is not None and 0 <= idx < len(fids):
                return int(np.asarray(fids).reshape(-1)[idx])
    except Exception:
        pass
    raise ValueError(
        "Cannot resolve the start frame for this sample; refusing to guess a temporal anchor."
    )


def _anchor_frame_id(ds, batch, chosen_bi, cfg, data_dir, scene):
    """Final observed frame: start + (past_frames - 1) * scene annotation step."""
    start = _sample_start_frame_ids(ds, batch, chosen_bi)
    past = int(getattr(cfg, 'past_frames', 8) or 8)
    return temporal_anchor_frame(start, scene, past)


def find_ref_img(data_dir, scene, anchor_frame=None):
    frame = 0 if anchor_frame is None else int(anchor_frame)
    return f"video.avi#frame={max(0, frame)}"


def load_img(p, data_dir=None, scene=None, anchor_frame=None):
    if anchor_frame is not None and data_dir is not None and scene is not None:
        return _decode_scene_frame(data_dir, scene, anchor_frame)
    if isinstance(p, str) and p.startswith('video.avi#frame='):
        fi = int(p.split('=')[-1])
        if data_dir is not None and scene is not None:
            return _decode_scene_frame(data_dir, scene, fi)
    raise FileNotFoundError(
        f"Cannot resolve frame (path={p!r}, data_dir={data_dir}, scene={scene}); "
        "only native video.avi decoding is supported."
    )

def _audit_verified_world_to_pixel(pts_xy, H, scene, orig_size, target_res=None):
    """Delegate to the single authoritative world->pixel mapping.

    eth/hotel use ``(u, v) = (b, a)``; univ/zara1/zara2 use no swap plus the
    UCY optical-centre convention ``(a + W/2, H/2 - b)``.  Empirically verified
    against moving-pixel distance on all five scenes.
    """
    pts = np.asarray(pts_xy, dtype=np.float64)
    if pts.size == 0:
        return pts
    return geo_world_to_pixel(
        pts, H, scene=scene, orig_size=orig_size, target_res=target_res
    )


def world_to_pix_native(ds, pts, scene=None, target_res=None):
    if pts is None or ds is None:
        return None
    try:
        pts_arr = np.asarray(pts, dtype=float)
        if pts_arr.size == 0:
            return pts_arr
        if pts_arr.ndim >= 2 and pts_arr.shape[-1] > 2:
            pts_arr = pts_arr[..., :2]
        elif pts_arr.ndim == 1:
            pts_arr = pts_arr.reshape(-1, pts_arr.shape[-1] if pts_arr.ndim > 1 else 1)
            if pts_arr.shape[-1] < 2:
                return None
        original_shape = pts_arr.shape
        flat = pts_arr.reshape(-1, 2)
        sc = scene or getattr(ds, 'subset', None)
        H = None
        try:
            if hasattr(ds, 'scene_H') and sc in ds.scene_H:
                H = ds.scene_H[sc]
            elif hasattr(ds, 'H'):
                H = ds.H
        except Exception:
            H = None
        orig_size = getattr(ds, 'orig_res', (720, 576))
        try:
            if hasattr(ds, 'SCENE_RESOLUTIONS'):
                orig_size = ds.SCENE_RESOLUTIONS.get(sc, orig_size)
        except Exception:
            pass
        if H is not None:
            res = _audit_verified_world_to_pixel(flat, H, sc, orig_size, target_res=target_res)
        else:
            pts_t = torch.tensor(flat, dtype=torch.float32)
            try:
                res = ds.world_to_pixel(pts_t, scene=sc, target_res=target_res) if target_res is not None else ds.world_to_pixel(pts_t, scene=sc)
            except TypeError:
                res = ds.world_to_pixel(pts_t, scene=sc)
            if isinstance(res, torch.Tensor):
                res = res.detach().cpu().numpy()
        if res is None:
            return None
        res = np.asarray(res)
        if res.ndim == 2 and res.shape[1] >= 2:
            res = res[:, :2]
        if len(original_shape) > 2:
            res = res.reshape(original_shape[:-1] + (2,))
        return res
    except Exception as e:
        print(f'[viz] world_to_pixel failed: {e}')
        traceback.print_exc()
        return None

def ensure_2d_coords(arr):
    if arr is None: return None
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        if len(arr) >= 2:
            return arr.reshape(-1, 2)
        return None
    if arr.ndim == 2:
        if arr.shape[1] < 2:
            return None
        return arr[..., :2]
    if arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])
        if arr.shape[1] < 2: return None
        return arr[..., :2]
    return None


def _path_pixel_metrics(points, width=None, height=None):
    """Summarize one projected path for qualitative geometric verification."""
    p = ensure_2d_coords(points)
    if p is None or len(p) == 0:
        return None
    finite = bool(np.isfinite(p).all())
    out = {
        "finite": finite,
        "n_points": int(len(p)),
        "start_px": [float(p[0, 0]), float(p[0, 1])],
        "end_px": [float(p[-1, 0]), float(p[-1, 1])],
    }
    if width is not None and height is not None:
        in_bounds = (
            (p[:, 0] >= 0)
            & (p[:, 0] < float(width))
            & (p[:, 1] >= 0)
            & (p[:, 1] < float(height))
        )
        out["in_bounds_fraction"] = float(in_bounds.mean())
    return out


def shared_limits_eth(bundles, background, scene, ds_ref):
    arrays = []
    for b in bundles.values():
        arrays.extend([
            np.asarray(b['obs']).reshape(-1,2),
            np.asarray(b['gt']).reshape(-1,2),
            np.asarray(b['preds']).reshape(-1,2),
            np.asarray(b['best']).reshape(-1,2),
        ])
    pts = np.concatenate(arrays,axis=0)
    if background is not None and ds_ref is not None:
        lo,hi = pts.min(0), pts.max(0)
        margin=1.0
        x0,x1 = float(lo[0]-margin), float(hi[0]+margin)
        y0,y1 = float(lo[1]-margin), float(hi[1]+margin)
        # get image extent by projecting corners
        c1 = world_to_pix_native(ds_ref, np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]]), scene, target_res=(bg.shape[1],bg.shape[0]) if bg is not None else None)
        if c1 is not None and np.isfinite(c1).all():
            cx0,cx1=np.min(c1[:,0]),np.max(c1[:,0]); cy0,cy1=np.min(c1[:,1]),np.max(c1[:,1])
            return (cx0,cx1),(cy1,cy0)
    lo,hi = pts.min(0), pts.max(0); sp=np.maximum(hi-lo,1e-6); pad=0.08*sp
    return (lo[0]-pad[0],hi[0]+pad[0]),(lo[1]-pad[1],hi[1]+pad[1])

def _legend_handles():
    return [
        Line2D([0],[0],color='black',linestyle='--',linewidth=1.6,marker='o',markersize=3,label='Observed history'),
        Line2D([0],[0],color='green',linewidth=1.8,marker='o',markersize=3,label='Ground truth'),
        Line2D([0],[0],color=PRED_COLOR,linewidth=1.0,alpha=0.5,label='Predicted (K=20)'),
        Line2D([0],[0],color=PRED_COLOR,linewidth=2.6,label='Best-of-K (min-ADE)'),
    ]

def euler_sample(denoiser,cfg,x_data,num_frames,device,seed):
    K=int(getattr(cfg,'denoising_head_preds',20)); S=int(getattr(cfg,'sampling_steps',10))
    dt=1.0/S
    torch.manual_seed(seed); np.random.seed(seed)
    y_t=torch.randn((1,K,1,num_frames*2),device=device)
    for idx in range(S):
        cur_t=dt*idx; batched_t=torch.full((1,),float(cur_t),device=device)
        preds=denoiser.model_predictions(y_t,x_data,batched_t,flag_print=False)
        y_t=y_t+preds.pred_vel*dt
    return y_t

def best_of_k_eth(pred,gt,cfg,ds=None,init_pos=None):
    bounds = bounds_from_cfg(cfg, source="best_of_k_eth")
    fut_min, fut_max = bounds.fut_min, bounds.fut_max
    future_frames=int(getattr(cfg,'future_frames',12))
    gt_arr=to_numpy(gt)
    if gt_arr.ndim==4:  # [B,A,F,D] or [B,A,F*D]? normalize below
        if gt_arr.shape[-1]==future_frames*2:
            gt_m=rearrange(torch.tensor(gt_arr).float(),'b a (f d)->b a f d',f=future_frames)[0,...,:2]
        else:
            gt_m=torch.tensor(gt_arr[0,...,:future_frames,:2]).float()
    elif gt_arr.ndim==3:
        if gt_arr.shape[-1]==future_frames*2:
            gt_m=rearrange(torch.tensor(gt_arr).float(),'b (f d)->b f d',f=future_frames)[0,...,:2].unsqueeze(0)
        else:
            gt_m=torch.tensor(gt_arr[0,:future_frames,:2]).float().unsqueeze(0)
    else:
        gt_m=torch.tensor(gt_arr).float().reshape(-1,future_frames,2)
    # Ground truth is already raw metres (relative to the last observed pose).
    # Unnormalize predictions only.
    gt_t=gt_m  # [A,F,2]
    pred_arr=to_numpy(pred)
    pred_t=torch.tensor(pred_arr).float()
    if pred_t.ndim==4 and pred_t.shape[-1]==future_frames*2:
        pred_r=rearrange(pred_t,'b k a (f d)->b k a f d',f=future_frames)[...,:2]
    elif pred_t.ndim==4 and pred_t.shape[-1]==2:
        pred_r=pred_t  # [B,K,F,2] -> add agent dim
        if pred_r.shape[2] == future_frames:
            pred_r=pred_r.unsqueeze(2)
    elif pred_t.ndim==5 and pred_t.shape[-1]==2:
        pred_r=pred_t
    elif pred_t.ndim==3 and pred_t.shape[-1]==future_frames*2:
        pred_r=rearrange(pred_t,'b k (f d)->b k f d',f=future_frames)[...,:2].unsqueeze(2)
    else:
        pred_r=pred_t.reshape(pred_t.shape[0], pred_t.shape[1], -1, future_frames, 2)
    pred_r=unnormalize_min_max(pred_r,fut_min,fut_max,-1,1)
    # Convert relative to absolute by anchoring to each agent's last observed absolute position
    if init_pos is not None:
        init_a = np.asarray(init_pos)
        if init_a.ndim==1:
            init_a = init_a.reshape(1,2)
        init_t = torch.tensor(init_a, dtype=torch.float32)
        if init_t.ndim != 2 or init_t.shape[-1] != 2:
            raise ValueError(f"init_pos must be [A,2], got {tuple(init_t.shape)}")
        if init_t.shape[0] != gt_t.shape[0]:
            if init_t.shape[0] == 1:
                init_t = init_t.expand(gt_t.shape[0], 2)
            else:
                raise ValueError(
                    "init_pos agent count does not match ground truth: "
                    f"{init_t.shape[0]} vs {gt_t.shape[0]}"
                )
        # Keep gt_t as [A,F,2] and broadcast the anchor over K hypotheses.
        anchor = init_t.reshape(1, 1, gt_t.shape[0], 1, 2)
        gt_t = gt_t + init_t.reshape(gt_t.shape[0], 1, 2)
        pred_r = pred_r + anchor
    diff=pred_r[0]-gt_t.unsqueeze(0)  # [K,A,F,2]
    ade_k = torch.norm(diff, dim=-1).mean(-1)  # [K,A]
    ade_k = ade_k.mean(-1) if ade_k.ndim>1 else ade_k
    ade_min,bi=ade_k.min(0)
    return float(ade_min.detach().cpu().reshape(()).item()), int(bi.detach().cpu().reshape(()).item()), pred_r[0].detach().cpu(), gt_t.unsqueeze(0).detach().cpu()

def _draw_bundle_eth(ax,bundle,background,extent,ds_ref,scene,xlim,ylim):
    if background is not None and ds_ref is not None:
        ax.imshow(background,extent=extent,origin='upper',zorder=0,aspect='equal',interpolation='bilinear')
    obs_p=world_to_pix_native(ds_ref,bundle['obs'],scene,target_res=(w,h) if 'w' in locals() and bg is not None else None)
    if obs_p is not None and np.isfinite(obs_p).all(): ax.plot(obs_p[:,0],obs_p[:,1],'--',color='black',linewidth=1.6,marker='o',markersize=3,zorder=4)
    else:
        o=np.array(bundle['obs']).reshape(-1,2); ax.plot(o[:,0],o[:,1],'--',color='black',linewidth=1.6,zorder=4)
    for hyp in np.asarray(bundle['preds']):
        hp=world_to_pix_native(ds_ref,hyp,scene,target_res=(w,h) if 'w' in locals() and bg is not None else None)
        if hp is not None and np.isfinite(hp).all(): ax.plot(hp[:,0],hp[:,1],color=PRED_COLOR,alpha=0.12,zorder=2)
    best_p=world_to_pix_native(ds_ref,bundle['best'],scene)
    if best_p is not None and np.isfinite(best_p).all(): ax.plot(best_p[:,0],best_p[:,1],color=PRED_COLOR,linewidth=2.6,alpha=0.9,marker='o',markersize=3,zorder=5)
    gt_p=world_to_pix_native(ds_ref,bundle['gt'],scene)
    if gt_p is not None and np.isfinite(gt_p).all(): ax.plot(gt_p[:,0],gt_p[:,1],color='green',linewidth=1.8,marker='o',markersize=3,zorder=4)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)

def _draw_agent_crops(ax, agent_crops, scene_name=None):
    """Disabled for ETH/UCY synchronized comparisons: show full uncropped scene context (no agent zoom inset)."""
    return


def _path_length(points):
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if pts.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def _read_strategic_candidates(scene, metrics_csv, data_dir, past_frames, future_frames,
                               min_observed_path_m, min_future_path_m):
    metrics_path = Path(metrics_csv)
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Strategic selection metrics CSV not found: {metrics_path}")
    by_key = defaultdict(dict)
    with metrics_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("fold") != scene:
                continue
            try:
                window_id = int(row["window_id"])
                agent_id = int(float(row["agent_id"]))
                by_key[(window_id, agent_id)][row["mode"]] = (
                    float(row["ade_min"]),
                    float(row["fde_min"]),
                )
            except (KeyError, TypeError, ValueError):
                continue
    if not by_key:
        raise RuntimeError(f"No per-agent metrics found for scene={scene} in {metrics_path}")

    split_file = _REPO_ROOT / "data/eth_ucy/splits/tu_clausthal_splits.json"
    split_ranges = load_split_ranges(str(split_file))
    traj = load_trajectories(str(data_dir), scene)["traj"]
    windows, _start_frames, ped_ids = window_trajectories(
        traj,
        int(past_frames),
        int(future_frames),
        [split_ranges[scene]["test"]],
    )

    candidates = []
    for (window_id, agent_id), modes in by_key.items():
        if set(modes) != set(VARIANTS):
            continue
        if window_id < 0 or window_id >= len(windows):
            continue
        if int(ped_ids[window_id]) != int(agent_id):
            continue
        ade_off = modes["off"][0]
        ade_static = modes["static"][0]
        ade_full = modes["full"][0]
        margin = min(ade_off, ade_static) - ade_full
        if not (ade_full < ade_static and ade_full < ade_off and margin > 0.0):
            continue
        seq = np.asarray(windows[window_id], dtype=float)
        observed = seq[:int(past_frames)]
        future = seq[int(past_frames):int(past_frames) + int(future_frames)]
        observed_path = _path_length(observed)
        observed_disp = float(np.linalg.norm(observed[-1] - observed[0])) if len(observed) >= 2 else 0.0
        future_path = _path_length(future)
        if (
            observed_path < float(min_observed_path_m)
            or observed_disp < 0.5
            or future_path < float(min_future_path_m)
        ):
            continue
        candidates.append({
            "scene": scene,
            "window_idx": int(window_id),
            "agent_id": int(agent_id),
            "rank": None,
            "rule": "best_full_gain_over_static_and_off",
            "margin_m": float(margin),
            "ade_off_m": float(ade_off),
            "ade_static_m": float(ade_static),
            "ade_full_m": float(ade_full),
            "fde_off_m": float(modes["off"][1]),
            "fde_static_m": float(modes["static"][1]),
            "fde_full_m": float(modes["full"][1]),
            "observed_path_m": float(observed_path),
            "observed_disp_m": float(observed_disp),
            "future_path_m": float(future_path),
            "metrics_csv": str(metrics_path),
        })
    candidates.sort(key=lambda c: (-c["margin_m"], c["ade_full_m"], c["window_idx"], c["agent_id"]))
    for rank, candidate in enumerate(candidates, start=1):
        candidate["rank"] = rank
    if not candidates:
        raise RuntimeError(
            f"No candidates for {scene} satisfy strict full-gain and path-length filters "
            f"in {metrics_path}"
        )
    return candidates


def _ordered_candidates_by_agent(candidates):
    seen_agents = set()
    ordered = []
    for candidate in candidates:
        agent_id = int(candidate["agent_id"])
        if agent_id in seen_agents:
            continue
        seen_agents.add(agent_id)
        ordered.append(candidate)
    return ordered


def _write_verification(path, verification):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(verification, indent=2, sort_keys=True))


def _safe_float(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _summary_row(scene, gallery_rank, candidate, verification, png_path, json_path, attempts):
    anchor = verification.get("observed_anchor", {})
    gradcam = verification.get("gradcam", {})
    cam_stats = gradcam.get("cam_stats", {})
    alpha_stats = gradcam.get("alpha_stats", {})
    geometry = gradcam.get("geometry", {})
    modes = verification.get("modes", {})
    ade_off = _safe_float((modes.get("off") or {}).get("ade_min_m"), candidate["ade_off_m"])
    ade_static = _safe_float((modes.get("static") or {}).get("ade_min_m"), candidate["ade_static_m"])
    ade_full = _safe_float((modes.get("full") or {}).get("ade_min_m"), candidate["ade_full_m"])
    window = int(candidate["window_idx"])
    return {
        "scene": scene,
        "gallery_rank": int(gallery_rank),
        "source_rank": int(candidate.get("rank") or 0),
        "window_idx": window,
        "agent_id": int(candidate["agent_id"]),
        "ade_off_m": ade_off,
        "ade_static_m": ade_static,
        "ade_full_m": ade_full,
        "gain_vs_static_m": ade_static - ade_full,
        "gain_vs_off_m": ade_off - ade_full,
        "margin_m": min(ade_off, ade_static) - ade_full,
        "fde_off_m": _safe_float((modes.get("off") or {}).get("fde_min_m"), candidate.get("fde_off_m")),
        "fde_static_m": _safe_float((modes.get("static") or {}).get("fde_min_m"), candidate.get("fde_static_m")),
        "fde_full_m": _safe_float((modes.get("full") or {}).get("fde_min_m"), candidate.get("fde_full_m")),
        "observed_path_m": _safe_float(candidate.get("observed_path_m")),
        "observed_disp_m": _safe_float(candidate.get("observed_disp_m")),
        "future_path_m": _safe_float(candidate.get("future_path_m")),
        "anchor_frame": int(verification.get("anchor_frame") or 0),
        "observed_anchor_median_px": _safe_float(anchor.get("median_px")),
        "frac_within_10px": _safe_float(anchor.get("frac_within_10px")),
        "gradcam_status": gradcam.get("status", "unknown"),
        "gradcam_score": _safe_float(gradcam.get("score")),
        "gradcam_best_idx": int(gradcam.get("best_idx", -1) or -1),
        "cam_min": _safe_float(cam_stats.get("min")),
        "cam_max": _safe_float(cam_stats.get("max")),
        "cam_mean": _safe_float(cam_stats.get("mean")),
        "cam_std": _safe_float(cam_stats.get("std")),
        "cam_p95": _safe_float(cam_stats.get("p95")),
        "cam_p99": _safe_float(cam_stats.get("p99")),
        "cam_frac_zero": _safe_float(cam_stats.get("frac_zero")),
        "cam_peak_frac": _safe_float(cam_stats.get("peak_frac")),
        "alpha_abs_mean": _safe_float(alpha_stats.get("abs_mean")),
        "alpha_abs_max": _safe_float(alpha_stats.get("abs_max")),
        "alpha_frac_near_zero": _safe_float(alpha_stats.get("frac_near_zero")),
        "cam_input_shape": ";".join(str(int(v)) for v in gradcam.get("cam_shape", [])),
        "inverse_rect_xyxy_native": ";".join(
            str(int(v)) for v in geometry.get("inverse_rect_xyxy_native", [])
        ),
        "attempts": int(attempts),
        "png_path": str(png_path),
        "json_path": str(json_path),
    }


def _finalize_panel(ax, width, height):
    ax.set_xlim(0, float(width))
    ax.set_ylim(float(height), 0)
    ax.set_box_aspect(float(height) / float(width))
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")
    ax.tick_params(labelsize=8)


def _gradcam_native_overlay(frame_rgb, cam2d, preprocess, alpha=0.4):
    from PIL import Image
    from torchvision import transforms

    height, width = frame_rgb.shape[:2]
    resize_t = None
    crop_t = None
    for transform in preprocess.transforms:
        if isinstance(transform, transforms.Resize):
            resize_t = transform
        elif isinstance(transform, transforms.CenterCrop):
            crop_t = transform

    cam_arr = np.asarray(cam2d, dtype=np.float32)
    mask = np.ones((height, width, 1), dtype=np.float32)
    resized_size = None
    if resize_t is not None:
        rsize = resize_t.size
        resized_size = [int(rsize), int(rsize)] if isinstance(rsize, int) else [int(v) for v in rsize]

    if crop_t is None:
        # Full-frame preprocessing: the network saw the whole aspect-preserved
        # frame, so the CAM maps directly onto the native image rectangle.
        cam_canvas = cv2.resize(
            cam_arr, (width, height), interpolation=cv2.INTER_LINEAR
        )
        x0, y0, x1, y1 = 0, 0, width, height
        geometry = {
            "native_shape": [int(height), int(width)],
            "preprocess_profile": "full_frame",
            "resized_size": resized_size,
            "center_crop_size": None,
            "center_crop_xyxy_in_resized": None,
            "inverse_rect_xyxy_native": [int(x0), int(y0), int(x1), int(y1)],
            "cam_input_shape": [int(cam_arr.shape[0]), int(cam_arr.shape[1])],
            "overlay_alpha": float(alpha),
        }
    else:
        if resize_t is None:
            raise RuntimeError(
                "Grad-CAM preprocess must contain a Resize transform"
            )
        pil = Image.fromarray(frame_rgb)
        resized = transforms.Resize(resize_t.size)(pil)
        resized_w, resized_h = resized.size
        crop_size = crop_t.size
        crop_w, crop_h = (
            (crop_size, crop_size) if isinstance(crop_size, int) else crop_size
        )
        left = (resized_w - crop_w) // 2
        top = (resized_h - crop_h) // 2
        x0 = int(round(left * width / resized_w))
        y0 = int(round(top * height / resized_h))
        x1 = int(round((left + crop_w) * width / resized_w))
        y1 = int(round((top + crop_h) * height / resized_h))
        x1 = min(width, max(x0 + 1, x1))
        y1 = min(height, max(y0 + 1, y1))

        cam_crop = cv2.resize(
            cam_arr, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR
        )
        cam_rect = cv2.resize(
            cam_crop, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR
        )
        cam_canvas = np.zeros((height, width), dtype=np.float32)
        cam_canvas[y0:y1, x0:x1] = cam_rect
        mask = np.zeros((height, width, 1), dtype=np.float32)
        mask[y0:y1, x0:x1] = 1.0
        geometry = {
            "native_shape": [int(height), int(width)],
            "preprocess_profile": "centercrop",
            "resized_size": resized_size,
            "center_crop_size": [int(crop_w), int(crop_h)],
            "center_crop_xyxy_in_resized": [
                int(left),
                int(top),
                int(left + crop_w),
                int(top + crop_h),
            ],
            "inverse_rect_xyxy_native": [int(x0), int(y0), int(x1), int(y1)],
            "cam_input_shape": [int(cam_arr.shape[0]), int(cam_arr.shape[1])],
            "overlay_alpha": float(alpha),
        }

    heat_rgb, _ = _apply_jet(cam_canvas, float(alpha))
    base = np.asarray(frame_rgb, dtype=np.float32) / 255.0
    overlay = np.clip(
        (1.0 - float(alpha) * mask) * base + float(alpha) * mask * heat_rgb,
        0.0,
        1.0,
    )
    return (overlay * 255.0).astype(np.uint8), geometry

def _candidate_verification(verification, require_gradcam):
    reasons = []
    if not verification:
        return False, ["no verification returned"]
    modes = verification.get("modes", {})
    if any(mode not in modes for mode in VARIANTS):
        reasons.append("missing off/static/full mode metrics")
    else:
        ades = {mode: modes[mode].get("ade_min_m") for mode in VARIANTS}
        if any(ade is None or not np.isfinite(float(ade)) for ade in ades.values()):
            reasons.append("non-finite ADE_min")
        else:
            if not float(ades["full"]) < float(ades["static"]):
                reasons.append("ADE_full >= ADE_static")
            if not float(ades["full"]) < float(ades["off"]):
                reasons.append("ADE_full >= ADE_off")
    anchor = verification.get("observed_anchor", {})
    if float(anchor.get("frac_within_10px") or 0.0) != 1.0:
        reasons.append("observed_anchor.frac_within_10px != 1.0")
    panels = verification.get("panel_geometry", [])
    if len(panels) != 4:
        reasons.append(f"expected 4 panel geometries, got {len(panels)}")
    else:
        expected_extent = [0.0, float(verification.get("background_shape", [0, 0])[1]),
                           float(verification.get("background_shape", [0, 0])[0]), 0.0]
        for panel in panels:
            if [float(v) for v in panel.get("extent", [])] != expected_extent:
                reasons.append(f"panel {panel.get('index')} extent mismatch")
            if [float(v) for v in panel.get("xlim", [])] != [0.0, expected_extent[1]]:
                reasons.append(f"panel {panel.get('index')} xlim mismatch")
            if [float(v) for v in panel.get("ylim", [])] != [expected_extent[2], 0.0]:
                reasons.append(f"panel {panel.get('index')} ylim mismatch")
            if panel.get("xlabel") != "x [px]" or panel.get("ylabel") != "y [px]":
                reasons.append(f"panel {panel.get('index')} axis labels mismatch")
    gradcam = verification.get("gradcam", {})
    if require_gradcam and gradcam.get("status") != "ok":
        reasons.append(f"Grad-CAM status={gradcam.get('status')}")
    return (not reasons), reasons


def _resolve_dataset_agents(ckpt_path, cfg_m, batch, ds_fallback):
    ac = infer_agents_from_ckpt(ckpt_path)
    if ac is not None:
        return int(ac)
    try:
        po = batch.get('past_traj_original_scale') if isinstance(batch, dict) else None
        if po is not None and torch.is_tensor(po):
            if po.ndim == 4:
                return int(po.shape[1])
            if po.ndim == 3:
                return int(po.shape[0])
    except Exception:
        pass
    try:
        return int(getattr(ds_fallback, 'past_traj_original_scale').shape[1])
    except Exception:
        return int(getattr(cfg_m.MODEL.CONTEXT_ENCODER, 'AGENTS', 2))


def _dry_run_mode_dataset(
    scene, mode, data_dir, base_cfg_path, device, features_root=None
):
    cfg = Config(base_cfg_path, f"dry_{scene}_{mode}")
    cfg.device = device
    cfg.data_norm = "original"
    try:
        cfg.MODEL.CONTEXT_ENCODER.VIDEO_MODE = mode
        cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO = mode != "off"
        if features_root:
            cfg.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT = features_root
    except Exception:
        traceback.print_exc()
    ds = ETHDataset(
        cfg=cfg,
        training=False,
        data_dir=data_dir,
        subset=scene,
        rotate_time_frame=0,
        type="original",
        video_mode=mode,
    )
    return cfg, ds


def _batch_at(ds, chosen_bi):
    loader = DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=seq_collate_eth
    )
    batch = None
    for _ in range(int(chosen_bi) + 1):
        batch = next(iter(loader))
    if batch is None:
        raise RuntimeError(f"Cannot load batch {chosen_bi} for dry run")
    return batch


def _anchor_overlay_metric(data_dir, scene, anchor_fid, world_xy, ds_ref, bg_shape):
    prev_fid = max(0, int(anchor_fid) - annotation_step(scene))
    curr = _decode_scene_frame(data_dir, scene, int(anchor_fid))
    prev = _decode_scene_frame(data_dir, scene, prev_fid)
    diff = cv2.absdiff(
        cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(curr, cv2.COLOR_RGB2GRAY),
    )
    mask = cv2.dilate((diff > 25).astype(np.uint8), np.ones((5, 5), np.uint8))
    ys, xs = np.nonzero(mask)
    px = world_to_pix_native(
        ds_ref, world_xy, scene, target_res=(bg_shape[1], bg_shape[0])
    )
    px = ensure_2d_coords(px)
    finite = px is not None and np.isfinite(px).all()
    if not finite or len(xs) == 0:
        return {
            "finite": bool(finite),
            "moving_pixels": int(len(xs)),
            "median_px": None,
            "frac_within_10px": None,
        }
    d = np.sqrt(
        (px[:, 0, None] - xs[None, :]) ** 2 + (px[:, 1, None] - ys[None, :]) ** 2
    ).min(axis=1)
    width, height = bg_shape[1], bg_shape[0]
    in_bounds = (
        (px[:, 0] >= 0) & (px[:, 0] < width) & (px[:, 1] >= 0) & (px[:, 1] < height)
    )
    return {
        "finite": True,
        "moving_pixels": int(len(xs)),
        "median_px": float(np.median(d)),
        "frac_within_10px": float((d < 10.0).mean()),
        "in_bounds_fraction": float(in_bounds.mean()),
        "anchor_frame": int(anchor_fid),
        "previous_frame": int(prev_fid),
        "background_shape": [int(bg_shape[0]), int(bg_shape[1])],
    }


def _render_dry_run_alignment(
    scene, args, out_dir, data_dir, ds_ref, batch, chosen_bi, anchor_fid, bg, cfg_ref
):
    """Validate caches/overlays without model checkpoints and save a figure."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_fid = _sample_start_frame_ids(ds_ref, batch, chosen_bi)
    past = int(getattr(cfg_ref, "past_frames", 8) or 8)
    obs_raw = to_numpy(batch["past_traj_original_scale"])
    gt_raw = to_numpy(batch["fut_traj_original_scale"])
    obs_xy = obs_raw[0, ..., :2] if obs_raw.ndim >= 4 else obs_raw[..., :2]
    gt_rel = gt_raw[0, ..., :2] if gt_raw.ndim >= 4 else gt_raw[..., :2]
    # ``fut_traj_original_scale`` is relative to the last observed pose.  Anchor
    # it to that exact absolute world position before homography projection so
    # the green future polyline continues the black observed polyline.
    last_obs_world = np.asarray(obs_xy, dtype=float)[..., -1, :2]
    gt_xy = np.asarray(gt_rel, dtype=float) + np.expand_dims(last_obs_world, axis=-2)
    obs_flat = np.asarray(obs_xy).reshape(-1, 2)
    gt_flat = np.asarray(gt_xy).reshape(-1, 2)

    mode_reports = {}
    for mode in VARIANTS:
        cfg_m, ds_m = _dry_run_mode_dataset(
            scene,
            mode,
            data_dir,
            args.cfg,
            args.device,
            features_root=args.video_features_root,
        )
        batch_m = _batch_at(ds_m, chosen_bi)
        mode_start = _sample_start_frame_ids(ds_m, batch_m, chosen_bi)
        report = {
            "mode": mode,
            "start_frame": int(mode_start),
            "past_frames": int(getattr(cfg_m, "past_frames", 8)),
            "use_video": bool(getattr(ds_m, "use_video", False)),
        }
        if mode != "off":
            feats_root = getattr(
                cfg_m.MODEL.CONTEXT_ENCODER,
                "VIDEO_FEATURES_ROOT",
                "features/resnet18",
            )
            lookup = FrameFeatureLookup.from_root(feats_root, scene=scene)
            step = annotation_step(scene)
            frame_ids = observed_frame_ids(mode_start, scene, report["past_frames"])
            missing = [int(f) for f in frame_ids if int(f) not in lookup.frame_to_row]
            window = lookup.window(
                mode_start, report["past_frames"], stride=step, policy="nearest"
            )
            exact = all(int(f) in lookup.frame_to_row for f in frame_ids)
            z = to_numpy(batch_m.get("z_video_global"))
            if z is None:
                raise RuntimeError(f"{scene}/{mode}: dataset did not emit z_video_global")
            z = z[0]
            if z.shape != window.shape:
                raise RuntimeError(
                    f"{scene}/{mode}: z_video_global shape {z.shape} != lookup {window.shape}"
                )
            if not np.isfinite(z).all():
                raise RuntimeError(f"{scene}/{mode}: non-finite z_video_global")
            if mode == "full":
                if not np.allclose(z, window, atol=1e-6):
                    raise RuntimeError(
                        f"{scene}/{mode}: z_video_global does not match exact frame lookup"
                    )
            else:
                ids = lookup.sorted_frame_ids
                sample = ids[:: max(1, ids.size // 8)][:8]
                static = np.stack(
                    [lookup(int(f)) for f in sample], axis=0
                ).mean(axis=0)
                expected = np.repeat(static[None, :], z.shape[0], axis=0)
                if not np.allclose(z, expected, atol=1e-6):
                    raise RuntimeError(
                        f"{scene}/{mode}: z_video_global does not match cached static mean"
                    )
            report.update(
                {
                    "cache_root": str(feats_root),
                    "observed_frame_ids": [int(f) for f in frame_ids],
                    "frame_ids_exact": bool(exact),
                    "missing_frame_ids": missing,
                    "features_shape": list(z.shape),
                    "features_finite": bool(np.isfinite(z).all()),
                    "features_nonzero": bool(np.abs(z).sum() > 0),
                    "timesteps_identical": bool(
                        np.allclose(z, np.repeat(z[:1], z.shape[0], axis=0), atol=1e-6)
                    ),
                }
            )
        mode_reports[mode] = report

    anchor_world = np.asarray(obs_xy).reshape(-1, np.asarray(obs_xy).shape[-1])[
        -1, :2
    ].reshape(1, 2)
    alignment = _anchor_overlay_metric(
        data_dir, scene, anchor_fid, anchor_world, ds_ref, bg.shape
    )

    width, height = bg.shape[1], bg.shape[0]
    obs_p = ensure_2d_coords(
        world_to_pix_native(ds_ref, obs_flat, scene, target_res=(width, height))
    )
    gt_p = ensure_2d_coords(
        world_to_pix_native(ds_ref, gt_flat, scene, target_res=(width, height))
    )
    if obs_p is None or gt_p is None or not np.isfinite(obs_p).all():
        raise RuntimeError(f"{scene}: projection produced non-finite overlay points")

    obs_last_p = ensure_2d_coords(
        world_to_pix_native(
            ds_ref, last_obs_world, scene, target_res=(width, height)
        )
    )
    gt_first_p = ensure_2d_coords(
        world_to_pix_native(
            ds_ref, np.asarray(gt_xy)[..., 0, :], scene, target_res=(width, height)
        )
    )
    if obs_last_p is None or gt_first_p is None:
        raise RuntimeError(f"{scene}: could not project future-continuity anchors")
    continuity_gap = np.linalg.norm(
        np.asarray(gt_first_p) - np.asarray(obs_last_p), axis=-1
    )
    world_gap = np.linalg.norm(
        np.asarray(gt_xy, dtype=float)[..., 0, :]
        - np.asarray(last_obs_world, dtype=float),
        axis=-1,
    )
    future_continuity = {
        "anchor": "last_observed_absolute_world",
        "gap_px_median": float(np.median(continuity_gap)),
        "gap_px_max": float(np.max(continuity_gap)),
        "gap_px_limit": 250.0,
        "world_gap_m_median": float(np.median(world_gap)),
        "world_gap_m_max": float(np.max(world_gap)),
        "agents": int(np.asarray(continuity_gap).size),
    }
    if (
        not np.isfinite(continuity_gap).all()
        or not np.isfinite(world_gap).all()
        or future_continuity["gap_px_max"] > future_continuity["gap_px_limit"]
    ):
        raise RuntimeError(
            f"{scene}: future trajectory is detached from the observed history "
            f"(max gap {future_continuity['gap_px_max']:.1f}px)"
        )

    fig, axes = plt.subplots(1, 4, figsize=(22.0, 5.6))
    extent = (0, width, height, 0)
    for ax, mode in zip(axes[:3], VARIANTS):
        ax.imshow(bg, extent=extent, origin="upper", zorder=0, aspect="equal")
        ax.plot(
            obs_p[:, 0],
            obs_p[:, 1],
            "--",
            color="black",
            linewidth=1.6,
            marker="o",
            markersize=3,
            zorder=4,
        )
        ax.plot(
            gt_p[:, 0],
            gt_p[:, 1],
            color="green",
            linewidth=1.8,
            marker="o",
            markersize=3,
            zorder=4,
        )
        ap = ensure_2d_coords(
            world_to_pix_native(
                ds_ref, anchor_world, scene, target_res=(width, height)
            )
        )
        if ap is not None:
            ax.plot(
                ap[:, 0],
                ap[:, 1],
                "x",
                color="blue",
                markersize=10,
                mew=2.2,
                zorder=6,
            )
        rep = mode_reports[mode]
        cache_txt = (
            "no cache"
            if mode == "off"
            else f"frames={rep['features_shape'][0]} exact={rep['frame_ids_exact']}"
        )
        ax.set_title(f"{mode} | {cache_txt}")
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_xlabel("x [px]")
        ax.set_ylabel("y [px]")
        assert_pixel_frame_alignment(obs_p, gt_p, obs_p)
    axes[3].axis("off")
    report = {
        "scene": scene,
        "dry_run": True,
        "start_frame": int(start_fid),
        "anchor_frame": int(anchor_fid),
        "background_frame": int(anchor_fid),
        "background_video": str(scene_video_path(data_dir, scene)),
        "modes": mode_reports,
        "alignment": alignment,
        "future_continuity": future_continuity,
        "overlay_points": {
            "observed": int(len(obs_p)),
            "future": int(len(gt_p)),
            "obs_finite": bool(np.isfinite(obs_p).all()),
            "gt_finite": bool(np.isfinite(gt_p).all()),
        },
    }
    axes[3].text(
        0.0,
        0.98,
        json.dumps(report, indent=2, sort_keys=True)[:4000],
        family="monospace",
        fontsize=7,
        va="top",
    )
    fig.tight_layout()
    png_path = out_dir / f"{scene}_synchronized_comparison_dry_run.png"
    json_path = out_dir / f"{scene}_synchronized_comparison_dry_run.json"
    fig.savefig(png_path, dpi=220, bbox_inches=None)
    plt.close(fig)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    print(f"[dry-run] {scene}: saved {png_path} and {json_path}", flush=True)
    print(f"[dry-run] {scene}: alignment={alignment}", flush=True)


def render_scene_eth(scene,args,out_dir,data_dir,device):
    if getattr(args, "dry_run", False):
        return _render_scene_one(scene, args, out_dir, data_dir, device, None, None)

    rule = getattr(args, "selection_rule", "best_full_gain_over_static_and_off")
    if rule != "best_full_gain_over_static_and_off":
        raise ValueError(f"Unsupported selection rule: {rule}")
    cfg_ref = Config(args.cfg, f"select_{scene}")
    candidates = _read_strategic_candidates(
        scene,
        args.metrics_csv,
        data_dir,
        cfg_ref.past_frames,
        cfg_ref.future_frames,
        args.min_observed_path_m,
        args.min_future_path_m,
    )
    if getattr(args, "window_id", None) is not None:
        candidates = [c for c in candidates if c["window_idx"] == int(args.window_id)]
    if not candidates:
        raise RuntimeError(f"No eligible candidates for {scene} after --window-id filtering")

    top_k = max(1, int(getattr(args, "top_k_candidates", 1)))
    min_sep = max(1, int(getattr(args, "min_window_sep", 5)))
    rank_idx = getattr(args, "rank_idx", None)
    distinct_pool = _ordered_candidates_by_agent(candidates)
    if rank_idx is not None:
        rank_idx = int(rank_idx)
        if rank_idx < 1 or rank_idx > len(distinct_pool):
            raise RuntimeError(
                f"{scene}: --rank-idx {rank_idx} out of range for {len(distinct_pool)} distinct-agent candidates"
            )
        pools = [distinct_pool[rank_idx - 1:rank_idx]]
        top_k = 1
    else:
        pools = [distinct_pool, candidates]

    accepted = []
    attempted = set()
    failures = []
    for pool in pools:
        if len(accepted) >= top_k:
            break
        for candidate in pool:
            window_idx = int(candidate["window_idx"])
            key = (window_idx, int(candidate["agent_id"]))
            if key in attempted:
                continue
            if any(
                abs(window_idx - int(item["candidate"]["window_idx"])) < min_sep
                for item in accepted
            ):
                continue
            attempted.add(key)
            gallery_rank = int(rank_idx) if rank_idx is not None else len(accepted) + 1
            stem = (
                f"{scene}_rank{gallery_rank}_win{window_idx}"
                if top_k > 1 or rank_idx is not None
                else f"{scene}_synchronized_comparison"
            )
            print(
                f"[ETH-UCY] {scene}: trying gallery_rank={gallery_rank} source_rank={candidate['rank']} "
                f"window={window_idx} agent={candidate['agent_id']} margin={candidate['margin_m']:.6f}",
                flush=True,
            )
            scene_args = argparse.Namespace(**vars(args))
            scene_args.output_stem = stem
            try:
                verification = _render_scene_one(
                    scene, scene_args, out_dir, data_dir, device, window_idx, candidate
                )
            except Exception as exc:
                traceback.print_exc()
                failures.append(
                    {
                        "gallery_rank": gallery_rank,
                        "source_rank": candidate["rank"],
                        "window_idx": window_idx,
                        "error": str(exc),
                    }
                )
                continue
            ok, reasons = _candidate_verification(
                verification, getattr(args, "require_gradcam", False)
            )
            if not ok:
                failures.append(
                    {
                        "gallery_rank": gallery_rank,
                        "source_rank": candidate["rank"],
                        "window_idx": window_idx,
                        "reasons": reasons,
                    }
                )
                continue
            verification["gallery_rank"] = int(gallery_rank)
            if verification.get("selection") is not None:
                verification["selection"]["gallery_rank"] = int(gallery_rank)
            output_files = verification.get("output_files", {})
            json_path = Path(output_files.get("json") or out_dir / f"{stem}.json")
            _write_verification(json_path, verification)
            accepted.append(
                {
                    "scene": scene,
                    "gallery_rank": int(gallery_rank),
                    "candidate": candidate,
                    "verification": verification,
                    "attempts": len(attempted),
                }
            )
            print(
                f"[ETH-UCY] {scene}: accepted rank={gallery_rank} window={window_idx} "
                f"agent={candidate['agent_id']} source_rank={candidate['rank']} "
                f"margin={candidate['margin_m']:.6f}",
                flush=True,
            )
            if len(accepted) >= top_k:
                break

    if len(accepted) < top_k:
        raise RuntimeError(f"{scene}: only {len(accepted)}/{top_k} candidates verified: {failures}")
    if top_k == 1 and rank_idx is None:
        return accepted[0]["verification"]
    return accepted


def _render_scene_one(scene,args,out_dir,data_dir,device,chosen_bi=None,selection_info=None):
    cfg_ref=Config(args.cfg,f'sync_{scene}'); cfg_ref.device=device
    # Reference dataset is used for geometry/frame ids only; keep raw metres.
    cfg_ref.data_norm='original'
    ds_ref=ETHDataset(cfg=cfg_ref,training=False,data_dir=data_dir,subset=scene,rotate_time_frame=0,type='original',video_mode='full')
    loader=DataLoader(ds_ref,batch_size=1,shuffle=False,num_workers=0,collate_fn=seq_collate_eth)
    batch=None
    chosen_bi = int(chosen_bi) if chosen_bi is not None else int(args.batch_idx)
    if selection_info is None and getattr(args, 'batch_idx', 0) == 0:
        # scan for valid window with motion
        for bi in range(min(500,len(ds_ref))):
            try:
                it=iter(loader)
                for _ in range(bi+1): batch=next(it)
                po=batch.get('past_traj_original_scale')
                if po is not None and torch.is_tensor(po):
                    po_n = po.detach().cpu().numpy()
                    if po_n.shape[1]>0 and po_n.reshape(-1,2).std()>1e-6:
                        chosen_bi = bi
                        break
            except Exception:
                traceback.print_exc()
                continue
    args.batch_idx = chosen_bi
    # reload batch at chosen_bi
    try:
        it=iter(loader)
        for _ in range(chosen_bi+1): batch=next(it)
    except Exception:
        traceback.print_exc()
    if batch is None: print(f'[ETH-UCY] {scene}: no valid batch'); return
    anchor_fid = _anchor_frame_id(ds_ref, batch, chosen_bi, cfg_ref, data_dir, scene)
    bg = load_img(None, data_dir=data_dir, scene=scene, anchor_frame=anchor_fid)
    if getattr(args, "dry_run", False):
        _render_dry_run_alignment(
            scene,
            args,
            out_dir,
            data_dir,
            ds_ref,
            batch,
            chosen_bi,
            anchor_fid,
            bg,
            cfg_ref,
        )
        return
    bundles={}
    for mode in VARIANTS:
        ckpt,run_dir=find_checkpoint(scene,mode,args.cor_fm_root,args.ckpt_dir)
        if not ckpt: print(f'  SKIP {scene}/{mode} missing'); continue
        # Build config from the run that produced this checkpoint so embedding shapes match natively.
        cfg_path=load_run_config(run_dir,args.cfg); cfg_m=Config(cfg_path,f'sync_{scene}_{mode}'); cfg_m.device=device
        _ensure_fm_defaults(cfg_m)
        _apply_run_bounds(cfg_m, run_dir=run_dir, ckpt=ckpt)
        try:
            cfg_m.MODEL.CONTEXT_ENCODER.VIDEO_MODE=mode
            cfg_m.MODEL.CONTEXT_ENCODER.USE_VIDEO=(mode!='off')
            cfg_m.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT=args.video_features_root
        except: pass
        ac=_resolve_dataset_agents(ckpt,cfg_m,batch,ds_ref)
        force_set_agents(cfg_m,ac)
        # Variant conditioning isolation: load per-mode dataset/batch
        ds_m=ETHDataset(cfg=cfg_m,training=False,data_dir=data_dir,subset=scene,rotate_time_frame=0,type='original',video_mode=mode)
        loader_m=DataLoader(ds_m,batch_size=1,shuffle=False,num_workers=0,collate_fn=seq_collate_eth)
        it_m=iter(loader_m); batch_m=None
        for _ in range(chosen_bi+1): batch_m=next(it_m)
        try:
            model=ETHMotionTransformer(model_config=cfg_m.MODEL,logger=NullLogger(),config=cfg_m)
            denoiser=FlowMatcher(cfg_m,model,logger=NullLogger())
            denoiser=load_ckpt_flexible(ckpt,denoiser).to(device).eval()
            for p in denoiser.parameters(): p.requires_grad_(False)
            x_data={k:v.to(device) for k,v in (batch_m or batch).items() if k in ['past_traj_original_scale','fut_traj','agent_mask','z_video_global']}
            gt=(batch_m or batch)['fut_traj_original_scale'].to(device).float()
            pred=euler_sample(denoiser,cfg_m,x_data,getattr(cfg_m,'future_frames',12),device,args.seed)
            try:
                print(f'[DIAG] {scene}/{mode} raw_pred min/max: {pred.min().item():.6f}/{pred.max().item():.6f}')
            except Exception:
                traceback.print_exc()
            # get init pos (use mode batch): last observed absolute world position for anchoring
            init_pos=None
            try:
                po_b = (batch_m or batch).get('past_traj_original_scale')
                if po_b is not None:
                    po_n = to_numpy(po_b)
                    if po_n.ndim==4:  # [B,A,P,D]
                        init_pos = po_n[0, :, -1, :2]
                    elif po_n.ndim==3:  # [A,P,D] or [B,P,D]
                        init_pos = po_n[:, -1, :2]
            except Exception:
                traceback.print_exc()
            ade_min,bi,pred_m,gt_m=best_of_k_eth(pred,gt,cfg_m,ds_m,init_pos=init_pos)
            try:
                print(f'[DIAG] {scene}/{mode} unnorm_pred_m min/max: {np.asarray(pred_m).min():.6f}/{np.asarray(pred_m).max():.6f}, ade_min={float(np.asarray(ade_min).reshape(())):.6f}')
            except Exception:
                traceback.print_exc()
            pm = to_numpy(pred_m)
            bi_i = int(np.asarray(bi).reshape(()))
            btm = to_numpy(pred_m[bi_i]) if np.asarray(pred_m).ndim >= 1 else to_numpy(pred_m)
            gtm = to_numpy(gt_m)
            # normalize shapes for plotting (keep all agents as flattened trajs)
            if gtm.ndim == 4:  # [1,A,F,2]
                gtm = gtm[0]
            if gtm.ndim == 3 and gtm.shape[-1] != 2:
                gtm = gtm.reshape(-1, 2)
            if btm.ndim == 3 and btm.shape[-1] == 2:
                pass  # [A,F,2]
            bundles[mode]={'preds':pm,'best':np.asarray(btm).reshape(-1,2),'gt':np.asarray(gtm).reshape(-1,2),'ade':float(np.asarray(ade_min).reshape(())), 'batch': batch_m or batch, 'ds': ds_m, 'ckpt': ckpt, 'run_dir': run_dir}
            del model,denoiser
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            traceback.print_exc(); print(f'  {mode} err: {e}')
    if not bundles: return
    obs_raw=batch['past_traj_original_scale']
    obs_xy=to_numpy(obs_raw)
    if obs_xy.ndim==4: obs_xy=obs_xy[0,0]
    elif obs_xy.ndim==3: obs_xy=obs_xy[0]
    # past_traj_original_scale already stores absolute world metres: never
    # unnormalize it (that was the source of the ~1/11 ground-truth collapse).
    bundles_list=bundles
    # attach obs to all
    for k in bundles_list: bundles_list[k]['obs']=obs_xy
    # world limits
    arrs=[np.array(bundles_list[k]['obs']).reshape(-1,2) for k in bundles_list]+[np.array(bundles_list[k]['gt']).reshape(-1,2) for k in bundles_list]+[np.array(bundles_list[k]['preds']).reshape(-1,2) for k in bundles_list]+[np.array(bundles_list[k]['best']).reshape(-1,2) for k in bundles_list]
    ptsw=np.concatenate(arrs,0); low,high=ptsw.min(0),ptsw.max(0); sp=np.maximum(high-low,1e-6); pad=0.08*sp; xlimw=(low[0]-pad[0],high[0]+pad[0]); ylimw=(low[1]-pad[1],high[1]+pad[1])
    # pix limits via native
    xlimp,ylimp=xlimw,ylimw
    if bg is not None and ds_ref is not None:
        c1=world_to_pix_native(ds_ref,np.array([[xlimw[0],ylimw[0]],[xlimw[1],ylimw[0]],[xlimw[1],ylimw[1]],[xlimw[0],ylimw[1]]]),scene)
        if c1 is not None and np.isfinite(c1).all(): cx0,cx1=np.min(c1[:,0]),np.max(c1[:,0]); cy0,cy1=np.min(c1[:,1]),np.max(c1[:,1]); xlimp=(cx0,cx1); ylimp=(cy1,cy0)
    
    width = int(bg.shape[1]) if bg is not None else None
    height = int(bg.shape[0]) if bg is not None else None
    obs_last_world = np.asarray(obs_xy, dtype=float)[..., -1, :2]
    if obs_last_world.ndim > 1:
        obs_last_world = obs_last_world[0]
    verification = {
        "scene": scene,
        "window_idx": int(chosen_bi),
        "anchor_frame": int(anchor_fid),
        "background_shape": [height, width] if bg is not None else None,
        "video_features_root": args.video_features_root,
        "selected_agent": 0,
        "selected_agent_id": int(selection_info["agent_id"]) if selection_info else None,
        "selection_rule": selection_info["rule"] if selection_info else "first 500 test windows by dataset order, skip off-only windows, choose the first window where off/static/full checkpoints all exist",
        "selection": dict(selection_info) if selection_info else None,
        "layout": "off | static | full | Grad-CAM",
        "axes": {
            "extent": [0, width, height, 0] if bg is not None else None,
            "unit": "pixels",
            "x": "x [px]",
            "y": "y [px]",
        },
        "gradcam": {"generated": False, "status": "pending"},
        "observed_last_world": [float(v) for v in obs_last_world],
        "modes": {},
    }
    try:
        verification["start_frame"] = int(
            _sample_start_frame_ids(ds_ref, batch, chosen_bi)
        )
    except Exception:
        verification["start_frame"] = None
    if bg is not None:
        try:
            verification["observed_anchor"] = _anchor_overlay_metric(
                data_dir,
                scene,
                anchor_fid,
                np.asarray(obs_last_world, dtype=float).reshape(1, 2),
                ds_ref,
                bg.shape,
            )
        except Exception:
            verification["observed_anchor_error"] = traceback.format_exc()

    order=[v for v in VARIANTS if v in bundles_list]
    fig,axes=plt.subplots(1,4,figsize=(22.0,5.6))
    extent=None
    if bg is not None:
        h,w=bg.shape[:2]; extent=(0,w,h,0)
    for ax,variant in zip(axes[:3],order):
        b=bundles_list[variant]
        if bg is not None and ds_ref is not None:
            ax.imshow(bg,extent=extent,origin='upper',zorder=0,aspect='equal',interpolation='bilinear')
        # draw in pixel space for overlay
        obs_p=world_to_pix_native(ds_ref,b['obs'],scene,target_res=(w,h) if bg is not None else None)
        obs_p=ensure_2d_coords(obs_p)
        if obs_p is not None and np.isfinite(obs_p).all(): ax.plot(obs_p[:,0],obs_p[:,1],'--',color='black',linewidth=1.6,marker='o',markersize=3,zorder=4)
        preds_b = np.asarray(b['preds'])
        # normalize preds_b to list of [T,2]
        if preds_b.ndim == 3:  # [K,T,2]
            hyps = preds_b
        elif preds_b.ndim == 4:  # [B,K,T,2] or similar
            hyps = preds_b.reshape(-1, preds_b.shape[-2], preds_b.shape[-1])
        elif preds_b.ndim == 2:  # [T,2] single
            hyps = preds_b[None,...]
        else:
            hyps = preds_b.reshape(-1, preds_b.shape[-2], preds_b.shape[-1]) if preds_b.shape[-1]==2 else preds_b
        for hyp in hyps:
            hyp_arr = np.asarray(hyp).reshape(-1, 2)
            hp=world_to_pix_native(ds_ref,hyp_arr,scene,target_res=(w,h) if bg is not None else None)
            hp=ensure_2d_coords(hp)
            if hp is not None and np.isfinite(hp).all() and hp.shape[0]>1: ax.plot(hp[:,0],hp[:,1],color=PRED_COLOR,alpha=0.12,zorder=2)
        best_arr = np.asarray(b['best'])
        gt_arr = np.asarray(b['gt'])
        if best_arr.ndim==3: best_arr = best_arr.reshape(-1,2)
        else: best_arr = best_arr.reshape(-1,2)
        if gt_arr.ndim==3: gt_arr = gt_arr.reshape(-1,2)
        else: gt_arr = gt_arr.reshape(-1,2)
        best_p=world_to_pix_native(ds_ref,best_arr,scene,target_res=(w,h) if bg is not None else None)
        best_p=ensure_2d_coords(best_p)
        if best_p is not None and np.isfinite(best_p).all() and best_p.shape[0]>1: ax.plot(best_p[:,0],best_p[:,1],color=PRED_COLOR,linewidth=2.6,alpha=0.9,marker='o',markersize=3,zorder=5)
        gt_p=world_to_pix_native(ds_ref,gt_arr,scene,target_res=(w,h) if bg is not None else None)
        gt_p=ensure_2d_coords(gt_p)
        if obs_p is not None and gt_p is not None and best_p is not None:
            assert_pixel_frame_alignment(obs_p, gt_p, best_p)
        mode_metrics = {
            "ade_min_m": float(b["ade"]),
            "checkpoint": b.get("ckpt"),
            "run_dir": b.get("run_dir"),
            "observed": _path_pixel_metrics(obs_p, width, height),
            "predicted_best": _path_pixel_metrics(best_p, width, height),
            "ground_truth": _path_pixel_metrics(gt_p, width, height),
        }
        if (
            obs_p is not None
            and best_p is not None
            and gt_p is not None
            and len(obs_p)
            and len(best_p)
            and len(gt_p)
        ):
            obs_last = np.asarray(obs_p, dtype=float)[-1]
            pred_first = np.asarray(best_p, dtype=float)[0]
            gt_first = np.asarray(gt_p, dtype=float)[0]
            n = min(len(best_p), len(gt_p))
            pred_gt = np.linalg.norm(
                np.asarray(best_p, dtype=float)[:n]
                - np.asarray(gt_p, dtype=float)[:n],
                axis=1,
            )
            mode_metrics.update(
                {
                    "pred_anchor_gap_px": float(
                        np.linalg.norm(pred_first - obs_last)
                    ),
                    "gt_anchor_gap_px": float(np.linalg.norm(gt_first - obs_last)),
                    "pred_gt_start_gap_px": float(
                        np.linalg.norm(pred_first - gt_first)
                    ),
                    "pred_gt_ade_px": float(pred_gt.mean()),
                    "pred_gt_fde_px": float(pred_gt[-1]),
                    "pred_path_length_px": float(
                        np.linalg.norm(
                            np.diff(np.asarray(best_p, dtype=float), axis=0), axis=1
                        ).sum()
                    ),
                    "gt_path_length_px": float(
                        np.linalg.norm(
                            np.diff(np.asarray(gt_p, dtype=float), axis=0), axis=1
                        ).sum()
                    ),
                }
            )
        verification["modes"][variant] = mode_metrics
        if gt_p is not None and np.isfinite(gt_p).all() and gt_p.shape[0]>1: ax.plot(gt_p[:,0],gt_p[:,1],color='green',linewidth=1.8,marker='o',markersize=3,zorder=4)
        if bg is not None:
            _finalize_panel(ax, w, h)
        else:
            ax.set_xlim(*xlimp); ax.set_ylim(*ylimp)
            ax.set_xlabel('x [px]'); ax.set_ylabel('y [px]'); ax.tick_params(labelsize=8)
        ax.set_title(f"{PANEL_TITLES[variant]}\nADE$_{{min}}$ = {b['ade']:.2f}",fontsize=11)
        try:
            _draw_agent_crops(ax, ((bundles_list.get('full') or {}).get('batch') or batch).get('agent_crops'))
        except Exception:
            traceback.print_exc()
    # panel 4: Grad-CAM
    ax=axes[3]
    cam_overlay_done=False
    gcam_err=None
    den_f=None
    cfg_f=None
    ds_full=None
    if bg is not None and _HAS_GCAM and ds_ref is not None:
        try:
            from PIL import Image

            backbone, dim, preprocess = _make_backbone('resnet18', pretrained=True, device=device, preprocess_profile=args.preprocess_profile)
            backbone.eval()
            gcam_ds = (bundles_list.get('full') or {}).get('ds') or ds_ref
            gcam_batch = (bundles_list.get('full') or {}).get('batch') or batch
            bidx = int(chosen_bi)
            try:
                if isinstance(gcam_batch, dict) and 'index' in gcam_batch:
                    idx_v = gcam_batch['index']
                    bidx_cand = int(idx_v.detach().cpu().numpy().reshape(-1)[0]) if hasattr(idx_v, 'detach') else int(idx_v)
                    if 0 <= bidx_cand < len(gcam_ds):
                        bidx = bidx_cand
            except Exception:
                traceback.print_exc()
            start_fid = _sample_start_frame_ids(gcam_ds, gcam_batch, bidx)
            frame_ids_obs = observed_frame_ids(start_fid, scene, int(cfg_ref.past_frames))
            if frame_ids_obs[-1] != int(anchor_fid):
                raise AssertionError(
                    f"Grad-CAM anchor {anchor_fid} != final observed frame {frame_ids_obs[-1]}"
                )
            frames_t_list=[]; frames_rgb_list=[]
            for fid in frame_ids_obs:
                img_rgb = _decode_scene_frame(data_dir, scene, fid)
                frames_rgb_list.append(img_rgb)
                pil=Image.fromarray(img_rgb); frames_t_list.append(preprocess(pil))
            if not frames_t_list:
                raise RuntimeError("Grad-CAM received no observed frames")
            frames_t=torch.stack(frames_t_list,0).to(device)
            ckpt_f,run_f=find_checkpoint(scene,'full',args.cor_fm_root,args.ckpt_dir)
            if not ckpt_f:
                raise RuntimeError("Grad-CAM requires the full checkpoint")
            cfg_f=Config(load_run_config(run_f,args.cfg),f'gcam_{scene}')
            cfg_f.device=device
            _ensure_fm_defaults(cfg_f)
            _apply_run_bounds(cfg_f, run_dir=run_f, ckpt=ckpt_f)
            try:
                cfg_f.MODEL.CONTEXT_ENCODER.VIDEO_MODE='full'
                cfg_f.MODEL.CONTEXT_ENCODER.USE_VIDEO=True
                cfg_f.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT=args.video_features_root
            except: pass
            ds_full = gcam_ds; ac_f=_resolve_dataset_agents(ckpt_f,cfg_f,gcam_batch,ds_full)
            force_set_agents(cfg_f,ac_f)
            model_f=ETHMotionTransformer(model_config=cfg_f.MODEL,logger=NullLogger(),config=cfg_f)
            den_f=FlowMatcher(cfg_f,model_f,logger=NullLogger())
            den_f=load_ckpt_flexible(ckpt_f,den_f).to(device).eval()
            for p in den_f.parameters(): p.requires_grad_(False)
            gcam_batch = (bundles_list.get('full') or {}).get('batch') or batch; x_gc={k:v.to(device) for k,v in gcam_batch.items() if k in ['past_traj_original_scale','fut_traj','agent_mask','z_video_global']}
            if 'z_video_global' not in x_gc and getattr(ds_full,'z_video_global',None) is not None:
                x_gc['z_video_global'] = ds_full.z_video_global[bidx:bidx+1].to(device)
            gcam_batch = (bundles_list.get('full') or {}).get('batch') or batch; gt_gc=gcam_batch['fut_traj_original_scale'].to(device).float()
            res_gc=gradcam_pass(backbone,den_f,cfg_f,x_gc,frames_t,gt_gc,cfg_f.future_frames,device,args.seed)
            cam=res_gc['cam']
            if cam is None or len(cam)==0 or not frames_rgb_list:
                raise RuntimeError("Grad-CAM produced no activation map")
            overlay, gcam_geom = _gradcam_native_overlay(frames_rgb_list[-1], cam[-1], preprocess, 0.4)
            if bg is not None and overlay.shape[:2] != bg.shape[:2]:
                raise AssertionError(
                    f"Grad-CAM overlay shape {overlay.shape[:2]} != background {bg.shape[:2]}"
                )
            hbg,wbg=overlay.shape[:2]
            extent=(0,wbg,hbg,0)
            ax.imshow(overlay,extent=extent,origin='upper',zorder=0,aspect='equal',interpolation='bilinear')
            cam_overlay_done=True
            cam_last = np.asarray(cam[-1], dtype=np.float32)
            cam_finite = cam_last[np.isfinite(cam_last)]
            cam_max = float(cam_finite.max()) if cam_finite.size else 0.0
            if cam_finite.size:
                cam_stats = {
                    "min": float(cam_finite.min()),
                    "max": cam_max,
                    "mean": float(cam_finite.mean()),
                    "std": float(cam_finite.std()),
                    "p95": float(np.percentile(cam_finite, 95)),
                    "p99": float(np.percentile(cam_finite, 99)),
                    "frac_zero": float(np.mean(np.isclose(cam_finite, 0.0))),
                    "peak_frac": float(np.mean(cam_finite >= 0.95 * cam_max)) if cam_max > 0.0 else 0.0,
                }
            else:
                cam_stats = {
                    "min": 0.0,
                    "max": 0.0,
                    "mean": 0.0,
                    "std": 0.0,
                    "p95": 0.0,
                    "p99": 0.0,
                    "frac_zero": 1.0,
                    "peak_frac": 0.0,
                }
            alpha_arr = np.asarray(res_gc.get("alphas", []), dtype=np.float32)
            alpha_abs = np.abs(alpha_arr[np.isfinite(alpha_arr)])
            alpha_stats = {
                "abs_mean": float(alpha_abs.mean()) if alpha_abs.size else 0.0,
                "abs_max": float(alpha_abs.max()) if alpha_abs.size else 0.0,
                "frac_near_zero": float(np.mean(alpha_abs < 1e-6)) if alpha_abs.size else 1.0,
            }
            verification["gradcam"] = {
                "generated": True,
                "status": "ok",
                "panel": 4,
                "overlay_shape": [int(hbg), int(wbg)],
                "extent": [float(v) for v in extent],
                "cam_shape": [int(v) for v in np.asarray(cam).shape],
                "score": float(res_gc.get("score", float("nan"))),
                "best_idx": int(res_gc.get("best_idx", -1)),
                "normalization": "per-frame spatial min-max after ReLU(alpha * A)",
                "cam_stats": cam_stats,
                "alpha_stats": alpha_stats,
                "geometry": gcam_geom,
            }
            fb=bundles_list.get('full') or list(bundles_list.values())[0]
            obs_p=world_to_pix_native(ds_ref,fb['obs'],scene,target_res=(wbg,hbg)); obs_p=ensure_2d_coords(obs_p)
            if obs_p is not None and np.isfinite(obs_p).all(): ax.plot(obs_p[:,0],obs_p[:,1],'--',color='black',linewidth=1.6,marker='o',markersize=3,zorder=4)
            gt_p=world_to_pix_native(ds_ref,fb['gt'],scene,target_res=(wbg,hbg)); gt_p=ensure_2d_coords(gt_p)
            if gt_p is not None and np.isfinite(gt_p).all(): ax.plot(gt_p[:,0],gt_p[:,1],color='green',linewidth=1.8,marker='o',markersize=3,zorder=4)
            best_p=world_to_pix_native(ds_ref,fb['best'],scene,target_res=(wbg,hbg)); best_p=ensure_2d_coords(best_p)
            if best_p is not None and np.isfinite(best_p).all(): ax.plot(best_p[:,0],best_p[:,1],color=PRED_COLOR,linewidth=1.8,alpha=0.95,linestyle='--',zorder=5)
            _finalize_panel(ax,wbg,hbg)
            ax.set_title(f"Grad-CAM (full)\nJET overlay, alpha=0.4",fontsize=11)
            try:
                _draw_agent_crops(ax, ((bundles_list.get('full') or {}).get('batch') or batch).get('agent_crops'))
            except Exception:
                traceback.print_exc()
        except Exception as e:
            gcam_err = e
            traceback.print_exc()
            print(f'  gradcam err: {e}')
    if cam_overlay_done:
        pass
    else:
        verification["gradcam"] = {
            "generated": False,
            "status": "failed" if gcam_err is not None else "unavailable",
            "error": str(gcam_err) if gcam_err is not None else None,
        }
        if bg is not None:
            ax.imshow(bg,extent=extent,origin='upper',zorder=0,aspect='equal',interpolation='bilinear',alpha=0.3)
            _finalize_panel(ax,w,h)
        else:
            ax.set_xlim(*xlimp); ax.set_ylim(*ylimp)
            ax.set_xlabel('x [px]'); ax.set_ylabel('y [px]'); ax.tick_params(labelsize=8)
        err_msg = f"Grad-CAM FAILED\n{gcam_err}" if gcam_err is not None else "Grad-CAM unavailable"
        ax.text(0.5,0.5,err_msg,ha='center',va='center',fontsize=8,color='red',transform=ax.transAxes,wrap=True)
        ax.set_title("Grad-CAM (full)",fontsize=11)
    fig.suptitle(f'ETH/UCY synchronized comparison | {scene.upper()} | window idx {args.batch_idx}',fontsize=13,y=0.975)
    fig.legend(handles=_legend_handles(),loc='lower center',ncol=4,frameon=False,fontsize=10,bbox_to_anchor=(0.5,0.0))
    fig.subplots_adjust(left=0.035,right=0.985,bottom=0.14,top=0.84,wspace=0.06)
    panel_modes = list(order) + ["Grad-CAM"]
    panel_geometry=[]
    for index, ax in enumerate(axes):
        panel_geometry.append({
            "index": int(index + 1),
            "mode": panel_modes[index] if index < len(panel_modes) else None,
            "extent": [float(v) for v in extent] if extent is not None else None,
            "xlim": [float(v) for v in ax.get_xlim()],
            "ylim": [float(v) for v in ax.get_ylim()],
            "box_aspect": float(ax.get_box_aspect()) if ax.get_box_aspect() is not None else None,
            "xlabel": str(ax.get_xlabel()),
            "ylabel": str(ax.get_ylabel()),
        })
    verification["panel_geometry"] = panel_geometry
    verification["panels"] = [
        {
            "index": int(index + 1),
            "mode": panel_modes[index] if index < len(panel_modes) else None,
            "ade_min_m": verification["modes"][panel_modes[index]]["ade_min_m"]
            if index < len(panel_modes) and panel_modes[index] in verification["modes"]
            else None,
        }
        for index in range(4)
    ]
    verification["per_panel_ade_m"] = {
        mode: verification["modes"][mode]["ade_min_m"]
        for mode in VARIANTS
        if mode in verification["modes"]
    }
    out_dir.mkdir(parents=True,exist_ok=True)
    output_stem = str(getattr(args, "output_stem", "") or f'{scene}_synchronized_comparison')
    save_path=out_dir/f'{output_stem}.png'
    fig.savefig(save_path,dpi=300,bbox_inches=None); plt.close(fig)
    print(f'  saved {save_path}')
    verification_path=out_dir/f'{output_stem}.json'
    verification["output_files"] = {"png": str(save_path), "json": str(verification_path)}
    _write_verification(verification_path, verification)
    print(f'  saved {verification_path}')
    return verification

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cfg',default='cfg/eth_ucy/cor_fm.yml')
    p.add_argument('--ckpt-dir',default='results_eth_ucy/loso_full_matrix/checkpoints')
    p.add_argument('--cor-fm-root',default='results_eth_ucy/cor_fm')
    p.add_argument('--data-dir',default='/home/efrei_stage/Desktop/tu-clausthal/datasets')
    p.add_argument('--video-features-root',default='features/resnet18')
    p.add_argument('--out-dir',default='results_eth_ucy/synchronized_comparisons')
    p.add_argument('--scenes',nargs='+',default=list(SCENES))
    p.add_argument('--batch-idx',type=int,default=0)
    p.add_argument('--metrics-csv',default='eth_ucy_outputs/metrics/per_agent_metrics.csv')
    p.add_argument('--selection-rule',choices=['best_full_gain_over_static_and_off'],default='best_full_gain_over_static_and_off')
    p.add_argument('--min-observed-path-m',type=float,default=0.75)
    p.add_argument('--min-future-path-m',type=float,default=2.0)
    p.add_argument('--window-id',type=int,default=None)
    p.add_argument('--top-k-candidates',type=int,default=1)
    p.add_argument('--rank-idx',type=int,default=None)
    p.add_argument('--min-window-sep',type=int,default=5)
    p.add_argument('--output-stem',default=None)
    p.add_argument('--top5-summary-csv',default='top5_candidate_summary.csv')
    p.add_argument('--require-gradcam',action='store_true')
    p.add_argument('--preprocess-profile',default='full_frame',choices=['centercrop','full_frame'],
                   help='Spatial preprocessing used for Grad-CAM (match the feature cache).')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate feature caches and projected overlays without checkpoints; saves *_dry_run.{png,json}.',
    )
    args=p.parse_args()
    data_dir=args.data_dir
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"External --data-dir not found: {data_dir}. "
            "Expected TU-Clausthal datasets root (e.g. /home/efrei_stage/Desktop/tu-clausthal/datasets). "
            "No repo-internal fallback is used."
        )
    out_dir=Path(args.out_dir)
    summary_rows = []
    for scene in args.scenes:
        scene_args=argparse.Namespace(**vars(args))
        result=render_scene_eth(scene,scene_args,out_dir,data_dir,scene_args.device)
        if isinstance(result,list):
            for item in result:
                verification=item["verification"]
                output_files=verification.get("output_files", {})
                summary_rows.append(_summary_row(
                    item["scene"],
                    item["gallery_rank"],
                    item["candidate"],
                    verification,
                    output_files.get("png", ""),
                    output_files.get("json", ""),
                    item["attempts"],
                ))
    if summary_rows:
        summary_path=out_dir/args.top5_summary_csv
        summary_path.parent.mkdir(parents=True,exist_ok=True)
        with summary_path.open("w",encoding="utf-8",newline="") as fh:
            writer=csv.DictWriter(fh,fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f'Saved {summary_path}')
    print('Done.')

if __name__=='__main__': main()
