#!/usr/bin/env python3
"""Stage-3 trajectory rollout visualizations for ETH/UCY and SDD.

Renders side-by-side Arm A (agent-centric, global video off) vs Arm B
(tri-modal, global video full) predictions using locked ``checkpoint_best.pt``
checkpoints. Supports real-data evaluation and a synthetic ``--dry_run`` mode
that requires no datasets/checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ETH_SCENES = ("eth", "hotel", "univ", "zara1", "zara2")
SDD_SCENES = (
    "bookstore",
    "coupa",
    "deathCircle",
    "gates",
    "hyang",
    "little",
    "nexus",
    "quad",
)

STYLE = {
    "obs": {"color": "#00B4D8", "linestyle": "-", "linewidth": 1.8, "marker": "o", "markersize": 3.0, "label": "Observed past"},
    "gt": {"color": "#2EC4B6", "linestyle": "--", "linewidth": 2.2, "marker": "*", "markersize": 5.0, "label": "Ground truth future"},
    "samples": {"color": "#FF9F1C", "linestyle": "-", "linewidth": 0.8, "alpha": 0.28, "label": "K=20 samples"},
    "best": {"color": "#FF0054", "linestyle": "-", "linewidth": 2.4, "marker": "D", "markersize": 3.5, "label": "Best-of-20"},
}


def _import_torch():
    import torch

    return torch


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch = _import_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def as_xy(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float64)
    while arr.ndim > 2:
        arr = arr[0]
    return arr[:, :2]


def as_bundle(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float64)
    while arr.ndim > 3:
        arr = arr[0]
    return arr[..., :2]


def select_best_of_k(preds: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """preds [N,K,F,2], gt [N,F,2] -> best [N,F,2], idx [N], ade_per_k [N,K]."""
    diff = preds - gt[:, None, :, :]
    ade = np.linalg.norm(diff, axis=-1).mean(axis=-1)
    idx = ade.argmin(axis=1)
    best = preds[np.arange(preds.shape[0]), idx]
    return best, idx, ade


def compute_masd(samples: np.ndarray) -> np.ndarray:
    """Mean average self-distance over K samples. samples [N,K,F,2] -> [N]."""
    # pairwise mean L2 over time/coords, averaged over pairs
    n, k = samples.shape[:2]
    if k < 2:
        return np.zeros((n,), dtype=np.float64)
    total = np.zeros((n,), dtype=np.float64)
    count = 0
    for i in range(k):
        for j in range(i + 1, k):
            d = np.linalg.norm(samples[:, i] - samples[:, j], axis=-1).mean(axis=-1)
            total += d
            count += 1
    return total / max(count, 1)


def to_bkafd(pred, B: int, K: int, A: int, F: int, D: int = 2):
    """Normalize FlowMatcher prediction to [B, K, A, F, D].

    Handles FlowMatcher.sample() output [B, K, A, F*D] and common variants.
    """
    if pred.ndim == 5:
        if pred.shape == (B, K, A, F, D):
            return pred
        if pred.shape == (B, A, K, F, D):
            return pred.permute(0, 2, 1, 3, 4)
        if pred.shape[0] == B * K and pred.shape[1:] == (A, F, D):
            return pred.reshape(B, K, A, F, D)
    if pred.ndim == 4:
        # [B, K, A, F*D] (FlowMatcher.sample default)
        if pred.shape == (B, K, A, F * D):
            return pred.reshape(B, K, A, F, D)
        # [B, A, K, F*D]
        if pred.shape == (B, A, K, F * D):
            return pred.reshape(B, A, K, F, D).permute(0, 2, 1, 3, 4)
        # [B*K, A, F, D]
        if pred.shape[0] == B * K and pred.shape[1:] == (A, F, D):
            return pred.reshape(B, K, A, F, D)
        # [B*K, A, F*D]
        if pred.shape[0] == B * K and pred.shape[1:] == (A, F * D):
            return pred.reshape(B, K, A, F, D)
        # [B, A, F, D] when K==1
        if K == 1 and pred.shape == (B, A, F, D):
            return pred[:, None]
        # [B, A, F*D] when K==1
        if K == 1 and pred.shape == (B, A, F * D):
            return pred.reshape(B, 1, A, F, D)
    raise ValueError(f"Unexpected pred shape {tuple(pred.shape)} for B={B},K={K},A={A},F={F},D={D}")


def compute_window_metrics(preds: np.ndarray, gt: np.ndarray) -> dict[str, Any]:
    """Compute per-sample metrics for one window.

    preds: [N,K,F,2], gt: [N,F,2]
    """
    best, idx, ade_k = select_best_of_k(preds, gt)
    fde_k = np.linalg.norm(preds[:, :, -1, :] - gt[:, None, -1, :], axis=-1)
    masd = compute_masd(preds)
    # per-agent metrics (N agents)
    per_agent = []
    for i in range(preds.shape[0]):
        per_agent.append(
            {
                "ADE_min": float(ade_k[i, idx[i]]),
                "FDE_min": float(fde_k[i, idx[i]]),
                "MASD": float(masd[i]),
            }
        )
    # window aggregate = mean over agents (also keep min ADE agent as representative)
    rep = int(np.argmin(ade_k[np.arange(preds.shape[0]), idx]))
    return {
        "num_agents": int(preds.shape[0]),
        "ADE_min": float(np.mean(ade_k[np.arange(preds.shape[0]), idx])),
        "FDE_min": float(np.mean(fde_k[np.arange(preds.shape[0]), idx])),
        "MASD": float(np.mean(masd)),
        "ADE_min_best_agent": float(ade_k[rep, idx[rep]]),
        "representative_agent": rep,
        "per_agent": per_agent,
    }


def turn_score(gt: np.ndarray) -> float:
    gt = as_xy(gt)
    if len(gt) < 3:
        return 0.0
    v1 = gt[1:-1] - gt[:-2]
    v2 = gt[2:] - gt[1:-1]
    n1 = np.linalg.norm(v1, axis=-1) + 1e-8
    n2 = np.linalg.norm(v2, axis=-1) + 1e-8
    cos = np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0, 1.0)
    ang = np.arccos(cos)
    return float(np.nanmean(np.abs(ang)))


def density_score(obs: np.ndarray) -> float:
    obs = np.asarray(obs)
    if obs.ndim == 2:
        return 1.0
    return float(obs.shape[0])


@dataclass
class WindowRecord:
    dataset: str
    scene: str
    window_index: int
    sample_key: dict[str, Any]
    obs: np.ndarray  # [A,T,2]
    gt: np.ndarray   # [A,F,2]
    preds_a: np.ndarray  # [A,K,F,2]
    preds_b: np.ndarray  # [A,K,F,2]
    metrics_a: dict[str, Any]
    metrics_b: dict[str, Any]
    bg_image: np.ndarray | None = None
    bg_extent: tuple[float, float, float, float] | None = None
    invert_y: bool = False
    coord_note: str = ""

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "scene": self.scene,
            "window_index": self.window_index,
            "sample_key": self.sample_key,
            "coord_note": self.coord_note,
            "metrics_arm_a": self.metrics_a,
            "metrics_arm_b": self.metrics_b,
            "delta_B_minus_A": {
                "ADE_min": self.metrics_b["ADE_min"] - self.metrics_a["ADE_min"],
                "FDE_min": self.metrics_b["FDE_min"] - self.metrics_a["FDE_min"],
                "MASD": self.metrics_b["MASD"] - self.metrics_a["MASD"],
            },
        }


def choose_representative_windows(records: list[WindowRecord], num_samples: int = 4) -> list[dict[str, Any]]:
    if not records:
        return []
    n = min(num_samples, len(records))
    idxs = list(range(len(records)))
    used: set[int] = set()
    picks: list[tuple[str, int]] = []

    def take(name: str, ordered: list[int]) -> None:
        for i in ordered:
            if i not in used:
                picks.append((name, i))
                used.add(i)
                return

    # 1) B improves most over A (lower ADE_min is better)
    take("b_improves_most", sorted(idxs, key=lambda i: (records[i].metrics_b["ADE_min"] - records[i].metrics_a["ADE_min"])))
    # 2) A beats B
    take("a_beats_b", sorted(idxs, key=lambda i: (records[i].metrics_a["ADE_min"] - records[i].metrics_b["ADE_min"])))
    # 3) high-diversity / turning trajectory
    def turn_div(i: int) -> float:
        r = records[i]
        rep = r.metrics_a.get("representative_agent", 0)
        gt = r.gt[rep] if r.gt.ndim == 3 else r.gt
        masd = 0.5 * (r.metrics_a["MASD"] + r.metrics_b["MASD"])
        return turn_score(gt) + 0.001 * masd
    take("high_diversity_or_turning", sorted(idxs, key=turn_div, reverse=True))
    # 4) dense multi-agent interaction
    take("dense_multi_agent", sorted(idxs, key=lambda i: (records[i].gt.shape[0], density_score(records[i].obs)), reverse=True))

    # fill remaining
    for i in idxs:
        if len(picks) >= n:
            break
        if i not in used:
            picks.append((f"extra_{len(picks)+1}", i))
            used.add(i)

    out = []
    for reason, i in picks[:n]:
        rec = records[i].to_jsonable()
        rec["selection_reason"] = reason
        out.append(rec)
    return out


def _set_limits(ax, obs: np.ndarray, gt: np.ndarray, preds: np.ndarray, bg_extent=None, invert_y=False, margin_ratio=0.2):
    pts = [obs.reshape(-1, 2), gt.reshape(-1, 2), preds.reshape(-1, 2)]
    all_pts = np.concatenate(pts, axis=0)
    finite = np.isfinite(all_pts).all(axis=1)
    all_pts = all_pts[finite]
    if len(all_pts) == 0:
        return
    minx, miny = all_pts.min(axis=0)
    maxx, maxy = all_pts.max(axis=0)
    pad = max((maxx - minx), (maxy - miny), 1.0) * margin_ratio
    x0, x1 = minx - pad, maxx + pad
    y0, y1 = miny - pad, maxy + pad
    if bg_extent is not None:
        bx0, bx1, by0, by1 = bg_extent
        # extent may be (0,W,H,0) for image coords
        by_lo, by_hi = (min(by0, by1), max(by0, by1))
        x0 = max(min(bx0, bx1), x0)
        x1 = min(max(bx0, bx1), x1)
        y0 = max(by_lo, y0)
        y1 = min(by_hi, y1)
    ax.set_xlim(x0, x1)
    if invert_y:
        ax.set_ylim(y1, y0)
    else:
        ax.set_ylim(y0, y1)


def _plot_panel(ax, rec: WindowRecord, arm: str, title: str):
    obs = rec.obs
    gt = rec.gt
    preds = rec.preds_a if arm == "A" else rec.preds_b
    metrics = rec.metrics_a if arm == "A" else rec.metrics_b
    rep = int(metrics.get("representative_agent", 0))
    rep = max(0, min(rep, gt.shape[0] - 1))

    if rec.bg_image is not None and rec.bg_extent is not None:
        ax.imshow(rec.bg_image, extent=rec.bg_extent, origin="upper", zorder=0)
    elif rec.bg_image is not None:
        ax.imshow(rec.bg_image, origin="upper", zorder=0)

    # plot all agents lightly, representative prominently
    for ai in range(gt.shape[0]):
        o = as_xy(obs[ai])
        g = as_xy(gt[ai])
        k = as_bundle(preds[ai])
        alpha_mul = 1.0 if ai == rep else 0.35
        lw_mul = 1.0 if ai == rep else 0.7
        for j in range(k.shape[0]):
            ax.plot(k[j, :, 0], k[j, :, 1], color=STYLE["samples"]["color"], alpha=STYLE["samples"]["alpha"] * alpha_mul,
                    linewidth=STYLE["samples"]["linewidth"] * lw_mul, zorder=2)
        best, idx, _ = select_best_of_k(k[None, ...], g[None, ...])
        b = as_xy(best[0])
        ax.plot(o[:, 0], o[:, 1], color=STYLE["obs"]["color"], linestyle=STYLE["obs"]["linestyle"],
                linewidth=STYLE["obs"]["linewidth"] * lw_mul, marker=STYLE["obs"]["marker"], markersize=STYLE["obs"]["markersize"], zorder=4)
        ax.plot(g[:, 0], g[:, 1], color=STYLE["gt"]["color"], linestyle=STYLE["gt"]["linestyle"],
                linewidth=STYLE["gt"]["linewidth"] * lw_mul, marker=STYLE["gt"]["marker"], markersize=STYLE["gt"]["markersize"], zorder=5)
        ax.plot(b[:, 0], b[:, 1], color=STYLE["best"]["color"], linestyle=STYLE["best"]["linestyle"],
                linewidth=STYLE["best"]["linewidth"] * lw_mul, marker=STYLE["best"]["marker"], markersize=STYLE["best"]["markersize"], zorder=6)
        if ai == rep:
            ax.scatter([g[-1, 0]], [g[-1, 1]], color=STYLE["gt"]["color"], marker="*", s=70, zorder=7)
            ax.scatter([b[-1, 0]], [b[-1, 1]], color=STYLE["best"]["color"], marker="D", s=30, zorder=7)

    _set_limits(ax, obs[rep], gt[rep], preds[rep], bg_extent=rec.bg_extent, invert_y=rec.invert_y)
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    txt = (
        f"ADE_min={metrics['ADE_min']:.3f}\n"
        f"FDE_min={metrics['FDE_min']:.3f}\n"
        f"MASD={metrics['MASD']:.3f}\n"
        f"N_agents={metrics.get('num_agents', gt.shape[0])}"
    )
    ax.text(0.02, 0.02, txt, transform=ax.transAxes, va="bottom", ha="left", fontsize=7,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.82, "edgecolor": "#444444"})


def _legend_handles():
    from matplotlib.lines import Line2D

    return [
        Line2D([0], [0], color=STYLE["obs"]["color"], lw=2, marker="o", label=STYLE["obs"]["label"]),
        Line2D([0], [0], color=STYLE["gt"]["color"], lw=2, ls="--", marker="*", label=STYLE["gt"]["label"]),
        Line2D([0], [0], color=STYLE["samples"]["color"], lw=2, alpha=0.5, label=STYLE["samples"]["label"]),
        Line2D([0], [0], color=STYLE["best"]["color"], lw=2, marker="D", label=STYLE["best"]["label"]),
    ]


def render_scene_figure(scene: str, dataset: str, records: list[WindowRecord], selected: list[dict[str, Any]], out_dir: Path) -> dict[str, str]:
    ensure_dir(out_dir)
    sel_indices = [int(s["window_index"]) for s in selected]
    recs = [r for r in records if r.window_index in sel_indices]
    # preserve selection order
    order = {wid: i for i, wid in enumerate(sel_indices)}
    recs.sort(key=lambda r: order.get(r.window_index, 999))
    n = len(recs)
    fig, axes = plt.subplots(nrows=n, ncols=2, figsize=(10.5, 3.2 * n), squeeze=False, constrained_layout=False)
    for row, rec in enumerate(recs):
        reason = next((s["selection_reason"] for s in selected if s["window_index"] == rec.window_index), "")
        _plot_panel(axes[row, 0], rec, "A", f"Arm A: Agent-Centric\n{scene} | win {rec.window_index} | {reason}")
        _plot_panel(axes[row, 1], rec, "B", f"Arm B: Tri-Modal\n{scene} | win {rec.window_index} | {reason}")
    handles = _legend_handles()
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(f"Stage 3 Trajectory Rollouts — {dataset.upper()} / {scene} (seeded selection, K=20)", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0.03, 1, 0.985])
    png = out_dir / f"{scene}_stage3_AvsB.png"
    pdf = out_dir / f"{scene}_stage3_AvsB.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def render_master_figure(dataset: str, scenes: list[str], scene_to_record: dict[str, WindowRecord], out_dir: Path, name: str) -> dict[str, str]:
    ensure_dir(out_dir)
    rows = len(scenes)
    fig, axes = plt.subplots(nrows=rows, ncols=2, figsize=(10.5, 2.9 * rows), squeeze=False, constrained_layout=False)
    for i, scene in enumerate(scenes):
        rec = scene_to_record[scene]
        _plot_panel(axes[i, 0], rec, "A", f"{scene} — Arm A (Agent-Centric)")
        _plot_panel(axes[i, 1], rec, "B", f"{scene} — Arm B (Tri-Modal)")
    handles = _legend_handles()
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.002))
    fig.suptitle(f"Stage 3 Master Comparison — {dataset.upper()} (1 flagship window/scene)", fontsize=14, y=0.996)
    fig.tight_layout(rect=[0, 0.02, 1, 0.988])
    png = out_dir / f"{name}.png"
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def save_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")


# ------------------------------- dry-run ---------------------------------

def _synthetic_background(width=640, height=480, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    # walkway/grid
    for y in range(0, height, 40):
        img[y:y+2, :, :] = 220
    for x in range(0, width, 40):
        img[:, x:x+2, :] = 220
    # random "obstacles"
    for _ in range(6):
        x0 = int(rng.integers(40, width - 120))
        y0 = int(rng.integers(40, height - 120))
        img[y0:y0+60, x0:x0+90, :] = rng.integers(160, 210, size=(1, 1, 3), dtype=np.uint8)
    return img


def make_synthetic_records(dataset: str, scenes: list[str], n_windows: int = 6, seed: int = 42) -> dict[str, list[WindowRecord]]:
    rng = np.random.default_rng(seed)
    out: dict[str, list[WindowRecord]] = {}
    for si, scene in enumerate(scenes):
        recs: list[WindowRecord] = []
        for wi in range(n_windows):
            n_agents = int(rng.integers(1, 5))
            t_obs, t_fut, k = 8, 12, 20
            obs = np.zeros((n_agents, t_obs, 2), dtype=np.float64)
            gt = np.zeros((n_agents, t_fut, 2), dtype=np.float64)
            pa = np.zeros((n_agents, k, t_fut, 2), dtype=np.float64)
            pb = np.zeros((n_agents, k, t_fut, 2), dtype=np.float64)
            base_x = 120 + 60 * wi + 10 * si
            base_y = 100 + 40 * (wi % 3)
            for a in range(n_agents):
                start = np.array([base_x + 50 * a + rng.normal(0, 5), base_y + 30 * a + rng.normal(0, 5)])
                vel = np.array([6.0 + rng.normal(0, 1.0), 2.5 + rng.normal(0, 1.0)])
                turn = (rng.normal(0, 0.08) + (0.12 if wi % 3 == 2 else 0.0)) * (1 if a % 2 == 0 else -1)
                pts = [start + vel * t for t in range(t_obs + t_fut)]
                # add turn to future
                for t in range(t_obs, t_obs + t_fut):
                    ang = turn * (t - t_obs)
                    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
                    pts[t] = pts[t_obs - 1] + rot @ (vel * (t - (t_obs - 1)))
                obs[a] = np.stack(pts[:t_obs])
                gt[a] = np.stack(pts[t_obs:])
                # samples around GT
                for kk in range(k):
                    noise_a = rng.normal(0, 6.0 + 0.5 * a, size=(t_fut, 2))
                    noise_b = rng.normal(0, 5.0 + 0.4 * a, size=(t_fut, 2))
                    bias_b = np.linspace(0, -2.0, t_fut)[:, None] * np.array([[1.0, 0.5]])  # B slightly better on some
                    pa[a, kk] = gt[a] + np.cumsum(noise_a * 0.15, axis=0)
                    pb[a, kk] = gt[a] + np.cumsum(noise_b * 0.12, axis=0) + bias_b * (0.3 if wi % 2 == 0 else -0.2)
            # make a clear A-better case for one window
            if wi == 1:
                pb = pa + rng.normal(0, 2.0, size=pb.shape)
            ma = compute_window_metrics(pa, gt)
            mb = compute_window_metrics(pb, gt)
            bg = _synthetic_background(seed=seed + si * 100 + wi)
            rec = WindowRecord(
                dataset=dataset,
                scene=scene,
                window_index=wi,
                sample_key={"synthetic": True, "scene": scene, "window": wi, "n_agents": n_agents},
                obs=obs,
                gt=gt,
                preds_a=pa,
                preds_b=pb,
                metrics_a=ma,
                metrics_b=mb,
                bg_image=bg,
                bg_extent=(0, bg.shape[1], bg.shape[0], 0),
                invert_y=True,
                coord_note="synthetic pixel-like coords",
            )
            recs.append(rec)
        out[scene] = recs
    return out


def run_dry_run(out_dir: Path, num_samples: int, seed: int) -> None:
    set_global_seed(seed)
    all_outputs = {}
    for dataset, scenes in [("eth_ucy", list(ETH_SCENES)), ("sdd", list(SDD_SCENES))]:
        data = make_synthetic_records(dataset, scenes, n_windows=max(6, num_samples + 2), seed=seed)
        ds_out = ensure_dir(out_dir / dataset)
        metrics_payload = {
            "dataset": dataset,
            "mode": "dry_run",
            "seed": seed,
            "scenes": {},
        }
        flagship: dict[str, WindowRecord] = {}
        for scene, recs in data.items():
            selected = choose_representative_windows(recs, num_samples=num_samples)
            metrics_payload["scenes"][scene] = {
                "num_windows_evaluated": len(recs),
                "selected_windows": selected,
                "all_windows": [r.to_jsonable() for r in recs],
            }
            paths = render_scene_figure(scene, dataset, recs, selected, ds_out)
            # flagship = first selected (B improves most) if available
            flag_id = selected[0]["window_index"] if selected else recs[0].window_index
            flagship[scene] = next(r for r in recs if r.window_index == flag_id)
            metrics_payload["scenes"][scene]["figure"] = paths
            metrics_payload["scenes"][scene]["flagship_window_index"] = flag_id

        save_json(ds_out / "metrics_per_sample.json", metrics_payload)
        save_json(ds_out / "selected_windows.json", {s: metrics_payload["scenes"][s]["selected_windows"] for s in metrics_payload["scenes"]})
        master_name = f"master_{dataset}_comparison"
        master = render_master_figure(dataset, scenes, flagship, ds_out, master_name)
        all_outputs[dataset] = {"out_dir": str(ds_out), "master": master}

    save_json(out_dir / "dry_run_manifest.json", {"mode": "dry_run", "seed": seed, "outputs": all_outputs})
    print(json.dumps({"dry_run": True, "out_dir": str(out_dir), "outputs": all_outputs}, indent=2))


# ----------------------------- real data wiring ---------------------------

def _find_stage3_run(results_dir: Path, dataset: str, scene: str, arm: str) -> Path:
    # arm: 'A' or 'B'
    if dataset == "eth_ucy":
        prefix = "stage3_eth_agent_off_" if arm == "A" else "stage3_eth_trimodal_full_"
        pattern = f"{prefix}{scene}_*"
    else:
        prefix = "stage3_sdd_agent_off_" if arm == "A" else "stage3_sdd_trimodal_full_"
        pattern = f"{prefix}{scene}_*"
    matches = sorted([p for p in results_dir.glob(pattern) if p.is_dir()])
    if not matches:
        raise FileNotFoundError(f"No Stage-3 run dir for dataset={dataset} scene={scene} arm={arm} under {results_dir} ({pattern})")
    # prefer exact tokenized match
    exact = []
    for m in matches:
        name = m.name
        if dataset == "eth_ucy":
            token = f"_{scene}_cc_" if arm == "A" else f"_{scene}_cc_"
        else:
            token = f"_{scene}_ccSDD_"
        if token in name:
            exact.append(m)
    pool = exact or matches
    if len(pool) != 1:
        # pick the shortest deterministic match but warn via exception message detail
        # if truly ambiguous; prefer one containing vmoff/vmfull
        want = "vmoff" if arm == "A" else "vmfull"
        narrowed = [p for p in pool if want in p.name]
        if len(narrowed) == 1:
            return narrowed[0]
        raise FileNotFoundError(f"Ambiguous Stage-3 runs for {dataset}/{scene}/{arm}: {[p.name for p in pool]}")
    return pool[0]


def _load_run_cfg(run_dir: Path, default_cfg: str):
    from utils.config import Config

    for name in ["cor_fm_updated.yml", "cor_fm.yml", "config.yml"]:
        p = run_dir / name
        if p.exists():
            return Config(str(p), tag="viz"), p
    return Config(default_cfg, tag="viz"), Path(default_cfg)


def _set_eval_cfg_common(cfg, device: str):
    cfg.device = device
    cfg.eval_device = device
    if not hasattr(cfg, "data_norm"):
        cfg.data_norm = "min_max"
    if not hasattr(cfg, "t_horizon"):
        cfg.t_horizon = 0
    if not hasattr(cfg, "past_frames"):
        cfg.past_frames = 8
    if not hasattr(cfg, "future_frames"):
        cfg.future_frames = 12
    cfg.sampling_steps = 10
    # FM defaults
    for k, v in {
        "denoising_method": "fm",
        "t_schedule": "logit_normal",
        "logit_norm_mean": -0.5,
        "logit_norm_std": 1.5,
        "fm_wrapper": "direct",
        "fm_rew_sqrt": False,
        "fm_in_scaling": False,
        "drop_method": "emb",
        "drop_logi_k": 20.0,
        "drop_logi_m": 0.5,
    }.items():
        if not hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def _read_ckpt_state(ckpt_path: Path, device: str):
    torch = _import_torch()
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = None
    if isinstance(ckpt, dict):
        if isinstance(ckpt.get("ema"), dict) and "model" in ckpt.get("ema", {}):
            # unlikely format
            state = ckpt["ema"]
        if state is None and isinstance(ckpt.get("model"), dict):
            state = ckpt["model"]
        if state is None and isinstance(ckpt.get("ema_state_dict"), dict):
            # trainer may store ema separately
            state = ckpt.get("model") or ckpt.get("ema_state_dict")
        if state is None and isinstance(ckpt.get("state_dict"), dict):
            state = ckpt["state_dict"]
        if state is None:
            # maybe raw state dict
            if any(isinstance(v, torch.Tensor) for v in ckpt.values()):
                state = ckpt
    if state is None:
        state = ckpt
    # strip module.
    cleaned = {}
    for k, v in state.items():
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v
    return cleaned


def _infer_agents_from_state(state: dict) -> int | None:
    for key in (
        "context_encoder.agent_query_embedding.weight",
        "agent_order_embedding.weight",
        "model.context_encoder.agent_query_embedding.weight",
        "model.agent_order_embedding.weight",
    ):
        v = state.get(key)
        if hasattr(v, "shape") and len(getattr(v, "shape")) == 2:
            return int(v.shape[0])
    for k, v in state.items():
        if k.endswith("agent_query_embedding.weight") or k.endswith("agent_order_embedding.weight"):
            if hasattr(v, "shape") and len(getattr(v, "shape")) == 2:
                return int(v.shape[0])
    return None


def _apply_agents_to_cfg(cfg, n_agents: int) -> None:
    cfg.agents = int(n_agents)
    if hasattr(cfg, "MODEL") and hasattr(cfg.MODEL, "CONTEXT_ENCODER"):
        cfg.MODEL.CONTEXT_ENCODER.AGENTS = int(n_agents)


def _load_state_into_denoiser(denoiser, state: dict, ckpt_path: Path | None = None):
    missing, unexpected = denoiser.load_state_dict(state, strict=False)
    # be tolerant but informative
    if missing or unexpected:
        name = ckpt_path.name if ckpt_path is not None else "<state>"
        print(f"[viz] ckpt load: missing={len(missing)} unexpected={len(unexpected)} ({name})")
    return denoiser, missing, unexpected


def _load_checkpoint_into_denoiser(denoiser, ckpt_path: Path, device: str):
    state = _read_ckpt_state(ckpt_path, device)
    denoiser, _, _ = _load_state_into_denoiser(denoiser, state, ckpt_path=ckpt_path)
    return denoiser


def _find_sdd_video_for_anchor(sdd_root: Path, scene: str, anchor_frame: int) -> tuple[str, Path | None]:
    # find a video folder containing reference.jpg; anchor frame not in filename for SDD reference.
    ann_dir = sdd_root / "annotations" / scene
    if not ann_dir.exists():
        return "video0", None
    vids = sorted([p.name for p in ann_dir.iterdir() if p.is_dir()])
    vid = vids[0] if vids else "video0"
    ref = sdd_root / "videos" / scene / vid / "reference.jpg"
    if not ref.exists():
        # some layouts
        alt = sdd_root / "annotations" / scene / vid / "reference.jpg"
        ref = alt if alt.exists() else ref
    return vid, ref if ref.exists() else None


def _build_eth_denoiser_for_run(run_dir: Path, scene: str, arm: str, args, device: str):
    from models.backbone_eth_ucy import ETHMotionTransformer
    from models.flow_matching import FlowMatcher
    from utils.norm_bounds import apply_bounds_to_cfg, load_norm_bounds_from_run

    cfg, cfg_path = _load_run_cfg(run_dir, "cfg/eth_ucy/cor_fm.yml")
    _set_eval_cfg_common(cfg, device)

    # scene/subset
    cfg.subset = scene
    if hasattr(cfg, "DATA_CONFIG") and isinstance(cfg.DATA_CONFIG, dict):
        cfg.DATA_CONFIG["ETH_UCY_DATASET"] = scene
    # force stage3 semantics
    cfg.AGENT_ENCODER_TYPE = getattr(cfg, "AGENT_ENCODER_TYPE", "resnet18")
    cfg.USE_AGENT_VIDEO = True
    cfg.USE_TRI_MODAL_FUSION = True
    cfg.USE_CAUSAL_TEMPORAL_FUSION = True
    cfg.CROP_SIZE = int(getattr(cfg, "CROP_SIZE", 96))

    mode = "off" if arm == "A" else "full"
    cfg.VIDEO_MODE = mode
    cfg.USE_VIDEO = (mode != "off")
    cfg.VIDEO_FEATURES_ROOT = args.video_features_root

    # ensure model config picks these up
    cfg.MODEL.CONTEXT_ENCODER.AGENT_ENCODER_TYPE = cfg.AGENT_ENCODER_TYPE
    cfg.MODEL.CONTEXT_ENCODER.USE_AGENT_VIDEO = True
    cfg.MODEL.CONTEXT_ENCODER.USE_TRI_MODAL_FUSION = True
    cfg.MODEL.CONTEXT_ENCODER.USE_CAUSAL_TEMPORAL_FUSION = True
    cfg.MODEL.CONTEXT_ENCODER.VIDEO_MODE = mode
    cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO = (mode != "off")
    cfg.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT = args.video_features_root

    # bounds
    bounds = load_norm_bounds_from_run(run_dir)
    apply_bounds_to_cfg(cfg, bounds)

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass

    ckpt = run_dir / "models" / "checkpoint_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint_best.pt: {ckpt}")
    state = _read_ckpt_state(ckpt, device)
    inferred_agents = _infer_agents_from_state(state)
    if inferred_agents is not None:
        _apply_agents_to_cfg(cfg, inferred_agents)

    model = ETHMotionTransformer(model_config=cfg.MODEL, logger=_Logger(), config=cfg)
    denoiser = FlowMatcher(cfg, model, logger=_Logger())
    _load_state_into_denoiser(denoiser, state, ckpt_path=ckpt)
    denoiser.to(device)
    denoiser.eval()
    return denoiser, cfg, ckpt, cfg_path


def _eth_world_to_pixel(pts_world: np.ndarray, scene: str, H: np.ndarray, orig_res: tuple[int, int]):
    from utils.eth_ucy_geometry import world_to_pixel

    pts = np.asarray(pts_world, dtype=np.float64)
    shape = pts.shape
    flat = pts.reshape(-1, 2)
    pix = world_to_pixel(flat, H, scene=scene, orig_size=orig_res)
    return pix.reshape(*shape[:-1], 2)


def _get_eth_scene_frame_and_H(
    scene: str,
    eth_data_dir: Path,
    anchor_frame: int,
    *,
    video_dir=None,
    homography_dir=None,
):
    import cv2
    from utils.agent_crops import resolve_scene_homography, resolve_scene_video

    # frame
    vid_path = Path(resolve_scene_video(eth_data_dir, scene, video_dir=video_dir))
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open ETH/UCY video: {vid_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(anchor_frame)))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        # fallback: frame 0
        cap = cv2.VideoCapture(str(vid_path))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read frame {anchor_frame} from {vid_path}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    H = resolve_scene_homography(eth_data_dir, scene, homography_dir=homography_dir)
    # orig_res in dataset is (W,H) = frame shape
    orig_res = (frame.shape[1], frame.shape[0])
    return frame, H, orig_res, vid_path


def evaluate_eth_scene(scene: str, args) -> tuple[list[WindowRecord], dict[str, Any]]:
    torch = _import_torch()
    from torch.utils.data import DataLoader
    from data.dataloader_eth_ucy import ETHDataset, seq_collate_eth
    from utils.normalization import unnormalize_min_max

    device = args.device
    results_dir = Path(args.eth_results_dir)
    run_a = _find_stage3_run(results_dir, "eth_ucy", scene, "A")
    run_b = _find_stage3_run(results_dir, "eth_ucy", scene, "B")
    den_a, cfg_a, ckpt_a, cfgp_a = _build_eth_denoiser_for_run(run_a, scene, "A", args, device)
    den_b, cfg_b, ckpt_b, cfgp_b = _build_eth_denoiser_for_run(run_b, scene, "B", args, device)

    data_dir = args.eth_data_dir
    if not data_dir:
        raise ValueError("--eth_data_dir is required for real ETH/UCY visualization")

    # dataset for each arm (video mode differs)
    ignore_crop_video_mtime = bool(getattr(args, "ignore_crop_video_mtime", False))
    ds_a = ETHDataset(cfg=cfg_a, training=False, data_dir=data_dir, subset=scene,
                      video_mode="off", video_dir=args.video_dir, homography_dir=args.homography_dir,
                      crop_cache_dir=args.eth_crop_cache,
                      check_video_mtime=not ignore_crop_video_mtime,
                      check_crop_code=not ignore_crop_video_mtime)
    ds_b = ETHDataset(cfg=cfg_b, training=False, data_dir=data_dir, subset=scene,
                      video_mode="full", video_dir=args.video_dir, homography_dir=args.homography_dir,
                      crop_cache_dir=args.eth_crop_cache,
                      check_video_mtime=not ignore_crop_video_mtime,
                      check_crop_code=not ignore_crop_video_mtime)

    # same ordering/length assumption; ETHDataset is deterministic
    n = min(len(ds_a), len(ds_b))
    if len(ds_a) != len(ds_b):
        print(f"[viz][warn] ETH dataset length mismatch A={len(ds_a)} B={len(ds_b)}; using {n}")
    loader_a = DataLoader(ds_a, batch_size=1, shuffle=False, num_workers=0, collate_fn=seq_collate_eth)
    loader_b = DataLoader(ds_b, batch_size=1, shuffle=False, num_workers=0, collate_fn=seq_collate_eth)

    # bounds (same for A/B per scene in this sweep, but keep per arm)
    def get_bounds(cfg):
        return float(cfg.fut_traj_min), float(cfg.fut_traj_max), float(cfg.past_traj_min), float(cfg.past_traj_max)

    fmin_a, fmax_a, pmin_a, pmax_a = get_bounds(cfg_a)
    fmin_b, fmax_b, pmin_b, pmax_b = get_bounds(cfg_b)

    records: list[WindowRecord] = []
    it_a = iter(loader_a)
    it_b = iter(loader_b)

    # prefetch scene homography/frame lazily by anchor frame
    frame_cache: dict[int, tuple[np.ndarray, np.ndarray, tuple[int,int], Path]] = {}

    with torch.inference_mode():
        for wi in range(n):
            try:
                ba = next(it_a)
                bb = next(it_b)
            except StopIteration:
                break
            # move tensors
            for b in (ba, bb):
                for k, v in list(b.items()):
                    if torch.is_tensor(v):
                        b[k] = v.to(device)

            # run both models (FlowMatcher.sample; sampling_steps=10 set on cfg)
            K = int(cfg_a.denoising_head_preds)
            set_global_seed(args.seed + wi)
            pred_a, *_ = den_a.sample(ba, num_trajs=K, return_all_states=False)
            set_global_seed(args.seed + wi)
            pred_b, *_ = den_b.sample(bb, num_trajs=K, return_all_states=False)

            # shape normalization handled by module-level to_bkafd()

            B = int(ba["past_traj"].shape[0])
            A = int(ba["past_traj"].shape[1])
            F = int(cfg_a.future_frames)
            K = int(cfg_a.denoising_head_preds)
            pred_a = to_bkafd(pred_a, B, K, A, F, D=2)
            pred_b = to_bkafd(pred_b, B, K, A, F, D=2)

            # unnormalize predictions (meters/world delta-space as per model convention) and GT
            gt_norm_a = ba["fut_traj"]  # [B,A,F,D]
            gt_norm_b = bb["fut_traj"]
            obs_norm_a = ba["past_traj"]

            pred_a_u = unnormalize_min_max(pred_a[..., :2], fmin_a, fmax_a, -1, 1)
            pred_b_u = unnormalize_min_max(pred_b[..., :2], fmin_b, fmax_b, -1, 1)
            gt_a_u = unnormalize_min_max(gt_norm_a[..., :2], fmin_a, fmax_a, -1, 1)
            obs_a_u = unnormalize_min_max(obs_norm_a[..., :2], pmin_a, pmax_a, -1, 1)
            # also unnormalize GT using B bounds for sanity check
            gt_b_u = unnormalize_min_max(gt_norm_b[..., :2], fmin_b, fmax_b, -1, 1)
            if not torch.allclose(gt_a_u, gt_b_u, atol=1e-4, rtol=1e-4):
                print(f"[viz][warn] ETH GT mismatch A/B at window {wi} maxdiff={(gt_a_u-gt_b_u).abs().max().item():.6f}")

            # convert to absolute world coords using original scale anchors
            # past/fut original scale are absolute positions in world coords
            past_orig = ba["past_traj_original_scale"][..., :2].cpu().numpy()  # [B,A,T,2]
            fut_orig = ba["fut_traj_original_scale"][..., :2].cpu().numpy()    # [B,A,F,2]
            # predictions are in normalized relative? In ETH flowmatching setup, fut_traj is normalized relative velocities/positions depending pipeline.
            # Use same reconstruction as trainer: pred are normalized in same space as fut_traj; unnormalize then add last observed abs if relative.
            # We detect by comparing scale: if values look like deltas (small) vs abs. Safer: reconstruct using abs anchor from original.
            obs_world = past_orig[0]
            gt_world = fut_orig[0]
            pred_a_np = pred_a_u[0].detach().cpu().numpy()  # [K,A,F,2]
            pred_b_np = pred_b_u[0].detach().cpu().numpy()
            # The model predicts normalized fut_traj (same target as training). fut_traj_original_scale is absolute future positions.
            # So absolute prediction = unnormalize(pred) in same space as fut_traj_original? Need to mimic trainer inverse.
            # Trainer compares pred_traj (unnormalized by dataset? actually pred in normalized space then unnormalized for metrics) against fut_traj_original_scale.
            # In this codebase, predictions are sampled in normalized space and metrics unnormalize via cfg fut bounds then compare to fut_traj_original_scale? Wait: compute_batch_statistics expects both in same scale.
            # We'll reconstruct absolute by: pred_abs = unnormalize_min_max(pred_norm, fmin,fmax,-1,1) BUT fut_traj_original_scale is already absolute meters; fut_traj normalized is minmax of original scale.
            # Therefore pred_a_u is already absolute-meter-scale comparable to fut_orig.
            pred_a_abs = pred_a_np.transpose(1,0,2,3)  # [A,K,F,2]
            pred_b_abs = pred_b_np.transpose(1,0,2,3)
            gt_abs = gt_world  # [A,F,2]
            obs_abs = obs_world

            ma = compute_window_metrics(pred_a_abs, gt_abs)
            mb = compute_window_metrics(pred_b_abs, gt_abs)

            # background frame/H
            start_frame = int(ds_a.frame_ids[wi]) if hasattr(ds_a, "frame_ids") and len(ds_a.frame_ids) > wi else 0
            # representative anchor: last observed frame index in scene video terms
            anchor = start_frame + max(0, int(cfg_a.past_frames) - 1) * 10
            if anchor not in frame_cache:
                frame_cache[anchor] = _get_eth_scene_frame_and_H(
                    scene,
                    Path(data_dir),
                    anchor,
                    video_dir=args.video_dir,
                    homography_dir=args.homography_dir,
                )
            bg_img, H, orig_res, vid_path = frame_cache[anchor]

            # project to pixels
            obs_pix = _eth_world_to_pixel(obs_abs, scene, H, orig_res)
            gt_pix = _eth_world_to_pixel(gt_abs, scene, H, orig_res)
            pred_a_pix = _eth_world_to_pixel(pred_a_abs, scene, H, orig_res)
            pred_b_pix = _eth_world_to_pixel(pred_b_abs, scene, H, orig_res)

            rec = WindowRecord(
                dataset="eth_ucy",
                scene=scene,
                window_index=wi,
                sample_key={"scene": scene, "window_index": wi, "start_frame": start_frame, "anchor_frame": anchor, "video": str(vid_path)},
                obs=obs_pix,
                gt=gt_pix,
                preds_a=pred_a_pix,
                preds_b=pred_b_pix,
                metrics_a=ma,
                metrics_b=mb,
                bg_image=bg_img,
                bg_extent=(0, bg_img.shape[1], bg_img.shape[0], 0),
                invert_y=True,
                coord_note="world->pixel via utils.eth_ucy_geometry.world_to_pixel; background native video frame",
            )
            records.append(rec)

            if (wi + 1) % 25 == 0:
                print(f"[viz][eth:{scene}] evaluated {wi+1}/{n} windows")

    # cleanup
    del den_a, den_b, loader_a, loader_b, ds_a, ds_b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "scene": scene,
        "dataset": "eth_ucy",
        "runs": {"arm_a": str(run_a), "arm_b": str(run_b)},
        "checkpoints": {"arm_a": str(ckpt_a), "arm_b": str(ckpt_b)},
        "configs": {"arm_a": str(cfgp_a), "arm_b": str(cfgp_b)},
        "num_windows_evaluated": len(records),
    }
    return records, meta


def evaluate_sdd_scene(scene: str, args) -> tuple[list[WindowRecord], dict[str, Any]]:
    torch = _import_torch()
    from torch.utils.data import DataLoader
    from data.agent_crop_window import SDDAgentWindowDataset
    from data.dataloader_sdd_global import SDDGlobalDataset, collate_sdd_global
    from utils.norm_bounds import apply_bounds_to_cfg, load_norm_bounds_from_run
    from utils.normalization import unnormalize_min_max
    from video_encoder.sdd_adapter import expand_sdd_root

    device = args.device
    results_dir = Path(args.sdd_results_dir)
    run_a = _find_stage3_run(results_dir, "sdd", scene, "A")
    run_b = _find_stage3_run(results_dir, "sdd", scene, "B")

    # build models/configs
    from models.backbone_eth_ucy import ETHMotionTransformer
    from models.flow_matching import FlowMatcher

    def build(scene_name, arm, run_dir):
        cfg, cfg_path = _load_run_cfg(run_dir, "cfg/sdd/cor_fm.yml")
        _set_eval_cfg_common(cfg, device)
        mode = "off" if arm == "A" else "full"
        cfg.VIDEO_MODE = mode
        cfg.USE_VIDEO = (mode != "off")
        cfg.VIDEO_FEATURES_ROOT = args.video_features_root
        cfg.USE_AGENT_VIDEO = True
        cfg.USE_TRI_MODAL_FUSION = True
        cfg.USE_CAUSAL_TEMPORAL_FUSION = True
        cfg.AGENT_ENCODER_TYPE = getattr(cfg, "AGENT_ENCODER_TYPE", "resnet18")
        cfg.CROP_SIZE = int(getattr(cfg, "CROP_SIZE", 96))

        cfg.MODEL.CONTEXT_ENCODER.AGENT_ENCODER_TYPE = cfg.AGENT_ENCODER_TYPE
        cfg.MODEL.CONTEXT_ENCODER.USE_AGENT_VIDEO = True
        cfg.MODEL.CONTEXT_ENCODER.USE_TRI_MODAL_FUSION = True
        cfg.MODEL.CONTEXT_ENCODER.USE_CAUSAL_TEMPORAL_FUSION = True
        cfg.MODEL.CONTEXT_ENCODER.VIDEO_MODE = mode
        cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO = (mode != "off")
        cfg.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT = args.video_features_root
        cfg.MODEL.CONTEXT_ENCODER.HELD_OUT_SCENE = scene_name
        cfg.MODEL.CONTEXT_ENCODER.SDD_ROOT = str(args.sdd_root) if args.sdd_root else None

        bounds = load_norm_bounds_from_run(run_dir)
        apply_bounds_to_cfg(cfg, bounds)

        class _Logger:
            def info(self, *a, **k): pass
            def warning(self, *a, **k): pass
            def debug(self, *a, **k): pass

        ckpt = run_dir / "models" / "checkpoint_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint_best.pt: {ckpt}")
        state = _read_ckpt_state(ckpt, device)
        inferred_agents = _infer_agents_from_state(state)
        if inferred_agents is not None:
            _apply_agents_to_cfg(cfg, inferred_agents)

        model = ETHMotionTransformer(model_config=cfg.MODEL, logger=_Logger(), config=cfg)
        denoiser = FlowMatcher(cfg, model, logger=_Logger())
        _load_state_into_denoiser(denoiser, state, ckpt_path=ckpt)
        denoiser.to(device).eval()
        return denoiser, cfg, ckpt, cfg_path

    den_a, cfg_a, ckpt_a, cfgp_a = build(scene, "A", run_a)
    den_b, cfg_b, ckpt_b, cfgp_b = build(scene, "B", run_b)

    if not args.sdd_root:
        raise ValueError("--sdd_root is required for real SDD visualization")
    sdd_root = expand_sdd_root(args.sdd_root)

    # base datasets (A/B same trajectory windows; video features may differ by mode)
    ds_a = SDDGlobalDataset(cfg_a, training=False, sdd_root=sdd_root, held_out_scene=scene, split="test",
                            use_video=(cfg_a.VIDEO_MODE != "off"), video_features_root=args.video_features_root,
                            video_mode=cfg_a.VIDEO_MODE)
    ds_b = SDDGlobalDataset(cfg_b, training=False, sdd_root=sdd_root, held_out_scene=scene, split="test",
                            use_video=(cfg_b.VIDEO_MODE != "off"), video_features_root=args.video_features_root,
                            video_mode=cfg_b.VIDEO_MODE)
    n = min(len(ds_a), len(ds_b))
    if len(ds_a) != len(ds_b):
        print(f"[viz][warn] SDD dataset length mismatch A={len(ds_a)} B={len(ds_b)}; using {n}")

    # crop dataset aligned to ds_a windows
    crop_ds = SDDAgentWindowDataset(sdd_root, ds_a.windows, crop_size=int(getattr(cfg_a, "CROP_SIZE", 96)),
                                    obs_frames=8, padding=0, drop_lost=False, cache_dir=args.sdd_crop_cache)

    def collate_with_crops(batch):
        # batch of indices+items from our custom wrapper
        items = [b["item"] for b in batch]
        out = collate_sdd_global(items)
        crops = torch.stack([b["crops"] for b in batch], dim=0).unsqueeze(1)  # [B,1,T,C,H,W]
        out["agent_crops"] = crops.float()
        out["agent_crops_valid"] = torch.tensor([b["valid"] for b in batch], dtype=torch.bool)
        return out

    class _Wrapper(torch.utils.data.Dataset):
        def __init__(self, base, crops):
            self.base = base
            self.crops = crops
        def __len__(self):
            return min(len(self.base), len(self.crops))
        def __getitem__(self, idx):
            item = self.base[idx]
            c, valid = self.crops[idx]
            c = torch.from_numpy(np.array(c, copy=True))
            return {"item": item, "crops": c, "valid": bool(valid), "idx": idx}

    wrap_a = _Wrapper(ds_a, crop_ds)
    wrap_b = _Wrapper(ds_b, crop_ds)
    la = DataLoader(wrap_a, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_with_crops)
    lb = DataLoader(wrap_b, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_with_crops)

    def get_bounds(cfg):
        return float(cfg.fut_traj_min), float(cfg.fut_traj_max), float(cfg.past_traj_min), float(cfg.past_traj_max)
    fmin_a, fmax_a, pmin_a, pmax_a = get_bounds(cfg_a)
    fmin_b, fmax_b, pmin_b, pmax_b = get_bounds(cfg_b)

    records = []
    ita, itb = iter(la), iter(lb)

    # find a background reference per scene/video
    # SDD windows carry scene/video/anchor via ds_a.windows
    from PIL import Image

    def get_ref(scene_name, video_id):
        for base in [sdd_root / "videos" / scene_name / video_id / "reference.jpg",
                     sdd_root / "annotations" / scene_name / video_id / "reference.jpg"]:
            if base.exists():
                img = np.asarray(Image.open(base).convert("RGB"))
                return img
        # fallback: blank
        return None

    # iterate
    with torch.inference_mode():
        for wi in range(n):
            try:
                ba = next(ita); bb = next(itb)
            except StopIteration:
                break
            for b in (ba, bb):
                for k, v in list(b.items()):
                    if torch.is_tensor(v):
                        b[k] = v.to(device)

            K = int(cfg_a.denoising_head_preds)
            set_global_seed(args.seed + wi)
            pred_a, *_ = den_a.sample(ba, num_trajs=K, return_all_states=False)
            set_global_seed(args.seed + wi)
            pred_b, *_ = den_b.sample(bb, num_trajs=K, return_all_states=False)

            # shape normalization handled by module-level to_bkafd()

            B = int(ba["past_traj"].shape[0]); A = int(ba["past_traj"].shape[1]); F = int(cfg_a.future_frames); K = int(cfg_a.denoising_head_preds)
            pred_a = to_bkafd(pred_a, B, K, A, F, D=2)
            pred_b = to_bkafd(pred_b, B, K, A, F, D=2)

            pred_a_u = unnormalize_min_max(pred_a[..., :2], fmin_a, fmax_a, -1, 1)[0].detach().cpu().numpy().transpose(1,0,2,3)
            pred_b_u = unnormalize_min_max(pred_b[..., :2], fmin_b, fmax_b, -1, 1)[0].detach().cpu().numpy().transpose(1,0,2,3)
            gt = ba["fut_traj_original_scale"][0, :, :, :2].detach().cpu().numpy()
            obs = ba["past_traj_original_scale"][0, :, :, :2].detach().cpu().numpy()
            # SDD original scale is pixel-space absolute coordinates

            ma = compute_window_metrics(pred_a_u, gt)
            mb = compute_window_metrics(pred_b_u, gt)

            # meta
            # ds_a.windows has fields scene_id/video_id/track_id/anchor_frame
            try:
                row = ds_a.windows.rows[wi]
                video_id = row.get("video_id", row.get("video", "video0"))
                if isinstance(video_id, bytes):
                    video_id = video_id.decode("utf-8", errors="ignore")
                track_id = int(row.get("track_id", row.get("agent_id", -1)))
                anchor_frame = int(row.get("anchor_frame", row.get("frame", -1)))
            except Exception:
                video_id, track_id, anchor_frame = "video0", -1, -1

            bg = get_ref(scene, str(video_id))
            extent = (0, bg.shape[1], bg.shape[0], 0) if bg is not None else None

            rec = WindowRecord(
                dataset="sdd", scene=scene, window_index=wi,
                sample_key={"scene": scene, "window_index": wi, "video_id": str(video_id), "track_id": track_id, "anchor_frame": anchor_frame},
                obs=obs, gt=gt, preds_a=pred_a_u, preds_b=pred_b_u,
                metrics_a=ma, metrics_b=mb,
                bg_image=bg, bg_extent=extent, invert_y=True,
                coord_note="SDD native pixel coords; background reference.jpg")
            records.append(rec)
            if (wi + 1) % 25 == 0:
                print(f"[viz][sdd:{scene}] evaluated {wi+1}/{n} windows")

    del den_a, den_b, la, lb, ds_a, ds_b, crop_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    meta = {"scene": scene, "dataset": "sdd", "runs": {"arm_a": str(run_a), "arm_b": str(run_b)},
            "checkpoints": {"arm_a": str(ckpt_a), "arm_b": str(ckpt_b)},
            "configs": {"arm_a": str(cfgp_a), "arm_b": str(cfgp_b)}, "num_windows_evaluated": len(records)}
    return records, meta


# ------------------------------- orchestration ----------------------------

def run_real(args) -> None:
    set_global_seed(args.seed)
    out_root = Path(args.out_dir)
    ensure_dir(out_root)

    datasets = []
    if args.dataset in ("eth_ucy", "all"):
        datasets.append(("eth_ucy", list(ETH_SCENES)))
    if args.dataset in ("sdd", "all"):
        datasets.append(("sdd", list(SDD_SCENES)))

    manifest = {"mode": "real", "seed": args.seed, "num_samples": args.num_samples, "datasets": {}}

    for dataset, scenes in datasets:
        ds_out = ensure_dir(out_root / dataset)
        metrics_payload = {"dataset": dataset, "mode": "real", "seed": args.seed, "scenes": {}}
        flagship: dict[str, WindowRecord] = {}
        for scene in scenes:
            print(f"[viz] === {dataset} / {scene} ===")
            if dataset == "eth_ucy":
                records, meta = evaluate_eth_scene(scene, args)
            else:
                records, meta = evaluate_sdd_scene(scene, args)
            if not records:
                raise RuntimeError(f"No records evaluated for {dataset}/{scene}")
            selected = choose_representative_windows(records, num_samples=args.num_samples)
            fig_paths = render_scene_figure(scene, dataset, records, selected, ds_out)
            flag_id = selected[0]["window_index"] if selected else records[0].window_index
            flagship[scene] = next(r for r in records if r.window_index == flag_id)
            metrics_payload["scenes"][scene] = {
                **meta,
                "selected_windows": selected,
                "all_windows": [r.to_jsonable() for r in records],
                "figure": fig_paths,
                "flagship_window_index": flag_id,
            }
            # free per-scene memory
            del records
            gc.collect()
            try:
                _import_torch().cuda.empty_cache()
            except Exception:
                pass

        save_json(ds_out / "metrics_per_sample.json", metrics_payload)
        save_json(ds_out / "selected_windows.json", {s: metrics_payload["scenes"][s]["selected_windows"] for s in metrics_payload["scenes"]})
        master_name = f"master_{dataset}_comparison"
        master = render_master_figure(dataset, scenes, flagship, ds_out, master_name)
        manifest["datasets"][dataset] = {"out_dir": str(ds_out), "master": master, "metrics": str(ds_out / "metrics_per_sample.json")}

    save_json(out_root / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-3 trajectory visualization (ETH/UCY + SDD)")
    p.add_argument("--dataset", choices=["eth_ucy", "sdd", "all"], default="all")
    p.add_argument("--eth_results_dir", default="results_eth_ucy/cor_fm")
    p.add_argument("--sdd_results_dir", default="results_sdd/cor_fm")
    p.add_argument("--sdd_root", default=None)
    p.add_argument("--eth_data_dir", default=None)
    p.add_argument("--eth_crop_cache", default="cache/eth_crops_96")
    p.add_argument("--sdd_crop_cache", default="cache/sdd_crops_96")
    p.add_argument(
        "--ignore-crop-video-mtime",
        action="store_true",
        help="Opt-in: ignore ETH/UCY crop-cache video mtime and code-hash mismatches (size/homography/integrity checks remain strict). Default is strict.",
    )
    p.add_argument("--video_features_root", default="features/resnet18")
    p.add_argument("--out_dir", default="figures/stage3_trajectories")
    p.add_argument("--num_samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "cpu")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--video_dir", default=None)
    p.add_argument("--homography_dir", default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    if args.dry_run:
        run_dry_run(out_dir, num_samples=args.num_samples, seed=args.seed)
        return
    # default device detection
    if args.device == "cpu":
        try:
            torch = _import_torch()
            if torch.cuda.is_available():
                args.device = "cuda"
        except Exception:
            pass
    run_real(args)


if __name__ == "__main__":
    main()
