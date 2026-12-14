#!/usr/bin/env python3
"""Stage-3 trajectory rollout visualizations for ETH/UCY and SDD.

Renders publication-quality ``Full Frame | Close-Up`` dual panels for selected
windows using locked ``checkpoint_best.pt`` checkpoints.  Window selection modes
(``best``/``worst``/``random``/``mixed``) are deterministic and can be capped
with ``--max_eval_windows``; ``random`` only rolls out the chosen samples.
Supports real-data evaluation and a synthetic ``--dry_run`` mode that requires
no datasets/checkpoints.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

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
    "obs": {
        "color": "#0077B6",
        "linestyle": "-",
        "linewidth": 1.6,
        "marker": "o",
        "markersize": 3.0,
        "label": "Observed past",
    },
    "gt": {
        "color": "#00A878",
        "linestyle": "-",
        "linewidth": 2.0,
        "marker": "*",
        "markersize": 6.0,
        "label": "Ground truth future",
    },
    "samples": {
        "color": "#FF9F1C",
        "linestyle": "-",
        "linewidth": 0.8,
        "alpha": 0.45,
        "marker": "o",
        "markersize": 1.8,
        "label": "K=20 predictions",
    },
    "best": {
        "color": "#E63946",
        "linestyle": "-",
        "linewidth": 2.2,
        "marker": "D",
        "markersize": 3.2,
        "label": "Best-of-20",
    },
    "crop": {"cmap": "viridis", "label": "Past crop boxes"},
}

SELECTION_MODES = ("best", "worst", "random", "mixed")
ARM_CHOICES = ("B", "A", "both")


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


def select_best_of_k(
    preds: np.ndarray, gt: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    raise ValueError(
        f"Unexpected pred shape {tuple(pred.shape)} for B={B},K={K},A={A},F={F},D={D}"
    )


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
    gt: np.ndarray  # [A,F,2]
    preds_a: np.ndarray  # [A,K,F,2]
    preds_b: np.ndarray  # [A,K,F,2]
    metrics_a: dict[str, Any]
    metrics_b: dict[str, Any]
    bg_image: np.ndarray | None = None
    bg_extent: tuple[float, float, float, float] | None = None
    invert_y: bool = False
    coord_note: str = ""
    crop_size: int = 96

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "scene": self.scene,
            "window_index": self.window_index,
            "sample_key": self.sample_key,
            "coord_note": self.coord_note,
            "crop_size": int(self.crop_size),
            "metrics_arm_a": self.metrics_a,
            "metrics_arm_b": self.metrics_b,
            "delta_B_minus_A": {
                "ADE_min": self.metrics_b["ADE_min"] - self.metrics_a["ADE_min"],
                "FDE_min": self.metrics_b["FDE_min"] - self.metrics_a["FDE_min"],
                "MASD": self.metrics_b["MASD"] - self.metrics_a["MASD"],
            },
        }


def choose_representative_windows(
    records: list[WindowRecord],
    num_samples: int = 4,
    arms: tuple[str, ...] = ("A", "B"),
    rank_arm: str = "B",
) -> list[dict[str, Any]]:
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

    has_a = "A" in arms
    has_b = "B" in arms
    rank = "a" if rank_arm == "A" else "b"
    rank_key = "metrics_a" if rank_arm == "A" else "metrics_b"

    if has_a and has_b:
        # 1) B improves most over A (lower ADE_min is better)
        take(
            "b_improves_most",
            sorted(
                idxs,
                key=lambda i: (
                    records[i].metrics_b["ADE_min"] - records[i].metrics_a["ADE_min"]
                ),
            ),
        )
        # 2) A beats B
        take(
            "a_beats_b",
            sorted(
                idxs,
                key=lambda i: (
                    records[i].metrics_a["ADE_min"] - records[i].metrics_b["ADE_min"]
                ),
            ),
        )
    else:
        # Single-arm ranking: show the best and worst window for the run arm.
        take(
            f"{rank}_best",
            sorted(idxs, key=lambda i: records[i].__dict__[rank_key]["ADE_min"]),
        )
        take(
            f"{rank}_worst",
            sorted(
                idxs,
                key=lambda i: records[i].__dict__[rank_key]["ADE_min"],
                reverse=True,
            ),
        )

    # 3) high-diversity / turning trajectory
    def turn_div(i: int) -> float:
        r = records[i]
        rep = r.metrics_a.get("representative_agent", 0)
        gt = r.gt[rep] if r.gt.ndim == 3 else r.gt
        masd = 0.5 * (r.metrics_a["MASD"] + r.metrics_b["MASD"])
        return turn_score(gt) + 0.001 * masd

    take("high_diversity_or_turning", sorted(idxs, key=turn_div, reverse=True))
    # 4) dense multi-agent interaction
    take(
        "dense_multi_agent",
        sorted(
            idxs,
            key=lambda i: (records[i].gt.shape[0], density_score(records[i].obs)),
            reverse=True,
        ),
    )

    # fill remaining
    for i in idxs:
        if len(picks) >= n:
            break
        if i not in used:
            picks.append((f"extra_{len(picks)+1}", i))
            used.add(i)

    out = []
    for sample_index, (reason, i) in enumerate(picks[:n]):
        rec = records[i].to_jsonable()
        rec["selection_reason"] = reason
        rec["sample_index"] = sample_index
        out.append(rec)
    return out


# --------------------------- window planning ------------------------------


def candidate_window_indices(
    num_windows: int, max_eval_windows: int, seed: int
) -> list[int]:
    """Deterministically subsample at most ``max_eval_windows`` candidates.

    ``max_eval_windows <= 0`` (or larger than the split) evaluates everything.
    """
    n = max(0, int(num_windows))
    if n == 0:
        return []
    m = int(max_eval_windows)
    if m <= 0 or m >= n:
        return list(range(n))
    rng = np.random.default_rng(int(seed))
    return [int(i) for i in np.sort(rng.choice(n, size=m, replace=False))]


def random_window_indices(num_windows: int, num_samples: int, seed: int) -> list[int]:
    """Deterministic random choice of windows (seeded ``default_rng``)."""
    n = max(0, int(num_windows))
    if n == 0:
        return []
    k = min(max(0, int(num_samples)), n)
    if k == 0:
        return []
    if k == n:
        return list(range(n))
    rng = np.random.default_rng(int(seed))
    return [int(i) for i in np.sort(rng.choice(n, size=k, replace=False))]


def plan_eval_indices(num_windows: int, args) -> list[int]:
    """Windows that actually need a rollout for the requested selection mode."""
    if getattr(args, "selection", "mixed") == "random":
        return random_window_indices(num_windows, int(args.num_samples), int(args.seed))
    return candidate_window_indices(
        num_windows, int(getattr(args, "max_eval_windows", 256)), int(args.seed)
    )


def _arm_metrics(rec: WindowRecord, arm: str) -> dict[str, Any]:
    return rec.metrics_a if arm == "A" else rec.metrics_b


def select_records(
    records: list[WindowRecord],
    num_samples: int,
    selection: str,
    seed: int,
    rank_arm: str = "B",
    arms: tuple[str, ...] = ("A", "B"),
) -> list[dict[str, Any]]:
    """Rank/subsample already-evaluated records for rendering.

    ``records`` must already be the candidate set (for ``random`` this is the
    fast-path subset chosen before inference).
    """
    if not records:
        return []
    if selection not in SELECTION_MODES:
        raise ValueError(
            f"Unknown selection mode {selection!r}; expected one of {SELECTION_MODES}"
        )

    k = min(max(0, int(num_samples)), len(records))
    if k == 0:
        return []

    if selection == "random":
        return [_selection_entry(records[i], "random", i) for i in range(k)]

    if selection in ("best", "worst"):
        reverse = selection == "worst"
        ordered = sorted(
            range(len(records)),
            key=lambda i: (
                _arm_metrics(records[i], rank_arm)["ADE_min"],
                records[i].window_index,
            ),
            reverse=reverse,
        )[:k]
        reason = f"{selection}_{rank_arm.lower()}"
        return [_selection_entry(records[i], reason, j) for j, i in enumerate(ordered)]

    # mixed
    return choose_representative_windows(
        records, num_samples=k, arms=arms, rank_arm=rank_arm
    )


def _selection_entry(
    rec: WindowRecord, reason: str, sample_index: int
) -> dict[str, Any]:
    entry = rec.to_jsonable()
    entry["selection_reason"] = reason
    entry["sample_index"] = int(sample_index)
    return entry


def _set_limits(
    ax,
    obs: np.ndarray,
    gt: np.ndarray,
    preds: np.ndarray,
    bg_extent=None,
    invert_y=False,
    margin_ratio=0.2,
):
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
            ax.plot(
                k[j, :, 0],
                k[j, :, 1],
                color=STYLE["samples"]["color"],
                alpha=STYLE["samples"]["alpha"] * alpha_mul,
                linewidth=STYLE["samples"]["linewidth"] * lw_mul,
                zorder=2,
            )
        best, idx, _ = select_best_of_k(k[None, ...], g[None, ...])
        b = as_xy(best[0])
        ax.plot(
            o[:, 0],
            o[:, 1],
            color=STYLE["obs"]["color"],
            linestyle=STYLE["obs"]["linestyle"],
            linewidth=STYLE["obs"]["linewidth"] * lw_mul,
            marker=STYLE["obs"]["marker"],
            markersize=STYLE["obs"]["markersize"],
            zorder=4,
        )
        ax.plot(
            g[:, 0],
            g[:, 1],
            color=STYLE["gt"]["color"],
            linestyle=STYLE["gt"]["linestyle"],
            linewidth=STYLE["gt"]["linewidth"] * lw_mul,
            marker=STYLE["gt"]["marker"],
            markersize=STYLE["gt"]["markersize"],
            zorder=5,
        )
        ax.plot(
            b[:, 0],
            b[:, 1],
            color=STYLE["best"]["color"],
            linestyle=STYLE["best"]["linestyle"],
            linewidth=STYLE["best"]["linewidth"] * lw_mul,
            marker=STYLE["best"]["marker"],
            markersize=STYLE["best"]["markersize"],
            zorder=6,
        )
        if ai == rep:
            ax.scatter(
                [g[-1, 0]],
                [g[-1, 1]],
                color=STYLE["gt"]["color"],
                marker="*",
                s=70,
                zorder=7,
            )
            ax.scatter(
                [b[-1, 0]],
                [b[-1, 1]],
                color=STYLE["best"]["color"],
                marker="D",
                s=30,
                zorder=7,
            )

    _set_limits(
        ax,
        obs[rep],
        gt[rep],
        preds[rep],
        bg_extent=rec.bg_extent,
        invert_y=rec.invert_y,
    )
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)
    txt = (
        f"ADE_min={metrics['ADE_min']:.3f}\n"
        f"FDE_min={metrics['FDE_min']:.3f}\n"
        f"MASD={metrics['MASD']:.3f}\n"
        f"N_agents={metrics.get('num_agents', gt.shape[0])}"
    )
    ax.text(
        0.02,
        0.02,
        txt,
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=7,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "alpha": 0.82,
            "edgecolor": "#444444",
        },
    )


def compute_crop_boxes(centers: np.ndarray, crop_size: int | float) -> np.ndarray:
    """Return ``[T, 4]`` ``(x0, y0, x1, y1)`` crop boxes centred on pixel points."""
    c = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    side = float(crop_size)
    half = side / 2.0
    x0 = c[:, 0] - half
    y0 = c[:, 1] - half
    return np.stack([x0, y0, x0 + side, y0 + side], axis=1)


def _robust_limits(
    points: np.ndarray,
    margin_ratio: float = 0.18,
    percentile: float = 99.5,
) -> tuple[float, float, float, float]:
    """Axis limits with percentile outlier clamping and fractional padding."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.size == 0:
        return (0.0, 1.0, 0.0, 1.0)
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    if pts.size == 0:
        return (0.0, 1.0, 0.0, 1.0)
    if len(pts) >= 8:
        lo = np.percentile(pts, 100.0 - percentile, axis=0)
        hi = np.percentile(pts, percentile, axis=0)
    else:
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
    span = np.maximum(hi - lo, 1.0)
    pad = span * float(margin_ratio)
    return (
        float(lo[0] - pad[0]),
        float(hi[0] + pad[0]),
        float(lo[1] - pad[1]),
        float(hi[1] + pad[1]),
    )


def _draw_crop_span(
    ax, boxes: np.ndarray, *, linewidth: float = 1.0, envelope: bool = True
):
    """Draw progressive per-step crop boxes plus their union envelope."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return None
    cmap = plt.get_cmap(STYLE["crop"]["cmap"])
    n = len(boxes)
    for t, (x0, y0, x1, y1) in enumerate(boxes):
        frac = t / max(n - 1, 1)
        color = cmap(0.12 + 0.78 * frac)
        alpha = 0.22 + 0.78 * frac
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=color,
                alpha=alpha,
                linewidth=linewidth,
                zorder=3,
            )
        )
    if not envelope:
        return None
    ux0, uy0 = boxes[:, 0].min(), boxes[:, 1].min()
    ux1, uy1 = boxes[:, 2].max(), boxes[:, 3].max()
    env = Rectangle(
        (ux0, uy0),
        ux1 - ux0,
        uy1 - uy0,
        fill=False,
        edgecolor="#6A4C93",
        linestyle="--",
        linewidth=1.2,
        alpha=0.9,
        zorder=3,
    )
    ax.add_patch(env)
    return (ux0, uy0, ux1, uy1)


def _draw_agent_tracks(
    ax, rec: WindowRecord, arm: str, rep: int, *, scale: float = 1.0
):
    obs = rec.obs
    gt = rec.gt
    preds = rec.preds_a if arm == "A" else rec.preds_b
    for ai in range(gt.shape[0]):
        is_rep = ai == rep
        alpha_mul = 1.0 if is_rep else 0.28
        lw_mul = 1.0 if is_rep else 0.65
        o = as_xy(obs[ai])
        g = as_xy(gt[ai])
        k = as_bundle(preds[ai])
        for j in range(k.shape[0]):
            ax.plot(
                k[j, :, 0],
                k[j, :, 1],
                color=STYLE["samples"]["color"],
                alpha=STYLE["samples"]["alpha"] * alpha_mul,
                linewidth=STYLE["samples"]["linewidth"] * lw_mul * scale,
                zorder=2,
            )
            if is_rep:
                ax.scatter(
                    [k[j, -1, 0]],
                    [k[j, -1, 1]],
                    color=STYLE["samples"]["color"],
                    s=8,
                    alpha=0.8,
                    zorder=2,
                )
        best, _idx, _ = select_best_of_k(k[None, ...], g[None, ...])
        b = as_xy(best[0])
        ax.plot(
            o[:, 0],
            o[:, 1],
            color=STYLE["obs"]["color"],
            linestyle=STYLE["obs"]["linestyle"],
            linewidth=STYLE["obs"]["linewidth"] * lw_mul * scale,
            marker=STYLE["obs"]["marker"],
            markersize=STYLE["obs"]["markersize"] * (1.0 if is_rep else 0.8),
            zorder=4,
        )
        ax.plot(
            g[:, 0],
            g[:, 1],
            color=STYLE["gt"]["color"],
            linestyle=STYLE["gt"]["linestyle"],
            linewidth=STYLE["gt"]["linewidth"] * lw_mul * scale,
            marker=STYLE["gt"]["marker"],
            markersize=STYLE["gt"]["markersize"] * (1.0 if is_rep else 0.7),
            zorder=5,
        )
        ax.plot(
            b[:, 0],
            b[:, 1],
            color=STYLE["best"]["color"],
            linestyle=STYLE["best"]["linestyle"],
            linewidth=STYLE["best"]["linewidth"] * lw_mul * scale,
            marker=STYLE["best"]["marker"],
            markersize=STYLE["best"]["markersize"] * (1.0 if is_rep else 0.7),
            zorder=6,
        )
        if is_rep:
            # Anchor of the observed past (last observed step).
            ax.scatter(
                [o[-1, 0]],
                [o[-1, 1]],
                s=70,
                facecolor="white",
                edgecolor=STYLE["obs"]["color"],
                linewidth=1.5,
                zorder=8,
            )
            ax.scatter(
                [g[-1, 0]],
                [g[-1, 1]],
                color=STYLE["gt"]["color"],
                marker="s",
                s=34,
                zorder=7,
            )
            ax.scatter(
                [b[-1, 0]],
                [b[-1, 1]],
                color=STYLE["best"]["color"],
                marker="D",
                s=30,
                zorder=7,
            )


def _dual_legend_handles(n_obs: int):
    return [
        Line2D(
            [0],
            [0],
            color=STYLE["obs"]["color"],
            lw=2,
            marker="o",
            label=STYLE["obs"]["label"],
        ),
        Rectangle(
            (0, 0),
            1,
            1,
            fill=False,
            edgecolor=plt.get_cmap(STYLE["crop"]["cmap"])(0.7),
            linestyle="-",
            label=f"Past crop boxes (t=1..{n_obs})",
        ),
        Line2D(
            [0],
            [0],
            color=STYLE["gt"]["color"],
            lw=2,
            marker="*",
            label=STYLE["gt"]["label"],
        ),
        Line2D(
            [0],
            [0],
            color=STYLE["samples"]["color"],
            lw=2,
            alpha=0.6,
            marker="o",
            label=STYLE["samples"]["label"],
        ),
        Line2D(
            [0],
            [0],
            color=STYLE["best"]["color"],
            lw=2,
            marker="D",
            label=STYLE["best"]["label"],
        ),
    ]


def render_sample_figure(
    rec: WindowRecord,
    dataset: str,
    selection: str,
    out_dir: Path,
    sample_index: int,
    *,
    rank_arm: str = "B",
    display_arm: str = "B",
    dpi: int = 300,
) -> dict[str, str]:
    """Render one ``1x2`` (Full Frame | Close-Up) publication figure."""
    ensure_dir(out_dir)
    metrics = _arm_metrics(rec, rank_arm)
    preds = rec.preds_a if display_arm == "A" else rec.preds_b
    rep = int(metrics.get("representative_agent", 0))
    rep = max(0, min(rep, rec.gt.shape[0] - 1))

    boxes = compute_crop_boxes(rec.obs[rep], rec.crop_size)
    zoom_pts = np.concatenate(
        [
            np.asarray(rec.obs[rep], dtype=np.float64).reshape(-1, 2),
            np.asarray(rec.gt[rep], dtype=np.float64).reshape(-1, 2),
            as_bundle(preds[rep]).reshape(-1, 2),
            boxes.reshape(-1, 2),
        ],
        axis=0,
    )
    zx0, zx1, zy0, zy1 = _robust_limits(zoom_pts, margin_ratio=0.18)
    if rec.bg_image is not None:
        bh, bw = rec.bg_image.shape[:2]
        zx0, zx1 = max(0.0, zx0), min(float(bw), zx1)
        zy0, zy1 = max(0.0, zy0), min(float(bh), zy1)
        if zx1 <= zx0:
            zx0, zx1 = 0.0, float(bw)
        if zy1 <= zy0:
            zy0, zy1 = 0.0, float(bh)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), squeeze=False)
    ax_full, ax_zoom = axes[0, 0], axes[0, 1]

    for ax, title in ((ax_full, "Full Frame"), (ax_zoom, "Close-Up")):
        if rec.bg_image is not None:
            if rec.bg_extent is not None:
                ax.imshow(
                    rec.bg_image,
                    extent=rec.bg_extent,
                    origin="upper",
                    zorder=0,
                    interpolation="nearest",
                )
            else:
                ax.imshow(
                    rec.bg_image, origin="upper", zorder=0, interpolation="nearest"
                )
        _draw_crop_span(ax, boxes)
        _draw_agent_tracks(ax, rec, display_arm, rep)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(False)
        ax.set_title(title)

    # Full-frame viewport (dashed rectangle showing what the close-up shows).
    if rec.bg_image is not None:
        bh, bw = rec.bg_image.shape[:2]
        ax_full.set_xlim(0, bw)
        ax_full.set_ylim(bh, 0)
    else:
        full_pts = np.concatenate(
            [
                np.asarray(rec.obs, dtype=np.float64).reshape(-1, 2),
                np.asarray(rec.gt, dtype=np.float64).reshape(-1, 2),
                as_bundle(preds).reshape(-1, 2),
                boxes.reshape(-1, 2),
            ],
            axis=0,
        )
        fx0, fx1, fy0, fy1 = _robust_limits(full_pts, margin_ratio=0.12)
        ax_full.set_xlim(fx0, fx1)
        ax_full.set_ylim(fy1, fy0)
    ax_full.add_patch(
        Rectangle(
            (zx0, zy0),
            max(zx1 - zx0, 1e-6),
            max(zy1 - zy0, 1e-6),
            fill=False,
            edgecolor="#111111",
            linestyle="--",
            linewidth=1.4,
            zorder=9,
        )
    )

    ax_zoom.set_xlim(zx0, zx1)
    if rec.invert_y:
        ax_zoom.set_ylim(zy1, zy0)
    else:
        ax_zoom.set_ylim(zy0, zy1)

    n_obs = int(rec.obs[rep].shape[0])
    fig.legend(
        handles=_dual_legend_handles(n_obs),
        loc="lower center",
        ncol=5,
        frameon=True,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        f"{dataset.upper()} / {rec.scene} | Sample #{sample_index} "
        f"(win {rec.window_index}, {selection}) | "
        f"ADE_min={metrics['ADE_min']:.3f}, FDE_min={metrics['FDE_min']:.3f}, MASD={metrics['MASD']:.3f}",
        fontsize=12,
        y=0.995,
    )
    fig.subplots_adjust(left=0.04, right=0.995, top=0.90, bottom=0.13, wspace=0.06)

    stem = f"sample_{sample_index:02d}"
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    # Avoid a second expensive tight-bbox render on every save (the layout is
    # already fixed by subplots_adjust above).  This keeps multi-sample runs fast
    # on CPU while preserving 300 DPI for the PNG.
    with matplotlib.rc_context({"savefig.bbox": None, "savefig.pad_inches": 0.02}):
        fig.savefig(png, dpi=dpi)
        fig.savefig(pdf, dpi=min(dpi, 150))
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def render_selection(
    scene: str,
    dataset: str,
    records: list[WindowRecord],
    selected: list[dict[str, Any]],
    out_dir: Path,
    *,
    selection: str = "mixed",
    rank_arm: str = "B",
    display_arm: str = "B",
    dpi: int = 300,
) -> list[dict[str, str]]:
    ensure_dir(out_dir)
    by_wid = {r.window_index: r for r in records}
    outputs: list[dict[str, str]] = []
    for sample_index, entry in enumerate(selected):
        wid = int(entry["window_index"])
        if wid not in by_wid:
            continue
        paths = render_sample_figure(
            by_wid[wid],
            dataset,
            selection,
            out_dir,
            sample_index,
            rank_arm=rank_arm,
            display_arm=display_arm,
            dpi=dpi,
        )
        entry["images"] = paths
        outputs.append(paths)
    return outputs


def _legend_handles():
    return [
        Line2D(
            [0],
            [0],
            color=STYLE["obs"]["color"],
            lw=2,
            marker="o",
            label=STYLE["obs"]["label"],
        ),
        Line2D(
            [0],
            [0],
            color=STYLE["gt"]["color"],
            lw=2,
            marker="*",
            label=STYLE["gt"]["label"],
        ),
        Line2D(
            [0],
            [0],
            color=STYLE["samples"]["color"],
            lw=2,
            alpha=0.5,
            label=STYLE["samples"]["label"],
        ),
        Line2D(
            [0],
            [0],
            color=STYLE["best"]["color"],
            lw=2,
            marker="D",
            label=STYLE["best"]["label"],
        ),
    ]


def render_scene_figure(
    scene: str,
    dataset: str,
    records: list[WindowRecord],
    selected: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, str]:
    ensure_dir(out_dir)
    sel_indices = [int(s["window_index"]) for s in selected]
    recs = [r for r in records if r.window_index in sel_indices]
    # preserve selection order
    order = {wid: i for i, wid in enumerate(sel_indices)}
    recs.sort(key=lambda r: order.get(r.window_index, 999))
    n = len(recs)
    fig, axes = plt.subplots(
        nrows=n,
        ncols=2,
        figsize=(10.5, 3.2 * n),
        squeeze=False,
        constrained_layout=False,
    )
    for row, rec in enumerate(recs):
        reason = next(
            (
                s["selection_reason"]
                for s in selected
                if s["window_index"] == rec.window_index
            ),
            "",
        )
        _plot_panel(
            axes[row, 0],
            rec,
            "A",
            f"Arm A: Agent-Centric\n{scene} | win {rec.window_index} | {reason}",
        )
        _plot_panel(
            axes[row, 1],
            rec,
            "B",
            f"Arm B: Tri-Modal\n{scene} | win {rec.window_index} | {reason}",
        )
    handles = _legend_handles()
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.suptitle(
        f"Stage 3 Trajectory Rollouts — {dataset.upper()} / {scene} (seeded selection, K=20)",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.985])
    png = out_dir / f"{scene}_stage3_AvsB.png"
    pdf = out_dir / f"{scene}_stage3_AvsB.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def render_master_figure(
    dataset: str,
    scenes: list[str],
    scene_to_record: dict[str, WindowRecord],
    out_dir: Path,
    name: str,
) -> dict[str, str]:
    ensure_dir(out_dir)
    rows = len(scenes)
    fig, axes = plt.subplots(
        nrows=rows,
        ncols=2,
        figsize=(10.5, 2.9 * rows),
        squeeze=False,
        constrained_layout=False,
    )
    for i, scene in enumerate(scenes):
        rec = scene_to_record[scene]
        _plot_panel(axes[i, 0], rec, "A", f"{scene} — Arm A (Agent-Centric)")
        _plot_panel(axes[i, 1], rec, "B", f"{scene} — Arm B (Tri-Modal)")
    handles = _legend_handles()
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 0.002),
    )
    fig.suptitle(
        f"Stage 3 Master Comparison — {dataset.upper()} (1 flagship window/scene)",
        fontsize=14,
        y=0.996,
    )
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
        img[y : y + 2, :, :] = 220
    for x in range(0, width, 40):
        img[:, x : x + 2, :] = 220
    # random "obstacles"
    for _ in range(6):
        x0 = int(rng.integers(40, width - 120))
        y0 = int(rng.integers(40, height - 120))
        img[y0 : y0 + 60, x0 : x0 + 90, :] = rng.integers(
            160, 210, size=(1, 1, 3), dtype=np.uint8
        )
    return img


def make_synthetic_records(
    dataset: str, scenes: list[str], n_windows: int = 6, seed: int = 42
) -> dict[str, list[WindowRecord]]:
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
                start = np.array(
                    [
                        base_x + 50 * a + rng.normal(0, 5),
                        base_y + 30 * a + rng.normal(0, 5),
                    ]
                )
                vel = np.array([6.0 + rng.normal(0, 1.0), 2.5 + rng.normal(0, 1.0)])
                turn = (rng.normal(0, 0.08) + (0.12 if wi % 3 == 2 else 0.0)) * (
                    1 if a % 2 == 0 else -1
                )
                pts = [start + vel * t for t in range(t_obs + t_fut)]
                # add turn to future
                for t in range(t_obs, t_obs + t_fut):
                    ang = turn * (t - t_obs)
                    rot = np.array(
                        [
                            [math.cos(ang), -math.sin(ang)],
                            [math.sin(ang), math.cos(ang)],
                        ]
                    )
                    pts[t] = pts[t_obs - 1] + rot @ (vel * (t - (t_obs - 1)))
                obs[a] = np.stack(pts[:t_obs])
                gt[a] = np.stack(pts[t_obs:])
                # samples around GT
                for kk in range(k):
                    noise_a = rng.normal(0, 6.0 + 0.5 * a, size=(t_fut, 2))
                    noise_b = rng.normal(0, 5.0 + 0.4 * a, size=(t_fut, 2))
                    bias_b = np.linspace(0, -2.0, t_fut)[:, None] * np.array(
                        [[1.0, 0.5]]
                    )  # B slightly better on some
                    pa[a, kk] = gt[a] + np.cumsum(noise_a * 0.15, axis=0)
                    pb[a, kk] = (
                        gt[a]
                        + np.cumsum(noise_b * 0.12, axis=0)
                        + bias_b * (0.3 if wi % 2 == 0 else -0.2)
                    )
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
                sample_key={
                    "synthetic": True,
                    "scene": scene,
                    "window": wi,
                    "n_agents": n_agents,
                },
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


def run_dry_run(out_dir: Path, args) -> None:
    num_samples = int(args.num_samples)
    seed = int(args.seed)
    selection = str(args.selection)
    rank_arm = str(args.rank_arm)
    display_arm = "B" if args.arm in ("B", "both") else "A"
    set_global_seed(seed)
    all_outputs = {}
    datasets = []
    if args.dataset in ("eth_ucy", "all"):
        datasets.append(("eth_ucy", list(ETH_SCENES)))
    if args.dataset in ("sdd", "all"):
        datasets.append(("sdd", list(SDD_SCENES)))
    for dataset, scenes in datasets:
        n_windows = max(12, num_samples + 2)
        data = make_synthetic_records(dataset, scenes, n_windows=n_windows, seed=seed)
        ds_out = ensure_dir(out_dir / dataset)
        metrics_payload = {
            "dataset": dataset,
            "mode": "dry_run",
            "seed": seed,
            "selection": selection,
            "scenes": {},
        }
        flagship: dict[str, WindowRecord] = {}
        for scene, recs in data.items():
            eval_idx = plan_eval_indices(len(recs), args)
            candidates = [recs[i] for i in eval_idx]
            selected = select_records(
                candidates,
                num_samples=num_samples,
                selection=selection,
                seed=seed,
                rank_arm=rank_arm,
            )
            scene_out = ensure_dir(ds_out / scene)
            render_selection(
                scene,
                dataset,
                candidates,
                selected,
                scene_out,
                selection=selection,
                rank_arm=rank_arm,
                display_arm=display_arm,
            )
            scene_manifest = {
                "dataset": dataset,
                "scene": scene,
                "mode": "dry_run",
                "selection": selection,
                "rank_arm": rank_arm,
                "seed": seed,
                "num_samples_requested": num_samples,
                "num_windows_total": len(recs),
                "num_windows_evaluated": len(candidates),
                "selected": selected,
            }
            save_json(scene_out / "selection_manifest.json", scene_manifest)
            metrics_payload["scenes"][scene] = {
                "num_windows_evaluated": len(candidates),
                "selected_windows": selected,
                "all_windows": [r.to_jsonable() for r in recs],
                "selection_manifest": str(scene_out / "selection_manifest.json"),
            }
            flag_id = selected[0]["window_index"] if selected else recs[0].window_index
            flagship[scene] = next(r for r in recs if r.window_index == flag_id)

        save_json(ds_out / "metrics_per_sample.json", metrics_payload)
        save_json(
            ds_out / "selected_windows.json",
            {
                s: metrics_payload["scenes"][s]["selected_windows"]
                for s in metrics_payload["scenes"]
            },
        )
        master_name = f"master_{dataset}_comparison"
        master = render_master_figure(dataset, scenes, flagship, ds_out, master_name)
        all_outputs[dataset] = {"out_dir": str(ds_out), "master": master}

    save_json(
        out_dir / "dry_run_manifest.json",
        {
            "mode": "dry_run",
            "seed": seed,
            "selection": selection,
            "outputs": all_outputs,
        },
    )
    print(
        json.dumps(
            {"dry_run": True, "out_dir": str(out_dir), "outputs": all_outputs}, indent=2
        )
    )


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
        raise FileNotFoundError(
            f"No Stage-3 run dir for dataset={dataset} scene={scene} arm={arm} under {results_dir} ({pattern})"
        )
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
        raise FileNotFoundError(
            f"Ambiguous Stage-3 runs for {dataset}/{scene}/{arm}: {[p.name for p in pool]}"
        )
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
        if k.endswith("agent_query_embedding.weight") or k.endswith(
            "agent_order_embedding.weight"
        ):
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
        print(
            f"[viz] ckpt load: missing={len(missing)} unexpected={len(unexpected)} ({name})"
        )
    return denoiser, missing, unexpected


def _load_checkpoint_into_denoiser(denoiser, ckpt_path: Path, device: str):
    state = _read_ckpt_state(ckpt_path, device)
    denoiser, _, _ = _load_state_into_denoiser(denoiser, state, ckpt_path=ckpt_path)
    return denoiser


def _find_sdd_video_for_anchor(
    sdd_root: Path, scene: str, anchor_frame: int
) -> tuple[str, Path | None]:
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
    cfg.USE_VIDEO = mode != "off"
    cfg.VIDEO_FEATURES_ROOT = args.video_features_root

    # ensure model config picks these up
    cfg.MODEL.CONTEXT_ENCODER.AGENT_ENCODER_TYPE = cfg.AGENT_ENCODER_TYPE
    cfg.MODEL.CONTEXT_ENCODER.USE_AGENT_VIDEO = True
    cfg.MODEL.CONTEXT_ENCODER.USE_TRI_MODAL_FUSION = True
    cfg.MODEL.CONTEXT_ENCODER.USE_CAUSAL_TEMPORAL_FUSION = True
    cfg.MODEL.CONTEXT_ENCODER.VIDEO_MODE = mode
    cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO = mode != "off"
    cfg.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT = args.video_features_root

    # bounds
    bounds = load_norm_bounds_from_run(run_dir)
    apply_bounds_to_cfg(cfg, bounds)

    class _Logger:
        def info(self, *a, **k):
            pass

        def warning(self, *a, **k):
            pass

        def debug(self, *a, **k):
            pass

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


def absolutize_future(
    obs_abs: np.ndarray, gt_rel: np.ndarray, preds_rel: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct absolute future trajectories from last-observed-relative ones.

    ETH/UCY and SDD datasets store ``fut_traj_original_scale`` as
    ``future_abs - obs_abs[:, -1:, :]`` (per agent). The model predicts in that
    same relative frame, so predictions/GT must be anchored back to the last
    observed absolute position before projection/plotting.

    Args:
        obs_abs: ``[A, T_obs, 2]`` absolute observed trajectory.
        gt_rel: ``[A, T_pred, 2]`` future GT, relative to last observed step.
        preds_rel: ``[A, K, T_pred, 2]`` sampled futures, same relative frame.

    Returns:
        ``(gt_abs, preds_abs)`` with the same shapes as ``gt_rel``/``preds_rel``.
    """
    obs = np.asarray(obs_abs, dtype=np.float64)
    gt = np.asarray(gt_rel, dtype=np.float64)
    preds = np.asarray(preds_rel, dtype=np.float64)
    if obs.ndim != 3 or obs.shape[-1] < 2:
        raise ValueError(f"obs_abs must be [A,T,2+], got {obs.shape}")
    if gt.ndim != 3 or gt.shape[-1] < 2:
        raise ValueError(f"gt_rel must be [A,F,2+], got {gt.shape}")
    if preds.ndim != 4 or preds.shape[-1] < 2:
        raise ValueError(f"preds_rel must be [A,K,F,2+], got {preds.shape}")
    anchor = obs[:, -1:, :2]  # [A,1,2]
    gt_abs = gt[..., :2] + anchor
    preds_abs = preds[..., :2] + anchor[:, None, :, :]
    return gt_abs, preds_abs


def _eth_world_to_pixel(
    pts_world: np.ndarray, scene: str, H: np.ndarray, orig_res: tuple[int, int]
):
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


def _requested_arms(args) -> list[str]:
    arm = getattr(args, "arm", "B")
    return ["B", "A"] if arm == "both" else [arm]


def _display_arm(args) -> str:
    return "B" if getattr(args, "arm", "B") in ("B", "both") else "A"


def evaluate_eth_scene(scene: str, args) -> tuple[list[WindowRecord], dict[str, Any]]:
    torch = _import_torch()
    from torch.utils.data import DataLoader, Subset

    from data.dataloader_eth_ucy import ETHDataset, seq_collate_eth
    from utils.normalization import unnormalize_min_max

    device = args.device
    arms = _requested_arms(args)
    results_dir = Path(args.eth_results_dir)
    runs = {a: _find_stage3_run(results_dir, "eth_ucy", scene, a) for a in arms}

    denoisers: dict[str, Any] = {}
    cfgs: dict[str, Any] = {}
    ckpts: dict[str, Path] = {}
    cfgps: dict[str, Path] = {}
    for arm in arms:
        den, cfg, ckpt, cfgp = _build_eth_denoiser_for_run(
            runs[arm], scene, arm, args, device
        )
        denoisers[arm], cfgs[arm], ckpts[arm], cfgps[arm] = den, cfg, ckpt, cfgp

    data_dir = args.eth_data_dir
    if not data_dir:
        raise ValueError("--eth_data_dir is required for real ETH/UCY visualization")

    ignore_crop_video_mtime = bool(getattr(args, "ignore_crop_video_mtime", False))
    datasets: dict[str, Any] = {}
    for arm in arms:
        video_mode = "off" if arm == "A" else "full"
        datasets[arm] = ETHDataset(
            cfg=cfgs[arm],
            training=False,
            data_dir=data_dir,
            subset=scene,
            video_mode=video_mode,
            video_dir=args.video_dir,
            homography_dir=args.homography_dir,
            crop_cache_dir=args.eth_crop_cache,
            check_video_mtime=not ignore_crop_video_mtime,
            check_crop_code=not ignore_crop_video_mtime,
        )

    ref_arm = arms[0]
    ds_ref = datasets[ref_arm]
    cfg_ref = cfgs[ref_arm]
    n = min(len(ds) for ds in datasets.values())
    if len({len(ds) for ds in datasets.values()}) > 1:
        lengths = {a: len(ds) for a, ds in datasets.items()}
        print(f"[viz][warn] ETH dataset length mismatch {lengths}; using {n}")

    eval_indices = plan_eval_indices(n, args)
    if not eval_indices:
        return [], {
            "scene": scene,
            "dataset": "eth_ucy",
            "num_windows_evaluated": 0,
            "arms": arms,
        }

    def get_bounds(cfg):
        return (
            float(cfg.fut_traj_min),
            float(cfg.fut_traj_max),
            float(cfg.past_traj_min),
            float(cfg.past_traj_max),
        )

    bounds = {a: get_bounds(cfgs[a]) for a in arms}

    loaders = [
        DataLoader(
            Subset(datasets[a], eval_indices),
            batch_size=int(args.eval_batch_size),
            shuffle=False,
            num_workers=0,
            collate_fn=seq_collate_eth,
        )
        for a in arms
    ]

    records: list[WindowRecord] = []
    frame_cache: dict[int, tuple[np.ndarray, np.ndarray, tuple[int, int], Path]] = {}

    with torch.inference_mode():
        for batch_tuple in zip(*loaders):
            batches = {a: b for a, b in zip(arms, batch_tuple)}
            ref_batch = batches[ref_arm]
            batch_indices = [int(i) for i in ref_batch["index"].reshape(-1).tolist()]
            for b in batches.values():
                for k, v in list(b.items()):
                    if torch.is_tensor(v):
                        b[k] = v.to(device)

            B = int(ref_batch["past_traj"].shape[0])
            A = int(ref_batch["past_traj"].shape[1])
            F = int(cfg_ref.future_frames)
            K = int(cfg_ref.denoising_head_preds)

            preds_u: dict[str, np.ndarray] = {}
            for arm in arms:
                fmin, fmax, _pmin, _pmax = bounds[arm]
                set_global_seed(args.seed + batch_indices[0])
                pred, *_ = denoisers[arm].sample(
                    batches[arm], num_trajs=K, return_all_states=False
                )
                pred = to_bkafd(pred, B, K, A, F, D=2)
                pred = unnormalize_min_max(pred[..., :2], fmin, fmax, -1, 1)
                preds_u[arm] = pred.detach().cpu().numpy()  # [B,K,A,F,2]

            gt_orig = (
                ref_batch["fut_traj_original_scale"][..., :2].cpu().numpy()
            )  # [B,A,F,2]
            obs_orig = (
                ref_batch["past_traj_original_scale"][..., :2].cpu().numpy()
            )  # [B,A,T,2]

            for bi, wi in enumerate(batch_indices):
                obs_abs = obs_orig[bi]
                gt_rel = gt_orig[bi]
                per_arm_preds_rel = {
                    a: preds_u[a][bi].transpose(1, 0, 2, 3)
                    for a in arms  # [A,K,F,2], rel-to-last-observed
                }
                fallback = arms[0]
                per_arm_abs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                per_arm_metrics: dict[str, dict[str, Any]] = {}
                for a in arms:
                    gt_abs, pred_abs = absolutize_future(
                        obs_abs, gt_rel, per_arm_preds_rel[a]
                    )
                    per_arm_abs[a] = (gt_abs, pred_abs)
                    per_arm_metrics[a] = compute_window_metrics(pred_abs, gt_abs)

                start_frame = (
                    int(ds_ref.frame_ids[wi])
                    if hasattr(ds_ref, "frame_ids") and len(ds_ref.frame_ids) > wi
                    else 0
                )
                from utils.eth_ucy_geometry import annotation_step

                step = annotation_step(scene)
                anchor = start_frame + max(0, int(cfg_ref.past_frames) - 1) * step
                if anchor not in frame_cache:
                    frame_cache[anchor] = _get_eth_scene_frame_and_H(
                        scene,
                        Path(data_dir),
                        anchor,
                        video_dir=args.video_dir,
                        homography_dir=args.homography_dir,
                    )
                bg_img, H, orig_res, vid_path = frame_cache[anchor]

                obs_pix = _eth_world_to_pixel(obs_abs, scene, H, orig_res)
                gt_fallback, pred_fallback = per_arm_abs[fallback]
                gt_pix = _eth_world_to_pixel(gt_fallback, scene, H, orig_res)
                per_arm_pix = {
                    a: _eth_world_to_pixel(per_arm_abs[a][1], scene, H, orig_res)
                    for a in arms
                }
                # Use per-arm GT projection only for display consistency; both arms
                # share the same normalized GT/bounds in this pipeline.
                gt_pix_by_arm = {
                    a: _eth_world_to_pixel(per_arm_abs[a][0], scene, H, orig_res)
                    for a in arms
                }
                display_gt = gt_pix_by_arm.get(_display_arm(args), gt_pix)

                rec = WindowRecord(
                    dataset="eth_ucy",
                    scene=scene,
                    window_index=wi,
                    sample_key={
                        "scene": scene,
                        "window_index": wi,
                        "start_frame": start_frame,
                        "anchor_frame": anchor,
                        "video": str(vid_path),
                    },
                    obs=obs_pix,
                    gt=display_gt,
                    preds_a=per_arm_pix.get("A", per_arm_pix[fallback]),
                    preds_b=per_arm_pix.get("B", per_arm_pix[fallback]),
                    metrics_a=per_arm_metrics.get("A", per_arm_metrics[fallback]),
                    metrics_b=per_arm_metrics.get("B", per_arm_metrics[fallback]),
                    bg_image=bg_img,
                    bg_extent=(0, bg_img.shape[1], bg_img.shape[0], 0),
                    invert_y=True,
                    coord_note=(
                        "world->pixel via utils.eth_ucy_geometry.world_to_pixel; "
                        "fut/preds reconstructed as last-observed-absolute before projection"
                    ),
                    crop_size=int(getattr(cfg_ref, "CROP_SIZE", 96)),
                )
                records.append(rec)

            done = len(records)
            if done % 25 == 0 or done == len(eval_indices):
                print(
                    f"[viz][eth:{scene}] evaluated {done}/{len(eval_indices)} selected windows"
                )

    for arm in arms:
        del denoisers[arm], datasets[arm]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "scene": scene,
        "dataset": "eth_ucy",
        "arms": arms,
        "runs": {f"arm_{a.lower()}": str(runs[a]) for a in arms},
        "checkpoints": {f"arm_{a.lower()}": str(ckpts[a]) for a in arms},
        "configs": {f"arm_{a.lower()}": str(cfgps[a]) for a in arms},
        "num_windows_total": n,
        "num_windows_evaluated": len(records),
        "eval_window_indices": eval_indices,
    }
    return records, meta


def evaluate_sdd_scene(scene: str, args) -> tuple[list[WindowRecord], dict[str, Any]]:
    torch = _import_torch()
    from torch.utils.data import DataLoader, Subset

    from data.agent_crop_window import SDDAgentWindowDataset
    from data.dataloader_sdd_global import SDDGlobalDataset, collate_sdd_global
    from utils.norm_bounds import apply_bounds_to_cfg, load_norm_bounds_from_run
    from utils.normalization import unnormalize_min_max
    from video_encoder.sdd_adapter import expand_sdd_root

    device = args.device
    arms = _requested_arms(args)
    results_dir = Path(args.sdd_results_dir)
    runs = {a: _find_stage3_run(results_dir, "sdd", scene, a) for a in arms}

    # build models/configs
    from models.backbone_eth_ucy import ETHMotionTransformer
    from models.flow_matching import FlowMatcher

    def build(scene_name, arm, run_dir):
        cfg, cfg_path = _load_run_cfg(run_dir, "cfg/sdd/cor_fm.yml")
        _set_eval_cfg_common(cfg, device)
        mode = "off" if arm == "A" else "full"
        cfg.VIDEO_MODE = mode
        cfg.USE_VIDEO = mode != "off"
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
        cfg.MODEL.CONTEXT_ENCODER.USE_VIDEO = mode != "off"
        cfg.MODEL.CONTEXT_ENCODER.VIDEO_FEATURES_ROOT = args.video_features_root
        cfg.MODEL.CONTEXT_ENCODER.HELD_OUT_SCENE = scene_name
        cfg.MODEL.CONTEXT_ENCODER.SDD_ROOT = (
            str(args.sdd_root) if args.sdd_root else None
        )

        bounds = load_norm_bounds_from_run(run_dir)
        apply_bounds_to_cfg(cfg, bounds)

        class _Logger:
            def info(self, *a, **k):
                pass

            def warning(self, *a, **k):
                pass

            def debug(self, *a, **k):
                pass

        ckpt = run_dir / "models" / "checkpoint_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint_best.pt: {ckpt}")
        state = _read_ckpt_state(ckpt, device)
        inferred_agents = _infer_agents_from_state(state)
        if inferred_agents is not None:
            _apply_agents_to_cfg(cfg, inferred_agents)

        model = ETHMotionTransformer(
            model_config=cfg.MODEL, logger=_Logger(), config=cfg
        )
        denoiser = FlowMatcher(cfg, model, logger=_Logger())
        _load_state_into_denoiser(denoiser, state, ckpt_path=ckpt)
        denoiser.to(device).eval()
        return denoiser, cfg, ckpt, cfg_path

    denoisers: dict[str, Any] = {}
    cfgs: dict[str, Any] = {}
    ckpts: dict[str, Path] = {}
    cfgps: dict[str, Path] = {}
    for arm in arms:
        den, cfg, ckpt, cfgp = build(scene, arm, runs[arm])
        denoisers[arm], cfgs[arm], ckpts[arm], cfgps[arm] = den, cfg, ckpt, cfgp

    if not args.sdd_root:
        raise ValueError("--sdd_root is required for real SDD visualization")
    sdd_root = expand_sdd_root(args.sdd_root)

    datasets: dict[str, Any] = {}
    for arm in arms:
        datasets[arm] = SDDGlobalDataset(
            cfgs[arm],
            training=False,
            sdd_root=sdd_root,
            held_out_scene=scene,
            split="test",
            use_video=(cfgs[arm].VIDEO_MODE != "off"),
            video_features_root=args.video_features_root,
            video_mode=cfgs[arm].VIDEO_MODE,
        )

    ref_arm = arms[0]
    ds_ref = datasets[ref_arm]
    cfg_ref = cfgs[ref_arm]
    n = min(len(ds) for ds in datasets.values())
    if len({len(ds) for ds in datasets.values()}) > 1:
        lengths = {a: len(ds) for a, ds in datasets.items()}
        print(f"[viz][warn] SDD dataset length mismatch {lengths}; using {n}")

    eval_indices = plan_eval_indices(n, args)
    if not eval_indices:
        return [], {
            "scene": scene,
            "dataset": "sdd",
            "num_windows_evaluated": 0,
            "arms": arms,
        }

    # crop dataset aligned to the reference arm's windows
    crop_ds = SDDAgentWindowDataset(
        sdd_root,
        ds_ref.windows,
        crop_size=int(getattr(cfg_ref, "CROP_SIZE", 96)),
        obs_frames=8,
        padding=0,
        drop_lost=False,
        cache_dir=args.sdd_crop_cache,
    )

    def collate_with_crops(batch):
        items = [b["item"] for b in batch]
        out = collate_sdd_global(items)
        crops = torch.stack([b["crops"] for b in batch], dim=0).unsqueeze(
            1
        )  # [B,1,T,C,H,W]
        out["agent_crops"] = crops.float()
        out["agent_crops_valid"] = torch.tensor(
            [b["valid"] for b in batch], dtype=torch.bool
        )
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

    loaders = [
        DataLoader(
            Subset(_Wrapper(datasets[a], crop_ds), eval_indices),
            batch_size=int(args.eval_batch_size),
            shuffle=False,
            num_workers=0,
            collate_fn=collate_with_crops,
        )
        for a in arms
    ]

    def get_bounds(cfg):
        return (
            float(cfg.fut_traj_min),
            float(cfg.fut_traj_max),
            float(cfg.past_traj_min),
            float(cfg.past_traj_max),
        )

    bounds = {a: get_bounds(cfgs[a]) for a in arms}

    records: list[WindowRecord] = []

    from PIL import Image

    ref_cache: dict[tuple[str, str], np.ndarray | None] = {}

    def get_ref(scene_name, video_id):
        key = (scene_name, video_id)
        if key in ref_cache:
            return ref_cache[key]
        img = None
        for base in [
            sdd_root / "videos" / scene_name / video_id / "reference.jpg",
            sdd_root / "annotations" / scene_name / video_id / "reference.jpg",
        ]:
            if base.exists():
                img = np.asarray(Image.open(base).convert("RGB"))
                break
        ref_cache[key] = img
        return img

    with torch.inference_mode():
        for batch_tuple in zip(*loaders):
            batches = {a: b for a, b in zip(arms, batch_tuple)}
            ref_batch = batches[ref_arm]
            batch_indices = [int(i) for i in ref_batch["index"].reshape(-1).tolist()]
            for b in batches.values():
                for k, v in list(b.items()):
                    if torch.is_tensor(v):
                        b[k] = v.to(device)

            B = int(ref_batch["past_traj"].shape[0])
            A = int(ref_batch["past_traj"].shape[1])
            F = int(cfg_ref.future_frames)
            K = int(cfg_ref.denoising_head_preds)

            preds_u: dict[str, np.ndarray] = {}
            for arm in arms:
                fmin, fmax, _pmin, _pmax = bounds[arm]
                set_global_seed(args.seed + batch_indices[0])
                pred, *_ = denoisers[arm].sample(
                    batches[arm], num_trajs=K, return_all_states=False
                )
                pred = to_bkafd(pred, B, K, A, F, D=2)
                pred = unnormalize_min_max(pred[..., :2], fmin, fmax, -1, 1)
                preds_u[arm] = pred.detach().cpu().numpy()  # [B,K,A,F,2]

            gt_all = (
                ref_batch["fut_traj_original_scale"][..., :2].cpu().numpy()
            )  # [B,A,F,2]
            obs_all = (
                ref_batch["past_traj_original_scale"][..., :2].cpu().numpy()
            )  # [B,A,T,2]

            for bi, wi in enumerate(batch_indices):
                gt_rel = gt_all[bi]
                obs_abs = obs_all[bi]
                per_arm_preds_rel = {
                    a: preds_u[a][bi].transpose(1, 0, 2, 3) for a in arms
                }
                fallback = arms[0]
                per_arm_abs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                per_arm_metrics: dict[str, dict[str, Any]] = {}
                for a in arms:
                    gt_abs, pred_abs = absolutize_future(
                        obs_abs, gt_rel, per_arm_preds_rel[a]
                    )
                    per_arm_abs[a] = (gt_abs, pred_abs)
                    per_arm_metrics[a] = compute_window_metrics(pred_abs, gt_abs)
                gt_fallback, _ = per_arm_abs[fallback]

                video_id = str(ds_ref.windows.video_id(wi))
                track_id = int(ds_ref.windows.track_id(wi))
                anchor_frame = int(ds_ref.windows.anchor_frame(wi))

                bg = get_ref(scene, video_id)
                extent = (0, bg.shape[1], bg.shape[0], 0) if bg is not None else None

                rec = WindowRecord(
                    dataset="sdd",
                    scene=scene,
                    window_index=wi,
                    sample_key={
                        "scene": scene,
                        "window_index": wi,
                        "video_id": video_id,
                        "track_id": track_id,
                        "anchor_frame": anchor_frame,
                    },
                    obs=obs_abs,
                    gt=gt_fallback,
                    preds_a=per_arm_abs.get("A", per_arm_abs[fallback])[1],
                    preds_b=per_arm_abs.get("B", per_arm_abs[fallback])[1],
                    metrics_a=per_arm_metrics.get("A", per_arm_metrics[fallback]),
                    metrics_b=per_arm_metrics.get("B", per_arm_metrics[fallback]),
                    bg_image=bg,
                    bg_extent=extent,
                    invert_y=True,
                    coord_note=(
                        "SDD native pixel coords; fut/preds reconstructed as "
                        "last-observed-absolute before plotting"
                    ),
                    crop_size=int(getattr(cfg_ref, "CROP_SIZE", 96)),
                )
                records.append(rec)

            done = len(records)
            if done % 25 == 0 or done == len(eval_indices):
                print(
                    f"[viz][sdd:{scene}] evaluated {done}/{len(eval_indices)} selected windows"
                )

    for arm in arms:
        del denoisers[arm], datasets[arm]
    del crop_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    meta = {
        "scene": scene,
        "dataset": "sdd",
        "arms": arms,
        "runs": {f"arm_{a.lower()}": str(runs[a]) for a in arms},
        "checkpoints": {f"arm_{a.lower()}": str(ckpts[a]) for a in arms},
        "configs": {f"arm_{a.lower()}": str(cfgps[a]) for a in arms},
        "num_windows_total": n,
        "num_windows_evaluated": len(records),
        "eval_window_indices": eval_indices,
    }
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

    manifest = {
        "mode": "real",
        "seed": args.seed,
        "num_samples": args.num_samples,
        "selection": args.selection,
        "arm": args.arm,
        "rank_arm": args.rank_arm,
        "max_eval_windows": args.max_eval_windows,
        "eval_batch_size": args.eval_batch_size,
        "datasets": {},
    }
    # Ranking requires the arm's metrics; fall back to the run arm when the
    # requested rank arm was not evaluated.
    rank_arm = args.rank_arm if args.arm in ("both", args.rank_arm) else args.arm

    for dataset, scenes in datasets:
        ds_out = ensure_dir(out_root / dataset)
        metrics_payload = {
            "dataset": dataset,
            "mode": "real",
            "seed": args.seed,
            "selection": args.selection,
            "arm": args.arm,
            "rank_arm": rank_arm,
            "scenes": {},
        }
        flagship: dict[str, WindowRecord] = {}
        for scene in scenes:
            print(f"[viz] === {dataset} / {scene} ===")
            if dataset == "eth_ucy":
                records, meta = evaluate_eth_scene(scene, args)
            else:
                records, meta = evaluate_sdd_scene(scene, args)
            if not records:
                raise RuntimeError(f"No records evaluated for {dataset}/{scene}")
            selected = select_records(
                records,
                num_samples=args.num_samples,
                selection=args.selection,
                seed=args.seed,
                rank_arm=rank_arm,
                arms=tuple(meta.get("arms", _requested_arms(args))),
            )
            scene_out = ensure_dir(ds_out / scene)
            render_selection(
                scene,
                dataset,
                records,
                selected,
                scene_out,
                selection=args.selection,
                rank_arm=rank_arm,
                display_arm=_display_arm(args),
            )
            scene_manifest = {
                "dataset": dataset,
                "scene": scene,
                "mode": "real",
                "selection": args.selection,
                "rank_arm": rank_arm,
                "display_arm": _display_arm(args),
                "seed": args.seed,
                "num_samples_requested": args.num_samples,
                "num_windows_total": meta.get("num_windows_total"),
                "num_windows_evaluated": meta.get("num_windows_evaluated"),
                "eval_window_indices": meta.get("eval_window_indices", []),
                "selected": selected,
            }
            save_json(scene_out / "selection_manifest.json", scene_manifest)
            flag_id = (
                selected[0]["window_index"] if selected else records[0].window_index
            )
            flagship[scene] = next(r for r in records if r.window_index == flag_id)
            metrics_payload["scenes"][scene] = {
                **meta,
                "selected_windows": selected,
                "all_windows": [r.to_jsonable() for r in records],
                "selection_manifest": str(scene_out / "selection_manifest.json"),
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
        save_json(
            ds_out / "selected_windows.json",
            {
                s: metrics_payload["scenes"][s]["selected_windows"]
                for s in metrics_payload["scenes"]
            },
        )
        master_name = f"master_{dataset}_comparison"
        master = render_master_figure(dataset, scenes, flagship, ds_out, master_name)
        manifest["datasets"][dataset] = {
            "out_dir": str(ds_out),
            "master": master,
            "metrics": str(ds_out / "metrics_per_sample.json"),
        }

    save_json(out_root / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage-3 trajectory visualization (ETH/UCY + SDD)"
    )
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
    p.add_argument(
        "--num-samples",
        "--num_samples",
        dest="num_samples",
        type=int,
        default=10,
        help="Number of windows to render per scene (default 10).",
    )
    p.add_argument(
        "--selection",
        choices=list(SELECTION_MODES),
        default="mixed",
        help="Window selection mode (default mixed).",
    )
    p.add_argument(
        "--max-eval-windows",
        "--max_eval_windows",
        dest="max_eval_windows",
        type=int,
        default=256,
        help="Max candidate windows ranked for best/worst/mixed; 0 evaluates all (default 256).",
    )
    p.add_argument(
        "--eval-batch-size",
        "--eval_batch_size",
        dest="eval_batch_size",
        type=int,
        default=32,
        help="Inference batch size for candidate rollouts (default 32).",
    )
    p.add_argument(
        "--arm",
        choices=list(ARM_CHOICES),
        default="B",
        help="Which Arm(s) to run inference for (default B).",
    )
    p.add_argument(
        "--rank-arm",
        "--rank_arm",
        dest="rank_arm",
        choices=["B", "A"],
        default="B",
        help="Arm whose metrics drive best/worst ranking and the figure caption (default B).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "cpu",
    )
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--video_dir", default=None)
    p.add_argument("--homography_dir", default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    if args.dry_run:
        run_dry_run(out_dir, args)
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
