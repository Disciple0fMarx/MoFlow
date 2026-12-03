"""Zero-training, CPU-only visual audit of agent-centric crop geometry.

Renders nested crop boxes and 8-frame temporal filmstrips for deterministic
samples on ETH/UCY and/or SDD. It reuses the repository's production crop and
projection helpers so the output reflects the real coordinate math.

Examples
--------
  # ETH/UCY local audit (auto-discovers common repo-relative paths)
  .venv/bin/python tools/audit_agent_crops.py --dataset ethucy

  # Explicit paths (portable to remote lab workstation)
  python tools/audit_agent_crops.py --dataset both \
      --ethucy-data-dir /path/to/TU-Clausthal \
      --ethucy-video-dir /path/to/eth_ucy/videos \
      --homography-dir   /path/to/eth_ucy/homography \
      --sdd-root         /path/to/SDD \
      --crop-sizes 64 96 128 --out-dir results_crop_audit
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.agent_crop_sdd import CropExtractor, parse_annotations  # noqa: E402
from utils.eth_ucy_geometry import (ANNOTATION_STEP,  # noqa: E402
                                    CANONICAL_SCENES, canonical_scene,
                                    observed_frame_ids, scene_resolution,
                                    world_to_pixel)
from utils.video_reader import get_video_reader  # noqa: E402
from video_encoder.scenes import scene_to_raw_txt  # noqa: E402

ETH_UCY_DEFAULT_SCENES = list(CANONICAL_SCENES)
SDD_DEFAULT_SCENES = ["deathCircle", "hyang"]
CROP_COLORS = {64: "#2ca02c", 96: "#f0c419", 128: "#17becf"}

# One canonical raw sequence per scene, exactly as production loads it through
# video_encoder/scenes.py.  The rawer TU-Clausthal dump also contains
# students001, uni_examples and crowds_zara03; those belong to *different*
# videos and would put annotations on the wrong frame (the audit used to merge
# them, which produced false "crop is off" findings).  Keep this restriction.
RAW_FILES = {scene: [f"{scene_to_raw_txt(scene)}.txt"] for scene in CANONICAL_SCENES}
H_NAMES = {
    "eth": "eth_H.txt",
    "hotel": "hotel_H.txt",
    "univ": "univ_H.txt",
    "zara1": "zara1_H.txt",
    "zara2": "zara2_H.txt",
}
TU_MAP = {
    "eth": ("ETH", "seq_eth"),
    "hotel": ("ETH", "seq_hotel"),
    "univ": ("UCY", "students03"),
    "zara1": ("UCY", "zara01"),
    "zara2": ("UCY", "zara02"),
}


@dataclass
class EthSample:
    scene: str
    track_id: int
    start_frame: int
    obs_frames: np.ndarray  # [8]
    fut_frames: np.ndarray  # [12]
    obs_xy_world: np.ndarray  # [8, 2]
    fut_xy_world: np.ndarray  # [12, 2]
    obs_px: np.ndarray  # [8, 2] native pixels
    fut_px: np.ndarray  # [12, 2]
    anchor_px: np.ndarray  # [2]
    edge_flag: bool
    crowd_flag: bool
    neighbor_count: int
    min_edge_dist: float


@dataclass
class SddSample:
    scene: str
    video_id: str
    track_id: int
    obs_frames: np.ndarray
    fut_frames: np.ndarray
    obs_px: np.ndarray  # [8,2] centers in pixels
    fut_px: np.ndarray
    anchor_px: np.ndarray
    edge_flag: bool
    crowd_flag: bool
    neighbor_count: int
    min_edge_dist: float
    video_path: Path | None


def _log(msg: str) -> None:
    print(f"[audit_agent_crops] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["ethucy", "sdd", "both"], default="ethucy")
    p.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help="Scene names. Defaults: eth hotel univ zara1 zara2 for ETH/UCY, "
        "deathCircle hyang for SDD.",
    )
    p.add_argument(
        "--ethucy-data-dir",
        default=None,
        help="TU-Clausthal root or raw text dir fallback for ETH/UCY trajectories.",
    )
    p.add_argument(
        "--ethucy-video-dir",
        default=None,
        help="Directory containing {scene}.avi files.",
    )
    p.add_argument(
        "--homography-dir",
        default=None,
        help="Directory containing H.txt files (eth_H.txt etc).",
    )
    p.add_argument("--sdd-root", default=None, help="SDD dataset root.")
    p.add_argument("--crop-sizes", nargs="+", type=int, default=[64, 96, 128])
    p.add_argument("--samples-per-scene", type=int, default=3)
    p.add_argument("--out-dir", default="results_crop_audit")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _resolve_ethucy_paths(args: argparse.Namespace) -> dict[str, Path | None]:
    repo = REPO_ROOT
    video_dir = (
        Path(args.ethucy_video_dir).expanduser()
        if args.ethucy_video_dir
        else repo / "data/eth_ucy/videos"
    )
    homo_dir = (
        Path(args.homography_dir).expanduser()
        if args.homography_dir
        else repo / "data/eth_ucy/homography"
    )
    data_dir = Path(args.ethucy_data_dir).expanduser() if args.ethucy_data_dir else None
    # Raw text fallback discovery
    raw_candidates = [
        repo / "data/raw/all_data",
        repo / "data/eth_ucy/raw/all_data",
    ]
    raw_dir = next((p for p in raw_candidates if p.is_dir()), raw_candidates[0])
    return {
        "video_dir": video_dir if video_dir.exists() else None,
        "homo_dir": homo_dir if homo_dir.exists() else None,
        "data_dir": data_dir,
        "raw_dir": raw_dir if raw_dir.exists() else None,
    }


def _find_h(scene: str, homo_dir: Path | None, data_dir: Path | None) -> Path | None:
    sc = canonical_scene(scene)
    names = [H_NAMES[sc], f"H_{sc}.txt", "H.txt"]
    candidates = []
    if homo_dir is not None:
        candidates += [homo_dir / n for n in names]
    if data_dir is not None:
        grp, sdir = TU_MAP[sc]
        candidates += [data_dir / grp / sdir / "H.txt", data_dir / sdir / "H.txt"]
        candidates += [REPO_ROOT / "data/eth_ucy/homography" / n for n in names]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_homography(
    scene: str, homo_dir: Path | None, data_dir: Path | None
) -> np.ndarray:
    h_path = _find_h(scene, homo_dir, data_dir)
    if h_path is None:
        raise FileNotFoundError(
            f"No homography found for {scene}. Checked homography-dir={homo_dir}, data-dir={data_dir}"
        )
    return np.loadtxt(h_path)


def find_ethucy_video(
    scene: str, video_dir: Path | None, data_dir: Path | None
) -> Path | None:
    sc = canonical_scene(scene)
    candidates = []
    if video_dir is not None:
        candidates += [video_dir / f"{sc}.avi", video_dir / f"{sc.upper()}.avi"]
    if data_dir is not None:
        grp, sdir = TU_MAP[sc]
        candidates += [
            data_dir / grp / sdir / "video.avi",
            data_dir / sdir / "video.avi",
        ]
    candidates += [REPO_ROOT / "data/eth_ucy/videos" / f"{sc}.avi"]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _interp_track(
    frames: np.ndarray, xs: np.ndarray, ys: np.ndarray, grid: np.ndarray
) -> np.ndarray | None:
    if len(frames) == 0 or grid[0] < frames[0] or grid[-1] > frames[-1]:
        return None
    order = np.argsort(frames)
    f, x, y = frames[order], xs[order], ys[order]
    uniq, idx = np.unique(f, return_index=True)
    f, x, y = f[idx], x[idx], y[idx]
    if len(f) < 2:
        return None
    out_x = np.interp(
        grid.astype(np.float64), f.astype(np.float64), x.astype(np.float64)
    )
    out_y = np.interp(
        grid.astype(np.float64), f.astype(np.float64), y.astype(np.float64)
    )
    return np.stack([out_x, out_y], axis=1)


def load_ethucy_windows(scene: str, paths: dict[str, Path | None]) -> list[dict]:
    """Return candidate 20-frame windows with obs/fut world coords and ids."""
    sc = canonical_scene(scene)
    data_dir = paths["data_dir"]
    windows: list[dict] = []

    # Preferred: TU-Clausthal obsmat layout if present
    if data_dir is not None:
        grp, sdir = TU_MAP[sc]
        for cand in [
            data_dir / grp / sdir / "obsmat.txt",
            data_dir / sdir / "obsmat.txt",
        ]:
            if cand.is_file():
                try:
                    raw = np.loadtxt(cand)
                except Exception:
                    raw = np.empty((0, 8))
                if raw.ndim == 1:
                    raw = raw.reshape(1, -1)
                if raw.size > 0:
                    windows = _windows_from_obsmat(sc, raw)
                    if windows:
                        _log(f"{sc}: loaded {len(windows)} windows from {cand}")
                        return windows

    # Fallback: raw all_data txt files
    raw_dir = paths["raw_dir"]
    if raw_dir is not None:
        files = [raw_dir / f for f in RAW_FILES[sc] if (raw_dir / f).is_file()]
        if files:
            windows = _windows_from_raw_txt(sc, files)
            if windows:
                _log(
                    f"{sc}: loaded {len(windows)} windows from raw txt fallback ({len(files)} files)"
                )
                return windows

    raise FileNotFoundError(
        f"Could not find trajectory source for {sc}. "
        f"Need TU-Clausthal obsmat under --ethucy-data-dir or raw txt under data/raw/all_data."
    )


def _windows_from_obsmat(scene: str, raw: np.ndarray) -> list[dict]:
    step = ANNOTATION_STEP[scene]
    by_frame: dict[int, list[tuple[int, float, float]]] = {}
    for row in raw:
        frame = int(round(float(row[0])))
        pid = int(round(float(row[1])))
        x, y = float(row[2]), float(row[4])
        by_frame.setdefault(frame, []).append((pid, x, y))
    return _windows_from_frame_map(scene, by_frame, step)


def _windows_from_raw_txt(scene: str, files: list[Path]) -> list[dict]:
    step = ANNOTATION_STEP[scene]
    by_frame: dict[int, list[tuple[int, float, float]]] = {}
    for fp in files:
        try:
            raw = np.loadtxt(fp)
        except Exception:
            continue
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        for row in raw:
            frame = int(round(float(row[0])))
            pid = int(round(float(row[1])))
            x, y = float(row[2]), float(row[3])
            by_frame.setdefault(frame, []).append((pid, x, y))
    return _windows_from_frame_map(scene, by_frame, step)


def _windows_from_frame_map(
    scene: str, by_frame: dict[int, list[tuple[int, float, float]]], step: int
) -> list[dict]:
    frames = np.array(sorted(by_frame.keys()), dtype=np.int64)
    if len(frames) < 20:
        return []
    frame_set = set(int(f) for f in frames)
    # Build per-track continuous obs+fut windows (stride=step in annotation frames).
    # Track continuity: same ped id present on 20 consecutive grid frames.
    tracks: dict[int, dict[int, tuple[float, float]]] = {}
    for f, rows in by_frame.items():
        for pid, x, y in rows:
            tracks.setdefault(pid, {})[int(f)] = (x, y)

    windows = []
    min_frame, max_frame = int(frames.min()), int(frames.max())
    # candidate starts at every observed grid frame
    for start in range(min_frame, max_frame - 19 * step + 1, step):
        obs = [start + i * step for i in range(8)]
        fut = [start + (8 + i) * step for i in range(12)]
        seq = obs + fut
        if any(f not in frame_set for f in seq):
            continue
        # agents present in all 20 frames
        present = None
        per_frame = {f: {pid for pid, _, _ in by_frame.get(f, [])} for f in seq}
        for f in seq:
            ids = per_frame[f]
            present = ids if present is None else (present & ids)
        if not present:
            continue
        for pid in sorted(present):
            pts = []
            ok = True
            for f in seq:
                pxy = tracks.get(pid, {}).get(f)
                if pxy is None:
                    ok = False
                    break
                pts.append(pxy)
            if not ok:
                continue
            arr = np.asarray(pts, dtype=np.float64)
            windows.append(
                {
                    "scene": scene,
                    "track_id": int(pid),
                    "start_frame": int(start),
                    "obs_frames": np.asarray(obs, dtype=np.int32),
                    "fut_frames": np.asarray(fut, dtype=np.int32),
                    "obs_xy": arr[:8],
                    "fut_xy": arr[8:20],
                }
            )
    # de-dup by (start_frame, track_id)
    seen = set()
    uniq = []
    for w in windows:
        k = (w["start_frame"], w["track_id"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(w)
    return uniq


def pixel_scale_m_per_px(
    H: np.ndarray, scene: str, center_px: np.ndarray
) -> float | None:
    """Local meters-per-pixel estimate around center using homography Jacobian.

    H maps image pixels -> world meters (TU-Clausthal convention used by
    project_world_to_pixel).
    """
    try:
        sc = canonical_scene(scene)
        cx, cy = float(center_px[0]), float(center_px[1])
        # sample small pixel delta in x and y
        d = 1.0
        pts_px = np.array([[cx, cy], [cx + d, cy], [cx, cy + d]], dtype=np.float64)
        # pixel -> world: same as world_to_pixel inverse path
        # world_to_pixel does: homog_pix = [x,y,1] @ inv(H).T?  No, it takes world pts and applies inv(H).
        # So pixel->world is H * [u,v,1].
        homog = np.hstack([pts_px, np.ones((3, 1))])
        world_h = homog @ np.asarray(H, dtype=np.float64).T
        world = world_h[:, :2] / world_h[:, 2:3]
        m_per_px_x = float(np.linalg.norm(world[1] - world[0]) / d)
        m_per_px_y = float(np.linalg.norm(world[2] - world[0]) / d)
        mpp = (m_per_px_x + m_per_px_y) / 2.0
        if not np.isfinite(mpp) or mpp <= 0:
            return None
        return mpp
    except Exception:
        return None


def build_ethucy_samples(
    scene: str, windows: list[dict], H: np.ndarray, crop_sizes: list[int], seed: int
) -> list[EthSample]:
    sc = canonical_scene(scene)
    rng = random.Random(seed + sum(ord(c) for c in sc))
    W, Hh = scene_resolution(sc)
    min_crop = min(crop_sizes)
    half_min = min_crop / 2.0

    # project all windows
    proj = []
    for w in windows:
        obs_px = world_to_pixel(w["obs_xy"], H, scene=sc, target_res=(W, Hh))
        fut_px = world_to_pixel(w["fut_xy"], H, scene=sc, target_res=(W, Hh))
        anchor = obs_px[-1]
        # min distance to any frame edge across observed steps
        dists = []
        for p in obs_px:
            dists.append(min(p[0], W - 1 - p[0], p[1], Hh - 1 - p[1]))
        min_edge = float(min(dists))
        proj.append((w, obs_px, fut_px, min_edge))

    if not proj:
        return []

    # crowd ranking at anchor frame: count other agents in same start_frame within 96px
    by_start: dict[int, list[np.ndarray]] = {}
    for w, obs_px, _, _ in proj:
        by_start.setdefault(int(w["start_frame"]), []).append(obs_px[-1])
    for k in by_start:
        by_start[k] = np.asarray(by_start[k], dtype=np.float64)

    enriched = []
    for w, obs_px, fut_px, min_edge in proj:
        anchors = by_start[int(w["start_frame"])]
        center = obs_px[-1]
        d = np.linalg.norm(anchors - center[None, :], axis=1)
        ncount = int((d <= 96.0).sum() - 1)  # exclude self
        enriched.append(
            {
                "w": w,
                "obs_px": obs_px,
                "fut_px": fut_px,
                "min_edge": min_edge,
                "ncount": ncount,
            }
        )

    selected: list[dict] = []
    used = set()

    def mark(e, edge_flag=False, crowd_flag=False):
        k = (int(e["w"]["start_frame"]), int(e["w"]["track_id"]))
        if k in used:
            return False
        used.add(k)
        ee = dict(e)
        ee["edge_flag"] = edge_flag
        ee["crowd_flag"] = crowd_flag
        selected.append(ee)
        return True

    # (1) mid-frame pedestrian: anchor comfortably inside min crop, near image center preferred
    mid_cands = [e for e in enriched if e["min_edge"] >= half_min + 8]
    mid_cands.sort(
        key=lambda e: (
            np.linalg.norm(e["obs_px"][-1] - np.array([W / 2, Hh / 2])),
            -e["ncount"],
        )
    )
    if not mid_cands:
        mid_cands = sorted(enriched, key=lambda e: -e["min_edge"])
    for e in mid_cands:
        if mark(e):
            break

    # (2) frame-border pedestrian: any observed center within 64px of edge
    edge_cands = [e for e in enriched if e["min_edge"] < 64.0]
    edge_cands.sort(
        key=lambda e: (
            e["min_edge"],
            -np.linalg.norm(e["obs_px"][-1] - np.array([W / 2, Hh / 2])),
        )
    )
    if not edge_cands:
        edge_cands = sorted(enriched, key=lambda e: e["min_edge"])
    for e in edge_cands:
        if mark(e, edge_flag=True):
            break

    # (3) dense crowd pedestrian: max neighbors within 96px at anchor (univ emphasized)
    crowd_cands = sorted(enriched, key=lambda e: (-e["ncount"], e["min_edge"]))
    # deterministic tie-break with seed
    best_n = crowd_cands[0]["ncount"] if crowd_cands else 0
    top = [e for e in crowd_cands if e["ncount"] == best_n]
    rng.shuffle(top)
    crowd_cands = top + [e for e in crowd_cands if e["ncount"] != best_n]
    for e in crowd_cands:
        if mark(e, crowd_flag=True):
            break

    # pad with deterministic random if fewer than requested
    if len(selected) < 3:
        rest = [
            e
            for e in enriched
            if (int(e["w"]["start_frame"]), int(e["w"]["track_id"])) not in used
        ]
        rng.shuffle(rest)
        for e in rest:
            if len(selected) >= 3:
                break
            mark(e)

    samples = []
    for e in selected[:3]:
        w = e["w"]
        samples.append(
            EthSample(
                scene=sc,
                track_id=int(w["track_id"]),
                start_frame=int(w["start_frame"]),
                obs_frames=w["obs_frames"],
                fut_frames=w["fut_frames"],
                obs_xy_world=w["obs_xy"],
                fut_xy_world=w["fut_xy"],
                obs_px=e["obs_px"].astype(np.float64),
                fut_px=e["fut_px"].astype(np.float64),
                anchor_px=e["obs_px"][-1].astype(np.float64),
                edge_flag=bool(e["edge_flag"]),
                crowd_flag=bool(e["crowd_flag"]),
                neighbor_count=int(e["ncount"]),
                min_edge_dist=float(e["min_edge"]),
            )
        )
    return samples


def render_ethucy_sample(
    sample: EthSample,
    H: np.ndarray,
    video_path: Path,
    crop_sizes: list[int],
    out_path: Path,
) -> dict:
    sc = sample.scene
    W, Hh = scene_resolution(sc)
    reader = get_video_reader(video_path)

    anchor_frame = int(sample.obs_frames[-1])
    anchor_idx = int(
        anchor_frame
    )  # ETH/UCY video_index_for_frame is identity for benchmark grid
    try:
        from utils.eth_ucy_geometry import video_index_for_frame

        anchor_idx = video_index_for_frame(sc, anchor_frame)
    except Exception:
        pass
    frame = reader.read(anchor_idx, color="rgb")
    if frame.shape[1] != W or frame.shape[0] != Hh:
        # keep native; projection already used native resolution
        Hh, W = frame.shape[:2]

    # decode 8 observed crops per crop size at each observed center
    film_crops: dict[int, list[np.ndarray]] = {cs: [] for cs in crop_sizes}
    pad_fracs: dict[int, list[float]] = {cs: [] for cs in crop_sizes}
    for t, (fid, center) in enumerate(zip(sample.obs_frames.tolist(), sample.obs_px)):
        try:
            from utils.eth_ucy_geometry import video_index_for_frame

            vidx = video_index_for_frame(sc, int(fid))
        except Exception:
            vidx = int(fid)
        fr = reader.read(vidx, color="rgb")
        for cs in crop_sizes:
            crop, frac = crop_with_pad(fr, center, cs)
            film_crops[cs].append(crop)
            pad_fracs[cs].append(frac)

    mpp = pixel_scale_m_per_px(H, sc, sample.anchor_px)
    fig = plt.figure(figsize=(20, 12), constrained_layout=True)
    gs = fig.add_gridspec(4, 8, height_ratios=[2.2, 1, 1, 1])

    # Panel 1: full frame
    ax = fig.add_subplot(gs[0, :])
    ax.imshow(frame)
    ax.set_title(
        f"{sc} track={sample.track_id} start={sample.start_frame} anchor={anchor_frame} "
        f"edge={sample.edge_flag} crowd={sample.crowd_flag} neighbors@96px={sample.neighbor_count}",
        fontsize=10,
    )
    # trajectories
    obs = sample.obs_px
    fut = sample.fut_px
    ax.plot(obs[:, 0], obs[:, 1], "-o", color="#ff7f0e", ms=3, lw=1.8, label="obs P=8")
    ax.plot(
        fut[:, 0], fut[:, 1], "-o", color="#d62728", ms=2.5, lw=1.5, label="fut F=12"
    )
    ax.scatter(
        [obs[-1, 0]],
        [obs[-1, 1]],
        c="white",
        s=40,
        edgecolors="black",
        zorder=5,
        label="anchor τ=8",
    )
    # centers across tau=1..8
    ax.scatter(
        obs[:, 0],
        obs[:, 1],
        c="#111111",
        s=12,
        marker="x",
        zorder=6,
        label="centers τ=1..8",
    )
    # nested boxes at anchor
    for cs in sorted(crop_sizes):
        col = CROP_COLORS.get(cs, "#888888")
        x0 = sample.anchor_px[0] - cs / 2
        y0 = sample.anchor_px[1] - cs / 2
        ax.add_patch(
            Rectangle(
                (x0, y0), cs, cs, fill=False, edgecolor=col, lw=2.0, label=f"{cs}×{cs}"
            )
        )
    ax.set_xlim(0, W)
    ax.set_ylim(Hh, 0)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_xlabel("pixel x")
    ax.set_ylabel("pixel y")

    # filmstrip rows
    for r, cs in enumerate(sorted(crop_sizes), start=1):
        for t in range(8):
            axc = fig.add_subplot(gs[r, t])
            axc.imshow(film_crops[cs][t])
            axc.set_xticks([])
            axc.set_yticks([])
            pf = pad_fracs[cs][t]
            ttl = f"τ={t+1}"
            if t == 0:
                ttl = f"{cs}×{cs}  τ={t+1}"
            axc.set_title(
                ttl + (f"\npad {pf:.0%}" if pf > 0 else ""),
                fontsize=7,
                color=(CROP_COLORS.get(cs, "#333333")),
            )
            for spine in axc.spines.values():
                spine.set_edgecolor(CROP_COLORS.get(cs, "#333333"))
                spine.set_linewidth(1.5)

    scale_txt = f"{mpp:.4f} m/px ({1/mpp:.1f} px/m)" if mpp and mpp > 0 else "n/a"
    fig.suptitle(
        f"ETH/UCY agent crop audit — {sc} — local scale ~ {scale_txt}", fontsize=12
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "scene": sc,
        "dataset": "ethucy",
        "track_id": sample.track_id,
        "start_frame": sample.start_frame,
        "anchor_frame": anchor_frame,
        "obs_frames": " ".join(map(str, sample.obs_frames.tolist())),
        "fut_frames": " ".join(map(str, sample.fut_frames.tolist())),
        "anchor_px_x": f"{sample.anchor_px[0]:.2f}",
        "anchor_px_y": f"{sample.anchor_px[1]:.2f}",
        "obs_centers_px": ";".join(f"{p[0]:.1f},{p[1]:.1f}" for p in sample.obs_px),
        "m_per_px": f"{mpp:.6f}" if mpp else "",
        "px_per_m": f"{(1/mpp):.3f}" if mpp else "",
        "edge_flag": sample.edge_flag,
        "crowd_flag": sample.crowd_flag,
        "neighbor_count_96px_anchor": sample.neighbor_count,
        "min_edge_dist_obs_px": f"{sample.min_edge_dist:.2f}",
        "video_path": str(video_path),
    } | {f"pad_frac_{cs}": f"{float(np.mean(pad_fracs[cs])):.4f}" for cs in crop_sizes}


def crop_with_pad(
    frame_rgb: np.ndarray, center_xy: np.ndarray, crop_size: int
) -> tuple[np.ndarray, float]:
    h, w = frame_rgb.shape[:2]
    cx, cy = float(center_xy[0]), float(center_xy[1])
    half = crop_size / 2.0
    left = int(round(cx - half))
    top = int(round(cy - half))
    right = left + crop_size
    bottom = top + crop_size
    canvas = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    sx0, sy0 = max(0, left), max(0, top)
    sx1, sy1 = min(w, right), min(h, bottom)
    pad_frac = 1.0
    if sx1 > sx0 and sy1 > sy0:
        canvas[(sy0 - top) : (sy1 - top), (sx0 - left) : (sx1 - left)] = frame_rgb[
            sy0:sy1, sx0:sx1
        ]
        pad_frac = 1.0 - ((sx1 - sx0) * (sy1 - sy0) / float(crop_size * crop_size))
    return canvas, pad_frac


# ---------------------------------------------------------------------------
# SDD support
# ---------------------------------------------------------------------------


def load_sdd_windows(scene: str, sdd_root: Path) -> list[SddSample]:
    from data.dataloader_sdd_global import (SDD_FUTURE_FRAMES, SDD_PAST_FRAMES,
                                            build_window_index)
    from video_encoder.sdd_adapter import expand_sdd_root, find_video_path

    root = expand_sdd_root(sdd_root)
    idx = build_window_index(root, held_out_scene=scene, split="test")
    if len(idx) == 0:
        # fallback to train split if no test
        idx = build_window_index(root, held_out_scene=scene, split="train")
    _log(f"{scene}: SDD window index has {len(idx)} rows")

    # group anchors by (scene, video_id) for crowd counts; sample candidates
    rng = random.Random(42 + sum(ord(c) for c in scene))
    candidates = list(range(len(idx)))
    rng.shuffle(candidates)
    candidates = candidates[: min(len(candidates), 2000)]  # bounded scan

    # pre-load annotations per video group as needed
    ann_cache = {}
    by_sv: dict[tuple[str, str], list[tuple[int, np.ndarray]]] = {}
    for i in candidates:
        sv = (idx.scene(i), idx.video_id(i))
        if sv not in ann_cache:
            try:
                ann_cache[sv] = parse_annotations(root, sv[0], sv[1])
            except Exception:
                ann_cache[sv] = None
        # compute anchor center from bbox in annotations
        ann = ann_cache[sv]
        if ann is None or len(ann) == 0:
            continue
        track = int(idx.track_id(i))
        frame_anchor = int(idx.anchor_frame(i))
        # find row for this track at anchor
        mask = (ann["track_id"] == track) & (ann["frame"] == frame_anchor)
        if not mask.any():
            continue
        row = ann[mask][0]
        cx = (float(row["xmin"]) + float(row["xmax"])) / 2.0
        cy = (float(row["ymin"]) + float(row["ymax"])) / 2.0
        by_sv.setdefault(sv, []).append((i, np.array([cx, cy], dtype=np.float64)))

    samples = []
    enriched = []
    for i in candidates:
        sv = (idx.scene(i), idx.video_id(i))
        arrs = by_sv.get(sv, [])
        if not arrs:
            continue
        # find center for i
        center = None
        for j, c in arrs:
            if j == i:
                center = c
                break
        if center is None:
            continue
        anchors = np.asarray([c for _, c in arrs], dtype=np.float64)
        ncount = int(
            (np.linalg.norm(anchors - center[None, :], axis=1) <= 96.0).sum() - 1
        )
        # edge dist: need frame size; estimate from video later, use bbox heuristic
        enriched.append((i, center, ncount))

    if not enriched:
        return []
    # rough selection without frame size: use track positions; we'll refine at render
    enriched.sort(key=lambda t: (-t[2], t[0]))
    pick_idx = [enriched[0][0]]
    # mid: median neighbor
    mid = enriched[len(enriched) // 2][0]
    if mid not in pick_idx:
        pick_idx.append(mid)
    # border-ish: low neighbor count and early in shuffled candidates gave spread
    for i, _, _ in reversed(enriched):
        if i not in pick_idx:
            pick_idx.append(i)
            break

    for rank, i in enumerate(pick_idx[:3]):
        sv_scene, sv_vid = idx.scene(i), idx.video_id(i)
        ann = ann_cache.get((sv_scene, sv_vid))
        if ann is None:
            continue
        track = int(idx.track_id(i))
        obs = idx.past_frame_ids(i).astype(np.int32)
        fut = idx.future_frame_ids(i).astype(np.int32)
        # obs centers
        centers = []
        ok = True
        for fid in obs.tolist():
            m = (ann["track_id"] == track) & (ann["frame"] == fid)
            if not m.any():
                ok = False
                break
            r = ann[m][0]
            centers.append(
                [
                    (float(r["xmin"]) + float(r["xmax"])) / 2.0,
                    (float(r["ymin"]) + float(r["ymax"])) / 2.0,
                ]
            )
        if not ok:
            continue
        fut_centers = []
        for fid in fut.tolist():
            m = (ann["track_id"] == track) & (ann["frame"] == fid)
            if not m.any():
                fut_centers.append(centers[-1])
            else:
                r = ann[m][0]
                fut_centers.append(
                    [
                        (float(r["xmin"]) + float(r["xmax"])) / 2.0,
                        (float(r["ymin"]) + float(r["ymax"])) / 2.0,
                    ]
                )
        obs_px = np.asarray(centers, dtype=np.float64)
        fut_px = np.asarray(fut_centers, dtype=np.float64)
        vpath = find_video_path(root, sv_scene, sv_vid)
        samples.append(
            SddSample(
                scene=sv_scene,
                video_id=sv_vid,
                track_id=track,
                obs_frames=obs,
                fut_frames=fut,
                obs_px=obs_px,
                fut_px=fut_px,
                anchor_px=obs_px[-1],
                edge_flag=(rank == 2),
                crowd_flag=(rank == 0),
                neighbor_count=int(enriched[0][2]) if rank == 0 else 0,
                min_edge_dist=0.0,
                video_path=Path(vpath) if vpath else None,
            )
        )
    return samples


def render_sdd_sample(sample: SddSample, crop_sizes: list[int], out_path: Path) -> dict:
    if sample.video_path is None or not Path(sample.video_path).is_file():
        raise FileNotFoundError(
            f"SDD video missing for {sample.scene}/{sample.video_id}"
        )
    cap = cv2.VideoCapture(str(sample.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {sample.video_path}")
    # decode anchor
    anchor_fid = int(sample.obs_frames[-1])
    cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_fid)
    ok, frame_bgr = cap.read()
    cap.release()
    if not ok or frame_bgr is None:
        raise RuntimeError(
            f"Could not read frame {anchor_fid} from {sample.video_path}"
        )
    frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    Hh, W = frame.shape[:2]

    # refine edge/crowd flags with real frame size
    dists = [min(p[0], W - 1 - p[0], p[1], Hh - 1 - p[1]) for p in sample.obs_px]
    sample.min_edge_dist = float(min(dists))
    sample.edge_flag = sample.edge_flag or sample.min_edge_dist < 64.0

    # filmstrips
    film_crops = {cs: [] for cs in crop_sizes}
    pad_fracs = {cs: [] for cs in crop_sizes}
    for fid, center in zip(sample.obs_frames.tolist(), sample.obs_px):
        cap = cv2.VideoCapture(str(sample.video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fid))
        ok, fr_bgr = cap.read()
        cap.release()
        fr = (
            cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB)
            if ok and fr_bgr is not None
            else np.zeros((Hh, W, 3), np.uint8)
        )
        for cs in crop_sizes:
            crop, frac = crop_with_pad(fr, center, cs)
            film_crops[cs].append(crop)
            pad_fracs[cs].append(frac)

    fig = plt.figure(figsize=(20, 12), constrained_layout=True)
    gs = fig.add_gridspec(4, 8, height_ratios=[2.2, 1, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.imshow(frame)
    ax.set_title(
        f"SDD {sample.scene}/{sample.video_id} track={sample.track_id} anchor={anchor_fid} "
        f"edge={sample.edge_flag} crowd={sample.crowd_flag}",
        fontsize=10,
    )
    ax.plot(
        sample.obs_px[:, 0],
        sample.obs_px[:, 1],
        "-o",
        color="#ff7f0e",
        ms=3,
        lw=1.8,
        label="obs P=8",
    )
    ax.plot(
        sample.fut_px[:, 0],
        sample.fut_px[:, 1],
        "-o",
        color="#d62728",
        ms=2.5,
        lw=1.5,
        label="fut F=12",
    )
    ax.scatter(
        sample.obs_px[:, 0],
        sample.obs_px[:, 1],
        c="#111111",
        s=12,
        marker="x",
        zorder=6,
    )
    for cs in sorted(crop_sizes):
        col = CROP_COLORS.get(cs, "#888888")
        x0 = sample.anchor_px[0] - cs / 2
        y0 = sample.anchor_px[1] - cs / 2
        ax.add_patch(
            Rectangle(
                (x0, y0), cs, cs, fill=False, edgecolor=col, lw=2.0, label=f"{cs}×{cs}"
            )
        )
    ax.set_xlim(0, W)
    ax.set_ylim(Hh, 0)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    for r, cs in enumerate(sorted(crop_sizes), start=1):
        for t in range(8):
            axc = fig.add_subplot(gs[r, t])
            axc.imshow(film_crops[cs][t])
            axc.set_xticks([])
            axc.set_yticks([])
            pf = pad_fracs[cs][t]
            axc.set_title(
                (f"{cs}×{cs} " if t == 0 else "")
                + f"τ={t+1}"
                + (f"\npad {pf:.0%}" if pf > 0 else ""),
                fontsize=7,
                color=CROP_COLORS.get(cs, "#333"),
            )
            for sp in axc.spines.values():
                sp.set_edgecolor(CROP_COLORS.get(cs, "#333"))
                sp.set_linewidth(1.5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "scene": sample.scene,
        "dataset": "sdd",
        "track_id": sample.track_id,
        "video_id": sample.video_id,
        "start_frame": int(sample.obs_frames[0]),
        "anchor_frame": int(sample.obs_frames[-1]),
        "obs_frames": " ".join(map(str, sample.obs_frames.tolist())),
        "fut_frames": " ".join(map(str, sample.fut_frames.tolist())),
        "anchor_px_x": f"{sample.anchor_px[0]:.2f}",
        "anchor_px_y": f"{sample.anchor_px[1]:.2f}",
        "obs_centers_px": ";".join(f"{p[0]:.1f},{p[1]:.1f}" for p in sample.obs_px),
        "m_per_px": "",
        "px_per_m": "",
        "edge_flag": sample.edge_flag,
        "crowd_flag": sample.crowd_flag,
        "neighbor_count_96px_anchor": sample.neighbor_count,
        "min_edge_dist_obs_px": f"{sample.min_edge_dist:.2f}",
        "video_path": str(sample.video_path),
    } | {f"pad_frac_{cs}": f"{float(np.mean(pad_fracs[cs])):.4f}" for cs in crop_sizes}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_ethucy(args: argparse.Namespace, out_dir: Path) -> list[dict]:
    paths = _resolve_ethucy_paths(args)
    scenes = args.scenes if args.scenes else ETH_UCY_DEFAULT_SCENES
    scenes = [canonical_scene(s) for s in scenes]
    rows = []
    for sc in scenes:
        _log(f"ETH/UCY scene={sc}")
        try:
            H = load_homography(sc, paths["homo_dir"], paths["data_dir"])
        except Exception as e:
            _log(f"  SKIP {sc}: {e}")
            continue
        vpath = find_ethucy_video(sc, paths["video_dir"], paths["data_dir"])
        if vpath is None:
            _log(
                f"  SKIP {sc}: video not found (video_dir={paths['video_dir']}, data_dir={paths['data_dir']})"
            )
            continue
        try:
            windows = load_ethucy_windows(sc, paths)
        except Exception as e:
            _log(f"  SKIP {sc}: {e}")
            continue
        samples = build_ethucy_samples(sc, windows, H, args.crop_sizes, args.seed)
        if not samples:
            _log(f"  SKIP {sc}: no samples selected")
            continue
        for i, s in enumerate(samples):
            tag = "edge" if s.edge_flag else "crowd" if s.crowd_flag else "mid"
            out_png = (
                out_dir
                / "ethucy"
                / sc
                / f"{sc}_{tag}_track{s.track_id}_start{s.start_frame}.png"
            )
            _log(f"  rendering {out_png.name}")
            row = render_ethucy_sample(s, H, vpath, args.crop_sizes, out_png)
            row["sample_tag"] = tag
            row["png_path"] = str(out_png)
            rows.append(row)
    return rows


def run_sdd(args: argparse.Namespace, out_dir: Path) -> list[dict]:
    if args.sdd_root is None:
        # try env/default
        try:
            from video_encoder.sdd_adapter import resolve_sdd_root

            sdd_root = resolve_sdd_root(None)
        except Exception as e:
            _log(f"SDD root not resolved: {e}")
            return []
    else:
        sdd_root = Path(args.sdd_root).expanduser()
    scenes = args.scenes if args.scenes else SDD_DEFAULT_SCENES
    rows = []
    for sc in scenes:
        _log(f"SDD scene={sc} root={sdd_root}")
        try:
            samples = load_sdd_windows(sc, sdd_root)
        except Exception as e:
            _log(f"  SKIP {sc}: {e}")
            continue
        for i, s in enumerate(samples):
            tag = "edge" if s.edge_flag else "crowd" if s.crowd_flag else "mid"
            out_png = (
                out_dir
                / "sdd"
                / sc
                / f"{sc}_{tag}_{s.video_id}_track{s.track_id}_start{s.obs_frames[0]}.png"
            )
            _log(f"  rendering {out_png.name}")
            try:
                row = render_sdd_sample(s, args.crop_sizes, out_png)
            except Exception as e:
                _log(f"  SKIP sample {sc}/{s.track_id}: {e}")
                continue
            row["sample_tag"] = tag
            row["png_path"] = str(out_png)
            rows.append(row)
    return rows


def write_manifest(rows: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "crop_audit_manifest.csv"
    if not rows:
        path.write_text("")
        return path
    # stable column order
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def main() -> None:
    args = parse_args()
    args.crop_sizes = [int(x) for x in args.crop_sizes]
    for cs in args.crop_sizes:
        if cs <= 0 or cs % 2 != 0:
            raise SystemExit(f"crop sizes must be positive even ints, got {cs}")
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    if args.dataset in ("ethucy", "both"):
        rows.extend(run_ethucy(args, out_dir))
    if args.dataset in ("sdd", "both"):
        rows.extend(run_sdd(args, out_dir))

    manifest = write_manifest(rows, out_dir)
    _log(f"wrote {len(rows)} samples -> {manifest}")
    if not rows:
        raise SystemExit("No samples rendered; check paths/logs above.")


if __name__ == "__main__":
    main()
