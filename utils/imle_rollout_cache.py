"""Content-addressed cache of Algorithm-1 teacher rollouts for IMLE distillation.

In MoFlow's Algorithm 1, the frozen teacher generates $K$ correlated rollouts
$\\hat{Y}^{1}_{1:K}$ per context $C$ by solving the denoising ODE; the student
then produces $m$ one-step hypotheses $\\Gamma_1, \\dots, \\Gamma_m$ from
$Z \\sim \\mathcal{N}(0, I)$ and minimizes the Chamfer IMLE objective against
$\\hat{Y}^{1}_{1:K}$.

Computing those rollouts online costs a full 10-step Euler pass per training
batch.  This module supports saving them once as a ``torch`` artifact and
looking them up by a *context content hash*, so caching is invariant to
DataLoader shuffling, batch size, and split re-ordering.  When no cache is
provided the trainer falls back to the on-the-fly ``torch.no_grad()`` teacher
ODE pass, and provenance records ``teacher_sample_source`` accordingly.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

ROLLOUT_CACHE_SCHEMA = "imle_teacher_rollouts_v1"


def _tensor_digest(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    return hashlib.sha256(arr.numpy().tobytes()).hexdigest()


def context_window_key(data: Dict[str, Any], index: int) -> str:
    """Hash the context of one window (trajectory + any active video tensors)."""
    h = hashlib.sha256()
    h.update(str(tuple(int(v) for v in data["past_traj_original_scale"][index].shape)).encode())
    h.update(_tensor_digest(data["past_traj_original_scale"][index]).encode())
    for name in ("z_video_global", "agent_crops"):
        val = data.get(name)
        if torch.is_tensor(val):
            h.update(name.encode())
            h.update(_tensor_digest(val[index]).encode())
    return h.hexdigest()


def batch_context_keys(data: Dict[str, Any]) -> List[str]:
    """Return one context hash per window in a collated batch."""
    bs = int(data["batch_size"]) if "batch_size" in data else int(data["past_traj_original_scale"].shape[0])
    return [context_window_key(data, i) for i in range(bs)]


def rollout_cache_fingerprint(
    *,
    teacher_ckpt: str | Path,
    mode: str,
    split: str,
    scene: str | None,
    sampling_steps: int,
    num_rollouts: int,
    num_windows: int,
    data_norm_bounds_sha256: Optional[str] = None,
) -> str:
    """Deterministic key binding a rollout cache to teacher + split + mode."""
    payload = {
        "teacher_ckpt_sha256": _file_sha256(teacher_ckpt),
        "mode": str(mode),
        "split": str(split),
        "scene": str(scene or ""),
        "sampling_steps": int(sampling_steps),
        "num_rollouts": int(num_rollouts),
        "num_windows": int(num_windows),
        "norm_bounds_sha256": data_norm_bounds_sha256,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _file_sha256(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    p = Path(path).expanduser()
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class TeacherRolloutCache:
    """Read-only view over a saved ``imle_teacher_rollouts_v1`` artifact."""

    def __init__(self, path: str | Path, expected_fingerprint: Optional[str] = None):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Teacher rollout cache not found: {self.path}")
        blob = torch.load(str(self.path), map_location="cpu", weights_only=False)
        if not isinstance(blob, dict) or blob.get("schema") != ROLLOUT_CACHE_SCHEMA:
            raise ValueError(f"Unsupported teacher rollout cache schema in {self.path}")
        self.metadata: Dict[str, Any] = dict(blob.get("metadata") or {})
        self.keys: List[str] = list(blob.get("keys") or [])
        self.rollouts: torch.Tensor = blob["rollouts"]
        if self.rollouts.ndim != 5:
            raise ValueError(
                f"Expected rollouts [N, K, A, T, 2], got shape {tuple(self.rollouts.shape)}"
            )
        if len(self.keys) != self.rollouts.shape[0]:
            raise ValueError(
                f"Cache key count {len(self.keys)} != rollout count {self.rollouts.shape[0]}"
            )
        if expected_fingerprint and self.metadata.get("fingerprint") != expected_fingerprint:
            raise ValueError(
                f"Teacher rollout cache fingerprint mismatch: "
                f"cache={self.metadata.get('fingerprint')}, expected={expected_fingerprint}. "
                "Rebuild the cache for this teacher checkpoint / split / mode."
            )
        self._by_key: Dict[str, int] = {k: i for i, k in enumerate(self.keys)}
        self.k: int = int(self.metadata.get("num_rollouts", self.rollouts.shape[1]))

    def get(self, data: Dict[str, Any]) -> torch.Tensor:
        """Fetch ``[B, K, A, T, 2]`` teacher rollouts for a collated batch."""
        keys = batch_context_keys(data)
        missing = [k for k in keys if k not in self._by_key]
        if missing:
            raise ValueError(
                f"Teacher rollout cache {self.path} missing {len(missing)}/{len(keys)} "
                "window context(s); rebuild the cache for this dataset split."
            )
        idx = torch.as_tensor([self._by_key[k] for k in keys], dtype=torch.long)
        out = self.rollouts[idx]
        if out.shape[1] != self.k:
            raise ValueError(
                f"Cached K={out.shape[1]} != expected K={self.k}"
            )
        return out

    @staticmethod
    def save(
        path: str | Path,
        keys: List[str],
        rollouts: torch.Tensor,
        metadata: Dict[str, Any],
    ) -> Path:
        """Persist a rollout artifact (only call on IMLE output paths)."""
        out = Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema": ROLLOUT_CACHE_SCHEMA,
                "metadata": dict(metadata),
                "keys": list(keys),
                "rollouts": rollouts.detach().cpu(),
            },
            str(out),
        )
        return out

    @staticmethod
    @torch.no_grad()
    def build(
        teacher: Any,
        loader: Iterable[Dict[str, Any]],
        path: str | Path,
        cfg: Any,
        metadata: Dict[str, Any],
        logger: Any = None,
    ) -> "TeacherRolloutCache":
        """Sample the frozen teacher once over ``loader`` and save the artifact."""
        all_keys: List[str] = []
        all_rollouts: List[torch.Tensor] = []
        k = int(cfg.denoising_head_preds)
        t = int(cfg.future_frames)
        for batch in loader:
            data = {
                key: (v.to(cfg.device) if torch.is_tensor(v) else v)
                for key, v in batch.items()
            }
            pred_traj, _, _, _, _ = teacher.sample(
                data, num_trajs=k, return_all_states=False
            )
            rollouts = pred_traj.detach().cpu().reshape(
                int(data["batch_size"]), k, int(cfg.agents), t, 2
            )
            all_rollouts.append(rollouts)
            all_keys.extend(batch_context_keys(data))
        tensor = torch.cat(all_rollouts, dim=0)
        meta = dict(metadata)
        meta.update(
            {
                "num_windows": int(tensor.shape[0]),
                "num_rollouts": k,
                "shape": list(tensor.shape),
            }
        )
        saved = TeacherRolloutCache.save(path, all_keys, tensor, meta)
        if logger is not None:
            logger.info(
                "[imle teacher rollout cache] saved %d rollouts (%s) to %s",
                tensor.shape[0],
                tuple(tensor.shape[1:]),
                saved,
            )
        return TeacherRolloutCache(saved, expected_fingerprint=meta.get("fingerprint"))


__all__ = [
    "ROLLOUT_CACHE_SCHEMA",
    "TeacherRolloutCache",
    "batch_context_keys",
    "context_window_key",
    "rollout_cache_fingerprint",
]
