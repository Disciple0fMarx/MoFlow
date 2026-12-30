"""MoFlow Algorithm-1 IMLE distillation objective.

The frozen teacher produces $K$ correlated ODE rollouts
$\\hat{Y}^{1}_{1:K} \\in \\mathbb{R}^{K \\times A \\times T_f \\times 2}$ for a
context $C$ (stored in ``x_data['y_t']``, normalized future scale).  The
one-step student $G_\\phi(C, Z_j)$ generates $m$ hypotheses
$\\Gamma_j \\in \\mathbb{R}^{K \\times A \\times T_f \\times 2}$ from i.i.d.
$Z_j \\sim \\mathcal{N}(0, I)$, and the loss selects
$\\pi = \\arg\\min_{j \\in [m]} \\mathcal{L}_{\\text{IMLE}}(\\hat{Y}^{1}_{1:K}, \\Gamma_j)$,
where $\\mathcal{L}_{\\text{IMLE}}$ is the symmetric Chamfer distance between the
two trajectory sets across all agents.  An optional ground-truth term is gated
by ``loss_reg_gt_weight`` (default ``0.0`` for pure teacher distillation).
"""

import torch
from einops import rearrange
from torch import nn

from utils.normalization import unnormalize_min_max, unnormalize_sqrt


def _to_metric(traj: torch.Tensor, cfg) -> torch.Tensor:
    """Convert normalized future trajectories to metric scale for the loss."""
    norm = str(cfg.get("data_norm", "min_max") or "min_max")
    if norm == "min_max":
        return unnormalize_min_max(traj, cfg.fut_traj_min, cfg.fut_traj_max, -1, 1)
    if norm == "sqrt":
        a = torch.as_tensor([cfg.sqrt_x_a, cfg.sqrt_y_a], device=traj.device)
        b = torch.as_tensor([cfg.sqrt_x_b, cfg.sqrt_y_b], device=traj.device)
        return unnormalize_sqrt(traj, a, b)
    if norm == "original":
        return traj
    raise ValueError(f"Unsupported data_norm={norm!r} for IMLE loss")


class IMLE(nn.Module):
    def __init__(self, cfg, model, logger):
        super(IMLE, self).__init__()
        self.cfg = cfg
        self.model = model
        self.logger = logger

    def forward(self, x_data, num_to_gen=1):
        """Compute the teacher-sample Chamfer IMLE objective (or inference samples).

        Args:
            x_data: collated batch; during training ``x_data['y_t']`` holds the
                $K$ teacher rollouts $\\hat{Y}^{1}_{1:K}$ in normalized future
                scale, shape ``[B, K, A, T, 2]``.
            num_to_gen: number of student noise samples $m$ at inference.

        Returns:
            In training mode ``(loss, loss_chamfer, loss_gt)``; in eval mode the
            raw student predictions ``[B, m, K, A, T_f * 2]``.
        """
        # m student hypotheses, each containing K correlated trajectories.
        imle_gen = self.model(x_data, num_to_gen)  # [B, M, K, A, F * D]
        imle_gen_metric = _to_metric(imle_gen, self.cfg)

        if self.cfg.objective != 'set':
            raise NotImplementedError(f"Objective {self.cfg.objective} not implemented.")

        if self.training:
            # Target is the teacher ODE rollout set \hat{Y}^1_{1:K}, not raw GT.
            target = x_data['y_t']  # [B, K, A, T, 2] (teacher, normalized)
            target_metric = _to_metric(target, self.cfg)

            B, K, A, T, _ = target_metric.shape
            imle_gen_metric = imle_gen_metric.reshape(B, imle_gen_metric.shape[1], K, A, T, 2)
            M = imle_gen_metric.shape[1]

            # Symmetric Chamfer between the teacher set and each student set.
            if float(self.cfg.get('loss_reg_chamfer_weight', 1.0)):
                gen_ = rearrange(imle_gen_metric, 'B M K A T D -> B A M K 1 T D')
                target_ = rearrange(target_metric, 'B K A T D -> B A 1 1 K T D')
                pairwise_dist = torch.norm(gen_ - target_, dim=-1)  # [B, A, M, K, K, T]

                reduction = str(self.cfg.get('loss_reg_reduction', 'sum'))
                if reduction == 'sum':
                    pairwise_dist = pairwise_dist.sum(dim=-1)
                elif reduction == 'mean':
                    pairwise_dist = pairwise_dist.mean(dim=-1)
                else:
                    raise ValueError(f"Unsupported loss_reg_reduction={reduction!r}")

                min_gen_to_target = pairwise_dist.min(dim=-1)[0]  # [B, A, M, K]
                min_target_to_gen = pairwise_dist.min(dim=-2)[0]  # [B, A, M, K]
                chamfer_dist = min_gen_to_target.mean(dim=-1) + min_target_to_gen.mean(dim=-1)  # [B, A, M]
                chamfer_dist_m = chamfer_dist.mean(dim=1)  # [B, M]

                # Algorithm 1 line 9-10: pi = argmin_j L_IMLE(Y_hat, Gamma_j).
                loss_chamfer = chamfer_dist_m.min(dim=-1)[0].mean() * float(self.cfg.loss_reg_chamfer_weight)
            else:
                loss_chamfer = torch.tensor(0.0, device=imle_gen.device)

            # Optional GT supervision, gated off by default (pure distillation).
            if float(self.cfg.get('loss_reg_gt_weight', 0.0)):
                gt_metric = x_data['fut_traj_original_scale']  # [B, A, T, 2]
                gt_metric_ = rearrange(gt_metric, 'B A T D -> B 1 1 A T D')
                imle_gen_to_gt_dist = torch.norm(imle_gen_metric - gt_metric_, dim=-1)  # [B, M, K, A, T]
                if str(self.cfg.get('loss_reg_reduction', 'sum')) == 'sum':
                    imle_gen_to_gt_dist = imle_gen_to_gt_dist.sum(dim=-1)
                else:
                    imle_gen_to_gt_dist = imle_gen_to_gt_dist.mean(dim=-1)
                imle_gen_nn_gt = imle_gen_to_gt_dist.min(dim=-2)[0].mean(dim=-1)  # [B, M]
                gt_chosen_m = imle_gen_nn_gt.argmin(dim=-1)
                loss_gt = imle_gen_nn_gt[torch.arange(B, device=imle_gen.device), gt_chosen_m].mean() * float(self.cfg.loss_reg_gt_weight)
            else:
                loss_gt = torch.tensor(0.0, device=imle_gen.device)

            return loss_chamfer + loss_gt, loss_chamfer, loss_gt
        return imle_gen
