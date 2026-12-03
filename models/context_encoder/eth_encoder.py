import math

import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from models.context_encoder.agent_video_fusion import CausalTemporalCrossAttention
from models.context_encoder.mtr_encoder import SinusoidalPosEmb
from models.utils import polyline_encoder
from video_encoder.agent_encoder import AgentVideoEncoder, CompactAgentVideoEncoder

# ---------------------------------------------------------------------------
# Video-MoFlow global conditioning (SDD parity for `full`).
#
# - `off`: z_video_global is absent; pure kinematic stream.
# - `static`: [B, T_obs, D_VIDEO_RAW=512] fixed scene vector tiled over time
#   (legacy per-timestep concat; kept for checkpoint compatibility).
# - `full`: [B, D_VIDEO_RAW=512] already mean-pooled by the ETH/UCY dataloader
#   exactly like SDD. We project 512 -> d_v (default 32) and broadcast that
#   single vector across T_obs before concatenating it with each agent's
#   per-timestep state (abs_xy, rel_xy, vel_xy). Time is then flattened into
#   the feature dim, exactly like upstream SocialTransformer does.
#
# Gating: when cfg.USE_VIDEO is False or z_video is None at forward time,
# the module behaves identically to upstream MoFlow.
# ---------------------------------------------------------------------------


class SocialTransformer(nn.Module):
    def __init__(self, in_dim=48, hidden_dim=256, out_dim=128):
        super(SocialTransformer, self).__init__()
        self.encode_past = nn.Linear(in_dim, hidden_dim, bias=False)
        self.layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=2, dim_feedforward=hidden_dim, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.layer, num_layers=2)
        self.mlp_out = nn.Linear(hidden_dim, out_dim)

    def forward(self, past_traj, mask):
        """
        @param past_traj: [B, A, P, D]  (D = 6 baseline, or 6 + d_v with video)
        @param mask:      [B, A] or None
        """
        B, A, P, D = past_traj.shape
        past_traj = rearrange(past_traj, "b a p d -> b a (p d)")
        h_feat = self.encode_past(past_traj)  # [B, A, hidden_dim]
        h_feat_ = self.transformer_encoder(h_feat, mask=mask)
        h_feat = h_feat + h_feat_
        h_feat = self.mlp_out(h_feat)  # [B, A, out_dim]
        return h_feat


class DynamicFeatureGate(nn.Module):
    """Learnable gate between the kinematic and video feature streams.

    ``h_fused = h_kin + sigmoid(W @ h_vid + b) * h_vid``

    The sigmoid-bounded, per-dimension gate lets the network COMPLETELY
    suppress a noisy video channel (``gate -> 0``, falling back to the pure
    kinematic stream) or pass it through untouched (``gate -> 1``). This is the
    negative-transfer mitigation: on scenes where video conditioning hurts
    (coupa/gates), the gate learns to attenuate; on dense scenes (bookstore/
    nexus) it keeps the video residual.

    Weights are initialised so that ``sigmoid(W @ h_vid + b) ~ 1`` at
    ``step 0`` (``W ~ 0``, ``b = +2``), making the module a near no-op
    ``h_fused ~ h_kin + h_vid`` that only learns to gate once the data shows
    video features are harmful.
    """

    def __init__(self, dim: int, init_bias: float = 2.0) -> None:
        super().__init__()
        self.gate = nn.Linear(dim, dim, bias=True)
        # Identity-pass initialisation: W ~ N(0, 0.02), b = +2 -> sigmoid ~ 1.
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.gate.bias, init_bias)

    def forward(self, h_kin, h_vid):
        """
        Args:
            h_kin: [B, A, D] pure-kinematic trajectory embedding (z_traj).
            h_vid: [B, A, D] video-conditioned context (agent/scene fusion).
        Returns:
            h_fused: [B, A, D] kinematic stream + gated video residual.
        """
        gate = torch.sigmoid(self.gate(h_vid))  # [B, A, D] per-dim in (0, 1)
        return h_kin + gate * h_vid  # [B, A, D]


class ETHEncoder(nn.Module):
    def __init__(self, config, use_pre_norm):
        super().__init__()
        self.model_cfg = config
        dim = self.model_cfg.D_MODEL

        # --- video wiring (variant A) ---------------------------------------
        self.use_video = bool(self.model_cfg.get("USE_VIDEO", False))
        # past_traj channels per timestep before video concat (abs_xy + rel_xy + vel_xy)
        self.traj_channels = int(self.model_cfg.get("TRAJ_CHANNELS", 6))
        self.past_frames = int(self.model_cfg.get("PAST_FRAMES", 8))
        self.video_dim_raw = int(self.model_cfg.get("VIDEO_DIM_RAW", 512))
        self.video_dim = (
            int(self.model_cfg.get("VIDEO_DIM", 32)) if self.use_video else 0
        )

        if self.use_video:
            self.video_proj = nn.Linear(self.video_dim_raw, self.video_dim)
        else:
            self.video_proj = None

        # --- agent-centric video and tri-modal fusion -----------------------
        self.use_agent_video = bool(self.model_cfg.get("USE_AGENT_VIDEO", False))
        self.use_tri_modal_fusion = bool(
            self.model_cfg.get("USE_TRI_MODAL_FUSION", False)
        )
        self.agent_crop_size = self.model_cfg.get("AGENT_CROP_SIZE", [64, 64])
        self.resnet_freeze_blocks = self.model_cfg.get("RESNET_FREEZE_BLOCKS", 2)
        self.spatial_dropout_rate = self.model_cfg.get("SPATIAL_DROPOUT_RATE", 0.5)
        # Micro-batch limit for the agent CNN backbone (avoids OOM / cuDNN
        # workspace exhaustion from feeding the whole [B*A*T] crop batch through
        # the CNN at once).
        self.agent_encoder_chunk_size = self.model_cfg.get(
            "AGENT_ENCODER_CHUNK_SIZE", 32
        )
        # Backbone selection: 'resnet18' = the ImageNet-pretrained AgentVideoEncoder
        # (original lab training); 'compact' = the lightweight fully-convolutional
        # CompactAgentVideoEncoder (backbone `features` keys, no pretrained weights).
        self.agent_encoder_type = str(
            self.model_cfg.get("AGENT_ENCODER_TYPE", "resnet18")
        ).lower()

        if self.use_agent_video and self.use_tri_modal_fusion:
            if self.agent_encoder_type == "compact":
                self.agent_video_encoder = CompactAgentVideoEncoder(
                    d_model=dim,
                    dropout=self.spatial_dropout_rate,
                    chunk_size=self.agent_encoder_chunk_size,
                )
            else:
                self.agent_video_encoder = AgentVideoEncoder(
                    d_model=dim,
                    pretrained=True,
                    freeze_blocks=self.resnet_freeze_blocks,
                    spatial_dropout_rate=self.spatial_dropout_rate,
                    chunk_size=self.agent_encoder_chunk_size,
                )
        else:
            self.agent_video_encoder = None

        # Tri-modal fusion keeps the trajectory stream purely kinematic (the
        # video evidence enters through cross-attention), so the social encoder
        # must NOT expect the per-timestep video channels in that branch.
        # Variant A (no tri-modal fusion) still concatenates them as before.
        per_timestep = self.traj_channels
        if self.use_video and not self.use_tri_modal_fusion:
            per_timestep += self.video_dim
        social_in_dim = (
            self.past_frames * per_timestep
        )  # baseline: 8*6=48; variant A +video: 8*(6+32)=304

        ### build social encoder
        self.agent_social_encoder = SocialTransformer(
            in_dim=social_in_dim, hidden_dim=256, out_dim=dim
        )

        # Positional encoding
        self.pos_encoding = nn.Sequential(
            SinusoidalPosEmb(dim, theta=10000),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.agent_query_embedding = nn.Embedding(self.model_cfg.AGENTS, dim)
        self.mlp_pe = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, dim)
        )
        # build transformer encoder layers
        self.layer = nn.TransformerEncoderLayer(
            d_model=dim,
            dropout=self.model_cfg.get("DROPOUT_OF_ATTN", 0.1),
            nhead=self.model_cfg.NUM_ATTN_HEAD,
            dim_feedforward=dim * 4,
            norm_first=use_pre_norm,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            self.layer, num_layers=self.model_cfg.NUM_ATTN_LAYERS
        )

        # Cross-attention layers for tri-modal fusion
        if self.use_tri_modal_fusion:
            # ``USE_CAUSAL_TEMPORAL_FUSION`` selects the reusable per-agent
            # fusion block (Q=trajectory, K/V=agent video, flattened over
            # B*A so no cross-agent mixing is possible).  It is opt-in so
            # legacy agent-centric checkpoints keep their state-dict layout.
            self.use_causal_temporal_fusion = bool(
                self.model_cfg.get("USE_CAUSAL_TEMPORAL_FUSION", False)
            )
            if self.use_causal_temporal_fusion:
                self.agent_video_fusion = CausalTemporalCrossAttention(
                    d_model=dim,
                    nhead=self.model_cfg.NUM_ATTN_HEAD,
                    dropout=self.model_cfg.get("DROPOUT_OF_ATTN", 0.0),
                )
                self.cross_attn_agent = None
            else:
                self.agent_video_fusion = None
                self.cross_attn_agent = nn.MultiheadAttention(
                    embed_dim=dim,
                    num_heads=self.model_cfg.NUM_ATTN_HEAD,
                    batch_first=True,
                )
            self.cross_attn_scene = nn.MultiheadAttention(
                embed_dim=dim, num_heads=self.model_cfg.NUM_ATTN_HEAD, batch_first=True
            )
            # Scene-level video enters the scene cross-attention in the model
            # dimension ``D`` (not the 32-d variant-A concat channel).  Only
            # created when the global stream is enabled; the agent-centric-only
            # arm (``USE_VIDEO=False``) keeps the exact legacy state dict.
            self.scene_video_proj = (
                nn.Linear(self.video_dim_raw, dim) if self.use_video else None
            )
            # Dynamic feature gating (kinematic + video fusion).  Adds two tiny
            # parameter sets to the state dict, so enabling it for an experiment
            # requires (re)training from scratch or a checkpoint trained with
            # USE_VIDEO_GATING: True.
            self.use_video_gating = bool(self.model_cfg.get("USE_VIDEO_GATING", False))
            self.video_gate = DynamicFeatureGate(dim) if self.use_video_gating else None
        else:
            self.use_causal_temporal_fusion = False
            self.agent_video_fusion = None
            self.cross_attn_agent = None
            self.cross_attn_scene = None
            self.scene_video_proj = None
            self.video_gate = None

        self.num_out_channels = dim

    ### polyline encoder MLP PointNet [B, A, D]
    def build_polyline_encoder(
        self, in_channels, hidden_dim, num_layers, num_pre_layers=1, out_channels=None
    ):
        ret_polyline_encoder = polyline_encoder.PointNetPolylineEncoder(
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_pre_layers=num_pre_layers,
            out_channels=out_channels,
        )
        return ret_polyline_encoder

    def forward(self, past_traj, z_video=None, agent_crops=None):
        """
        past_traj: [B, A, P, traj_channels]   (traj_channels=6 baseline)
        z_video:   [B, P, D_VIDEO_RAW] or None
        agent_crops: [B, A, P, 3, h, w] or None
        """
        B, A, P, _ = past_traj.shape

        # Tri-modal fusion: Agent-Level -> Scene-Level cascaded cross-attention
        if (
            self.use_tri_modal_fusion
            and self.agent_video_encoder is not None
            and agent_crops is not None
        ):
            # Step 0: Encode agent crops to get z_agent_video
            z_agent_video = self.agent_video_encoder(agent_crops)  # [B, A, P, D]

            # Step 1: Get trajectory embeddings (without video concatenation)
            # Process past_traj through social encoder to get z_traj
            agent_feature = self.agent_social_encoder(past_traj, mask=None)  # [B, A, D]
            z_traj = agent_feature  # [B, A, D]

            # Step 2: Agent-Level Fusion (Q=z_traj, K=V=z_agent_video).
            # Both layouts below flatten (B, A) into the leading dimension, so
            # each agent's query only sees its own video tokens: zero cross-agent
            # leakage by construction.  The optional causal-temporal block adds
            # a residual + LayerNorm around the same per-agent attention.
            if self.agent_video_fusion is not None:
                z_local_fused = self.agent_video_fusion(z_traj, z_agent_video)
            else:
                q_traj = z_traj.reshape(B * A, 1, -1)  # [B*A, 1, D]
                k_agent_video = z_agent_video.reshape(B * A, P, -1)  # [B*A, P, D]
                # No key padding mask: every frame of the agent's own crop is valid.
                z_local_fused, _ = self.cross_attn_agent(
                    query=q_traj,
                    key=k_agent_video,
                    value=k_agent_video,
                )
                z_local_fused = z_local_fused.reshape(B, A, -1)  # [B, A, D]

            if z_video is not None:
                # Step 3: Scene-Level Fusion (Q=z_local_fused, K=V=z_video_global).
                # Accept both the legacy per-step [B, P, D_raw] contract and the
                # SDD-parity pooled [B, D_raw] contract used by ETH/UCY `full`.
                # The projection targets the model dimension because this K/V
                # set feeds a D-wide cross-attention (unlike variant A's concat).
                if z_video.dim() == 3:
                    z_scene = self.scene_video_proj(z_video)  # [B, P, D]
                else:
                    z_scene = self.scene_video_proj(z_video)[:, None, :].expand(
                        B, P, z_local_fused.shape[-1]
                    )
                z_video_global_expanded = z_scene[:, None, :, :].expand(
                    B, A, P, z_local_fused.shape[-1]
                )

                # Reshape for cross-attention: [B*A, 1, D] and [B*A, P, D]
                q_local = z_local_fused.reshape(B * A, 1, -1)  # [B*A, 1, D]
                k_video = z_video_global_expanded.reshape(B * A, P, -1)  # [B*A, P, D]
                v_video = k_video  # [B*A, P, D]

                # Create identity mask for scene-level fusion (same logic as above)
                identity_mask_scene = torch.ones(
                    B * A, P, dtype=torch.bool, device=past_traj.device
                )

                # Apply cross-attention: Q=z_local_fused, K=V=z_video_global.
                # Residual: the pooled scene token is broadcast identically
                # across time/agents, so a pure cross-attention output would be
                # query-independent and would erase the agent-centric signal.
                # Adding it back keeps the cascade monotone (agent evidence +
                # scene context).
                z_ctx, _ = self.cross_attn_scene(
                    query=q_local,
                    key=k_video,
                    value=v_video,
                    key_padding_mask=~identity_mask_scene,
                )

                # Reshape back to [B, A, D]
                z_ctx = z_local_fused + z_ctx.reshape(B, A, -1)  # [B, A, D]
            else:
                # Agent-centric only (USE_VIDEO=False): no scene-level features.
                # The agent-fused context is already the final context.
                z_ctx = z_local_fused

            # ---- Dynamic feature gating ------------------------------------
            # Suppress noisy video features: h_fused = h_kin + sigma(W h_vid + b)*h_vid.
            #   h_kin : [B, A, D] pure-kinematic trajectory embedding (z_traj, the
            #           social-encoder output WITHOUT any video concat).
            #   h_vid : [B, A, D] video-conditioned context (z_ctx).
            #   gate  : [B, A, D] sigmoid-bounded per-dim weights in (0, 1).
            #   z_ctx : [B, A, D] kinematic + gated video residual (fed to the
            #           motion decoder exactly as before).
            if self.video_gate is not None:
                z_ctx = self.video_gate(h_kin=agent_feature, h_vid=z_ctx)  # [B, A, D]

        else:
            # Fall back to existing variant A behavior.  In the tri-modal arm
            # the social encoder was built for pure kinematic input, so when a
            # caller has no crop batch we degrade to the kinematic stream
            # instead of concatenating incompatible video channels.
            concat_video = self.use_video and not self.use_tri_modal_fusion
            if concat_video and z_video is not None:
                # Two supported conditioning contracts:
                #   [B, P, D_raw]  — per-timestep features (ETH/UCY pipeline)
                #   [B, D_raw]     — scene-level pooled vector (SDD global;
                #                    broadcast uniformly across agents/time)
                if z_video.dim() == 3:
                    z = self.video_proj(z_video)  # [B, P, d_v]
                    z = z.unsqueeze(1).expand(B, A, P, self.video_dim)  # [B, A, P, d_v]
                else:
                    # ETH/UCY `full` (SDD parity): one pooled vector per frame.
                    z = self.video_proj(z_video)  # [B, d_v]
                    z = z[:, None, None, :].expand(B, A, P, self.video_dim)
                past_traj = torch.cat([past_traj, z], dim=-1)  # [B, A, P, 6+d_v]
            elif concat_video and z_video is None:
                # Inference-time safety: pad with zeros so shapes still match.
                zeros = past_traj.new_zeros(B, A, P, self.video_dim)
                past_traj = torch.cat([past_traj, zeros], dim=-1)

            agent_feature = self.agent_social_encoder(past_traj, mask=None)  # [B, A, D]

            ### use positional encoding
            pos_encoding = self.pos_encoding(
                torch.arange(agent_feature.shape[1]).to(past_traj.device)
            )  # [A, D]

            ### enforce positional encoding earlier here
            agent_query = self.agent_query_embedding(
                torch.arange(self.model_cfg.AGENTS).to(past_traj.device)
            )  # [A, D]

            pos_encoding = self.mlp_pe(
                torch.cat([agent_query, pos_encoding], dim=-1)
            )  # [A, D]

            agent_feature = agent_feature + pos_encoding.unsqueeze(0)  # [B, A, D]
            encoder_out = self.transformer_encoder(agent_feature)

            z_ctx = encoder_out

        return z_ctx
