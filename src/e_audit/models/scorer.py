"""Occluded Epistemic Scorers (Zero-Param Geometric Baseline & Lean Server-Native Neural Scorer).

CRITICAL DESIGN INVARIANT:
Both scorers mask strictly to OCCLUDED / PRE-PEEK ticks (V_team == 0), ensuring pure aimbots
(which only fire when enemies are visible) do NOT confound wallhack / DMA ESP detection.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from e_audit.config import EAuditConfig
from e_audit.native.accel import occluded_align_scores_native


def count_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    """Count total or trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if (not trainable_only or p.requires_grad))


def occluded_crosshair_alignment_score(
    player_pos: NDArray[np.float32],
    player_yaw_deg: NDArray[np.float32],
    player_pitch_deg: NDArray[np.float32],
    enemy_trajs: NDArray[np.float32],
    occluded_mask: NDArray[np.bool_],
    *,
    sharpness_deg: float = 12.0,
    use_native: bool = True,
) -> NDArray[np.float64]:
    """Zero-parameter server-native occluded wall-tracking & pre-aim alignment statistic.

    Evaluates how tightly Player i's 3D view ray aligns with candidate hidden enemy trajectories
    strictly on ticks where those enemies are OCCLUDED from the entire team (`occluded_mask=True`).
    Because Model-X E-CRT compares the TRUE trajectory W_r against M=64 counterfactual worlds
    sampled from b_smooth(W | O_team), common map angles cancel out automatically!

    Args:
        player_pos: (T, 3) audited player's world coordinates.
        player_yaw_deg, player_pitch_deg: (T,) audited player's view angles [deg].
        enemy_trajs: (K, T, 3) K candidate enemy trajectories (K=1 true + M counterfactuals).
        occluded_mask: (T,) True on ticks where the target enemy is legally unseen/unheard.
    Returns:
        scores: (K,) scalar alignment log-scores (higher = tighter occluded tracking / pre-aim).
    """
    k_cand, steps, _ = enemy_trajs.shape
    mask = np.asarray(occluded_mask, dtype=np.bool_)
    if not np.any(mask):
        return np.zeros(k_cand, dtype=np.float64)

    if use_native:
        native_out = occluded_align_scores_native(
            player_pos,
            player_yaw_deg,
            player_pitch_deg,
            enemy_trajs,
            mask,
            sharpness_deg=sharpness_deg,
        )
        if native_out is not None:
            return native_out

    yaw = np.deg2rad(player_yaw_deg[mask])
    pitch = np.deg2rad(player_pitch_deg[mask])
    # Source 2 forward unit vector
    fx = np.cos(pitch) * np.cos(yaw)
    fy = np.cos(pitch) * np.sin(yaw)
    fz = -np.sin(pitch)
    fwd = np.stack([fx, fy, fz], axis=-1)  # (T_occ, 3)

    p_occ = player_pos[mask]               # (T_occ, 3)
    e_occ = enemy_trajs[:, mask, :]        # (K, T_occ, 3)
    rel = e_occ - p_occ[None, :, :]        # (K, T_occ, 3)
    dist = np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1.0)
    unit_rel = rel / dist

    cos_ang = np.clip(np.sum(unit_rel * fwd[None, :, :], axis=-1), -1.0, 1.0)  # (K, T_occ)
    ang_deg = np.rad2deg(np.arccos(cos_ang))  # [0, 180]

    # Sharp Gaussian-cone alignment kernel concentrated within ~12 deg of occluded enemy
    align = np.exp(-0.5 * (ang_deg / sharpness_deg) ** 2)
    # Weight closer threats slightly more strongly (closer wallhacks are tactically decisive)
    dist_w = 1.0 / (1.0 + (dist.squeeze(-1) / 1500.0))
    return np.asarray(np.sum(align * dist_w, axis=-1), dtype=np.float64)


class NeuralOccludedActionScorer(nn.Module):
    """Lean (~0.5M-4M param) server-native causal Transformer scorer g_theta(W_r, A_r, O_r).

    Trained directly via the GRO (Growth-Rate Optimal) log-wealth objective on E-CRT pairs
    (or clean pro rounds + Stackelberg closet-ESP policy rollouts) — ZERO pixels at runtime.
    """

    def __init__(self, cfg: EAuditConfig) -> None:
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.player_feat_dim + cfg.rel_enemy_feat_dim
        self.in_proj = nn.Linear(in_dim, cfg.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * 3,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.score_head = nn.Linear(cfg.d_model, 1)

    def forward(
        self,
        player_feats: torch.Tensor,
        rel_enemy_feats: torch.Tensor,
        occluded_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute round-level log-score log g_theta(W_r, A_r, O_r) of shape (B,).

        Args:
            player_feats: (B, T, player_feat_dim) causal player motion/aim/button telemetry.
            rel_enemy_feats: (B, T, rel_enemy_feat_dim) relative geometry to candidate enemy W_r.
            occluded_mask: (B, T) float/bool mask == 1 ONLY on occluded/pre-peek ticks.
        """
        x = torch.cat([player_feats, rel_enemy_feats], dim=-1)
        h = self.in_proj(x)
        seq_len = h.shape[1]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool), diagonal=1
        )
        h = self.norm(self.encoder(h, mask=causal_mask))
        step_scores = self.score_head(h).squeeze(-1)  # (B, T)
        mask_f = occluded_mask.float()
        denom = torch.clamp(mask_f.sum(dim=-1), min=1.0)
        # Scale by sqrt(T_occ) so longer occluded encounters carry natural information weight
        pooled: torch.Tensor = (step_scores * mask_f).sum(dim=-1) / torch.sqrt(denom)
        return pooled


def gro_ecrt_loss(
    true_log_score: torch.Tensor,
    counterfactual_log_scores: torch.Tensor,
) -> torch.Tensor:
    """Growth-Rate Optimal (GRO) loss maximizing E[log E_r^{E-CRT}(M)] against closet cheaters.

    Minimizing -log E_r = logsumexp([s_true, s_1..s_M]) - log(M + 1) - s_true is exact
    InfoNCE / cross-entropy over the M+1 exchangeable worlds!
    """
    m = counterfactual_log_scores.shape[-1]
    logits = torch.cat([true_log_score.unsqueeze(-1), counterfactual_log_scores], dim=-1)
    targets = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.long)
    # Subtract log(M+1) constant so loss == -E[log E_r^{E-CRT}] directly in nats
    return F.cross_entropy(logits, targets) - math.log(m + 1)
