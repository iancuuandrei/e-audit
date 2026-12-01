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
        *,
        max_seq_len: int = 512,
    ) -> torch.Tensor:
        """Compute round-level log-score log g_theta(W_r, A_r, O_r) of shape (B,).

        Hardened against real-data edge cases:
          - Sanitizes NaN/Inf inputs via `torch.nan_to_num`,
          - Handles `T == 0` gracefully without crashing,
          - Caps attention window at `max_seq_len` (default 512 = 64s @ 8 Hz) to prevent OOM
            on marathon overtime rounds.
        """
        bsz, seq_len = player_feats.shape[0], player_feats.shape[1]
        if seq_len == 0:
            return torch.zeros(bsz, device=player_feats.device, dtype=player_feats.dtype)
        if seq_len > max_seq_len:
            player_feats = player_feats[:, -max_seq_len:, :]
            rel_enemy_feats = rel_enemy_feats[:, -max_seq_len:, :]
            occluded_mask = occluded_mask[:, -max_seq_len:]
            seq_len = max_seq_len

        x = torch.cat([player_feats, rel_enemy_feats], dim=-1)
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        h = self.in_proj(x)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool), diagonal=1
        )
        h = self.norm(self.encoder(h, mask=causal_mask))
        step_scores = self.score_head(h).squeeze(-1)  # (B, T)
        mask_f = occluded_mask.float()
        denom = torch.clamp(mask_f.sum(dim=-1), min=1.0)
        pooled: torch.Tensor = (step_scores * mask_f).sum(dim=-1) / torch.sqrt(denom)
        return pooled

    def score_counterfactuals_chunked(
        self,
        player_feats: torch.Tensor,
        rel_cf_feats: torch.Tensor,
        occluded_mask: torch.Tensor,
        *,
        chunk_size: int = 16,
        max_seq_len: int = 512,
    ) -> torch.Tensor:
        """Memory-bounded VRAM-safe scoring of `(B, M, T, D_rel)` counterfactual worlds."""
        bsz, m_cf, steps, d_rel = rel_cf_feats.shape
        out_chunks: list[torch.Tensor] = []
        for start in range(0, m_cf, max(1, chunk_size)):
            end = min(m_cf, start + max(1, chunk_size))
            cur_m = end - start
            p_exp = (
                player_feats.unsqueeze(1)
                .expand(-1, cur_m, -1, -1)
                .reshape(bsz * cur_m, steps, -1)
            )
            r_flat = rel_cf_feats[:, start:end].reshape(bsz * cur_m, steps, d_rel)
            m_exp = occluded_mask.unsqueeze(1).expand(-1, cur_m, -1).reshape(bsz * cur_m, steps)
            sc = self.forward(p_exp, r_flat, m_exp, max_seq_len=max_seq_len).view(bsz, cur_m)
            out_chunks.append(sc)
        return torch.cat(out_chunks, dim=1)


def gro_ecrt_loss(
    true_log_score: torch.Tensor,
    counterfactual_log_scores: torch.Tensor,
    *,
    logit_cap: float = 30.0,
) -> torch.Tensor:
    """Growth-Rate Optimal (GRO) loss maximizing E[log E_r^{E-CRT}(M)] against closet cheaters.

    Applies soft logit capping (`logit_cap * tanh(logits / logit_cap)`) to prevent unbounded
    logit drift and gradient collapse over long runs while preserving exact ranking!
    """
    m = counterfactual_log_scores.shape[-1]
    logits = torch.cat([true_log_score.unsqueeze(-1), counterfactual_log_scores], dim=-1)
    if logit_cap > 0.0:
        logits = logit_cap * torch.tanh(logits / logit_cap)
    targets = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.long)
    return F.cross_entropy(logits, targets) - math.log(m + 1)
