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
    if not math.isfinite(sharpness_deg) or sharpness_deg <= 0.0:
        raise ValueError(f"sharpness_deg must be finite and > 0, got {sharpness_deg}")

    e_trajs = np.asarray(enemy_trajs)
    if e_trajs.ndim != 3 or e_trajs.shape[2] != 3:
        raise ValueError(f"Expected enemy_trajs shape (K, T, 3), got {e_trajs.shape}")
    k_cand, steps, _ = e_trajs.shape

    p_pos = np.asarray(player_pos)
    p_yaw = np.asarray(player_yaw_deg)
    p_pitch = np.asarray(player_pitch_deg)
    mask = np.asarray(occluded_mask, dtype=np.bool_)

    if p_pos.shape != (steps, 3):
        raise ValueError(f"Expected player_pos shape ({steps}, 3), got {p_pos.shape}")
    if p_yaw.shape != (steps,) or p_pitch.shape != (steps,) or mask.shape != (steps,):
        raise ValueError(
            f"Expected yaw/pitch/mask shape ({steps},), got "
            f"{p_yaw.shape}, {p_pitch.shape}, {mask.shape}"
        )

    if k_cand == 0:
        return np.zeros(0, dtype=np.float64)
    if steps == 0 or not np.any(mask):
        return np.zeros(k_cand, dtype=np.float64)

    # Exclude ticks where player pose or view angles are NaN/Inf so they never poison scores.
    p_valid = (
        np.all(np.isfinite(p_pos), axis=-1)
        & np.isfinite(p_yaw)
        & np.isfinite(p_pitch)
    )
    eff_mask = mask & p_valid
    if not np.any(eff_mask):
        return np.zeros(k_cand, dtype=np.float64)

    e_occ_raw = e_trajs[:, eff_mask, :]
    e_all_finite = bool(np.all(np.isfinite(e_occ_raw)))

    if use_native and e_all_finite:
        native_out = occluded_align_scores_native(
            np.asarray(p_pos, dtype=np.float32),
            np.asarray(p_yaw, dtype=np.float32),
            np.asarray(p_pitch, dtype=np.float32),
            np.asarray(e_trajs, dtype=np.float32),
            eff_mask,
            sharpness_deg=sharpness_deg,
        )
        if native_out is not None and np.all(np.isfinite(native_out)):
            return native_out

    yaw = np.deg2rad(p_yaw[eff_mask].astype(np.float64))
    pitch = np.deg2rad(p_pitch[eff_mask].astype(np.float64))
    # Source 2 forward unit vector
    fx = np.cos(pitch) * np.cos(yaw)
    fy = np.cos(pitch) * np.sin(yaw)
    fz = -np.sin(pitch)
    fwd = np.stack([fx, fy, fz], axis=-1)  # (T_occ, 3)

    p_occ = p_pos[eff_mask].astype(np.float64)            # (T_occ, 3)
    valid_e = np.all(np.isfinite(e_occ_raw), axis=-1)     # (K, T_occ)
    e_occ = np.where(valid_e[:, :, None], e_occ_raw.astype(np.float64), 0.0)
    rel = e_occ - p_occ[None, :, :]                       # (K, T_occ, 3)

    # Overflow-safe Euclidean norm even for huge coordinates
    max_comp = np.max(np.abs(rel), axis=-1, keepdims=True)
    safe_scale = np.where(max_comp > 1e100, max_comp, 1.0)
    scaled_rel = rel / safe_scale
    dist_scaled = np.linalg.norm(scaled_rel, axis=-1, keepdims=True)
    dist = np.maximum(dist_scaled * safe_scale, 1.0)
    unit_rel = scaled_rel / np.maximum(dist_scaled, 1e-30)

    cos_ang = np.clip(np.sum(unit_rel * fwd[None, :, :], axis=-1), -1.0, 1.0)  # (K, T_occ)
    ang_deg = np.rad2deg(np.arccos(cos_ang))  # [0, 180]

    # Sharp Gaussian-cone alignment kernel concentrated within ~12 deg of occluded enemy
    align = np.exp(-0.5 * (ang_deg / sharpness_deg) ** 2)
    # Weight closer threats slightly more strongly (closer wallhacks are tactically decisive)
    dist_w = 1.0 / (1.0 + (dist.squeeze(-1) / 1500.0))
    contrib = np.where(valid_e, align * dist_w, 0.0)
    return np.asarray(np.sum(contrib, axis=-1), dtype=np.float64)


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

    def _zero_grad_anchor(self, device: torch.device) -> torch.Tensor:
        return (self.score_head.weight.sum() * 0.0).to(device=device, dtype=torch.float32)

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
          - Sanitizes NaN/Inf inputs and masks via `torch.nan_to_num`,
          - Handles `B == 0`, `T == 0`, and all-zero `occluded_mask` with valid grad flow,
          - Caps attention window at `max_seq_len` (default 512 = 64s @ 8 Hz) to prevent OOM
            on marathon overtime rounds,
          - Performs masked temporal pooling in float32 for AMP (fp16/bf16) numerical stability.
        """
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        bsz, seq_len = int(player_feats.shape[0]), int(player_feats.shape[1])
        if bsz == 0 or seq_len == 0:
            return (
                torch.zeros(bsz, device=player_feats.device, dtype=torch.float32)
                + self._zero_grad_anchor(player_feats.device)
            )
        if seq_len > max_seq_len:
            player_feats = player_feats[:, -max_seq_len:, :]
            rel_enemy_feats = rel_enemy_feats[:, -max_seq_len:, :]
            occluded_mask = occluded_mask[:, -max_seq_len:]
            seq_len = max_seq_len

        x = torch.cat([player_feats, rel_enemy_feats], dim=-1)
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        autocast_on = torch.is_autocast_enabled(player_feats.device.type)
        if not autocast_on and x.dtype != self.in_proj.weight.dtype:
            x = x.to(dtype=self.in_proj.weight.dtype)

        h = self.in_proj(x)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool), diagonal=1
        )
        h = self.norm(self.encoder(h, mask=causal_mask))
        step_scores = self.score_head(h).squeeze(-1)  # (B, T)

        step_f32 = torch.nan_to_num(step_scores.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        mask_f = torch.nan_to_num(
            occluded_mask.float(), nan=0.0, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        denom = torch.clamp(mask_f.sum(dim=-1), min=1.0)
        pooled: torch.Tensor = (step_f32 * mask_f).sum(dim=-1) / torch.sqrt(denom)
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
        if rel_cf_feats.ndim != 4:
            raise ValueError(
                f"Expected rel_cf_feats shape (B, M, T, D_rel), got {tuple(rel_cf_feats.shape)}"
            )
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        bsz, m_cf, steps, d_rel = (
            int(rel_cf_feats.shape[0]),
            int(rel_cf_feats.shape[1]),
            int(rel_cf_feats.shape[2]),
            int(rel_cf_feats.shape[3]),
        )
        if m_cf == 0 or bsz == 0 or steps == 0:
            return (
                torch.zeros((bsz, m_cf), device=rel_cf_feats.device, dtype=torch.float32)
                + self._zero_grad_anchor(rel_cf_feats.device)
            )
        step_chunk = max(1, int(chunk_size))
        out_chunks: list[torch.Tensor] = []
        for start in range(0, m_cf, step_chunk):
            end = min(m_cf, start + step_chunk)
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

    Applies soft logit capping (`logit_cap * tanh(logits / logit_cap)`) in float32 to prevent
    unbounded logit drift, AMP overflow, and gradient collapse over long runs while preserving
    exact ranking!
    """
    if counterfactual_log_scores.ndim < 2:
        raise ValueError(
            "Expected counterfactual_log_scores to have shape (..., M), "
            f"got {tuple(counterfactual_log_scores.shape)}"
        )
    if true_log_score.shape != counterfactual_log_scores.shape[:-1]:
        raise ValueError(
            f"Shape mismatch: true_log_score {tuple(true_log_score.shape)} vs "
            f"counterfactual_log_scores {tuple(counterfactual_log_scores.shape)}"
        )
    m = int(counterfactual_log_scores.shape[-1])
    true_s = torch.nan_to_num(true_log_score.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    cf_s = torch.nan_to_num(counterfactual_log_scores.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    logits = torch.cat([true_s.unsqueeze(-1), cf_s], dim=-1).reshape(-1, m + 1)
    if logits.shape[0] == 0:
        return logits.sum() * 0.0
    if math.isfinite(logit_cap) and logit_cap > 0.0:
        cap = float(logit_cap)
        logits = cap * torch.tanh(logits / cap)
    targets = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.long)
    return F.cross_entropy(logits, targets) - math.log(m + 1)
