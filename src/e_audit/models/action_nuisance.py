"""Clean Action Nuisance Predictor `p_hat(A_{t,k} | F_{t-})` & Pro -> MM Hierarchical Adaptation.

Predicts per-player legitimate 5-channel action distributions conditioned on strictly pre-decision
(`<= t-1`) legal history AND map/sighting static node features (zero audited yaw leakage!):
  1. World-frame aim compass sector (`J = 12` contiguous 30-deg sectors)
  2. Readiness transition (`2` bins: stayed vulnerable vs switched to firearm)
  3. Macro movement/rotation (`1 + R = 9` bins: stationary + 8 velocity compass sectors)
  4. Corner-clearing posture (`3` bins: careless/unarmed, forward W-key, active off-axis clearing)
  5. Utility throw commitment (`1 + J = 13` bins: no-throw + 12 grenade throw compass sectors)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from e_audit.config import EAuditConfig
from e_audit.models.enemy_world import (
    ACOUSTIC_CUE_DIM,
    PUBLIC_FEAT_DIM,
    READINESS_DIST_BINS,
    STATIC_NODE_FEAT_DIM,
    TEAM_FEAT_DIM,
    SinusoidalTimeEncoding,
)


def _gather_masked_node_feats(node_feat: torch.Tensor, area_ids: torch.Tensor) -> torch.Tensor:
    v = int(node_feat.shape[0])
    if v == 0:
        return torch.zeros(
            (*area_ids.shape, node_feat.shape[-1]), device=node_feat.device, dtype=node_feat.dtype
        )
    valid = (area_ids >= 0) & (area_ids < v)
    gathered = node_feat[area_ids.clamp(0, v - 1)]
    return torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))


class CleanActionNuisanceNet(nn.Module):
    """Per-player causal clean-action predictor over legal history + map/sighting areas."""

    def __init__(self, cfg: EAuditConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.team_proj = nn.Linear(TEAM_FEAT_DIM, d)
        self.self_proj = nn.Linear(TEAM_FEAT_DIM, d)
        self.pub_proj = nn.Linear(PUBLIC_FEAT_DIM, d)
        self.cue_proj = nn.Linear(ACOUSTIC_CUE_DIM + 1, d)
        self.obs_area_proj = nn.Linear(STATIC_NODE_FEAT_DIM, d)
        self.sight_area_proj = nn.Linear(STATIC_NODE_FEAT_DIM, d)
        self.time_pe = SinusoidalTimeEncoding(d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=d * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=max(2, cfg.n_layers - 1), enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d)
        self.aim_action_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, cfg.num_action_bins),
        )
        self.readiness_head = nn.Sequential(
            nn.Linear(d * 3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 2),
        )
        self.rotation_action_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, 1 + cfg.num_rotation_bins),
        )
        self.clearing_action_head = nn.Sequential(
            nn.Linear(d * 3, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 3),
        )
        self.utility_action_head = nn.Sequential(
            nn.Linear(d * 3, d),
            nn.GELU(),
            nn.Linear(d, 1 + cfg.num_action_bins),
        )
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        team_features: torch.Tensor,  # (B, T, 5, 12) strictly <= t-1
        public_features: torch.Tensor,  # (B, T, 8) strictly <= t-1
        acoustic_cues: torch.Tensor,  # (B, T, 5, 4) strictly <= t-1
        sighting_age_sec: torch.Tensor,  # (B, T, 5) strictly <= t-1
        *,
        node_feat: torch.Tensor | None = None,
        observer_areas: torch.Tensor | None = None,
        sighting_areas: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return calibrated per-player log-probs `(B, T, 5, J)` and `(B, T, 5, 2)`."""
        steps = int(public_features.shape[1])
        t_clean = torch.nan_to_num(team_features, nan=0.0, posinf=1e3, neginf=-1e3)
        p_clean = torch.nan_to_num(public_features, nan=0.0, posinf=1e3, neginf=-1e3)
        a_clean = torch.nan_to_num(acoustic_cues, nan=0.0, posinf=1e3, neginf=-1e3)
        s_age = torch.clamp(torch.nan_to_num(sighting_age_sec, nan=99.0), 0.0, 99.0) / 99.0

        self_emb = self.self_proj(t_clean)  # (B, T, 5, D)
        sight_emb = torch.zeros_like(self_emb)
        if node_feat is not None and int(node_feat.shape[0]) > 0:
            nf_clean = torch.nan_to_num(node_feat, nan=0.0, posinf=1e3, neginf=-1e3).to(
                t_clean.dtype
            )
            if observer_areas is not None:
                obs_nf = _gather_masked_node_feats(nf_clean, observer_areas)
                self_emb = self_emb + self.obs_area_proj(obs_nf)
            if sighting_areas is not None:
                s_nf = _gather_masked_node_feats(nf_clean, sighting_areas)
                sight_emb = self.sight_area_proj(s_nf)

        h_in = (
            self.team_proj(t_clean).mean(dim=2)
            + self.pub_proj(p_clean)
            + (self.cue_proj(torch.cat([a_clean, s_age.unsqueeze(-1)], dim=-1)) + sight_emb).mean(
                dim=2
            )
        )
        pe = self.time_pe(steps, h_in.device).unsqueeze(0).to(h_in.dtype)
        causal_mask = torch.triu(
            torch.ones(steps, steps, device=h_in.device, dtype=torch.bool), diagonal=1
        )
        h = self.norm(self.encoder(h_in + pe, mask=causal_mask))
        sight_pool = sight_emb.mean(dim=2, keepdim=True).expand_as(self_emb)
        pair = torch.cat([self_emb, h.unsqueeze(2).expand_as(self_emb), sight_pool], dim=-1)
        temp = torch.exp(torch.clamp(self.log_temperature.float(), -2.0, 2.0))
        return {
            "aim_log_probs": F.log_softmax(self.aim_action_head(pair).float() / temp, dim=-1),
            "readiness_log_probs": F.log_softmax(self.readiness_head(pair).float() / temp, dim=-1),
            "rotation_log_probs": F.log_softmax(
                self.rotation_action_head(pair).float() / temp, dim=-1
            ),
            "clearing_log_probs": F.log_softmax(
                self.clearing_action_head(pair).float() / temp, dim=-1
            ),
            "utility_log_probs": F.log_softmax(
                self.utility_action_head(pair).float() / temp, dim=-1
            ),
        }


def blend_hierarchical_domain_prior(
    q_pro: NDArray[np.float64],
    q_mm: NDArray[np.float64] | None = None,
    q_phys: NDArray[np.float64] | None = None,
    *,
    w_mm: float = 0.50,
    w_pro: float = 0.35,
    w_phys: float = 0.15,
    past_match_counts: NDArray[np.float64] | None = None,
    shrinkage_tau: float = 12.0,
) -> NDArray[np.float64]:
    """Hierarchical Pro -> MM domain-adapted prior with past-round empirical-Bayes update."""
    qp = np.maximum(np.nan_to_num(np.asarray(q_pro, dtype=np.float64), nan=0.0), 0.0)
    qp_sum = np.sum(qp, axis=-1, keepdims=True)
    l_dim = int(qp.shape[-1])
    qp = np.where(qp_sum > 1e-15, qp / np.maximum(qp_sum, 1e-15), 1.0 / float(max(1, l_dim)))

    total_w = max(0.0, float(w_pro))
    mix = total_w * qp
    if q_mm is not None and w_mm > 0.0:
        qm = np.maximum(np.nan_to_num(np.asarray(q_mm, dtype=np.float64), nan=0.0), 0.0)
        qm_sum = np.sum(qm, axis=-1, keepdims=True)
        qm = np.where(qm_sum > 1e-15, qm / np.maximum(qm_sum, 1e-15), 1.0 / float(max(1, l_dim)))
        mix = mix + float(w_mm) * qm
        total_w += float(w_mm)
    if q_phys is not None and w_phys > 0.0:
        qf = np.maximum(np.nan_to_num(np.asarray(q_phys, dtype=np.float64), nan=0.0), 0.0)
        qf_sum = np.sum(qf, axis=-1, keepdims=True)
        qf = np.where(qf_sum > 1e-15, qf / np.maximum(qf_sum, 1e-15), 1.0 / float(max(1, l_dim)))
        mix = mix + float(w_phys) * qf
        total_w += float(w_phys)
    elif w_phys > 0.0:
        mix = mix + float(w_phys) * (1.0 / float(max(1, l_dim)))
        total_w += float(w_phys)

    q_pop = mix / max(total_w, 1e-12)
    if past_match_counts is not None:
        counts = np.maximum(
            np.nan_to_num(np.asarray(past_match_counts, dtype=np.float64), nan=0.0), 0.0
        )
        tau = max(1e-6, float(shrinkage_tau))
        q_pop = (counts + tau * q_pop) / (np.sum(counts, axis=-1, keepdims=True) + tau)
    q_pop = np.maximum(q_pop, 0.0)
    return np.asarray(
        q_pop / np.maximum(np.sum(q_pop, axis=-1, keepdims=True), 1e-15), dtype=np.float64
    )


def build_world_aim_interaction_matrix(
    num_sectors: int = 12,
    *,
    sharpness_bins: float = 0.75,
    contrast: float = 10.0,
) -> NDArray[np.float64]:
    """Positive cyclic `J x J` compass interaction table peaking when aim aligns with hidden enemy.

    Detects BOTH sustained locked-on tracking (0-1 deg noise) AND sudden wallhack snaps without
    any HOLD-bin blindspot (clean common-angle holds are automatically neutralized by Sinkhorn
    against `p_hat(A_t | F_{t-})`!).
    """
    n = max(4, int(num_sectors))
    idx = np.arange(n, dtype=np.float64)
    diff = np.abs(idx[:, None] - idx[None, :])
    cyc = np.minimum(diff, float(n) - diff)
    sig = max(float(sharpness_bins), 0.25)
    return np.asarray(1.0 + float(contrast) * np.exp(-0.5 * (cyc / sig) ** 2), dtype=np.float64)


def build_readiness_interaction_matrix(
    num_dist_bins: int = READINESS_DIST_BINS,
    *,
    contrast: float = 3.0,
) -> NDArray[np.float64]:
    """Positive `2 x L_dist` interaction table for readiness-hazard decisions."""
    l_d = max(2, int(num_dist_bins))
    frac = np.linspace(0.0, 1.0, l_d, dtype=np.float64)
    g = np.ones((2, l_d), dtype=np.float64)
    g[0, :] = 1.0 + float(contrast) * frac
    g[1, :] = 1.0 + float(contrast) * (1.0 - frac)
    return g


def build_rotation_interaction_matrices(
    num_sectors: int = 8,
    *,
    sharpness_bins: float = 0.65,
    contrast: float = 10.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return `(G_toward, G_avoid)` positive `(1 + R) x R` tables for macro radar rotations.

    - Row 0 (stationary) is neutral `1.0`.
    - `G_toward` peaks when player velocity aligns with hidden enemy mass centroid (CT rotate /
      hunt). `G_avoid` peaks when velocity moves opposite to hidden enemy cluster (T dodging stack).
    """
    r = max(4, int(num_sectors))
    idx = np.arange(r, dtype=np.float64)
    diff = np.abs(idx[:, None] - idx[None, :])
    cyc = np.minimum(diff, float(r) - diff)
    opp_diff = np.abs(idx[:, None] - ((idx[None, :] + 0.5 * float(r)) % float(r)))
    opp_cyc = np.minimum(opp_diff, float(r) - opp_diff)
    sig = max(float(sharpness_bins), 0.25)

    g_toward = np.ones((1 + r, r), dtype=np.float64)
    g_toward[1:, :] = 1.0 + float(contrast) * np.exp(-0.5 * (cyc / sig) ** 2)
    g_avoid = np.ones((1 + r, r), dtype=np.float64)
    g_avoid[1:, :] = 1.0 + float(contrast) * np.exp(-0.5 * (opp_cyc / sig) ** 2)
    return g_toward, g_avoid


def build_clearing_interaction_matrix(*, contrast: float = 10.0) -> NDArray[np.float64]:
    """Positive `3 x 4` corner-clearing interaction table (`[careless, fwd, clear] x [threat]`).

    Peaks when a player runs careless/unarmed ONLY in empty zones (`x=3`) AND switches to active
    off-axis corner-clearing ONLY when a hidden enemy lurks in ambush/close range (`x=0, 1`).
    """
    c = max(0.5, float(contrast))
    return np.array(
        [
            [1.0, 1.0 + 0.08 * c, 1.0 + 0.30 * c, 1.0 + 0.90 * c],  # careless/unarmed in empty zone
            [1.5, 1.5, 1.5, 1.5],  # neutral forward rifle W-key
            [1.0 + 1.00 * c, 1.0 + 0.50 * c, 1.0 + 0.10 * c, 1.0],  # active clearing near ambush
        ],
        dtype=np.float64,
    )


def build_utility_interaction_matrix(
    num_sectors: int = 12,
    *,
    sharpness_bins: float = 0.85,
    contrast: float = 10.0,
) -> NDArray[np.float64]:
    """Positive `(1 + J) x J` interaction table for grenade throws toward hidden enemies."""
    n = max(4, int(num_sectors))
    idx = np.arange(n, dtype=np.float64)
    diff = np.abs(idx[:, None] - idx[None, :])
    cyc = np.minimum(diff, float(n) - diff)
    sig = max(float(sharpness_bins), 0.25)
    g = np.ones((1 + n, n), dtype=np.float64)
    g[1:, :] = 1.0 + float(contrast) * np.exp(-0.5 * (cyc / sig) ** 2)
    return g


# Backwards-compatible alias
build_diagonal_interaction_matrix = build_world_aim_interaction_matrix
build_aim_innovation_interaction_matrix = build_world_aim_interaction_matrix
