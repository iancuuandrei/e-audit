"""Typed configurations and server-native scaling presets for E-AUDIT."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EAuditConfig:
    """Configuration for Server-Native Counterfactual Epistemic Auditing."""

    # Temporal rate (8 Hz belief steps = 8 ticks @ 64 Hz)
    tick_rate: int = 64
    step_hz: int = 8

    # Physical Sensor Envelope defaults (CS2 Hammer units; 1 unit = 0.0254 m)
    smoke_radius_units: float = 144.0
    footstep_speed_threshold: float = 135.0
    footstep_max_range_units: float = 1100.0
    gunshot_max_range_units: float = 3500.0
    reload_max_range_units: float = 950.0
    los_killing_potential: float = 6.0     # Feynman-Kac negative-evidence penalty inside clear LoS
    acoustic_sigma_units: float = 220.0    # Spatial spread of audible sound likelihood

    # NavMesh Twisted Reflected Schrodinger Bridge
    num_counterfactuals: int = 64
    stay_prob_still: float = 0.88
    stay_prob_walk: float = 0.45
    stay_prob_run: float = 0.15
    max_enemies: int = 5

    # Lean server-native neural occluded-action scorer (zero pixels at runtime!)
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    dropout: float = 0.0
    player_feat_dim: int = 14
    rel_enemy_feat_dim: int = 10

    # Anytime-valid E-CRT & Sparse-Toggle auditing thresholds
    alpha_fpr: float = 1e-4
    null_deflation_delta: float = 0.0
    h_eff_round: float = 2.0
    pre_peek_window_steps: int = 12        # 1.5s pre-peek window before first LoS


MODEL_PRESETS: dict[str, EAuditConfig] = {
    "tiny": EAuditConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        num_counterfactuals=16,
    ),
    "fast_1m": EAuditConfig(
        d_model=192,
        n_heads=6,
        n_layers=4,
        num_counterfactuals=64,
    ),
    "pro_4m": EAuditConfig(
        d_model=320,
        n_heads=8,
        n_layers=6,
        num_counterfactuals=64,
    ),
}
