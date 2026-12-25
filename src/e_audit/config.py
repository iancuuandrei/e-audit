"""Validated experiment & model configurations for Server-Native Path A E-AUDIT."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class EAuditConfig:
    """Validated configuration for Path A Server-Native E-AUDIT (every field is actively wired)."""

    # Temporal contract (64 Hz CS2 server ticks -> 4 Hz macro default; 8 Hz ablation)
    tick_rate: int = 64
    step_hz: int = 4
    seed: int = 42

    # Physical sensor & geometry constants (CS2 Hammer units; 1 HU = 0.0254 m)
    eye_height_standing: float = 63.97
    smoke_radius_units: float = 144.0
    smoke_max_duration_ticks: int = 1600  # Real CS2 smokes last ~1412 ticks (22.06s)
    he_hole_radius_units: float = 120.0
    he_hole_duration_sec: float = 2.5
    max_run_speed_units: float = 250.0
    los_killing_potential: float = 6.0
    acoustic_sigma_units: float = 220.0
    surface_snap_radius_units: float = 24.0

    # Sparse kinematic graph & FFBS reference
    num_counterfactuals: int = 64
    stay_prob: float = 0.35
    step_scale_units: float = 180.0
    max_reachable_hops: int = 3

    # Map-Equivariant EnemyWorldNet & CleanActionNuisanceNet
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    gnn_layers: int = 3
    dropout: float = 0.1
    num_tactical_plans: int = 4
    num_roles: int = 5
    num_action_bins: int = 12
    num_rotation_bins: int = 8
    num_clearing_threat_bins: int = 4

    # Optional controlled Server-Native JEPA + SIGReg auxiliary ablation (0.0 = disabled)
    jepa_aux_weight: float = 0.0
    sigreg_weight: float = 0.0
    sigreg_num_slices: int = 256

    # Statistical decision-level Copula E-Value & fixed-budget aggregation settings
    # Note: honest calibration level depends on clean calibration sample size N (e.g. 0.05 on 1K)
    # Eval-only stats fields are excluded from `model_config_dict()` so changing budgets/alphas
    # NEVER forces retraining an already trained checkpoint!
    alpha_fpr: float = 0.05
    sinkhorn_iters: int = 40
    sinkhorn_tol: float = 1e-7
    default_bet_lambda: float = 0.5
    aim_decision_budget: int = 240
    readiness_decision_budget: int = 64
    rotation_decision_budget: int = 240
    clearing_decision_budget: int = 160
    utility_decision_budget: int = 48
    channel_aim_weight: float = 0.40
    channel_readiness_weight: float = 0.10
    channel_rotation_weight: float = 0.25
    channel_clearing_weight: float = 0.15
    channel_utility_weight: float = 0.10
    null_deflation_delta: float = 0.0

    # Dataset & leakage hygiene
    held_out_map: str = "de_nuke"
    quarantined_series_ids: tuple[str, ...] = ("2399376",)

    def __post_init__(self) -> None:
        if self.tick_rate <= 0:
            raise ValueError(f"tick_rate must be > 0, got {self.tick_rate}")
        if self.step_hz <= 0 or self.step_hz > self.tick_rate:
            raise ValueError(f"step_hz must be in [1, {self.tick_rate}], got {self.step_hz}")
        if self.smoke_max_duration_ticks < 1450:
            raise ValueError(
                f"smoke_max_duration_ticks must be >= 1450 (CS2 smokes last ~1412 ticks), "
                f"got {self.smoke_max_duration_ticks}"
            )
        if not (0.0 <= self.stay_prob <= 1.0):
            raise ValueError(f"stay_prob must be in [0, 1], got {self.stay_prob}")
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be > 0 and divisible by n_heads ({self.n_heads})"
            )
        if not (1 <= self.num_roles <= 5):
            raise ValueError(f"num_roles must be in [1, 5], got {self.num_roles}")
        if self.num_action_bins < 4:
            raise ValueError(f"num_action_bins must be >= 4, got {self.num_action_bins}")
        if self.num_rotation_bins < 4:
            raise ValueError(f"num_rotation_bins must be >= 4, got {self.num_rotation_bins}")
        if self.num_clearing_threat_bins != 4:
            raise ValueError(
                f"num_clearing_threat_bins must be 4, got {self.num_clearing_threat_bins}"
            )
        if not (0.0 < self.alpha_fpr < 1.0) or not math.isfinite(self.alpha_fpr):
            raise ValueError(f"alpha_fpr must be finite in (0, 1), got {self.alpha_fpr}")
        if not (0.0 <= self.default_bet_lambda <= 1.0):
            raise ValueError(f"default_bet_lambda must be in [0, 1], got {self.default_bet_lambda}")
        if (
            self.aim_decision_budget < 1
            or self.readiness_decision_budget < 1
            or self.rotation_decision_budget < 1
            or self.clearing_decision_budget < 1
            or self.utility_decision_budget < 1
        ):
            raise ValueError("Decision budgets must be >= 1")
        ch_w = (
            self.channel_aim_weight,
            self.channel_readiness_weight,
            self.channel_rotation_weight,
            self.channel_clearing_weight,
            self.channel_utility_weight,
        )
        if any((not math.isfinite(w)) or w < 0.0 for w in ch_w) or sum(ch_w) <= 0.0:
            raise ValueError(f"Channel weights must be finite, >= 0, and sum > 0, got {ch_w}")
        if self.jepa_aux_weight < 0.0 or self.sigreg_weight < 0.0:
            raise ValueError("jepa_aux_weight and sigreg_weight must be >= 0")

    @property
    def channel_weights_tuple(self) -> tuple[float, float, float, float, float]:
        """Normalized 5-channel weights `(aim, readiness, rotation, clearing, utility)`."""
        raw = (
            float(self.channel_aim_weight),
            float(self.channel_readiness_weight),
            float(self.channel_rotation_weight),
            float(self.channel_clearing_weight),
            float(self.channel_utility_weight),
        )
        s = sum(raw)
        return (raw[0] / s, raw[1] / s, raw[2] / s, raw[3] / s, raw[4] / s)

    @property
    def max_reachable_step_dist(self) -> float:
        """Timestep-scaled maximum geodesic reachability budget (scales with `step_hz`!)."""
        return max(48.0, (float(self.max_run_speed_units) / float(self.step_hz)) * 1.55)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def model_config_dict(self) -> dict[str, Any]:
        """Config subset that defines trained model compatibility (excludes eval-only knobs)."""
        eval_only = {
            "alpha_fpr",
            "sinkhorn_iters",
            "sinkhorn_tol",
            "default_bet_lambda",
            "aim_decision_budget",
            "readiness_decision_budget",
            "rotation_decision_budget",
            "clearing_decision_budget",
            "utility_decision_budget",
            "channel_aim_weight",
            "channel_readiness_weight",
            "channel_rotation_weight",
            "channel_clearing_weight",
            "channel_utility_weight",
            "null_deflation_delta",
            "num_counterfactuals",
        }
        return {k: v for k, v in dataclasses.asdict(self).items() if k not in eval_only}

    @classmethod
    def from_yaml(cls, path: str | Path) -> EAuditConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
        preset_name = raw.get("preset")
        base = MODEL_PRESETS[str(preset_name)] if preset_name is not None else cls()
        overrides = raw.get("overrides", raw)
        if not isinstance(overrides, dict):
            raise ValueError(f"Expected 'overrides' mapping in {path}")
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        unknown = set(overrides) - valid_fields - {"preset", "experiment", "overrides"}
        if unknown:
            raise ValueError(f"Unknown EAuditConfig keys in {path}: {sorted(unknown)}")
        clean: dict[str, Any] = {}
        if "seed" in raw and "seed" not in overrides:
            clean["seed"] = int(raw["seed"])
        for k, v in overrides.items():
            if k in valid_fields:
                if k == "quarantined_series_ids" and isinstance(v, list):
                    clean[k] = tuple(str(x) for x in v)
                else:
                    clean[k] = v
        return dataclasses.replace(base, **clean)


MODEL_PRESETS: dict[str, EAuditConfig] = {
    "tiny": EAuditConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        gnn_layers=2,
        num_tactical_plans=2,
        num_roles=5,  # Keep all 5 roles so tiny NEVER truncates enemies in CRF NLL!
        num_counterfactuals=16,
    ),
    "fast_3m": EAuditConfig(
        d_model=128,
        n_heads=4,
        n_layers=3,
        gnn_layers=3,
        num_tactical_plans=4,
        num_roles=5,
        num_counterfactuals=64,
    ),
    "base_6m": EAuditConfig(
        d_model=192,
        n_heads=6,
        n_layers=4,
        gnn_layers=3,
        num_tactical_plans=4,
        num_roles=5,
        num_counterfactuals=64,
    ),
}
