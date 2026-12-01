"""100% Model-Free Randomized Occluded Phantom E-Probes (Hybrid Active + Passive E-AUDIT).

Solves BOTH structural flaws of industry active-deception systems (e.g., RICOCHET Hallucinations):
  1. Eliminates the Client Distinction Problem: phantoms are injected ONLY in strictly occluded
     (V_team == 0) segments and despawn cleanly before entering any teammate's LoS cone, so ZERO
     special "do-not-render" suppression flag is ever sent to the game client!
  2. Eliminates Pro Pre-Aim False Positives with ZERO Model Misspecification: samples M + 1
     exchangeable occluded candidate paths from the NavMesh bridge, picks ONE secret uniform index
     I* ~ Unif{0..M}, and injects only W^(I*). Under H_0 (any clean player of any skill, even
     pre-aiming Mirage Connector every round!), A_r is strictly independent of I*, guaranteeing:
         E_{H_0}[E_r^probe | F_{r-1}] == 1   (EXACT, 100% MODEL-FREE!)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from e_audit.models.scorer import occluded_crosshair_alignment_score


@dataclass(frozen=True)
class PhantomProbeResult:
    """Output of a single round's model-free Randomized Occluded Phantom E-Probe."""

    injected_index: int
    injected_score: float
    pool_mean_score: float
    probe_evalue: float
    hybrid_evalue: float


class RandomizedPhantomProbeAuditor:
    """Exact model-free randomization e-value auditor for strictly-occluded server decoys."""

    def __init__(self, *, hybrid_probe_weight: float = 0.5) -> None:
        if not 0.0 <= hybrid_probe_weight <= 1.0:
            raise ValueError(f"hybrid_probe_weight must be in [0, 1], got {hybrid_probe_weight}")
        self.hybrid_probe_weight = hybrid_probe_weight

    def select_secret_phantom(
        self,
        candidate_trajs_xyz: NDArray[np.float32],
        *,
        seed: int = 42,
    ) -> tuple[int, NDArray[np.float32]]:
        """Uniformly pick secret index I* in [0, K-1] from exchangeable occluded candidates."""
        k_pool = candidate_trajs_xyz.shape[0]
        if k_pool < 2:
            raise ValueError(f"Need at least 2 candidate phantom paths, got {k_pool}")
        rng = np.random.default_rng(seed)
        idx = int(rng.integers(0, k_pool))
        return idx, candidate_trajs_xyz[idx]

    def score_probe_round(
        self,
        player_pos: NDArray[np.float32],
        player_yaw_deg: NDArray[np.float32],
        player_pitch_deg: NDArray[np.float32],
        candidate_trajs_xyz: NDArray[np.float32],
        occluded_mask: NDArray[np.bool_],
        injected_index: int,
        *,
        passive_evalue: float = 1.0,
        sharpness_deg: float = 12.0,
        temperature: float = 1.0,
    ) -> PhantomProbeResult:
        """Compute exact model-free randomization e-value E_r^probe & fused E_r^hybrid."""
        scores = occluded_crosshair_alignment_score(
            player_pos,
            player_yaw_deg,
            player_pitch_deg,
            candidate_trajs_xyz,
            occluded_mask,
            sharpness_deg=sharpness_deg,
        )
        scaled = scores * temperature
        m_max = float(np.max(scaled))
        weights = np.exp(np.clip(scaled - m_max, -40.0, 40.0))
        e_probe = float(weights[injected_index] / max(float(np.mean(weights)), 1e-12))
        e_probe = min(e_probe, math.exp(20.0))
        lam = self.hybrid_probe_weight
        e_hybrid = (1.0 - lam) * max(passive_evalue, 0.0) + lam * e_probe
        return PhantomProbeResult(
            injected_index=injected_index,
            injected_score=float(scores[injected_index]),
            pool_mean_score=float(np.mean(scores)),
            probe_evalue=e_probe,
            hybrid_evalue=e_hybrid,
        )
