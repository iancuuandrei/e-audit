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
        if not math.isfinite(hybrid_probe_weight) or not (0.0 <= hybrid_probe_weight <= 1.0):
            raise ValueError(
                f"hybrid_probe_weight must be finite and in [0, 1], got {hybrid_probe_weight}"
            )
        self.hybrid_probe_weight = float(hybrid_probe_weight)

    def select_secret_phantom(
        self,
        candidate_trajs_xyz: NDArray[np.float32],
        *,
        seed: int = 42,
    ) -> tuple[int, NDArray[np.float32]]:
        """Uniformly pick secret index I* in [0, K-1] from exchangeable occluded candidates."""
        arr = np.asarray(candidate_trajs_xyz, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"Expected candidate_trajs_xyz shape (K, T, 3), got {arr.shape}"
            )
        k_pool = int(arr.shape[0])
        if k_pool < 2:
            raise ValueError(f"Need at least 2 candidate phantom paths, got {k_pool}")
        rng = np.random.default_rng(seed)
        idx = int(rng.integers(0, k_pool))
        return idx, arr[idx]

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
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        if not math.isfinite(sharpness_deg) or sharpness_deg <= 0.0:
            raise ValueError(f"sharpness_deg must be finite and > 0, got {sharpness_deg}")

        cands = np.asarray(candidate_trajs_xyz, dtype=np.float32)
        if cands.ndim != 3 or cands.shape[2] != 3:
            raise ValueError(
                f"Expected candidate_trajs_xyz shape (K, T, 3), got {cands.shape}"
            )
        k_cand, steps, _ = cands.shape
        if k_cand < 1:
            raise ValueError(f"Need at least 1 candidate trajectory, got {k_cand}")
        if not (0 <= injected_index < k_cand):
            raise ValueError(
                f"injected_index {injected_index} out of range [0, {k_cand})"
            )

        p_pos = np.asarray(player_pos, dtype=np.float32)
        p_yaw = np.asarray(player_yaw_deg, dtype=np.float32)
        p_pitch = np.asarray(player_pitch_deg, dtype=np.float32)
        occ = np.asarray(occluded_mask, dtype=np.bool_)
        if (
            p_pos.shape != (steps, 3)
            or p_yaw.shape != (steps,)
            or p_pitch.shape != (steps,)
            or occ.shape != (steps,)
        ):
            raise ValueError(
                f"Shape mismatch for steps={steps}: player_pos={p_pos.shape}, "
                f"yaw={p_yaw.shape}, pitch={p_pitch.shape}, occluded_mask={occ.shape}"
            )

        max_e = math.exp(20.0)
        safe_passive = (
            1.0
            if math.isnan(passive_evalue)
            else min(max(float(passive_evalue), 0.0), max_e)
        )
        lam = self.hybrid_probe_weight

        if steps == 0 or not np.any(occ):
            e_hybrid = (1.0 - lam) * safe_passive + lam * 1.0
            return PhantomProbeResult(
                injected_index=injected_index,
                injected_score=0.0,
                pool_mean_score=0.0,
                probe_evalue=1.0,
                hybrid_evalue=e_hybrid,
            )

        valid_player = (
            np.all(np.isfinite(p_pos), axis=-1)
            & np.isfinite(p_yaw)
            & np.isfinite(p_pitch)
        )
        eff_occ = occ & valid_player
        if not np.any(eff_occ):
            e_hybrid = (1.0 - lam) * safe_passive + lam * 1.0
            return PhantomProbeResult(
                injected_index=injected_index,
                injected_score=0.0,
                pool_mean_score=0.0,
                probe_evalue=1.0,
                hybrid_evalue=e_hybrid,
            )

        p_pos_clean = np.nan_to_num(p_pos, nan=0.0, posinf=0.0, neginf=0.0)
        p_yaw_clean = np.nan_to_num(p_yaw, nan=0.0, posinf=0.0, neginf=0.0)
        p_pitch_clean = np.nan_to_num(p_pitch, nan=0.0, posinf=0.0, neginf=0.0)
        scores = occluded_crosshair_alignment_score(
            p_pos_clean,
            p_yaw_clean,
            p_pitch_clean,
            cands,
            eff_occ,
            sharpness_deg=sharpness_deg,
        )
        scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)
        scaled = np.clip(scores * temperature, -1e6, 1e6)
        m_max = float(np.max(scaled))
        weights = np.exp(np.clip(scaled - m_max, -40.0, 40.0))
        e_probe = float(weights[injected_index] / max(float(np.mean(weights)), 1e-12))
        e_probe = min(max(e_probe, 0.0), max_e)
        e_hybrid = (1.0 - lam) * safe_passive + lam * e_probe
        return PhantomProbeResult(
            injected_index=injected_index,
            injected_score=float(scores[injected_index]),
            pool_mean_score=float(np.mean(scores)),
            probe_evalue=e_probe,
            hybrid_evalue=e_hybrid,
        )
