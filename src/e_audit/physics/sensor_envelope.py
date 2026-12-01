"""Offline-calibrated Physical Sensor Envelope: Acoustic Audibility & Smoke/LOS Ray-Carving.

Calibrated ONCE offline against CounterStrike-0.1K's lossless Steam Audio FLAC + masks/depth,
then executed purely on server-side tick telemetry (zero rendered pixels or audio at runtime!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from e_audit.config import EAuditConfig


@dataclass
class PhysicalSensorEnvelope:
    """Fast server-native physical observation likelihood P(O_t^team | node x)."""

    cfg: EAuditConfig
    # Acoustic audibility logistic parameters (calibratable offline from 0.1K lossless FLAC)
    footstep_half_range: float = 950.0
    gunshot_half_range: float = 3200.0
    reload_half_range: float = 820.0
    masking_penalty_per_shot: float = 220.0
    flash_deafen_scale: float = 0.65

    def smoke_blocks_segment(
        self,
        p0: NDArray[np.float32],
        p1: NDArray[np.float32],
        smoke_centers: NDArray[np.float32],
    ) -> NDArray[np.bool_]:
        """Exact ray-sphere intersection checking if any active smoke cloud blocks segment p0->p1.

        Args:
            p0: (3,) observer eye position in Hammer units.
            p1: (V, 3) candidate NavMesh node positions.
            smoke_centers: (S, 3) active smoke detonation centers (empty if S == 0).
        Returns:
            blocked: (V,) boolean mask True where segment crosses a smoke sphere.
        """
        v = p1.shape[0]
        if smoke_centers.shape[0] == 0:
            return np.zeros(v, dtype=np.bool_)

        d = p1 - p0[None, :]  # (V, 3)
        seg_len_sq = np.maximum(np.sum(d * d, axis=-1), 1e-6)  # (V,)
        r_sq = self.cfg.smoke_radius_units**2
        blocked = np.zeros(v, dtype=np.bool_)
        for sc in smoke_centers:
            # Closest point parameter t in [0, 1] from sc to segment p0->p1
            t = np.clip(np.sum((sc[None, :] - p0[None, :]) * d, axis=-1) / seg_len_sq, 0.0, 1.0)
            closest = p0[None, :] + t[:, None] * d
            dist_sq = np.sum((closest - sc[None, :]) ** 2, axis=-1)
            blocked |= dist_sq <= r_sq
        return blocked

    def in_fov_cone(
        self,
        observer_pos: NDArray[np.float32],
        observer_yaw_deg: float,
        node_coords: NDArray[np.float32],
        *,
        half_fov_deg: float = 53.13,
    ) -> NDArray[np.bool_]:
        """Fast horizontal camera frustum check matching CS2 default 106.26 deg horizontal FOV."""
        yaw_rad = math.radians(observer_yaw_deg)
        fwd_x, fwd_y = math.cos(yaw_rad), math.sin(yaw_rad)
        dx = node_coords[:, 0] - float(observer_pos[0])
        dy = node_coords[:, 1] - float(observer_pos[1])
        dist = np.hypot(dx, dy)
        cos_ang = (dx * fwd_x + dy * fwd_y) / np.maximum(dist, 1e-6)
        return np.asarray((dist > 16.0) & (cos_ang >= math.cos(math.radians(half_fov_deg))))

    def acoustic_audibility_prob(
        self,
        distances: NDArray[np.float32],
        sound_kind: str,
        *,
        competing_gunshots: int = 0,
        flash_duration: float = 0.0,
    ) -> NDArray[np.float64]:
        """Probability that a sound cue at `distances` is audibly localizable above masking."""
        base_range = {
            "footstep": self.footstep_half_range,
            "gunshot": self.gunshot_half_range,
            "reload": self.reload_half_range,
            "bomb": self.reload_half_range,
        }.get(sound_kind, self.footstep_half_range)

        eff_range = max(120.0, base_range - self.masking_penalty_per_shot * competing_gunshots)
        if flash_duration > 0.25:
            eff_range *= 1.0 - self.flash_deafen_scale * min(1.0, flash_duration / 2.0)
        # Smooth logistic rolloff calibrated to CS2 Steam Audio attenuation
        z = (eff_range - distances.astype(np.float64)) / max(eff_range * 0.18, 40.0)
        return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), dtype=np.float64)

    def team_feynman_kac_potential(
        self,
        node_coords: NDArray[np.float32],
        teammate_positions: NDArray[np.float32],
        teammate_yaws_deg: NDArray[np.float32],
        teammate_alive: NDArray[np.bool_],
        teammate_flash: NDArray[np.float32],
        smoke_centers: NDArray[np.float32],
        *,
        los_clear_matrix: NDArray[np.bool_] | None = None,
        audible_sound_positions: NDArray[np.float32] | None = None,
        audible_sound_kinds: list[str] | None = None,
    ) -> NDArray[np.float64]:
        """Compute total Feynman-Kac potential V_t(x; O_t^team) over all V NavMesh nodes.

        Positive V_t(x) KILLS probability mass (negative visual LoS evidence: empty hallway!);
        Negative V_t(x) CONCENTRATES probability mass (audible footsteps/shots/reloads!).
        Smoked or flashed sightlines apply strictly ZERO killing penalty!
        """
        v = node_coords.shape[0]
        potential = np.zeros(v, dtype=np.float64)

        # 1. Negative visual LoS evidence across the union of all alive, un-flashed teammates
        team_clear = np.zeros(v, dtype=np.bool_)
        for k in range(teammate_positions.shape[0]):
            if not bool(teammate_alive[k]) or float(teammate_flash[k]) > 0.5:
                continue
            in_fov = self.in_fov_cone(
                teammate_positions[k], float(teammate_yaws_deg[k]), node_coords
            )
            not_smoked = ~self.smoke_blocks_segment(
                teammate_positions[k], node_coords, smoke_centers
            )
            clear_k = in_fov & not_smoked
            if los_clear_matrix is not None:
                clear_k &= los_clear_matrix[k]
            team_clear |= clear_k

        potential[team_clear] += self.cfg.los_killing_potential

        # 2. Acoustic positive-evidence attraction for any sound heard by >= 1 alive teammate
        if audible_sound_positions is not None and audible_sound_positions.shape[0] > 0:
            kinds = audible_sound_kinds or ["footstep"] * audible_sound_positions.shape[0]
            sig2 = float(self.cfg.acoustic_sigma_units**2)
            alive_pos = teammate_positions[teammate_alive]
            for s_pos, kind in zip(audible_sound_positions, kinds, strict=False):
                if alive_pos.shape[0] == 0:
                    continue
                d_team = np.linalg.norm(alive_pos - s_pos[None, :], axis=-1).astype(np.float32)
                p_heard = float(np.max(self.acoustic_audibility_prob(d_team, kind)))
                if p_heard < 0.05:
                    continue
                d2_nodes = np.sum((node_coords - s_pos[None, :]) ** 2, axis=-1)
                # Negative potential = positive log-likelihood peak around the audible emitter
                log_lik = -0.5 * d2_nodes / sig2
                potential -= p_heard * np.clip(log_lik + 3.0, 0.0, 4.0)

        return potential
