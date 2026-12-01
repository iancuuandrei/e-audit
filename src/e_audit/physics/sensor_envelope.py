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
from e_audit.native.accel import (
    nearest_nodes_batch,
    team_potentials_pvs_round_native,
    team_potentials_round_native,
)


@dataclass
class PhysicalSensorEnvelope:
    """Fast server-native physical observation likelihood P(O_t^team | node x)."""

    cfg: EAuditConfig
    # Acoustic audibility logistic parameters calibrated to CS2 Steam Audio open-air ranges [HU]
    footstep_half_range: float = 950.0
    gunshot_half_range: float = 3600.0
    silenced_gunshot_half_range: float = 1200.0
    reload_half_range: float = 550.0
    bomb_half_range: float = 1050.0
    scope_half_range: float = 250.0
    wall_audio_atten: float = 1.6
    he_hole_radius_units: float = 120.0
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

    def sound_half_range(self, sound_kind: str) -> float:
        """Return calibrated acoustic half-range in Hammer units for a sound category."""
        return {
            "footstep": self.footstep_half_range,
            "gunshot": self.gunshot_half_range,
            "gunshot_silenced": self.silenced_gunshot_half_range,
            "reload": self.reload_half_range,
            "bomb": self.bomb_half_range,
            "scope": self.scope_half_range,
        }.get(sound_kind, self.footstep_half_range)

    def acoustic_audibility_prob(
        self,
        distances: NDArray[np.float32],
        sound_kind: str,
        *,
        competing_gunshots: int = 0,
        flash_duration: float = 0.0,
    ) -> NDArray[np.float64]:
        """Probability that a sound cue at `distances` is audibly localizable above masking."""
        base_range = self.sound_half_range(sound_kind)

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

    def team_potentials_round(
        self,
        node_coords: NDArray[np.float32],
        team_positions: NDArray[np.float32],
        team_yaws_deg: NDArray[np.float32],
        team_alive: NDArray[np.bool_],
        team_flash: NDArray[np.float32],
        smoke_centers_per_step: list[NDArray[np.float32]],
        *,
        step_sounds: list[tuple[NDArray[np.float32], list[str]]] | None = None,
        los_clear_matrix: NDArray[np.bool_] | None = None,
        pvs_any_bits: NDArray[np.uint64] | None = None,
        pvs_frac_u8: NDArray[np.uint8] | None = None,
        team_pitches_deg: NDArray[np.float32] | None = None,
        team_duck: NDArray[np.float32] | None = None,
        he_centers_per_step: list[NDArray[np.float32]] | None = None,
        half_fov_deg: float = 53.13,
        half_vfov_deg: float = 37.0,
        use_native: bool = True,
    ) -> NDArray[np.float64]:
        """Compute full-round (T, V) Team-Union Feynman-Kac potentials in ONE C++20 OpenMP pass.

        Automatically upgrades to the O(1) Dual-Bitset PVS + 3D eye-height + HE-carved smoke
        kernel whenever `pvs_any_bits`, `team_pitches_deg`, `team_duck`, or `he_centers_per_step`
        are supplied.
        """
        steps = team_positions.shape[0]
        if los_clear_matrix is None and use_native:
            smoke_offsets = np.zeros(steps + 1, dtype=np.int32)
            smoke_chunks: list[NDArray[np.float32]] = []
            for t in range(steps):
                sc = smoke_centers_per_step[t]
                smoke_offsets[t + 1] = smoke_offsets[t] + sc.shape[0]
                if sc.shape[0] > 0:
                    smoke_chunks.append(np.ascontiguousarray(sc, dtype=np.float32))
            smoke_xyz = (
                np.concatenate(smoke_chunks, axis=0)
                if smoke_chunks
                else np.zeros((0, 3), dtype=np.float32)
            )

            sound_offsets = np.zeros(steps + 1, dtype=np.int32)
            sound_chunks: list[NDArray[np.float32]] = []
            range_chunks: list[float] = []
            if step_sounds is not None:
                for t in range(steps):
                    s_pos, s_kinds = step_sounds[t]
                    sound_offsets[t + 1] = sound_offsets[t] + s_pos.shape[0]
                    if s_pos.shape[0] > 0:
                        sound_chunks.append(np.ascontiguousarray(s_pos, dtype=np.float32))
                        range_chunks.extend(self.sound_half_range(k) for k in s_kinds)
            else:
                sound_offsets[:] = 0

            sound_xyz = (
                np.concatenate(sound_chunks, axis=0)
                if sound_chunks
                else np.zeros((0, 3), dtype=np.float32)
            )
            sound_ranges = (
                np.asarray(range_chunks, dtype=np.float32)
                if range_chunks
                else np.zeros((0,), dtype=np.float32)
            )

            use_pvs_kernel = (
                pvs_any_bits is not None
                or team_pitches_deg is not None
                or team_duck is not None
                or he_centers_per_step is not None
            )
            if use_pvs_kernel:
                k_team = team_positions.shape[1]
                t_nodes = nearest_nodes_batch(team_positions, node_coords)
                s_nodes = (
                    nearest_nodes_batch(sound_xyz, node_coords)
                    if sound_xyz.shape[0] > 0
                    else np.zeros((0,), dtype=np.int32)
                )
                pitches = (
                    team_pitches_deg
                    if team_pitches_deg is not None
                    else np.zeros((steps, k_team), dtype=np.float32)
                )
                ducks = (
                    team_duck
                    if team_duck is not None
                    else np.zeros((steps, k_team), dtype=np.float32)
                )
                he_offsets = np.zeros(steps + 1, dtype=np.int32)
                he_chunks: list[NDArray[np.float32]] = []
                if he_centers_per_step is not None:
                    for t in range(steps):
                        hc = he_centers_per_step[t]
                        he_offsets[t + 1] = he_offsets[t] + hc.shape[0]
                        if hc.shape[0] > 0:
                            he_chunks.append(np.ascontiguousarray(hc, dtype=np.float32))
                he_xyz = (
                    np.concatenate(he_chunks, axis=0)
                    if he_chunks
                    else np.zeros((0, 3), dtype=np.float32)
                )
                pvs_out = team_potentials_pvs_round_native(
                    node_coords,
                    t_nodes,
                    team_positions,
                    team_yaws_deg,
                    pitches,
                    ducks,
                    team_alive,
                    team_flash,
                    smoke_xyz,
                    smoke_offsets,
                    sound_xyz,
                    sound_ranges,
                    sound_offsets,
                    pvs_any_bits=pvs_any_bits,
                    pvs_frac_u8=pvs_frac_u8,
                    he_xyz=he_xyz,
                    he_offsets=he_offsets,
                    sound_nodes=s_nodes,
                    smoke_radius=self.cfg.smoke_radius_units,
                    he_hole_radius=self.he_hole_radius_units,
                    wall_audio_atten=self.wall_audio_atten,
                    los_killing_potential=self.cfg.los_killing_potential,
                    acoustic_sigma=self.cfg.acoustic_sigma_units,
                    half_hfov_deg=half_fov_deg,
                    half_vfov_deg=half_vfov_deg,
                    use_native=True,
                )
                if pvs_out is not None:
                    return pvs_out

            native_out = team_potentials_round_native(
                node_coords,
                team_positions,
                team_yaws_deg,
                team_alive,
                team_flash,
                smoke_xyz,
                smoke_offsets,
                sound_xyz,
                sound_ranges,
                sound_offsets,
                smoke_radius=self.cfg.smoke_radius_units,
                los_killing_potential=self.cfg.los_killing_potential,
                acoustic_sigma=self.cfg.acoustic_sigma_units,
                half_fov_deg=half_fov_deg,
                use_native=True,
            )
            if native_out is not None:
                return native_out

        v = node_coords.shape[0]
        pot = np.zeros((steps, v), dtype=np.float64)
        for t in range(steps):
            s_pos_t = step_sounds[t][0] if step_sounds is not None else None
            s_kinds_t = step_sounds[t][1] if step_sounds is not None else None
            los_t = los_clear_matrix[t] if los_clear_matrix is not None else None
            pot[t] = self.team_feynman_kac_potential(
                node_coords,
                team_positions[t],
                team_yaws_deg[t],
                team_alive[t],
                team_flash[t],
                smoke_centers_per_step[t],
                los_clear_matrix=los_t,
                audible_sound_positions=s_pos_t,
                audible_sound_kinds=s_kinds_t,
            )
        return pot
