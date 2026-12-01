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

    def _sanitize_xyz_rows(self, arr: NDArray[np.float32] | None) -> NDArray[np.float32]:
        """Coerce optional smoke/HE/sound array to contiguous finite (N, 3) float32."""
        if arr is None:
            return np.zeros((0, 3), dtype=np.float32)
        a = np.asarray(arr, dtype=np.float32)
        if a.size == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if a.ndim == 1 and a.shape[0] == 3:
            a = a.reshape(1, 3)
        elif a.ndim != 2 or a.shape[1] != 3:
            return np.zeros((0, 3), dtype=np.float32)
        finite = np.all(np.isfinite(a), axis=-1)
        if not np.any(finite):
            return np.zeros((0, 3), dtype=np.float32)
        return np.ascontiguousarray(a[finite], dtype=np.float32)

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
        p1_arr = np.asarray(p1, dtype=np.float32)
        v = int(p1_arr.shape[0]) if p1_arr.ndim >= 1 else 0
        if v == 0:
            return np.zeros(0, dtype=np.bool_)
        smoke_r = float(self.cfg.smoke_radius_units)
        if not math.isfinite(smoke_r) or smoke_r <= 0.0:
            return np.zeros(v, dtype=np.bool_)
        p0_arr = np.asarray(p0, dtype=np.float32)
        if p0_arr.shape[0] < 3 or not np.all(np.isfinite(p0_arr[:3])):
            return np.zeros(v, dtype=np.bool_)
        sc_clean = self._sanitize_xyz_rows(smoke_centers)
        if sc_clean.shape[0] == 0:
            return np.zeros(v, dtype=np.bool_)

        d = p1_arr - p0_arr[None, :3]  # (V, 3)
        seg_len_sq = np.maximum(np.sum(d * d, axis=-1), 1e-6)  # (V,)
        r_sq = smoke_r * smoke_r
        blocked = np.zeros(v, dtype=np.bool_)
        for sc in sc_clean:
            # Closest point parameter t in [0, 1] from sc to segment p0->p1
            t = np.clip(
                np.sum((sc[None, :] - p0_arr[None, :3]) * d, axis=-1) / seg_len_sq,
                0.0,
                1.0,
            )
            closest = p0_arr[None, :3] + t[:, None] * d
            dist_sq = np.sum((closest - sc[None, :]) ** 2, axis=-1)
            blocked |= np.isfinite(dist_sq) & (dist_sq <= r_sq)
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
        nodes = np.asarray(node_coords, dtype=np.float32)
        v = int(nodes.shape[0]) if nodes.ndim >= 1 else 0
        if v == 0:
            return np.zeros(0, dtype=np.bool_)
        obs = np.asarray(observer_pos, dtype=np.float32)
        if (
            obs.shape[0] < 2
            or not np.all(np.isfinite(obs[:2]))
            or not math.isfinite(observer_yaw_deg)
            or not math.isfinite(half_fov_deg)
            or half_fov_deg <= 0.0
        ):
            return np.zeros(v, dtype=np.bool_)
        dx = nodes[:, 0] - float(obs[0])
        dy = nodes[:, 1] - float(obs[1])
        dist = np.hypot(dx, dy)
        finite_d = np.isfinite(dist)
        if half_fov_deg >= 180.0:
            return np.asarray(finite_d & (dist > 16.0), dtype=np.bool_)
        yaw_rad = math.radians(observer_yaw_deg)
        fwd_x, fwd_y = math.cos(yaw_rad), math.sin(yaw_rad)
        cos_ang = (dx * fwd_x + dy * fwd_y) / np.maximum(dist, 1e-6)
        return np.asarray(
            finite_d & (dist > 16.0) & (cos_ang >= math.cos(math.radians(half_fov_deg))),
            dtype=np.bool_,
        )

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
        d_arr = np.asarray(distances, dtype=np.float64)
        if d_arr.size == 0:
            return np.zeros(d_arr.shape, dtype=np.float64)
        d_clean = np.where(np.isfinite(d_arr), np.maximum(d_arr, 0.0), 1e9)
        base_range = self.sound_half_range(sound_kind)
        comp = max(0, int(competing_gunshots))
        fl = (
            float(flash_duration)
            if math.isfinite(flash_duration) and flash_duration > 0.0
            else 0.0
        )

        eff_range = max(120.0, base_range - self.masking_penalty_per_shot * comp)
        if fl > 0.25:
            eff_range *= 1.0 - self.flash_deafen_scale * min(1.0, fl / 2.0)
        # Smooth logistic rolloff calibrated to CS2 Steam Audio attenuation
        z = (eff_range - d_clean) / max(eff_range * 0.18, 40.0)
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
        nodes = np.asarray(node_coords, dtype=np.float32)
        v = int(nodes.shape[0]) if nodes.ndim >= 1 else 0
        potential = np.zeros(v, dtype=np.float64)
        k_team = int(teammate_positions.shape[0]) if teammate_positions.ndim >= 1 else 0
        if v == 0 or k_team == 0:
            return potential

        # 1. Negative visual LoS evidence across the union of all alive, un-flashed teammates
        team_clear = np.zeros(v, dtype=np.bool_)
        for k in range(k_team):
            fl_k = float(teammate_flash[k])
            if not bool(teammate_alive[k]) or (math.isfinite(fl_k) and fl_k > 0.5):
                continue
            in_fov = self.in_fov_cone(
                teammate_positions[k], float(teammate_yaws_deg[k]), nodes
            )
            not_smoked = ~self.smoke_blocks_segment(
                teammate_positions[k], nodes, smoke_centers
            )
            clear_k = in_fov & not_smoked
            if los_clear_matrix is not None and k < los_clear_matrix.shape[0]:
                clear_k &= np.asarray(los_clear_matrix[k], dtype=np.bool_)
            team_clear |= clear_k

        los_pot = (
            float(self.cfg.los_killing_potential)
            if math.isfinite(self.cfg.los_killing_potential)
            else 0.0
        )
        potential[team_clear] += los_pot

        # 2. Acoustic positive-evidence attraction for any sound heard by >= 1 alive teammate
        sigma = float(self.cfg.acoustic_sigma_units)
        if (
            math.isfinite(sigma)
            and sigma > 0.0
            and audible_sound_positions is not None
            and audible_sound_positions.shape[0] > 0
        ):
            n_sounds = int(audible_sound_positions.shape[0])
            kinds_in = audible_sound_kinds or []
            kinds = [kinds_in[i] if i < len(kinds_in) else "footstep" for i in range(n_sounds)]
            sig2 = sigma * sigma
            alive_mask = np.asarray(teammate_alive, dtype=np.bool_)
            alive_pos = np.asarray(teammate_positions[alive_mask], dtype=np.float32)
            if alive_pos.shape[0] > 0:
                alive_finite = np.all(np.isfinite(alive_pos), axis=-1)
                alive_pos = alive_pos[alive_finite]
            for s_pos_raw, kind in zip(audible_sound_positions, kinds, strict=False):
                if alive_pos.shape[0] == 0:
                    break
                s_pos = np.asarray(s_pos_raw, dtype=np.float32)
                if s_pos.shape[0] < 3 or not np.all(np.isfinite(s_pos[:3])):
                    continue
                d_team = np.linalg.norm(alive_pos - s_pos[None, :3], axis=-1).astype(np.float32)
                p_heard = float(np.max(self.acoustic_audibility_prob(d_team, kind)))
                if p_heard < 0.05:
                    continue
                d2_nodes = np.sum((nodes - s_pos[None, :3]) ** 2, axis=-1)
                # Negative potential = positive log-likelihood peak around the audible emitter
                log_lik = -0.5 * d2_nodes / sig2
                attract = np.where(np.isfinite(log_lik), np.clip(log_lik + 3.0, 0.0, 4.0), 0.0)
                potential -= p_heard * attract

        return np.asarray(
            np.nan_to_num(potential, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float64
        )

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
        steps = int(team_positions.shape[0]) if team_positions.ndim >= 1 else 0
        v = int(node_coords.shape[0]) if node_coords.ndim >= 1 else 0
        k_team = int(team_positions.shape[1]) if team_positions.ndim >= 2 else 0
        if steps == 0 or v == 0 or k_team == 0:
            return np.zeros((steps, v), dtype=np.float64)

        pvs_bits_checked: NDArray[np.uint64] | None = None
        if pvs_any_bits is not None:
            pvs_arr = np.ascontiguousarray(pvs_any_bits, dtype=np.uint64)
            min_words = (v + 63) // 64
            if pvs_arr.ndim != 2 or pvs_arr.shape[0] != v or pvs_arr.shape[1] < min_words:
                raise ValueError(
                    f"pvs_any_bits shape {pvs_arr.shape} incompatible with V={v} "
                    f"(expected ({v}, >={min_words}))."
                )
            pvs_bits_checked = pvs_arr

        pvs_frac_checked: NDArray[np.uint8] | None = None
        if pvs_frac_u8 is not None:
            pf_arr = np.ascontiguousarray(pvs_frac_u8, dtype=np.uint8)
            if pf_arr.shape != (v, v):
                raise ValueError(f"pvs_frac_u8 shape {pf_arr.shape} does not match ({v}, {v}).")
            pvs_frac_checked = pf_arr

        smoke_r = float(self.cfg.smoke_radius_units)
        smoke_active = math.isfinite(smoke_r) and smoke_r > 0.0
        safe_smoke_r = smoke_r if smoke_active else 0.0

        sigma = float(self.cfg.acoustic_sigma_units)
        acoustic_active = math.isfinite(sigma) and sigma > 0.0
        safe_sigma = sigma if acoustic_active else 1.0

        safe_los_pot = (
            float(self.cfg.los_killing_potential)
            if math.isfinite(self.cfg.los_killing_potential)
            else 0.0
        )
        safe_hfov = (
            float(half_fov_deg) if math.isfinite(half_fov_deg) and half_fov_deg > 0.0 else 0.0
        )
        safe_vfov = (
            float(half_vfov_deg) if math.isfinite(half_vfov_deg) and half_vfov_deg > 0.0 else 37.0
        )

        smokes_norm: list[NDArray[np.float32]] = []
        smokes_src = smoke_centers_per_step if isinstance(smoke_centers_per_step, list) else []
        for t in range(steps):
            if smoke_active and t < len(smokes_src):
                smokes_norm.append(self._sanitize_xyz_rows(smokes_src[t]))
            else:
                smokes_norm.append(np.zeros((0, 3), dtype=np.float32))

        if los_clear_matrix is None and use_native:
            smoke_offsets = np.zeros(steps + 1, dtype=np.int32)
            smoke_chunks: list[NDArray[np.float32]] = []
            for t in range(steps):
                sc = smokes_norm[t]
                smoke_offsets[t + 1] = smoke_offsets[t] + sc.shape[0]
                if sc.shape[0] > 0:
                    smoke_chunks.append(sc)
            smoke_xyz = (
                np.concatenate(smoke_chunks, axis=0)
                if smoke_chunks
                else np.zeros((0, 3), dtype=np.float32)
            )

            sound_offsets = np.zeros(steps + 1, dtype=np.int32)
            sound_chunks: list[NDArray[np.float32]] = []
            range_chunks: list[float] = []
            if acoustic_active and step_sounds is not None:
                for t in range(steps):
                    if t < len(step_sounds) and step_sounds[t] is not None:
                        s_pos_raw, s_kinds_raw = step_sounds[t]
                        s_pos_arr = np.asarray(s_pos_raw, dtype=np.float32)
                        if s_pos_arr.ndim == 1 and s_pos_arr.shape[0] == 3:
                            s_pos_arr = s_pos_arr.reshape(1, 3)
                        if (
                            s_pos_arr.ndim == 2
                            and s_pos_arr.shape[1] == 3
                            and s_pos_arr.shape[0] > 0
                        ):
                            fin = np.all(np.isfinite(s_pos_arr), axis=-1)
                            valid_idx = np.flatnonzero(fin)
                            if valid_idx.size > 0:
                                s_clean = np.ascontiguousarray(
                                    s_pos_arr[valid_idx], dtype=np.float32
                                )
                                s_kinds_list = s_kinds_raw or []
                                sound_chunks.append(s_clean)
                                for idx in valid_idx.tolist():
                                    k_str = (
                                        s_kinds_list[idx]
                                        if idx < len(s_kinds_list)
                                        else "footstep"
                                    )
                                    range_chunks.append(self.sound_half_range(k_str))
                                sound_offsets[t + 1] = sound_offsets[t] + s_clean.shape[0]
                                continue
                    sound_offsets[t + 1] = sound_offsets[t]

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
                pvs_bits_checked is not None
                or team_pitches_deg is not None
                or team_duck is not None
                or he_centers_per_step is not None
            )
            if use_pvs_kernel:
                clean_nodes = np.nan_to_num(
                    np.asarray(node_coords, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6
                )
                clean_tpos = np.nan_to_num(
                    np.asarray(team_positions, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6
                )
                t_nodes = np.clip(nearest_nodes_batch(clean_tpos, clean_nodes), 0, v - 1).astype(
                    np.int32
                )
                s_nodes = (
                    np.clip(nearest_nodes_batch(sound_xyz, clean_nodes), 0, v - 1).astype(np.int32)
                    if sound_xyz.shape[0] > 0
                    else np.zeros((0,), dtype=np.int32)
                )
                pitches = (
                    np.nan_to_num(
                        np.asarray(team_pitches_deg, dtype=np.float32),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    if team_pitches_deg is not None
                    else np.zeros((steps, k_team), dtype=np.float32)
                )
                ducks = (
                    np.clip(
                        np.nan_to_num(
                            np.asarray(team_duck, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0
                        ),
                        0.0,
                        1.0,
                    )
                    if team_duck is not None
                    else np.zeros((steps, k_team), dtype=np.float32)
                )
                he_offsets = np.zeros(steps + 1, dtype=np.int32)
                he_chunks: list[NDArray[np.float32]] = []
                if he_centers_per_step is not None:
                    for t in range(steps):
                        hc = (
                            self._sanitize_xyz_rows(he_centers_per_step[t])
                            if t < len(he_centers_per_step)
                            else np.zeros((0, 3), dtype=np.float32)
                        )
                        he_offsets[t + 1] = he_offsets[t] + hc.shape[0]
                        if hc.shape[0] > 0:
                            he_chunks.append(hc)
                he_xyz = (
                    np.concatenate(he_chunks, axis=0)
                    if he_chunks
                    else np.zeros((0, 3), dtype=np.float32)
                )
                pvs_out = team_potentials_pvs_round_native(
                    clean_nodes,
                    t_nodes,
                    clean_tpos,
                    np.nan_to_num(np.asarray(team_yaws_deg, dtype=np.float32), nan=0.0),
                    pitches,
                    ducks,
                    team_alive,
                    np.nan_to_num(np.asarray(team_flash, dtype=np.float32), nan=0.0),
                    smoke_xyz,
                    smoke_offsets,
                    sound_xyz,
                    sound_ranges,
                    sound_offsets,
                    pvs_any_bits=pvs_bits_checked,
                    pvs_frac_u8=pvs_frac_checked,
                    he_xyz=he_xyz,
                    he_offsets=he_offsets,
                    sound_nodes=s_nodes,
                    smoke_radius=safe_smoke_r,
                    he_hole_radius=max(0.0, float(self.he_hole_radius_units)),
                    wall_audio_atten=max(1.0, float(self.wall_audio_atten)),
                    los_killing_potential=safe_los_pot,
                    acoustic_sigma=safe_sigma,
                    half_hfov_deg=safe_hfov,
                    half_vfov_deg=safe_vfov,
                    use_native=True,
                )
                if pvs_out is not None:
                    return np.asarray(
                        np.nan_to_num(pvs_out, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float64
                    )

            native_out = team_potentials_round_native(
                np.nan_to_num(np.asarray(node_coords, dtype=np.float32), nan=0.0),
                np.nan_to_num(np.asarray(team_positions, dtype=np.float32), nan=0.0),
                np.nan_to_num(np.asarray(team_yaws_deg, dtype=np.float32), nan=0.0),
                team_alive,
                np.nan_to_num(np.asarray(team_flash, dtype=np.float32), nan=0.0),
                smoke_xyz,
                smoke_offsets,
                sound_xyz,
                sound_ranges,
                sound_offsets,
                smoke_radius=safe_smoke_r,
                los_killing_potential=safe_los_pot,
                acoustic_sigma=safe_sigma,
                half_fov_deg=safe_hfov,
                use_native=True,
            )
            if native_out is not None:
                return np.asarray(
                    np.nan_to_num(native_out, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float64
                )

        # Pure-NumPy fallback (honors pvs_any_bits even for V not a multiple of 64!)
        pot = np.zeros((steps, v), dtype=np.float64)
        t_nodes_fb: NDArray[np.int32] | None = None
        if pvs_bits_checked is not None:
            clean_nodes = np.nan_to_num(np.asarray(node_coords, dtype=np.float32), nan=0.0)
            clean_tpos = np.nan_to_num(np.asarray(team_positions, dtype=np.float32), nan=0.0)
            t_nodes_fb = np.clip(nearest_nodes_batch(clean_tpos, clean_nodes), 0, v - 1).astype(
                np.int32
            )
            node_words = np.arange(v, dtype=np.int64) >> 6
            node_shifts = (np.arange(v, dtype=np.int64) & 63).astype(np.uint64)

        for t in range(steps):
            s_pos_t = (
                step_sounds[t][0]
                if (step_sounds is not None and t < len(step_sounds) and step_sounds[t] is not None)
                else None
            )
            s_kinds_t = (
                step_sounds[t][1]
                if (step_sounds is not None and t < len(step_sounds) and step_sounds[t] is not None)
                else None
            )
            los_t = los_clear_matrix[t] if los_clear_matrix is not None else None
            if pvs_bits_checked is not None and t_nodes_fb is not None:
                pvs_los = np.zeros((k_team, v), dtype=np.bool_)
                for k in range(k_team):
                    u = int(t_nodes_fb[t, k])
                    bits_u = pvs_bits_checked[u, node_words]
                    pvs_los[k] = ((bits_u >> node_shifts) & np.uint64(1)) != 0
                los_t = pvs_los if los_t is None else (np.asarray(los_t, dtype=np.bool_) & pvs_los)

            pot[t] = self.team_feynman_kac_potential(
                node_coords,
                team_positions[t],
                team_yaws_deg[t],
                team_alive[t],
                team_flash[t],
                smokes_norm[t],
                los_clear_matrix=los_t,
                audible_sound_positions=s_pos_t,
                audible_sound_kinds=s_kinds_t,
            )
        return pot
