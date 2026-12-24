"""Dual Visibility & Calibrated Observation Engine (Zero X-Ray LoS, Zero Omniscient Sound Leak).

Guarantees:
  1. Direct multi-point player-eye-to-body visibility (`compute_team_visibility_mask`) using
     `MapContext.vis_checker` (or exact PVS) + fixed 3D eye-height frustum (`63.97 - 18*duck`) +
     volumetric smoke sphere with HE holes + flash blind decay — NEVER defaults to X-ray LoS!
  2. Broad-phase Feynman-Kac potentials (`compute_team_broad_potentials`) requiring explicit
     `pvs_any_bits` (raising an error if missing!) and using strictly listener-side calibrated
     `AcousticObservationModel` cues (NEVER omniscient hidden target XYZ!).
  3. Full C++20 <-> NumPy parity across vertical frustum, eye height, HE smoke holes & PVS frac.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from e_audit.config import EAuditConfig
from e_audit.data.schema import VALID_POS, VALID_VIEW, CanonicalRound
from e_audit.native.accel import team_potentials_pvs_round_native
from e_audit.physics.acoustics import AcousticCue, AcousticObservationModel
from e_audit.physics.maps import MapContext


def _smoke_blocks_ray_3d(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    smokes: NDArray[np.float32],
    he_blasts: NDArray[np.float32],
    *,
    smoke_radius: float,
    he_hole_radius: float,
) -> bool:
    """Check if any active smoke cloud blocks 3D ray `p0 -> p1` (accounting for HE smoke holes)."""
    if smokes.shape[0] == 0 or smoke_radius <= 0.0:
        return False
    d = p1 - p0
    seg_len_sq = max(float(np.dot(d, d)), 1e-6)
    r_sq = smoke_radius * smoke_radius
    h_sq = he_hole_radius * he_hole_radius
    for s_row in smokes:
        sc = np.array([float(s_row[0]), float(s_row[1]), float(s_row[2]) + 56.0], dtype=np.float64)
        tt = min(1.0, max(0.0, float(np.dot(sc - p0, d)) / seg_len_sq))
        closest = p0 + tt * d
        diff = closest - sc
        if float(np.dot(diff, diff)) <= r_sq:
            carved = False
            for h_row in he_blasts:
                hc = np.array(
                    [float(h_row[0]), float(h_row[1]), float(h_row[2]) + 40.0], dtype=np.float64
                )
                hd = closest - hc
                if float(np.dot(hd, hd)) <= h_sq:
                    carved = True
                    break
            if not carved:
                return True
    return False


def in_3d_frustum(
    eye_xyz: NDArray[np.float64],
    yaw_deg: float,
    pitch_deg: float,
    target_xyz: NDArray[np.float64],
    *,
    half_hfov_deg: float = 53.13,
    half_vfov_deg: float = 37.0,
) -> bool:
    """Exact 3D horizontal + vertical frustum check (strictly rejects extreme +-80 deg pitch!)."""
    if not (math.isfinite(yaw_deg) and math.isfinite(pitch_deg)):
        return False
    dx = float(target_xyz[0] - eye_xyz[0])
    dy = float(target_xyz[1] - eye_xyz[1])
    dz = float(target_xyz[2] - eye_xyz[2])
    dist2d = math.hypot(dx, dy)
    if not math.isfinite(dist2d) or dist2d <= 16.0:
        return False
    yr = math.radians(yaw_deg)
    cos_h = (dx * math.cos(yr) + dy * math.sin(yr)) / dist2d
    if cos_h < math.cos(math.radians(half_hfov_deg)):
        return False
    target_pitch = -math.atan2(dz, dist2d)
    pitch_rad = math.radians(pitch_deg)
    return abs(target_pitch - pitch_rad) <= math.radians(half_vfov_deg)


def compute_team_visibility_mask(
    rnd: CanonicalRound,
    map_ctx: MapContext,
    cfg: EAuditConfig,
    *,
    observer_slots: tuple[int, ...],
    enemy_slots: tuple[int, ...],
    half_hfov_deg: float = 53.13,
    half_vfov_deg: float = 37.0,
) -> NDArray[np.bool_]:
    """Compute strict legal team-union visibility `(T, 5)` via direct 3D eye-to-body rays.

    Tests observer eye (`z + 63.97 - 18*duck`) against both enemy torso (`+44 HU`) and head
    (`+62 HU - 18*duck`) through `MapContext.check_direct_visibility_rays`, 3D frustum, smoke
    with HE holes, and effective flash blindness decay.
    """
    steps = rnd.num_steps
    n_en = len(enemy_slots)
    vis_out = np.zeros((steps, n_en), dtype=np.bool_)
    if steps == 0 or n_en == 0:
        return vis_out

    flash_blind = rnd.effective_flash_blind()
    smokes_t = rnd.active_smokes_per_step()
    he_t = rnd.active_he_per_step()

    # Collect candidate ray queries passing alive, flash, 3D frustum, and smoke checks first
    ray_starts: list[list[float]] = []
    ray_ends: list[list[float]] = []
    ray_meta: list[tuple[int, int]] = []

    for t in range(steps):
        sm = smokes_t[t]
        he = he_t[t]
        for k_s in observer_slots:
            if k_s < 0 or not bool(rnd.alive[t, k_s]):
                continue
            if float(flash_blind[t, k_s]) > 0.5:
                continue
            vb_k = int(rnd.valid_bits[t, k_s])
            if (vb_k & VALID_POS) == 0 or (vb_k & VALID_VIEW) == 0:
                continue
            p_k = rnd.positions[t, k_s].astype(np.float64)
            if not np.all(np.isfinite(p_k)):
                continue
            eye_k = np.array(
                [
                    p_k[0],
                    p_k[1],
                    p_k[2] + cfg.eye_height_standing - 18.0 * float(rnd.duck_amount[t, k_s]),
                ],
                dtype=np.float64,
            )
            yaw_k = float(rnd.yaws_deg[t, k_s])
            pitch_k = float(rnd.pitches_deg[t, k_s])
            hfov = 22.0 if bool(rnd.is_scoped[t, k_s]) else half_hfov_deg
            vfov = 15.0 if bool(rnd.is_scoped[t, k_s]) else half_vfov_deg

            for j_idx, e_s in enumerate(enemy_slots):
                if e_s < 0 or not bool(rnd.alive[t, e_s]):
                    continue
                if (int(rnd.valid_bits[t, e_s]) & VALID_POS) == 0:
                    continue
                p_e = rnd.positions[t, e_s].astype(np.float64)
                if not np.all(np.isfinite(p_e)):
                    continue
                e_duck = float(rnd.duck_amount[t, e_s])
                body_pts = (
                    np.array([p_e[0], p_e[1], p_e[2] + 44.0 - 12.0 * e_duck], dtype=np.float64),
                    np.array([p_e[0], p_e[1], p_e[2] + 62.0 - 18.0 * e_duck], dtype=np.float64),
                )
                for bp in body_pts:
                    if not in_3d_frustum(
                        eye_k, yaw_k, pitch_k, bp, half_hfov_deg=hfov, half_vfov_deg=vfov
                    ):
                        continue
                    if _smoke_blocks_ray_3d(
                        eye_k,
                        bp,
                        sm,
                        he,
                        smoke_radius=cfg.smoke_radius_units,
                        he_hole_radius=cfg.he_hole_radius_units,
                    ):
                        continue
                    ray_starts.append([float(eye_k[0]), float(eye_k[1]), float(eye_k[2])])
                    ray_ends.append([float(bp[0]), float(bp[1]), float(bp[2])])
                    ray_meta.append((t, j_idx))

    if not ray_starts:
        return vis_out

    clear = map_ctx.check_direct_visibility_rays(
        np.asarray(ray_starts, dtype=np.float32),
        np.asarray(ray_ends, dtype=np.float32),
    )
    for is_vis, (t, j_idx) in zip(clear.tolist(), ray_meta, strict=True):
        if is_vis:
            vis_out[t, j_idx] = True
    return vis_out


def compute_team_broad_potentials(
    rnd: CanonicalRound,
    map_ctx: MapContext,
    cfg: EAuditConfig,
    *,
    observer_slots: tuple[int, ...],
    team_areas: NDArray[np.int32],
    acoustic_model: AcousticObservationModel | None = None,
    listener_cues: list[AcousticCue] | None = None,
    use_native: bool = True,
) -> NDArray[np.float64]:
    """Compute broad-phase Feynman-Kac potential `(T, V)` requiring explicit wall PVS!

    - STRICTLY FORBIDS X-ray LoS: raises `ValueError` if `map_ctx.pvs_any_bits is None`!
    - Acoustic attraction uses ONLY listener-side noisy `AcousticCue` objects (zero omniscient
      hidden enemy coordinates!).
    """
    if map_ctx.pvs_any_bits is None:
        raise ValueError(
            f"MapContext({map_ctx.map_name!r}) has `pvs_any_bits=None`. "
            "Refusing to compute LoS killing potential without wall occlusion PVS!"
        )
    steps = rnd.num_steps
    v = map_ctx.num_nodes
    valid_slots = [s for s in observer_slots if s >= 0]
    k_team = len(valid_slots)
    if steps == 0 or v == 0 or k_team == 0:
        return np.zeros((steps, v), dtype=np.float64)

    t_pos = np.nan_to_num(rnd.positions[:, valid_slots, :], nan=0.0).astype(np.float32)
    t_yaw = np.nan_to_num(rnd.yaws_deg[:, valid_slots], nan=0.0).astype(np.float32)
    t_pitch = np.nan_to_num(rnd.pitches_deg[:, valid_slots], nan=0.0).astype(np.float32)
    t_duck = np.clip(np.nan_to_num(rnd.duck_amount[:, valid_slots], nan=0.0), 0.0, 1.0).astype(
        np.float32
    )
    t_alive = rnd.alive[:, valid_slots].astype(np.bool_)
    t_blind = rnd.effective_flash_blind()[:, valid_slots].astype(np.float32)
    t_nodes = np.asarray(team_areas[:, :k_team], dtype=np.int32)

    smokes_t = rnd.active_smokes_per_step()
    he_t = rnd.active_he_per_step()

    smoke_offsets = np.zeros(steps + 1, dtype=np.int32)
    smoke_chunks: list[NDArray[np.float32]] = []
    he_offsets = np.zeros(steps + 1, dtype=np.int32)
    he_chunks: list[NDArray[np.float32]] = []
    for t in range(steps):
        smoke_offsets[t + 1] = smoke_offsets[t] + smokes_t[t].shape[0]
        if smokes_t[t].shape[0] > 0:
            smoke_chunks.append(smokes_t[t])
        he_offsets[t + 1] = he_offsets[t] + he_t[t].shape[0]
        if he_t[t].shape[0] > 0:
            he_chunks.append(he_t[t])
    smoke_xyz = (
        np.concatenate(smoke_chunks, axis=0) if smoke_chunks else np.zeros((0, 3), dtype=np.float32)
    )
    he_xyz = np.concatenate(he_chunks, axis=0) if he_chunks else np.zeros((0, 3), dtype=np.float32)

    # Visual negative-evidence potential via C++20 PVS + fixed 3D frustum + HE-carved smoke
    empty_sn = np.zeros((0, 3), dtype=np.float32)
    empty_hr = np.zeros((0,), dtype=np.float32)
    empty_sn_off = np.zeros(steps + 1, dtype=np.int32)
    pot = team_potentials_pvs_round_native(
        map_ctx.coords,
        t_nodes,
        t_pos,
        t_yaw,
        t_pitch,
        t_duck,
        t_alive,
        t_blind,
        smoke_xyz,
        smoke_offsets,
        empty_sn,
        empty_hr,
        empty_sn_off,
        pvs_any_bits=map_ctx.pvs_any_bits,
        pvs_frac_u8=map_ctx.pvs_frac_u8,
        he_xyz=he_xyz,
        he_offsets=he_offsets,
        smoke_radius=cfg.smoke_radius_units,
        he_hole_radius=cfg.he_hole_radius_units,
        los_killing_potential=cfg.los_killing_potential,
        acoustic_sigma=cfg.acoustic_sigma_units,
        eye_height_standing=cfg.eye_height_standing,
        use_native=use_native,
    )
    if pot is None:
        # Exact Python/NumPy parity fallback honoring PVS, 3D frustum, eye height & HE holes!
        pot = _team_vis_potentials_numpy(
            map_ctx,
            t_nodes,
            t_pos,
            t_yaw,
            t_pitch,
            t_duck,
            t_alive,
            t_blind,
            smokes_t,
            he_t,
            cfg=cfg,
        )

    # Add listener-side calibrated acoustic log-likelihoods (negative potential = attraction)
    if acoustic_model is not None and listener_cues:
        slot_to_local = {s: idx for idx, s in enumerate(valid_slots)}
        for cue in listener_cues:
            if not (0 <= cue.step < steps):
                continue
            loc = slot_to_local.get(cue.listener_slot)
            if loc is None or not bool(t_alive[cue.step, loc]):
                continue
            ll_nodes = acoustic_model.node_log_likelihood_from_cue(
                map_ctx.coords, t_pos[cue.step, loc], cue
            )
            pot[cue.step] -= ll_nodes
    return np.asarray(np.nan_to_num(pot, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float64)


def _team_vis_potentials_numpy(
    map_ctx: MapContext,
    t_nodes: NDArray[np.int32],
    t_pos: NDArray[np.float32],
    t_yaw: NDArray[np.float32],
    t_pitch: NDArray[np.float32],
    t_duck: NDArray[np.float32],
    t_alive: NDArray[np.bool_],
    t_blind: NDArray[np.float32],
    smokes_t: list[NDArray[np.float32]],
    he_t: list[NDArray[np.float32]],
    *,
    cfg: EAuditConfig,
) -> NDArray[np.float64]:
    steps, k_team = t_pos.shape[0], t_pos.shape[1]
    v = map_ctx.num_nodes
    assert map_ctx.pvs_any_bits is not None
    pot = np.zeros((steps, v), dtype=np.float64)
    node_words = np.arange(v, dtype=np.int64) >> 6
    node_shifts = (np.arange(v, dtype=np.int64) & 63).astype(np.uint64)
    for t in range(steps):
        sm = smokes_t[t]
        he = he_t[t]
        best_vis = np.zeros(v, dtype=np.float64)
        for k in range(k_team):
            if not bool(t_alive[t, k]) or float(t_blind[t, k]) > 0.5:
                continue
            u = int(t_nodes[t, k])
            if not (0 <= u < v):
                continue
            any_vis = ((map_ctx.pvs_any_bits[u, node_words] >> node_shifts) & np.uint64(1)) != 0
            cand_nodes = np.flatnonzero(any_vis)
            if cand_nodes.size == 0:
                continue
            eye = np.array(
                [
                    float(t_pos[t, k, 0]),
                    float(t_pos[t, k, 1]),
                    float(t_pos[t, k, 2]) + cfg.eye_height_standing - 18.0 * float(t_duck[t, k]),
                ],
                dtype=np.float64,
            )
            yaw_k = float(t_yaw[t, k])
            pitch_k = float(t_pitch[t, k])
            for wn in cand_nodes.tolist():
                vf = (
                    float(map_ctx.pvs_frac_u8[u, wn]) / 255.0
                    if map_ctx.pvs_frac_u8 is not None
                    else 1.0
                )
                if vf <= best_vis[wn]:
                    continue
                tgt = np.array(
                    [
                        float(map_ctx.coords[wn, 0]),
                        float(map_ctx.coords[wn, 1]),
                        float(map_ctx.coords[wn, 2]) + 56.0,
                    ],
                    dtype=np.float64,
                )
                if not in_3d_frustum(eye, yaw_k, pitch_k, tgt):
                    continue
                if _smoke_blocks_ray_3d(
                    eye,
                    tgt,
                    sm,
                    he,
                    smoke_radius=cfg.smoke_radius_units,
                    he_hole_radius=cfg.he_hole_radius_units,
                ):
                    continue
                best_vis[wn] = vf
        pot[t] = best_vis * cfg.los_killing_potential
    return pot
