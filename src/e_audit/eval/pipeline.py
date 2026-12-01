"""End-to-end Server-Native Round Auditing Pipeline (Zero Pixels, ~1-2 ms/round in C++20)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from e_audit.config import EAuditConfig
from e_audit.data.schema import CanonicalRound, compute_vulnerability_weights
from e_audit.eval.epistemic_audit import (
    bidirectional_ecrt_evalue,
    doubly_robust_ecrt_evalue,
    model_x_ecrt_evalue,
)
from e_audit.models.schrodinger_bridge import NavMeshSchrodingerBridge
from e_audit.models.scorer import occluded_crosshair_alignment_score
from e_audit.native.accel import dma_multimodal_scores_native
from e_audit.physics.navmesh import NavGraph
from e_audit.physics.sensor_envelope import PhysicalSensorEnvelope
from e_audit.physics.steam_audio import SteamAudioMapModel


@dataclass(frozen=True)
class RoundAuditResult:
    """Output of auditing one player on one round via Model-X Trajectory E-CRT."""

    player_slot: int
    target_enemy_slot: int
    true_alignment_score: float
    counterfactual_mean_score: float
    round_evalue: float
    occluded_steps: int
    counterfactual_xyz: NDArray[np.float32]  # (M, T, 3)
    channel_evalues: dict[str, float] = field(default_factory=dict)


def _dma_multimodal_scores_numpy(
    player_pos: NDArray[np.float32],
    player_nodes: NDArray[np.int32],
    player_vel_xy: NDArray[np.float32],
    player_yaw_deg: NDArray[np.float32],
    player_pitch_deg: NDArray[np.float32],
    player_vuln: NDArray[np.float32],
    enemy_trajs_xyz: NDArray[np.float32],
    enemy_trajs_node: NDArray[np.int32],
    occluded_mask: NDArray[np.bool_],
    *,
    site_affinity: NDArray[np.float32] | None = None,
    apsp_dist: NDArray[np.float32] | None = None,
    num_nodes: int = 0,
    side_sign: float = 1.0,
    sharpness_deg: float = 12.0,
) -> NDArray[np.float64]:
    """Pure-NumPy fallback mirroring C++20 `e_audit_dma_multimodal_scores` (shape (K, 4))."""
    et = np.asarray(enemy_trajs_xyz, dtype=np.float64)
    k_cand, steps, _ = et.shape
    out = np.zeros((k_cand, 4), dtype=np.float64)
    if k_cand == 0 or steps == 0:
        return out

    occ = np.asarray(occluded_mask, dtype=np.bool_)
    if not np.any(occ):
        return out

    pp = np.asarray(player_pos, dtype=np.float64)
    pn = np.asarray(player_nodes, dtype=np.int32)
    pv = np.nan_to_num(
        np.asarray(player_vel_xy, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    py = np.asarray(player_yaw_deg, dtype=np.float64)
    ppi = np.asarray(player_pitch_deg, dtype=np.float64)
    pvu = np.nan_to_num(
        np.asarray(player_vuln, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    en = np.asarray(enemy_trajs_node, dtype=np.int32)

    valid_p = np.all(np.isfinite(pp), axis=-1) & np.isfinite(py) & np.isfinite(ppi)
    t_idx = np.where(occ & valid_p)[0]
    if t_idx.size == 0:
        return out

    yr = np.deg2rad(py[t_idx])
    pr = np.deg2rad(ppi[t_idx])
    fwd = np.stack(
        [np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], axis=-1
    )  # (T_occ, 3)

    rel = et[:, t_idx, :] - pp[None, t_idx, :]  # (K, T_occ, 3)
    rel_ok = np.all(np.isfinite(rel), axis=-1)  # (K, T_occ)
    rel_safe = np.where(rel_ok[:, :, None], rel, 0.0)
    dist = np.maximum(1.0, np.sqrt(np.sum(rel_safe * rel_safe, axis=-1)))  # (K, T_occ)

    cos_a = np.clip(np.sum(rel_safe * fwd[None, :, :], axis=-1) / dist, -1.0, 1.0)
    ang = np.arccos(cos_a) * (180.0 / math.pi)
    safe_sharp = max(float(sharpness_deg), 1e-6)
    inv_2sig2 = 0.5 / (safe_sharp * safe_sharp)
    align = np.exp(-(ang * ang) * inv_2sig2)
    s_aim = np.where(rel_ok, align / (1.0 + dist / 1500.0), 0.0).sum(axis=-1)

    v = (
        num_nodes
        if num_nodes > 0
        else (int(site_affinity.shape[0]) if site_affinity is not None else 0)
    )
    pn_occ = pn[t_idx]  # (T_occ,)
    en_occ = en[:, t_idx]  # (K, T_occ)

    geo_d = dist.copy()
    if apsp_dist is not None and v > 0:
        ad = np.asarray(apsp_dist, dtype=np.float64)
        if ad.ndim == 2 and ad.shape[0] >= v and ad.shape[1] >= v:
            in_bounds = (
                (pn_occ[None, :] >= 0)
                & (pn_occ[None, :] < v)
                & (en_occ >= 0)
                & (en_occ < v)
            )
            pn_safe = np.where(in_bounds, pn_occ[None, :], 0)
            en_safe = np.where(in_bounds, en_occ, 0)
            gd = ad[pn_safe, en_safe]
            geo_d = np.where(in_bounds & np.isfinite(gd), gd, dist)

    run_speed = 240.0
    tau0 = 2.0
    ttc = geo_d / run_speed
    prox = np.exp(-ttc / tau0)  # (K, T_occ)

    # Channel 1: Vulnerability-Hazard
    v_t = pvu[t_idx]
    prev_idx = np.maximum(t_idx - 1, 0)
    switch_ready = (t_idx > 0) & (pvu[prev_idx] > 0.5) & (v_t < 0.1)
    vuln_coeff = -v_t + np.where(switch_ready, 1.5, 0.0)
    s_vuln = np.where(rel_ok, vuln_coeff[None, :] * prox, 0.0).sum(axis=-1)

    # Channel 2: Asymmetric Counter-Strafe / Corner-Clearing Readiness
    spd = pv[t_idx]
    cs_ready = np.where(spd < 80.0, 1.0, 0.0)
    wide_align = np.exp(-(ang * ang) / (2.0 * 28.0 * 28.0))
    clear_term = prox * (
        cs_ready[None, :] * wide_align
        - 0.35 * (spd[None, :] / run_speed) * (1.0 - wide_align)
    )
    s_clear = np.where(rel_ok, clear_term, 0.0).sum(axis=-1)

    # Channel 3: Macro Site-Commitment Rotation Alignment
    s_rot = np.zeros(k_cand, dtype=np.float64)
    if site_affinity is not None and v > 0:
        sa = np.asarray(site_affinity, dtype=np.float64)
        if sa.ndim == 1 and sa.shape[0] >= v:
            has_fut = (t_idx + 4) < steps
            fut_t = np.where(has_fut, t_idx + 4, 0)
            pn_fut = pn[fut_t]
            rot_valid = (
                rel_ok
                & has_fut[None, :]
                & (pn_occ[None, :] >= 0)
                & (pn_occ[None, :] < v)
                & (en_occ >= 0)
                & (en_occ < v)
                & (pn_fut[None, :] >= 0)
                & (pn_fut[None, :] < v)
            )
            pn_s = np.where(rot_valid, pn_occ[None, :], 0)
            pnf_s = np.where(rot_valid, pn_fut[None, :], 0)
            en_s = np.where(rot_valid, en_occ, 0)
            xi_now = sa[pn_s]
            xi_fut = sa[pnf_s]
            xi_en = sa[en_s]
            rot_finite = (
                rot_valid & np.isfinite(xi_now) & np.isfinite(xi_fut) & np.isfinite(xi_en)
            )
            rot_term = side_sign * (xi_fut - xi_now) * (xi_en - xi_now)
            s_rot = np.where(rot_finite, rot_term, 0.0).sum(axis=-1)

    out[:, 0] = s_aim
    out[:, 1] = s_vuln
    out[:, 2] = s_clear
    out[:, 3] = s_rot
    return out


def _neutral_channels(
    *, use_multimodal_dma: bool, has_steam_audio: bool
) -> dict[str, float]:
    if not use_multimodal_dma:
        return {"occluded_aim": 1.0}
    chs: dict[str, float] = {
        "occluded_aim": 1.0,
        "vuln_ttc": 1.0,
        "asym_clear": 1.0,
        "macro_rot": 1.0,
    }
    if has_steam_audio:
        chs["steam_audio_portal"] = 1.0
    return chs


def audit_player_round_ecrt(
    rnd: CanonicalRound,
    graph: NavGraph,
    cfg: EAuditConfig,
    *,
    player_slot: int,
    target_enemy_slot: int,
    occluded_mask: NDArray[np.bool_] | None = None,
    potentials: NDArray[np.float64] | None = None,
    pin_nodes: dict[int, int] | None = None,
    pvs_any_bits: NDArray[np.uint64] | None = None,
    steam_audio: SteamAudioMapModel | None = None,
    site_affinity: NDArray[np.float32] | None = None,
    causal_only: bool = False,
    use_multimodal_dma: bool = False,
    use_bidirectional: bool = False,
    use_doubly_robust: bool = False,
    seed: int = 42,
) -> RoundAuditResult:
    """Audit `player_slot` against hidden `target_enemy_slot` using Server-Native E-AUDIT v2.

    Supports:
      - O(1) Dual-Bitset PVS + 3D eye-height + HE-carved smoke potentials in C++20,
      - Rabiner linear-domain scaled Forward-Backward OR collider-free Causal Forward Filter,
      - Multi-modal 4-channel DMA-radar scoring (aim, vulnerability TTC, asymmetric clearing,
        macro bombsite rotation) + Steam Audio portal-direction wallhack signature,
      - Doubly-Robust Residualized dCRT and Two-Sided Bidirectional E-CRT options.
    """
    if graph.num_nodes <= 0:
        raise ValueError(f"NavGraph must contain at least 1 node, got {graph.num_nodes}")
    if cfg.num_counterfactuals <= 0:
        raise ValueError(
            f"cfg.num_counterfactuals must be > 0, got {cfg.num_counterfactuals}"
        )

    num_players = int(rnd.positions.shape[1]) if rnd.positions.ndim >= 2 else 0
    if not (0 <= player_slot < num_players):
        raise ValueError(
            f"player_slot {player_slot} out of range [0, {num_players})"
        )
    if not (0 <= target_enemy_slot < num_players):
        raise ValueError(
            f"target_enemy_slot {target_enemy_slot} out of range [0, {num_players})"
        )
    if site_affinity is not None:
        sa_arr = np.asarray(site_affinity, dtype=np.float32)
        if sa_arr.ndim != 1 or sa_arr.shape[0] != graph.num_nodes:
            raise ValueError(
                f"site_affinity shape {sa_arr.shape} != ({graph.num_nodes},)"
            )
        site_affinity = np.nan_to_num(sa_arr, nan=0.0, posinf=1.0, neginf=-1.0)

    steps = rnd.num_steps
    if steps <= 0:
        return RoundAuditResult(
            player_slot=player_slot,
            target_enemy_slot=target_enemy_slot,
            true_alignment_score=0.0,
            counterfactual_mean_score=0.0,
            round_evalue=1.0,
            occluded_steps=0,
            counterfactual_xyz=np.zeros((cfg.num_counterfactuals, 0, 3), dtype=np.float32),
            channel_evalues=_neutral_channels(
                use_multimodal_dma=use_multimodal_dma,
                has_steam_audio=steam_audio is not None,
            ),
        )

    if occluded_mask is not None:
        occ_in = np.asarray(occluded_mask, dtype=np.bool_)
        if occ_in.ndim != 1 or occ_in.shape[0] != steps:
            raise ValueError(
                f"occluded_mask shape {occ_in.shape} != ({steps},)"
            )
    else:
        occ_in = None

    team_arr = np.asarray(rnd.team_num)
    if team_arr.ndim != 1 or team_arr.shape[0] <= player_slot:
        team_id = 3
        teammate_idx = np.array([player_slot], dtype=np.int64)
    else:
        team_id = int(team_arr[player_slot])
        teammate_idx = np.where(team_arr[:num_players] == team_id)[0]
        if teammate_idx.size == 0:
            teammate_idx = np.array([player_slot], dtype=np.int64)

    if potentials is None:
        envelope = PhysicalSensorEnvelope(cfg)
        empty_sound = np.zeros((0, 3), dtype=np.float32)
        step_sounds: list[tuple[NDArray[np.float32], list[str]]] = []
        e_alive = rnd.alive[:, target_enemy_slot]
        e_fire = rnd.is_firing[:, target_enemy_slot]
        e_foot = rnd.is_footstep[:, target_enemy_slot]
        e_sil = (
            rnd.is_silenced[:, target_enemy_slot]
            if rnd.is_silenced is not None
            else np.zeros(steps, dtype=np.bool_)
        )
        e_pos = np.nan_to_num(
            rnd.positions[:, target_enemy_slot], nan=0.0, posinf=0.0, neginf=0.0
        )
        for t in range(steps):
            if bool(e_alive[t]) and bool(e_fire[t]):
                kind = "gunshot_silenced" if bool(e_sil[t]) else "gunshot"
                step_sounds.append((e_pos[t : t + 1], [kind]))
            elif bool(e_alive[t]) and bool(e_foot[t]):
                step_sounds.append((e_pos[t : t + 1], ["footstep"]))
            else:
                step_sounds.append((empty_sound, []))
        t_pos = np.nan_to_num(
            rnd.positions[:, teammate_idx, :], nan=0.0, posinf=0.0, neginf=0.0
        )
        t_yaws = np.nan_to_num(
            rnd.yaws_deg[:, teammate_idx], nan=0.0, posinf=0.0, neginf=0.0
        )
        t_flash = np.nan_to_num(
            rnd.flash_duration[:, teammate_idx], nan=0.0, posinf=0.0, neginf=0.0
        )
        t_pitches = (
            np.nan_to_num(
                rnd.pitches_deg[:, teammate_idx], nan=0.0, posinf=0.0, neginf=0.0
            )
            if pvs_any_bits is not None
            else None
        )
        t_duck = (
            np.nan_to_num(
                rnd.duck_amount[:, teammate_idx], nan=0.0, posinf=0.0, neginf=0.0
            )
            if rnd.duck_amount is not None
            else None
        )
        pot = envelope.team_potentials_round(
            graph.coords,
            t_pos,
            t_yaws,
            rnd.alive[:, teammate_idx],
            t_flash,
            rnd.smoke_centers,
            step_sounds=step_sounds,
            pvs_any_bits=pvs_any_bits,
            team_pitches_deg=t_pitches,
            team_duck=t_duck,
            he_centers_per_step=rnd.he_centers,
        )
    else:
        pot = np.asarray(potentials, dtype=np.float64)
        if pot.ndim != 2 or pot.shape != (steps, graph.num_nodes):
            raise ValueError(
                f"Expected potentials shape ({steps}, {graph.num_nodes}), got {pot.shape}"
            )
    pot = np.nan_to_num(pot, nan=0.0, posinf=1e4, neginf=-1e4)

    bridge = NavMeshSchrodingerBridge(graph, stay_prob=cfg.stay_prob_walk)
    cf_nodes, cf_xyz, _log_gamma = bridge.sample_counterfactual_trajectories(
        pot,
        num_samples=cfg.num_counterfactuals,
        pin_nodes=pin_nodes,
        causal_only=causal_only,
        solver="rabiner",
        seed=seed,
    )

    p_pos_raw = np.asarray(rnd.positions[:, player_slot, :], dtype=np.float32)
    p_yaw_raw = np.asarray(rnd.yaws_deg[:, player_slot], dtype=np.float32)
    p_pitch_raw = np.asarray(rnd.pitches_deg[:, player_slot], dtype=np.float32)
    true_xyz_raw = np.asarray(rnd.positions[:, target_enemy_slot, :], dtype=np.float32)

    valid_ticks = (
        np.all(np.isfinite(p_pos_raw), axis=-1)
        & np.isfinite(p_yaw_raw)
        & np.isfinite(p_pitch_raw)
        & np.all(np.isfinite(true_xyz_raw), axis=-1)
    )
    alive_both = rnd.alive[:, player_slot] & rnd.alive[:, target_enemy_slot]
    occ = (occ_in & alive_both & valid_ticks) if occ_in is not None else (alive_both & valid_ticks)

    if not np.any(occ):
        return RoundAuditResult(
            player_slot=player_slot,
            target_enemy_slot=target_enemy_slot,
            true_alignment_score=0.0,
            counterfactual_mean_score=0.0,
            round_evalue=1.0,
            occluded_steps=0,
            counterfactual_xyz=cf_xyz,
            channel_evalues=_neutral_channels(
                use_multimodal_dma=use_multimodal_dma,
                has_steam_audio=steam_audio is not None,
            ),
        )

    p_pos = np.nan_to_num(p_pos_raw, nan=0.0, posinf=0.0, neginf=0.0)
    p_yaw = np.nan_to_num(p_yaw_raw, nan=0.0, posinf=0.0, neginf=0.0)
    p_pitch = np.nan_to_num(p_pitch_raw, nan=0.0, posinf=0.0, neginf=0.0)
    true_xyz = np.nan_to_num(true_xyz_raw, nan=0.0, posinf=0.0, neginf=0.0)
    all_trajs = np.concatenate([true_xyz[None, :, :], cf_xyz], axis=0)  # (1 + M, T, 3)

    def _to_evalue(score_vec: NDArray[np.float64], *, z_standardize: bool = False) -> float:
        vec = np.nan_to_num(
            np.asarray(score_vec, dtype=np.float64), nan=0.0, posinf=1e4, neginf=-1e4
        )
        if z_standardize:
            # Permutation-invariant z-scoring across the joint (1 + M) pool preserves exact
            # finite-sample exchangeability (E_{H0}[E_r] == 1) while calibrating physical scales!
            sd = float(np.std(vec))
            vec = (
                ((vec - float(np.mean(vec))) / sd) * 1.35
                if sd > 1e-8
                else np.zeros_like(vec)
            )
        s_t = torch.tensor([[vec[0]]], dtype=torch.float64)
        s_c = torch.tensor(vec[1:], dtype=torch.float64).view(1, 1, -1)
        if use_doubly_robust:
            ev = doubly_robust_ecrt_evalue(
                s_t, s_c, null_deflation_delta=cfg.null_deflation_delta
            )
        elif use_bidirectional:
            ev = bidirectional_ecrt_evalue(
                s_t, s_c, is_log_score=True, null_deflation_delta=cfg.null_deflation_delta
            )
        else:
            ev = model_x_ecrt_evalue(
                s_t, s_c, is_log_score=True, null_deflation_delta=cfg.null_deflation_delta
            )
        return float(ev.item())

    channel_es: dict[str, float] = {}
    if use_multimodal_dma:
        p_nodes = graph.nearest_nodes(p_pos)
        true_e_nodes = graph.nearest_nodes(true_xyz)
        all_nodes = np.concatenate([true_e_nodes[None, :], cf_nodes], axis=0)
        p_vel = np.nan_to_num(
            rnd.velocities[:, player_slot, :2], nan=0.0, posinf=0.0, neginf=0.0
        )
        vel_xy = np.hypot(p_vel[:, 0], p_vel[:, 1]).astype(np.float32)
        vuln_all = compute_vulnerability_weights(
            rnd.weapon_class, rnd.is_reloading, steps, num_players=num_players
        )
        p_vuln = vuln_all[:, player_slot]
        side_sign = 1.0 if team_id == 3 else -1.0
        apsp = steam_audio.apsp_dist if steam_audio is not None else None

        scores_4ch = dma_multimodal_scores_native(
            p_pos,
            p_nodes,
            vel_xy,
            p_yaw,
            p_pitch,
            p_vuln,
            all_trajs,
            all_nodes,
            occ,
            site_affinity=site_affinity,
            apsp_dist=apsp,
            num_nodes=graph.num_nodes,
            side_sign=side_sign,
        )
        if scores_4ch is None:
            scores_4ch = _dma_multimodal_scores_numpy(
                p_pos,
                p_nodes,
                vel_xy,
                p_yaw,
                p_pitch,
                p_vuln,
                all_trajs,
                all_nodes,
                occ,
                site_affinity=site_affinity,
                apsp_dist=apsp,
                num_nodes=graph.num_nodes,
                side_sign=side_sign,
            )
        scores_4ch = np.nan_to_num(scores_4ch, nan=0.0, posinf=1e4, neginf=-1e4)
        scores = scores_4ch[:, 0]
        channel_es["occluded_aim"] = _to_evalue(scores_4ch[:, 0], z_standardize=True)
        channel_es["vuln_ttc"] = _to_evalue(scores_4ch[:, 1], z_standardize=True)
        channel_es["asym_clear"] = _to_evalue(scores_4ch[:, 2], z_standardize=True)
        channel_es["macro_rot"] = _to_evalue(scores_4ch[:, 3], z_standardize=True)
        if steam_audio is not None:
            portal_sc = steam_audio.portal_direction_contrast_score(
                p_pos,
                p_nodes,
                p_yaw,
                p_pitch,
                all_trajs,
                all_nodes,
                occ,
            )
            portal_sc = np.nan_to_num(portal_sc, nan=0.0, posinf=1e4, neginf=-1e4)
            channel_es["steam_audio_portal"] = _to_evalue(portal_sc, z_standardize=True)
        # Vovk-Wang admissible convex average across all active channels
        e_val = float(np.mean(list(channel_es.values())))
    else:
        scores = occluded_crosshair_alignment_score(
            p_pos,
            p_yaw,
            p_pitch,
            all_trajs,
            occ,
        )
        scores = np.nan_to_num(scores, nan=0.0, posinf=1e4, neginf=-1e4)
        e_val = _to_evalue(scores)
        channel_es["occluded_aim"] = e_val

    return RoundAuditResult(
        player_slot=player_slot,
        target_enemy_slot=target_enemy_slot,
        true_alignment_score=float(scores[0]),
        counterfactual_mean_score=float(np.mean(scores[1:])),
        round_evalue=e_val,
        occluded_steps=int(np.sum(occ)),
        counterfactual_xyz=cf_xyz,
        channel_evalues=channel_es,
    )
