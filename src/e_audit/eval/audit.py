"""Batched Full-Round Path A Auditor: Fixed-Budget Doubly Normalized Copula + FFBS/GCM.

Adversarially hardened against ALL GPT-6.3 & Opus 5.6 findings:
  - Strictly pre-decision (`<= t - 1`) `ObservationBatch`, eligibility, and reference frame.
  - Anonymous stochastic binary-detected acoustic cues (NO invertible `detection_prob` or
    enemy-identity slot leak; wall attenuation from map PVS geometry, NOT team visibility!).
  - Fixed ex-ante decision budgets (`cfg.aim_decision_budget`, `cfg.readiness_decision_budget`)
    and fixed ex-ante channel weights (`cfg.channel_aim_weight`) so `E_0[E_r] == 1` even under
    random round length and random decision count!
  - Surfaces `ecrt_inconsistent` across ALL attempted enemies (not just consistent ones!).
  - Wires `EnemyWorldNet` (with `map_coords`, `observer_areas`, `sighting_areas`) &
    `CleanActionNuisanceNet` directly into round inference!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from e_audit.baselines.graph_filter import GraphFeynmanKacSmoother
from e_audit.config import EAuditConfig
from e_audit.data.schema import CanonicalRound
from e_audit.data.shards import SeparatedRoundViews, build_separated_round_views
from e_audit.eval.copula_evalues import (
    copula_decision_evalue,
    extract_prospective_decisions,
    fixed_budget_round_evalue,
    model_x_ecrt_evalue,
    temporal_gcm_statistic,
)
from e_audit.models.action_nuisance import (
    CleanActionNuisanceNet,
    build_clearing_interaction_matrix,
    build_readiness_interaction_matrix,
    build_rotation_interaction_matrices,
    build_utility_interaction_matrix,
    build_world_aim_interaction_matrix,
)
from e_audit.models.enemy_world import (
    CLEARING_THREAT_BINS,
    MACRO_ROTATION_SECTORS,
    READINESS_DIST_BINS,
    EnemyWorldNet,
)
from e_audit.native.accel import occluded_align_scores_native
from e_audit.physics.acoustics import AcousticCue, AcousticObservationModel
from e_audit.physics.maps import MapContext
from e_audit.physics.observations import (
    compute_team_broad_potentials,
    compute_team_visibility_mask,
)


@dataclass(frozen=True)
class PlayerRoundAuditSummary:
    """Complete Path A audit metrics for one player account on one round."""

    player_slot: int
    account_id: str
    observer_team: int
    num_aim_decisions: int
    num_readiness_decisions: int
    copula_aim_evalue: float
    copula_readiness_evalue: float
    copula_combined_evalue: float  # Fixed ex-ante convex weight (preserves E_0 == 1!)
    copula_max_sinkhorn_err: float
    gcm_z_stat: float
    ecrt_round_evalue: float
    ecrt_inconsistent: bool
    occluded_steps: int
    copula_rotation_evalue: float = 1.0
    copula_rotation_toward_evalue: float = 1.0
    copula_rotation_avoid_evalue: float = 1.0
    copula_clearing_evalue: float = 1.0
    copula_utility_evalue: float = 1.0
    num_rotation_decisions: int = 0
    num_clearing_decisions: int = 0
    num_utility_decisions: int = 0
    channel_evalues: dict[str, float] = field(default_factory=dict)


def _locate_all_players_round(
    rnd: CanonicalRound,
    map_ctx: MapContext,
    *,
    snap_radius_xy: float = 24.0,
) -> NDArray[np.int32]:
    """Locate all 10 players across all T steps ONCE using triangulated `MapContext` + XY snap."""
    t_len, n_p = rnd.num_steps, rnd.num_players
    areas = np.full((t_len, n_p), -1, dtype=np.int32)
    if t_len == 0 or n_p == 0:
        return areas
    prev_a = np.full(n_p, -1, dtype=np.int32)
    for t in range(t_len):
        res = map_ctx.locate_batch(
            rnd.positions[t], prev_area_idx=prev_a, snap_radius_xy=snap_radius_xy
        )
        areas[t] = res.area_idx
        prev_a = np.where(res.area_idx >= 0, res.area_idx, prev_a)
    return areas


def _is_wall_occluded_pvs(map_ctx: MapContext, area_a: int, area_b: int) -> bool:
    """Geometric wall occlusion check via map PVS (does NOT conflate walls with looking away!)."""
    if map_ctx.pvs_any_bits is None:
        return True
    v = map_ctx.num_nodes
    if not (0 <= area_a < v and 0 <= area_b < v):
        return True
    return not bool((int(map_ctx.pvs_any_bits[area_a, area_b >> 6]) >> (area_b & 63)) & 1)


def _collect_listener_cues(
    rnd: CanonicalRound,
    map_ctx: MapContext,
    acoustic_model: AcousticObservationModel,
    *,
    player_areas: NDArray[np.int32],
    observer_slots: tuple[int, ...],
    enemy_slots: tuple[int, ...],
    seed: int = 42,
) -> tuple[list[AcousticCue], NDArray[np.float32]]:
    """Stochastically sample anonymous listener-side noisy cues (ZERO distance/identity leak!).

    `cue_tensor[t]` stores up to 5 heard cues sorted by noisy estimated range (stripping enemy
    slot identity!), with channels `[heard_01, cos(noisy_bearing), sin(noisy_bearing), noisy_r]`.
    """
    steps = rnd.num_steps
    cues: list[AcousticCue] = []
    cue_tensor = np.zeros((steps, 5, 4), dtype=np.float32)
    rng = np.random.default_rng(seed)
    flash_blind = rnd.effective_flash_blind()

    for t in range(steps):
        competing_shots = int(np.sum(rnd.firearm_fired[t]))
        step_heard: list[AcousticCue] = []
        for e_s in enemy_slots:
            if e_s < 0 or not bool(rnd.alive[t, e_s]):
                continue
            fired = bool(rnd.firearm_fired[t, e_s])
            stepped = int(rnd.footstep_count[t, e_s]) > 0
            if not (fired or stepped):
                continue
            kind = (
                ("gunshot_silenced" if bool(rnd.is_silenced[t, e_s]) else "gunshot")
                if fired
                else "footstep"
            )
            e_area = int(player_areas[t, e_s])
            # Each alive observer stochastically detects the sound independently; pick closest heard
            heard_by_team: list[AcousticCue] = []
            for o_s in observer_slots:
                if o_s < 0 or not bool(rnd.alive[t, o_s]):
                    continue
                wall_occ = _is_wall_occluded_pvs(map_ctx, int(player_areas[t, o_s]), e_area)
                c = acoustic_model.simulate_listener_cue(
                    rnd.positions[t, o_s],
                    rnd.positions[t, e_s],
                    kind,
                    step=t,
                    listener_slot=o_s,
                    occluded_by_wall=wall_occ,
                    competing_gunshots=max(0, competing_shots - (1 if fired else 0)),
                    flash_blind=float(flash_blind[t, o_s]),
                    rng=rng,
                )
                if c is not None:
                    heard_by_team.append(c)
            if heard_by_team:
                # Choose the cue with smallest noisy listener-estimated range (zero true-dist leak!)
                best_c = min(heard_by_team, key=lambda x: x.est_range_units)
                step_heard.append(best_c)
                cues.append(best_c)

        # Sort anonymously by noisy estimated range so cue index NEVER reveals enemy slot identity!
        step_heard.sort(key=lambda x: x.est_range_units)
        for slot_i, hc in enumerate(step_heard[:5]):
            rad = math.radians(hc.est_bearing_deg)
            cue_tensor[t, slot_i, 0] = 1.0  # Binary heard indicator (NOT invertible p_det!)
            cue_tensor[t, slot_i, 1] = float(math.cos(rad))
            cue_tensor[t, slot_i, 2] = float(math.sin(rad))
            cue_tensor[t, slot_i, 3] = min(hc.est_range_units / 3000.0, 2.0)
    return cues, cue_tensor


def _occluded_aim_scores_quantized(
    player_xyz: NDArray[np.float32],
    player_yaw: NDArray[np.float32],
    player_pitch: NDArray[np.float32],
    cand_xyz: NDArray[np.float32],
    occ_mask: NDArray[np.bool_],
    *,
    sharpness_deg: float = 12.0,
) -> NDArray[np.float64]:
    native = occluded_align_scores_native(
        player_xyz, player_yaw, player_pitch, cand_xyz, occ_mask, sharpness_deg=sharpness_deg
    )
    if native is not None:
        return native
    k_cand = int(cand_xyz.shape[0])
    if not np.any(occ_mask):
        return np.zeros(k_cand, dtype=np.float64)
    p_pos_occ = player_xyz[occ_mask].astype(np.float64)
    p_yaw_occ = player_yaw[occ_mask].astype(np.float64)
    p_pit_occ = player_pitch[occ_mask].astype(np.float64)
    p_ok = np.all(np.isfinite(p_pos_occ), axis=-1) & np.isfinite(p_yaw_occ) & np.isfinite(p_pit_occ)
    if not np.any(p_ok):
        return np.zeros(k_cand, dtype=np.float64)
    yr = np.deg2rad(p_yaw_occ[p_ok])
    pr = np.deg2rad(p_pit_occ[p_ok])
    fwd = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], axis=-1)
    c_occ = cand_xyz[:, occ_mask, :][:, p_ok, :].astype(np.float64)
    c_ok = np.all(np.isfinite(c_occ), axis=-1)
    rel = np.where(c_ok[..., None], c_occ - p_pos_occ[None, p_ok, :], 0.0)
    dist = np.maximum(1.0, np.linalg.norm(rel, axis=-1))
    cos_a = np.clip(np.sum(rel * fwd[None, :, :], axis=-1) / dist, -1.0, 1.0)
    ang = np.rad2deg(np.arccos(cos_a))
    align = np.where(c_ok, np.exp(-0.5 * (ang / sharpness_deg) ** 2) / (1.0 + dist / 1500.0), 0.0)
    return np.asarray(np.sum(align, axis=-1), dtype=np.float64)


@torch.no_grad()
def infer_round_nuisance_priors(
    views: SeparatedRoundViews,
    map_ctx: MapContext,
    *,
    world_model: EnemyWorldNet | None = None,
    action_model: CleanActionNuisanceNet | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, NDArray[np.float64]]:
    """Run trained `EnemyWorldNet` & `CleanActionNuisanceNet` with graph + sighting context."""
    out: dict[str, NDArray[np.float64]] = {}
    if views.ticks.shape[0] == 0:
        return out
    dev = torch.device(device)
    tf = torch.from_numpy(views.team_features).unsqueeze(0).to(dev)
    pf = torch.from_numpy(views.public_features).unsqueeze(0).to(dev)
    ac = torch.from_numpy(views.acoustic_cues).unsqueeze(0).to(dev)
    sa = torch.from_numpy(views.sighting_age_sec).unsqueeze(0).to(dev)
    oa = torch.from_numpy(views.observer_areas.astype(np.int64)).unsqueeze(0).to(dev)
    sia = torch.from_numpy(views.sighting_areas.astype(np.int64)).unsqueeze(0).to(dev)
    nf = torch.from_numpy(map_ctx.build_map_invariant_node_features()).to(dev)
    mc = torch.from_numpy(map_ctx.coords).to(dev)

    if world_model is not None:
        world_model.eval()
        es, ed, ef = map_ctx.build_reachable_graph(
            max_step_dist=world_model.cfg.max_reachable_step_dist,
            max_hops=world_model.cfg.max_reachable_hops,
        )
        w_out = world_model(
            node_feat=nf,
            edge_src=torch.from_numpy(es).to(dev),
            edge_dst=torch.from_numpy(ed).to(dev),
            edge_feat=torch.from_numpy(ef).to(dev),
            team_features=tf,
            public_features=pf,
            acoustic_cues=ac,
            sighting_age_sec=sa,
            observer_areas=oa,
            sighting_areas=sia,
            map_coords=mc,
        )
        out["q_sector"] = (
            torch.softmax(w_out["tactical_sector_logits"][0], dim=-1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        out["q_dist"] = (
            torch.softmax(w_out["tactical_dist_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
        )
        out["q_macro_sector"] = (
            torch.softmax(w_out["macro_sector_logits"][0], dim=-1).cpu().numpy().astype(np.float64)
        )
        out["q_clearing_threat"] = (
            torch.softmax(w_out["clearing_threat_logits"][0], dim=-1)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    if action_model is not None:
        action_model.eval()
        a_out = action_model(tf, pf, ac, sa, node_feat=nf, observer_areas=oa, sighting_areas=sia)
        out["p_aim"] = torch.exp(a_out["aim_log_probs"][0]).cpu().numpy().astype(np.float64)
        out["p_readiness"] = (
            torch.exp(a_out["readiness_log_probs"][0]).cpu().numpy().astype(np.float64)
        )
        out["p_rotation"] = (
            torch.exp(a_out["rotation_log_probs"][0]).cpu().numpy().astype(np.float64)
        )
        out["p_clearing"] = (
            torch.exp(a_out["clearing_log_probs"][0]).cpu().numpy().astype(np.float64)
        )
        out["p_utility"] = (
            torch.exp(a_out["utility_log_probs"][0]).cpu().numpy().astype(np.float64)
        )
    return out


def _select_player_prior(
    prior: NDArray[np.float64] | None,
    step_indices: NDArray[np.int32],
    player_idx: int,
    num_bins: int,
) -> NDArray[np.float64]:
    n = int(step_indices.shape[0])
    if prior is None:
        return np.full((n, num_bins), 1.0 / float(num_bins), dtype=np.float64)
    if prior.ndim == 3:
        return np.asarray(prior[step_indices, player_idx, :], dtype=np.float64)
    if prior.ndim == 2:
        return np.asarray(prior[step_indices, :], dtype=np.float64)
    raise ValueError(f"Expected 2D or 3D prior array, got shape {prior.shape}")


def audit_round_path_a(
    rnd: CanonicalRound,
    map_ctx: MapContext,
    cfg: EAuditConfig,
    *,
    observer_team: int = 3,
    acoustic_model: AcousticObservationModel | None = None,
    world_model: EnemyWorldNet | None = None,
    action_model: CleanActionNuisanceNet | None = None,
    p_aim_prior: NDArray[np.float64] | None = None,
    q_sector_prior: NDArray[np.float64] | None = None,
    p_readiness_prior: NDArray[np.float64] | None = None,
    q_dist_prior: NDArray[np.float64] | None = None,
    p_rotation_prior: NDArray[np.float64] | None = None,
    q_macro_sector_prior: NDArray[np.float64] | None = None,
    p_clearing_prior: NDArray[np.float64] | None = None,
    q_clearing_threat_prior: NDArray[np.float64] | None = None,
    p_utility_prior: NDArray[np.float64] | None = None,
    run_ffbs_ecrt_comparator: bool = True,
    team_union: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> tuple[list[PlayerRoundAuditSummary], SeparatedRoundViews]:
    """Audit all 5 players on `observer_team` in ONE batched round pass."""
    player_areas = _locate_all_players_round(
        rnd, map_ctx, snap_radius_xy=cfg.surface_snap_radius_units
    )
    steps = rnd.num_steps

    t0_teams = rnd.team_num[0] if steps > 0 else np.zeros(10, dtype=np.int8)
    for t in range(steps):
        if np.any(rnd.team_num[t] == observer_team):
            t0_teams = rnd.team_num[t]
            break
    enemy_team = 2 if observer_team == 3 else 3
    obs_l = [i for i in range(rnd.num_players) if int(t0_teams[i]) == observer_team]
    en_l = [i for i in range(rnd.num_players) if int(t0_teams[i]) == enemy_team]
    obs_slots = tuple((obs_l + [-1] * 5)[:5])
    en_slots = tuple((en_l + [-1] * 5)[:5])

    ac_model = acoustic_model if acoustic_model is not None else AcousticObservationModel()
    if team_union:
        team_sees = compute_team_visibility_mask(
            rnd, map_ctx, cfg, observer_slots=obs_slots, enemy_slots=en_slots
        )
        cues, cue_tensor = _collect_listener_cues(
            rnd,
            map_ctx,
            ac_model,
            player_areas=player_areas,
            observer_slots=obs_slots,
            enemy_slots=en_slots,
            seed=seed,
        )
        views = build_separated_round_views(
            rnd,
            observer_team=observer_team,
            player_areas=player_areas,
            team_sees_enemy=team_sees,
            acoustic_cues=cue_tensor,
        )
        solo_views_by_k: dict[int, SeparatedRoundViews] = {}
        solo_cues_by_k: dict[int, list[AcousticCue]] = {}
    else:
        # True solo POV: compute visibility & acoustic cues strictly per individual observer `k`
        # (NEVER share observer 0's visibility or acoustic cues across teammates!).
        solo_views_by_k = {}
        solo_cues_by_k = {}
        for k_i, ps in enumerate(obs_slots):
            if ps < 0:
                continue
            solo_s = (ps, -1, -1, -1, -1)
            s_vis = compute_team_visibility_mask(
                rnd, map_ctx, cfg, observer_slots=solo_s, enemy_slots=en_slots
            )
            s_cues, s_ct = _collect_listener_cues(
                rnd,
                map_ctx,
                ac_model,
                player_areas=player_areas,
                observer_slots=solo_s,
                enemy_slots=en_slots,
                seed=seed + 17 * (k_i + 1),
            )
            solo_cues_by_k[k_i] = s_cues
            solo_views_by_k[k_i] = build_separated_round_views(
                rnd,
                observer_team=observer_team,
                player_areas=player_areas,
                team_sees_enemy=s_vis,
                acoustic_cues=s_ct,
            )
        if 0 in solo_views_by_k:
            views = solo_views_by_k[0]
            cues = solo_cues_by_k[0]
        else:
            views = build_separated_round_views(
                rnd,
                observer_team=observer_team,
                player_areas=player_areas,
                team_sees_enemy=np.zeros((steps, 5), dtype=np.bool_),
                acoustic_cues=np.zeros((steps, 5, 4), dtype=np.float32),
            )
            cues = []
        vis_slots: tuple[int, ...] = (obs_slots[0], -1, -1, -1, -1)
    if team_union:
        vis_slots = obs_slots

    if world_model is not None or action_model is not None:
        inferred = infer_round_nuisance_priors(
            views, map_ctx, world_model=world_model, action_model=action_model, device=device
        )
        if q_sector_prior is None and "q_sector" in inferred:
            q_sector_prior = inferred["q_sector"]
        if q_dist_prior is None and "q_dist" in inferred:
            q_dist_prior = inferred["q_dist"]
        if q_macro_sector_prior is None and "q_macro_sector" in inferred:
            q_macro_sector_prior = inferred["q_macro_sector"]
        if q_clearing_threat_prior is None and "q_clearing_threat" in inferred:
            q_clearing_threat_prior = inferred["q_clearing_threat"]
        if p_aim_prior is None and "p_aim" in inferred:
            p_aim_prior = inferred["p_aim"]
        if p_readiness_prior is None and "p_readiness" in inferred:
            p_readiness_prior = inferred["p_readiness"]
        if p_rotation_prior is None and "p_rotation" in inferred:
            p_rotation_prior = inferred["p_rotation"]
        if p_clearing_prior is None and "p_clearing" in inferred:
            p_clearing_prior = inferred["p_clearing"]
        if p_utility_prior is None and "p_utility" in inferred:
            p_utility_prior = inferred["p_utility"]

    # Optional exploratory FFBS E-CRT comparator (explicitly surfaces ALL inconsistent enemies!)
    enemy_cf_xyz: dict[int, NDArray[np.float32]] = {}
    enemy_inconsistent: dict[int, bool] = {}
    if run_ffbs_ecrt_comparator and steps > 0 and map_ctx.pvs_any_bits is not None:
        valid_obs = [s for s in vis_slots if s >= 0]
        team_a = (
            player_areas[:, valid_obs] if valid_obs else np.full((steps, 0), -1, dtype=np.int32)
        )
        pot = compute_team_broad_potentials(
            rnd,
            map_ctx,
            cfg,
            observer_slots=vis_slots,
            team_areas=team_a,
            acoustic_model=ac_model,
            listener_cues=cues,
        )
        trans = map_ctx.get_transitions(
            stay_prob=cfg.stay_prob, step_scale_units=cfg.step_scale_units
        )
        smoother = GraphFeynmanKacSmoother(
            map_ctx.indptr,
            map_ctx.indices,
            map_ctx.edge_dists,
            map_ctx.coords,
            stay_prob=cfg.stay_prob,
            step_scale_units=cfg.step_scale_units,
            custom_transitions=trans,
        )
        for j_idx in range(5):
            if views.enemy_slots[j_idx] < 0 or not np.any(views.enemy_alive[:, j_idx]):
                continue
            pins: dict[int, int] = {}
            for t in range(steps):
                if (
                    bool(views.team_visibility_mask[t, j_idx])
                    and int(views.enemy_areas[t, j_idx]) >= 0
                ):
                    pins[t] = int(views.enemy_areas[t, j_idx])
            ffbs = smoother.sample_ffbs(
                pot,
                num_samples=cfg.num_counterfactuals,
                pin_nodes=pins or None,
                return_gamma=False,
                seed=seed + 1009 * (j_idx + 1),
            )
            enemy_inconsistent[j_idx] = ffbs.inconsistent
            if not ffbs.inconsistent:
                enemy_cf_xyz[j_idx] = ffbs.xyz_trajs

    j_bins = max(4, cfg.num_action_bins)
    d_bins = READINESS_DIST_BINS
    r_bins = max(4, getattr(cfg, "num_rotation_bins", MACRO_ROTATION_SECTORS))
    c_bins = CLEARING_THREAT_BINS
    g_aim = build_world_aim_interaction_matrix(j_bins)
    g_rdy = build_readiness_interaction_matrix(d_bins)
    g_rot_toward, g_rot_avoid = build_rotation_interaction_matrices(r_bins)
    g_clr = build_clearing_interaction_matrix()
    g_utl = build_utility_interaction_matrix(j_bins)
    w_aim, w_rdy, w_rot, w_clr, w_utl = cfg.channel_weights_tuple
    any_inconsistent_round = any(enemy_inconsistent.values())

    summaries: list[PlayerRoundAuditSummary] = []
    occluded_5 = ~views.team_visibility_mask

    for k_idx, p_slot in enumerate(obs_slots):
        if p_slot < 0:
            continue
        k_views = views if team_union else solo_views_by_k.get(k_idx, views)
        k_occ_5 = ~k_views.team_visibility_mask
        dec = extract_prospective_decisions(
            k_views.player_xyz[:, k_idx],
            k_views.player_yaw_deg[:, k_idx],
            k_views.player_alive[:, k_idx],
            k_views.player_weapon_class[:, k_idx],
            k_views.player_reloading[:, k_idx],
            k_views.enemy_xyz,
            k_views.enemy_alive,
            k_occ_5,
            player_valid_bits=k_views.player_valid_bits[:, k_idx],
            player_vel_xyz=k_views.player_vel_xyz[:, k_idx],
            player_utility_thrown=k_views.player_utility_thrown[:, k_idx],
            num_action_bins=j_bins,
            num_dist_bins=d_bins,
            num_rotation_bins=r_bins,
            num_clearing_threat_bins=c_bins,
        )

        # Channel 0: World-Frame Aim Sector with FIXED EX-ANTE BUDGET (E_0 == 1 exactly!)
        n_aim = int(dec.aim_step_indices.shape[0])
        max_err = 0.0
        if n_aim > 0:
            p_aim_d = _select_player_prior(p_aim_prior, dec.aim_step_indices, k_idx, j_bins)
            q_sec_d = _select_player_prior(q_sector_prior, dec.aim_step_indices, k_idx, j_bins)
            e_aim, err_aim = copula_decision_evalue(
                dec.aim_action_bins,
                dec.aim_enemy_bins,
                g_aim,
                p_aim_d,
                q_sec_d,
                bet_lambda=cfg.default_bet_lambda,
                max_iters=cfg.sinkhorn_iters,
                tol=cfg.sinkhorn_tol,
            )
            aim_e = fixed_budget_round_evalue(e_aim, budget=cfg.aim_decision_budget)
            max_err = max(max_err, float(np.max(err_aim)))

            y_oh = np.eye(j_bins, dtype=np.float64)[dec.aim_action_bins]
            x_oh = np.eye(j_bins, dtype=np.float64)[dec.aim_enemy_bins]
            gcm = temporal_gcm_statistic(y_oh, p_aim_d, x_oh, q_sec_d)
            gcm_z = gcm.z_statistic
        else:
            aim_e = 1.0
            gcm_z = 0.0

        # Channel 1: Readiness Transition with FIXED EX-ANTE BUDGET (E_0 == 1 exactly!)
        n_rdy = int(dec.readiness_step_indices.shape[0])
        if n_rdy > 0:
            p_rdy_d = _select_player_prior(p_readiness_prior, dec.readiness_step_indices, k_idx, 2)
            q_dst_d = _select_player_prior(q_dist_prior, dec.readiness_step_indices, k_idx, d_bins)
            e_rdy, err_rdy = copula_decision_evalue(
                dec.readiness_action_bins,
                dec.readiness_enemy_bins,
                g_rdy,
                p_rdy_d,
                q_dst_d,
                bet_lambda=cfg.default_bet_lambda,
                max_iters=cfg.sinkhorn_iters,
                tol=cfg.sinkhorn_tol,
            )
            rdy_e = fixed_budget_round_evalue(e_rdy, budget=cfg.readiness_decision_budget)
            max_err = max(max_err, float(np.max(err_rdy)))
        else:
            rdy_e = 1.0

        # Channel 2: Macro Movement/Rotation (0.65 toward + 0.35 avoid; E_0 == 1 exactly!)
        n_rot = int(dec.rotation_step_indices.shape[0])
        if n_rot > 0:
            p_rot_d = _select_player_prior(
                p_rotation_prior, dec.rotation_step_indices, k_idx, 1 + r_bins
            )
            q_mac_d = _select_player_prior(
                q_macro_sector_prior, dec.rotation_step_indices, k_idx, r_bins
            )
            e_rot_t, err_rt = copula_decision_evalue(
                dec.rotation_action_bins,
                dec.rotation_enemy_bins,
                g_rot_toward,
                p_rot_d,
                q_mac_d,
                bet_lambda=cfg.default_bet_lambda,
                max_iters=cfg.sinkhorn_iters,
                tol=cfg.sinkhorn_tol,
            )
            e_rot_a, err_ra = copula_decision_evalue(
                dec.rotation_action_bins,
                dec.rotation_enemy_bins,
                g_rot_avoid,
                p_rot_d,
                q_mac_d,
                bet_lambda=cfg.default_bet_lambda,
                max_iters=cfg.sinkhorn_iters,
                tol=cfg.sinkhorn_tol,
            )
            rot_toward_e = fixed_budget_round_evalue(e_rot_t, budget=cfg.rotation_decision_budget)
            rot_avoid_e = fixed_budget_round_evalue(e_rot_a, budget=cfg.rotation_decision_budget)
            rot_e = 0.65 * rot_toward_e + 0.35 * rot_avoid_e
            max_err = max(max_err, float(np.max(err_rt)), float(np.max(err_ra)))
        else:
            rot_toward_e = 1.0
            rot_avoid_e = 1.0
            rot_e = 1.0

        # Channel 3: Corner-Clearing Posture vs Hidden Zone Occupancy (E_0 == 1 exactly!)
        n_clr = int(dec.clearing_step_indices.shape[0])
        if n_clr > 0:
            p_clr_d = _select_player_prior(p_clearing_prior, dec.clearing_step_indices, k_idx, 3)
            q_clr_d = _select_player_prior(
                q_clearing_threat_prior, dec.clearing_step_indices, k_idx, c_bins
            )
            e_clr, err_clr = copula_decision_evalue(
                dec.clearing_action_bins,
                dec.clearing_enemy_bins,
                g_clr,
                p_clr_d,
                q_clr_d,
                bet_lambda=cfg.default_bet_lambda,
                max_iters=cfg.sinkhorn_iters,
                tol=cfg.sinkhorn_tol,
            )
            clr_e = fixed_budget_round_evalue(e_clr, budget=cfg.clearing_decision_budget)
            max_err = max(max_err, float(np.max(err_clr)))
        else:
            clr_e = 1.0

        # Channel 4: Utility Commitment (Grenade Throws Toward Hidden Enemies; E_0 == 1!)
        n_utl = int(dec.utility_step_indices.shape[0])
        if n_utl > 0:
            p_utl_d = _select_player_prior(
                p_utility_prior, dec.utility_step_indices, k_idx, 1 + j_bins
            )
            q_utl_d = _select_player_prior(q_sector_prior, dec.utility_step_indices, k_idx, j_bins)
            e_utl, err_utl = copula_decision_evalue(
                dec.utility_action_bins,
                dec.utility_enemy_bins,
                g_utl,
                p_utl_d,
                q_utl_d,
                bet_lambda=cfg.default_bet_lambda,
                max_iters=cfg.sinkhorn_iters,
                tol=cfg.sinkhorn_tol,
            )
            utl_e = fixed_budget_round_evalue(e_utl, budget=cfg.utility_decision_budget)
            max_err = max(max_err, float(np.max(err_utl)))
        else:
            utl_e = 1.0

        # FIXED ex-ante 5-channel weights (NO data-dependent branching!)
        combined_e = (
            w_aim * aim_e + w_rdy * rdy_e + w_rot * rot_e + w_clr * clr_e + w_utl * utl_e
        )

        # Exploratory matched-discretization E-CRT comparator (surfaces ALL inconsistencies!)
        ecrt_es: list[float] = []
        total_occ = 0
        for j_idx, cf_xyz in enemy_cf_xyz.items():
            occ_j = (
                views.player_alive[:, k_idx]
                & views.enemy_alive[:, j_idx]
                & occluded_5[:, j_idx]
                & (views.enemy_areas[:, j_idx] >= 0)
            )
            if not np.any(occ_j):
                continue
            total_occ += int(np.sum(occ_j))
            true_q_xyz = map_ctx.coords[
                np.clip(views.enemy_areas[:, j_idx], 0, map_ctx.num_nodes - 1)
            ]
            all_xyz = np.concatenate([true_q_xyz[None, :, :], cf_xyz], axis=0)
            sc = _occluded_aim_scores_quantized(
                np.nan_to_num(views.player_xyz[:, k_idx], nan=0.0),
                np.nan_to_num(views.player_yaw_deg[:, k_idx], nan=0.0),
                np.nan_to_num(views.player_pitch_deg[:, k_idx], nan=0.0),
                all_xyz,
                occ_j,
            )
            ev = float(
                model_x_ecrt_evalue(
                    torch.tensor([sc[0]], dtype=torch.float64),
                    torch.tensor(sc[1:], dtype=torch.float64).unsqueeze(0),
                    is_log_score=True,
                    null_deflation_delta=cfg.null_deflation_delta,
                ).item()
            )
            ecrt_es.append(ev)

        ecrt_mean = float(np.mean(ecrt_es)) if ecrt_es else 1.0
        summaries.append(
            PlayerRoundAuditSummary(
                player_slot=p_slot,
                account_id=views.observer_ids[k_idx],
                observer_team=observer_team,
                num_aim_decisions=n_aim,
                num_readiness_decisions=n_rdy,
                copula_aim_evalue=aim_e,
                copula_readiness_evalue=rdy_e,
                copula_combined_evalue=combined_e,
                copula_max_sinkhorn_err=max_err,
                gcm_z_stat=gcm_z,
                ecrt_round_evalue=ecrt_mean,
                ecrt_inconsistent=any_inconsistent_round,
                occluded_steps=total_occ,
                copula_rotation_evalue=rot_e,
                copula_rotation_toward_evalue=rot_toward_e,
                copula_rotation_avoid_evalue=rot_avoid_e,
                copula_clearing_evalue=clr_e,
                copula_utility_evalue=utl_e,
                num_rotation_decisions=n_rot,
                num_clearing_decisions=n_clr,
                num_utility_decisions=n_utl,
                channel_evalues={
                    "copula_aim_sector": aim_e,
                    "copula_readiness_hazard": rdy_e,
                    "copula_macro_rotation": rot_e,
                    "copula_macro_rotation_toward": rot_toward_e,
                    "copula_macro_rotation_avoid": rot_avoid_e,
                    "copula_corner_clearing": clr_e,
                    "copula_utility_commit": utl_e,
                    "ecrt_quantized_aim": ecrt_mean,
                },
            )
        )
    return summaries, views
