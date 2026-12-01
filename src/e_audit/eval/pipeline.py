"""End-to-end Server-Native Round Auditing Pipeline (Zero Pixels, ~1-2 ms/round in C++20)."""

from __future__ import annotations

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
            channel_evalues={"occluded_aim": 1.0},
        )
    envelope = PhysicalSensorEnvelope(cfg)
    team_id = int(rnd.team_num[player_slot])
    teammate_idx = np.where(rnd.team_num == team_id)[0]

    if potentials is None:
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
        e_pos = rnd.positions[:, target_enemy_slot]
        for t in range(steps):
            if bool(e_alive[t]) and bool(e_fire[t]):
                kind = "gunshot_silenced" if bool(e_sil[t]) else "gunshot"
                step_sounds.append((e_pos[t : t + 1], [kind]))
            elif bool(e_alive[t]) and bool(e_foot[t]):
                step_sounds.append((e_pos[t : t + 1], ["footstep"]))
            else:
                step_sounds.append((empty_sound, []))
        pot = envelope.team_potentials_round(
            graph.coords,
            rnd.positions[:, teammate_idx, :],
            rnd.yaws_deg[:, teammate_idx],
            rnd.alive[:, teammate_idx],
            rnd.flash_duration[:, teammate_idx],
            rnd.smoke_centers,
            step_sounds=step_sounds,
            pvs_any_bits=pvs_any_bits,
            team_pitches_deg=rnd.pitches_deg[:, teammate_idx] if pvs_any_bits is not None else None,
            team_duck=rnd.duck_amount[:, teammate_idx] if rnd.duck_amount is not None else None,
            he_centers_per_step=rnd.he_centers,
        )
    else:
        pot = potentials

    bridge = NavMeshSchrodingerBridge(graph, stay_prob=cfg.stay_prob_walk)
    cf_nodes, cf_xyz, _log_gamma = bridge.sample_counterfactual_trajectories(
        pot,
        num_samples=cfg.num_counterfactuals,
        pin_nodes=pin_nodes,
        causal_only=causal_only,
        solver="rabiner",
        seed=seed,
    )

    true_xyz = rnd.positions[:, target_enemy_slot, :]  # (T, 3)
    all_trajs = np.concatenate([true_xyz[None, :, :], cf_xyz], axis=0)  # (1 + M, T, 3)

    if occluded_mask is None:
        occ = rnd.alive[:, player_slot] & rnd.alive[:, target_enemy_slot]
    else:
        occ = occluded_mask & rnd.alive[:, player_slot] & rnd.alive[:, target_enemy_slot]

    def _to_evalue(score_vec: NDArray[np.float64], *, z_standardize: bool = False) -> float:
        vec = score_vec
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
        p_nodes = graph.nearest_nodes(rnd.positions[:, player_slot, :])
        true_e_nodes = graph.nearest_nodes(true_xyz)
        all_nodes = np.concatenate([true_e_nodes[None, :], cf_nodes], axis=0)
        vel_xy = np.hypot(
            rnd.velocities[:, player_slot, 0], rnd.velocities[:, player_slot, 1]
        ).astype(np.float32)
        vuln_all = compute_vulnerability_weights(rnd.weapon_class, rnd.is_reloading, steps)
        p_vuln = vuln_all[:, player_slot]
        side_sign = 1.0 if team_id == 3 else -1.0
        apsp = steam_audio.apsp_dist if steam_audio is not None else None

        scores_4ch = dma_multimodal_scores_native(
            rnd.positions[:, player_slot, :],
            p_nodes,
            vel_xy,
            rnd.yaws_deg[:, player_slot],
            rnd.pitches_deg[:, player_slot],
            p_vuln,
            all_trajs,
            all_nodes,
            occ,
            site_affinity=site_affinity,
            apsp_dist=apsp,
            num_nodes=graph.num_nodes,
            side_sign=side_sign,
        )
        assert scores_4ch is not None
        scores = scores_4ch[:, 0]
        channel_es["occluded_aim"] = _to_evalue(scores_4ch[:, 0], z_standardize=True)
        channel_es["vuln_ttc"] = _to_evalue(scores_4ch[:, 1], z_standardize=True)
        channel_es["asym_clear"] = _to_evalue(scores_4ch[:, 2], z_standardize=True)
        channel_es["macro_rot"] = _to_evalue(scores_4ch[:, 3], z_standardize=True)
        if steam_audio is not None:
            portal_sc = steam_audio.portal_direction_contrast_score(
                rnd.positions[:, player_slot, :],
                p_nodes,
                rnd.yaws_deg[:, player_slot],
                rnd.pitches_deg[:, player_slot],
                all_trajs,
                all_nodes,
                occ,
            )
            channel_es["steam_audio_portal"] = _to_evalue(portal_sc, z_standardize=True)
        # Vovk-Wang admissible convex average across all active channels
        e_val = float(np.mean(list(channel_es.values())))
    else:
        scores = occluded_crosshair_alignment_score(
            rnd.positions[:, player_slot, :],
            rnd.yaws_deg[:, player_slot],
            rnd.pitches_deg[:, player_slot],
            all_trajs,
            occ,
        )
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
