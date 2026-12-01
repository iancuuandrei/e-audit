"""End-to-end Server-Native Round Auditing Pipeline (Zero Pixels, <5 ms/round)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from e_audit.config import EAuditConfig
from e_audit.data.schema import CanonicalRound
from e_audit.eval.epistemic_audit import model_x_ecrt_evalue
from e_audit.models.schrodinger_bridge import NavMeshSchrodingerBridge
from e_audit.models.scorer import occluded_crosshair_alignment_score
from e_audit.physics.navmesh import NavGraph
from e_audit.physics.sensor_envelope import PhysicalSensorEnvelope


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
    seed: int = 42,
) -> RoundAuditResult:
    """Audit `player_slot` against hidden `target_enemy_slot` using NavMesh Model-X E-CRT.

    Steps:
      1. Build Team-Union Feynman-Kac potentials V_t(x; O_t^team) via PhysicalSensorEnvelope.
      2. Run C++20-accelerated NavMesh Twisted Reflected Schrodinger Bridge to sample M
         exchangeable counterfactual hidden trajectories W_tilde^{(1..M)} consistent with O_team.
      3. Evaluate zero-parameter occluded crosshair alignment (masked strictly to occluded ticks!)
         on [W_true, W_tilde^{(1..M)}].
      4. Compute exact finite-sample Model-X E-CRT e-value E_r (E_{H0}[E_r] == 1).
    """
    steps = rnd.num_steps
    envelope = PhysicalSensorEnvelope(cfg)
    team_id = int(rnd.team_num[player_slot])
    teammate_idx = np.where(rnd.team_num == team_id)[0]

    if potentials is None:
        empty_sound = np.zeros((0, 3), dtype=np.float32)
        step_sounds: list[tuple[NDArray[np.float32], list[str]]] = []
        e_alive = rnd.alive[:, target_enemy_slot]
        e_fire = rnd.is_firing[:, target_enemy_slot]
        e_foot = rnd.is_footstep[:, target_enemy_slot]
        e_pos = rnd.positions[:, target_enemy_slot]
        for t in range(steps):
            if bool(e_alive[t]) and bool(e_fire[t]):
                step_sounds.append((e_pos[t : t + 1], ["gunshot"]))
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
        )
    else:
        pot = potentials

    bridge = NavMeshSchrodingerBridge(graph, stay_prob=cfg.stay_prob_walk)
    _cf_nodes, cf_xyz, _log_gamma = bridge.sample_counterfactual_trajectories(
        pot,
        num_samples=cfg.num_counterfactuals,
        pin_nodes=pin_nodes,
        seed=seed,
    )

    true_xyz = rnd.positions[:, target_enemy_slot, :]  # (T, 3)
    all_trajs = np.concatenate([true_xyz[None, :, :], cf_xyz], axis=0)  # (1 + M, T, 3)

    if occluded_mask is None:
        occ = rnd.alive[:, player_slot] & rnd.alive[:, target_enemy_slot]
    else:
        occ = occluded_mask & rnd.alive[:, player_slot] & rnd.alive[:, target_enemy_slot]

    scores = occluded_crosshair_alignment_score(
        rnd.positions[:, player_slot, :],
        rnd.yaws_deg[:, player_slot],
        rnd.pitches_deg[:, player_slot],
        all_trajs,
        occ,
    )

    s_true = torch.tensor([[scores[0]]], dtype=torch.float64)
    s_cf = torch.tensor(scores[1:], dtype=torch.float64).view(1, 1, -1)
    e_val = float(
        model_x_ecrt_evalue(
            s_true,
            s_cf,
            is_log_score=True,
            null_deflation_delta=cfg.null_deflation_delta,
        ).item()
    )
    return RoundAuditResult(
        player_slot=player_slot,
        target_enemy_slot=target_enemy_slot,
        true_alignment_score=float(scores[0]),
        counterfactual_mean_score=float(np.mean(scores[1:])),
        round_evalue=e_val,
        occluded_steps=int(np.sum(occ)),
        counterfactual_xyz=cf_xyz,
    )
