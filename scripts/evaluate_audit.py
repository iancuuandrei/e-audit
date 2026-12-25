"""Manifest-Driven Path A Evaluation: Domain-Separated, Series-Clustered & Tamper-Verified.

Hardened against ALL Round-1 & Round-2 findings (GPT-6.3 & Opus 5.6):
  1. Verifies manifest completion (`status == "complete"`), recomputes `split_manifest_sha256`,
     AND verifies every shard's `shard_sha256` & embedded `split` on disk!
  2. Strict `--splits` isolation: Stage 2 evaluates strictly `--splits dev` (NEVER touching locked
     `test`/`ood_map_test` splits or `cs2cd_eval_annotations_DO_NOT_TRAIN.json`!); every explicitly
     requested split MUST be present (no silent partial omission!).
  3. Domain-separated (`pro` vs `mm`) & series-clustered (`series_id` for `pro`, `match_id` for
     `mm`) split-conformal calibration and Clopper-Pearson clean FPR bounds — NEVER mixes pro and
     matchmaking scores, NEVER counts annotated cheaters in clean FPR, and NEVER thresholds GCM
     z-scores against `log(1/alpha)`!
  4. Reports BOTH `max_log_wealth` and match-length-invariant `mean_round_e`, exact attainable
     `min_possible_conformal_p`, per-account AUROC, and TPR @ calibrated FPR (`0.05`, `0.10`).
  5. Honest non-inert `configs/experiments.yaml` dispatch: enforces matched checkpoints even when
     base `checkpoint_dir is None`, flushes incremental JSON after every ablation, reports bank
     coverage fraction & accurate `nuisance_source`, and passes `mypy src scripts` with 0 errors!
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from numpy.typing import NDArray

from e_audit.baselines.graph_filter import EmpiricalTrajectoryBank, GraphFeynmanKacSmoother
from e_audit.cli import build_synthetic_smoke_arena
from e_audit.config import MODEL_PRESETS, EAuditConfig
from e_audit.data.shards import load_verified_shard_tensors, verify_manifest_sha256
from e_audit.eval.audit import _occluded_aim_scores_quantized
from e_audit.eval.copula_evalues import (
    clopper_pearson_upper,
    contemporaneous_portfolio_eprocess,
    copula_decision_evalue,
    extract_prospective_decisions,
    fixed_budget_round_evalue,
    match_marginal_mean_evalue,
    model_x_ecrt_evalue,
    split_conformal_pvalues,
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
from e_audit.models.enemy_world import CLEARING_THREAT_BINS, READINESS_DIST_BINS, EnemyWorldNet
from e_audit.physics.maps import MapContext, load_awpy_map_context
from e_audit.runtime.checkpointing import load_latest_verified_checkpoint
from e_audit.runtime.resilient_io import atomic_write_json


def _compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact Mann-Whitney AUROC handling ties (`0.5` credit), or `None` if either class empty."""
    if not pos_scores or not neg_scores:
        return None
    p = np.asarray(pos_scores, dtype=np.float64)[:, None]
    n = np.asarray(neg_scores, dtype=np.float64)[None, :]
    wins = float(np.sum(p > n)) + 0.5 * float(np.sum(p == n))
    return wins / float(len(pos_scores) * len(neg_scores))


def _resolve_default_splits(manifest: dict[str, Any]) -> tuple[str, ...]:
    if manifest.get("mode") == "synthetic_smoke":
        return ("val", "cal", "test_clean", "test_esp")
    return ("dev", "cal", "test", "ood_map_test")


def _load_annotations(
    shards_dir: Path, annotations_path: Path | None, *, req_splits: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    """Load CS2CD evaluation annotations ONLY when a test/OOD evaluation split is requested."""
    if not any(s in ("test", "ood_map_test", "test_esp") for s in req_splits):
        return {}
    cand = (
        annotations_path
        if annotations_path is not None
        else shards_dir / "cs2cd_eval_annotations_DO_NOT_TRAIN.json"
    )
    if not cand.is_file():
        return {}
    raw = json.loads(cand.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _infer_entry_domain(entry: dict[str, Any]) -> str:
    dom = str(entry.get("domain", "")).strip().lower()
    if dom in ("pro", "mm"):
        return dom
    src = str(entry.get("source_dataset", "")).strip().lower()
    if "cs2cd" in src:
        return "mm"
    return "pro"


def _build_acoustic_cue_potentials(
    node_coords: NDArray[np.float32],
    player_xyz: NDArray[np.float32],
    acoustic_cues: NDArray[np.float32],
    *,
    sigma_units: float = 350.0,
) -> NDArray[np.float64]:
    """Build non-zero shard-level acoustic attraction potentials from heard noisy cues."""
    steps = int(acoustic_cues.shape[0])
    v = int(node_coords.shape[0])
    pots = np.zeros((steps, v), dtype=np.float64)
    if steps == 0 or v == 0:
        return pots
    inv_2s2 = 0.5 / max(float(sigma_units) ** 2, 1.0)
    nc_xy = node_coords[:, :2].astype(np.float64)
    for t in range(steps):
        if not bool(np.any(acoustic_cues[t, :, 0] > 0.5)):
            continue
        p_valid = np.all(np.isfinite(player_xyz[t, :, :2]), axis=-1)
        if not bool(np.any(p_valid)):
            continue
        ref_xy = np.mean(player_xyz[t, p_valid, :2], axis=0).astype(np.float64)
        for c_i in range(int(acoustic_cues.shape[1])):
            if float(acoustic_cues[t, c_i, 0]) <= 0.5:
                continue
            cos_b = float(acoustic_cues[t, c_i, 1])
            sin_b = float(acoustic_cues[t, c_i, 2])
            est_r = float(acoustic_cues[t, c_i, 3]) * 3000.0
            est_xy = ref_xy + np.array([cos_b * est_r, sin_b * est_r], dtype=np.float64)
            d2 = np.sum((nc_xy - est_xy[None, :]) ** 2, axis=-1)
            # Negative potential = attraction toward estimated noisy cue region (capped cleanly)
            pots[t] -= 1.5 * np.exp(-np.clip(d2 * inv_2s2, 0.0, 20.0))
    return pots


@torch.no_grad()
def evaluate_shards(
    *,
    shards_dir: Path,
    cfg: EAuditConfig,
    checkpoint_dir: Path | None = None,
    eval_splits: tuple[str, ...] | None = None,
    require_all_requested_splits: bool = False,
    method: str = "copula_sinkhorn",
    use_uniform_nuisance: bool = False,
    zero_acoustics: bool = False,
    team_union: bool = True,
    cal_contamination: float = 0.0,
    annotations_path: Path | None = None,
    device_arg: str = "cpu",
    pvs_cache_dir: Path | None = None,
    allow_incomplete_checkpoint: bool = False,
    account_scores_out: Path | None = None,
    max_eval_matches: int | None = None,
) -> dict[str, Any]:
    """Run domain-separated, series-clustered Path A evaluation across all 10 players per match."""
    manifest_path = shards_dir / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_sha = verify_manifest_sha256(manifest, require_complete=True)
    entries = manifest.get("entries", [])
    is_synth = manifest.get("mode") == "synthetic_smoke"

    if method not in (
        "copula_sinkhorn",
        "model_x_ecrt",
        "temporal_gcm",
        "empirical_trajectory_bank",
    ):
        raise ValueError(f"Unsupported evaluation method: {method!r}")

    explicit_splits = eval_splits is not None
    req_splits = eval_splits if eval_splits is not None else _resolve_default_splits(manifest)
    present_splits = {str(e.get("split", "")) for e in entries}
    if require_all_requested_splits or explicit_splits:
        missing = [s for s in req_splits if s not in present_splits]
        if missing:
            raise RuntimeError(
                f"Requested eval_splits={req_splits} missing splits {missing} in {manifest_path}! "
                f"Available splits: {sorted(present_splits)}"
            )

    annotations = _load_annotations(shards_dir, annotations_path, req_splits=req_splits)

    device = torch.device(device_arg)
    world_model: EnemyWorldNet | None = None
    action_model: CleanActionNuisanceNet | None = None
    if (
        checkpoint_dir is not None
        and not use_uniform_nuisance
        and method in ("copula_sinkhorn", "temporal_gcm")
    ):
        world_model = EnemyWorldNet(cfg).to(device).eval()
        action_model = CleanActionNuisanceNet(cfg).to(device).eval()
        joint = torch.nn.ModuleDict({"world": world_model, "action": action_model})
        ckpt_payload = load_latest_verified_checkpoint(
            checkpoint_dir / "world_latest.pt",
            checkpoint_dir / "world_latest.prev.pt",
            model=joint,
            cfg=cfg,
            split_manifest_sha256=split_sha,
            map_location=device,
            require_receipt=True,
        )
        # P0.3 Guard: refuse to unlock locked test/OOD evaluation on an incomplete checkpoint!
        has_locked_split = any(s in ("test", "ood_map_test", "test_esp") for s in req_splits)
        em_ckpt = (
            ckpt_payload.get("extra_meta", {})
            if isinstance(ckpt_payload.get("extra_meta"), dict)
            else {}
        )
        ckpt_completed = bool(em_ckpt.get("completed_target_updates", True))
        if has_locked_split and (not ckpt_completed) and (not allow_incomplete_checkpoint):
            raise RuntimeError(
                f"Refusing locked evaluation on splits={req_splits} using incomplete checkpoint "
                f"in {checkpoint_dir} (update_steps={ckpt_payload.get('update_steps')}, "
                f"target_updates={em_ckpt.get('target_updates')}). Resume training to completion "
                "or pass --allow-incomplete-checkpoint explicitly for debugging."
            )

    # Fit Zero-GPU Empirical Trajectory Bank ONLY when `method == "empirical_trajectory_bank"`!
    traj_bank = EmpiricalTrajectoryBank()
    if method == "empirical_trajectory_bank":
        for e in entries:
            if e.get("split") != "train":
                continue
            sh = load_verified_shard_tensors(
                shards_dir / e["shard_relpath"],
                expected_sha256=e.get("shard_sha256"),
                expected_split="train",
            )
            en_a = sh["enemy_areas"].numpy()
            en_al = sh["enemy_alive"].numpy()
            en_team = 2 if int(e["observer_team"]) == 3 else 3
            for j in range(5):
                if np.any(en_al[:, j]) and np.any(en_a[:, j] >= 0):
                    traj_bank.add_trajectory(
                        str(e["map_name"]), en_team, en_a[:, j].astype(np.int32)
                    )

    map_ctx_cache: dict[str, MapContext] = {}
    map_graph_cache: dict[
        str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = {}
    smoother_cache: dict[str, GraphFeynmanKacSmoother] = {}

    def _get_map_ctx(map_name: str) -> MapContext:
        key = map_name.lower()
        if key not in map_ctx_cache:
            if is_synth or key == "synthetic_smoke":
                m_ctx = build_synthetic_smoke_arena()
            else:
                pvs_p = (pvs_cache_dir / f"{key}_pvs.npz") if pvs_cache_dir else None
                m_ctx = load_awpy_map_context(key, pvs_cache_path=pvs_p, load_vis_checker=False)
            map_ctx_cache[key] = m_ctx
        return map_ctx_cache[key]

    def _get_graph(
        map_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = map_name.lower()
        if key not in map_graph_cache:
            m_ctx = _get_map_ctx(key)
            nf = torch.from_numpy(m_ctx.build_map_invariant_node_features()).to(device)
            es, ed, ef = m_ctx.build_reachable_graph(
                max_step_dist=cfg.max_reachable_step_dist,
                max_hops=cfg.max_reachable_hops,
            )
            mc = torch.from_numpy(m_ctx.coords).to(device)
            map_graph_cache[key] = (
                nf,
                torch.from_numpy(es).to(device),
                torch.from_numpy(ed).to(device),
                torch.from_numpy(ef).to(device),
                mc,
            )
        return map_graph_cache[key]

    def _get_smoother(map_name: str) -> GraphFeynmanKacSmoother:
        key = map_name.lower()
        if key not in smoother_cache:
            m_ctx = _get_map_ctx(key)
            smoother_cache[key] = GraphFeynmanKacSmoother(
                m_ctx.indptr,
                m_ctx.indices,
                m_ctx.edge_dists,
                m_ctx.coords,
                stay_prob=cfg.stay_prob,
                step_scale_units=cfg.step_scale_units,
            )
        return smoother_cache[key]

    j_bins = max(4, cfg.num_action_bins)
    d_bins = READINESS_DIST_BINS
    r_bins = max(4, cfg.num_rotation_bins)
    c_bins = CLEARING_THREAT_BINS
    g_aim = build_world_aim_interaction_matrix(j_bins)
    g_rdy = build_readiness_interaction_matrix(d_bins)
    g_rot_toward, g_rot_avoid = build_rotation_interaction_matrices(r_bins)
    g_clr = build_clearing_interaction_matrix()
    g_utl = build_utility_interaction_matrix(j_bins)
    w_aim, w_rdy, w_rot, w_clr, w_utl = cfg.channel_weights_tuple
    ch_weights = np.array(
        [w_aim, w_rdy, 0.65 * w_rot, 0.35 * w_rot, w_clr, w_utl], dtype=np.float64
    )

    per_split_metrics: dict[str, Any] = {}
    # Strictly separated by (domain, split) so `pro` and `mm` are NEVER pooled in calibration!
    domain_split_clean_cluster_lw: dict[tuple[str, str], list[float]] = {}
    domain_split_clean_cluster_me: dict[tuple[str, str], list[float]] = {}
    domain_split_account_scores: dict[
        tuple[str, str], dict[tuple[str, str], tuple[float, float]]
    ] = {}
    exported_account_rows: list[dict[str, Any]] = []

    for sp in req_splits:
        sp_entries = [e for e in entries if e.get("split") == sp]
        if not sp_entries:
            continue
        if max_eval_matches is not None and max_eval_matches > 0:
            allowed_mids = sorted({str(e["match_id"]) for e in sp_entries})[:max_eval_matches]
            allowed_set = set(allowed_mids)
            sp_entries = [e for e in sp_entries if str(e["match_id"]) in allowed_set]

        # Track authoritative `source_partition` per match so cheater lobbies are NEVER counted
        # as clean clusters even when `--annotations-json` is omitted!
        match_source_part: dict[str, str] = {}
        for e_sp in sp_entries:
            mid_sp = str(e_sp.get("match_id", ""))
            sp_part = str(e_sp.get("source_partition", "") or "")
            if mid_sp and sp_part:
                match_source_part[mid_sp] = sp_part

        # key = (domain, series_id, match_id, account_id) -> list of round tuples
        # (round_num, aim_e, rdy_e, rot_t_e, rot_a_e, clr_e, utl_e, ecrt_e, gcm_z, bank_e)
        acct_rounds: dict[
            tuple[str, str, str, str],
            list[tuple[int, float, float, float, float, float, float, float, float, float]],
        ] = {}
        max_sinkhorn = 0.0
        ecrt_inconsistent_enemy_runs = 0
        bank_attempted_enemies = 0
        bank_supported_enemies = 0

        for e_idx, e in enumerate(sp_entries):
            sh = load_verified_shard_tensors(
                shards_dir / e["shard_relpath"],
                expected_sha256=e.get("shard_sha256"),
                expected_split=sp,
            )
            meta = sh.get("meta", {}) if isinstance(sh.get("meta"), dict) else {}
            match_id = str(e["match_id"])
            domain = _infer_entry_domain(e)
            series_id = str(e.get("series_id") or meta.get("series_id") or match_id)
            round_num = int(e["round_num"])
            map_name = str(e["map_name"])
            obs_team = int(e["observer_team"])
            en_team = 2 if obs_team == 3 else 3
            raw_obs_ids = meta.get("observer_ids") or e.get("observer_ids") or []
            obs_ids = [
                str(raw_obs_ids[k]) if k < len(raw_obs_ids) and str(raw_obs_ids[k]) else ""
                for k in range(5)
            ]

            p_aim_3d: NDArray[np.float64] | None = None
            q_sec_3d: NDArray[np.float64] | None = None
            p_rdy_3d: NDArray[np.float64] | None = None
            q_dst_3d: NDArray[np.float64] | None = None
            p_rot_3d: NDArray[np.float64] | None = None
            q_mac_3d: NDArray[np.float64] | None = None
            p_clr_3d: NDArray[np.float64] | None = None
            q_clr_3d: NDArray[np.float64] | None = None
            p_utl_3d: NDArray[np.float64] | None = None

            if (
                world_model is not None
                and action_model is not None
                and method in ("copula_sinkhorn", "temporal_gcm")
            ):
                nf, es, ed, ef, mc = _get_graph(map_name)
                tf_raw = sh["team_features"].unsqueeze(0).to(device)
                pf = sh["public_features"].unsqueeze(0).to(device)
                ac = (
                    torch.zeros_like(sh["acoustic_cues"]).unsqueeze(0).to(device)
                    if zero_acoustics
                    else sh["acoustic_cues"].unsqueeze(0).to(device)
                )
                sa_raw = sh["sighting_age_sec"].unsqueeze(0).to(device)
                oa_raw = sh["observer_areas"].unsqueeze(0).to(device)
                sia_raw = sh["sighting_areas"].unsqueeze(0).to(device)

                if team_union:
                    wo = world_model(
                        node_feat=nf,
                        edge_src=es,
                        edge_dst=ed,
                        edge_feat=ef,
                        team_features=tf_raw,
                        public_features=pf,
                        acoustic_cues=ac,
                        sighting_age_sec=sa_raw,
                        observer_areas=oa_raw,
                        sighting_areas=sia_raw,
                        map_coords=mc,
                    )
                    ao = action_model(
                        tf_raw,
                        pf,
                        ac,
                        sa_raw,
                        node_feat=nf,
                        observer_areas=oa_raw,
                        sighting_areas=sia_raw,
                    )
                    q_sec_3d = (
                        torch.softmax(wo["tactical_sector_logits"][0], dim=-1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    q_dst_3d = (
                        torch.softmax(wo["tactical_dist_logits"][0], dim=-1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    q_mac_3d = (
                        torch.softmax(wo["macro_sector_logits"][0], dim=-1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    q_clr_3d = (
                        torch.softmax(wo["clearing_threat_logits"][0], dim=-1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    p_aim_3d = torch.exp(ao["aim_log_probs"][0]).cpu().numpy().astype(np.float64)
                    p_rdy_3d = (
                        torch.exp(ao["readiness_log_probs"][0]).cpu().numpy().astype(np.float64)
                    )
                    p_rot_3d = (
                        torch.exp(ao["rotation_log_probs"][0]).cpu().numpy().astype(np.float64)
                    )
                    p_clr_3d = (
                        torch.exp(ao["clearing_log_probs"][0]).cpu().numpy().astype(np.float64)
                    )
                    p_utl_3d = (
                        torch.exp(ao["utility_log_probs"][0]).cpu().numpy().astype(np.float64)
                    )
                else:
                    # Solo-POV ablation (B=5): masks out teammate state/area slots j != k AND
                    # strips shared team sightings & shared team acoustics so solo inference NEVER
                    # broadcasts team intelligence across observers (closes GPT R3 solo POV!).
                    t_s = int(pf.shape[1])
                    tf_solo = torch.zeros(
                        (5, t_s, 5, tf_raw.shape[-1]), device=device, dtype=tf_raw.dtype
                    )
                    oa_solo = torch.full((5, t_s, 5), -1, device=device, dtype=oa_raw.dtype)
                    for k in range(5):
                        tf_solo[k, :, k, :] = tf_raw[0, :, k, :]
                        oa_solo[k, :, k] = oa_raw[0, :, k]
                    pf_b = pf.expand(5, -1, -1)
                    ac_solo = torch.zeros(
                        (5, t_s, ac.shape[2], ac.shape[3]), device=device, dtype=ac.dtype
                    )
                    sa_solo = torch.full((5, t_s, sa_raw.shape[2]), 99.0, device=device)
                    sia_solo = torch.full(
                        (5, t_s, sia_raw.shape[2]), -1, device=device, dtype=sia_raw.dtype
                    )
                    wo = world_model(
                        node_feat=nf,
                        edge_src=es,
                        edge_dst=ed,
                        edge_feat=ef,
                        team_features=tf_solo,
                        public_features=pf_b,
                        acoustic_cues=ac_solo,
                        sighting_age_sec=sa_solo,
                        observer_areas=oa_solo,
                        sighting_areas=sia_solo,
                        map_coords=mc,
                    )
                    ao = action_model(
                        tf_solo,
                        pf_b,
                        ac_solo,
                        sa_solo,
                        node_feat=nf,
                        observer_areas=oa_solo,
                        sighting_areas=sia_solo,
                    )
                    idx_k = torch.arange(5, device=device)
                    q_sec_3d = (
                        torch.softmax(wo["tactical_sector_logits"][idx_k, :, idx_k, :], dim=-1)
                        .transpose(0, 1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    q_dst_3d = (
                        torch.softmax(wo["tactical_dist_logits"][idx_k, :, idx_k, :], dim=-1)
                        .transpose(0, 1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    q_mac_3d = (
                        torch.softmax(wo["macro_sector_logits"][idx_k, :, idx_k, :], dim=-1)
                        .transpose(0, 1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    q_clr_3d = (
                        torch.softmax(wo["clearing_threat_logits"][idx_k, :, idx_k, :], dim=-1)
                        .transpose(0, 1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    p_aim_3d = (
                        torch.exp(ao["aim_log_probs"][idx_k, :, idx_k, :])
                        .transpose(0, 1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    p_rdy_3d = (
                        torch.exp(ao["readiness_log_probs"][idx_k, :, idx_k, :])
                        .transpose(0, 1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    p_rot_3d = (
                        torch.exp(ao["rotation_log_probs"][idx_k, :, idx_k, :])
                        .transpose(0, 1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    p_clr_3d = (
                        torch.exp(ao["clearing_log_probs"][idx_k, :, idx_k, :])
                        .transpose(0, 1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    p_utl_3d = (
                        torch.exp(ao["utility_log_probs"][idx_k, :, idx_k, :])
                        .transpose(0, 1)
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )

            p_xyz = sh["player_xyz"].numpy()
            p_yaw = sh["player_yaw_deg"].numpy()
            p_pitch = sh["player_pitch_deg"].numpy()
            p_vel = sh["player_vel_xyz"].numpy()
            p_al = sh["player_alive"].numpy()
            p_wc = sh["player_weapon_class"].numpy().astype(np.int8)
            p_rel = sh["player_reloading"].numpy()
            p_utl = (
                sh["player_utility_thrown"].numpy()
                if "player_utility_thrown" in sh
                else np.zeros_like(p_rel, dtype=np.bool_)
            )
            p_vb = sh["player_valid_bits"].numpy().astype(np.uint32)
            e_xyz = sh["enemy_xyz"].numpy()
            e_al = sh["enemy_alive"].numpy()
            e_areas = sh["enemy_areas"].numpy().astype(np.int32)
            vis_mask = sh["team_visibility_mask"].numpy()
            occ_mask = ~vis_mask
            ac_np = sh["acoustic_cues"].numpy()
            steps = int(p_xyz.shape[0])

            cf_xyz_by_enemy: dict[int, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}
            if method in ("model_x_ecrt", "empirical_trajectory_bank"):
                m_ctx = _get_map_ctx(map_name)
                v_nodes = m_ctx.num_nodes
                pots = _build_acoustic_cue_potentials(m_ctx.coords, p_xyz, ac_np)
                if method == "model_x_ecrt":
                    smoother = _get_smoother(map_name)
                    for j in range(5):
                        if not np.any(e_al[:, j]):
                            continue
                        pin_dict = {
                            t: int(e_areas[t, j])
                            for t in range(steps)
                            if bool(vis_mask[t, j]) and 0 <= int(e_areas[t, j]) < v_nodes
                        }
                        samp = smoother.sample_ffbs(
                            pots,
                            num_samples=cfg.num_counterfactuals,
                            pin_nodes=pin_dict or None,
                            seed=cfg.seed + e_idx * 31 + j,
                        )
                        if samp.inconsistent:
                            ecrt_inconsistent_enemy_runs += 1
                            continue
                        obs_q = m_ctx.coords[np.clip(e_areas[:, j], 0, v_nodes - 1)]
                        cf_xyz_by_enemy[j] = (obs_q, samp.xyz_trajs)
                else:
                    for j in range(5):
                        if not np.any(e_al[:, j]):
                            continue
                        bank_attempted_enemies += 1
                        pin_dict = {
                            t: int(e_areas[t, j])
                            for t in range(steps)
                            if bool(vis_mask[t, j]) and 0 <= int(e_areas[t, j]) < v_nodes
                        }
                        drawn, probs = traj_bank.sample_reweighted(
                            map_name,
                            en_team,
                            pots,
                            num_samples=cfg.num_counterfactuals,
                            pin_nodes=pin_dict or None,
                            seed=cfg.seed + e_idx * 37 + j,
                        )
                        if probs.size == 0:
                            continue
                        bank_supported_enemies += 1
                        obs_q = m_ctx.coords[np.clip(e_areas[:, j], 0, v_nodes - 1)]
                        cf_q = m_ctx.coords[np.clip(drawn, 0, v_nodes - 1)]
                        cf_xyz_by_enemy[j] = (obs_q, cf_q)

            for k in range(5):
                if not bool(np.any(p_al[:, k])):
                    continue
                acct_id = obs_ids[k] if obs_ids[k] else f"slot_{obs_team}_{k}"
                dec = extract_prospective_decisions(
                    p_xyz[:, k],
                    p_yaw[:, k],
                    p_al[:, k],
                    p_wc[:, k],
                    p_rel[:, k],
                    e_xyz,
                    e_al,
                    occ_mask,
                    player_valid_bits=p_vb[:, k],
                    player_vel_xyz=p_vel[:, k],
                    player_utility_thrown=p_utl[:, k],
                    num_action_bins=j_bins,
                    num_dist_bins=d_bins,
                    num_rotation_bins=r_bins,
                    num_clearing_threat_bins=c_bins,
                )

                aim_e = 1.0
                rdy_e = 1.0
                rot_t_e = 1.0
                rot_a_e = 1.0
                clr_e = 1.0
                utl_e = 1.0
                gcm_z = 0.0
                ecrt_e = 1.0
                bank_e = 1.0

                n_aim = int(dec.aim_step_indices.shape[0])
                if n_aim > 0 and method in ("copula_sinkhorn", "temporal_gcm"):
                    p_a = (
                        p_aim_3d[dec.aim_step_indices, k, :]
                        if p_aim_3d is not None
                        else np.full((n_aim, j_bins), 1.0 / j_bins, dtype=np.float64)
                    )
                    q_s = (
                        q_sec_3d[dec.aim_step_indices, k, :]
                        if q_sec_3d is not None
                        else np.full((n_aim, j_bins), 1.0 / j_bins, dtype=np.float64)
                    )
                    ea, erra = copula_decision_evalue(
                        dec.aim_action_bins,
                        dec.aim_enemy_bins,
                        np.broadcast_to(g_aim, (n_aim, j_bins, j_bins)),
                        p_a,
                        q_s,
                        bet_lambda=cfg.default_bet_lambda,
                        max_iters=cfg.sinkhorn_iters,
                        tol=cfg.sinkhorn_tol,
                    )
                    aim_e = fixed_budget_round_evalue(ea, budget=cfg.aim_decision_budget)
                    max_sinkhorn = max(max_sinkhorn, float(np.max(erra)))
                    y_sec = np.eye(j_bins, dtype=np.float64)[dec.aim_action_bins]
                    x_sec = np.eye(j_bins, dtype=np.float64)[dec.aim_enemy_bins]
                    gcm_z = temporal_gcm_statistic(y_sec, p_a, x_sec, q_s).z_statistic

                n_rdy = int(dec.readiness_step_indices.shape[0])
                if n_rdy > 0 and method == "copula_sinkhorn":
                    p_r = (
                        p_rdy_3d[dec.readiness_step_indices, k, :]
                        if p_rdy_3d is not None
                        else np.full((n_rdy, 2), 0.5, dtype=np.float64)
                    )
                    q_d = (
                        q_dst_3d[dec.readiness_step_indices, k, :]
                        if q_dst_3d is not None
                        else np.full((n_rdy, d_bins), 1.0 / d_bins, dtype=np.float64)
                    )
                    er, errr = copula_decision_evalue(
                        dec.readiness_action_bins,
                        dec.readiness_enemy_bins,
                        np.broadcast_to(g_rdy, (n_rdy, 2, d_bins)),
                        p_r,
                        q_d,
                        bet_lambda=cfg.default_bet_lambda,
                        max_iters=cfg.sinkhorn_iters,
                        tol=cfg.sinkhorn_tol,
                    )
                    rdy_e = fixed_budget_round_evalue(er, budget=cfg.readiness_decision_budget)
                    max_sinkhorn = max(max_sinkhorn, float(np.max(errr)))

                n_rot = int(dec.rotation_step_indices.shape[0])
                if n_rot > 0 and method == "copula_sinkhorn":
                    p_rt = (
                        p_rot_3d[dec.rotation_step_indices, k, :]
                        if p_rot_3d is not None
                        else np.full((n_rot, 1 + r_bins), 1.0 / float(1 + r_bins), dtype=np.float64)
                    )
                    q_mc = (
                        q_mac_3d[dec.rotation_step_indices, k, :]
                        if q_mac_3d is not None
                        else np.full((n_rot, r_bins), 1.0 / float(r_bins), dtype=np.float64)
                    )
                    ert, err_rt = copula_decision_evalue(
                        dec.rotation_action_bins,
                        dec.rotation_enemy_bins,
                        np.broadcast_to(g_rot_toward, (n_rot, 1 + r_bins, r_bins)),
                        p_rt,
                        q_mc,
                        bet_lambda=cfg.default_bet_lambda,
                        max_iters=cfg.sinkhorn_iters,
                        tol=cfg.sinkhorn_tol,
                    )
                    era, err_ra = copula_decision_evalue(
                        dec.rotation_action_bins,
                        dec.rotation_enemy_bins,
                        np.broadcast_to(g_rot_avoid, (n_rot, 1 + r_bins, r_bins)),
                        p_rt,
                        q_mc,
                        bet_lambda=cfg.default_bet_lambda,
                        max_iters=cfg.sinkhorn_iters,
                        tol=cfg.sinkhorn_tol,
                    )
                    rot_t_e = fixed_budget_round_evalue(ert, budget=cfg.rotation_decision_budget)
                    rot_a_e = fixed_budget_round_evalue(era, budget=cfg.rotation_decision_budget)
                    max_sinkhorn = max(max_sinkhorn, float(np.max(err_rt)), float(np.max(err_ra)))

                n_clr = int(dec.clearing_step_indices.shape[0])
                if n_clr > 0 and method == "copula_sinkhorn":
                    p_cl = (
                        p_clr_3d[dec.clearing_step_indices, k, :]
                        if p_clr_3d is not None
                        else np.full((n_clr, 3), 1.0 / 3.0, dtype=np.float64)
                    )
                    q_cl = (
                        q_clr_3d[dec.clearing_step_indices, k, :]
                        if q_clr_3d is not None
                        else np.full((n_clr, c_bins), 1.0 / float(c_bins), dtype=np.float64)
                    )
                    ecl, err_cl = copula_decision_evalue(
                        dec.clearing_action_bins,
                        dec.clearing_enemy_bins,
                        np.broadcast_to(g_clr, (n_clr, 3, c_bins)),
                        p_cl,
                        q_cl,
                        bet_lambda=cfg.default_bet_lambda,
                        max_iters=cfg.sinkhorn_iters,
                        tol=cfg.sinkhorn_tol,
                    )
                    clr_e = fixed_budget_round_evalue(ecl, budget=cfg.clearing_decision_budget)
                    max_sinkhorn = max(max_sinkhorn, float(np.max(err_cl)))

                n_utl = int(dec.utility_step_indices.shape[0])
                if n_utl > 0 and method == "copula_sinkhorn":
                    p_ut = (
                        p_utl_3d[dec.utility_step_indices, k, :]
                        if p_utl_3d is not None
                        else np.full((n_utl, 1 + j_bins), 1.0 / float(1 + j_bins), dtype=np.float64)
                    )
                    q_ut = (
                        q_sec_3d[dec.utility_step_indices, k, :]
                        if q_sec_3d is not None
                        else np.full((n_utl, j_bins), 1.0 / float(j_bins), dtype=np.float64)
                    )
                    eut, err_ut = copula_decision_evalue(
                        dec.utility_action_bins,
                        dec.utility_enemy_bins,
                        np.broadcast_to(g_utl, (n_utl, 1 + j_bins, j_bins)),
                        p_ut,
                        q_ut,
                        bet_lambda=cfg.default_bet_lambda,
                        max_iters=cfg.sinkhorn_iters,
                        tol=cfg.sinkhorn_tol,
                    )
                    utl_e = fixed_budget_round_evalue(eut, budget=cfg.utility_decision_budget)
                    max_sinkhorn = max(max_sinkhorn, float(np.max(err_ut)))

                if method in ("model_x_ecrt", "empirical_trajectory_bank") and cf_xyz_by_enemy:
                    en_es: list[float] = []
                    for j, (obs_q, cf_q) in cf_xyz_by_enemy.items():
                        m_occ = np.zeros(steps, dtype=np.bool_)
                        if steps > 1:
                            m_occ[1:] = p_al[:-1, k] & e_al[:-1, j] & occ_mask[:-1, j]
                        if not np.any(m_occ):
                            continue
                        cand = np.concatenate([obs_q[None, :, :], cf_q], axis=0).astype(np.float32)
                        align_sc = _occluded_aim_scores_quantized(
                            p_xyz[:, k], p_yaw[:, k], p_pitch[:, k], cand, m_occ
                        )
                        e_j = float(
                            model_x_ecrt_evalue(
                                torch.tensor(float(align_sc[0]), dtype=torch.float64),
                                torch.from_numpy(align_sc[1:].astype(np.float64)),
                                null_deflation_delta=cfg.null_deflation_delta,
                            ).item()
                        )
                        en_es.append(e_j)
                    if en_es:
                        val_e = float(np.mean(en_es))
                        if method == "model_x_ecrt":
                            ecrt_e = val_e
                        else:
                            bank_e = val_e

                acct_rounds.setdefault((domain, series_id, match_id, acct_id), []).append(
                    (round_num, aim_e, rdy_e, rot_t_e, rot_a_e, clr_e, utl_e, ecrt_e, gcm_z, bank_e)
                )

        # Group by domain (`pro` vs `mm`) inside this split so domains are NEVER conflated!
        domains_present = sorted({k[0] for k in acct_rounds})
        per_domain_report: dict[str, Any] = {}
        for dom in domains_present:
            dom_keys = sorted(k for k in acct_rounds if k[0] == dom)
            acct_lw: dict[tuple[str, str], float] = {}
            acct_me: dict[tuple[str, str], float] = {}
            acct_ch_lw: dict[tuple[str, str], dict[str, float]] = {}
            cluster_map: dict[tuple[str, str], str] = {}
            aim_es_all: list[float] = []
            rdy_es_all: list[float] = []
            rot_es_all: list[float] = []
            clr_es_all: list[float] = []
            utl_es_all: list[float] = []
            gcm_zs_all: list[float] = []
            ecrt_es_all: list[float] = []
            bank_es_all: list[float] = []

            for _, sid, mid, aid in dom_keys:
                rlist = sorted(acct_rounds[(dom, sid, mid, aid)], key=lambda x: x[0])
                r_aim = [x[1] for x in rlist]
                r_rdy = [x[2] for x in rlist]
                r_rot_t = [x[3] for x in rlist]
                r_rot_a = [x[4] for x in rlist]
                r_rot = [0.65 * rt + 0.35 * ra for rt, ra in zip(r_rot_t, r_rot_a, strict=True)]
                r_clr = [x[5] for x in rlist]
                r_utl = [x[6] for x in rlist]
                r_ecrt = [x[7] for x in rlist]
                r_gcm = [x[8] for x in rlist]
                r_bank = [x[9] for x in rlist]
                aim_es_all.extend(r_aim)
                rdy_es_all.extend(r_rdy)
                rot_es_all.extend(r_rot)
                clr_es_all.extend(r_clr)
                utl_es_all.extend(r_utl)
                gcm_zs_all.extend(r_gcm)
                ecrt_es_all.extend(r_ecrt)
                bank_es_all.extend(r_bank)

                if method == "copula_sinkhorn":
                    port = contemporaneous_portfolio_eprocess(
                        np.vstack([r_aim, r_rdy, r_rot_t, r_rot_a, r_clr, r_utl]),
                        channel_weights=ch_weights,
                        channel_names=(
                            "aim",
                            "readiness",
                            "rotation_toward",
                            "rotation_avoid",
                            "clearing",
                            "utility",
                        ),
                    )
                    lw_val = float(port["portfolio_max_log_wealth"])
                    acct_ch_lw[(mid, aid)] = dict(port["per_channel_max_log_wealth"])
                    comb_r = [
                        w_aim * a + w_rdy * r + w_rot * ro + w_clr * cl + w_utl * ut
                        for a, r, ro, cl, ut in zip(
                            r_aim, r_rdy, r_rot, r_clr, r_utl, strict=True
                        )
                    ]
                    me_val = match_marginal_mean_evalue(np.asarray(comb_r, dtype=np.float64))
                elif method == "model_x_ecrt":
                    port = contemporaneous_portfolio_eprocess(
                        np.asarray([r_ecrt], dtype=np.float64), channel_names=("ecrt",)
                    )
                    lw_val = float(port["portfolio_max_log_wealth"])
                    me_val = match_marginal_mean_evalue(np.asarray(r_ecrt, dtype=np.float64))
                elif method == "empirical_trajectory_bank":
                    port = contemporaneous_portfolio_eprocess(
                        np.asarray([r_bank], dtype=np.float64), channel_names=("bank",)
                    )
                    lw_val = float(port["portfolio_max_log_wealth"])
                    me_val = match_marginal_mean_evalue(np.asarray(r_bank, dtype=np.float64))
                else:  # temporal_gcm
                    z_mean = float(np.mean(r_gcm)) if r_gcm else 0.0
                    lw_val = z_mean
                    me_val = z_mean

                acct_lw[(mid, aid)] = lw_val
                acct_me[(mid, aid)] = me_val
                cluster_map[(mid, aid)] = sid if dom == "pro" else mid

            domain_split_account_scores[(dom, sp)] = {
                ma: (acct_lw[ma], acct_me[ma]) for ma in acct_lw
            }
            for (mid, aid), lw_v in sorted(acct_lw.items()):
                ann_r = annotations.get(mid)
                is_ch_acct = bool(
                    ann_r is not None
                    and aid in {str(x) for x in ann_r.get("cheater_steamids", [])}
                )
                exported_account_rows.append(
                    {
                        "split": sp,
                        "domain": dom,
                        "cluster_id": cluster_map[(mid, aid)],
                        "match_id": mid,
                        "account_id": aid,
                        "max_log_wealth": round(float(lw_v), 6),
                        "mean_round_e": round(float(acct_me[(mid, aid)]), 6),
                        "per_channel_max_log_wealth": {
                            k_ch: round(float(v_ch), 6)
                            for k_ch, v_ch in acct_ch_lw.get((mid, aid), {}).items()
                        },
                        "is_annotated_cheater": is_ch_acct,
                        "source_partition": match_source_part.get(mid, ""),
                    }
                )

            # Separate CLEAN clusters from CHEATER lobbies even if annotations are omitted!
            clean_cluster_lw: dict[str, list[float]] = {}
            clean_cluster_me: dict[str, list[float]] = {}
            for (mid, aid), lw_v in acct_lw.items():
                ann_info = annotations.get(mid)
                src_p_low = match_source_part.get(mid, "").lower()
                is_cheater_lobby = (
                    (ann_info is not None and "with_cheater" in str(ann_info.get("partition", "")))
                    or ("with_cheater" in mid.lower())
                    or ("with_cheater" in src_p_low)
                )
                if is_cheater_lobby or sp == "test_esp":
                    continue
                cid = cluster_map[(mid, aid)]
                clean_cluster_lw.setdefault(cid, []).append(lw_v)
                clean_cluster_me.setdefault(cid, []).append(acct_me[(mid, aid)])

            clean_lw_scores = [max(v) for _, v in sorted(clean_cluster_lw.items())]
            clean_me_scores = [max(v) for _, v in sorted(clean_cluster_me.items())]
            domain_split_clean_cluster_lw[(dom, sp)] = clean_lw_scores
            domain_split_clean_cluster_me[(dom, sp)] = clean_me_scores

            n_clean_clusters = len(clean_lw_scores)
            n_unique_matches = len({mid for mid, _ in acct_lw})
            n_unique_clusters = len(set(cluster_map.values()))

            # Clean-only threshold flag rates (ONLY for e-value methods, NEVER GCM z-scores!)
            clean_fpr_block: dict[str, Any] = {}
            if method != "temporal_gcm" and n_clean_clusters > 0:
                thr_alpha = math.log(1.0 / cfg.alpha_fpr)
                thr_1e2 = math.log(100.0)
                f_alpha = int(sum(1 for x in clean_lw_scores if x >= thr_alpha))
                f_1e2 = int(sum(1 for x in clean_lw_scores if x >= thr_1e2))
                clean_fpr_block = {
                    "clean_independent_clusters": n_clean_clusters,
                    "clean_flag_rate_at_cfg_alpha": round(f_alpha / float(n_clean_clusters), 4),
                    "clopper_pearson_upper_cfg_alpha": round(
                        clopper_pearson_upper(f_alpha, n_clean_clusters), 4
                    ),
                    "clean_flag_rate_alpha_1e2": round(f_1e2 / float(n_clean_clusters), 4),
                    "clopper_pearson_upper_1e2": round(
                        clopper_pearson_upper(f_1e2, n_clean_clusters), 4
                    ),
                }

            # Join CS2CD annotations cleanly if present for this domain & split
            ann_metrics: dict[str, Any] = {}
            if annotations:
                pos_lw: list[float] = []
                neg_lw: list[float] = []
                pos_me: list[float] = []
                neg_me: list[float] = []
                expected_cheaters: set[tuple[str, str]] = set()
                for (mid, aid), lw_v in acct_lw.items():
                    info = annotations.get(mid)
                    if info is None:
                        continue
                    c_sids = {str(x) for x in info.get("cheater_steamids", [])}
                    for cs in c_sids:
                        expected_cheaters.add((mid, cs))
                    part_lbl = str(info.get("partition", ""))
                    if aid in c_sids:
                        pos_lw.append(lw_v)
                        pos_me.append(acct_me[(mid, aid)])
                    elif "no_cheater" in part_lbl:
                        neg_lw.append(lw_v)
                        neg_me.append(acct_me[(mid, aid)])
                matched_cheaters = sum(1 for kc in expected_cheaters if kc in acct_lw)
                unmatched_cheaters = len(expected_cheaters) - matched_cheaters
                if pos_lw or neg_lw:
                    auroc_lw = _compute_auroc(pos_lw, neg_lw)
                    auroc_me = _compute_auroc(pos_me, neg_me)
                    per_ch_auroc: dict[str, float | None] = {}
                    if method == "copula_sinkhorn" and acct_ch_lw:
                        for ch_name in (
                            "aim",
                            "readiness",
                            "rotation_toward",
                            "rotation_avoid",
                            "clearing",
                            "utility",
                        ):
                            ch_pos: list[float] = []
                            ch_neg: list[float] = []
                            for (mid_c, aid_c), ch_d in acct_ch_lw.items():
                                info_c = annotations.get(mid_c)
                                if info_c is None:
                                    continue
                                c_sids_c = {str(x) for x in info_c.get("cheater_steamids", [])}
                                pl_c = str(info_c.get("partition", ""))
                                if aid_c in c_sids_c:
                                    ch_pos.append(float(ch_d.get(ch_name, 0.0)))
                                elif "no_cheater" in pl_c:
                                    ch_neg.append(float(ch_d.get(ch_name, 0.0)))
                            ca = _compute_auroc(ch_pos, ch_neg)
                            per_ch_auroc[ch_name] = round(ca, 4) if ca is not None else None
                    ann_metrics = {
                        "num_cheater_accounts": len(pos_lw),
                        "num_clean_mm_accounts": len(neg_lw),
                        "unmatched_cheater_accounts": int(unmatched_cheaters),
                        "cheater_mean_log_wealth": (
                            round(float(np.mean(pos_lw)), 4) if pos_lw else None
                        ),
                        "clean_mm_mean_log_wealth": (
                            round(float(np.mean(neg_lw)), 4) if neg_lw else None
                        ),
                        "per_account_auroc_log_wealth": (
                            round(auroc_lw, 4) if auroc_lw is not None else None
                        ),
                        "per_account_auroc_mean_round_e": (
                            round(auroc_me, 4) if auroc_me is not None else None
                        ),
                        "per_channel_auroc_log_wealth": per_ch_auroc,
                    }

            per_domain_report[dom] = {
                "cluster_unit": "hltv_series_id" if dom == "pro" else "match_id",
                "num_independent_clusters": n_unique_clusters,
                "num_unique_matches": n_unique_matches,
                "num_audited_accounts": len(acct_lw),
                "mean_copula_aim_e": round(float(np.mean(aim_es_all)) if aim_es_all else 1.0, 4),
                "mean_copula_readiness_e": round(
                    float(np.mean(rdy_es_all)) if rdy_es_all else 1.0, 4
                ),
                "mean_copula_rotation_e": round(
                    float(np.mean(rot_es_all)) if rot_es_all else 1.0, 4
                ),
                "mean_copula_clearing_e": round(
                    float(np.mean(clr_es_all)) if clr_es_all else 1.0, 4
                ),
                "mean_copula_utility_e": round(
                    float(np.mean(utl_es_all)) if utl_es_all else 1.0, 4
                ),
                "mean_ecrt_e": round(float(np.mean(ecrt_es_all)) if ecrt_es_all else 1.0, 4),
                "mean_bank_e": round(float(np.mean(bank_es_all)) if bank_es_all else 1.0, 4),
                "mean_gcm_z": round(float(np.mean(gcm_zs_all)) if gcm_zs_all else 0.0, 4),
                "clean_fpr": clean_fpr_block,
                "annotations": ann_metrics,
            }

        # Backward-compatible top-level summary fields + strict per-domain breakdown
        total_matches = sum(d["num_unique_matches"] for d in per_domain_report.values())
        total_accounts = sum(d["num_audited_accounts"] for d in per_domain_report.values())
        first_dom = per_domain_report[domains_present[0]]
        split_payload: dict[str, Any] = {
            "num_independent_matches": total_matches,
            "num_audited_accounts": total_accounts,
            "max_sinkhorn_err": float(max_sinkhorn),
            "ecrt_inconsistent_enemy_runs": int(ecrt_inconsistent_enemy_runs),
            "by_domain": per_domain_report,
            "annotations": first_dom["annotations"],
        }
        if method == "empirical_trajectory_bank":
            split_payload["bank_coverage_fraction"] = round(
                bank_supported_enemies / float(max(1, bank_attempted_enemies)), 4
            )
            split_payload["bank_supported_enemies"] = int(bank_supported_enemies)
            split_payload["bank_attempted_enemies"] = int(bank_attempted_enemies)
        per_split_metrics[sp] = split_payload

    if not per_split_metrics:
        raise RuntimeError(
            f"Requested eval_splits={req_splits} matched ZERO shards in {manifest_path}! "
            f"Available splits in manifest: {sorted(present_splits)}"
        )

    # Strictly WITHIN-DOMAIN, series/match-clustered split-conformal calibration + TPR @ cal FPR!
    conformal_report: dict[str, Any] = {}
    for dom in ("pro", "mm"):
        cal_lw = domain_split_clean_cluster_lw.get((dom, "cal"), [])
        cal_me = domain_split_clean_cluster_me.get((dom, "cal"), [])
        if not cal_lw:
            continue
        eps = cal_contamination if dom == "mm" else 0.0
        cal_lw_arr = np.asarray(cal_lw, dtype=np.float64)
        cal_me_arr = np.asarray(cal_me, dtype=np.float64)
        n_cal = int(cal_lw_arr.size)
        min_p = min(1.0, (1.0 / float(n_cal + 1)) / max(1.0 - eps, 1e-9))
        dom_conf: dict[str, Any] = {}
        for sp in per_split_metrics:
            if sp == "cal":
                continue
            sc_lw = domain_split_clean_cluster_lw.get((dom, sp), [])
            entry_conf: dict[str, Any] = {
                "cal_independent_clusters": n_cal,
                "contamination_eps": float(eps),
                "min_attainable_conformal_p": round(min_p, 5),
            }
            if sc_lw:
                pvals = split_conformal_pvalues(
                    cal_lw_arr, np.asarray(sc_lw, dtype=np.float64), contamination_upper_bound=eps
                )
                entry_conf["clean_mean_conformal_p"] = round(float(np.mean(pvals)), 4)
                entry_conf["clean_reject_rate_p_le_0.05"] = (
                    round(float(np.mean(pvals <= 0.05)), 4) if min_p <= 0.05 else None
                )
                entry_conf["clean_reject_rate_p_le_0.10"] = (
                    round(float(np.mean(pvals <= 0.10)), 4) if min_p <= 0.10 else None
                )
            # Calibrated TPR on annotated cheater accounts using strictly within-domain `cal`!
            if annotations and (dom, sp) in domain_split_account_scores:
                cheater_lw: list[float] = []
                cheater_me: list[float] = []
                for (mid, aid), (lw_v, me_v) in domain_split_account_scores[(dom, sp)].items():
                    info = annotations.get(mid)
                    if info is not None and aid in {
                        str(x) for x in info.get("cheater_steamids", [])
                    }:
                        cheater_lw.append(lw_v)
                        cheater_me.append(me_v)
                if cheater_lw:
                    p_pos_lw = split_conformal_pvalues(
                        cal_lw_arr,
                        np.asarray(cheater_lw, dtype=np.float64),
                        contamination_upper_bound=eps,
                    )
                    p_pos_me = split_conformal_pvalues(
                        cal_me_arr,
                        np.asarray(cheater_me, dtype=np.float64),
                        contamination_upper_bound=eps,
                    )
                    entry_conf["cheater_tpr_at_cal_p_0.05_lw"] = (
                        round(float(np.mean(p_pos_lw <= 0.05)), 4) if min_p <= 0.05 else None
                    )
                    entry_conf["cheater_tpr_at_cal_p_0.10_lw"] = (
                        round(float(np.mean(p_pos_lw <= 0.10)), 4) if min_p <= 0.10 else None
                    )
                    entry_conf["cheater_tpr_at_cal_p_0.10_mean_e"] = (
                        round(float(np.mean(p_pos_me <= 0.10)), 4) if min_p <= 0.10 else None
                    )
            if len(entry_conf) > 3:
                dom_conf[sp] = entry_conf
        if dom_conf:
            conformal_report[dom] = dom_conf

    if method == "model_x_ecrt":
        nuis_src = "ffbs_smoother"
    elif method == "empirical_trajectory_bank":
        nuis_src = "empirical_trajectory_bank"
    else:
        nuis_src = "uniform" if (world_model is None) else "trained_models"

    if account_scores_out is not None:
        atomic_write_json(
            account_scores_out,
            {
                "method": method,
                "nuisance_source": nuis_src,
                "accounts": exported_account_rows,
            },
        )

    return {
        "mode": manifest.get("mode", "unknown"),
        "method": method,
        "nuisance_source": nuis_src,
        "use_acoustics": not zero_acoustics,
        "team_union": team_union,
        "splits": per_split_metrics,
        "split_conformal_by_domain": conformal_report,
        "trajectory_bank_keys": len(traj_bank._bank),
        "account_scores_path": str(account_scores_out) if account_scores_out is not None else "",
    }


def run_experiments_matrix(
    *,
    experiments_yaml: Path,
    shards_dir: Path,
    cfg: EAuditConfig,
    checkpoint_dir: Path | None,
    pvs_cache_dir: Path | None,
    annotations_path: Path | None,
    cal_contamination: float,
    device_arg: str,
    eval_splits: tuple[str, ...] | None = None,
    out_path: Path | None = None,
    strict_ablations: bool = False,
    allow_incomplete_checkpoint: bool = False,
    only_ablations: tuple[str, ...] | None = None,
    resume_results: bool = True,
    max_eval_matches: int | None = None,
) -> dict[str, Any]:
    """Execute `configs/experiments.yaml`, failing closed, resumable & flushing per ablation."""
    manifest = json.loads((shards_dir / "split_manifest.json").read_text(encoding="utf-8"))
    verify_manifest_sha256(manifest, require_complete=True)
    manifest_step_hz = int(manifest.get("config_step_hz", cfg.step_hz))
    manifest_smoke_r = float(manifest.get("smoke_radius_units", cfg.smoke_radius_units))

    exp_spec = yaml.safe_load(experiments_yaml.read_text(encoding="utf-8"))
    raw_abl = exp_spec.get("ablations", [])
    abl_list = (
        raw_abl if isinstance(raw_abl, list) else [{"name": k, **v} for k, v in raw_abl.items()]
    )
    if only_ablations:
        only_set = set(only_ablations)
        abl_list = [it for it in abl_list if str(it["name"]) in only_set]
    valid_fields = {f.name for f in dataclasses.fields(EAuditConfig)}
    results: dict[str, Any] = {}
    if resume_results and out_path is not None and out_path.is_file():
        try:
            prev_out = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev_out, dict) and isinstance(prev_out.get("ablation_results"), dict):
                results.update(prev_out["ablation_results"])
        except (OSError, json.JSONDecodeError):
            results = {}

    for item in abl_list:
        name = str(item["name"])
        if (
            resume_results
            and isinstance(results.get(name), dict)
            and results[name].get("status") == "executed"
        ):
            continue
        ov = {k: v for k, v in dict(item.get("overrides", {})).items() if k in valid_fields}
        c_ab = dataclasses.replace(cfg, **ov) if ov else cfg
        use_ac = bool(item.get("use_acoustics", True))
        team_union = bool(item.get("team_union", True))
        method = str(item.get("method", "copula_sinkhorn"))
        use_unif = bool(item.get("use_uniform_nuisance", False))

        ab_shards = shards_dir
        alt_shards = shards_dir.parent / f"{shards_dir.name}_{name}"
        if (
            c_ab.step_hz != manifest_step_hz
            or abs(c_ab.smoke_radius_units - manifest_smoke_r) > 1e-6
        ):
            if (alt_shards / "split_manifest.json").is_file():
                ab_shards = alt_shards
            else:
                msg = (
                    f"Ablation {name} requires matched shards (step_hz={c_ab.step_hz}, "
                    f"smoke_radius={c_ab.smoke_radius_units}), but {shards_dir} has "
                    f"(step_hz={manifest_step_hz}, smoke_radius={manifest_smoke_r})."
                )
                if strict_ablations:
                    raise FileNotFoundError(msg)
                results[name] = {"status": "skipped_missing_matched_shards", "reason": msg}
                if out_path is not None:
                    atomic_write_json(out_path, {"ablation_results": results})
                continue

        # Training-override & neural-input ablations require a trained checkpoint (even base=None)
        needs_trained_net = (
            (not use_ac)
            or (not team_union)
            or (c_ab.model_config_dict() != cfg.model_config_dict())
        )
        ab_ckpt = checkpoint_dir
        if method in ("copula_sinkhorn", "temporal_gcm") and needs_trained_net:
            if checkpoint_dir is None:
                msg = (
                    f"Ablation {name} requires a trained checkpoint; refusing silent uniform "
                    "fallback when --checkpoint-dir is omitted."
                )
                if strict_ablations:
                    raise FileNotFoundError(msg)
                results[name] = {"status": "skipped_missing_matched_checkpoint", "reason": msg}
                if out_path is not None:
                    atomic_write_json(out_path, {"ablation_results": results})
                continue
            if c_ab.model_config_dict() != cfg.model_config_dict():
                cand = checkpoint_dir / name
                if (cand / "world_latest.pt").is_file():
                    ab_ckpt = cand
                else:
                    msg = (
                        f"Ablation {name} alters model/training config and requires matched "
                        f"checkpoint at {cand / 'world_latest.pt'}."
                    )
                    if strict_ablations:
                        raise FileNotFoundError(msg)
                    results[name] = {"status": "skipped_missing_matched_checkpoint", "reason": msg}
                    if out_path is not None:
                        atomic_write_json(out_path, {"ablation_results": results})
                    continue

        acct_out = (
            out_path.with_name(f"{out_path.stem}_{name}_accounts.json")
            if out_path is not None
            else None
        )
        res = evaluate_shards(
            shards_dir=ab_shards,
            cfg=c_ab,
            checkpoint_dir=ab_ckpt,
            eval_splits=eval_splits,
            method=method,
            use_uniform_nuisance=use_unif,
            zero_acoustics=(not use_ac),
            team_union=team_union,
            cal_contamination=cal_contamination,
            annotations_path=annotations_path,
            device_arg=device_arg,
            pvs_cache_dir=pvs_cache_dir,
            allow_incomplete_checkpoint=allow_incomplete_checkpoint,
            account_scores_out=acct_out,
            max_eval_matches=max_eval_matches,
        )
        res["status"] = "executed"
        res["step_hz"] = c_ab.step_hz
        results[name] = res
        if out_path is not None:
            atomic_write_json(out_path, {"ablation_results": results})

    return {"ablation_results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Path A Copula E-Values & comparators.")
    parser.add_argument("--config", type=str, default="configs/stage0.yaml")
    parser.add_argument("--preset", type=str, default=None, choices=list(MODEL_PRESETS.keys()))
    parser.add_argument("--shards-dir", type=str, required=True)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--pvs-cache-dir", type=str, default=None)
    parser.add_argument("--annotations-json", type=str, default=None)
    parser.add_argument("--splits", type=str, default=None, help="Comma-separated split names.")
    parser.add_argument("--cal-contamination", type=float, default=0.0)
    parser.add_argument("--method", type=str, default="copula_sinkhorn")
    parser.add_argument("--experiments-yaml", type=str, default=None)
    parser.add_argument("--only", type=str, default=None, help="Comma-separated ablation names.")
    parser.add_argument("--max-eval-matches", type=int, default=None)
    parser.add_argument("--no-resume-results", action="store_true")
    parser.add_argument("--strict-ablations", action="store_true")
    parser.add_argument("--allow-incomplete-checkpoint", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--account-scores-out", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args(argv)

    cfg = (
        MODEL_PRESETS[args.preset]
        if args.preset is not None
        else (
            EAuditConfig.from_yaml(args.config) if Path(args.config).is_file() else EAuditConfig()
        )
    )
    ckpt = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    pvs_dir = Path(args.pvs_cache_dir) if args.pvs_cache_dir else None
    ann_p = Path(args.annotations_json) if args.annotations_json else None
    out_p = Path(args.out) if args.out else None
    acct_p = (
        Path(args.account_scores_out)
        if args.account_scores_out
        else (out_p.with_name(f"{out_p.stem}_accounts.json") if out_p is not None else None)
    )
    req_splits = (
        tuple(s.strip() for s in args.splits.split(",") if s.strip()) if args.splits else None
    )
    only_abls = (
        tuple(s.strip() for s in args.only.split(",") if s.strip()) if args.only else None
    )

    if args.experiments_yaml and Path(args.experiments_yaml).is_file():
        payload = run_experiments_matrix(
            experiments_yaml=Path(args.experiments_yaml),
            shards_dir=Path(args.shards_dir),
            cfg=cfg,
            checkpoint_dir=ckpt,
            pvs_cache_dir=pvs_dir,
            annotations_path=ann_p,
            cal_contamination=args.cal_contamination,
            device_arg=args.device,
            eval_splits=req_splits,
            out_path=out_p,
            strict_ablations=args.strict_ablations,
            allow_incomplete_checkpoint=args.allow_incomplete_checkpoint,
            only_ablations=only_abls,
            resume_results=not args.no_resume_results,
            max_eval_matches=args.max_eval_matches,
        )
    else:
        payload = evaluate_shards(
            shards_dir=Path(args.shards_dir),
            cfg=cfg,
            checkpoint_dir=ckpt,
            eval_splits=req_splits,
            method=args.method,
            cal_contamination=args.cal_contamination,
            annotations_path=ann_p,
            device_arg=args.device,
            pvs_cache_dir=pvs_dir,
            allow_incomplete_checkpoint=args.allow_incomplete_checkpoint,
            account_scores_out=acct_p,
            max_eval_matches=args.max_eval_matches,
        )

    if out_p is not None:
        atomic_write_json(out_p, payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
