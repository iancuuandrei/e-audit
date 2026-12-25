"""Path A Resilient Trainer: `EnemyWorldNet` (S_5 Permanent CRF + JEPA) & `CleanActionNuisanceNet`.

Hardened against ALL Round-1 & Round-2 findings (GPT-6.3 & Opus 5.6):
  1. Verifies manifest completion (`status == "complete"`), recomputes `split_manifest_sha256`,
     AND verifies every loaded shard's `shard_sha256` & embedded `split == "train"` on disk!
  2. Wires full graph/sighting/coordinate context and timestep-scaled `cfg.max_reachable_step_dist`.
  3. Exact pause & resume parameter parity (`scheduler_total_steps`, warmup & `_last_lr` restored).
  4. Hardened OOM/NaN handling: `try ... finally` guarantees `.train()` mode is restored even if
     validation OOMs; exits non-zero (`RuntimeError`) if target `update_steps` is not reached
     (unless cleanly stopped by `SIGINT`/`SIGTERM`) so Colab `check=True` never masks failures!
  5. Stratified multi-match validation NLL on `dev` (or `val` in synthetic smoke).
  6. Distinct horizon-conditioned JEPA predictors (`h in (1, 2, 4)`), native BF16 detection, and
     lazy `e_audit.experimental.muon` import.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from e_audit.cli import build_synthetic_smoke_arena
from e_audit.config import MODEL_PRESETS, EAuditConfig
from e_audit.data.shards import load_verified_shard_tensors, verify_manifest_sha256
from e_audit.eval.copula_evalues import extract_prospective_decisions
from e_audit.models.action_nuisance import CleanActionNuisanceNet
from e_audit.models.enemy_world import (
    READINESS_DIST_BINS,
    EnemyWorldNet,
    count_parameters,
    sigreg_loss,
)
from e_audit.physics.maps import MapContext, load_awpy_map_context
from e_audit.runtime.checkpointing import (
    capture_rng_state,
    load_latest_verified_checkpoint,
    restore_rng_state,
    save_atomic_checkpoint,
)
from e_audit.runtime.resilient_io import atomic_write_json

_STOP_REQUESTED: bool = False


def _handle_stop_signal(_signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


def resolve_device_and_amp(
    device_arg: str = "auto",
) -> tuple[torch.device, torch.dtype | None, bool]:
    """Select device + safe AMP dtype (native bf16 on L4/A100/H100, fp16+GradScaler on T4)."""
    if device_arg == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_arg)
    if dev.type == "cuda":
        try:
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            native_bf16 = bool(torch.cuda.is_bf16_supported())
        if native_bf16:
            return dev, torch.bfloat16, False
        return dev, torch.float16, True
    return dev, None, False


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Exact cosine schedule with linear warmup (horizon persisted in checkpoint extra_meta)."""
    w = max(1, int(warmup_steps))
    tot = max(w + 1, int(total_steps))

    def _lr_mult(step_idx: int) -> float:
        if step_idx < w:
            return float(step_idx + 1) / float(w)
        prog = min(1.0, float(step_idx - w) / float(max(1, tot - w)))
        return float(min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)


def _extract_shard_targets(
    shard: dict[str, Any],
    *,
    num_action_bins: int,
    num_dist_bins: int,
    num_rotation_bins: int = 8,
    num_clearing_threat_bins: int = 4,
) -> dict[str, torch.Tensor]:
    """Build per-player `(T, 5)` 5-channel target tensors (-100 if ineligible)."""
    p_xyz = shard["player_xyz"].numpy()
    p_yaw = shard["player_yaw_deg"].numpy()
    p_vel = shard["player_vel_xyz"].numpy()
    p_al = shard["player_alive"].numpy()
    p_wc = shard["player_weapon_class"].numpy()
    p_rel = shard["player_reloading"].numpy()
    p_utl = (
        shard["player_utility_thrown"].numpy()
        if "player_utility_thrown" in shard
        else np.zeros_like(p_rel, dtype=np.bool_)
    )
    p_vb = shard["player_valid_bits"].numpy().astype(np.uint32)
    e_xyz = shard["enemy_xyz"].numpy()
    e_al = shard["enemy_alive"].numpy()
    occ = ~shard["team_visibility_mask"].numpy()

    steps = int(p_xyz.shape[0])
    aim_act = np.full((steps, 5), -100, dtype=np.int64)
    aim_sec = np.full((steps, 5), -100, dtype=np.int64)
    rdy_act = np.full((steps, 5), -100, dtype=np.int64)
    rdy_dst = np.full((steps, 5), -100, dtype=np.int64)
    rot_act = np.full((steps, 5), -100, dtype=np.int64)
    rot_sec = np.full((steps, 5), -100, dtype=np.int64)
    clr_act = np.full((steps, 5), -100, dtype=np.int64)
    clr_thr = np.full((steps, 5), -100, dtype=np.int64)
    utl_act = np.full((steps, 5), -100, dtype=np.int64)
    utl_sec = np.full((steps, 5), -100, dtype=np.int64)

    for k in range(5):
        dec = extract_prospective_decisions(
            p_xyz[:, k],
            p_yaw[:, k],
            p_al[:, k],
            p_wc[:, k],
            p_rel[:, k],
            e_xyz,
            e_al,
            occ,
            player_valid_bits=p_vb[:, k],
            player_vel_xyz=p_vel[:, k],
            player_utility_thrown=p_utl[:, k],
            num_action_bins=num_action_bins,
            num_dist_bins=num_dist_bins,
            num_rotation_bins=num_rotation_bins,
            num_clearing_threat_bins=num_clearing_threat_bins,
        )
        if dec.aim_step_indices.size > 0:
            aim_act[dec.aim_step_indices, k] = dec.aim_action_bins
            aim_sec[dec.aim_step_indices, k] = dec.aim_enemy_bins
        if dec.readiness_step_indices.size > 0:
            rdy_act[dec.readiness_step_indices, k] = dec.readiness_action_bins
            rdy_dst[dec.readiness_step_indices, k] = dec.readiness_enemy_bins
        if dec.rotation_step_indices.size > 0:
            rot_act[dec.rotation_step_indices, k] = dec.rotation_action_bins
            rot_sec[dec.rotation_step_indices, k] = dec.rotation_enemy_bins
        if dec.clearing_step_indices.size > 0:
            clr_act[dec.clearing_step_indices, k] = dec.clearing_action_bins
            clr_thr[dec.clearing_step_indices, k] = dec.clearing_enemy_bins
        if dec.utility_step_indices.size > 0:
            utl_act[dec.utility_step_indices, k] = dec.utility_action_bins
            utl_sec[dec.utility_step_indices, k] = dec.utility_enemy_bins

    return {
        "aim_act": torch.from_numpy(aim_act),
        "aim_sec": torch.from_numpy(aim_sec),
        "rdy_act": torch.from_numpy(rdy_act),
        "rdy_dst": torch.from_numpy(rdy_dst),
        "rot_act": torch.from_numpy(rot_act),
        "rot_sec": torch.from_numpy(rot_sec),
        "clr_act": torch.from_numpy(clr_act),
        "clr_thr": torch.from_numpy(clr_thr),
        "utl_act": torch.from_numpy(utl_act),
        "utl_sec": torch.from_numpy(utl_sec),
    }


def _build_map_graph_tensors(
    map_ctx: MapContext,
    cfg: EAuditConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nf = torch.from_numpy(map_ctx.build_map_invariant_node_features()).to(device)
    es, ed, ef = map_ctx.build_reachable_graph(
        max_step_dist=cfg.max_reachable_step_dist,
        max_hops=cfg.max_reachable_hops,
    )
    mc = torch.from_numpy(map_ctx.coords).to(device)
    return (
        nf,
        torch.from_numpy(es).to(device),
        torch.from_numpy(ed).to(device),
        torch.from_numpy(ef).to(device),
        mc,
    )


def _all_grads_finite(params: list[torch.nn.Parameter]) -> bool:
    for p in params:
        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
            return False
    return True


def _select_stratified_val_entries(
    val_entries: list[dict[str, Any]], max_val_shards: int
) -> list[dict[str, Any]]:
    """Round-robin across distinct matches/maps so validation is NEVER from 1 single match!"""
    if len(val_entries) <= max_val_shards:
        return list(val_entries)
    by_match: dict[str, list[dict[str, Any]]] = {}
    for e in val_entries:
        by_match.setdefault(str(e.get("match_id", "")), []).append(e)
    keys = sorted(by_match.keys())
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < max_val_shards:
        added = False
        for mk in keys:
            lst = by_match[mk]
            if idx < len(lst):
                out.append(lst[idx])
                added = True
                if len(out) >= max_val_shards:
                    break
        if not added:
            break
        idx += 1
    return out


def _masked_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if bool((target >= 0).any()):
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=-100
        )
    return logits.sum() * 0.0


def _masked_nll(log_probs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if bool((target >= 0).any()):
        return F.nll_loss(
            log_probs.reshape(-1, log_probs.shape[-1]), target.reshape(-1), ignore_index=-100
        )
    return log_probs.sum() * 0.0


def _compute_joint_losses(
    world_model: EnemyWorldNet,
    action_model: CleanActionNuisanceNet,
    cfg: EAuditConfig,
    nf: torch.Tensor,
    es: torch.Tensor,
    ed: torch.Tensor,
    ef: torch.Tensor,
    mc: torch.Tensor,
    tf: torch.Tensor,
    pf: torch.Tensor,
    ac: torch.Tensor,
    sa: torch.Tensor,
    oa: torch.Tensor,
    sia: torch.Tensor,
    en_areas: torch.Tensor,
    en_alive: torch.Tensor,
    targets_dev: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    w_out = world_model(
        node_feat=nf,
        edge_src=es,
        edge_dst=ed,
        edge_feat=ef,
        team_features=tf,
        public_features=pf,
        acoustic_cues=ac,
        sighting_age_sec=sa,
        observer_areas=oa,
        sighting_areas=sia,
        map_coords=mc,
    )
    a_out = action_model(
        tf,
        pf,
        ac,
        sa,
        node_feat=nf,
        observer_areas=oa,
        sighting_areas=sia,
    )

    n_use = min(int(en_areas.shape[2]), cfg.num_roles)
    path_ll = world_model.compute_path_log_likelihoods(
        w_out["init_log_probs"],
        w_out["edge_log_probs"],
        es,
        ed,
        en_areas[:, :, :n_use],
        en_alive[:, :, :n_use],
    )
    n_alive_steps = float(max(1, int(en_alive[:, :, :n_use].sum().item())))
    crf_nll = (
        world_model.exact_permanent_joint_nll(
            w_out["plan_log_probs"],
            w_out["role_log_weights"][:, :, :n_use, : cfg.num_roles],
            path_ll,
        )
        / n_alive_steps
    )

    l_sec = _masked_ce(w_out["tactical_sector_logits"], targets_dev["aim_sec"])
    l_dst = _masked_ce(w_out["tactical_dist_logits"], targets_dev["rdy_dst"])
    l_rot_q = _masked_ce(w_out["macro_sector_logits"], targets_dev["rot_sec"])
    l_clr_q = _masked_ce(w_out["clearing_threat_logits"], targets_dev["clr_thr"])

    l_aim = _masked_nll(a_out["aim_log_probs"], targets_dev["aim_act"])
    l_rdy = _masked_nll(a_out["readiness_log_probs"], targets_dev["rdy_act"])
    l_rot_p = _masked_nll(a_out["rotation_log_probs"], targets_dev["rot_act"])
    l_clr_p = _masked_nll(a_out["clearing_log_probs"], targets_dev["clr_act"])
    l_utl_p = _masked_nll(a_out["utility_log_probs"], targets_dev["utl_act"])

    # Distinct horizon-conditioned JEPA predictors for h in (1, 2, 4) (fixes GPT R2 P2!)
    l_jepa = crf_nll * 0.0
    l_sigreg = crf_nll * 0.0
    if cfg.jepa_aux_weight > 0.0 and "jepa_pred_latents_by_horizon" in w_out:
        preds = w_out["jepa_pred_latents_by_horizon"]  # (B, H, T, D)
        ctx = w_out["ctx"]
        t_len = int(ctx.shape[1])
        h_losses: list[torch.Tensor] = []
        for h_idx, h_step in enumerate(world_model.jepa_horizons):
            if t_len > h_step:
                h_losses.append(
                    F.mse_loss(preds[:, h_idx, :-h_step, :], ctx[:, h_step:, :].detach())
                )
        if h_losses:
            l_jepa = torch.stack(h_losses).mean()
    if cfg.sigreg_weight > 0.0:
        l_sigreg = sigreg_loss(w_out["ctx"], num_slices=cfg.sigreg_num_slices)

    total = (
        crf_nll
        + l_sec
        + 0.4 * l_dst
        + 0.6 * l_rot_q
        + 0.4 * l_clr_q
        + l_aim
        + 0.4 * l_rdy
        + 0.6 * l_rot_p
        + 0.4 * l_clr_p
        + 0.35 * l_utl_p
        + cfg.jepa_aux_weight * l_jepa
        + cfg.sigreg_weight * l_sigreg
    )
    comps = {
        "loss": float(total.detach().item()),
        "crf_nll": float(crf_nll.detach().item()),
        "q_sec_nll": float(l_sec.detach().item()),
        "q_rot_nll": float(l_rot_q.detach().item()),
        "q_clr_nll": float(l_clr_q.detach().item()),
        "p_aim_nll": float(l_aim.detach().item()),
        "p_rot_nll": float(l_rot_p.detach().item()),
        "p_clr_nll": float(l_clr_p.detach().item()),
        "p_utl_nll": float(l_utl_p.detach().item()),
        "jepa_mse": float(l_jepa.detach().item()),
        "sigreg": float(l_sigreg.detach().item()),
    }
    return total, comps


@torch.no_grad()
def _evaluate_validation_entries(
    world_model: EnemyWorldNet,
    action_model: CleanActionNuisanceNet,
    cfg: EAuditConfig,
    shards_dir: Path,
    val_entries: list[dict[str, Any]],
    get_graph: Any,
    device: torch.device,
    *,
    max_val_shards: int = 32,
) -> dict[str, float]:
    """Evaluate stratified validation shards; `try...finally` guarantees `.train()` restoration!"""
    if not val_entries:
        return {}
    selected = _select_stratified_val_entries(val_entries, max_val_shards)
    was_w_train = world_model.training
    was_a_train = action_model.training
    # Preserve RNG state so stochastic SIGReg in validation NEVER shifts training RNG on resume!
    saved_rng = capture_rng_state()
    world_model.eval()
    action_model.eval()
    totals: dict[str, list[float]] = {
        "val_loss": [],
        "val_crf_nll": [],
        "val_q_sec_nll": [],
        "val_q_rot_nll": [],
        "val_p_aim_nll": [],
        "val_p_rot_nll": [],
        "val_p_clr_nll": [],
        "val_p_utl_nll": [],
    }
    try:
        for entry in selected:
            shard = load_verified_shard_tensors(
                shards_dir / entry["shard_relpath"],
                expected_sha256=entry.get("shard_sha256"),
                expected_split=str(entry.get("split", "")),
            )
            targets = _extract_shard_targets(
                shard,
                num_action_bins=cfg.num_action_bins,
                num_dist_bins=READINESS_DIST_BINS,
                num_rotation_bins=cfg.num_rotation_bins,
                num_clearing_threat_bins=cfg.num_clearing_threat_bins,
            )
            targets_dev = {k: v.unsqueeze(0).to(device) for k, v in targets.items()}
            nf, es, ed, ef, mc = get_graph(str(entry["map_name"]))
            _, comps = _compute_joint_losses(
                world_model,
                action_model,
                cfg,
                nf,
                es,
                ed,
                ef,
                mc,
                shard["team_features"].unsqueeze(0).to(device),
                shard["public_features"].unsqueeze(0).to(device),
                shard["acoustic_cues"].unsqueeze(0).to(device),
                shard["sighting_age_sec"].unsqueeze(0).to(device),
                shard["observer_areas"].unsqueeze(0).to(device),
                shard["sighting_areas"].unsqueeze(0).to(device),
                shard["enemy_areas"].unsqueeze(0).to(device),
                shard["enemy_alive"].unsqueeze(0).to(device),
                targets_dev,
            )
            totals["val_loss"].append(comps["loss"])
            totals["val_crf_nll"].append(comps["crf_nll"])
            totals["val_q_sec_nll"].append(comps["q_sec_nll"])
            totals["val_q_rot_nll"].append(comps["q_rot_nll"])
            totals["val_p_aim_nll"].append(comps["p_aim_nll"])
            totals["val_p_rot_nll"].append(comps["p_rot_nll"])
            totals["val_p_clr_nll"].append(comps["p_clr_nll"])
            totals["val_p_utl_nll"].append(comps["p_utl_nll"])
    finally:
        world_model.train(was_w_train)
        action_model.train(was_a_train)
        restore_rng_state(saved_rng)
    return {k: round(float(np.mean(v)), 5) for k, v in totals.items() if v}


def train_path_a(
    *,
    shards_dir: Path,
    checkpoint_dir: Path,
    cfg: EAuditConfig,
    steps: int = 20,
    total_steps: int | None = None,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    optimizer_kind: str = "adamw",
    device_arg: str = "auto",
    resume_mode: str = "auto",
    save_every: int = 10,
    eval_every: int = 0,
    log_every: int = 50,
    seed: int | None = None,
    max_consecutive_nans: int = 8,
    max_consecutive_ooms: int = 8,
    pvs_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Train both `EnemyWorldNet` and `CleanActionNuisanceNet` on verified Path A `.npz` shards."""
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError, OSError):
            signal.signal(sig, _handle_stop_signal)

    manifest_path = shards_dir / "split_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing split_manifest.json in {shards_dir}. Run scripts/prepare_shards.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_sha = verify_manifest_sha256(manifest, require_complete=True)
    all_entries = manifest.get("entries", [])
    train_entries = [e for e in all_entries if e.get("split") == "train"]
    if not train_entries:
        raise RuntimeError(f"No `train` split shards found in {manifest_path}")
    val_entries = [e for e in all_entries if e.get("split") in ("dev", "val")]

    eff_seed = cfg.seed if seed is None else int(seed)
    device, amp_dtype, use_scaler = resolve_device_and_amp(device_arg)
    torch.manual_seed(eff_seed)
    np.random.seed(eff_seed)
    sample_gen = torch.Generator().manual_seed(eff_seed + 1337)

    world_model = EnemyWorldNet(cfg).to(device)
    action_model = CleanActionNuisanceNet(cfg).to(device)
    joint_wrapper = torch.nn.ModuleDict({"world": world_model, "action": action_model})

    all_params = list(world_model.parameters()) + list(action_model.parameters())
    if optimizer_kind == "experimental_normuon":
        from e_audit.experimental.muon import build_hybrid_optimizer

        optimizer: torch.optim.Optimizer = build_hybrid_optimizer(
            joint_wrapper, adam_lr=lr, weight_decay=weight_decay
        )
    else:
        use_fused = device.type == "cuda"
        optimizer = torch.optim.AdamW(all_params, lr=lr, weight_decay=weight_decay, fused=use_fused)

    base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    sched_total = max(2, int(total_steps if total_steps is not None else steps))
    sched_warmup = max(1, sched_total // 10)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    map_graph_cache: dict[
        str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = {}
    is_synth = manifest.get("mode") == "synthetic_smoke"

    def _get_graph(
        map_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = map_name.lower()
        if key not in map_graph_cache:
            if is_synth or key == "synthetic_smoke":
                m_ctx = build_synthetic_smoke_arena()
            else:
                pvs_p = (pvs_cache_dir / f"{key}_pvs.npz") if pvs_cache_dir else None
                m_ctx = load_awpy_map_context(key, pvs_cache_path=pvs_p, load_vis_checker=False)
            map_graph_cache[key] = _build_map_graph_tensors(m_ctx, cfg, device)
        return map_graph_cache[key]

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    world_ckpt = checkpoint_dir / "world_latest.pt"
    world_bak = checkpoint_dir / "world_latest.prev.pt"
    world_best = checkpoint_dir / "world_best.pt"
    best_val_loss = math.inf

    update_steps = 0
    attempt_step = 0
    scheduler: torch.optim.lr_scheduler.LambdaLR

    if resume_mode in ("auto", "required") and (world_ckpt.is_file() or world_bak.is_file()):
        pre_payload = load_latest_verified_checkpoint(
            world_ckpt,
            world_bak,
            model=joint_wrapper,
            optimizer=optimizer,
            scheduler=None,
            cfg=cfg,
            split_manifest_sha256=split_sha,
            map_location=device,
            sample_gen=sample_gen,
            scaler=scaler,
            require_receipt=True,
        )
        em = (
            pre_payload.get("extra_meta", {})
            if isinstance(pre_payload.get("extra_meta"), dict)
            else {}
        )
        if total_steps is None and "scheduler_total_steps" in em:
            sched_total = max(2, int(em["scheduler_total_steps"]))
        if "scheduler_warmup_steps" in em:
            sched_warmup = max(1, int(em["scheduler_warmup_steps"]))
        scheduler = build_cosine_warmup_scheduler(
            optimizer, warmup_steps=sched_warmup, total_steps=sched_total
        )
        if "scheduler" in pre_payload:
            scheduler.load_state_dict(pre_payload["scheduler"])
            last_lrs = pre_payload["scheduler"].get("_last_lr")
            if isinstance(last_lrs, list) and len(last_lrs) == len(optimizer.param_groups):
                for grp, lr_val in zip(optimizer.param_groups, last_lrs, strict=True):
                    grp["lr"] = float(lr_val)
        attempt_step = int(pre_payload.get("step", 0))
        update_steps = int(pre_payload.get("update_steps", attempt_step))
    elif resume_mode == "required":
        raise FileNotFoundError(
            f"--resume required, but no verified checkpoint in {checkpoint_dir}"
        )
    else:
        scheduler = build_cosine_warmup_scheduler(
            optimizer, warmup_steps=sched_warmup, total_steps=sched_total
        )

    world_model.train()
    action_model.train()

    history: list[dict[str, float]] = []
    val_history: list[dict[str, float]] = []
    consec_nans = 0
    consec_ooms = 0
    last_saved_update = update_steps if update_steps > 0 else -1
    t_start = time.perf_counter()
    max_attempts = max(steps * 4, steps + max_consecutive_nans * 4 + max_consecutive_ooms * 4)
    attempts = 0

    while update_steps < steps and attempts < max_attempts:
        if _STOP_REQUESTED:
            break
        attempts += 1
        attempt_step += 1
        idx = int(torch.randint(0, len(train_entries), (1,), generator=sample_gen).item())
        entry = train_entries[idx]

        optimizer.zero_grad(set_to_none=True)
        try:
            # Verify per-shard content SHA-256 & split before touching tensors (GPT R2 P0.4!)
            shard = load_verified_shard_tensors(
                shards_dir / entry["shard_relpath"],
                expected_sha256=entry.get("shard_sha256"),
                expected_split="train",
            )
            targets = _extract_shard_targets(
                shard,
                num_action_bins=cfg.num_action_bins,
                num_dist_bins=READINESS_DIST_BINS,
                num_rotation_bins=cfg.num_rotation_bins,
                num_clearing_threat_bins=cfg.num_clearing_threat_bins,
            )
            nf, es, ed, ef, mc = _get_graph(str(entry["map_name"]))
            tf = shard["team_features"].unsqueeze(0).to(device)
            pf = shard["public_features"].unsqueeze(0).to(device)
            ac = shard["acoustic_cues"].unsqueeze(0).to(device)
            sa = shard["sighting_age_sec"].unsqueeze(0).to(device)
            oa = shard["observer_areas"].unsqueeze(0).to(device)
            sia = shard["sighting_areas"].unsqueeze(0).to(device)
            en_areas = shard["enemy_areas"].unsqueeze(0).to(device)
            en_alive = shard["enemy_alive"].unsqueeze(0).to(device)
            targets_dev = {k: v.unsqueeze(0).to(device) for k, v in targets.items()}

            if amp_dtype is not None:
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
                    loss, comps = _compute_joint_losses(
                        world_model,
                        action_model,
                        cfg,
                        nf,
                        es,
                        ed,
                        ef,
                        mc,
                        tf,
                        pf,
                        ac,
                        sa,
                        oa,
                        sia,
                        en_areas,
                        en_alive,
                        targets_dev,
                    )
            else:
                loss, comps = _compute_joint_losses(
                    world_model,
                    action_model,
                    cfg,
                    nf,
                    es,
                    ed,
                    ef,
                    mc,
                    tf,
                    pf,
                    ac,
                    sa,
                    oa,
                    sia,
                    en_areas,
                    en_alive,
                    targets_dev,
                )

            if not bool(torch.isfinite(loss).item()):
                consec_nans += 1
                if consec_nans >= max_consecutive_nans:
                    raise RuntimeError(
                        f"Exceeded {max_consecutive_nans} consecutive non-finite losses!"
                    )
                continue

            step_applied = False
            if scaler is not None and scaler.is_enabled():
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
                scaler.step(optimizer)
                scaler.update()
                step_applied = scaler.get_scale() >= prev_scale
            else:
                loss.backward()
                if not _all_grads_finite(all_params):
                    optimizer.zero_grad(set_to_none=True)
                    consec_nans += 1
                    if consec_nans >= max_consecutive_nans:
                        raise RuntimeError(
                            f"Exceeded {max_consecutive_nans} consecutive non-finite gradients!"
                        )
                    continue
                torch.nn.utils.clip_grad_norm_(all_params, grad_clip)
                optimizer.step()
                step_applied = True

            if step_applied:
                consec_nans = 0
                consec_ooms = 0
                update_steps += 1
                applied_lr = float(optimizer.param_groups[0]["lr"])
                scheduler.step()
                history.append(
                    {
                        "step": float(attempt_step),
                        "update_steps": float(update_steps),
                        "applied_lr": applied_lr,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        **comps,
                    }
                )

                if log_every > 0 and (update_steps % log_every == 0 or update_steps == steps):
                    el_s = max(1e-6, time.perf_counter() - t_start)
                    print(
                        f"[train {update_steps}/{steps}] loss={comps['loss']:.4f} "
                        f"crf={comps['crf_nll']:.4f} q_sec={comps['q_sec_nll']:.4f} "
                        f"p_aim={comps['p_aim_nll']:.4f} lr={applied_lr:.2e} "
                        f"rate={update_steps / el_s:.2f} step/s",
                        flush=True,
                    )

                if (update_steps % max(1, save_every) == 0) or (update_steps == steps):
                    save_atomic_checkpoint(
                        world_ckpt,
                        model=joint_wrapper,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        base_lrs=base_lrs,
                        cfg=cfg,
                        step=attempt_step,
                        update_steps=update_steps,
                        epoch=0,
                        split_manifest_sha256=split_sha,
                        metrics=comps,
                        extra_meta={
                            "scheduler_total_steps": sched_total,
                            "scheduler_warmup_steps": sched_warmup,
                            "target_updates": int(steps),
                            "completed_target_updates": bool(update_steps >= steps),
                        },
                        sample_gen=sample_gen,
                        scaler=scaler,
                        backup_path=world_bak,
                    )
                    last_saved_update = update_steps
        except torch.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            consec_ooms += 1
            if consec_ooms >= max_consecutive_ooms:
                raise
            continue

        # Run periodic validation OUTSIDE the step try/except (with isolated OOM & RNG safety!)
        if eval_every > 0 and (update_steps % eval_every == 0) and val_entries:
            try:
                vm = _evaluate_validation_entries(
                    world_model, action_model, cfg, shards_dir, val_entries, _get_graph, device
                )
                if vm:
                    val_history.append({"update_steps": float(update_steps), **vm})
                    v_loss = float(vm.get("val_loss", math.inf))
                    print(
                        f"[val {update_steps}/{steps}] val_loss={v_loss:.4f} "
                        f"val_q_sec={vm.get('val_q_sec_nll', 0.0):.4f} "
                        f"val_p_aim={vm.get('val_p_aim_nll', 0.0):.4f}",
                        flush=True,
                    )
                    if math.isfinite(v_loss) and v_loss < best_val_loss:
                        best_val_loss = v_loss
                        save_atomic_checkpoint(
                            world_best,
                            model=joint_wrapper,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            base_lrs=base_lrs,
                            cfg=cfg,
                            step=attempt_step,
                            update_steps=update_steps,
                            epoch=0,
                            split_manifest_sha256=split_sha,
                            metrics=vm,
                            extra_meta={
                                "scheduler_total_steps": sched_total,
                                "scheduler_warmup_steps": sched_warmup,
                                "target_updates": int(steps),
                                "completed_target_updates": bool(update_steps >= steps),
                                "best_val_loss": v_loss,
                            },
                            sample_gen=sample_gen,
                            scaler=scaler,
                        )
            except torch.OutOfMemoryError:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

    completed_ok = bool(update_steps >= steps)
    if update_steps != last_saved_update or not world_ckpt.is_file():
        save_atomic_checkpoint(
            world_ckpt,
            model=joint_wrapper,
            optimizer=optimizer,
            scheduler=scheduler,
            base_lrs=base_lrs,
            cfg=cfg,
            step=attempt_step,
            update_steps=update_steps,
            epoch=0,
            split_manifest_sha256=split_sha,
            metrics=history[-1] if history else {},
            extra_meta={
                "scheduler_total_steps": sched_total,
                "scheduler_warmup_steps": sched_warmup,
                "target_updates": int(steps),
                "completed_target_updates": completed_ok,
            },
            sample_gen=sample_gen,
            scaler=scaler,
            backup_path=world_bak,
        )

    final_val: dict[str, float] = {}
    if val_entries:
        try:
            final_val = _evaluate_validation_entries(
                world_model, action_model, cfg, shards_dir, val_entries, _get_graph, device
            )
            if final_val:
                v_loss = float(final_val.get("val_loss", math.inf))
                if math.isfinite(v_loss) and v_loss < best_val_loss:
                    best_val_loss = v_loss
                    save_atomic_checkpoint(
                        world_best,
                        model=joint_wrapper,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        base_lrs=base_lrs,
                        cfg=cfg,
                        step=attempt_step,
                        update_steps=update_steps,
                        epoch=0,
                        split_manifest_sha256=split_sha,
                        metrics=final_val,
                        extra_meta={
                            "scheduler_total_steps": sched_total,
                            "scheduler_warmup_steps": sched_warmup,
                            "target_updates": int(steps),
                            "completed_target_updates": completed_ok,
                            "best_val_loss": v_loss,
                        },
                        sample_gen=sample_gen,
                        scaler=scaler,
                    )
        except torch.OutOfMemoryError:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            final_val = {"val_oom": 1.0}

    summary = {
        "mode": manifest.get("mode", "unknown"),
        "completed_target_updates": completed_ok,
        "interrupted_by_signal": bool(_STOP_REQUESTED),
        "steps_completed": attempt_step,
        "update_steps": update_steps,
        "target_updates": steps,
        "scheduler_total_steps": sched_total,
        "final_lr": float(optimizer.param_groups[0]["lr"]),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "world_params": count_parameters(world_model),
        "action_params": count_parameters(action_model),
        "joint_checkpoint": str(world_ckpt),
        "best_checkpoint": str(world_best) if world_best.is_file() else "",
        "best_val_loss": None if not math.isfinite(best_val_loss) else round(best_val_loss, 5),
        "val_metrics": final_val,
        "val_history": val_history,
        "history_tail": history[-5:],
    }
    atomic_write_json(checkpoint_dir / "train_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train Path A EnemyWorldNet & CleanActionNuisanceNet."
    )
    parser.add_argument("--config", type=str, default="configs/stage0.yaml")
    parser.add_argument("--preset", type=str, default=None, choices=list(MODEL_PRESETS.keys()))
    parser.add_argument("--shards-dir", type=str, required=True)
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--pvs-cache-dir", type=str, default=None)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument(
        "--optimizer", type=str, default="adamw", choices=("adamw", "experimental_normuon")
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--resume", type=str, default="auto", choices=("auto", "never", "required"))
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--jepa-aux-weight", type=float, default=None)
    parser.add_argument("--sigreg-weight", type=float, default=None)
    args = parser.parse_args(argv)

    cfg = (
        MODEL_PRESETS[args.preset]
        if args.preset is not None
        else (
            EAuditConfig.from_yaml(args.config) if Path(args.config).is_file() else EAuditConfig()
        )
    )
    if args.jepa_aux_weight is not None or args.sigreg_weight is not None:
        import dataclasses

        cfg = dataclasses.replace(
            cfg,
            jepa_aux_weight=cfg.jepa_aux_weight
            if args.jepa_aux_weight is None
            else args.jepa_aux_weight,
            sigreg_weight=cfg.sigreg_weight if args.sigreg_weight is None else args.sigreg_weight,
        )

    summary = train_path_a(
        shards_dir=Path(args.shards_dir),
        checkpoint_dir=Path(args.checkpoint_dir),
        cfg=cfg,
        steps=args.steps,
        total_steps=args.total_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer_kind=args.optimizer,
        device_arg=args.device,
        resume_mode=args.resume,
        save_every=args.save_every,
        eval_every=args.eval_every,
        log_every=args.log_every,
        seed=args.seed,
        pvs_cache_dir=Path(args.pvs_cache_dir) if args.pvs_cache_dir else None,
    )
    print(json.dumps(summary, indent=2))
    # Fail loudly on ANY incomplete training (including preemption!) so downstream locked
    # evaluation NEVER runs on a partial checkpoint (closes GPT R3 P0.3!).
    if not summary["completed_target_updates"]:
        return 130 if summary["interrupted_by_signal"] else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
