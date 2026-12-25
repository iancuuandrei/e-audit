"""Command-line interface for Path A Server-Native E-AUDIT."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np

from e_audit.config import MODEL_PRESETS, EAuditConfig
from e_audit.data.schema import (
    VALID_ALIVE,
    VALID_POS,
    VALID_TEAM,
    VALID_VEL,
    VALID_VIEW,
    VALID_WEAPON,
    CanonicalRound,
)
from e_audit.eval.audit import audit_round_path_a
from e_audit.eval.copula_evalues import (
    clopper_pearson_upper,
    contemporaneous_portfolio_eprocess,
    plain_ebh_ban_wave,
    sparse_toggle_wealth_trajectories,
)
from e_audit.models.action_nuisance import CleanActionNuisanceNet
from e_audit.models.enemy_world import EnemyWorldNet, count_parameters
from e_audit.native.accel import native_backend_info
from e_audit.physics.maps import MapContext, build_grid_map_context


def build_synthetic_smoke_arena() -> MapContext:
    """Build a small 16x16 triangulated walled corridor arena strictly for synthetic smoke tests."""
    walls = np.zeros((16, 16), dtype=np.bool_)
    walls[8, 1:15] = True  # Solid wall dividing CT (x < 8) and T (x > 8)
    walls[8, 7] = False  # Narrow doorway
    return build_grid_map_context(
        16, 16, spacing_units=128.0, wall_mask=walls, map_name="synthetic_smoke"
    )


def simulate_synthetic_smoke_round(
    map_ctx: MapContext,
    *,
    steps: int = 32,
    esp_tracking: bool = False,
    seed: int = 0,
) -> CanonicalRound:
    """Generate one clearly labeled synthetic smoke round (clean vs injected occluded tracking)."""
    rng = np.random.default_rng(seed)
    n_p = 10
    ticks = np.arange(steps, dtype=np.int64) * 16 + 1024
    dt_ticks = np.full(steps, 16, dtype=np.int16)
    dt_ticks[0] = 0
    pos = np.zeros((steps, n_p, 3), dtype=np.float32)
    vel = np.zeros((steps, n_p, 3), dtype=np.float32)
    yaw = np.zeros((steps, n_p), dtype=np.float32)
    pitch = np.zeros((steps, n_p), dtype=np.float32)
    alive = np.ones((steps, n_p), dtype=np.bool_)
    team = np.zeros((steps, n_p), dtype=np.int8)
    team[:, :5] = 3  # CT on left side of wall
    team[:, 5:] = 2  # T on right side of wall
    valid_bits = np.full(
        (steps, n_p),
        VALID_POS | VALID_VIEW | VALID_VEL | VALID_ALIVE | VALID_TEAM | VALID_WEAPON,
        dtype=np.uint32,
    )
    w_cls = np.ones((steps, n_p), dtype=np.int8)  # rifles
    reloading = np.zeros((steps, n_p), dtype=np.bool_)
    util_thrown = np.zeros((steps, n_p), dtype=np.bool_)

    # Place CTs strictly left of wall (-512..-256) and Ts strictly right (+256..+640)
    for k in range(5):
        pos[:, k, 0] = -448.0 + 32.0 * (k % 2)
        pos[:, k, 1] = -512.0 + 256.0 * k
        pos[:, k, 2] = 0.0
        # Moving T behind wall
        y_start = float(rng.uniform(-640.0, 640.0))
        y_dir = float(rng.choice([-1.0, 1.0]))
        for t in range(steps):
            ty = float(np.clip(y_start + y_dir * 28.0 * t + rng.normal(0.0, 18.0), -896.0, 896.0))
            tx = float(np.clip(384.0 + 64.0 * math.sin(0.2 * t + k), 256.0, 768.0))
            pos[t, 5 + k] = [tx, ty, 0.0]

    # Player 0 scans/moves cleanly (independent of hidden enemy) or uses ESP/radar
    cur_yaw = float(rng.uniform(-180.0, 180.0))
    cur_move = float(rng.uniform(-180.0, 180.0))
    for t in range(steps):
        if t == 0:
            yaw[t, 0] = cur_yaw
            mr = math.radians(cur_move)
            vel[t, 0] = [120.0 * math.cos(mr), 120.0 * math.sin(mr), 0.0]
        elif esp_tracking:
            rel = pos[t, 5:, :2] - pos[t, 0, :2]
            nearest = int(np.argmin(np.hypot(rel[:, 0], rel[:, 1])))
            target_yaw = math.degrees(math.atan2(float(rel[nearest, 1]), float(rel[nearest, 0])))
            yaw[t, 0] = float(target_yaw + rng.normal(0.0, 5.0))
            c_xy = np.mean(pos[t, 5:, :2], axis=0) - pos[t, 0, :2]
            rot_ang = math.atan2(float(c_xy[1]), float(c_xy[0])) + float(rng.normal(0.0, 0.12))
            vel[t, 0] = [160.0 * math.cos(rot_ang), 160.0 * math.sin(rot_ang), 0.0]
        else:
            # Independent random clean scans & movement
            cur_yaw = float(((cur_yaw + rng.normal(0.0, 35.0) + 180.0) % 360.0) - 180.0)
            cur_move = float(((cur_move + rng.normal(0.0, 40.0) + 180.0) % 360.0) - 180.0)
            yaw[t, 0] = cur_yaw
            mr = math.radians(cur_move)
            vel[t, 0] = [140.0 * math.cos(mr), 140.0 * math.sin(mr), 0.0]
        for k in range(1, 5):
            yaw[t, k] = float(rng.uniform(-180.0, 180.0))
        for k in range(5, 10):
            yaw[t, k] = 180.0

    # Inject occasional readiness switches & grenade throws for player 0
    for t in range(4, steps, 6):
        w_cls[t - 1, 0] = 3  # knife
        if esp_tracking:
            rel = pos[t, 5:, :2] - pos[t, 0, :2]
            min_d = float(np.min(np.hypot(rel[:, 0], rel[:, 1])))
            w_cls[t, 0] = 1 if min_d < 900.0 else 3
        else:
            w_cls[t, 0] = 1 if float(rng.random()) < 0.5 else 3
    for t in range(10, steps, 12):
        w_cls[t - 1, 0] = 4  # grenade in hand at t-1
        util_thrown[t, 0] = True

    return CanonicalRound(
        source_dataset="synthetic_smoke",
        match_id=f"synthetic_smoke_{seed}",
        round_idx=seed + 1,
        map_name=map_ctx.map_name,
        step_hz=4,
        ticks=ticks,
        dt_ticks=dt_ticks,
        positions=pos,
        velocities=vel,
        yaws_deg=yaw,
        pitches_deg=pitch,
        alive=alive,
        team_num=team,
        valid_bits=valid_bits,
        grounded=np.ones((steps, n_p), dtype=np.bool_),
        duck_amount=np.zeros((steps, n_p), dtype=np.float32),
        is_walking=np.zeros((steps, n_p), dtype=np.bool_),
        is_scoped=np.zeros((steps, n_p), dtype=np.bool_),
        is_reloading=reloading,
        weapon_id=np.full((steps, n_p), 7, dtype=np.int32),
        weapon_class=w_cls,
        is_silenced=np.zeros((steps, n_p), dtype=np.bool_),
        firearm_fired=np.zeros((steps, n_p), dtype=np.bool_),
        button_fire_held=np.zeros((steps, n_p), dtype=np.bool_),
        footstep_count=np.zeros((steps, n_p), dtype=np.uint8),
        footstep_source_observed=False,
        flash_duration_total=np.zeros((steps, n_p), dtype=np.float32),
        flash_elapsed_sec=np.full((steps, n_p), 99.0, dtype=np.float32),
        has_bomb=np.zeros((steps, n_p), dtype=np.bool_),
        health=np.full((steps, n_p), 100, dtype=np.int16),
        armor=np.full((steps, n_p), 100, dtype=np.int16),
        equipment_value=np.full((steps, n_p), 4200, dtype=np.int32),
        bomb_planted=np.zeros(steps, dtype=np.bool_),
        bomb_site=np.full(steps, -1, dtype=np.int8),
        bomb_xyz=np.full((steps, 3), np.nan, dtype=np.float32),
        utility_thrown=util_thrown,
        roster_ids=tuple(f"sim_p{i}" for i in range(n_p)),
    )


def _cmd_verify_backend() -> dict[str, Any]:
    info: dict[str, Any] = {"native": native_backend_info()}
    try:
        import torch

        try:
            bf16_ok = bool(
                torch.cuda.is_available()
                and torch.cuda.is_bf16_supported(including_emulation=False)
            )
        except TypeError:
            bf16_ok = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        info["torch"] = {
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "bf16_supported": bf16_ok,
        }
    except ImportError:
        info["torch"] = {"available": False}
    try:
        import awpy  # type: ignore[import-not-found]

        info["awpy"] = {"available": True, "version": getattr(awpy, "__version__", "unknown")}
    except ImportError:
        info["awpy"] = {"available": False}
    return info


def _cmd_inspect_presets() -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name, cfg in MODEL_PRESETS.items():
        wm = EnemyWorldNet(cfg)
        am = CleanActionNuisanceNet(cfg)
        report[name] = {
            "d_model": cfg.d_model,
            "n_layers": cfg.n_layers,
            "gnn_layers": cfg.gnn_layers,
            "step_hz": cfg.step_hz,
            "enemy_world_params": count_parameters(wm),
            "action_nuisance_params": count_parameters(am),
            "total_params": count_parameters(wm) + count_parameters(am),
        }
    return report


def _cmd_synthetic_smoke_audit(rounds: int, alpha: float) -> dict[str, Any]:
    """Run an explicitly synthetic sanity check (NOT a real CS2 benchmark!)."""
    cfg = MODEL_PRESETS["tiny"]
    arena = build_synthetic_smoke_arena()
    t0 = time.perf_counter()

    clean_aim, clean_rdy, clean_rot_t, clean_rot_a, clean_clr, clean_utl, clean_ecrt = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    esp_aim, esp_rdy, esp_rot_t, esp_rot_a, esp_clr, esp_utl, esp_ecrt = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for r in range(rounds):
        r_clean = simulate_synthetic_smoke_round(arena, steps=140, esp_tracking=False, seed=100 + r)
        s_clean, _ = audit_round_path_a(
            r_clean, arena, cfg, observer_team=3, run_ffbs_ecrt_comparator=False, seed=200 + r
        )
        p0_c = s_clean[0]
        clean_aim.append(p0_c.copula_aim_evalue)
        clean_rdy.append(p0_c.copula_readiness_evalue)
        clean_rot_t.append(p0_c.copula_rotation_toward_evalue)
        clean_rot_a.append(p0_c.copula_rotation_avoid_evalue)
        clean_clr.append(p0_c.copula_clearing_evalue)
        clean_utl.append(p0_c.copula_utility_evalue)
        clean_ecrt.append(p0_c.ecrt_round_evalue)

        r_esp = simulate_synthetic_smoke_round(arena, steps=140, esp_tracking=True, seed=500 + r)
        s_esp, _ = audit_round_path_a(
            r_esp, arena, cfg, observer_team=3, run_ffbs_ecrt_comparator=False, seed=600 + r
        )
        p0_e = s_esp[0]
        esp_aim.append(p0_e.copula_aim_evalue)
        esp_rdy.append(p0_e.copula_readiness_evalue)
        esp_rot_t.append(p0_e.copula_rotation_toward_evalue)
        esp_rot_a.append(p0_e.copula_rotation_avoid_evalue)
        esp_clr.append(p0_e.copula_clearing_evalue)
        esp_utl.append(p0_e.copula_utility_evalue)
        esp_ecrt.append(p0_e.ecrt_round_evalue)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    w_aim, w_rdy, w_rot, w_clr, w_utl = cfg.channel_weights_tuple
    ch_w = np.array([w_aim, w_rdy, 0.65 * w_rot, 0.35 * w_rot, w_clr, w_utl], dtype=np.float64)
    ch_names = ("aim", "readiness", "rotation_toward", "rotation_avoid", "clearing", "utility")
    clean_port = contemporaneous_portfolio_eprocess(
        np.vstack([clean_aim, clean_rdy, clean_rot_t, clean_rot_a, clean_clr, clean_utl]),
        channel_weights=ch_w,
        channel_names=ch_names,
    )
    esp_port = contemporaneous_portfolio_eprocess(
        np.vstack([esp_aim, esp_rdy, esp_rot_t, esp_rot_a, esp_clr, esp_utl]),
        channel_weights=ch_w,
        channel_names=ch_names,
    )
    clean_rot = clean_rot_t
    esp_rot = esp_rot_t
    _, clean_ecrt_lw, clean_ecrt_term = sparse_toggle_wealth_trajectories(
        np.asarray([clean_ecrt], dtype=np.float64)
    )
    _, esp_ecrt_lw, esp_ecrt_term = sparse_toggle_wealth_trajectories(
        np.asarray([esp_ecrt], dtype=np.float64)
    )
    # Plain e-BH on terminal (never running-max!) portfolio e-values
    ebh_flags, ebh_k = plain_ebh_ban_wave(
        np.array(
            [
                float(clean_port["portfolio_terminal_evalue"]),
                float(esp_port["portfolio_terminal_evalue"]),
            ],
            dtype=np.float64,
        ),
        fdr_alpha=alpha,
    )
    thr = math.log(1.0 / alpha)
    return {
        "note": "SYNTHETIC SMOKE CHECK ONLY — not a real CS2 empirical benchmark.",
        "rounds": rounds,
        "alpha": alpha,
        "threshold_log_wealth": round(thr, 4),
        "elapsed_ms_per_round": round(elapsed_ms / max(1, 2 * rounds), 3),
        "clean_mean_copula_aim_e": round(float(np.mean(clean_aim)), 4),
        "clean_mean_copula_rotation_e": round(float(np.mean(clean_rot)), 4),
        "clean_mean_copula_clearing_e": round(float(np.mean(clean_clr)), 4),
        "clean_mean_copula_utility_e": round(float(np.mean(clean_utl)), 4),
        "clean_portfolio_max_log_wealth": round(float(clean_port["portfolio_max_log_wealth"]), 4),
        "clean_flagged": bool(float(clean_port["portfolio_max_log_wealth"]) >= thr),
        "esp_mean_copula_aim_e": round(float(np.mean(esp_aim)), 4),
        "esp_mean_copula_rotation_e": round(float(np.mean(esp_rot)), 4),
        "esp_mean_copula_clearing_e": round(float(np.mean(esp_clr)), 4),
        "esp_mean_copula_utility_e": round(float(np.mean(esp_utl)), 4),
        "esp_portfolio_max_log_wealth": round(float(esp_port["portfolio_max_log_wealth"]), 4),
        "esp_flagged": bool(float(esp_port["portfolio_max_log_wealth"]) >= thr),
        "ecrt_clean_max_log_wealth": round(float(clean_ecrt_lw[0]), 4),
        "ecrt_esp_max_log_wealth": round(float(esp_ecrt_lw[0]), 4),
        "plain_ebh_flags_clean_vs_esp": [bool(x) for x in ebh_flags.tolist()],
        "plain_ebh_rejections": int(ebh_k),
        "example_clopper_pearson_upper_318_zero_fp": round(clopper_pearson_upper(0, 318), 6),
        "ecrt_terminal_e": [round(float(clean_ecrt_term[0]), 4), round(float(esp_ecrt_term[0]), 4)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="e-audit", description="Path A Server-Native E-AUDIT CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify-backend", help="Inspect C++20 native DLL, PyTorch, and awpy versions.")
    sub.add_parser("inspect-presets", help="Inspect EnemyWorldNet + CleanActionNuisanceNet sizes.")

    p_smoke = sub.add_parser(
        "synthetic-smoke-audit",
        help="Run a fast synthetic smoke audit (clearly labeled non-real sanity check).",
    )
    p_smoke.add_argument("--rounds", type=int, default=16)
    p_smoke.add_argument("--alpha", type=float, default=1e-2)

    p_cfg = sub.add_parser("validate-config", help="Validate a YAML EAuditConfig file.")
    p_cfg.add_argument("config_path", type=str)

    args = parser.parse_args(argv)
    if args.command == "verify-backend":
        print(json.dumps(_cmd_verify_backend(), indent=2))
    elif args.command == "inspect-presets":
        print(json.dumps(_cmd_inspect_presets(), indent=2))
    elif args.command == "synthetic-smoke-audit":
        print(json.dumps(_cmd_synthetic_smoke_audit(args.rounds, args.alpha), indent=2))
    elif args.command == "validate-config":
        cfg = EAuditConfig.from_yaml(args.config_path)
        print(json.dumps(cfg.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
