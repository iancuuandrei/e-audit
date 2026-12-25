"""Adversarial Native C++20, Real `awpy 3.7.0` Geometry, Parity & Physics Tests."""

from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest

from e_audit.baselines.graph_filter import GraphFeynmanKacSmoother
from e_audit.config import MODEL_PRESETS
from e_audit.data.schema import VALID_POS, VALID_VIEW, CanonicalRound
from e_audit.eval.audit import _collect_listener_cues, audit_round_path_a
from e_audit.native.accel import (
    native_available,
    nav_apsp_native,
    nav_build_transitions,
)
from e_audit.physics.acoustics import AcousticObservationModel, fetch_flac_member_range
from e_audit.physics.maps import (
    LOCATE_AIRBORNE,
    LOCATE_GROUNDED,
    LOCATE_UNSUPPORTED,
    MapContext,
    build_grid_map_context,
    load_awpy_map_context,
    map_context_from_awpy_object,
)
from e_audit.physics.observations import compute_team_broad_potentials, in_3d_frustum


def _make_multifloor_map() -> MapContext:
    fake_nav = type(
        "FakeNav",
        (),
        {
            "areas": {
                100: {
                    "area_id": 100,
                    "corners": [
                        (0.0, 0.0, -392.0),
                        (200.0, 0.0, -392.0),
                        (200.0, 200.0, -392.0),
                        (0.0, 200.0, -392.0),
                    ],
                    "centroid": (100.0, 100.0, -392.0),
                    "connections": [102],
                },
                101: {
                    "area_id": 101,
                    "corners": [
                        (0.0, 0.0, -513.0),
                        (200.0, 0.0, -513.0),
                        (200.0, 200.0, -513.0),
                        (0.0, 200.0, -513.0),
                    ],
                    "centroid": (100.0, 100.0, -513.0),
                    "connections": [102],
                },
                102: {
                    "area_id": 102,
                    "corners": [
                        (200.0, 0.0, -513.0),
                        (400.0, 0.0, -392.0),
                        (400.0, 200.0, -392.0),
                        (200.0, 200.0, -513.0),
                    ],
                    "centroid": (300.0, 100.0, -452.5),
                    "connections": [100, 101],
                },
            }
        },
    )()
    return map_context_from_awpy_object(fake_nav, "multifloor_nuke_fixture")


def test_real_awpy_37_de_mirage_multihop_snap_and_unified_features() -> None:
    """GPT P0.7 & Opus P1 #2/#3/#14 Gate on REAL `awpy 3.7.0` de_mirage `.nav` + `.mesh`!"""
    try:
        import awpy.data  # type: ignore[import-not-found]
    except ImportError:
        pytest.skip("awpy not installed")

    nav_p = awpy.data.nav_path("de_mirage")
    mesh_p = awpy.data.mesh_path("de_mirage")
    if not (nav_p.is_file() and mesh_p.is_file()):
        pytest.skip("de_mirage awpy assets not downloaded locally")

    ctx = load_awpy_map_context("de_mirage", load_vis_checker=True)
    assert ctx.num_nodes > 2000
    assert ctx.num_tris >= ctx.num_nodes
    assert ctx.vis_checker is not None

    # 1. GPT P0.7 & Opus P1 #2: Multihop reachability MUST actually expand beyond 1 hop
    #    AND specifically recover Mirage's `4 -> 5 -> 7` (17.68 HU) route!
    es1, ed1, _ = ctx.build_reachable_graph(max_step_dist=96.0, max_hops=1)
    es3, ed3, _ = ctx.build_reachable_graph(max_step_dist=96.0, max_hops=3)
    assert int(es3.shape[0]) > int(es1.shape[0]), "3-hop graph failed to expand beyond 1-hop!"
    has_4_to_7 = bool(np.any((es3 == 4) & (ed3 == 7)))
    assert has_4_to_7, "Missing de_mirage 2-hop edge 4 -> 7 (17.68 HU)!"

    # 2. Opus P1 #14 & GPT P2: Node feature 13 MUST match exact diag(P^8), NOT fabricated blend!
    nf = ctx.build_map_invariant_node_features()
    assert nf.shape == (ctx.num_nodes, 16) and np.all(np.isfinite(nf))
    _, bwd_ip, bwd_idx, bwd_lw = ctx.get_transitions(stay_prob=0.25)
    v = ctx.num_nodes
    p_mat = np.zeros((v, v), dtype=np.float32)
    for u in range(v):
        s, e = int(bwd_ip[u]), int(bwd_ip[u + 1])
        p_mat[u, bwd_idx[s:e]] = np.exp(bwd_lw[s:e]).astype(np.float32)
    p2 = p_mat @ p_mat
    p4 = p2 @ p2
    p8 = p4 @ p4
    max_p8_err = float(np.max(np.abs(nf[:, 13] - np.diag(p8))))
    assert max_p8_err < 1e-4, f"Feature 13 diverged from exact diag(P^8) by {max_p8_err}"

    # 3. GPT P1 #10: z_tolerance=0.0 at centroid +2 HU MUST return AIRBORNE in BOTH backends!
    pt_z2 = ctx.coords[0:1].copy()
    pt_z2[0, 2] += 2.0
    loc_cpp = ctx.locate_batch(pt_z2, z_tolerance=0.0, use_native=True)
    loc_py = ctx.locate_batch(pt_z2, z_tolerance=0.0, use_native=False)
    assert int(loc_cpp.status[0]) == LOCATE_AIRBORNE
    assert int(loc_py.status[0]) == LOCATE_AIRBORNE

    # 4. Direct Rust VisibilityChecker raycasting works without X-ray
    starts = ctx.coords[:16].copy()
    starts[:, 2] += 63.97
    ends = ctx.coords[16:32].copy()
    ends[:, 2] += 52.0
    vis = ctx.check_direct_visibility_rays(starts, ends)
    assert vis.shape == (16,) and int(np.sum(vis)) < 16


def test_multifloor_polygon_snap_and_gpt_p1_10_parity_regressions() -> None:
    """Exact 3D containment + 2.6 HU edge snap (Opus P1 #3) + ALL 4 GPT P1 #10 parity fixes!"""
    assert native_available(), "C++20 native engine must be compiled!"
    ctx = _make_multifloor_map()

    # Opus P1 #3: point 2.6 HU outside square [0, 200] x [0, 200] at x=-2.6 snaps cleanly!
    pts = np.array(
        [
            [50.0, 50.0, -513.0],
            [50.0, 50.0, -392.0],
            [300.0, 100.0, -452.5],
            [50.0, 50.0, -332.0],
            [-2.6, 100.0, -392.0],  # 2.6 HU off polygon edge -> snaps to area 100!
            [9999.0, 9999.0, 0.0],
        ],
        dtype=np.float32,
    )
    res_cpp = ctx.locate_batch(pts, snap_radius_xy=24.0, use_native=True)
    res_py = ctx.locate_batch(pts, snap_radius_xy=24.0, use_native=False)
    assert np.array_equal(res_cpp.area_idx, res_py.area_idx)
    assert np.array_equal(res_cpp.status, res_py.status)
    assert (
        int(ctx.area_ids[res_cpp.area_idx[0]]) == 101 and int(res_cpp.status[0]) == LOCATE_GROUNDED
    )
    assert (
        int(ctx.area_ids[res_cpp.area_idx[1]]) == 100 and int(res_cpp.status[1]) == LOCATE_GROUNDED
    )
    assert (
        int(ctx.area_ids[res_cpp.area_idx[2]]) == 102 and abs(float(res_cpp.z_residual[2])) < 1e-3
    )
    assert (
        int(ctx.area_ids[res_cpp.area_idx[3]]) == 100 and int(res_cpp.status[3]) == LOCATE_AIRBORNE
    )
    assert (
        int(ctx.area_ids[res_cpp.area_idx[4]]) == 100 and int(res_cpp.status[4]) == LOCATE_GROUNDED
    )
    assert int(res_cpp.area_idx[5]) == -1 and int(res_cpp.status[5]) == LOCATE_UNSUPPORTED

    # Without snap radius, -2.6 HU outside is unsupported in both backends
    res_nosnap = ctx.locate_batch(pts[4:5], snap_radius_xy=0.0, use_native=True)
    assert int(res_nosnap.status[0]) == LOCATE_UNSUPPORTED

    # GPT P1 #10 #1: APSP ten 0.1 edges vs direct float32 successor of 1.0 -> exact C++/Py parity!
    # Nodes 0..10 chain (weight 0.1 each -> sum 1.0) + direct edge 0->10 weight nextafter(1, 2)
    next_one = float(np.nextafter(np.float32(1.0), np.float32(2.0)))
    indptr = [0]
    indices: list[int] = []
    dists: list[float] = []
    for u in range(11):
        if u == 0:
            indices.extend([1, 10])
            dists.extend([0.1, next_one])
        elif u < 10:
            indices.append(u + 1)
            dists.append(0.1)
        indptr.append(len(indices))
    d_cpp, nh_cpp = nav_apsp_native(
        np.asarray(indptr, dtype=np.int32),
        np.asarray(indices, dtype=np.int32),
        np.asarray(dists, dtype=np.float32),
        return_next_hop=True,
        use_native=True,
    )
    d_py, nh_py = nav_apsp_native(
        np.asarray(indptr, dtype=np.int32),
        np.asarray(indices, dtype=np.int32),
        np.asarray(dists, dtype=np.float32),
        return_next_hop=True,
        use_native=False,
    )
    assert nh_cpp is not None and nh_py is not None
    assert int(nh_cpp[0, 10]) == int(nh_py[0, 10])
    assert abs(float(d_cpp[0, 10]) - float(d_py[0, 10])) < 1e-6

    # GPT P1 #10 #2: Standing eye override 160 HU at target 100 HU away -> exact C++/Py parity!
    arena_eye = build_grid_map_context(2, 2, spacing_units=100.0)
    pos_eye = np.zeros((1, 10, 3), dtype=np.float32)
    pos_eye[0, 0] = arena_eye.coords[0]
    rnd_eye = CanonicalRound(
        source_dataset="test",
        match_id="eye_parity",
        round_idx=1,
        map_name="grid",
        step_hz=4,
        ticks=np.array([64], dtype=np.int64),
        dt_ticks=np.array([0], dtype=np.int16),
        positions=pos_eye,
        velocities=np.zeros((1, 10, 3), dtype=np.float32),
        yaws_deg=np.zeros((1, 10), dtype=np.float32),
        pitches_deg=np.zeros((1, 10), dtype=np.float32),
        alive=np.array([[True] + [False] * 9], dtype=np.bool_),
        team_num=np.array([[3] * 5 + [2] * 5], dtype=np.int8),
        valid_bits=np.full((1, 10), VALID_POS | VALID_VIEW, dtype=np.uint32),
        grounded=np.ones((1, 10), dtype=np.bool_),
        duck_amount=np.zeros((1, 10), dtype=np.float32),
        is_walking=np.zeros((1, 10), dtype=np.bool_),
        is_scoped=np.zeros((1, 10), dtype=np.bool_),
        is_reloading=np.zeros((1, 10), dtype=np.bool_),
        weapon_id=np.ones((1, 10), dtype=np.int32),
        weapon_class=np.ones((1, 10), dtype=np.int8),
        is_silenced=np.zeros((1, 10), dtype=np.bool_),
        firearm_fired=np.zeros((1, 10), dtype=np.bool_),
        button_fire_held=np.zeros((1, 10), dtype=np.bool_),
        footstep_count=np.zeros((1, 10), dtype=np.uint8),
        footstep_source_observed=False,
        flash_duration_total=np.zeros((1, 10), dtype=np.float32),
        flash_elapsed_sec=np.full((1, 10), 99.0, dtype=np.float32),
        has_bomb=np.zeros((1, 10), dtype=np.bool_),
        health=np.full((1, 10), 100, dtype=np.int16),
        armor=np.full((1, 10), 100, dtype=np.int16),
        equipment_value=np.full((1, 10), 4000, dtype=np.int32),
        bomb_planted=np.zeros(1, dtype=np.bool_),
        bomb_site=np.full(1, -1, dtype=np.int8),
        bomb_xyz=np.full((1, 3), np.nan, dtype=np.float32),
        roster_ids=tuple(f"p{i}" for i in range(10)),
    )
    cfg_eye = dataclasses.replace(MODEL_PRESETS["tiny"], eye_height_standing=160.0)
    t_areas = np.zeros((1, 5), dtype=np.int32)
    pot_cpp = compute_team_broad_potentials(
        rnd_eye,
        arena_eye,
        cfg_eye,
        observer_slots=(0, 1, 2, 3, 4),
        team_areas=t_areas,
        use_native=True,
    )
    pot_py = compute_team_broad_potentials(
        rnd_eye,
        arena_eye,
        cfg_eye,
        observer_slots=(0, 1, 2, 3, 4),
        team_areas=t_areas,
        use_native=False,
    )
    assert np.allclose(pot_cpp, pot_py, atol=1e-9)

    # GPT P1 #10 #4: Duplicate self-loop on isolated source -> total mass == 1.0 (NOT 2.0!)
    ip_dup = np.array([0, 2], dtype=np.int32)
    idx_dup = np.array([0, 0], dtype=np.int32)
    d_dup = np.array([0.0, 0.0], dtype=np.float32)
    for use_native in (True, False):
        _, o_ip, _, o_lw = nav_build_transitions(
            ip_dup, idx_dup, d_dup, stay_prob=0.4, use_native=use_native
        )
        assert abs(float(np.sum(np.exp(o_lw[o_ip[0] : o_ip[1]]))) - 1.0) < 1e-12


def test_ffbs_log_domain_underflow_e_inf_centering_and_ecrt_inconsistency_surfacing() -> None:
    """GPT P1 #3 (log_z=-750.69), P1 #5 (+301 -> 1.0 & uncapped ratio) & P1 #4 surfacing!"""
    # 1. GPT R1 P1 #3 & R2 P1: steep reversal `[0,250]x3 + [250,0]x3` AND `[0,250]x4 + pin 1`!
    ip = np.array([0, 1, 2], dtype=np.int32)
    idx = np.array([0, 1], dtype=np.int32)
    d = np.array([0.0, 0.0], dtype=np.float32)
    coords = np.array([[0.0, 0.0, 0.0], [200.0, 0.0, 0.0]], dtype=np.float32)
    sm = GraphFeynmanKacSmoother(ip, idx, d, coords, stay_prob=1.0)

    # 1a) Reversal without pin: both paths have equal mass exp(-750)/2 -> exact log_z = -750.0!
    pot_rev = np.array([[0.0, 250.0]] * 3 + [[250.0, 0.0]] * 3, dtype=np.float64)
    res_rev = sm.sample_ffbs(pot_rev, num_samples=64, return_gamma=True, seed=7)
    assert not res_rev.inconsistent
    assert abs(res_rev.log_z - (-750.0)) < 1e-6
    assert res_rev.gamma is not None and np.allclose(res_rev.gamma, 0.5, atol=1e-9)
    assert set(np.unique(res_rev.node_trajs[:, 0]).tolist()) == {0, 1}

    # 1a-bis) GPT R3 P1 cumulative underflow ([0,25]x30 + [25,0]x30 -> exact -750, NOT -750.693!)
    pot_cum = np.array([[0.0, 25.0]] * 30 + [[25.0, 0.0]] * 30, dtype=np.float64)
    for use_native in (True, False):
        res_cum = sm.sample_ffbs(
            pot_cum, num_samples=64, return_gamma=True, use_native=use_native, seed=13
        )
        assert not res_cum.inconsistent
        assert abs(res_cum.log_z - (-750.0)) < 1e-6
        assert res_cum.gamma is not None and np.allclose(res_cum.gamma, 0.5, atol=1e-9)
        assert set(np.unique(res_cum.node_trajs[:, 0]).tolist()) == {0, 1}

    # 1b) Hard pin after 4 steep rows: exact log-domain backward gamma[0, 1] == 1.0!
    pot_pin = np.array([[0.0, 250.0]] * 4, dtype=np.float64)
    for use_native in (True, False):
        res = sm.sample_ffbs(
            pot_pin,
            num_samples=8,
            pin_nodes={3: 1},
            return_gamma=True,
            use_native=use_native,
            seed=9,
        )
        assert not res.inconsistent
        assert abs(res.log_z - (-1000.0 - math.log(2.0))) < 1e-6
        assert np.all(res.node_trajs == 1)
        assert res.gamma is not None and abs(float(res.gamma[0, 1]) - 1.0) < 1e-12

    # 2. GPT R1 P1 #5 & R2 P1: Constant +301 -> 1.0 AND `[400, -400]` -> exact 2.0 (NOT 5.37e43!)
    pot_zero = np.zeros((1, 2), dtype=np.float64)
    sc_const = np.array([[301.0, 301.0]], dtype=np.float64)
    assert (
        abs(sm.exact_additive_e_infinity(pot_zero, np.array([0], dtype=np.int32), sc_const) - 1.0)
        < 1e-12
    )
    sc_steep = np.array([[400.0, -400.0]], dtype=np.float64)
    e_steep = sm.exact_additive_e_infinity(pot_zero, np.array([0], dtype=np.int32), sc_steep)
    assert abs(e_steep - 2.0) < 1e-12, f"Steep E_inf clipping bug: got {e_steep}"

    # Three-state ratio > exp(50): uncapped exact result!
    ip3 = np.array([0, 1, 2, 3], dtype=np.int32)
    idx3 = np.array([0, 1, 2], dtype=np.int32)
    sm3 = GraphFeynmanKacSmoother(
        ip3, idx3, np.zeros(3, dtype=np.float32), np.zeros((3, 3), dtype=np.float32), stay_prob=1.0
    )
    sc_big = np.array([[100.0, 0.0, 0.0]], dtype=np.float64)
    e_big = sm3.exact_additive_e_infinity(
        np.zeros((1, 3), dtype=np.float64), np.array([0], dtype=np.int32), sc_big
    )
    assert abs(e_big - 3.0) < 1e-10  # Exact 3 / (1 + 2*e^-100) == 3.0

    # Verify exact_additive_e_infinity against brute force on 3-node chain
    indptr_c = np.array([0, 2, 5, 7], dtype=np.int32)
    indices_c = np.array([0, 1, 0, 1, 2, 1, 2], dtype=np.int32)
    dists_c = np.array([0.0, 100.0, 100.0, 0.0, 100.0, 100.0, 0.0], dtype=np.float32)
    smc = GraphFeynmanKacSmoother(
        indptr_c,
        indices_c,
        dists_c,
        np.array([[0, 0, 0], [100, 0, 0], [200, 0, 0]], dtype=np.float32),
        stay_prob=0.4,
    )
    rng = np.random.default_rng(12)
    pot3 = rng.uniform(0.0, 1.5, size=(4, 3))
    sc3 = rng.uniform(-0.8, 0.8, size=(4, 3))
    obs_path = np.array([0, 1, 1, 2], dtype=np.int32)
    e_inf = smc.exact_additive_e_infinity(pot3, obs_path, sc3)
    t_mat = np.zeros((3, 3), dtype=np.float64)
    for dst in range(3):
        for k in range(int(indptr_c[dst]), int(indptr_c[dst + 1])):
            t_mat[int(indices_c[k]), dst] = math.exp(float(smc.fwd_log_w[k]))
    z_base = 0.0
    z_tilt = 0.0
    for path in itertools.product(range(3), repeat=4):
        w = (1.0 / 3.0) * math.exp(-pot3[0, path[0]])
        for t in range(1, 4):
            w *= t_mat[path[t - 1], path[t]] * math.exp(-pot3[t, path[t]])
        g_val = math.exp(sum(sc3[t, path[t]] for t in range(4)))
        z_base += w
        z_tilt += w * g_val
    e_exact = math.exp(sum(sc3[t, int(obs_path[t])] for t in range(4))) / (z_tilt / z_base)
    assert abs(e_inf - e_exact) < 1e-11

    # 3. GPT P1 #4 & Opus P1 #4: impossible visible teleport pin sets `ecrt_inconsistent=True`!
    arena = build_grid_map_context(6, 6, spacing_units=128.0)
    cfg = MODEL_PRESETS["tiny"]
    steps = 3
    pos = np.full((steps, 10, 3), np.nan, dtype=np.float32)
    pos[:, 0, :] = arena.coords[0]
    # Enemy teleports across map while directly in front of player 0 -> impossible consecutive pins!
    pos[0, 5, :] = arena.coords[1]
    pos[1, 5, :] = arena.coords[arena.num_nodes - 1]
    pos[2, 5, :] = arena.coords[arena.num_nodes - 1]
    yaw = np.zeros((steps, 10), dtype=np.float32)
    for t in range(steps):
        dxy = pos[t, 5, :2] - pos[t, 0, :2]
        yaw[t, 0] = math.degrees(math.atan2(float(dxy[1]), float(dxy[0])))
    alive = np.zeros((steps, 10), dtype=np.bool_)
    alive[:, 0] = True
    alive[:, 5] = True
    rnd = CanonicalRound(
        source_dataset="test",
        match_id="teleport_pin",
        round_idx=1,
        map_name="grid",
        step_hz=4,
        ticks=np.array([64, 80, 96], dtype=np.int64),
        dt_ticks=np.array([0, 16, 16], dtype=np.int16),
        positions=pos,
        velocities=np.zeros((steps, 10, 3), dtype=np.float32),
        yaws_deg=yaw,
        pitches_deg=np.zeros((steps, 10), dtype=np.float32),
        alive=alive,
        team_num=np.array([[3] * 5 + [2] * 5] * steps, dtype=np.int8),
        valid_bits=np.full((steps, 10), VALID_POS | VALID_VIEW, dtype=np.uint32),
        grounded=np.ones((steps, 10), dtype=np.bool_),
        duck_amount=np.zeros((steps, 10), dtype=np.float32),
        is_walking=np.zeros((steps, 10), dtype=np.bool_),
        is_scoped=np.zeros((steps, 10), dtype=np.bool_),
        is_reloading=np.zeros((steps, 10), dtype=np.bool_),
        weapon_id=np.ones((steps, 10), dtype=np.int32),
        weapon_class=np.ones((steps, 10), dtype=np.int8),
        is_silenced=np.zeros((steps, 10), dtype=np.bool_),
        firearm_fired=np.zeros((steps, 10), dtype=np.bool_),
        button_fire_held=np.zeros((steps, 10), dtype=np.bool_),
        footstep_count=np.zeros((steps, 10), dtype=np.uint8),
        footstep_source_observed=False,
        flash_duration_total=np.zeros((steps, 10), dtype=np.float32),
        flash_elapsed_sec=np.full((steps, 10), 99.0, dtype=np.float32),
        has_bomb=np.zeros((steps, 10), dtype=np.bool_),
        health=np.full((steps, 10), 100, dtype=np.int16),
        armor=np.full((steps, 10), 100, dtype=np.int16),
        equipment_value=np.full((steps, 10), 4000, dtype=np.int32),
        bomb_planted=np.zeros(steps, dtype=np.bool_),
        bomb_site=np.full(steps, -1, dtype=np.int8),
        bomb_xyz=np.full((steps, 3), np.nan, dtype=np.float32),
        roster_ids=tuple(f"p{i}" for i in range(10)),
    )
    sums, _ = audit_round_path_a(rnd, arena, cfg, observer_team=3, run_ffbs_ecrt_comparator=True)
    assert sums[0].ecrt_inconsistent, (
        "Impossible visible teleport pin MUST set ecrt_inconsistent=True!"
    )


def test_pvs_required_frustum_and_anonymous_stochastic_acoustics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify no X-ray LoS, 3D frustum, and GPT P1 #1 / Opus P0.7 zero acoustic distance leak."""
    arena_no_pvs = build_grid_map_context(4, 4, spacing_units=128.0)
    arena_no_pvs.pvs_any_bits = None
    assert in_3d_frustum(np.array([0.0, 0.0, 64.0]), 0.0, 0.0, np.array([500.0, 0.0, 56.0]))
    assert not in_3d_frustum(np.array([0.0, 0.0, 64.0]), 0.0, 80.0, np.array([500.0, 0.0, 56.0]))

    rnd = CanonicalRound(
        source_dataset="test",
        match_id="m",
        round_idx=1,
        map_name="m",
        step_hz=4,
        ticks=np.array([64], dtype=np.int64),
        dt_ticks=np.array([0], dtype=np.int16),
        positions=np.zeros((1, 10, 3), dtype=np.float32),
        velocities=np.zeros((1, 10, 3), dtype=np.float32),
        yaws_deg=np.zeros((1, 10), dtype=np.float32),
        pitches_deg=np.zeros((1, 10), dtype=np.float32),
        alive=np.ones((1, 10), dtype=np.bool_),
        team_num=np.array([[3] * 5 + [2] * 5], dtype=np.int8),
        valid_bits=np.full((1, 10), VALID_POS | VALID_VIEW, dtype=np.uint32),
        grounded=np.ones((1, 10), dtype=np.bool_),
        duck_amount=np.zeros((1, 10), dtype=np.float32),
        is_walking=np.zeros((1, 10), dtype=np.bool_),
        is_scoped=np.zeros((1, 10), dtype=np.bool_),
        is_reloading=np.zeros((1, 10), dtype=np.bool_),
        weapon_id=np.ones((1, 10), dtype=np.int32),
        weapon_class=np.ones((1, 10), dtype=np.int8),
        is_silenced=np.zeros((1, 10), dtype=np.bool_),
        firearm_fired=np.zeros((1, 10), dtype=np.bool_),
        button_fire_held=np.zeros((1, 10), dtype=np.bool_),
        footstep_count=np.ones((1, 10), dtype=np.uint8),
        footstep_source_observed=False,
        flash_duration_total=np.zeros((1, 10), dtype=np.float32),
        flash_elapsed_sec=np.full((1, 10), 99.0, dtype=np.float32),
        has_bomb=np.zeros((1, 10), dtype=np.bool_),
        health=np.full((1, 10), 100, dtype=np.int16),
        armor=np.full((1, 10), 100, dtype=np.int16),
        equipment_value=np.full((1, 10), 4000, dtype=np.int32),
        bomb_planted=np.zeros(1, dtype=np.bool_),
        bomb_site=np.full(1, -1, dtype=np.int8),
        bomb_xyz=np.full((1, 3), np.nan, dtype=np.float32),
        roster_ids=tuple(f"p{i}" for i in range(10)),
    )
    with pytest.raises(ValueError, match="pvs_any_bits=None"):
        compute_team_broad_potentials(
            rnd,
            arena_no_pvs,
            MODEL_PRESETS["tiny"],
            observer_slots=(0, 1, 2, 3, 4),
            team_areas=np.zeros((1, 5), dtype=np.int32),
        )

    # GPT P1 #1 & Opus P0.7: acoustic detection is stochastic & cue tensor NEVER stores p_det!
    ac = AcousticObservationModel()
    rng = np.random.default_rng(7)
    heard_count = 0
    sample_cue = None
    for _ in range(100):
        c = ac.simulate_listener_cue(
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            np.array([600.0, 0.0, 0.0], dtype=np.float32),
            "footstep",
            step=1,
            listener_slot=0,
            occluded_by_wall=True,
            rng=rng,
        )
        if c is not None:
            heard_count += 1
            sample_cue = c
    assert 0 < heard_count < 100, f"Detection must be stochastic, got {heard_count}/100"
    assert sample_cue is not None and not hasattr(sample_cue, "detection_prob")

    arena = build_grid_map_context(4, 4, spacing_units=128.0)
    _, cue_t = _collect_listener_cues(
        rnd,
        arena,
        ac,
        player_areas=np.zeros((1, 10), dtype=np.int32),
        observer_slots=(0, 1, 2, 3, 4),
        enemy_slots=(5, 6, 7, 8, 9),
        seed=5,
    )
    # Channel 0 is strictly binary {0.0, 1.0} (NEVER invertible detection probability!)
    assert set(np.unique(cue_t[:, :, 0]).tolist()).issubset({0.0, 1.0})

    class _FakeResp200:
        status = 200

        def __enter__(self) -> _FakeResp200:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return b"fLaC012345"

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=30.0: _FakeResp200())
    with pytest.raises(RuntimeError, match="HTTP 206"):
        fetch_flac_member_range("https://example.invalid/shard.tar", 0, 10)
