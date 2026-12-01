"""Adversarial & fuzz tests for E-AUDIT data loaders, CanonicalRound schema, & CS2 physics."""

from __future__ import annotations

import json
import math
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import pytest

from e_audit.config import MODEL_PRESETS
from e_audit.data.loaders import (
    load_counterstrike1k_match_parquets,
    load_cs2cd_match_json_and_parquet,
)
from e_audit.data.schema import (
    WEAPON_CLASS_C4,
    WEAPON_CLASS_GRENADE,
    WEAPON_CLASS_KNIFE,
    WEAPON_CLASS_PRIMARY,
    CanonicalRound,
    classify_weapon_name,
    compute_vulnerability_weights,
    infer_deterministic_footsteps,
)
from e_audit.physics.navmesh import (
    NavGraph,
    build_grid_navgraph,
    build_grid_pvs_bitset,
    compute_site_affinity,
    fit_dirichlet_pro_transition_prior,
    load_awpy_navgraph,
)
from e_audit.physics.sensor_envelope import PhysicalSensorEnvelope
from e_audit.physics.steam_audio import SteamAudioMapModel, fibonacci_sphere_directions

# ---------------------------------------------------------------------------
# 1. CS2CD Loader Adversarial / Fuzz Tests
# ---------------------------------------------------------------------------


def test_cs2cd_gt10_players_always_prioritizes_verified_cheater(tmp_path: Path) -> None:
    """When >10 steamids exist (coaches/disconnects/bots), cheater at slot 12 is NEVER dropped."""
    # 10 regular players ("0001".."0010"), 1 spectator/coach ("0011"), 1 reconnect ("0012"),
    # and 1 verified cheater ("99999999999999999") that sorted(...)[:10] WOULD HAVE DROPPED!
    cheater_sid = "99999999999999999"
    regular_sids = [f"765611980000000{i:02d}" for i in range(10)]
    coach_sid = "76561198000000010"
    bot_sid = "76561198000000011"

    rows: list[dict[str, Any]] = []
    # 160 raw 64 Hz server ticks -> 20 sampled steps at 8 Hz (stride=8)
    ticks = list(range(160))
    for tk in ticks:
        for i, sid in enumerate(regular_sids):
            rows.append(
                {
                    "tick": tk,
                    "steamid": f"{sid}.0" if i % 2 == 0 else sid,
                    "total_rounds_played": 1,
                    "X": 100.0 * i,
                    "Y": 50.0,
                    "Z": 0.0,
                    "velocity_X": 0.0,
                    "velocity_Y": 0.0,
                    "velocity_Z": 0.0,
                    "yaw": 10.0 * i,
                    "pitch": 0.0,
                    "is_alive": True,
                    "team_num": 2 if i < 5 else 3,
                    "flash_duration": 0.0,
                    "is_walking": False,
                    "FIRE": False,
                }
            )
        # Verified cheater active with high-sorting steamid
        rows.append(
            {
                "tick": tk,
                "steamid": cheater_sid,
                "total_rounds_played": 1,
                "X": 777.0,
                "Y": 888.0,
                "Z": 10.0,
                "velocity_X": 200.0,
                "velocity_Y": 0.0,
                "velocity_Z": 0.0,
                "yaw": 45.0,
                "pitch": -5.0,
                "is_alive": True,
                "team_num": 3,
                "flash_duration": 0.0,
                "is_walking": False,
                "FIRE": True,
            }
        )
        # Coach/spectator present every tick but team_num == 0 and dead
        rows.append(
            {
                "tick": tk,
                "steamid": coach_sid,
                "total_rounds_played": 1,
                "X": 0.0,
                "Y": 0.0,
                "Z": 0.0,
                "velocity_X": 0.0,
                "velocity_Y": 0.0,
                "velocity_Z": 0.0,
                "yaw": 0.0,
                "pitch": 0.0,
                "is_alive": False,
                "team_num": 0,
                "flash_duration": 0.0,
                "is_walking": False,
                "FIRE": False,
            }
        )
    # Brief bot present for only 2 ticks
    for tk in ticks[:2]:
        rows.append(
            {
                "tick": tk,
                "steamid": bot_sid,
                "total_rounds_played": 1,
                "X": 1.0,
                "Y": 1.0,
                "Z": 0.0,
                "velocity_X": 0.0,
                "velocity_Y": 0.0,
                "velocity_Z": 0.0,
                "yaw": 0.0,
                "pitch": 0.0,
                "is_alive": True,
                "team_num": 2,
                "flash_duration": 0.0,
                "is_walking": False,
                "FIRE": False,
            }
        )

    pq_path = tmp_path / "gt10.parquet"
    js_path = tmp_path / "gt10.json"
    pd.DataFrame(rows).to_parquet(pq_path, index=False)
    js_path.write_text(
        json.dumps(
            {
                "CSstats_info": [{"map": "de_mirage"}],
                "cheaters": [{"steamid": cheater_sid}],
            }
        ),
        encoding="utf-8",
    )

    rounds = load_cs2cd_match_json_and_parquet(pq_path, js_path, step_hz=8, tick_rate=64)
    assert len(rounds) == 1
    rnd = rounds[0]
    assert rnd.map_name == "de_mirage"
    assert len(rnd.cheater_slots) == 1
    c_slot = rnd.cheater_slots[0]
    assert 0 <= c_slot < 10
    # Verify the cheater slot actually carries the cheater's telemetry (X=777, Y=888)!
    assert np.allclose(rnd.positions[:, c_slot, 0], 777.0)
    assert np.allclose(rnd.positions[:, c_slot, 1], 888.0)
    assert np.all(np.isfinite(rnd.positions))


def test_cs2cd_duplicates_unsorted_nulls_and_malformed_json(tmp_path: Path) -> None:
    """Messy CS2CD Parquet + malformed JSON: unsorted ticks, dupes, NaNs, None lists, dict info."""
    rows: list[dict[str, Any]] = []
    # Deliberately unsorted raw 64 Hz ticks (descending) -> 18 sampled 8 Hz steps (stride=8)
    ticks = list(range(144))
    for tk in reversed(ticks):
        # Good row for player A (string-encoded booleans + nullable FIRE column!)
        rows.append(
            {
                "tick": float(tk),
                "steamid": "1001.0",
                "total_rounds_played": 2.0,
                "X": 420.0,
                "Y": -100.0,
                "Z": 12.0,
                "velocity_X": float("nan") if tk == 0 else 210.0,
                "velocity_Y": 0.0,
                "velocity_Z": 0.0,
                "yaw": float("inf") if tk == 8 else 90.0,
                "pitch": float("nan"),
                "is_alive": "true",
                "team_num": 3.0,
                "flash_duration": -1.5 if tk == 16 else float("nan"),
                "is_walking": "false",
                "FIRE": pd.NA,
                "duck_amount": 2.5 if tk == 0 else float("nan"),
                "item_def_idx": float("nan"),
                "active_weapon_name": "weapon_knife_karambit",
                "is_silencer_on": None,
            }
        )
        # Corrupt duplicate row for SAME (tick, steamid) appearing AFTER the good row!
        rows.append(
            {
                "tick": float(tk),
                "steamid": "1001",
                "total_rounds_played": 2.0,
                "X": float("nan"),
                "Y": float("nan"),
                "Z": float("nan"),
                "velocity_X": float("nan"),
                "velocity_Y": float("nan"),
                "velocity_Z": float("nan"),
                "yaw": float("nan"),
                "pitch": float("nan"),
                "is_alive": "false",
                "team_num": 0.0,
                "flash_duration": float("nan"),
                "is_walking": "true",
                "FIRE": False,
                "duck_amount": float("nan"),
                "item_def_idx": float("nan"),
                "active_weapon_name": None,
                "is_silencer_on": False,
            }
        )
        # Player B with string/null edge cases
        rows.append(
            {
                "tick": float(tk),
                "steamid": "1002",
                "total_rounds_played": 2.0,
                "X": -50.0,
                "Y": 25.0,
                "Z": 0.0,
                "velocity_X": 0.0,
                "velocity_Y": 0.0,
                "velocity_Z": 0.0,
                "yaw": 0.0,
                "pitch": 0.0,
                "is_alive": "true",
                "team_num": 2.0,
                "flash_duration": 0.0,
                "is_walking": "false",
                "FIRE": True,
                "duck_amount": -0.5,
                "item_def_idx": 60.0,  # M4A1-S
                "active_weapon_name": None,
                "is_silencer_on": False,
            }
        )
    # Add corrupt rows with null steamid, NaN round, negative tick
    rows.append(
        {
            "tick": -5.0,
            "steamid": None,
            "total_rounds_played": float("nan"),
            "X": 1.0,
            "Y": 2.0,
            "Z": 3.0,
            "velocity_X": 0.0,
            "velocity_Y": 0.0,
            "velocity_Z": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "is_alive": None,
            "team_num": None,
            "flash_duration": None,
            "is_walking": None,
            "FIRE": pd.NA,
            "duck_amount": None,
            "item_def_idx": None,
            "active_weapon_name": None,
            "is_silencer_on": None,
        }
    )

    pq_path = tmp_path / "messy.parquet"
    js_path = tmp_path / "messy.json"
    df_messy = pd.DataFrame(rows)
    df_messy["FIRE"] = pd.array(df_messy["FIRE"].tolist(), dtype="boolean")
    df_messy["is_silencer_on"] = pd.array(df_messy["is_silencer_on"].tolist(), dtype="boolean")
    df_messy.to_parquet(pq_path, index=False)

    # Malformed JSON: CSstats_info is dict-instead-of-list, cheaters is None,
    # event lists are None or contain non-dict / missing-key entries!
    js_path.write_text(
        json.dumps(
            {
                "CSstats_info": {"map": "de_inferno"},
                "cheaters": None,
                "player_footstep": None,
                "smokegrenade_detonate": [
                    None,
                    "not_a_dict",
                    {"tick": "bad"},
                    {"tick": 16, "entityid": 7, "x": 100.0, "y": None, "z": "nan"},
                ],
                "smokegrenade_expired": [None, 123, {"entityid": None, "tick": None}],
                "hegrenade_detonate": "unexpected_string",
            }
        ),
        encoding="utf-8",
    )

    rounds = load_cs2cd_match_json_and_parquet(pq_path, js_path, step_hz=8, tick_rate=64)
    assert len(rounds) == 1
    rnd = rounds[0]
    assert rnd.map_name == "de_inferno"
    assert rnd.cheater_slots == ()
    assert np.all(np.diff(rnd.ticks) > 0)
    # Dedup must select the good alive/valid-team row (X == 420.0), NOT the corrupt duplicate!
    assert np.allclose(rnd.positions[:, 0, 0], 420.0)
    assert np.all(rnd.alive[:, 0])
    assert int(rnd.team_num[0]) == 3
    assert int(rnd.team_num[1]) == 2
    # Partial-null item_def_idx fell back to active_weapon_name ("weapon_knife_karambit")!
    assert rnd.weapon_class is not None
    assert np.all(rnd.weapon_class[:, 0] == WEAPON_CLASS_KNIFE)
    # M4A1-S detected as silenced
    assert rnd.is_silenced is not None
    assert np.all(rnd.is_silenced[:, 1])
    # Duck clamped to [0, 1], flash >= 0, zero NaNs anywhere
    assert rnd.duck_amount is not None
    assert np.all((rnd.duck_amount >= 0.0) & (rnd.duck_amount <= 1.0))
    assert np.all(rnd.flash_duration >= 0.0)
    assert np.all(np.isfinite(rnd.positions))
    assert np.all(np.isfinite(rnd.velocities))
    assert np.all(np.isfinite(rnd.yaws_deg))
    assert np.all(np.isfinite(rnd.pitches_deg))
    assert len(rnd.smoke_centers) == rnd.num_steps
    # Smoke at tick 16 should be active at step index 2 (tick 16) with sanitized coords (100, 0, 0)
    assert rnd.smoke_centers[2].shape == (1, 3)
    assert np.allclose(rnd.smoke_centers[2][0], [100.0, 0.0, 0.0])


def test_cs2cd_empty_and_minimal_columns(tmp_path: Path) -> None:
    """Empty DataFrames, missing required columns, non-dict JSON root, and minimal columns."""
    js_path = tmp_path / "null_root.json"
    js_path.write_text("null", encoding="utf-8")

    empty_pq = tmp_path / "empty.parquet"
    pd.DataFrame().to_parquet(empty_pq, index=False)
    assert load_cs2cd_match_json_and_parquet(empty_pq, js_path) == []

    # Minimal columns only (missing velocities, yaw, pitch, weapon, duck, etc.)
    rows = [
        {"tick": tk, "steamid": sid, "total_rounds_played": 0, "X": 10.0, "Y": 20.0, "Z": 0.0}
        for tk in range(160)
        for sid in ("p1", "p2")
    ]
    min_pq = tmp_path / "minimal.parquet"
    pd.DataFrame(rows).to_parquet(min_pq, index=False)
    rounds = load_cs2cd_match_json_and_parquet(min_pq, js_path)
    assert len(rounds) == 1
    assert rounds[0].map_name == "unknown"
    assert np.all(np.isfinite(rounds[0].positions))


# ---------------------------------------------------------------------------
# 2. CounterStrike-1K Loader Adversarial / Fuzz Tests
# ---------------------------------------------------------------------------


def test_cs1k_missing_event_cols_empty_actions_dupes_and_gt10_players(tmp_path: Path) -> None:
    """CS-1K with missing event cols, empty/mismatched actions, duplicate rows, & >10 players."""
    ticks = list(range(160))
    state_rows: list[dict[str, Any]] = []
    # Unsorted ticks, 12 player_ids (0..9 active + 10 coach/dead + 11 brief bot), plus duplicate row
    for tk in reversed(ticks):
        for pid in range(10):
            state_rows.append(
                {
                    "tick": tk,
                    "player_id": pid,
                    "round_idx": 3,
                    "pos_x": float(pid * 100),
                    "pos_y": float("nan") if (tk == 0 and pid == 0) else 50.0,
                    "pos_z": 0.0,
                    "vel_x": 200.0 if pid == 0 else 0.0,
                    "vel_y": 0.0,
                    "vel_z": 0.0,
                    "yaw": 0.0,
                    "pitch": 0.0,
                    "player_alive": True,
                    "team_num": 2 if pid < 5 else 3,
                    "flash_duration": None,
                    "grounded": pd.NA,
                    "duck_amount": 0.5,
                    "active_weapon_id": 49 if pid == 0 else 7,
                }
            )
        # Corrupt duplicate row for (tk, player_id=0)
        state_rows.append(
            {
                "tick": tk,
                "player_id": 0,
                "round_idx": 3,
                "pos_x": float("nan"),
                "pos_y": float("nan"),
                "pos_z": float("nan"),
                "vel_x": 0.0,
                "vel_y": 0.0,
                "vel_z": 0.0,
                "yaw": float("nan"),
                "pitch": float("nan"),
                "player_alive": False,
                "team_num": 0,
                "flash_duration": float("nan"),
                "grounded": False,
                "duck_amount": float("nan"),
                "active_weapon_id": None,
            }
        )
        # Coach slot 10 (spectator)
        state_rows.append(
            {
                "tick": tk,
                "player_id": 10,
                "round_idx": 3,
                "pos_x": 0.0,
                "pos_y": 0.0,
                "pos_z": 0.0,
                "vel_x": 0.0,
                "vel_y": 0.0,
                "vel_z": 0.0,
                "yaw": 0.0,
                "pitch": 0.0,
                "player_alive": False,
                "team_num": 0,
                "flash_duration": 0.0,
                "grounded": True,
                "duck_amount": 0.0,
                "active_weapon_id": 0,
            }
        )

    states_pq = tmp_path / "states.parquet"
    actions_pq = tmp_path / "actions.parquet"
    events_pq = tmp_path / "events.parquet"
    pd.DataFrame(state_rows).to_parquet(states_pq, index=False)

    # Case A: empty events (NO 'event' column!) & empty actions (missing walk/fire)
    pd.DataFrame({"unrelated_col": [1, 2]}).to_parquet(events_pq, index=False)
    pd.DataFrame(columns=["tick", "player_id"]).to_parquet(actions_pq, index=False)

    rounds_a = load_counterstrike1k_match_parquets(
        states_pq, actions_pq, events_pq, map_name="de_ancient", match_id="m1"
    )
    assert len(rounds_a) == 1
    ra = rounds_a[0]
    assert np.all(np.diff(ra.ticks) > 0)
    assert np.all(ra.alive[:, 0])
    assert int(ra.team_num[0]) == 2
    assert ra.weapon_class is not None and np.all(ra.weapon_class[:, 0] == WEAPON_CLASS_C4)
    assert np.all(np.isfinite(ra.positions))
    assert np.all(np.isfinite(ra.yaws_deg))

    # Case B: actions with dtype mismatch (float tick, string player_id) + duplicate action rows
    # + events missing entity_id and event_x/y/z!
    act_rows = [
        {"tick": 8.0, "player_id": "0", "fire": False},
        {"tick": 8.0, "player_id": "0", "fire": True},  # duplicate -> OR must yield True!
    ]
    pd.DataFrame(act_rows).to_parquet(actions_pq, index=False)
    pd.DataFrame([{"event": "smokegrenade_detonate", "tick": 16, "round_idx": 3}]).to_parquet(
        events_pq, index=False
    )

    rounds_b = load_counterstrike1k_match_parquets(
        states_pq, actions_pq, events_pq, map_name="de_ancient", match_id="m1"
    )
    assert len(rounds_b) == 1
    rb = rounds_b[0]
    assert bool(rb.is_firing[1, 0]) is True  # tick 8 is index 1
    assert rb.smoke_centers[2].shape == (1, 3)  # tick 16 is index 2, default (0, 0, 0)

    # Case C: empty states -> returns []
    pd.DataFrame().to_parquet(states_pq, index=False)
    assert (
        load_counterstrike1k_match_parquets(
            states_pq, actions_pq, events_pq, map_name="de_ancient", match_id="m1"
        )
        == []
    )


# ---------------------------------------------------------------------------
# 3. CanonicalRound & Schema Edge Cases
# ---------------------------------------------------------------------------


def test_canonical_round_and_schema_edge_cases() -> None:
    """Short/malformed smoke_centers, he_centers, invalid cheater_slots, Inf footsteps."""
    t_len = 8
    rnd = CanonicalRound(
        source_dataset="synthetic",
        match_id="edge",
        round_idx=0,
        map_name="de_dust2",
        step_hz=0,  # invalid <= 0 -> clamped to 1
        ticks=np.arange(t_len, dtype=np.int64) * 8,
        positions=np.zeros((t_len, 10, 3), dtype=np.float32),
        velocities=np.zeros((t_len, 10, 3), dtype=np.float32),
        yaws_deg=np.zeros((t_len, 10), dtype=np.float32),
        pitches_deg=np.zeros((t_len, 10), dtype=np.float32),
        alive=np.ones((t_len, 10), dtype=np.bool_),
        team_num=np.array([2, 2, 2, 2, 2, 3, 3, 3, 3, 3], dtype=np.int8),
        flash_duration=np.zeros((t_len, 10), dtype=np.float32),
        is_walking=np.zeros((t_len, 10), dtype=np.bool_),
        is_firing=np.zeros((t_len, 10), dtype=np.bool_),
        is_footstep=np.zeros((t_len, 10), dtype=np.bool_),
        # Shorter than num_steps, contains 1D vector and NaN cloud!
        smoke_centers=[
            np.array([10.0, 20.0, 30.0], dtype=np.float32),
            np.array([[np.nan, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float32),
        ],
        cheater_slots=(-1, 3, 3, 12, 0),
        he_centers=[],
    )
    assert rnd.step_hz == 1
    assert len(rnd.smoke_centers) == t_len
    assert rnd.smoke_centers[0].shape == (1, 3)
    assert rnd.smoke_centers[1].shape == (1, 3)  # NaN row stripped
    assert all(sc.shape == (0, 3) for sc in rnd.smoke_centers[2:])
    assert rnd.he_centers is not None and len(rnd.he_centers) == t_len
    assert rnd.cheater_slots == (3, 0)

    # Inf / NaN velocity must NOT produce bogus footsteps
    vel = np.array(
        [[[float("inf"), 0.0, 0.0], [float("nan"), 0.0, 0.0], [200.0, 0.0, 0.0]]],
        dtype=np.float32,
    )
    fs = infer_deterministic_footsteps(
        vel, np.ones((1, 3), dtype=np.bool_), np.zeros((1, 3), dtype=np.bool_)
    )
    assert fs.tolist() == [[False, False, True]]

    # Vulnerability weights with 0 steps / mismatched shapes
    assert compute_vulnerability_weights(None, None, 0, 10).shape == (0, 10)
    wc_short = np.full((2, 4), WEAPON_CLASS_GRENADE, dtype=np.int8)
    vw = compute_vulnerability_weights(wc_short, None, 5, 10)
    assert vw.shape == (5, 10) and float(vw[0, 0]) == 1.0 and float(vw[4, 9]) == 0.0
    assert classify_weapon_name("") == (WEAPON_CLASS_PRIMARY, False)


# ---------------------------------------------------------------------------
# 4. NavMesh Edge Cases (awpy, grid, PVS, Dirichlet prior, site affinity)
# ---------------------------------------------------------------------------


def test_load_awpy_navgraph_edge_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty areas, isolated nodes, missing centroid/corners, dict/list/missing ladders."""

    class _Pt:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x, self.y, self.z = x, y, z

    class _Area:
        def __init__(
            self,
            area_id: int,
            *,
            centroid: Any = None,
            corners: Any = None,
            connections: Any = None,
        ) -> None:
            self.area_id = area_id
            self.centroid = centroid
            self.corners = corners
            self.connections = connections

    class _Ladder:
        def __init__(self, top_area_id: int | None, bottom_area_id: int | None) -> None:
            self.top_forward_area = None  # Tests fallthrough when attr exists but is None!
            self.top_area_id = top_area_id
            self.bottom_area = None
            self.bottom_area_id = bottom_area_id

    nav_variants: list[Any] = [
        # 1. Empty areas dict, no ladders attr
        types.SimpleNamespace(areas={}),
        # 2. Mixed missing centroid, empty corners, NaN centroid, None connections, list ladders
        types.SimpleNamespace(
            areas={
                10: _Area(10, centroid=[float("nan"), 10.0, 0.0], connections=[20, 999]),
                20: _Area(20, centroid=None, corners=[_Pt(100.0, 0.0, 0.0), _Pt(200.0, 0.0, 0.0)]),
                30: _Area(30, centroid=None, corners=[], connections=None),  # isolated 0-neighbor
                40: None,
            },
            ladders=[_Ladder(20, 30), None],
        ),
        # 3. List areas + dict ladders whose values are dicts
        types.SimpleNamespace(
            areas=[
                _Area(1, centroid={"x": 0.0, "y": 0.0, "z": 0.0}, connections=[]),
                _Area(2, centroid=(50.0, 50.0), connections=None),
            ],
            ladders={0: {"top_forward_area": 1, "bottom_area": 2}},
        ),
    ]
    idx_holder = {"i": 0}

    def _fake_navmesh(_arg: Any) -> Any:
        obj = nav_variants[idx_holder["i"]]
        idx_holder["i"] += 1
        return obj

    fake_awpy = types.ModuleType("awpy")
    fake_awpy.NavMesh = _fake_navmesh  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "awpy", fake_awpy)

    # Variant 1: empty
    g_empty = load_awpy_navgraph("de_empty")
    assert g_empty.num_nodes == 0 and g_empty.coords.shape == (0, 3)
    flw, bip, bidx, blw = g_empty.build_transitions()
    assert flw.size == 0 and bip.shape == (1,) and bidx.size == 0 and blw.size == 0

    # Variant 2: isolated + ladder + missing/NaN centroid
    g2 = load_awpy_navgraph("de_messy")
    assert g2.num_nodes == 3
    assert np.all(np.isfinite(g2.coords))
    assert np.allclose(g2.coords[1], [150.0, 0.0, 0.0])  # mean of corners
    assert np.allclose(g2.coords[2], [0.0, 0.0, 0.0])  # fallback for empty corners
    # Ladder connected area 20 (idx 1) <-> area 30 (idx 2) bidirectionally
    s2, e2 = int(g2.indptr[2]), int(g2.indptr[3])
    assert 1 in set(g2.indices[s2:e2].tolist())
    flw2, _, _, _ = g2.build_transitions()
    assert np.all(np.isfinite(flw2))

    # Variant 3: list areas + dict ladders
    g3 = load_awpy_navgraph("de_dict_lad")
    assert g3.num_nodes == 2
    s0, e0 = int(g3.indptr[0]), int(g3.indptr[1])
    assert 1 in set(g3.indices[s0:e0].tolist())


def test_grid_navgraph_pvs_all_wall_single_node_and_nonsquare() -> None:
    """All-wall, 1-node, zero-dim, and non-square grids + PVS bitsets."""
    # All-wall grid
    all_wall = np.ones((4, 5), dtype=np.bool_)
    g0 = build_grid_navgraph(4, 5, wall_mask=all_wall)
    assert g0.num_nodes == 0 and g0.coords.shape == (0, 3)
    pvs0 = build_grid_pvs_bitset(4, 5, all_wall)
    assert pvs0.shape == (0, 0)

    # 1-node grid
    g1 = build_grid_navgraph(1, 1)
    assert g1.num_nodes == 1 and g1.coords.shape == (1, 3) and g1.num_edges == 1
    pvs1 = build_grid_pvs_bitset(1, 1, np.zeros((1, 1), dtype=np.bool_))
    assert pvs1.shape == (1, 1) and int(pvs1[0, 0]) == 1

    # Non-square 3x11 grid with solid barrier at iy=5
    wm_ns = np.zeros((3, 11), dtype=np.bool_)
    wm_ns[:, 5] = True
    g_ns = build_grid_navgraph(3, 11, wall_mask=wm_ns)
    pvs_ns = build_grid_pvs_bitset(3, 11, wm_ns)
    assert g_ns.num_nodes == 30 and pvs_ns.shape == (30, 1)
    # Node 0 is at (0, 0), node 9 is at (0, 10) across the wall -> PVS bit MUST be 0!
    assert ((int(pvs_ns[0, 0]) >> 9) & 1) == 0
    # Node 0 is visible to itself and adjacent (0, 1) (node 1)
    assert ((int(pvs_ns[0, 0]) >> 0) & 1) == 1
    assert ((int(pvs_ns[0, 0]) >> 1) & 1) == 1

    # Mismatched wall_mask shape raises clean ValueError
    with pytest.raises(ValueError):
        build_grid_navgraph(3, 5, wall_mask=np.zeros((5, 3), dtype=np.bool_))
    with pytest.raises(ValueError):
        build_grid_pvs_bitset(3, 5, np.zeros((5, 3), dtype=np.bool_))


def test_fit_dirichlet_pro_prior_adversarial_inputs() -> None:
    """Empty trajectories, OOB node IDs, teleport walls, zero-degree node, alpha0 <= 0."""
    # Wall divides 4x4 grid into two islands
    wm = np.zeros((4, 4), dtype=np.bool_)
    wm[2, :] = True
    g = build_grid_navgraph(4, 4, wall_mask=wm)
    left_n = int(np.where(g.coords[:, 0] < 0)[0][0])
    right_n = int(np.where(g.coords[:, 0] > 0)[0][0])

    # Empty trajectories + alpha0=0.0 fallback stays strictly column-stochastic & finite
    flw_e, bip_e, bidx_e, blw_e = fit_dirichlet_pro_transition_prior(
        g, [], concentration_alpha0=0.0
    )
    assert np.all(np.isfinite(flw_e)) and np.all(np.isfinite(blw_e))
    col_sums = np.zeros(g.num_nodes, dtype=np.float64)
    for k in range(g.num_edges):
        col_sums[int(g.indices[k])] += math.exp(float(flw_e[k]))
    assert np.allclose(col_sums, 1.0, atol=1e-9)

    # Out-of-range IDs, empty/1-step trajs, and illegal teleport across solid wall
    messy_trajs: list[Any] = [
        np.array([], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([-99, 0, 999999, left_n, right_n, left_n], dtype=np.int32),
    ]
    flw_m, _, _, blw_m = fit_dirichlet_pro_transition_prior(
        g, messy_trajs, concentration_alpha0=5.0
    )
    assert np.all(np.isfinite(flw_m)) and np.all(np.isfinite(blw_m))
    # Teleport (left_n -> right_n) is NOT an edge, so output MUST match empty-trajectory prior!
    flw_base, _, _, _ = fit_dirichlet_pro_transition_prior(g, [], concentration_alpha0=5.0)
    assert np.allclose(flw_m, flw_base, atol=1e-12)

    # Custom NavGraph with a strictly zero-degree node (node 2 has 0 edges!)
    g_zero_deg = NavGraph(
        map_name="zero_deg",
        coords=np.array(
            [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [500.0, 500.0, 0.0]], dtype=np.float32
        ),
        indptr=np.array([0, 2, 4, 4], dtype=np.int32),
        indices=np.array([0, 1, 0, 1], dtype=np.int32),
        edge_dists=np.array([0.0, 100.0, 100.0, 0.0], dtype=np.float32),
        area_ids=np.array([0, 1, 2], dtype=np.int64),
    )
    flw_z, bip_z, bidx_z, blw_z = fit_dirichlet_pro_transition_prior(
        g_zero_deg, [np.array([0, 1, 2, 0], dtype=np.int32)]
    )
    assert bip_z.shape == (4,) and int(bip_z[2]) == int(bip_z[3])
    assert np.all(np.isfinite(flw_z)) and np.all(np.isfinite(blw_z))

    # Site affinity on empty & OOB inputs
    assert compute_site_affinity(np.zeros((0, 0), dtype=np.float32), 0, 1).shape == (0,)
    xi = compute_site_affinity(
        np.array([[0.0, np.inf], [np.inf, 0.0]], dtype=np.float32), -5, 99
    )
    assert xi.shape == (2,) and np.all(np.isfinite(xi)) and np.all((xi >= -1.0) & (xi <= 1.0))


# ---------------------------------------------------------------------------
# 5. PhysicalSensorEnvelope Adversarial / Fuzz Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_native", [True, False])
def test_sensor_envelope_zero_k_team_bad_sigma_bad_smoke_radius_and_pvs_non64(
    use_native: bool,
) -> None:
    """Test empty smokes, k_team=0, acoustic_sigma<=0, smoke_radius<=0, & V not multiple of 64."""
    # V = 70 (NOT a multiple of 64 -> 2 uint64 words with 58 unused top bits!)
    wall = np.zeros((10, 7), dtype=np.bool_)
    wall[5, :] = True  # 7 wall cells -> V = 63? Let's make 10x8 with 10 walls -> V = 70!
    wall = np.zeros((10, 8), dtype=np.bool_)
    wall[5, :] = True  # 8 walls -> V = 72; add 2 more walls -> V = 70!
    wall[0, 0] = True
    wall[0, 1] = True
    g = build_grid_navgraph(10, 8, spacing_units=128.0, wall_mask=wall)
    pvs = build_grid_pvs_bitset(10, 8, wall)
    assert g.num_nodes == 70 and pvs.shape == (70, 2)

    # 1. PVS wall occlusion works accurately for V=70 (not multiple of 64) in BOTH native & NumPy
    env = PhysicalSensorEnvelope(MODEL_PRESETS["tiny"])
    left_idx = int(np.where(g.coords[:, 0] < -300.0)[0][0])
    right_mask = g.coords[:, 0] > 150.0
    pot_pvs = env.team_potentials_round(
        g.coords,
        g.coords[left_idx][None, None, :],
        np.zeros((1, 1), dtype=np.float32),
        np.ones((1, 1), dtype=np.bool_),
        np.zeros((1, 1), dtype=np.float32),
        [],  # empty smoke_centers_per_step (shorter than steps=1!)
        pvs_any_bits=pvs,
        use_native=use_native,
    )
    assert pot_pvs.shape == (1, 70)
    assert np.all(np.isfinite(pot_pvs))
    assert float(np.max(pot_pvs[0, right_mask])) == 0.0  # zero wall leakage!

    # 2. k_team == 0 -> all-zero potential, zero crashes
    pot_k0 = env.team_potentials_round(
        g.coords,
        np.zeros((3, 0, 3), dtype=np.float32),
        np.zeros((3, 0), dtype=np.float32),
        np.zeros((3, 0), dtype=np.bool_),
        np.zeros((3, 0), dtype=np.float32),
        [],
        pvs_any_bits=pvs,
        use_native=use_native,
    )
    assert pot_k0.shape == (3, 70) and np.all(pot_k0 == 0.0)

    # 3. acoustic_sigma <= 0 & smoke_radius <= 0 (including negative!) -> NO ZeroDivisionError,
    # NO NaN, and negative smoke_radius MUST NOT block LoS!
    for bad_r, bad_sig in ((0.0, 0.0), (-144.0, -220.0), (float("nan"), float("nan"))):
        bad_cfg = replace(
            MODEL_PRESETS["tiny"], smoke_radius_units=bad_r, acoustic_sigma_units=bad_sig
        )
        bad_env = PhysicalSensorEnvelope(bad_cfg)
        nodes = np.array([[500.0, 0.0, 0.0], [900.0, 0.0, 0.0]], dtype=np.float32)
        obs = np.array([[[0.0, 0.0, 0.0]]], dtype=np.float32)
        smoke = [np.array([[250.0, 0.0, 0.0]], dtype=np.float32)]
        sounds = [(np.array([[500.0, 0.0, 0.0]], dtype=np.float32), ["footstep"])]

        # Negative/zero smoke_radius must NEVER block LoS
        assert not np.any(bad_env.smoke_blocks_segment(obs[0, 0], nodes, smoke[0]))
        pot_bad = bad_env.team_potentials_round(
            nodes,
            obs,
            np.zeros((1, 1), dtype=np.float32),
            np.ones((1, 1), dtype=np.bool_),
            np.zeros((1, 1), dtype=np.float32),
            smoke,
            step_sounds=sounds,
            use_native=use_native,
        )
        assert pot_bad.shape == (1, 2) and np.all(np.isfinite(pot_bad))
        # Clear LoS killing potential still applied because smoke_radius <= 0 does not block!
        assert float(pot_bad[0, 0]) > 4.0

    # 4. Undersized pvs_any_bits raises ValueError rather than segfaulting
    with pytest.raises(ValueError):
        env.team_potentials_round(
            g.coords,
            g.coords[left_idx][None, None, :],
            np.zeros((1, 1), dtype=np.float32),
            np.ones((1, 1), dtype=np.bool_),
            np.zeros((1, 1), dtype=np.float32),
            [],
            pvs_any_bits=np.zeros((70, 1), dtype=np.uint64),  # needs 2 words for V=70!
            use_native=use_native,
        )


# ---------------------------------------------------------------------------
# 6. SteamAudioMapModel Adversarial / Fuzz Tests
# ---------------------------------------------------------------------------


def test_steam_audio_disconnected_islands_self_loops_oob_and_empty_mask() -> None:
    """Disconnected NavMesh islands (inf APSP), self-loops, all-False mask, OOB node clamping."""
    # Completely disconnected 2-room arena (solid wall across entire grid)
    wall = np.zeros((6, 6), dtype=np.bool_)
    wall[3, :] = True
    g = build_grid_navgraph(6, 6, spacing_units=128.0, wall_mask=wall)
    pvs = build_grid_pvs_bitset(6, 6, wall)
    audio = SteamAudioMapModel.from_navgraph(g, pvs_any_bits=pvs)

    left_node = int(np.where(g.coords[:, 0] < -100.0)[0][0])
    right_node = int(np.where(g.coords[:, 0] > 100.0)[0][0])
    assert math.isinf(float(audio.apsp_dist[left_node, right_node]))

    # 1. Disconnected effective distance & portal vector are finite (no Inf/NaN)
    d_eff = audio.effective_acoustic_distance(left_node, right_node)
    d_euc = float(np.linalg.norm(g.coords[left_node] - g.coords[right_node]))
    assert math.isfinite(d_eff) and math.isclose(d_eff, audio.kappa_wall * d_euc, rel_tol=1e-5)

    p_vec = audio.portal_arrival_vector(left_node, right_node)
    assert p_vec.shape == (3,) and np.all(np.isfinite(p_vec))
    assert math.isclose(float(np.linalg.norm(p_vec)), 1.0, abs_tol=1e-4)

    # 2. Self-loops return 0 distance and finite vector
    assert audio.effective_acoustic_distance(left_node, left_node) == 0.0
    self_vec = audio.portal_arrival_vector(left_node, left_node)
    assert np.all(np.isfinite(self_vec))

    # 3. Portal contrast on disconnected islands + self-loops -> strictly 0.0 (no centroid offset!)
    t_len, k_cand = 6, 4
    # Offset player_pos slightly from node centroid to catch the centroid-offset bug!
    p_offset = g.coords[left_node] + np.array([40.0, -30.0, 0.0], dtype=np.float32)
    p_pos = np.broadcast_to(p_offset, (t_len, 3)).copy()
    p_nodes = np.full(t_len, left_node, dtype=np.int32)
    e_xyz = np.broadcast_to(g.coords[right_node], (k_cand, t_len, 3)).copy()
    e_nodes = np.full((k_cand, t_len), right_node, dtype=np.int32)
    scores_disc = audio.portal_direction_contrast_score(
        p_pos,
        p_nodes,
        np.zeros(t_len, dtype=np.float32),
        np.zeros(t_len, dtype=np.float32),
        e_xyz,
        e_nodes,
        np.ones(t_len, dtype=np.bool_),
    )
    assert scores_disc.shape == (k_cand,) and np.allclose(scores_disc, 0.0)

    # 4. All-False occluded_mask -> all zeros
    scores_none = audio.portal_direction_contrast_score(
        p_pos,
        p_nodes,
        np.zeros(t_len, dtype=np.float32),
        np.zeros(t_len, dtype=np.float32),
        e_xyz,
        e_nodes,
        np.zeros(t_len, dtype=np.bool_),
    )
    assert scores_none.shape == (k_cand,) and np.all(scores_none == 0.0)

    # 5. Out-of-bounds player_nodes & enemy_trajs_node + NaN coords/angles + sharpness_deg<=0
    oob_pn = np.array([-100, -1, 0, g.num_nodes, g.num_nodes + 999, 5], dtype=np.int32)
    oob_en = np.full((k_cand, t_len), 999999, dtype=np.int32)
    oob_en[0, 0] = -42
    nan_yaw = np.array([0.0, float("nan"), 45.0, float("inf"), 10.0, 0.0], dtype=np.float32)
    scores_oob = audio.portal_direction_contrast_score(
        p_pos,
        oob_pn,
        nan_yaw,
        np.zeros(t_len, dtype=np.float32),
        e_xyz,
        oob_en,
        np.ones(t_len, dtype=np.bool_),
        sharpness_deg=0.0,
    )
    assert scores_oob.shape == (k_cand,) and np.all(np.isfinite(scores_oob))

    # 6. Empty graph & fibonacci_sphere_directions(0)
    assert fibonacci_sphere_directions(0).shape == (0, 3)
    g_empty = build_grid_navgraph(0, 0)
    audio_empty = SteamAudioMapModel.from_navgraph(g_empty)
    assert audio_empty.effective_acoustic_distance(0, 0) == 0.0
    assert np.all(audio_empty.portal_arrival_vector(0, 0) == 0.0)
    assert (
        audio_empty.portal_direction_contrast_score(
            p_pos,
            p_nodes,
            np.zeros(t_len, dtype=np.float32),
            np.zeros(t_len, dtype=np.float32),
            e_xyz,
            e_nodes,
            np.ones(t_len, dtype=np.bool_),
        ).shape
        == (k_cand,)
    )
