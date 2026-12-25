"""Adversarial Data Causality, Label-Blind Loaders, Real Layouts & Splits Tests."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from e_audit.cli import build_synthetic_smoke_arena
from e_audit.config import MODEL_PRESETS
from e_audit.data.loaders import (
    _match_smoke_interval,
    extract_cs2cd_eval_annotations,
    load_counterstrike1k_match_parquets,
    load_cs2cd_match_json_and_parquet,
)
from e_audit.data.schema import (
    WEAPON_CLASS_KNIFE,
    WEAPON_CLASS_UNKNOWN,
    classify_weapon_id,
    classify_weapon_name,
)
from e_audit.data.shards import (
    build_separated_round_views,
    load_verified_shard_tensors,
    save_shard_npz,
    sha256_shard_file,
)
from e_audit.data.splits import (
    assert_zero_series_leakage,
    build_cs2cd_eval_splits,
    build_series_disjoint_pro_splits,
)
from e_audit.data.timeline import (
    bin_events_causally,
    compute_flash_elapsed_from_duration,
)
from e_audit.eval.audit import _collect_listener_cues, _locate_all_players_round
from e_audit.physics.acoustics import AcousticObservationModel
from e_audit.physics.observations import compute_team_visibility_mask


def _write_synthetic_cs2cd_fixture(
    tmp_path: Path, *, cheaters_list: list[str]
) -> tuple[Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    sids = [f"765611980000000{i:02d}" for i in range(12)]
    rows = []
    for tk in range(100, 441, 4):
        for idx, sid in enumerate(sids):
            team = 3 if idx < 6 else 2
            if idx >= 10 and tk > 120:
                continue
            rows.append(
                {
                    "tick": tk,
                    "total_rounds_played": 0,
                    "steamid": sid,
                    "team_num": float(team),
                    "X": float(-400.0 + idx * 10.0 + (tk - 100))
                    if team == 3
                    else float(400.0 + idx * 5.0),
                    "Y": float(-200.0 + 50.0 * idx),
                    "Z": 0.0,
                    "velocity_X": None if tk == 100 else 180.0,
                    "velocity_Y": 0.0,
                    "velocity_Z": 0.0,
                    "yaw": float((tk + idx * 15) % 360 - 180),
                    "pitch": 0.0,
                    "is_alive": True,
                    "is_airborne": False,
                    "duck_amount": 0.0,
                    "is_scoped": False,
                    "is_reloading": False,
                    "has_bomb": False,
                    "FIRE": True,
                    "item_def_idx": 42.0 if idx == 0 else 7.0,
                    "active_weapon_name": "weapon_knife" if idx == 0 else "weapon_ak47",
                    "flash_duration": 3.0 if tk >= 176 else 0.0,
                    "health": 100,
                    "armor_value": 100,
                    "current_equip_value": 4200,
                    "is_freeze_period": tk < 160,
                    "is_warmup_period": False,
                }
            )
    pq_path = tmp_path / "match_test.parquet"
    pd.DataFrame(rows).to_parquet(pq_path, index=False)

    meta = {
        "CSstats_info": {"map": "de_mirage"},
        "cheaters": cheaters_list,
        "round_freeze_end": [{"tick": 160}],
        "round_end": [{"tick": 360, "winner": 3, "reason": "eliminated"}],
        "smokegrenade_detonate": [{"tick": 164, "entityid": 77, "x": 150.0, "y": 50.0, "z": 0.0}],
        "smokegrenade_expired": [{"tick": 164 + 1412, "entityid": 77}],
        "weapon_fire": [
            {"tick": 180, "user_steamid": sids[0], "weapon": "weapon_knife"},
            {"tick": 180, "user_steamid": sids[1], "weapon": "weapon_ak47"},
            {"tick": 196, "user_steamid": sids[2], "weapon": "weapon_flashbang"},
        ],
        "bomb_planted": [{"tick": 220, "site": 412, "x": 100.0, "y": 100.0, "z": 0.0}],
    }
    json_path = tmp_path / "match_test.json"
    json_path.write_text(json.dumps(meta), encoding="utf-8")
    return pq_path, json_path


def test_causal_smoke_expiry_flash_onset_and_weapon_schema_fixes() -> None:
    """GPT P1 #2 & Opus P2: causal smoke expiry, flash onset precedence, weapon ID 0 & Zeus."""
    # 1. GPT P1 #2: adding a future smoke expiry at 1412 MUST NOT change active state at 1410!
    s_no_exp = _match_smoke_interval(
        1, 0, (0.0, 0.0, 0.0), {}, tick_rate=64, smoke_max_duration_ticks=1600
    )
    s_exp = _match_smoke_interval(
        1, 0, (0.0, 0.0, 0.0), {1: [1412]}, tick_rate=64, smoke_max_duration_ticks=1600
    )
    assert s_no_exp.start_tick <= 1410 <= s_no_exp.end_tick
    assert s_exp.start_tick <= 1410 <= s_exp.end_tick
    assert s_exp.end_tick < 1413  # Deactivates strictly AFTER expiry (causal!)

    # 2. GPT P1 #2: explicit `player_blind` onset at tick 1 sampled at 16 -> 15/64 = 0.234375s!
    tks = np.array([0, 16, 32], dtype=np.int64)
    fl_dur = np.array([[0.0], [3.0], [3.0]], dtype=np.float32)
    elapsed = compute_flash_elapsed_from_duration(
        tks, fl_dur, tick_rate=64, blind_onset_ticks={0: [1]}
    )
    assert abs(float(elapsed[1, 0]) - (15.0 / 64.0)) < 1e-6
    assert abs(float(elapsed[2, 0]) - (31.0 / 64.0)) < 1e-6

    # 3. GPT P1 #2 & Opus P2: weapon ID 0 is UNKNOWN (-1), Zeus (31) matches name (KNIFE=3)
    assert classify_weapon_id(0) == WEAPON_CLASS_UNKNOWN
    assert classify_weapon_id(31) == WEAPON_CLASS_KNIFE
    assert classify_weapon_name("weapon_taser")[0] == WEAPON_CLASS_KNIFE

    # 4. Causal (t_{k-1}, t_k] binning
    grid = np.array([96, 112, 128, 144], dtype=np.int64)
    counts = bin_events_causally(
        np.array([96, 103, 112, 127, 144], dtype=np.int64), np.zeros(5, dtype=np.int64), grid, 1
    )[:, 0]
    assert np.array_equal(counts, np.array([1, 2, 1, 1], dtype=np.uint8))


def test_label_blind_cs2cd_and_cs1k_column_live_kill_and_footstep_parity(tmp_path: Path) -> None:
    """Verify label-blind CS2CD, unified footsteps, CS-1K armor_value/balance & live kills!"""
    pq_a, j_clean = _write_synthetic_cs2cd_fixture(tmp_path / "a", cheaters_list=[])
    pq_b, j_cheat = _write_synthetic_cs2cd_fixture(
        tmp_path / "b", cheaters_list=["76561198000000010", "76561198000000011"]
    )
    ra = load_cs2cd_match_json_and_parquet(pq_a, j_clean, match_id="no_cheater_m0", step_hz=4)[0]
    rb = load_cs2cd_match_json_and_parquet(pq_b, j_cheat, match_id="with_cheater_m0", step_hz=4)[0]

    assert ra.match_id == "no_cheater_m0"
    assert ra.roster_ids == rb.roster_ids
    assert np.array_equal(ra.positions, rb.positions, equal_nan=True)
    assert np.array_equal(ra.firearm_fired, rb.firearm_fired)
    assert np.array_equal(ra.get_utility_thrown(), rb.get_utility_thrown())
    # Grenade throw at tick 196 populates `utility_thrown` WITHOUT polluting `firearm_fired`!
    assert bool(np.any(ra.get_utility_thrown()[:, 2])) and not bool(np.any(ra.firearm_fired[:, 2]))
    assert np.array_equal(ra.footstep_count, rb.footstep_count)
    # Unified cadence footsteps: non-zero because players run at 180 HU/s!
    assert int(np.sum(ra.footstep_count)) > 0 and not ra.footstep_source_observed
    # Numeric entity ID `412` in bomb_planted stays `-1` (NOT falsely matched!)
    assert np.all(ra.bomb_site == -1)

    ann_b = extract_cs2cd_eval_annotations(j_cheat, rb.roster_ids, match_id=rb.match_id)
    assert ann_b.match_id == "with_cheater_m0"
    assert "76561198000000010" in ann_b.cheater_steamids

    # CS-1K fixture with real `armor_value`/`balance` cols + out-of-window kills (Opus P1 #6/#7)
    cs1k_dir = tmp_path / "cs1k"
    cs1k_dir.mkdir()
    s_rows = []
    for tk in range(160, 361, 4):
        for pid in range(10):
            s_rows.append(
                {
                    "tick": tk,
                    "player_id": pid,
                    "round_idx": 1,
                    "pos_x": float(pid * 20 + tk),
                    "pos_y": 0.0,
                    "pos_z": 0.0,
                    "vel_x": 200.0,
                    "vel_y": 0.0,
                    "vel_z": 0.0,
                    "yaw": 0.0,
                    "pitch": 0.0,
                    "player_alive": True,
                    "team_num": 3 if pid < 5 else 2,
                    "flash_duration": 0.0,
                    "grounded": True,
                    "duck_amount": 0.0,
                    "active_weapon_id": 7,
                    "is_scoped": False,
                    "is_reloading": False,
                    "has_bomb": False,
                    "health": 100,
                    "armor_value": 85,
                    "balance": 3700,
                }
            )
    pd.DataFrame(s_rows).to_parquet(cs1k_dir / "states.parquet", index=False)
    pd.DataFrame([{"tick": 160, "player_id": 0, "walk": False, "fire": False}]).to_parquet(
        cs1k_dir / "actions.parquet", index=False
    )
    # Include a stale warmup/pre-live kill at tick 50 for ALL 5 enemies (Opus P1 #6 bug!)
    ev_rows = [
        {"tick": 160, "round_idx": 1, "event": "round_freeze_end"},
        {"tick": 360, "round_idx": 1, "event": "round_end", "winner": 3, "reason": "elim"},
        {
            "tick": 196,
            "round_idx": 1,
            "event": "weapon_fire",
            "player_id": 2,
            "weapon": "weapon_flashbang",
            "weapon_id": 43,
        },
    ] + [
        {
            "tick": 50,
            "round_idx": 1,
            "event": "player_death",
            "player_id": pid,
            "attacker_id": 0,
            "weapon": "ak47",
        }
        for pid in range(5, 10)
    ]
    pd.DataFrame(ev_rows).to_parquet(cs1k_dir / "events.parquet", index=False)

    r1k = load_counterstrike1k_match_parquets(
        cs1k_dir / "states.parquet",
        cs1k_dir / "actions.parquet",
        cs1k_dir / "events.parquet",
        map_name="de_nuke",
        match_id="nuke_r1",
    )[0]
    assert int(r1k.armor[0, 0]) == 85
    assert int(r1k.equipment_value[0, 0]) == 3700
    assert bool(np.any(r1k.get_utility_thrown()[:, 2]))
    assert not bool(np.any(r1k.firearm_fired[:, 2]))
    assert len(r1k.kill_events) == 0, "Out-of-window pre-live kills leaked into round!"
    views = build_separated_round_views(
        r1k,
        observer_team=3,
        player_areas=np.zeros((r1k.num_steps, 10), dtype=np.int32),
        team_sees_enemy=np.zeros((r1k.num_steps, 5), dtype=np.bool_),
    )
    # All 5 enemies alive -> public_features[:, 5] MUST be 1.0 (NOT 0.0!)
    assert np.allclose(views.public_features[:, 5], 1.0)


def test_real_end_to_end_causality_recomputing_visibility_and_acoustics(tmp_path: Path) -> None:
    """Opus P0.6 & GPT P0.1: flipping `yaw[t_cut:]` and recomputing visibility + acoustics leaves
    `ObservationBatch[:t_cut+1]` BIT-FOR-BIT IDENTICAL!
    """
    arena = build_synthetic_smoke_arena()
    cfg = MODEL_PRESETS["tiny"]
    pq_path, j_path = _write_synthetic_cs2cd_fixture(tmp_path, cheaters_list=[])
    rnd = load_cs2cd_match_json_and_parquet(pq_path, j_path, step_hz=4)[0]
    t_cut = 4
    assert rnd.num_steps > t_cut + 2

    obs_slots = (0, 1, 2, 3, 4)
    en_slots = (5, 6, 7, 8, 9)
    ac_model = AcousticObservationModel()

    areas_orig = _locate_all_players_round(rnd, arena)
    vis_orig = compute_team_visibility_mask(
        rnd, arena, cfg, observer_slots=obs_slots, enemy_slots=en_slots
    )
    _, cue_orig = _collect_listener_cues(
        rnd,
        arena,
        ac_model,
        player_areas=areas_orig,
        observer_slots=obs_slots,
        enemy_slots=en_slots,
        seed=99,
    )
    v_orig = build_separated_round_views(
        rnd,
        observer_team=3,
        player_areas=areas_orig,
        team_sees_enemy=vis_orig,
        acoustic_cues=cue_orig,
    )

    # Perturb current `yaw[t_cut:]`, `pitch[t_cut:]`, AND future enemy positions `[t_cut:]`!
    yaw_p = rnd.yaws_deg.copy()
    yaw_p[t_cut:, :] = (yaw_p[t_cut:, :] + 180.0) % 360.0 - 180.0
    pitch_p = rnd.pitches_deg.copy()
    pitch_p[t_cut:, :] = 45.0
    pos_p = rnd.positions.copy()
    pos_p[t_cut:, 5:, 0] += 250.0
    rnd_p = dataclasses.replace(rnd, yaws_deg=yaw_p, pitches_deg=pitch_p, positions=pos_p)

    # RECOMPUTE real visibility AND acoustics from scratch (NOT mocking fixed visibility!)
    areas_p = _locate_all_players_round(rnd_p, arena)
    vis_p = compute_team_visibility_mask(
        rnd_p, arena, cfg, observer_slots=obs_slots, enemy_slots=en_slots
    )
    _, cue_p = _collect_listener_cues(
        rnd_p,
        arena,
        ac_model,
        player_areas=areas_p,
        observer_slots=obs_slots,
        enemy_slots=en_slots,
        seed=99,
    )
    v_p = build_separated_round_views(
        rnd_p, observer_team=3, player_areas=areas_p, team_sees_enemy=vis_p, acoustic_cues=cue_p
    )

    assert np.array_equal(v_orig.team_features[: t_cut + 1], v_p.team_features[: t_cut + 1])
    assert np.array_equal(v_orig.public_features[: t_cut + 1], v_p.public_features[: t_cut + 1])
    assert np.array_equal(v_orig.observer_areas[: t_cut + 1], v_p.observer_areas[: t_cut + 1])
    assert np.array_equal(v_orig.sighting_areas[: t_cut + 1], v_p.sighting_areas[: t_cut + 1])
    assert np.array_equal(v_orig.sighting_age_sec[: t_cut + 1], v_p.sighting_age_sec[: t_cut + 1])
    assert np.array_equal(v_orig.acoustic_cues[: t_cut + 1], v_p.acoustic_cues[: t_cut + 1])


def test_series_disjoint_splits_hive_manifest_and_strict_audio_calibration(tmp_path: Path) -> None:
    """Verify HLTV series splits preserve cal/test AND calibrate_audio rejects missing splits."""
    rows = [
        {"match_id": "m_quar", "series_id": "2399376", "map_name": "de_mirage", "split": "train"},
        {"match_id": "m_nuke", "series_id": "s_nuke_1", "map_name": "de_nuke", "split": "train"},
        {
            "match_id": "m_nuke_c",
            "series_id": "s_nuke_1",
            "map_name": "de_mirage",
            "split": "train",
        },
        {"match_id": "m_val", "series_id": "s_val", "map_name": "de_mirage", "split": "val"},
        {"match_id": "m_test", "series_id": "s_test", "map_name": "de_inferno", "split": "test"},
    ] + [
        {"match_id": f"m_{i}", "series_id": f"s_{i}", "map_name": "de_mirage", "split": "train"}
        for i in range(15)
    ]
    recs = build_series_disjoint_pro_splits(rows)
    assert_zero_series_leakage(recs)
    parts = {r.partition for r in recs}
    assert {"train", "cal", "test", "ood_map_test", "quarantine"}.issubset(parts)

    # CS2CD splits
    cs2_recs = build_cs2cd_eval_splits(
        [{"match_id": f"n{i}", "map_name": "de_mirage"} for i in range(20)],
        [{"match_id": "p1", "map_name": "de_mirage"}, {"match_id": "o1", "map_name": "cs_office"}],
    )
    assert any(r.partition == "mm_adapt" for r in cs2_recs)
    assert any(r.partition == "cal" for r in cs2_recs)

    # calibrate_audio MUST read parquet AND reject rows with missing `split` (Opus P1 #8!)
    scripts_dir = str(Path("scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from calibrate_audio import calibrate_from_members_manifest  # type: ignore[import-not-found]

    mem_pq = tmp_path / "members.parquet"
    pd.DataFrame(
        [
            {"member": "missing_split.flac", "map_name": "de_mirage", "series_id": "s1"},
            {
                "member": "video.mp4",
                "split": "train",
                "map_name": "de_mirage",
                "series_id": "s1",
            },
            {
                "member": "nuke_train.flac",
                "split": "train",
                "map_name": "de_nuke",
                "series_id": "s2",
            },
            {
                "member": "quar.flac",
                "split": "train",
                "map_name": "de_mirage",
                "series_id": "2399376",
            },
        ]
    ).to_parquet(mem_pq, index=False)
    out_cal = calibrate_from_members_manifest(mem_pq, tmp_path / "cal.json")
    cal_data = json.loads(out_cal.read_text(encoding="utf-8"))
    assert cal_data["calibrated_clips"] == 0
    assert cal_data["skipped_missing_split"] == 1
    assert cal_data["skipped_non_audio"] == 1
    assert cal_data["calibration_mode"] == "stft_qc_with_physical_priors"

    # GPT R2 P0.5: Frozen split join overrides published 0.1K train split!
    frozen_f = tmp_path / "frozen.json"
    frozen_f.write_text(
        json.dumps(
            {
                "records": {
                    "match_abc": {
                        "series_id": "s_cal",
                        "map_name": "de_mirage",
                        "partition": "cal",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    mem_hf = tmp_path / "members_hf.parquet"
    pd.DataFrame(
        [
            {
                "member": "clip.audio.flac",
                "shard_path": "shards/map=de_mirage/match=match_abc/s0.tar",
                "byte_offset": 0,
                "byte_length": 16,
                "split": "train",
            }
        ]
    ).to_parquet(mem_hf, index=False)
    out_hf = calibrate_from_members_manifest(
        mem_hf, tmp_path / "cal_hf.json", frozen_splits_json=frozen_f
    )
    hf_data = json.loads(out_hf.read_text(encoding="utf-8"))
    assert hf_data["used_frozen_splits"] is True
    assert hf_data["calibrated_clips"] == 0  # Excluded because canonical partition is `cal`!

    # GPT R3 P0.1 & Opus R3 P0.2: Map-less 1K manifest MUST fail loudly (never leak de_nuke!)
    with pytest.raises(ValueError, match="Missing authoritative map_name"):
        build_series_disjoint_pro_splits(
            [{"match_id": "m_nuke_nomap", "series_id": "s_nk", "map_name": "", "split": "train"}]
        )

    # Colab live fix: extra 10K local dirs sharing an HLTV series with 1K MUST be skipped when
    # `--pro-manifest` is supplied (preventing mixed manifest/fallback series leakage!).
    from prepare_shards import prepare_real_local_shards  # type: ignore[import-not-found]

    raw_pro = tmp_path / "pro_1k_and_10k"
    m_in = raw_pro / "labels" / "map=de_mirage" / "match=m1k_test"
    m_extra = raw_pro / "labels" / "map=de_dust2" / "match=m10k_same_series"
    for md in (m_in, m_extra):
        md.mkdir(parents=True)
        pd.DataFrame([{"tick": 0, "player_id": 0, "round_idx": 1}]).to_parquet(
            md / "states.parquet", index=False
        )
        pd.DataFrame([{"tick": 0, "player_id": 0}]).to_parquet(md / "actions.parquet", index=False)
        pd.DataFrame([{"tick": 0, "round_idx": 1, "event": "round_start"}]).to_parquet(
            md / "events.parquet", index=False
        )
    man_1k = raw_pro / "releases_1k.parquet"
    meta_all = raw_pro / "metadata_all.parquet"
    pd.DataFrame(
        [
            {
                "match_id": "m1k_test",
                "split": "test",
                "hltv_url": "https://www.hltv.org/matches/2399999/a-vs-b",
            }
        ]
    ).to_parquet(man_1k, index=False)
    pd.DataFrame(
        [
            {
                "match_id": "m1k_test",
                "map": "de_mirage",
                "hltv_url": "https://www.hltv.org/matches/2399999/a-vs-b",
            },
            {
                "match_id": "m10k_same_series",
                "map": "de_dust2",
                "hltv_url": "https://www.hltv.org/matches/2399999/a-vs-b",
            },
        ]
    ).to_parquet(meta_all, index=False)
    # Without our fix this raised `AssertionError: Series leakage detected`!
    # Now it cleanly skips `m10k_same_series` (raising RuntimeError only for zero rounds in stub).
    with pytest.raises(RuntimeError, match="Zero shards were produced"):
        prepare_real_local_shards(
            tmp_path / "shards_out_test",
            MODEL_PRESETS["tiny"],
            local_pro_dir=raw_pro / "labels",
            local_cs2cd_dir=None,
            pvs_cache_dir=tmp_path / "pvs",
            pro_manifest_path=man_1k,
            pro_metadata_path=meta_all,
        )
    frz = json.loads((tmp_path / "shards_out_test" / "frozen_pro_splits.json").read_text())
    assert list(frz["records"].keys()) == ["m1k_test"]
    assert frz["records"]["m1k_test"]["partition"] == "test"

    # GPT R3 P1: Versioned v2 shards MUST reject missing SHA-256, missing split, or legacy v1!
    arena_v = build_synthetic_smoke_arena()
    legacy_p = tmp_path / "legacy_v1.npz"
    z5 = np.zeros((4, 5), dtype=np.bool_)
    np.savez_compressed(
        legacy_p,
        team_features=np.zeros((4, 5, 12), dtype=np.float16),
        public_features=np.zeros((4, 8), dtype=np.float32),
        observer_areas=np.zeros((4, 5), dtype=np.int16),
        sighting_areas=np.full((4, 5), -1, dtype=np.int16),
        sighting_age_sec=np.full((4, 5), 99.0, dtype=np.float16),
        acoustic_cues=np.zeros((4, 5, 4), dtype=np.float16),
        team_visibility_mask=z5,
        enemy_areas=np.zeros((4, 5), dtype=np.int16),
        enemy_xyz=np.zeros((4, 5, 3), dtype=np.float32),
        enemy_alive=z5,
        player_xyz=np.zeros((4, 5, 3), dtype=np.float32),
        player_yaw_deg=np.zeros((4, 5), dtype=np.float32),
        player_pitch_deg=np.zeros((4, 5), dtype=np.float32),
        player_vel_xyz=np.zeros((4, 5, 3), dtype=np.float32),
        player_weapon_class=np.zeros((4, 5), dtype=np.int8),
        player_reloading=z5,
        player_alive=z5,
        player_valid_bits=np.zeros((4, 5), dtype=np.uint32),
        ticks=np.arange(4, dtype=np.int64) * 16,
        meta_json=np.array(json.dumps({"split": "train"})),
    )
    leg_sha = sha256_shard_file(legacy_p)
    with pytest.raises(ValueError, match="Missing required shard_sha256"):
        load_verified_shard_tensors(legacy_p, expected_sha256=None, expected_split="train")
    with pytest.raises(ValueError, match="missing `player_utility_thrown`"):
        load_verified_shard_tensors(legacy_p, expected_sha256=leg_sha, expected_split="train")
    # Valid v2 shard with empty embedded split MUST ALSO fail!
    v2_nosplit = tmp_path / "v2_nosplit.npz"
    from e_audit.cli import simulate_synthetic_smoke_round

    rnd_s = simulate_synthetic_smoke_round(arena_v, steps=8, esp_tracking=False, seed=3)
    v_s = build_separated_round_views(
        rnd_s,
        observer_team=3,
        player_areas=np.zeros((8, 10), dtype=np.int32),
        team_sees_enemy=np.zeros((8, 5), dtype=np.bool_),
    )
    save_shard_npz(v2_nosplit, v_s, {"match_id": "m0"})
    v2_sha = sha256_shard_file(v2_nosplit)
    with pytest.raises(ValueError, match="Shard split mismatch or missing"):
        load_verified_shard_tensors(v2_nosplit, expected_sha256=v2_sha, expected_split="train")
