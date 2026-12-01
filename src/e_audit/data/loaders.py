"""Hugging Face loaders for CounterStrike-1K (Parquet-only) & CS2CD (317 VAC-banned matches).

Hardened against real-world CS2 demo quirks verified on live Hugging Face Parquets:
  - Null/NaN `velocity_X/Y/Z`, `X/Y/Z`, `yaw/pitch`, nullable boolean `is_alive`/`walk`/`fire`,
  - Source 2 `entityid` recycling across rounds for `smokegrenade_detonate`/`expired`,
  - Float-encoded `team_num`/`item_def_idx` and spectator `team_num == 0` rows,
  - Column-projected PyArrow reading (~23 of 222 CS2CD columns) for 5-10x faster I/O.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from e_audit.data.schema import (
    SILENCED_WEAPON_IDS,
    WEAPON_CLASS_GRENADE,
    WEAPON_CLASS_KNIFE,
    WEAPON_CLASS_PRIMARY,
    CanonicalRound,
    classify_weapon_id,
    classify_weapon_name,
    infer_deterministic_footsteps,
)
from e_audit.physics.navmesh import NavGraph, build_grid_navgraph

_CS2CD_REQUIRED_COLS: tuple[str, ...] = (
    "tick",
    "steamid",
    "total_rounds_played",
    "X",
    "Y",
    "Z",
    "velocity_X",
    "velocity_Y",
    "velocity_Z",
    "yaw",
    "pitch",
    "is_alive",
    "team_num",
    "flash_duration",
    "is_walking",
    "FIRE",
    "duck_amount",
    "is_in_reload",
    "is_scoped",
    "item_def_idx",
    "active_weapon_name",
    "is_silencer_on",
    "in_bomb_zone",
)

_CS1K_STATE_COLS: tuple[str, ...] = (
    "tick",
    "player_id",
    "round_idx",
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "yaw",
    "pitch",
    "player_alive",
    "team_num",
    "flash_duration",
    "grounded",
    "duck_amount",
    "active_weapon_id",
    "is_scoped",
    "is_reloading",
    "has_bomb",
)

_CS1K_ACTION_COLS: tuple[str, ...] = ("tick", "player_id", "walk", "fire")


def _norm_sid(val: Any) -> str:
    """Normalize steamid / anonymized player string (strips trailing `.0` from float coercion)."""
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-2]
    return s


def _col_f32(df: Any, col: str, default: float = 0.0) -> NDArray[np.float32]:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float32)
    arr = df[col].astype("float64").fillna(default).to_numpy(dtype=np.float32)
    clean = np.nan_to_num(arr, nan=default, posinf=default, neginf=default)
    return np.asarray(clean, dtype=np.float32)


def _col_bool(df: Any, col: str, default: bool = False) -> NDArray[np.bool_]:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.bool_)
    # Handles PyArrow nullable boolean (<NA>), float NaN, object None, and int 0/1 safely
    ser = df[col].astype("object").where(df[col].notna(), default)
    return np.asarray([bool(v) for v in ser.tolist()], dtype=np.bool_)


def _col_i64(df: Any, col: str, default: int = 0) -> NDArray[np.int64]:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.int64)
    arr = df[col].astype("float64").fillna(float(default)).to_numpy(dtype=np.float64)
    arr = np.nan_to_num(arr, nan=float(default), posinf=float(default), neginf=float(default))
    return np.asarray(arr, dtype=np.int64)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = -1) -> int:
    try:
        f = float(val)
        return int(f) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _match_smoke_expiry(
    eid: int,
    t0: int,
    exp_by_eid: dict[int, list[int]],
    tick_rate: int,
) -> int:
    """Match a smoke detonation to the earliest valid expiry `t1 > t0` (handles entityid reuse)."""
    default_t1 = t0 + 18 * tick_rate
    max_t1 = t0 + 22 * tick_rate
    cands = exp_by_eid.get(eid)
    if not cands:
        return default_t1
    for t1 in cands:
        if t0 < t1 <= max_t1:
            return t1
    return default_t1


def _read_parquet_projected(path: str | Path, desired_cols: tuple[str, ...]) -> Any:
    """Zero-waste column-projected Parquet reader (reads ~23 of 222 CS2CD columns via PyArrow)."""
    import pandas as pd  # type: ignore[import-untyped]

    try:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        schema_names = set(pq.read_schema(path).names)
        cols = [c for c in desired_cols if c in schema_names]
        return pq.read_table(path, columns=cols or None).to_pandas()
    except ImportError:
        return pd.read_parquet(path)


def load_cs2cd_match_json_and_parquet(
    parquet_path: str | Path,
    json_path: str | Path,
    *,
    step_hz: int = 8,
    tick_rate: int = 64,
) -> list[CanonicalRound]:
    """Parse one real CS2CD match (`.parquet` + `.json`) into CanonicalRound objects.

    Requires optional `pandas` + `pyarrow` (`pip install -e ".[data]"`).
    """
    meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    info = meta.get("CSstats_info", [{}])
    map_name = str(info[0].get("map", "unknown")) if info else "unknown"
    cheater_ids = {
        _norm_sid(c["steamid"])
        for c in meta.get("cheaters", [])
        if isinstance(c, dict) and c.get("steamid") is not None
    }

    df = _read_parquet_projected(parquet_path, _CS2CD_REQUIRED_COLS)
    if len(df) == 0 or "steamid" not in df.columns or "tick" not in df.columns:
        return []
    stride = max(1, tick_rate // step_hz)

    raw_sids = [_norm_sid(s) for s in df["steamid"].dropna().unique()]
    steamids = sorted({s for s in raw_sids if s and s.lower() != "nan"})[:10]
    if len(steamids) < 2:
        return []
    sid_to_idx = {s: i for i, s in enumerate(steamids)}
    cheater_slots = tuple(sid_to_idx[s] for s in cheater_ids if s in sid_to_idx)

    # Extract explicit footstep, smoke (entityid-reuse safe!), and HE blast intervals from JSON
    foot_set: set[tuple[int, int]] = set()
    for ev in meta.get("player_footstep", []):
        if not isinstance(ev, dict):
            continue
        sid = _norm_sid(ev.get("user_steamid", ""))
        tk = _safe_int(ev.get("tick"), -1)
        if sid in sid_to_idx and tk >= 0:
            foot_set.add((tk // stride, sid_to_idx[sid]))

    exp_by_eid: dict[int, list[int]] = {}
    for ev in meta.get("smokegrenade_expired", []):
        if not isinstance(ev, dict):
            continue
        eid = _safe_int(ev.get("entityid"), -1)
        tk = _safe_int(ev.get("tick"), -1)
        if eid >= 0 and tk >= 0:
            exp_by_eid.setdefault(eid, []).append(tk)
    for lst in exp_by_eid.values():
        lst.sort()

    smokes: list[tuple[int, int, NDArray[np.float32]]] = []
    for det in meta.get("smokegrenade_detonate", []):
        if not isinstance(det, dict):
            continue
        t0 = _safe_int(det.get("tick"), -1)
        if t0 < 0:
            continue
        eid = _safe_int(det.get("entityid"), -1)
        t1 = _match_smoke_expiry(eid, t0, exp_by_eid, tick_rate)
        pos_s = np.array(
            [_safe_float(det.get("x")), _safe_float(det.get("y")), _safe_float(det.get("z"))],
            dtype=np.float32,
        )
        smokes.append((t0, t1, pos_s))

    he_blasts: list[tuple[int, int, NDArray[np.float32]]] = []
    he_dur = int(2.5 * tick_rate)
    for det in meta.get("hegrenade_detonate", []):
        if not isinstance(det, dict):
            continue
        t0 = _safe_int(det.get("tick"), -1)
        if t0 < 0:
            continue
        pos_h = np.array(
            [_safe_float(det.get("x")), _safe_float(det.get("y")), _safe_float(det.get("z"))],
            dtype=np.float32,
        )
        he_blasts.append((t0, t0 + he_dur, pos_h))

    rounds_out: list[CanonicalRound] = []
    if "total_rounds_played" not in df.columns:
        return rounds_out

    for r_idx, r_df in df.groupby("total_rounds_played", sort=True):
        if r_idx is None or (isinstance(r_idx, float) and not math.isfinite(r_idx)):
            continue
        ticks_raw = _col_i64(r_df, "tick", -1)
        valid_ticks = np.unique(ticks_raw[ticks_raw >= 0])
        all_ticks = np.sort(valid_ticks)[::stride]
        if len(all_ticks) < 16:
            continue
        sub = r_df[r_df["tick"].isin(all_ticks)]
        t_len = len(all_ticks)

        pos = np.zeros((t_len, 10, 3), dtype=np.float32)
        vel = np.zeros((t_len, 10, 3), dtype=np.float32)
        yaw = np.zeros((t_len, 10), dtype=np.float32)
        pitch = np.zeros((t_len, 10), dtype=np.float32)
        alive = np.zeros((t_len, 10), dtype=np.bool_)
        flash = np.zeros((t_len, 10), dtype=np.float32)
        walking = np.zeros((t_len, 10), dtype=np.bool_)
        firing = np.zeros((t_len, 10), dtype=np.bool_)
        footstep = np.zeros((t_len, 10), dtype=np.bool_)
        duck = np.zeros((t_len, 10), dtype=np.float32)
        reloading = np.zeros((t_len, 10), dtype=np.bool_)
        scoped = np.zeros((t_len, 10), dtype=np.bool_)
        w_class = np.zeros((t_len, 10), dtype=np.int8)
        silenced = np.zeros((t_len, 10), dtype=np.bool_)
        team = np.full(10, 2, dtype=np.int8)

        p_mapped = sub["steamid"].map(lambda x: sid_to_idx.get(_norm_sid(x), -1)).to_numpy(
            dtype=np.int64
        )
        valid = p_mapped >= 0
        if np.any(valid):
            sub_v = sub.iloc[np.flatnonzero(valid)]
            p_idx = p_mapped[valid]
            ticks_v = _col_i64(sub_v, "tick", 0)
            t_idx = np.clip(np.searchsorted(all_ticks, ticks_v), 0, t_len - 1)

            pos[t_idx, p_idx, 0] = _col_f32(sub_v, "X")
            pos[t_idx, p_idx, 1] = _col_f32(sub_v, "Y")
            pos[t_idx, p_idx, 2] = _col_f32(sub_v, "Z")
            vel[t_idx, p_idx, 0] = _col_f32(sub_v, "velocity_X")
            vel[t_idx, p_idx, 1] = _col_f32(sub_v, "velocity_Y")
            vel[t_idx, p_idx, 2] = _col_f32(sub_v, "velocity_Z")
            yaw[t_idx, p_idx] = _col_f32(sub_v, "yaw")
            pitch[t_idx, p_idx] = _col_f32(sub_v, "pitch")
            alive[t_idx, p_idx] = _col_bool(sub_v, "is_alive")
            flash[t_idx, p_idx] = _col_f32(sub_v, "flash_duration")
            walking[t_idx, p_idx] = _col_bool(sub_v, "is_walking")
            firing[t_idx, p_idx] = _col_bool(sub_v, "FIRE")
            duck[t_idx, p_idx] = np.clip(_col_f32(sub_v, "duck_amount"), 0.0, 1.0)
            reloading[t_idx, p_idx] = _col_bool(sub_v, "is_in_reload")
            scoped[t_idx, p_idx] = _col_bool(sub_v, "is_scoped")

            if "item_def_idx" in sub_v.columns:
                wids = _col_i64(sub_v, "item_def_idx", 0)
                w_class[t_idx, p_idx] = np.array(
                    [classify_weapon_id(int(w)) for w in wids], dtype=np.int8
                )
                silenced[t_idx, p_idx] = np.isin(wids, list(SILENCED_WEAPON_IDS))
            elif "active_weapon_name" in sub_v.columns:
                names = sub_v["active_weapon_name"].fillna("").astype(str).tolist()
                parsed = [classify_weapon_name(nm) for nm in names]
                w_class[t_idx, p_idx] = np.array([p[0] for p in parsed], dtype=np.int8)
                silenced[t_idx, p_idx] = np.array([p[1] for p in parsed], dtype=np.bool_)
            if "is_silencer_on" in sub_v.columns:
                silenced[t_idx, p_idx] |= _col_bool(sub_v, "is_silencer_on")
            if "team_num" in sub_v.columns:
                t_nums = _col_i64(sub_v, "team_num", 0)
                valid_team = (t_nums == 2) | (t_nums == 3)
                if np.any(valid_team):
                    team[p_idx[valid_team]] = t_nums[valid_team].astype(np.int8)
            if foot_set:
                bins = (ticks_v // stride).tolist()
                for b_val, ti, pi in zip(bins, t_idx.tolist(), p_idx.tolist(), strict=False):
                    if (b_val, pi) in foot_set:
                        footstep[ti, pi] = True

        smoke_list: list[NDArray[np.float32]] = []
        he_list: list[NDArray[np.float32]] = []
        for tk in all_ticks:
            active = [s_pos for t0, t1, s_pos in smokes if t0 <= int(tk) <= t1]
            smoke_list.append(
                np.stack(active, axis=0) if active else np.zeros((0, 3), dtype=np.float32)
            )
            active_he = [h_pos for t0, t1, h_pos in he_blasts if t0 <= int(tk) <= t1]
            he_list.append(
                np.stack(active_he, axis=0) if active_he else np.zeros((0, 3), dtype=np.float32)
            )

        rounds_out.append(
            CanonicalRound(
                source_dataset="cs2cd",
                match_id=Path(parquet_path).stem,
                round_idx=int(r_idx),
                map_name=map_name,
                step_hz=step_hz,
                ticks=all_ticks.astype(np.int64),
                positions=pos,
                velocities=vel,
                yaws_deg=yaw,
                pitches_deg=pitch,
                alive=alive,
                team_num=team,
                flash_duration=flash,
                is_walking=walking,
                is_firing=firing,
                is_footstep=footstep,
                smoke_centers=smoke_list,
                cheater_slots=cheater_slots,
                duck_amount=duck,
                grounded=(np.abs(vel[..., 2]) < 25.0),
                is_reloading=reloading,
                is_scoped=scoped,
                weapon_class=w_class,
                is_silenced=silenced,
                he_centers=he_list,
            )
        )
    return rounds_out


def load_counterstrike1k_match_parquets(
    states_parquet: str | Path,
    actions_parquet: str | Path,
    events_parquet: str | Path,
    *,
    map_name: str,
    match_id: str,
    step_hz: int = 8,
    tick_rate: int = 64,
) -> list[CanonicalRound]:
    """Parse one clean Tier-1 HLTV pro match from ArnieRamesh/CounterStrike-Dataset Parquets."""
    import pandas as pd  # type: ignore[import-untyped]

    states = _read_parquet_projected(states_parquet, _CS1K_STATE_COLS)
    actions = _read_parquet_projected(actions_parquet, _CS1K_ACTION_COLS)
    events = pd.read_parquet(events_parquet)
    if len(states) == 0:
        return []
    stride = max(1, tick_rate // step_hz)

    # Match smoke expiries per (round_idx, entity_id) to handle entity_id reuse cleanly
    exp_by_reid: dict[tuple[int, int], list[int]] = {}
    exp_df = events[events["event"] == "smokegrenade_expired"]
    for r in exp_df.itertuples(index=False):
        eid = _safe_int(getattr(r, "entity_id", -1), -1)
        rid = _safe_int(getattr(r, "round_idx", -1), -1)
        tk = _safe_int(getattr(r, "tick", -1), -1)
        if eid >= 0 and rid >= 0 and tk >= 0:
            exp_by_reid.setdefault((rid, eid), []).append(tk)
    for lst in exp_by_reid.values():
        lst.sort()

    smokes: list[tuple[int, int, int, NDArray[np.float32]]] = []
    det_df = events[events["event"] == "smokegrenade_detonate"]
    for r in det_df.itertuples(index=False):
        rid = _safe_int(getattr(r, "round_idx", -1), -1)
        eid = _safe_int(getattr(r, "entity_id", -1), -1)
        t0 = _safe_int(getattr(r, "tick", -1), -1)
        if rid < 0 or t0 < 0:
            continue
        cands = exp_by_reid.get((rid, eid), [])
        t1 = next((t for t in cands if t0 < t <= t0 + 22 * tick_rate), t0 + 18 * tick_rate)
        s_xyz = np.array(
            [
                _safe_float(getattr(r, "event_x", 0.0)),
                _safe_float(getattr(r, "event_y", 0.0)),
                _safe_float(getattr(r, "event_z", 0.0)),
            ],
            dtype=np.float32,
        )
        smokes.append((rid, t0, t1, s_xyz))

    he_blasts: list[tuple[int, int, int, NDArray[np.float32]]] = []
    he_dur = int(2.5 * tick_rate)
    he_df = events[events["event"] == "hegrenade_detonate"]
    for r in he_df.itertuples(index=False):
        rid = _safe_int(getattr(r, "round_idx", -1), -1)
        t0 = _safe_int(getattr(r, "tick", -1), -1)
        if rid < 0 or t0 < 0:
            continue
        h_xyz = np.array(
            [
                _safe_float(getattr(r, "event_x", 0.0)),
                _safe_float(getattr(r, "event_y", 0.0)),
                _safe_float(getattr(r, "event_z", 0.0)),
            ],
            dtype=np.float32,
        )
        he_blasts.append((rid, t0, t0 + he_dur, h_xyz))

    act_cols = [c for c in ("tick", "player_id", "walk", "fire") if c in actions.columns]
    merged = (
        states.merge(actions[act_cols], on=["tick", "player_id"], how="left")
        if {"tick", "player_id"}.issubset(act_cols)
        else states
    )

    rounds_out: list[CanonicalRound] = []
    for r_idx, r_df in merged.groupby("round_idx", sort=True):
        if r_idx is None or (isinstance(r_idx, float) and not math.isfinite(r_idx)):
            continue
        ticks_raw = _col_i64(r_df, "tick", -1)
        all_ticks = np.sort(np.unique(ticks_raw[ticks_raw >= 0]))[::stride]
        if len(all_ticks) < 16:
            continue
        sub = r_df[r_df["tick"].isin(all_ticks)]
        t_len = len(all_ticks)

        pos = np.zeros((t_len, 10, 3), dtype=np.float32)
        vel = np.zeros((t_len, 10, 3), dtype=np.float32)
        yaw = np.zeros((t_len, 10), dtype=np.float32)
        pitch = np.zeros((t_len, 10), dtype=np.float32)
        alive = np.zeros((t_len, 10), dtype=np.bool_)
        flash = np.zeros((t_len, 10), dtype=np.float32)
        walking = np.zeros((t_len, 10), dtype=np.bool_)
        firing = np.zeros((t_len, 10), dtype=np.bool_)
        grounded = np.ones((t_len, 10), dtype=np.bool_)
        duck = np.zeros((t_len, 10), dtype=np.float32)
        reloading = np.zeros((t_len, 10), dtype=np.bool_)
        scoped = np.zeros((t_len, 10), dtype=np.bool_)
        w_class = np.zeros((t_len, 10), dtype=np.int8)
        silenced = np.zeros((t_len, 10), dtype=np.bool_)
        has_bomb = np.zeros((t_len, 10), dtype=np.bool_)
        team = np.full(10, 2, dtype=np.int8)

        p_all = _col_i64(sub, "player_id", -1)
        valid = (p_all >= 0) & (p_all < 10)
        if np.any(valid):
            sub_v = sub.iloc[np.flatnonzero(valid)]
            p_idx = p_all[valid]
            t_idx = np.clip(np.searchsorted(all_ticks, _col_i64(sub_v, "tick", 0)), 0, t_len - 1)

            pos[t_idx, p_idx, 0] = _col_f32(sub_v, "pos_x")
            pos[t_idx, p_idx, 1] = _col_f32(sub_v, "pos_y")
            pos[t_idx, p_idx, 2] = _col_f32(sub_v, "pos_z")
            vel[t_idx, p_idx, 0] = _col_f32(sub_v, "vel_x")
            vel[t_idx, p_idx, 1] = _col_f32(sub_v, "vel_y")
            vel[t_idx, p_idx, 2] = _col_f32(sub_v, "vel_z")
            yaw[t_idx, p_idx] = _col_f32(sub_v, "yaw")
            pitch[t_idx, p_idx] = _col_f32(sub_v, "pitch")
            alive[t_idx, p_idx] = _col_bool(sub_v, "player_alive")
            flash[t_idx, p_idx] = _col_f32(sub_v, "flash_duration")
            walking[t_idx, p_idx] = _col_bool(sub_v, "walk")
            firing[t_idx, p_idx] = _col_bool(sub_v, "fire")
            grounded[t_idx, p_idx] = _col_bool(sub_v, "grounded", default=True)
            duck[t_idx, p_idx] = np.clip(_col_f32(sub_v, "duck_amount"), 0.0, 1.0)
            reloading[t_idx, p_idx] = _col_bool(sub_v, "is_reloading")
            scoped[t_idx, p_idx] = _col_bool(sub_v, "is_scoped")
            has_bomb[t_idx, p_idx] = _col_bool(sub_v, "has_bomb")
            if "active_weapon_id" in sub_v.columns:
                wids = _col_i64(sub_v, "active_weapon_id", 0)
                w_class[t_idx, p_idx] = np.array(
                    [classify_weapon_id(int(w)) for w in wids], dtype=np.int8
                )
                silenced[t_idx, p_idx] = np.isin(wids, list(SILENCED_WEAPON_IDS))
            t_nums = _col_i64(sub_v, "team_num", 0)
            valid_team = (t_nums == 2) | (t_nums == 3)
            if np.any(valid_team):
                team[p_idx[valid_team]] = t_nums[valid_team].astype(np.int8)

        footstep = infer_deterministic_footsteps(vel, alive, walking, grounded=grounded)
        r_smokes = [(t0, t1, s_pos) for r_id, t0, t1, s_pos in smokes if r_id == int(r_idx)]
        r_hes = [(t0, t1, h_pos) for r_id, t0, t1, h_pos in he_blasts if r_id == int(r_idx)]
        smoke_list: list[NDArray[np.float32]] = []
        he_list: list[NDArray[np.float32]] = []
        for tk in all_ticks:
            active = [s_pos for t0, t1, s_pos in r_smokes if t0 <= int(tk) <= t1]
            smoke_list.append(
                np.stack(active, axis=0) if active else np.zeros((0, 3), dtype=np.float32)
            )
            active_he = [h_pos for t0, t1, h_pos in r_hes if t0 <= int(tk) <= t1]
            he_list.append(
                np.stack(active_he, axis=0) if active_he else np.zeros((0, 3), dtype=np.float32)
            )

        rounds_out.append(
            CanonicalRound(
                source_dataset="counterstrike_1k",
                match_id=match_id,
                round_idx=int(r_idx),
                map_name=map_name,
                step_hz=step_hz,
                ticks=all_ticks.astype(np.int64),
                positions=pos,
                velocities=vel,
                yaws_deg=yaw,
                pitches_deg=pitch,
                alive=alive,
                team_num=team,
                flash_duration=flash,
                is_walking=walking,
                is_firing=firing,
                is_footstep=footstep,
                smoke_centers=smoke_list,
                cheater_slots=(),
                duck_amount=duck,
                grounded=grounded,
                is_reloading=reloading,
                is_scoped=scoped,
                weapon_class=w_class,
                is_silenced=silenced,
                has_bomb=has_bomb,
                he_centers=he_list,
            )
        )
    return rounds_out


def build_synthetic_corridor_arena() -> NavGraph:
    """Two-lane arena separated by a solid concrete middle wall (for fast CI verification)."""
    wall = np.zeros((14, 14), dtype=np.bool_)
    wall[6:8, :] = True
    wall[6:8, 2] = False
    wall[6:8, 11] = False
    return build_grid_navgraph(14, 14, spacing_units=128.0, wall_mask=wall, map_name="corridor_sim")


def simulate_round_on_navgraph(
    graph: NavGraph,
    *,
    steps: int = 32,
    esp_strength: float = 0.0,
    seed: int = 42,
) -> tuple[CanonicalRound, dict[str, Any]]:
    """Simulate a realistic occluded round on `graph`: clean (esp=0) vs closet ESP (esp>0)."""
    rng = np.random.default_rng(seed)
    v = graph.num_nodes
    left_nodes = np.where(graph.coords[:, 0] < -200.0)[0]
    p0_node = int(rng.choice(left_nodes))

    from e_audit.models.schrodinger_bridge import NavMeshSchrodingerBridge

    base_pot = np.zeros((steps, v), dtype=np.float64)
    base_pot[:, graph.coords[:, 0] <= 100.0] = 8.0
    bridge = NavMeshSchrodingerBridge(graph, stay_prob=0.45)
    sampled_nodes, _xyz, _lg = bridge.sample_counterfactual_trajectories(
        base_pot, num_samples=1, seed=seed + 777
    )
    e_nodes = sampled_nodes[0]

    pos = np.zeros((steps, 10, 3), dtype=np.float32)
    vel = np.zeros((steps, 10, 3), dtype=np.float32)
    yaw = np.zeros((steps, 10), dtype=np.float32)
    pitch = np.zeros((steps, 10), dtype=np.float32)
    alive = np.zeros((steps, 10), dtype=np.bool_)
    alive[:, 0] = True
    alive[:, 5] = True

    p0_xyz = graph.coords[p0_node]
    pos[:, 0] = p0_xyz[None, :]
    pos[:, 5] = graph.coords[e_nodes]
    vel[1:, 5] = (pos[1:, 5] - pos[:-1, 5]) * 8.0

    door_a = np.array([0.0, (2 - 7.0) * 128.0, 0.0], dtype=np.float32)
    door_b = np.array([0.0, (11 - 7.0) * 128.0, 0.0], dtype=np.float32)
    chosen_door = door_a if rng.random() < 0.5 else door_b
    legit_yaw = math.degrees(
        math.atan2(float(chosen_door[1] - p0_xyz[1]), float(chosen_door[0] - p0_xyz[0]))
    )

    for t in range(steps):
        rel = pos[t, 5] - p0_xyz
        true_yaw = math.degrees(math.atan2(float(rel[1]), float(rel[0])))
        diff = ((true_yaw - legit_yaw + 180.0) % 360.0) - 180.0
        yaw[t, 0] = legit_yaw + esp_strength * diff + float(rng.normal(0.0, 4.0))

    team = np.array([3, 3, 3, 3, 3, 2, 2, 2, 2, 2], dtype=np.int8)
    rnd = CanonicalRound(
        source_dataset="synthetic",
        match_id=f"sim_{seed}",
        round_idx=0,
        map_name=graph.map_name,
        step_hz=8,
        ticks=np.arange(steps, dtype=np.int64) * 8,
        positions=pos,
        velocities=vel,
        yaws_deg=yaw,
        pitches_deg=pitch,
        alive=alive,
        team_num=team,
        flash_duration=np.zeros((steps, 10), dtype=np.float32),
        is_walking=np.ones((steps, 10), dtype=np.bool_),
        is_firing=np.zeros((steps, 10), dtype=np.bool_),
        is_footstep=np.zeros((steps, 10), dtype=np.bool_),
        smoke_centers=[np.zeros((0, 3), dtype=np.float32) for _ in range(steps)],
        cheater_slots=(0,) if esp_strength > 0.0 else (),
    )
    info = {"enemy_nodes": e_nodes, "right_mask": graph.coords[:, 0] > 100.0, "num_nodes": v}
    return rnd, info


def simulate_lookaway_dma_radar_round(
    graph: NavGraph,
    apsp_dist: np.ndarray,
    *,
    steps: int = 32,
    is_dma_cheater: bool = False,
    seed: int = 42,
) -> tuple[CanonicalRound, dict[str, Any]]:
    """Simulate a disciplined 2D DMA Web-Radar cheater who NEVER aims through walls."""
    rnd, info = simulate_round_on_navgraph(graph, steps=steps, esp_strength=0.0, seed=seed)
    rng = np.random.default_rng(seed + 404)
    p_nodes = graph.nearest_nodes(rnd.positions[:, 0, :])
    e_nodes = info["enemy_nodes"]
    right_nodes = np.where(info["right_mask"])[0]
    med_ttc = float(np.median(apsp_dist[int(p_nodes[0]), right_nodes])) / 240.0

    w_class = np.full((steps, 10), WEAPON_CLASS_PRIMARY, dtype=np.int8)
    reloading = np.zeros((steps, 10), dtype=np.bool_)
    for t in range(steps):
        d_geo = float(apsp_dist[int(p_nodes[t]), int(e_nodes[t])])
        ttc = d_geo / 240.0
        if is_dma_cheater:
            if ttc > med_ttc:
                w_class[t, 0] = WEAPON_CLASS_GRENADE if (t % 2 == 0) else WEAPON_CLASS_KNIFE
            else:
                w_class[t, 0] = WEAPON_CLASS_PRIMARY
        else:
            if rng.random() < 0.45:
                w_class[t, 0] = WEAPON_CLASS_GRENADE if (t % 2 == 0) else WEAPON_CLASS_KNIFE
    rnd.weapon_class = w_class
    rnd.is_reloading = reloading
    rnd.grounded = np.ones((steps, 10), dtype=np.bool_)
    rnd.duck_amount = np.zeros((steps, 10), dtype=np.float32)
    rnd.cheater_slots = (0,) if is_dma_cheater else ()
    return rnd, info
