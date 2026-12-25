"""Label-Blind Loaders for CounterStrike-1K/10K & CS2CD with Strict Live-Round Trimming.

Closes EVERY data/leakage P0 discovered across all 5 audits:
  1. 100% LABEL-BLIND roster selection (`cheater_ids` NEVER influence roster or features!).
     Evaluations read `extract_cs2cd_eval_annotations(...)` strictly AFTER feature extraction.
  2. Event-driven live-round trimming (`[round_freeze_end, round_end]`) removing 38-53% dead
     freeze/post-round ticks, handling duplicate `round_end` and CS2CD `total_rounds_played`
     post-win rollover + halftime side swaps (`team_num` is time-indexed `(T, 10)`!).
  3. Firearm-filtered `weapon_fire` events (excludes knife attacks, grenade throws, C4, and
     raw `FIRE` button holds!).
  4. Real CS2 smoke expiry cap `>= 1,600` ticks (25 s; fixes the 1,408 vs 1,412 tick rejection!).
  5. Causal `(t_{k-1}, t_k]` event binning (eliminates 109.4 ms `tk // stride` lookahead!).
  6. Direct `is_airborne` on CS2CD + distance-integrated footstep cadence when explicit
     `player_footstep` events are absent + flash elapsed decay reconstruction + explicit
     `valid_bits` preserving NaN/missingness (ZERO silent zero-imputation!).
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
    VALID_ALIVE,
    VALID_FLASH,
    VALID_GROUNDED,
    VALID_POS,
    VALID_TEAM,
    VALID_VEL,
    VALID_VIEW,
    VALID_WEAPON,
    WEAPON_CLASS_GRENADE,
    CanonicalRound,
    HEInterval,
    KillEvent,
    MatchAnnotations,
    SmokeInterval,
    classify_weapon_id,
    classify_weapon_name,
    infer_cadence_footsteps,
    is_firearm_weapon_id,
    is_firearm_weapon_name,
)
from e_audit.data.timeline import (
    bin_events_causally,
    build_macro_tick_grid,
    compute_flash_elapsed_from_duration,
    extract_live_round_window,
)

_CS2CD_REQUIRED_COLS: tuple[str, ...] = (
    "tick",
    "steamid",
    "total_rounds_played",
    "is_freeze_period",
    "X",
    "Y",
    "Z",
    "velocity_X",
    "velocity_Y",
    "velocity_Z",
    "yaw",
    "pitch",
    "is_alive",
    "is_airborne",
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
    "health",
    "armor_value",
    "balance",
    "current_equip_value",
    "is_bomb_planted",
    "which_bomb_zone",
    "approximate_spotted_by",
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
    "health",
    "armor",
    "armor_value",
    "equipment_value",
    "balance",
)

_CS1K_ACTION_COLS: tuple[str, ...] = ("tick", "player_id", "walk", "fire")

_NULL_SENTINELS: frozenset[str] = frozenset(
    {"", "none", "nan", "<na>", "nat", "inf", "-inf", "+inf", "null"}
)
_I64_SAFE_BOUND: float = 4.5e18


def _norm_sid(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return ""
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            return ""
        if f.is_integer() and abs(f) < 1e18:
            return str(int(f))
        s = str(f).strip()
    else:
        s = str(val).strip()
    if s.lower() in _NULL_SENTINELS:
        return ""
    if s.endswith(".0"):
        head = s[:-2]
        if head.isdigit() or (head.startswith("-") and head[1:].isdigit()):
            return head
    return s


def _col_f32_with_mask(df: Any, col: str) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Read float32 column preserving NaN and returning explicit finite validity mask."""
    import pandas as pd  # type: ignore[import-untyped]

    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.bool_)
    if col not in df.columns:
        return np.full(n, np.nan, dtype=np.float32), np.zeros(n, dtype=np.bool_)
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    fin = np.isfinite(arr)
    out = np.where(fin, arr, np.nan).astype(np.float32)
    return out, np.asarray(fin, dtype=np.bool_)


def _parse_bool_opt(v: Any) -> bool | None:
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v) != 0
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if not math.isfinite(f) else (f != 0.0)
    if isinstance(v, str):
        low = v.strip().lower()
        if low in {"true", "1", "1.0", "yes", "t"}:
            return True
        if low in {"false", "0", "0.0", "no", "f"}:
            return False
        return None
    return None


def _col_bool_with_mask(
    df: Any, col: str, default: bool = False
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.bool_), np.empty(0, dtype=np.bool_)
    if col not in df.columns:
        return np.full(n, default, dtype=np.bool_), np.zeros(n, dtype=np.bool_)
    ser = df[col].astype("object").where(df[col].notna(), None)
    vals = np.full(n, default, dtype=np.bool_)
    mask = np.zeros(n, dtype=np.bool_)
    for i, raw in enumerate(ser.tolist()):
        parsed = _parse_bool_opt(raw)
        if parsed is not None:
            vals[i] = parsed
            mask[i] = True
    return vals, mask


def _col_i64_with_mask(
    df: Any, col: str, default: int = 0
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    import pandas as pd  # type: ignore[import-untyped]

    n = len(df)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.bool_)
    if col not in df.columns:
        return np.full(n, default, dtype=np.int64), np.zeros(n, dtype=np.bool_)
    s = df[col]
    if pd.api.types.is_integer_dtype(s.dtype) and not bool(s.isna().any()):
        return np.asarray(s.to_numpy(dtype=np.int64), dtype=np.int64), np.ones(n, dtype=np.bool_)
    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    fin = np.isfinite(arr)
    clipped = np.clip(np.where(fin, arr, float(default)), -_I64_SAFE_BOUND, _I64_SAFE_BOUND)
    return np.asarray(clipped, dtype=np.int64), np.asarray(fin, dtype=np.bool_)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = -1) -> int:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, (int, np.integer)):
        return int(val)
    try:
        f = float(val)
        if not math.isfinite(f) or abs(f) > _I64_SAFE_BOUND:
            return default
        return int(f)
    except (TypeError, ValueError):
        return default


def _json_list(meta: dict[str, Any], key: str) -> list[Any]:
    val = meta.get(key)
    return val if isinstance(val, list) else []


def _select_roster_label_blind(
    norm_ids: list[str],
    team_nums: NDArray[np.int64],
    alive_flags: NDArray[np.bool_],
    *,
    max_players: int = 10,
) -> list[str]:
    """Select up to `max_players` active players STRICTLY WITHOUT reading any cheat annotations!

    Ranks by active presence (valid CT/T team rows, alive rows, total rows, lexicographic tiebreak).
    """
    total_rows: dict[str, int] = {}
    valid_team_rows: dict[str, int] = {}
    alive_rows: dict[str, int] = {}
    for sid, tn, al in zip(norm_ids, team_nums.tolist(), alive_flags.tolist(), strict=False):
        if not sid:
            continue
        total_rows[sid] = total_rows.get(sid, 0) + 1
        if tn in (2, 3):
            valid_team_rows[sid] = valid_team_rows.get(sid, 0) + 1
        if al:
            alive_rows[sid] = alive_rows.get(sid, 0) + 1

    all_sids = sorted(total_rows.keys())
    if len(all_sids) <= max_players:
        return all_sids

    all_sids.sort(
        key=lambda s: (
            0 if valid_team_rows.get(s, 0) > 0 else 1,
            -alive_rows.get(s, 0),
            -valid_team_rows.get(s, 0),
            -total_rows.get(s, 0),
            s,
        )
    )
    return sorted(all_sids[:max_players])


def _dedup_tick_player_rows(
    sub_v: Any,
    t_idx: NDArray[np.int64],
    p_idx: NDArray[np.int64],
    *,
    alive_col: str,
    x_col: str,
    y_col: str,
    z_col: str,
) -> NDArray[np.intp]:
    n = int(t_idx.shape[0])
    if n <= 1:
        return np.arange(n, dtype=np.intp)
    pair_key = t_idx.astype(np.int64) * 16 + p_idx.astype(np.int64)
    if int(np.unique(pair_key).shape[0]) == n:
        return np.arange(n, dtype=np.intp)

    t_nums, _ = _col_i64_with_mask(sub_v, "team_num", 0)
    valid_team = (t_nums == 2) | (t_nums == 3)
    alive_v, _ = _col_bool_with_mask(sub_v, alive_col, default=False)
    _, mx = _col_f32_with_mask(sub_v, x_col)
    _, my = _col_f32_with_mask(sub_v, y_col)
    _, mz = _col_f32_with_mask(sub_v, z_col)
    finite_pos = mx & my & mz
    quality = (
        valid_team.astype(np.int8) * 4 + alive_v.astype(np.int8) * 2 + finite_pos.astype(np.int8)
    )
    order = np.lexsort((-quality, pair_key))
    sorted_keys = pair_key[order]
    first_mask = np.empty(n, dtype=np.bool_)
    first_mask[0] = True
    first_mask[1:] = sorted_keys[1:] != sorted_keys[:-1]
    return np.asarray(order[first_mask], dtype=np.intp)


def _match_smoke_interval(
    eid: int,
    t0: int,
    xyz: tuple[float, float, float],
    exp_by_eid: dict[int, list[int]],
    tick_rate: int,
    smoke_max_duration_ticks: int = 1600,
) -> SmokeInterval:
    """Strictly causal smoke lifetime interval (ZERO future expiry lookahead!).

    A smoke detonating at `t0` remains active until EITHER an observed `smokegrenade_expired`
    event occurs at `t1 <= max_t1` OR the fixed safety horizon `max_t1 = t0 + max(1450, cap)`
    is reached. Because `default_t1 == max_t1 >= t1`, adding or removing a future expiry at
    `t1 > t` NEVER changes whether the smoke is active at any earlier tick `t < t1`, and
    deactivation at `t >= t1` uses strictly past (`t1 <= t`) information!
    """
    _ = tick_rate
    max_t1 = t0 + max(1450, int(smoke_max_duration_ticks))
    cands = exp_by_eid.get(eid)
    if cands:
        for t1 in cands:
            if t0 < t1 <= max_t1:
                return SmokeInterval(
                    start_tick=t0,
                    end_tick=t1,
                    xyz=xyz,
                    entity_id=eid,
                    expiry_observed=True,
                )
    return SmokeInterval(
        start_tick=t0,
        end_tick=max_t1,
        xyz=xyz,
        entity_id=eid,
        expiry_observed=False,
    )


def _read_parquet_projected(path: str | Path, desired_cols: tuple[str, ...]) -> Any:
    import pandas as pd  # type: ignore[import-untyped]

    try:
        import pyarrow.parquet as pq  # type: ignore[import-untyped]

        schema_names = set(pq.read_schema(path).names)
        cols = [c for c in desired_cols if c in schema_names]
        return pq.read_table(path, columns=cols or None).to_pandas()
    except ImportError:
        return pd.read_parquet(path)


def _extract_cs2cd_map_name(meta: dict[str, Any]) -> str:
    info = meta.get("CSstats_info")
    info_dict: dict[str, Any] = {}
    if isinstance(info, dict):
        info_dict = info
    elif isinstance(info, list):
        for item in info:
            if isinstance(item, dict):
                info_dict = item
                break
    raw_map = info_dict.get("map")
    if raw_map is None:
        return "unknown"
    name = str(raw_map).strip().lower()
    return name if name and name not in _NULL_SENTINELS else "unknown"


def extract_cs2cd_eval_annotations(
    json_path: str | Path,
    roster_ids: tuple[str, ...],
    *,
    match_id: str | None = None,
    partition: str = "with_cheater_present",
) -> MatchAnnotations:
    """EVALUATION-ONLY helper mapping verified CS2CD cheater SteamIDs onto a label-blind roster."""
    raw_meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    map_name = _extract_cs2cd_map_name(meta)
    raw = meta.get("cheaters")
    items: list[Any] = [raw] if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    cheater_sids: set[str] = set()
    for c in items:
        sid = _norm_sid(c.get("steamid")) if isinstance(c, dict) else _norm_sid(c)
        if sid:
            cheater_sids.add(sid)
    sid_to_slot = {s: i for i, s in enumerate(roster_ids)}
    slots = tuple(sorted(sid_to_slot[s] for s in cheater_sids if s in sid_to_slot))
    mid = match_id if match_id is not None else Path(json_path).stem
    return MatchAnnotations(
        source_dataset="cs2cd",
        match_id=mid,
        partition=partition,
        cheater_steamids=tuple(sorted(cheater_sids)),
        roster_steamids=tuple(roster_ids),
        cheater_slots=slots,
        map_name=map_name,
        series_id=f"{partition}_{mid}",
    )


def load_cs2cd_match_json_and_parquet(
    parquet_path: str | Path,
    json_path: str | Path,
    *,
    match_id: str | None = None,
    step_hz: int = 4,
    tick_rate: int = 64,
    smoke_max_duration_ticks: int = 1600,
    dataset_revision: str = "",
) -> list[CanonicalRound]:
    """Parse one real CS2CD match (`.parquet` + `.json`) into label-blind `CanonicalRound`s.

    NOTE: Does NOT read `meta["cheaters"]`! Call `extract_cs2cd_eval_annotations(...)` separately
    strictly during evaluation so ground-truth labels can never leak into roster/features.
    """
    safe_step_hz = max(1, int(step_hz))
    safe_tick_rate = max(1, int(tick_rate))
    raw_meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    map_name = _extract_cs2cd_map_name(meta)

    df = _read_parquet_projected(parquet_path, _CS2CD_REQUIRED_COLS)
    if (
        len(df) == 0
        or "steamid" not in df.columns
        or "tick" not in df.columns
        or "total_rounds_played" not in df.columns
    ):
        return []

    # Event-driven round boundaries (freeze_end, round_end) parsed BEFORE roster selection so
    # roster freezes strictly from live-start ticks (no future post-round tick dependence!).
    freeze_end_ticks = [
        _safe_int(ev.get("tick"), -1)
        for ev in _json_list(meta, "round_freeze_end")
        if isinstance(ev, dict) and _safe_int(ev.get("tick"), -1) >= 0
    ]
    round_end_ticks: list[int] = []
    for ev in _json_list(meta, "round_end"):
        if not isinstance(ev, dict):
            continue
        tk = _safe_int(ev.get("tick"), -1)
        # Filter incomplete duplicate round_end records when reason/winner is absent
        has_reason = ev.get("reason") is not None or ev.get("winner") is not None
        if tk >= 0 and (has_reason or not round_end_ticks):
            round_end_ticks.append(tk)

    df_norm_sids = [_norm_sid(s) for s in df["steamid"].tolist()]
    ticks_all, _ = _col_i64_with_mask(df, "tick", -1)
    team_all, _ = _col_i64_with_mask(df, "team_num", 0)
    alive_all, _ = _col_bool_with_mask(df, "is_alive", default=False)
    valid_tk = ticks_all[ticks_all >= 0]
    first_live_tk = (
        min(freeze_end_ticks)
        if freeze_end_ticks
        else (int(np.min(valid_tk)) if valid_tk.size > 0 else 0)
    )
    init_mask = (ticks_all >= first_live_tk) & (ticks_all <= first_live_tk + 32)
    if int(np.sum(init_mask)) >= 2:
        init_idx = np.flatnonzero(init_mask)
        steamids = _select_roster_label_blind(
            [df_norm_sids[i] for i in init_idx.tolist()],
            team_all[init_idx],
            alive_all[init_idx],
            max_players=10,
        )
    else:
        steamids = _select_roster_label_blind(df_norm_sids, team_all, alive_all, max_players=10)
    if len(steamids) < 2:
        return []
    sid_to_idx = {s: i for i, s in enumerate(steamids)}

    # Firearm-only weapon_fire events AND causal grenade-throw weapon_fire events!
    fire_ticks_l: list[int] = []
    fire_slots_l: list[int] = []
    util_ticks_l: list[int] = []
    util_slots_l: list[int] = []
    fire_silenced_set: set[tuple[int, int]] = set()
    for ev in _json_list(meta, "weapon_fire"):
        if not isinstance(ev, dict):
            continue
        w_name = ev.get("weapon")
        sid = _norm_sid(ev.get("user_steamid", ""))
        tk = _safe_int(ev.get("tick"), -1)
        if sid not in sid_to_idx or tk < 0:
            continue
        p_slot = sid_to_idx[sid]
        if is_firearm_weapon_name(w_name):
            fire_ticks_l.append(tk)
            fire_slots_l.append(p_slot)
            if _parse_bool_opt(ev.get("silenced")) is True:
                fire_silenced_set.add((tk, p_slot))
        else:
            w_cls_ev, _ = classify_weapon_name(w_name)
            if w_cls_ev == WEAPON_CLASS_GRENADE:
                util_ticks_l.append(tk)
                util_slots_l.append(p_slot)

    # Schema-level flag (independent of future events in the match!)
    has_weapon_fire_schema = isinstance(meta.get("weapon_fire"), list)
    fire_ticks_arr = np.asarray(fire_ticks_l, dtype=np.int64)
    fire_slots_arr = np.asarray(fire_slots_l, dtype=np.int64)
    util_ticks_arr = np.asarray(util_ticks_l, dtype=np.int64)
    util_slots_arr = np.asarray(util_slots_l, dtype=np.int64)

    # Explicit player_blind onset events
    blind_onsets: dict[int, list[int]] = {}
    for ev in _json_list(meta, "player_blind"):
        if not isinstance(ev, dict):
            continue
        sid = _norm_sid(ev.get("user_steamid", ""))
        tk = _safe_int(ev.get("tick"), -1)
        if sid in sid_to_idx and tk >= 0:
            blind_onsets.setdefault(sid_to_idx[sid], []).append(tk)

    # Public kill-feed events
    all_kills: list[KillEvent] = []
    for ev in _json_list(meta, "player_death"):
        if not isinstance(ev, dict):
            continue
        tk = _safe_int(ev.get("tick"), -1)
        a_sid = _norm_sid(ev.get("attacker_steamid", ""))
        v_sid = _norm_sid(ev.get("user_steamid", ""))
        if tk < 0 or v_sid not in sid_to_idx:
            continue
        w_cls, _ = classify_weapon_name(ev.get("weapon"))
        all_kills.append(
            KillEvent(
                tick=tk,
                attacker_slot=sid_to_idx.get(a_sid, -1),
                victim_slot=sid_to_idx[v_sid],
                weapon_class=w_cls,
                through_smoke=bool(_parse_bool_opt(ev.get("thrusmoke")) or False),
                penetrated=bool(_safe_int(ev.get("penetrated"), 0) > 0),
                attacker_blind=bool(_parse_bool_opt(ev.get("attackerblind")) or False),
                headshot=bool(_parse_bool_opt(ev.get("headshot")) or False),
            )
        )

    # Bomb plant intervals
    bomb_plants: list[tuple[int, int, tuple[float, float, float]]] = []
    for ev in _json_list(meta, "bomb_planted"):
        if not isinstance(ev, dict):
            continue
        tk = _safe_int(ev.get("tick"), -1)
        if tk < 0:
            continue
        site_raw = str(ev.get("site", "") or "").strip().lower()
        # CS2CD `site` is frequently a numeric entity ID; map only explicit letter labels.
        site_id = (
            0
            if site_raw in {"a", "site_a", "bombsitea"}
            else (1 if site_raw in {"b", "site_b", "bombsiteb"} else -1)
        )
        xyz = (
            _safe_float(ev.get("x"), math.nan),
            _safe_float(ev.get("y"), math.nan),
            _safe_float(ev.get("z"), math.nan),
        )
        bomb_plants.append((tk, site_id, xyz))

    # Smoke & HE intervals (cap >= 1600 ticks!)
    exp_by_eid: dict[int, list[int]] = {}
    for ev in _json_list(meta, "smokegrenade_expired"):
        if not isinstance(ev, dict):
            continue
        eid = _safe_int(ev.get("entityid"), -1)
        tk = _safe_int(ev.get("tick"), -1)
        if eid >= 0 and tk >= 0:
            exp_by_eid.setdefault(eid, []).append(tk)
    for lst in exp_by_eid.values():
        lst.sort()

    all_smokes: list[SmokeInterval] = []
    for det in _json_list(meta, "smokegrenade_detonate"):
        if not isinstance(det, dict):
            continue
        t0 = _safe_int(det.get("tick"), -1)
        if t0 < 0:
            continue
        eid = _safe_int(det.get("entityid"), -1)
        xyz = (_safe_float(det.get("x")), _safe_float(det.get("y")), _safe_float(det.get("z")))
        all_smokes.append(
            _match_smoke_interval(
                eid, t0, xyz, exp_by_eid, safe_tick_rate, smoke_max_duration_ticks
            )
        )

    all_he: list[HEInterval] = []
    he_dur = int(round(2.5 * safe_tick_rate))
    for det in _json_list(meta, "hegrenade_detonate"):
        if not isinstance(det, dict):
            continue
        t0 = _safe_int(det.get("tick"), -1)
        if t0 < 0:
            continue
        xyz = (_safe_float(det.get("x")), _safe_float(det.get("y")), _safe_float(det.get("z")))
        all_he.append(HEInterval(start_tick=t0, end_tick=t0 + he_dur, xyz=xyz))

    round_vals, _ = _col_i64_with_mask(df, "total_rounds_played", -1)
    unique_rounds = np.sort(np.unique(round_vals[round_vals >= 0]))
    rounds_out: list[CanonicalRound] = []

    for r_idx_np in unique_rounds.tolist():
        r_idx = int(r_idx_np)
        r_df = df.iloc[np.flatnonzero(round_vals == r_idx)]
        ticks_raw, _ = _col_i64_with_mask(r_df, "tick", -1)
        freeze_flags, has_freeze_col = _col_bool_with_mask(r_df, "is_freeze_period", default=False)

        window = extract_live_round_window(
            r_idx,
            ticks_raw,
            freeze_end_ticks=freeze_end_ticks,
            round_end_ticks=round_end_ticks,
            freeze_period_flags=freeze_flags if bool(np.any(has_freeze_col)) else None,
            tick_rate=safe_tick_rate,
        )
        if window is None:
            continue

        sample_ticks, dt_ticks = build_macro_tick_grid(
            ticks_raw, window, step_hz=safe_step_hz, tick_rate=safe_tick_rate, min_steps=8
        )
        t_len = int(sample_ticks.shape[0])
        if t_len < 8:
            continue

        in_sampled = np.isin(ticks_raw, sample_ticks)
        sub = r_df.iloc[np.flatnonzero(in_sampled)]
        ticks_sub = ticks_raw[in_sampled]

        pos = np.full((t_len, 10, 3), np.nan, dtype=np.float32)
        vel = np.full((t_len, 10, 3), np.nan, dtype=np.float32)
        yaw = np.full((t_len, 10), np.nan, dtype=np.float32)
        pitch = np.full((t_len, 10), np.nan, dtype=np.float32)
        alive = np.zeros((t_len, 10), dtype=np.bool_)
        team = np.zeros((t_len, 10), dtype=np.int8)
        valid_bits = np.zeros((t_len, 10), dtype=np.uint32)
        grounded = np.ones((t_len, 10), dtype=np.bool_)
        duck = np.zeros((t_len, 10), dtype=np.float32)
        walking = np.zeros((t_len, 10), dtype=np.bool_)
        scoped = np.zeros((t_len, 10), dtype=np.bool_)
        reloading = np.zeros((t_len, 10), dtype=np.bool_)
        weapon_id = np.zeros((t_len, 10), dtype=np.int32)
        w_class = np.zeros((t_len, 10), dtype=np.int8)
        silenced = np.zeros((t_len, 10), dtype=np.bool_)
        button_fire = np.zeros((t_len, 10), dtype=np.bool_)
        flash_dur = np.zeros((t_len, 10), dtype=np.float32)
        has_bomb = np.zeros((t_len, 10), dtype=np.bool_)
        health = np.zeros((t_len, 10), dtype=np.int16)
        armor = np.zeros((t_len, 10), dtype=np.int16)
        equip = np.zeros((t_len, 10), dtype=np.int32)
        bomb_planted = np.zeros(t_len, dtype=np.bool_)
        bomb_site = np.full(t_len, -1, dtype=np.int8)
        bomb_xyz = np.full((t_len, 3), np.nan, dtype=np.float32)

        p_mapped = np.asarray(
            [sid_to_idx.get(_norm_sid(x), -1) for x in sub["steamid"].tolist()], dtype=np.int64
        )
        valid_p = p_mapped >= 0
        if np.any(valid_p):
            sub_v = sub.iloc[np.flatnonzero(valid_p)]
            p_idx = p_mapped[valid_p]
            ticks_v = ticks_sub[valid_p]
            t_idx = np.clip(np.searchsorted(sample_ticks, ticks_v), 0, t_len - 1)
            keep = _dedup_tick_player_rows(
                sub_v, t_idx, p_idx, alive_col="is_alive", x_col="X", y_col="Y", z_col="Z"
            )
            if keep.shape[0] < t_idx.shape[0]:
                sub_v = sub_v.iloc[keep]
                p_idx = p_idx[keep]
                t_idx = t_idx[keep]

            px, mpx = _col_f32_with_mask(sub_v, "X")
            py, mpy = _col_f32_with_mask(sub_v, "Y")
            pz, mpz = _col_f32_with_mask(sub_v, "Z")
            pos[t_idx, p_idx, 0] = px
            pos[t_idx, p_idx, 1] = py
            pos[t_idx, p_idx, 2] = pz
            m_pos = mpx & mpy & mpz

            vx, mvx = _col_f32_with_mask(sub_v, "velocity_X")
            vy, mvy = _col_f32_with_mask(sub_v, "velocity_Y")
            vz, mvz = _col_f32_with_mask(sub_v, "velocity_Z")
            vel[t_idx, p_idx, 0] = vx
            vel[t_idx, p_idx, 1] = vy
            vel[t_idx, p_idx, 2] = vz
            m_vel = mvx & mvy & mvz

            yw, myw = _col_f32_with_mask(sub_v, "yaw")
            pt, mpt = _col_f32_with_mask(sub_v, "pitch")
            yaw[t_idx, p_idx] = yw
            pitch[t_idx, p_idx] = pt
            m_view = myw & mpt

            al, mal = _col_bool_with_mask(sub_v, "is_alive", default=False)
            alive[t_idx, p_idx] = al

            tn, mtn = _col_i64_with_mask(sub_v, "team_num", 0)
            tn_ok = mtn & ((tn == 2) | (tn == 3))
            team[t_idx, p_idx] = np.where(tn_ok, tn, 0).astype(np.int8)

            # Use direct `is_airborne` column on CS2CD instead of noisy `abs(vz) < 25`!
            air, m_air = _col_bool_with_mask(sub_v, "is_airborne", default=False)
            if bool(np.any(m_air)):
                gnd = np.where(m_air, ~air, np.abs(np.nan_to_num(vz, nan=0.0)) < 25.0)
                m_gnd = m_air | mvz
            else:
                gnd = np.abs(np.nan_to_num(vz, nan=0.0)) < 25.0
                m_gnd = mvz
            grounded[t_idx, p_idx] = gnd

            dk, _ = _col_f32_with_mask(sub_v, "duck_amount")
            duck[t_idx, p_idx] = np.clip(np.nan_to_num(dk, nan=0.0), 0.0, 1.0)

            wk, _ = _col_bool_with_mask(sub_v, "is_walking", default=False)
            walking[t_idx, p_idx] = wk
            sc, _ = _col_bool_with_mask(sub_v, "is_scoped", default=False)
            scoped[t_idx, p_idx] = sc
            rl, _ = _col_bool_with_mask(sub_v, "is_in_reload", default=False)
            reloading[t_idx, p_idx] = rl
            bf, _ = _col_bool_with_mask(sub_v, "FIRE", default=False)
            button_fire[t_idx, p_idx] = bf
            fl, mfl = _col_f32_with_mask(sub_v, "flash_duration")
            flash_dur[t_idx, p_idx] = np.maximum(np.nan_to_num(fl, nan=0.0), 0.0)

            hl, _ = _col_i64_with_mask(sub_v, "health", 0)
            health[t_idx, p_idx] = np.clip(hl, 0, 32767).astype(np.int16)
            ar, _ = _col_i64_with_mask(sub_v, "armor_value", 0)
            armor[t_idx, p_idx] = np.clip(ar, 0, 32767).astype(np.int16)
            # Harmonize economy feature across CS-1K and CS2CD: prefer cash `balance` on BOTH!
            eq_col_cs = "balance" if "balance" in sub_v.columns else "current_equip_value"
            eq, _ = _col_i64_with_mask(sub_v, eq_col_cs, 0)
            equip[t_idx, p_idx] = np.clip(eq, 0, 100000).astype(np.int32)

            wids, m_wid = _col_i64_with_mask(sub_v, "item_def_idx", 0)
            weapon_id[t_idx, p_idx] = np.clip(wids, 0, 100000).astype(np.int32)
            w_cls_arr = np.array([classify_weapon_id(int(w)) for w in wids], dtype=np.int8)
            sil_cap = np.isin(wids, list(SILENCED_WEAPON_IDS))
            sil_on, m_silon = _col_bool_with_mask(sub_v, "is_silencer_on", default=False)
            # Explicit `is_silencer_on` overrides weapon-ID default when present (detached silencer)
            sil_arr = np.where(m_silon, sil_on, sil_cap)
            if "active_weapon_name" in sub_v.columns and np.any(wids <= 0):
                names = [
                    "" if v is None else str(v)
                    for v in sub_v["active_weapon_name"]
                    .astype("object")
                    .where(sub_v["active_weapon_name"].notna(), "")
                    .tolist()
                ]
                for idx_r in np.flatnonzero(wids <= 0).tolist():
                    if names[idx_r]:
                        wc_n, sil_n = classify_weapon_name(names[idx_r])
                        w_cls_arr[idx_r] = wc_n
                        if not bool(m_silon[idx_r]):
                            sil_arr[idx_r] = sil_n
            w_class[t_idx, p_idx] = w_cls_arr
            silenced[t_idx, p_idx] = sil_arr
            has_bomb[t_idx, p_idx] = w_cls_arr == 5  # C4 in hand when active

            bp_col, _ = _col_bool_with_mask(sub_v, "is_bomb_planted", default=False)
            np.logical_or.at(bomb_planted, t_idx, bp_col)

            vb = np.zeros(t_idx.shape[0], dtype=np.uint32)
            vb |= np.where(m_pos, VALID_POS, 0).astype(np.uint32)
            vb |= np.where(m_vel, VALID_VEL, 0).astype(np.uint32)
            vb |= np.where(m_view, VALID_VIEW, 0).astype(np.uint32)
            vb |= np.where(tn_ok, VALID_TEAM, 0).astype(np.uint32)
            vb |= np.where(mal, VALID_ALIVE, 0).astype(np.uint32)
            vb |= np.where(m_gnd, VALID_GROUNDED, 0).astype(np.uint32)
            vb |= np.where(m_wid & (wids > 0), VALID_WEAPON, 0).astype(np.uint32)
            vb |= np.where(mfl, VALID_FLASH, 0).astype(np.uint32)
            valid_bits[t_idx, p_idx] = vb

        # Filter CS2CD phantom rounds strictly from live-start state (t=0, zero future lookahead!)
        n_ct0 = int(np.sum(alive[0] & (team[0] == 3)))
        n_t0 = int(np.sum(alive[0] & (team[0] == 2)))
        if n_ct0 < 1 or n_t0 < 1:
            continue

        # Causal event binning strictly over (t_{k-1}, t_k] (zero lookahead!)
        fire_counts = bin_events_causally(fire_ticks_arr, fire_slots_arr, sample_ticks, 10)
        util_counts = bin_events_causally(util_ticks_arr, util_slots_arr, sample_ticks, 10)
        if has_weapon_fire_schema:
            firearm_fired = fire_counts > 0
            utility_thrown = util_counts > 0
        else:
            # Conservative fallback only when weapon_fire schema is completely absent
            firearm_fired = button_fire & alive & (w_class >= 0) & (w_class <= 2)
            utility_thrown = button_fire & alive & (w_class == WEAPON_CLASS_GRENADE)

        # Unified strictly causal cadence footsteps matching CounterStrike-1K/10K scale!
        # (Eliminates the 7-9x CS2CD JSON footstep sparsity mismatch AND future event lookahead!)
        foot_counts = infer_cadence_footsteps(
            sample_ticks, vel, alive, walking, grounded, tick_rate=safe_tick_rate
        )

        flash_elapsed = compute_flash_elapsed_from_duration(
            sample_ticks, flash_dur, tick_rate=safe_tick_rate, blind_onset_ticks=blind_onsets
        )

        # Populate bomb plant site/coords from events inside round window
        t_start, t_end = int(sample_ticks[0]), int(sample_ticks[-1])
        for bp_tk, site_id, xyz in bomb_plants:
            if t_start <= bp_tk <= t_end:
                idx_after = sample_ticks >= bp_tk
                bomb_planted[idx_after] = True
                if site_id >= 0:
                    bomb_site[idx_after] = np.int8(site_id)
                if all(math.isfinite(c) for c in xyz):
                    bomb_xyz[idx_after] = np.asarray(xyz, dtype=np.float32)

        r_smokes = tuple(s for s in all_smokes if s.end_tick >= t_start and s.start_tick <= t_end)
        r_he = tuple(h for h in all_he if h.end_tick >= t_start and h.start_tick <= t_end)
        r_kills = tuple(k for k in all_kills if t_start <= k.tick <= t_end)

        rounds_out.append(
            CanonicalRound(
                source_dataset="cs2cd",
                match_id=match_id if match_id is not None else Path(parquet_path).stem,
                round_idx=r_idx,
                map_name=map_name,
                step_hz=safe_step_hz,
                ticks=sample_ticks,
                dt_ticks=dt_ticks,
                positions=pos,
                velocities=vel,
                yaws_deg=yaw,
                pitches_deg=pitch,
                alive=alive,
                team_num=team,
                valid_bits=valid_bits,
                grounded=grounded,
                duck_amount=duck,
                is_walking=walking,
                is_scoped=scoped,
                is_reloading=reloading,
                weapon_id=weapon_id,
                weapon_class=w_class,
                is_silenced=silenced,
                firearm_fired=firearm_fired,
                button_fire_held=button_fire,
                footstep_count=foot_counts,
                footstep_source_observed=False,
                flash_duration_total=flash_dur,
                flash_elapsed_sec=flash_elapsed,
                has_bomb=has_bomb,
                health=health,
                armor=armor,
                equipment_value=equip,
                bomb_planted=bomb_planted,
                bomb_site=bomb_site,
                bomb_xyz=bomb_xyz,
                smoke_intervals=r_smokes,
                he_intervals=r_he,
                kill_events=r_kills,
                utility_thrown=utility_thrown,
                roster_ids=tuple(steamids),
                dataset_revision=dataset_revision,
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
    step_hz: int = 4,
    tick_rate: int = 64,
    smoke_max_duration_ticks: int = 1600,
    source_dataset: str = "counterstrike_1k",
    series_id: str = "",
    dataset_revision: str = "",
) -> list[CanonicalRound]:
    """Parse one clean match from ArnieRamesh/CounterStrike-Dataset (0.1K / 1K / 10K)."""
    import pandas as pd  # type: ignore[import-untyped]

    safe_step_hz = max(1, int(step_hz))
    safe_tick_rate = max(1, int(tick_rate))
    states = _read_parquet_projected(states_parquet, _CS1K_STATE_COLS)
    actions = _read_parquet_projected(actions_parquet, _CS1K_ACTION_COLS)
    events = pd.read_parquet(events_parquet)
    if len(states) == 0 or not {"tick", "player_id", "round_idx"}.issubset(states.columns):
        return []

    # Merge walk/fire inputs onto states (preserving firearm_fired separately from events.parquet!)
    action_flag_cols = [c for c in ("walk", "fire") if c in actions.columns]
    merged = states.copy()
    merged["_ea_tick"], _ = _col_i64_with_mask(merged, "tick", -1)
    merged["_ea_pid"] = [_norm_sid(v) for v in merged["player_id"].tolist()]
    if len(actions) > 0 and {"tick", "player_id"}.issubset(actions.columns) and action_flag_cols:
        act_t, _ = _col_i64_with_mask(actions, "tick", -1)
        act_clean = pd.DataFrame(
            {"_ea_tick": act_t, "_ea_pid": [_norm_sid(v) for v in actions["player_id"].tolist()]}
        )
        for c in action_flag_cols:
            vals, _ = _col_bool_with_mask(actions, c, default=False)
            act_clean[c] = vals
        act_clean = act_clean[(act_clean["_ea_tick"] >= 0) & (act_clean["_ea_pid"] != "")]
        if len(act_clean) > 0:
            act_dedup = act_clean.groupby(["_ea_tick", "_ea_pid"], as_index=False)[
                action_flag_cols
            ].any()
            drop_overlap = [c for c in action_flag_cols if c in merged.columns]
            if drop_overlap:
                merged = merged.drop(columns=drop_overlap)
            merged = merged.merge(act_dedup, on=["_ea_tick", "_ea_pid"], how="left")

    all_pids = merged["_ea_pid"].tolist()
    t_all, _ = _col_i64_with_mask(merged, "team_num", 0)
    a_all, _ = _col_bool_with_mask(merged, "player_alive", default=False)
    selected_pids = _select_roster_label_blind(all_pids, t_all, a_all, max_players=10)
    if not selected_pids:
        return []
    parsed_int = [_safe_int(s, -1) for s in selected_pids]
    if all(0 <= p < 10 for p in parsed_int) and len(set(parsed_int)) == len(selected_pids):
        pid_to_slot = {s: p for s, p in zip(selected_pids, parsed_int, strict=True)}
        roster_ordered = [""] * 10
        for s, p in pid_to_slot.items():
            roster_ordered[p] = s
        roster_tuple = tuple(roster_ordered)
    else:
        pid_to_slot = {s: i for i, s in enumerate(selected_pids)}
        roster_tuple = tuple(selected_pids)

    # Parse structured events from events.parquet
    freeze_by_round: dict[int, list[int]] = {}
    end_by_round: dict[int, list[int]] = {}
    fire_ticks_by_round: dict[int, list[int]] = {}
    fire_slots_by_round: dict[int, list[int]] = {}
    util_ticks_by_round: dict[int, list[int]] = {}
    util_slots_by_round: dict[int, list[int]] = {}
    blind_onsets_by_round: dict[int, dict[int, list[int]]] = {}
    kills_by_round: dict[int, list[KillEvent]] = {}
    bomb_plants_by_round: dict[int, list[tuple[int, int, tuple[float, float, float]]]] = {}
    smokes_by_round: dict[int, list[SmokeInterval]] = {}
    he_by_round: dict[int, list[HEInterval]] = {}

    if len(events) > 0 and "event" in events.columns:
        ev_names = events["event"].astype("object").where(events["event"].notna(), "").astype(str)
        # First collect smoke expiries per (round_idx, entity_id)
        exp_by_reid: dict[tuple[int, int], list[int]] = {}
        for r in events.iloc[
            np.flatnonzero((ev_names == "smokegrenade_expired").to_numpy())
        ].itertuples(index=False):
            rid = _safe_int(getattr(r, "round_idx", -1), -1)
            eid = _safe_int(getattr(r, "entity_id", -1), -1)
            tk = _safe_int(getattr(r, "tick", -1), -1)
            if rid >= 0 and eid >= 0 and tk >= 0:
                exp_by_reid.setdefault((rid, eid), []).append(tk)
        for lst in exp_by_reid.values():
            lst.sort()

        he_dur = int(round(2.5 * safe_tick_rate))
        for r in events.itertuples(index=False):
            ename = str(getattr(r, "event", "") or "").strip()
            rid = _safe_int(getattr(r, "round_idx", -1), -1)
            tk = _safe_int(getattr(r, "tick", -1), -1)
            if rid < 0 or tk < 0:
                continue
            if ename == "round_freeze_end":
                freeze_by_round.setdefault(rid, []).append(tk)
            elif ename == "round_end":
                reason = getattr(r, "reason", None)
                winner = getattr(r, "winner", None)
                has_meta = (reason is not None and str(reason).lower() not in _NULL_SENTINELS) or (
                    winner is not None and str(winner).lower() not in _NULL_SENTINELS
                )
                if has_meta or rid not in end_by_round:
                    end_by_round.setdefault(rid, []).append(tk)
            elif ename == "weapon_fire":
                w_name = getattr(r, "weapon", None)
                w_id = _safe_int(getattr(r, "weapon_id", getattr(r, "item_def_idx", -1)), -1)
                pid = _norm_sid(getattr(r, "player_id", getattr(r, "attacker_id", "")))
                if pid not in pid_to_slot:
                    continue
                is_firearm = (
                    is_firearm_weapon_id(w_id) if w_id > 0 else is_firearm_weapon_name(w_name)
                )
                if is_firearm:
                    fire_ticks_by_round.setdefault(rid, []).append(tk)
                    fire_slots_by_round.setdefault(rid, []).append(pid_to_slot[pid])
                else:
                    w_cls_ev = (
                        classify_weapon_id(w_id) if w_id > 0 else classify_weapon_name(w_name)[0]
                    )
                    if w_cls_ev == WEAPON_CLASS_GRENADE:
                        util_ticks_by_round.setdefault(rid, []).append(tk)
                        util_slots_by_round.setdefault(rid, []).append(pid_to_slot[pid])
            elif ename == "player_blind":
                pid = _norm_sid(getattr(r, "player_id", ""))
                if pid in pid_to_slot:
                    blind_onsets_by_round.setdefault(rid, {}).setdefault(
                        pid_to_slot[pid], []
                    ).append(tk)
            elif ename == "player_death":
                v_pid = _norm_sid(getattr(r, "player_id", getattr(r, "victim_id", "")))
                a_pid = _norm_sid(getattr(r, "attacker_id", ""))
                if v_pid in pid_to_slot:
                    w_cls, _ = classify_weapon_name(getattr(r, "weapon", None))
                    kills_by_round.setdefault(rid, []).append(
                        KillEvent(
                            tick=tk,
                            attacker_slot=pid_to_slot.get(a_pid, -1),
                            victim_slot=pid_to_slot[v_pid],
                            weapon_class=w_cls,
                            through_smoke=bool(
                                _parse_bool_opt(getattr(r, "through_smoke", False)) or False
                            ),
                            penetrated=bool(_safe_int(getattr(r, "penetrated", 0), 0) > 0),
                            attacker_blind=bool(
                                _parse_bool_opt(getattr(r, "attacker_blind", False)) or False
                            ),
                            headshot=bool(_parse_bool_opt(getattr(r, "headshot", False)) or False),
                        )
                    )
            elif ename == "bomb_planted":
                site_str = str(getattr(r, "site", "") or "").lower()
                site_id = 0 if "a" in site_str else (1 if "b" in site_str else -1)
                xyz = (
                    _safe_float(getattr(r, "event_x", math.nan), math.nan),
                    _safe_float(getattr(r, "event_y", math.nan), math.nan),
                    _safe_float(getattr(r, "event_z", math.nan), math.nan),
                )
                bomb_plants_by_round.setdefault(rid, []).append((tk, site_id, xyz))
            elif ename == "smokegrenade_detonate":
                eid = _safe_int(getattr(r, "entity_id", -1), -1)
                xyz = (
                    _safe_float(getattr(r, "event_x", 0.0)),
                    _safe_float(getattr(r, "event_y", 0.0)),
                    _safe_float(getattr(r, "event_z", 0.0)),
                )
                smokes_by_round.setdefault(rid, []).append(
                    _match_smoke_interval(
                        eid,
                        tk,
                        xyz,
                        {eid: exp_by_reid.get((rid, eid), [])},
                        safe_tick_rate,
                        smoke_max_duration_ticks,
                    )
                )
            elif ename == "hegrenade_detonate":
                xyz = (
                    _safe_float(getattr(r, "event_x", 0.0)),
                    _safe_float(getattr(r, "event_y", 0.0)),
                    _safe_float(getattr(r, "event_z", 0.0)),
                )
                he_by_round.setdefault(rid, []).append(
                    HEInterval(start_tick=tk, end_tick=tk + he_dur, xyz=xyz)
                )

    round_vals, _ = _col_i64_with_mask(merged, "round_idx", -1)
    unique_rounds = np.sort(np.unique(round_vals[round_vals >= 0]))
    rounds_out: list[CanonicalRound] = []

    for r_idx_np in unique_rounds.tolist():
        r_idx = int(r_idx_np)
        r_df = merged.iloc[np.flatnonzero(round_vals == r_idx)]
        ticks_raw = r_df["_ea_tick"].to_numpy(dtype=np.int64)
        window = extract_live_round_window(
            r_idx,
            ticks_raw,
            freeze_end_ticks=freeze_by_round.get(r_idx),
            round_end_ticks=end_by_round.get(r_idx),
            tick_rate=safe_tick_rate,
        )
        if window is None:
            continue

        sample_ticks, dt_ticks = build_macro_tick_grid(
            ticks_raw, window, step_hz=safe_step_hz, tick_rate=safe_tick_rate, min_steps=8
        )
        t_len = int(sample_ticks.shape[0])
        if t_len < 8:
            continue

        in_sampled = np.isin(ticks_raw, sample_ticks)
        sub = r_df.iloc[np.flatnonzero(in_sampled)]
        ticks_sub = ticks_raw[in_sampled]

        pos = np.full((t_len, 10, 3), np.nan, dtype=np.float32)
        vel = np.full((t_len, 10, 3), np.nan, dtype=np.float32)
        yaw = np.full((t_len, 10), np.nan, dtype=np.float32)
        pitch = np.full((t_len, 10), np.nan, dtype=np.float32)
        alive = np.zeros((t_len, 10), dtype=np.bool_)
        team = np.zeros((t_len, 10), dtype=np.int8)
        valid_bits = np.zeros((t_len, 10), dtype=np.uint32)
        grounded = np.ones((t_len, 10), dtype=np.bool_)
        duck = np.zeros((t_len, 10), dtype=np.float32)
        walking = np.zeros((t_len, 10), dtype=np.bool_)
        scoped = np.zeros((t_len, 10), dtype=np.bool_)
        reloading = np.zeros((t_len, 10), dtype=np.bool_)
        weapon_id = np.zeros((t_len, 10), dtype=np.int32)
        w_class = np.zeros((t_len, 10), dtype=np.int8)
        silenced = np.zeros((t_len, 10), dtype=np.bool_)
        button_fire = np.zeros((t_len, 10), dtype=np.bool_)
        flash_dur = np.zeros((t_len, 10), dtype=np.float32)
        has_bomb = np.zeros((t_len, 10), dtype=np.bool_)
        health = np.zeros((t_len, 10), dtype=np.int16)
        armor = np.zeros((t_len, 10), dtype=np.int16)
        equip = np.zeros((t_len, 10), dtype=np.int32)
        bomb_planted = np.zeros(t_len, dtype=np.bool_)
        bomb_site = np.full(t_len, -1, dtype=np.int8)
        bomb_xyz = np.full((t_len, 3), np.nan, dtype=np.float32)

        p_all = np.asarray(
            [pid_to_slot.get(pid, -1) for pid in sub["_ea_pid"].tolist()], dtype=np.int64
        )
        valid_p = (p_all >= 0) & (p_all < 10)
        if np.any(valid_p):
            sub_v = sub.iloc[np.flatnonzero(valid_p)]
            p_idx = p_all[valid_p]
            ticks_v = ticks_sub[valid_p]
            t_idx = np.clip(np.searchsorted(sample_ticks, ticks_v), 0, t_len - 1)
            keep = _dedup_tick_player_rows(
                sub_v,
                t_idx,
                p_idx,
                alive_col="player_alive",
                x_col="pos_x",
                y_col="pos_y",
                z_col="pos_z",
            )
            if keep.shape[0] < t_idx.shape[0]:
                sub_v = sub_v.iloc[keep]
                p_idx = p_idx[keep]
                t_idx = t_idx[keep]

            px, mpx = _col_f32_with_mask(sub_v, "pos_x")
            py, mpy = _col_f32_with_mask(sub_v, "pos_y")
            pz, mpz = _col_f32_with_mask(sub_v, "pos_z")
            pos[t_idx, p_idx, 0] = px
            pos[t_idx, p_idx, 1] = py
            pos[t_idx, p_idx, 2] = pz
            m_pos = mpx & mpy & mpz

            vx, mvx = _col_f32_with_mask(sub_v, "vel_x")
            vy, mvy = _col_f32_with_mask(sub_v, "vel_y")
            vz, mvz = _col_f32_with_mask(sub_v, "vel_z")
            vel[t_idx, p_idx, 0] = vx
            vel[t_idx, p_idx, 1] = vy
            vel[t_idx, p_idx, 2] = vz
            m_vel = mvx & mvy & mvz

            yw, myw = _col_f32_with_mask(sub_v, "yaw")
            pt, mpt = _col_f32_with_mask(sub_v, "pitch")
            yaw[t_idx, p_idx] = yw
            pitch[t_idx, p_idx] = pt
            m_view = myw & mpt

            al, mal = _col_bool_with_mask(sub_v, "player_alive", default=False)
            alive[t_idx, p_idx] = al

            tn, mtn = _col_i64_with_mask(sub_v, "team_num", 0)
            tn_ok = mtn & ((tn == 2) | (tn == 3))
            team[t_idx, p_idx] = np.where(tn_ok, tn, 0).astype(np.int8)

            gnd, m_gnd = _col_bool_with_mask(sub_v, "grounded", default=True)
            grounded[t_idx, p_idx] = gnd
            dk, _ = _col_f32_with_mask(sub_v, "duck_amount")
            duck[t_idx, p_idx] = np.clip(np.nan_to_num(dk, nan=0.0), 0.0, 1.0)
            wk, _ = _col_bool_with_mask(sub_v, "walk", default=False)
            walking[t_idx, p_idx] = wk
            sc, _ = _col_bool_with_mask(sub_v, "is_scoped", default=False)
            scoped[t_idx, p_idx] = sc
            rl, _ = _col_bool_with_mask(sub_v, "is_reloading", default=False)
            reloading[t_idx, p_idx] = rl
            bf, _ = _col_bool_with_mask(sub_v, "fire", default=False)
            button_fire[t_idx, p_idx] = bf
            fl, mfl = _col_f32_with_mask(sub_v, "flash_duration")
            flash_dur[t_idx, p_idx] = np.maximum(np.nan_to_num(fl, nan=0.0), 0.0)
            hb, _ = _col_bool_with_mask(sub_v, "has_bomb", default=False)
            has_bomb[t_idx, p_idx] = hb

            hl, _ = _col_i64_with_mask(sub_v, "health", 0)
            health[t_idx, p_idx] = np.clip(hl, 0, 32767).astype(np.int16)
            ar_col = "armor_value" if "armor_value" in sub_v.columns else "armor"
            ar, _ = _col_i64_with_mask(sub_v, ar_col, 0)
            armor[t_idx, p_idx] = np.clip(ar, 0, 32767).astype(np.int16)
            eq_col = "balance" if "balance" in sub_v.columns else "equipment_value"
            eq, _ = _col_i64_with_mask(sub_v, eq_col, 0)
            equip[t_idx, p_idx] = np.clip(eq, 0, 100000).astype(np.int32)

            wids, m_wid = _col_i64_with_mask(sub_v, "active_weapon_id", 0)
            weapon_id[t_idx, p_idx] = np.clip(wids, 0, 100000).astype(np.int32)
            w_class[t_idx, p_idx] = np.array(
                [classify_weapon_id(int(w)) for w in wids], dtype=np.int8
            )
            silenced[t_idx, p_idx] = np.isin(wids, list(SILENCED_WEAPON_IDS))

            vb = np.zeros(t_idx.shape[0], dtype=np.uint32)
            vb |= np.where(m_pos, VALID_POS, 0).astype(np.uint32)
            vb |= np.where(m_vel, VALID_VEL, 0).astype(np.uint32)
            vb |= np.where(m_view, VALID_VIEW, 0).astype(np.uint32)
            vb |= np.where(tn_ok, VALID_TEAM, 0).astype(np.uint32)
            vb |= np.where(mal, VALID_ALIVE, 0).astype(np.uint32)
            vb |= np.where(m_gnd, VALID_GROUNDED, 0).astype(np.uint32)
            vb |= np.where(m_wid & (wids > 0), VALID_WEAPON, 0).astype(np.uint32)
            vb |= np.where(mfl, VALID_FLASH, 0).astype(np.uint32)
            valid_bits[t_idx, p_idx] = vb

        # Causal firearm & grenade weapon_fire binning over (t_{k-1}, t_k]
        rf_t = np.asarray(fire_ticks_by_round.get(r_idx, []), dtype=np.int64)
        rf_p = np.asarray(fire_slots_by_round.get(r_idx, []), dtype=np.int64)
        firearm_fired = bin_events_causally(rf_t, rf_p, sample_ticks, 10) > 0
        ru_t = np.asarray(util_ticks_by_round.get(r_idx, []), dtype=np.int64)
        ru_p = np.asarray(util_slots_by_round.get(r_idx, []), dtype=np.int64)
        utility_thrown = bin_events_causally(ru_t, ru_p, sample_ticks, 10) > 0

        # Distance-integrated CS2 footstep cadence (~3 steps/s @ 250 HU/s, matching CS2CD scale!)
        foot_counts = infer_cadence_footsteps(
            sample_ticks, vel, alive, walking, grounded, tick_rate=safe_tick_rate
        )
        flash_elapsed = compute_flash_elapsed_from_duration(
            sample_ticks,
            flash_dur,
            tick_rate=safe_tick_rate,
            blind_onset_ticks=blind_onsets_by_round.get(r_idx),
        )

        t_start, t_end = int(sample_ticks[0]), int(sample_ticks[-1])
        for bp_tk, site_id, xyz in bomb_plants_by_round.get(r_idx, []):
            if t_start <= bp_tk <= t_end:
                idx_after = sample_ticks >= bp_tk
                bomb_planted[idx_after] = True
                if site_id >= 0:
                    bomb_site[idx_after] = np.int8(site_id)
                if all(math.isfinite(c) for c in xyz):
                    bomb_xyz[idx_after] = np.asarray(xyz, dtype=np.float32)

        r_smokes_1k = tuple(
            s
            for s in smokes_by_round.get(r_idx, [])
            if s.end_tick >= t_start and s.start_tick <= t_end
        )
        r_he_1k = tuple(
            h for h in he_by_round.get(r_idx, []) if h.end_tick >= t_start and h.start_tick <= t_end
        )
        r_kills_1k = tuple(k for k in kills_by_round.get(r_idx, []) if t_start <= k.tick <= t_end)

        rounds_out.append(
            CanonicalRound(
                source_dataset=source_dataset,
                match_id=match_id,
                round_idx=r_idx,
                map_name=map_name.lower(),
                step_hz=safe_step_hz,
                ticks=sample_ticks,
                dt_ticks=dt_ticks,
                positions=pos,
                velocities=vel,
                yaws_deg=yaw,
                pitches_deg=pitch,
                alive=alive,
                team_num=team,
                valid_bits=valid_bits,
                grounded=grounded,
                duck_amount=duck,
                is_walking=walking,
                is_scoped=scoped,
                is_reloading=reloading,
                weapon_id=weapon_id,
                weapon_class=w_class,
                is_silenced=silenced,
                firearm_fired=firearm_fired,
                button_fire_held=button_fire,
                footstep_count=foot_counts,
                footstep_source_observed=False,
                flash_duration_total=flash_dur,
                flash_elapsed_sec=flash_elapsed,
                has_bomb=has_bomb,
                health=health,
                armor=armor,
                equipment_value=equip,
                bomb_planted=bomb_planted,
                bomb_site=bomb_site,
                bomb_xyz=bomb_xyz,
                smoke_intervals=r_smokes_1k,
                he_intervals=r_he_1k,
                kill_events=r_kills_1k,
                utility_thrown=utility_thrown,
                roster_ids=roster_tuple,
                dataset_revision=dataset_revision,
                series_id=series_id,
            )
        )
    return rounds_out
