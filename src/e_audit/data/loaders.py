"""Hugging Face loaders for CounterStrike-1K (Parquet-only) & CS2CD (317 VAC-banned matches)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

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
    cheater_ids = {str(c["steamid"]) for c in meta.get("cheaters", []) if "steamid" in c}

    df = _read_parquet_projected(parquet_path, _CS2CD_REQUIRED_COLS)
    stride = max(1, tick_rate // step_hz)
    # Identify active player steamids (up to 10)
    steamids = sorted(str(s) for s in df["steamid"].dropna().unique())[:10]
    if len(steamids) < 2:
        return []
    sid_to_idx = {s: i for i, s in enumerate(steamids)}
    cheater_slots = tuple(sid_to_idx[s] for s in cheater_ids if s in sid_to_idx)

    # Extract explicit footstep & smoke intervals from JSON events
    foot_set: set[tuple[int, int]] = set()
    for ev in meta.get("player_footstep", []):
        sid = str(ev.get("user_steamid", ""))
        if sid in sid_to_idx:
            foot_set.add((int(ev["tick"]) // stride, sid_to_idx[sid]))

    smokes: list[tuple[int, int, np.ndarray]] = []
    exp_by_id = {int(e["entityid"]): int(e["tick"]) for e in meta.get("smokegrenade_expired", [])}
    for det in meta.get("smokegrenade_detonate", []):
        eid = int(det.get("entityid", -1))
        t0 = int(det["tick"])
        t1 = exp_by_id.get(eid, t0 + 18 * tick_rate)
        pos = np.array([float(det["x"]), float(det["y"]), float(det["z"])], dtype=np.float32)
        smokes.append((t0, t1, pos))

    he_blasts: list[tuple[int, int, np.ndarray]] = []
    he_dur = int(2.5 * tick_rate)
    for det in meta.get("hegrenade_detonate", []):
        t0 = int(det["tick"])
        pos = np.array([float(det["x"]), float(det["y"]), float(det["z"])], dtype=np.float32)
        he_blasts.append((t0, t0 + he_dur, pos))

    # Segment rounds by `total_rounds_played`
    rounds_out: list[CanonicalRound] = []
    if "total_rounds_played" not in df.columns:
        return rounds_out

    for r_idx, r_df in df.groupby("total_rounds_played", sort=True):
        all_ticks = np.sort(r_df["tick"].unique())[::stride]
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

        p_mapped = sub["steamid"].astype(str).map(sid_to_idx)
        valid = p_mapped.notna().to_numpy()
        if np.any(valid):
            sub_v = sub.iloc[np.flatnonzero(valid)]
            p_idx = p_mapped.to_numpy()[valid].astype(np.int64)
            ticks_v = sub_v["tick"].to_numpy(dtype=np.int64)
            t_idx = np.searchsorted(all_ticks, ticks_v)

            pos[t_idx, p_idx, 0] = sub_v["X"].to_numpy(dtype=np.float32)
            pos[t_idx, p_idx, 1] = sub_v["Y"].to_numpy(dtype=np.float32)
            pos[t_idx, p_idx, 2] = sub_v["Z"].to_numpy(dtype=np.float32)
            vel[t_idx, p_idx, 0] = sub_v["velocity_X"].to_numpy(dtype=np.float32)
            vel[t_idx, p_idx, 1] = sub_v["velocity_Y"].to_numpy(dtype=np.float32)
            vel[t_idx, p_idx, 2] = sub_v["velocity_Z"].to_numpy(dtype=np.float32)
            yaw[t_idx, p_idx] = sub_v["yaw"].to_numpy(dtype=np.float32)
            pitch[t_idx, p_idx] = sub_v["pitch"].to_numpy(dtype=np.float32)
            alive[t_idx, p_idx] = sub_v["is_alive"].to_numpy(dtype=np.bool_)
            if "flash_duration" in sub_v.columns:
                flash[t_idx, p_idx] = sub_v["flash_duration"].fillna(0.0).to_numpy(dtype=np.float32)
            if "is_walking" in sub_v.columns:
                walking[t_idx, p_idx] = sub_v["is_walking"].fillna(False).to_numpy(dtype=np.bool_)
            if "FIRE" in sub_v.columns:
                firing[t_idx, p_idx] = sub_v["FIRE"].fillna(False).to_numpy(dtype=np.bool_)
            if "duck_amount" in sub_v.columns:
                duck[t_idx, p_idx] = sub_v["duck_amount"].fillna(0.0).to_numpy(dtype=np.float32)
            if "is_in_reload" in sub_v.columns:
                reloading[t_idx, p_idx] = (
                    sub_v["is_in_reload"].fillna(False).to_numpy(dtype=np.bool_)
                )
            if "is_scoped" in sub_v.columns:
                scoped[t_idx, p_idx] = sub_v["is_scoped"].fillna(False).to_numpy(dtype=np.bool_)
            if "item_def_idx" in sub_v.columns:
                wids = sub_v["item_def_idx"].fillna(0).to_numpy(dtype=np.int64)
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
                silenced[t_idx, p_idx] |= (
                    sub_v["is_silencer_on"].fillna(False).to_numpy(dtype=np.bool_)
                )
            if "team_num" in sub_v.columns:
                team[p_idx] = sub_v["team_num"].fillna(2).to_numpy(dtype=np.int8)
            if foot_set:
                bins = (ticks_v // stride).tolist()
                for b_val, ti, pi in zip(bins, t_idx.tolist(), p_idx.tolist(), strict=False):
                    if (b_val, pi) in foot_set:
                        footstep[ti, pi] = True

        smoke_list: list[np.ndarray] = []
        he_list: list[np.ndarray] = []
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

    states = pd.read_parquet(states_parquet)
    actions = pd.read_parquet(actions_parquet)
    events = pd.read_parquet(events_parquet)
    stride = max(1, tick_rate // step_hz)

    smokes: list[tuple[int, int, int, np.ndarray]] = []
    det_df = events[events["event"] == "smokegrenade_detonate"]
    exp_df = events[events["event"] == "smokegrenade_expired"]
    exp_map = {
        int(r.entity_id): int(r.tick)
        for r in exp_df.itertuples(index=False)
        if pd.notna(r.entity_id)
    }
    for r in det_df.itertuples(index=False):
        eid = int(r.entity_id) if pd.notna(r.entity_id) else -1
        t0 = int(r.tick)
        t1 = exp_map.get(eid, t0 + 18 * tick_rate)
        s_xyz = np.array([r.event_x, r.event_y, r.event_z], dtype=np.float32)
        smokes.append((int(r.round_idx), t0, t1, s_xyz))

    merged = states.merge(
        actions[["tick", "player_id", "walk", "fire"]],
        on=["tick", "player_id"],
        how="left",
    )

    rounds_out: list[CanonicalRound] = []
    for r_idx, r_df in merged.groupby("round_idx", sort=True):
        all_ticks = np.sort(r_df["tick"].unique())[::stride]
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
        team = np.full(10, 2, dtype=np.int8)

        p_all = sub["player_id"].to_numpy(dtype=np.int64)
        valid = (p_all >= 0) & (p_all < 10)
        if np.any(valid):
            sub_v = sub.iloc[np.flatnonzero(valid)]
            p_idx = p_all[valid]
            t_idx = np.searchsorted(all_ticks, sub_v["tick"].to_numpy(dtype=np.int64))

            pos[t_idx, p_idx, 0] = sub_v["pos_x"].to_numpy(dtype=np.float32)
            pos[t_idx, p_idx, 1] = sub_v["pos_y"].to_numpy(dtype=np.float32)
            pos[t_idx, p_idx, 2] = sub_v["pos_z"].to_numpy(dtype=np.float32)
            vel[t_idx, p_idx, 0] = sub_v["vel_x"].to_numpy(dtype=np.float32)
            vel[t_idx, p_idx, 1] = sub_v["vel_y"].to_numpy(dtype=np.float32)
            vel[t_idx, p_idx, 2] = sub_v["vel_z"].to_numpy(dtype=np.float32)
            yaw[t_idx, p_idx] = sub_v["yaw"].to_numpy(dtype=np.float32)
            pitch[t_idx, p_idx] = sub_v["pitch"].to_numpy(dtype=np.float32)
            alive[t_idx, p_idx] = sub_v["player_alive"].to_numpy(dtype=np.bool_)
            flash[t_idx, p_idx] = sub_v["flash_duration"].fillna(0.0).to_numpy(dtype=np.float32)
            walking[t_idx, p_idx] = sub_v["walk"].fillna(False).to_numpy(dtype=np.bool_)
            firing[t_idx, p_idx] = sub_v["fire"].fillna(False).to_numpy(dtype=np.bool_)
            team[p_idx] = sub_v["team_num"].fillna(2).to_numpy(dtype=np.int8)

        footstep = infer_deterministic_footsteps(vel, alive, walking)
        r_smokes = [(t0, t1, s_pos) for r_id, t0, t1, s_pos in smokes if r_id == int(r_idx)]
        smoke_list: list[np.ndarray] = []
        for tk in all_ticks:
            active = [s_pos for t0, t1, s_pos in r_smokes if t0 <= int(tk) <= t1]
            smoke_list.append(
                np.stack(active, axis=0) if active else np.zeros((0, 3), dtype=np.float32)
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
            )
        )
    return rounds_out


def build_synthetic_corridor_arena() -> NavGraph:
    """Two-lane arena separated by a solid concrete middle wall (for fast CI verification)."""
    wall = np.zeros((14, 14), dtype=np.bool_)
    # Solid dividing wall across x=6..7 leaving two doorway choke points at y=2 and y=11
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
    """Simulate a realistic occluded round on `graph`: clean player (esp=0) vs closet ESP (esp>0).

    Player 0 (CT, left side) holds angles while Enemy 5 (T, behind solid wall) moves via random
    walk on the NavMesh. A clean player aims at the two choke doorways; a closet-ESP player blends
    their occluded crosshair angle toward the true unseen Enemy 5 behind the concrete wall!
    """
    rng = np.random.default_rng(seed)
    v = graph.num_nodes
    left_nodes = np.where(graph.coords[:, 0] < -200.0)[0]

    p0_node = int(rng.choice(left_nodes))

    # Sample Enemy 5 from the exact physical NavMesh reflected walk behind the concrete wall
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

    # Clean player aims smoothly between the two doorway yaws; ESP player tracks true enemy yaw!
    door_a = np.array([0.0, (2 - 7.0) * 128.0, 0.0], dtype=np.float32)
    door_b = np.array([0.0, (11 - 7.0) * 128.0, 0.0], dtype=np.float32)
    chosen_door = door_a if rng.random() < 0.5 else door_b
    legit_yaw = math.degrees(
        math.atan2(float(chosen_door[1] - p0_xyz[1]), float(chosen_door[0] - p0_xyz[0]))
    )

    for t in range(steps):
        rel = pos[t, 5] - p0_xyz
        true_yaw = math.degrees(math.atan2(float(rel[1]), float(rel[0])))
        # Shortest angular blend toward true occluded enemy proportional to esp_strength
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
        is_walking=np.ones((steps, 10), dtype=np.bool_),  # Silent behind wall!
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
    """Simulate a disciplined 2D DMA Web-Radar cheater who NEVER aims through walls!

    Both clean and DMA players hold the exact same legitimate doorway yaw (so crosshair-only
    alignment scores ~0!). The DMA radar user ONLY leaks hidden enemy proximity via tactical
    vulnerability discipline: holding knife/grenade when the unseen enemy is far (TTC > 2.5s)
    and switching immediately to rifle when the unseen enemy closes distance behind the wall!
    """
    rnd, info = simulate_round_on_navgraph(graph, steps=steps, esp_strength=0.0, seed=seed)
    rng = np.random.default_rng(seed + 404)
    p_nodes = graph.nearest_nodes(rnd.positions[:, 0, :])
    e_nodes = info["enemy_nodes"]
    # Threshold at median geodesic distance from Player 0 to the occluded right half
    right_nodes = np.where(info["right_mask"])[0]
    med_ttc = float(np.median(apsp_dist[int(p_nodes[0]), right_nodes])) / 240.0

    w_class = np.full((steps, 10), WEAPON_CLASS_PRIMARY, dtype=np.int8)
    reloading = np.zeros((steps, 10), dtype=np.bool_)
    for t in range(steps):
        d_geo = float(apsp_dist[int(p_nodes[t]), int(e_nodes[t])])
        ttc = d_geo / 240.0
        if is_dma_cheater:
            # DMA holds knife/nade only beyond median TTC; switches to rifle when close!
            if ttc > med_ttc:
                w_class[t, 0] = WEAPON_CLASS_GRENADE if (t % 2 == 0) else WEAPON_CLASS_KNIFE
            else:
                w_class[t, 0] = WEAPON_CLASS_PRIMARY
        else:
            # Clean player pulls out nade/knife independently of hidden enemy TTC
            if rng.random() < 0.45:
                w_class[t, 0] = WEAPON_CLASS_GRENADE if (t % 2 == 0) else WEAPON_CLASS_KNIFE
    rnd.weapon_class = w_class
    rnd.is_reloading = reloading
    rnd.grounded = np.ones((steps, 10), dtype=np.bool_)
    rnd.duck_amount = np.zeros((steps, 10), dtype=np.float32)
    rnd.cheater_slots = (0,) if is_dma_cheater else ()
    return rnd, info
