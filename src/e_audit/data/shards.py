"""Compact Shards & Strictly Pre-Decision (`<= t - 1`) Separated Round Views.

Guarantees by construction (verified by end-to-end visibility-recomputed causality tests!):
  - At decision index `t >= 1`, `ObservationBatch` (`team_features[t]`, `public_features[t]`,
    `observer_areas[t]`, `sighting_areas[t]`, `sighting_age_sec[t]`, `acoustic_cues[t]`)
    depends **STRICTLY on legal team information up to the pre-decision cutoff `t - 1`**
    (NEVER on `yaw[t]`, `pitch[t]`, `pos[t]`, `weapon[t]`, `team_sees[t]`, or `cues[t]`!).
  - Furthermore, audited player view angles are EXCLUDED from `team_features` so a cheater's
    past cheated aim cannot circularly condition away sustained wallhack tracking!
  - Persists stable `observer_ids` (SteamIDs / account IDs) per shard so evaluation tracks the
    same player account across halftime CT <-> T side swaps!
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from e_audit.data.schema import VALID_POS, CanonicalRound

SHARD_SCHEMA_VERSION: int = 2


def compute_manifest_sha256(manifest: dict[str, Any]) -> str:
    """Compute canonical SHA-256 of a `split_manifest.json` body excluding its hash field."""
    body = {k: v for k, v in manifest.items() if k != "split_manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_manifest_sha256(manifest: dict[str, Any], *, require_complete: bool = True) -> str:
    """Recompute and strictly verify `split_manifest_sha256` and manifest completion status."""
    if require_complete:
        status = str(manifest.get("status", "complete")).strip().lower()
        if status != "complete":
            raise ValueError(
                f"Manifest is incomplete (status={status!r}); refusing to train/evaluate on "
                "partially prepared shards."
            )
    stored = str(manifest.get("split_manifest_sha256", "")).strip()
    computed = compute_manifest_sha256(manifest)
    if not stored or stored != computed:
        raise ValueError(
            f"split_manifest_sha256 mismatch or missing: stored={stored!r}, computed={computed!r}"
        )
    return computed


def sha256_shard_file(path: str | Path) -> str:
    """Stream SHA-256 digest of a `.npz` shard file for tamper-proof loading."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class SeparatedRoundViews:
    """Strict 3-way separation of pre-decision observations (`<= t-1`), actions & hidden truth."""

    # ObservationBatch: strictly legal pre-decision context F_{t-} (computed from <= t-1 ONLY!)
    team_features: NDArray[np.float32]  # (T, 5, 12) lagged t-1 teammate states (no yaw leak)
    public_features: NDArray[np.float32]  # (T, 8) lagged t-1 clock, bomb, live kill-feed, smokes
    observer_areas: NDArray[np.int32]  # (T, 5) lagged t-1 observer polygon areas
    sighting_areas: NDArray[np.int32]  # (T, 5) last legally sighted enemy area <= t-1 (-1)
    sighting_age_sec: NDArray[np.float32]  # (T, 5) seconds since last sighting <= t-1 (99.0)
    acoustic_cues: NDArray[np.float32]  # (T, 5, 4) lagged t-1 anonymous noisy listener cues
    team_visibility_mask: NDArray[np.bool_]  # (T, 5) visibility at step t (used at t-1 for cutoff!)

    # WorldTruth: hidden server truth (targets & evaluation ONLY!)
    enemy_areas: NDArray[np.int32]  # (T, 5) true enemy polygon area index
    enemy_xyz: NDArray[np.float32]  # (T, 5, 3) true enemy feet XYZ
    enemy_alive: NDArray[np.bool_]  # (T, 5) true enemy alive mask
    enemy_slots: tuple[int, ...]  # 5 enemy roster indices

    # ActionBatch: audited player actions & stable account identity
    observer_slots: tuple[int, ...]  # 5 observer team roster indices
    observer_ids: tuple[str, ...]  # 5 stable account IDs (empty string if padded slot)
    player_xyz: NDArray[np.float32]  # (T, 5, 3)
    player_yaw_deg: NDArray[np.float32]  # (T, 5)
    player_pitch_deg: NDArray[np.float32]  # (T, 5)
    player_vel_xyz: NDArray[np.float32]  # (T, 5, 3)
    player_weapon_class: NDArray[np.int8]  # (T, 5)
    player_reloading: NDArray[np.bool_]  # (T, 5)
    player_utility_thrown: NDArray[np.bool_]  # (T, 5) causal grenade throws (ActionBatch ONLY!)
    player_alive: NDArray[np.bool_]  # (T, 5)
    player_valid_bits: NDArray[np.uint32]  # (T, 5)
    ticks: NDArray[np.int64]  # (T,)


def _pad_or_trim_slots(slots: list[int], k: int = 5) -> tuple[int, ...]:
    trimmed = slots[:k]
    while len(trimmed) < k:
        trimmed.append(-1)
    return tuple(trimmed)


def build_separated_round_views(
    rnd: CanonicalRound,
    *,
    observer_team: int,
    player_areas: NDArray[np.int32],
    team_sees_enemy: NDArray[np.bool_],
    acoustic_cues: NDArray[np.float32] | None = None,
) -> SeparatedRoundViews:
    """Construct strictly pre-decision `(ObservationBatch[<=t-1], WorldTruth, ActionBatch)`.

    CRITICAL CAUSAL INVARIANTS (closes GPT-6.3 P0.1 & Opus 5.6 P0.6):
      1. For step `t >= 1`, EVERY observation tensor row `t` (`team_features[t]`,
         `public_features[t]`, `observer_areas[t]`, `sighting_areas[t]`, `sighting_age_sec[t]`,
         `acoustic_cues[t]`) reads ONLY state/visibility/cues at `<= t - 1`!
      2. Row `t = 0` holds strictly round-start public/position metadata with zero sightings/cues.
      3. Public `enemies_alive` initializes from actual live-start enemy roster size minus kills
         strictly inside `[ticks[0], ticks[t - 1]]` (fixes Nuke round 12/20 & 4-player sides!).
    """
    t_len = rnd.num_steps
    t0_teams = rnd.team_num[0] if t_len > 0 else np.zeros(10, dtype=np.int8)
    for t in range(t_len):
        if np.any(rnd.team_num[t] == observer_team):
            t0_teams = rnd.team_num[t]
            break
    enemy_team = 2 if observer_team == 3 else 3
    obs_list = [i for i in range(rnd.num_players) if int(t0_teams[i]) == observer_team]
    en_list = [i for i in range(rnd.num_players) if int(t0_teams[i]) == enemy_team]
    obs_slots = _pad_or_trim_slots(obs_list, 5)
    en_slots = _pad_or_trim_slots(en_list, 5)
    obs_ids = tuple(
        (rnd.roster_ids[s] if (0 <= s < len(rnd.roster_ids)) else (f"slot_{s}" if s >= 0 else ""))
        for s in obs_slots
    )

    team_feat = np.zeros((t_len, 5, 12), dtype=np.float32)
    pub_feat = np.zeros((t_len, 8), dtype=np.float32)
    obs_areas = np.full((t_len, 5), -1, dtype=np.int32)
    sight_area = np.full((t_len, 5), -1, dtype=np.int32)
    sight_age = np.full((t_len, 5), 99.0, dtype=np.float32)
    ac_lagged = np.zeros((t_len, 5, 4), dtype=np.float32)
    vis_mask = np.zeros((t_len, 5), dtype=np.bool_)

    e_areas = np.full((t_len, 5), -1, dtype=np.int32)
    e_xyz = np.full((t_len, 5, 3), np.nan, dtype=np.float32)
    e_alive = np.zeros((t_len, 5), dtype=np.bool_)

    p_xyz = np.full((t_len, 5, 3), np.nan, dtype=np.float32)
    p_yaw = np.full((t_len, 5), np.nan, dtype=np.float32)
    p_pitch = np.full((t_len, 5), np.nan, dtype=np.float32)
    p_vel = np.full((t_len, 5, 3), np.nan, dtype=np.float32)
    p_wcls = np.full((t_len, 5), -1, dtype=np.int8)
    p_rel = np.zeros((t_len, 5), dtype=np.bool_)
    p_util = np.zeros((t_len, 5), dtype=np.bool_)
    p_alive = np.zeros((t_len, 5), dtype=np.bool_)
    p_vbits = np.zeros((t_len, 5), dtype=np.uint32)

    if t_len == 0:
        return SeparatedRoundViews(
            team_features=team_feat,
            public_features=pub_feat,
            observer_areas=obs_areas,
            sighting_areas=sight_area,
            sighting_age_sec=sight_age,
            acoustic_cues=ac_lagged,
            team_visibility_mask=vis_mask,
            enemy_areas=e_areas,
            enemy_xyz=e_xyz,
            enemy_alive=e_alive,
            enemy_slots=en_slots,
            observer_slots=obs_slots,
            observer_ids=obs_ids,
            player_xyz=p_xyz,
            player_yaw_deg=p_yaw,
            player_pitch_deg=p_pitch,
            player_vel_xyz=p_vel,
            player_weapon_class=p_wcls,
            player_reloading=p_rel,
            player_utility_thrown=p_util,
            player_alive=p_alive,
            player_valid_bits=p_vbits,
            ticks=rnd.ticks,
        )

    inv_tr = 1.0 / 64.0
    t0_tick = int(rnd.ticks[0])
    smokes_per_step = rnd.active_smokes_per_step()

    # Raw (unlagged) ActionBatch & temporary unlagged team state
    raw_team_feat = np.zeros((t_len, 5, 12), dtype=np.float32)
    raw_obs_areas = np.full((t_len, 5), -1, dtype=np.int32)
    rnd_util = rnd.get_utility_thrown()
    for k, s in enumerate(obs_slots):
        if s < 0:
            continue
        p_xyz[:, k] = rnd.positions[:, s]
        p_yaw[:, k] = rnd.yaws_deg[:, s]
        p_pitch[:, k] = rnd.pitches_deg[:, s]
        p_vel[:, k] = rnd.velocities[:, s]
        p_wcls[:, k] = rnd.weapon_class[:, s]
        p_rel[:, k] = rnd.is_reloading[:, s]
        p_util[:, k] = rnd_util[:, s]
        p_alive[:, k] = rnd.alive[:, s]
        p_vbits[:, k] = rnd.valid_bits[:, s]
        raw_obs_areas[:, k] = player_areas[:, s]

        pos_ok = (rnd.valid_bits[:, s] & VALID_POS) != 0
        safe_pos = np.where(pos_ok[:, None], np.nan_to_num(rnd.positions[:, s], nan=0.0), 0.0)
        safe_vel = np.nan_to_num(rnd.velocities[:, s], nan=0.0)
        raw_team_feat[:, k, 0:3] = safe_pos / 2000.0
        raw_team_feat[:, k, 3:6] = safe_vel / 250.0
        raw_team_feat[:, k, 6] = rnd.alive[:, s].astype(np.float32)
        raw_team_feat[:, k, 7] = rnd.duck_amount[:, s].astype(np.float32)
        raw_team_feat[:, k, 8] = rnd.firearm_fired[:, s].astype(np.float32)
        raw_team_feat[:, k, 9] = (rnd.footstep_count[:, s] > 0).astype(np.float32)
        raw_team_feat[:, k, 10] = rnd.health[:, s].astype(np.float32) / 100.0
        raw_team_feat[:, k, 11] = rnd.equipment_value[:, s].astype(np.float32) / 5000.0

    # STRICT 1-STEP LAG: row `t` sees strictly `<= t - 1` (row 0 sees round-start pose only!)
    team_feat[0] = raw_team_feat[0]
    obs_areas[0] = raw_obs_areas[0]
    if t_len > 1:
        team_feat[1:] = raw_team_feat[:-1]
        obs_areas[1:] = raw_obs_areas[:-1]

    # WorldTruth
    for j, s in enumerate(en_slots):
        if s < 0:
            continue
        e_areas[:, j] = player_areas[:, s]
        e_xyz[:, j] = rnd.positions[:, s]
        e_alive[:, j] = rnd.alive[:, s]
        vis_mask[:, j] = team_sees_enemy[:, j] if j < team_sees_enemy.shape[1] else False

    # Actual initial alive enemy count at live start (fixes 4-player side & stale kill bugs!)
    init_enemies_alive = int(np.sum(e_alive[0]))
    en_slot_set = {s for s in en_slots if s >= 0}
    live_kills = [
        ke for ke in rnd.kill_events if ke.tick >= t0_tick and ke.victim_slot in en_slot_set
    ]

    # Strictly causal pre-decision public state & sighting history (at step t, reads <= t-1!)
    last_seen_area = [-1] * 5
    last_seen_tick = [-1] * 5
    raw_ac = (
        np.asarray(acoustic_cues, dtype=np.float32)
        if acoustic_cues is not None
        else np.zeros((t_len, 5, 4), dtype=np.float32)
    )

    for t in range(t_len):
        # Update sighting history from step `t - 1` BEFORE writing row `t`!
        if t > 0:
            prev_t = t - 1
            prev_tk = int(rnd.ticks[prev_t])
            for j in range(5):
                if bool(vis_mask[prev_t, j]) and int(e_areas[prev_t, j]) >= 0:
                    last_seen_area[j] = int(e_areas[prev_t, j])
                    last_seen_tick[j] = prev_tk
            ac_lagged[t] = raw_ac[prev_t]
            ref_t = prev_t
        else:
            ref_t = 0

        ref_tk = int(rnd.ticks[ref_t])
        elapsed_sec = max(0.0, float(ref_tk - t0_tick) * inv_tr)
        dead_confirmed = sum(1 for ke in live_kills if ke.tick <= ref_tk) if t > 0 else 0
        pub_feat[t, 0] = min(elapsed_sec / 115.0, 2.0)
        pub_feat[t, 1] = 1.0 if observer_team == 3 else -1.0
        pub_feat[t, 2] = 1.0 if bool(rnd.bomb_planted[ref_t]) else 0.0
        pub_feat[t, 3] = (
            1.0
            if int(rnd.bomb_site[ref_t]) == 0
            else (-1.0 if int(rnd.bomb_site[ref_t]) == 1 else 0.0)
        )
        pub_feat[t, 4] = float(np.sum(p_alive[ref_t])) / 5.0
        pub_feat[t, 5] = max(0.0, float(init_enemies_alive - dead_confirmed)) / 5.0
        pub_feat[t, 6] = min(float(smokes_per_step[ref_t].shape[0]), 5.0) / 5.0
        pub_feat[t, 7] = float(rnd.dt_ticks[ref_t]) / 64.0

        for j in range(5):
            sight_area[t, j] = last_seen_area[j]
            if last_seen_tick[j] >= 0:
                sight_age[t, j] = min(99.0, max(0.0, float(ref_tk - last_seen_tick[j]) * inv_tr))

    return SeparatedRoundViews(
        team_features=team_feat,
        public_features=pub_feat,
        observer_areas=obs_areas,
        sighting_areas=sight_area,
        sighting_age_sec=sight_age,
        acoustic_cues=ac_lagged,
        team_visibility_mask=vis_mask,
        enemy_areas=e_areas,
        enemy_xyz=e_xyz,
        enemy_alive=e_alive,
        enemy_slots=en_slots,
        observer_slots=obs_slots,
        observer_ids=obs_ids,
        player_xyz=p_xyz,
        player_yaw_deg=p_yaw,
        player_pitch_deg=p_pitch,
        player_vel_xyz=p_vel,
        player_weapon_class=p_wcls,
        player_reloading=p_rel,
        player_utility_thrown=p_util,
        player_alive=p_alive,
        player_valid_bits=p_vbits,
        ticks=rnd.ticks,
    )


def save_shard_npz(path: str | Path, views: SeparatedRoundViews, meta: dict[str, Any]) -> Path:
    """Persist one compact compressed `.npz` shard including stable account IDs & polygon areas."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    full_meta = dict(meta)
    full_meta["observer_ids"] = list(views.observer_ids)
    full_meta["observer_slots"] = list(views.observer_slots)
    full_meta["shard_schema_version"] = SHARD_SCHEMA_VERSION
    np.savez_compressed(
        dest,
        team_features=views.team_features.astype(np.float16),
        public_features=views.public_features.astype(np.float32),
        observer_areas=views.observer_areas.astype(np.int16),
        sighting_areas=views.sighting_areas.astype(np.int16),
        sighting_age_sec=views.sighting_age_sec.astype(np.float16),
        acoustic_cues=views.acoustic_cues.astype(np.float16),
        team_visibility_mask=views.team_visibility_mask.astype(np.bool_),
        enemy_areas=views.enemy_areas.astype(np.int16),
        enemy_xyz=views.enemy_xyz.astype(np.float32),
        enemy_alive=views.enemy_alive.astype(np.bool_),
        player_xyz=views.player_xyz.astype(np.float32),
        player_yaw_deg=views.player_yaw_deg.astype(np.float32),
        player_pitch_deg=views.player_pitch_deg.astype(np.float32),
        player_vel_xyz=views.player_vel_xyz.astype(np.float32),
        player_weapon_class=views.player_weapon_class.astype(np.int8),
        player_reloading=views.player_reloading.astype(np.bool_),
        player_utility_thrown=views.player_utility_thrown.astype(np.bool_),
        player_alive=views.player_alive.astype(np.bool_),
        player_valid_bits=views.player_valid_bits.astype(np.uint32),
        ticks=views.ticks.astype(np.int64),
        meta_json=np.array(json.dumps(full_meta)),
    )
    return dest


def load_verified_shard_tensors(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_split: str | None = None,
    require_sha256: bool = True,
    require_schema_v2: bool = True,
) -> dict[str, Any]:
    """Load one `.npz` shard after strictly verifying SHA-256, embedded split & schema version!"""
    p = Path(path)
    exp = str(expected_sha256 or "").strip()
    if require_sha256 and not exp:
        raise ValueError(f"Missing required shard_sha256 for {p}")
    if exp:
        actual = sha256_shard_file(p)
        if actual != exp:
            raise ValueError(
                f"Shard content tamper/mismatch for {p}: expected sha256={exp}, got {actual}"
            )
    tensors = load_shard_tensors(p, require_utility_field=require_schema_v2)
    meta = tensors.get("meta", {}) if isinstance(tensors.get("meta"), dict) else {}
    if require_schema_v2:
        ver = int(meta.get("shard_schema_version", 1))
        if ver < SHARD_SCHEMA_VERSION:
            raise ValueError(
                f"Legacy shard schema v{ver} < v{SHARD_SCHEMA_VERSION} for {p}; "
                "rebuild shards with `prepare_shards.py` so macro/utility tensors are authentic!"
            )
    if expected_split is not None:
        stored_split = str(meta.get("split", "")).strip()
        if not stored_split or stored_split != str(expected_split).strip():
            raise ValueError(
                f"Shard split mismatch or missing for {p}: manifest expects {expected_split!r}, "
                f"but shard metadata says {stored_split!r}"
            )
    return tensors


def load_shard_tensors(
    path: str | Path, *, require_utility_field: bool = False
) -> dict[str, Any]:
    """Load one `.npz` shard into PyTorch CPU tensors + parsed `meta` dictionary."""
    with np.load(path, allow_pickle=False) as data:
        raw_meta = str(data["meta_json"].item()) if "meta_json" in data else "{}"
        try:
            meta = json.loads(raw_meta)
        except json.JSONDecodeError:
            meta = {}
        p_rel_arr = data["player_reloading"].astype(np.bool_)
        if "player_utility_thrown" not in data:
            if require_utility_field:
                raise ValueError(
                    f"Shard {path} is missing `player_utility_thrown` (legacy v1 shard); "
                    "rebuild shards so utility throws are not silently erased!"
                )
            p_util_arr = np.zeros_like(p_rel_arr, dtype=np.bool_)
        else:
            p_util_arr = data["player_utility_thrown"].astype(np.bool_)
        return {
            "team_features": torch.from_numpy(data["team_features"].astype(np.float32)),
            "public_features": torch.from_numpy(data["public_features"].astype(np.float32)),
            "observer_areas": torch.from_numpy(data["observer_areas"].astype(np.int64)),
            "sighting_areas": torch.from_numpy(data["sighting_areas"].astype(np.int64)),
            "sighting_age_sec": torch.from_numpy(data["sighting_age_sec"].astype(np.float32)),
            "acoustic_cues": torch.from_numpy(data["acoustic_cues"].astype(np.float32)),
            "team_visibility_mask": torch.from_numpy(data["team_visibility_mask"].astype(np.bool_)),
            "enemy_areas": torch.from_numpy(data["enemy_areas"].astype(np.int64)),
            "enemy_xyz": torch.from_numpy(data["enemy_xyz"].astype(np.float32)),
            "enemy_alive": torch.from_numpy(data["enemy_alive"].astype(np.bool_)),
            "player_xyz": torch.from_numpy(data["player_xyz"].astype(np.float32)),
            "player_yaw_deg": torch.from_numpy(data["player_yaw_deg"].astype(np.float32)),
            "player_pitch_deg": torch.from_numpy(data["player_pitch_deg"].astype(np.float32)),
            "player_vel_xyz": torch.from_numpy(data["player_vel_xyz"].astype(np.float32)),
            "player_weapon_class": torch.from_numpy(data["player_weapon_class"].astype(np.int64)),
            "player_reloading": torch.from_numpy(p_rel_arr),
            "player_utility_thrown": torch.from_numpy(p_util_arr),
            "player_alive": torch.from_numpy(data["player_alive"].astype(np.bool_)),
            "player_valid_bits": torch.from_numpy(data["player_valid_bits"].astype(np.int64)),
            "ticks": torch.from_numpy(data["ticks"].astype(np.int64)),
            "meta": meta,
        }
