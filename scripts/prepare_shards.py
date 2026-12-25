"""Stage 0/1 Data Preparation: Build Frozen Series-Disjoint Manifests, PVS Caches & Shards.

Adversarially hardened against ALL Round-1 & Round-2 findings (GPT-6.3 & Opus 5.6):
  1. Freezes the FULL manifest series-disjoint partition table FIRST (`frozen_splits.json`)
     BEFORE subsetting to locally present match dirs or applying `--max-matches`, guaranteeing
     that partial preparations assign the EXACT same partition to every demo as the full corpus!
  2. Persists `series_id`, `domain` (`"pro"` vs `"mm"`), true `source_dataset` (`counterstrike_10k`
     vs `counterstrike_1k`), POSIX forward-slash `shard_relpath` (Windows->Linux Colab safe!),
     per-shard `shard_sha256` content digests, and `"status": "in_progress"` -> `"complete"`.
  3. Discovers real Hugging Face `CounterStrike-1K/10K` Hive layout (`labels/map=*/match=*`) AND
     nested `CS2CD` folders (`with_cheater_present/`, `no_cheater_present/`), gracefully skips
     unsupported maps (`de_edin`, `de_basalt`), loads optional `--acoustic-calibration`, and fails
     loudly (`RuntimeError`) if zero shards are produced.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from e_audit.cli import build_synthetic_smoke_arena, simulate_synthetic_smoke_round
from e_audit.config import EAuditConfig
from e_audit.data.loaders import (
    extract_cs2cd_eval_annotations,
    load_counterstrike1k_match_parquets,
    load_cs2cd_match_json_and_parquet,
)
from e_audit.data.shards import (
    SHARD_SCHEMA_VERSION,
    build_separated_round_views,
    compute_manifest_sha256,
    save_shard_npz,
    sha256_shard_file,
)
from e_audit.data.splits import (
    MatchSplitRecord,
    assert_zero_series_leakage,
    build_cs2cd_eval_splits,
    build_series_disjoint_pro_splits,
)
from e_audit.eval.audit import _collect_listener_cues, _locate_all_players_round
from e_audit.physics.acoustics import AcousticObservationModel
from e_audit.physics.maps import MapContext, load_awpy_map_context
from e_audit.physics.observations import compute_team_visibility_mask
from e_audit.runtime.resilient_io import atomic_write_json


def load_acoustic_model_from_calibration(cal_path: Path | None) -> AcousticObservationModel:
    """Instantiate `AcousticObservationModel` from a Stage 1 calibration JSON when provided."""
    if cal_path is None:
        return AcousticObservationModel()
    raw = json.loads(cal_path.read_text(encoding="utf-8"))
    am = raw.get("acoustic_model", raw) if isinstance(raw, dict) else {}
    if not isinstance(am, dict):
        return AcousticObservationModel()
    defaults = AcousticObservationModel()
    return AcousticObservationModel(
        footstep_half_range=float(am.get("footstep_half_range", defaults.footstep_half_range)),
        gunshot_half_range=float(am.get("gunshot_half_range", defaults.gunshot_half_range)),
        silenced_gunshot_half_range=float(
            am.get("silenced_gunshot_half_range", defaults.silenced_gunshot_half_range)
        ),
        reload_half_range=float(am.get("reload_half_range", defaults.reload_half_range)),
        bomb_half_range=float(am.get("bomb_half_range", defaults.bomb_half_range)),
        wall_attenuation_factor=float(
            am.get("wall_attenuation_factor", defaults.wall_attenuation_factor)
        ),
        masking_penalty_per_shot=float(
            am.get("masking_penalty_per_shot", defaults.masking_penalty_per_shot)
        ),
        flash_deafen_scale=float(am.get("flash_deafen_scale", defaults.flash_deafen_scale)),
        bearing_sigma_deg=float(am.get("bearing_sigma_deg", defaults.bearing_sigma_deg)),
        range_rel_sigma=float(am.get("range_rel_sigma", defaults.range_rel_sigma)),
    )


def _load_pro_manifest_rows(manifest_path: Path | None) -> list[dict[str, Any]]:
    """Read ALL rows from an authoritative CounterStrike-1K/10K manifest file."""
    if manifest_path is None or not manifest_path.is_file():
        return []
    suf = manifest_path.suffix.lower()
    if suf == ".json":
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            return [r for r in loaded if isinstance(r, dict)]
        if isinstance(loaded, dict):
            val = loaded.get("matches", loaded.get("entries", []))
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
        return []
    if suf == ".csv":
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            return [dict(r) for r in csv.DictReader(f)]
    if suf == ".parquet":
        import pandas as pd  # type: ignore[import-untyped]

        return [dict(r) for r in pd.read_parquet(manifest_path).to_dict(orient="records")]
    raise ValueError(f"Unsupported --pro-manifest format: {manifest_path}")


def _index_manifest_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for r in rows:
        for key_col in ("match_id", "demo_id", "match_hash", "match", "id"):
            val = r.get(key_col)
            if val is not None:
                s = str(val).strip()
                if s:
                    idx[s] = r
                    if s.endswith(".dem"):
                        idx[s[:-4]] = r
    return idx


def _parse_hive_match_dir(mdir: Path) -> tuple[str | None, str | None]:
    map_name: str | None = None
    match_id: str | None = None
    for part in (mdir.name, mdir.parent.name, mdir.parent.parent.name):
        low = part.strip()
        if low.lower().startswith("map="):
            map_name = low.split("=", 1)[1].strip().lower()
        elif low.lower().startswith("match="):
            match_id = low.split("=", 1)[1].strip()
    return map_name, match_id


def _save_round_both_povs(
    rnd: Any,
    map_ctx: MapContext,
    cfg: EAuditConfig,
    ac_model: AcousticObservationModel,
    out_dir: Path,
    *,
    split_name: str,
    domain: str,
    series_id: str,
    seed_base: int,
    source_partition: str = "",
) -> list[dict[str, Any]]:
    """Locate players once, compute direct visibility per side, and save verified `.npz` shards."""
    player_areas = _locate_all_players_round(
        rnd, map_ctx, snap_radius_xy=cfg.surface_snap_radius_units
    )
    t0_teams = rnd.team_num[0] if rnd.num_steps > 0 else np.zeros(10, dtype=np.int8)
    entries: list[dict[str, Any]] = []
    for observer_team in (3, 2):
        enemy_team = 2 if observer_team == 3 else 3
        obs_l = [i for i in range(rnd.num_players) if int(t0_teams[i]) == observer_team]
        en_l = [i for i in range(rnd.num_players) if int(t0_teams[i]) == enemy_team]
        obs_slots = tuple((obs_l + [-1] * 5)[:5])
        en_slots = tuple((en_l + [-1] * 5)[:5])
        team_sees = compute_team_visibility_mask(
            rnd, map_ctx, cfg, observer_slots=obs_slots, enemy_slots=en_slots
        )
        _, cue_tensor = _collect_listener_cues(
            rnd,
            map_ctx,
            ac_model,
            player_areas=player_areas,
            observer_slots=obs_slots,
            enemy_slots=en_slots,
            seed=seed_base + observer_team,
        )
        views = build_separated_round_views(
            rnd,
            observer_team=observer_team,
            player_areas=player_areas,
            team_sees_enemy=team_sees,
            acoustic_cues=cue_tensor,
        )
        shard_name = f"{rnd.match_id}_r{rnd.round_idx:02d}_t{observer_team}.npz"
        shard_path = out_dir / split_name / shard_name
        meta = {
            "match_id": rnd.match_id,
            "series_id": series_id,
            "domain": domain,
            "source_partition": source_partition,
            "round_num": int(rnd.round_idx),
            "map_name": rnd.map_name,
            "observer_team": observer_team,
            "observer_ids": list(views.observer_ids),
            "source_dataset": rnd.source_dataset,
            "split": split_name,
            "num_steps": int(rnd.num_steps),
            "shard_schema_version": SHARD_SCHEMA_VERSION,
        }
        save_shard_npz(shard_path, views, meta)
        shard_sha = sha256_shard_file(shard_path)
        entries.append(
            {
                **meta,
                # POSIX forward slashes guarantee Windows-prepared manifests load cleanly on Colab!
                "shard_relpath": shard_path.relative_to(out_dir).as_posix(),
                "shard_sha256": shard_sha,
            }
        )
    return entries


def _write_manifest(out_dir: Path, manifest_body: dict[str, Any], *, status: str) -> Path:
    body = {k: v for k, v in manifest_body.items() if k != "split_manifest_sha256"}
    body["status"] = status
    body["split_manifest_sha256"] = compute_manifest_sha256(body)
    manifest_path = out_dir / "split_manifest.json"
    atomic_write_json(manifest_path, body)
    return manifest_path


def prepare_synthetic_smoke_shards(
    out_dir: Path, cfg: EAuditConfig, *, rounds_per_split: int = 6
) -> Path:
    """Create tiny explicitly synthetic `.npz` shards for CI pipeline smoke testing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arena = build_synthetic_smoke_arena()
    ac_model = AcousticObservationModel()

    manifest_entries: list[dict[str, Any]] = []
    split_specs = [
        ("train", False, 100),
        ("val", False, 200),
        ("cal", False, 300),
        ("test_clean", False, 400),
        ("test_esp", True, 500),
    ]
    for split_name, is_esp, seed_off in split_specs:
        for r in range(rounds_per_split):
            rnd = simulate_synthetic_smoke_round(
                arena, steps=20, esp_tracking=is_esp, seed=seed_off + r
            )
            manifest_entries.extend(
                _save_round_both_povs(
                    rnd,
                    arena,
                    cfg,
                    ac_model,
                    out_dir,
                    split_name=split_name,
                    domain="pro",
                    series_id=f"series_{rnd.match_id}",
                    seed_base=seed_off + 10 * r,
                )
            )

    manifest_body: dict[str, Any] = {
        "mode": "synthetic_smoke",
        "config_step_hz": cfg.step_hz,
        "smoke_radius_units": cfg.smoke_radius_units,
        "entries": manifest_entries,
    }
    return _write_manifest(out_dir, manifest_body, status="complete")


def _norm_match_id_val(raw: Any) -> str:
    s = str(raw or "").strip()
    if s.endswith(".dem"):
        s = s[:-4]
    return s


def prepare_real_local_shards(
    out_dir: Path,
    cfg: EAuditConfig,
    *,
    local_pro_dir: Path | None,
    local_cs2cd_dir: Path | None,
    pvs_cache_dir: Path,
    pro_manifest_path: Path | None = None,
    pro_metadata_path: Path | None = None,
    acoustic_calibration_path: Path | None = None,
    max_matches: int | None = None,
    allow_unverified_pro_metadata: bool = False,
    include_metadata_extras: bool = False,
    resume: bool = True,
) -> Path:
    """Convert real local CounterStrike-1K/10K & CS2CD Parquets into frozen verified shards."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pvs_cache_dir.mkdir(parents=True, exist_ok=True)
    ac_model = load_acoustic_model_from_calibration(acoustic_calibration_path)
    map_cache: dict[str, MapContext | None] = {}
    skipped_unsupported_maps: dict[str, int] = {}

    def _get_map(map_name: str) -> MapContext | None:
        key = map_name.lower().strip()
        if not key or key == "unknown":
            skipped_unsupported_maps[key or "unknown"] = (
                skipped_unsupported_maps.get(key or "unknown", 0) + 1
            )
            return None
        if key not in map_cache:
            pvs_file = pvs_cache_dir / f"{key}_pvs.npz"
            try:
                ctx = load_awpy_map_context(key, pvs_cache_path=pvs_file, load_vis_checker=True)
                if ctx.pvs_any_bits is None:
                    ctx.compute_and_attach_pvs_from_vis_checker(cache_path=pvs_file)
                map_cache[key] = ctx
            except (FileNotFoundError, KeyError, ValueError, RuntimeError):
                map_cache[key] = None
        if map_cache[key] is None:
            skipped_unsupported_maps[key] = skipped_unsupported_maps.get(key, 0) + 1
        return map_cache[key]

    manifest_entries: list[dict[str, Any]] = []
    eval_annotations: dict[str, Any] = {}
    ann_path = out_dir / "cs2cd_eval_annotations_DO_NOT_TRAIN.json"
    done_matches: set[tuple[str, str]] = set()
    skipped_not_in_manifest = 0

    # Resumable shard preparation (Opus R3 P1): reload verified existing entries & skip done matches
    existing_mp = out_dir / "split_manifest.json"
    if resume and existing_mp.is_file():
        try:
            prev_man = json.loads(existing_mp.read_text(encoding="utf-8"))
            if (
                isinstance(prev_man, dict)
                and prev_man.get("mode") == "real_local"
                and int(prev_man.get("config_step_hz", -1)) == cfg.step_hz
                and str(prev_man.get("held_out_map", "")) == cfg.held_out_map
                and list(prev_man.get("quarantined_series_ids", []))
                == list(cfg.quarantined_series_ids)
            ):
                kept_by_match: dict[tuple[str, str], list[dict[str, Any]]] = {}
                bad_matches: set[tuple[str, str]] = set()
                for pe in prev_man.get("entries", []):
                    if not isinstance(pe, dict):
                        continue
                    dom_k = str(pe.get("domain", "pro"))
                    mid_k = str(pe.get("match_id", ""))
                    mk = (dom_k, mid_k)
                    sp_file = out_dir / str(pe.get("shard_relpath", ""))
                    exp_sha = str(pe.get("shard_sha256", "")).strip()
                    ver_ok = int(pe.get("shard_schema_version", 1)) >= SHARD_SCHEMA_VERSION
                    if (
                        ver_ok
                        and exp_sha
                        and sp_file.is_file()
                        and sha256_shard_file(sp_file) == exp_sha
                    ):
                        kept_by_match.setdefault(mk, []).append(pe)
                    else:
                        bad_matches.add(mk)
                for mk, rows_k in kept_by_match.items():
                    if mk not in bad_matches and rows_k:
                        manifest_entries.extend(rows_k)
                        done_matches.add(mk)
                if ann_path.is_file():
                    raw_ann = json.loads(ann_path.read_text(encoding="utf-8"))
                    if isinstance(raw_ann, dict):
                        eval_annotations.update(raw_ann)
        except (OSError, json.JSONDecodeError, ValueError):
            manifest_entries = []
            done_matches = set()

    def _flush(*, status: str) -> Path:
        manifest_body: dict[str, Any] = {
            "mode": "real_local",
            "shard_schema_version": SHARD_SCHEMA_VERSION,
            "config_step_hz": cfg.step_hz,
            "smoke_radius_units": cfg.smoke_radius_units,
            "held_out_map": cfg.held_out_map,
            "quarantined_series_ids": list(cfg.quarantined_series_ids),
            "acoustic_calibration_path": str(acoustic_calibration_path)
            if acoustic_calibration_path
            else "",
            "skipped_unsupported_maps": skipped_unsupported_maps,
            "skipped_not_in_manifest": int(skipped_not_in_manifest),
            "entries": manifest_entries,
        }
        mp = _write_manifest(out_dir, manifest_body, status=status)
        if eval_annotations:
            atomic_write_json(ann_path, eval_annotations)
        return mp

    # 1. CounterStrike-1K / 10K: JOIN AUTHORITATIVE MAP METADATA BEFORE FREEZING SPLITS!
    if local_pro_dir is not None and local_pro_dir.is_dir():
        auto_manifest = pro_manifest_path
        if auto_manifest is None:
            for rel_cand in (
                "releases/1k/matches.parquet",
                "manifest.parquet",
                "manifest.csv",
                "manifest.json",
                "matches.parquet",
                "metadata.csv",
            ):
                for base_d in (local_pro_dir, local_pro_dir.parent):
                    c = base_d / rel_cand
                    if c.is_file():
                        auto_manifest = c
                        break
                if auto_manifest is not None:
                    break

        auto_metadata = pro_metadata_path
        if auto_metadata is None:
            for rel_meta in ("metadata/matches.parquet", "metadata/matches.csv"):
                for base_d in (local_pro_dir, local_pro_dir.parent):
                    c = base_d / rel_meta
                    if c.is_file():
                        auto_metadata = c
                        break
                if auto_metadata is not None:
                    break

        full_manifest_rows = _load_pro_manifest_rows(auto_manifest)
        pro_meta_rows = _load_pro_manifest_rows(auto_metadata)
        pro_meta_join_index = _index_manifest_rows(pro_meta_rows)
        pro_meta_index = _index_manifest_rows(full_manifest_rows)

        # Discover ALL local Hive match directories FIRST so Hive map=X can supplement metadata
        # BEFORE freezing splits (never after — closes GPT R3 P0.1 & Opus R3 P0.2!).
        state_files = sorted(local_pro_dir.rglob("states.parquet"))
        all_pro_dirs = [sf.parent for sf in state_files]
        hive_map_by_mid: dict[str, str] = {}
        for d_scan in all_pro_dirs:
            hm, hmid = _parse_hive_match_dir(d_scan)
            if hm and hmid:
                hive_map_by_mid[_norm_match_id_val(hmid)] = hm

        # Build canonical frozen splits over the FULL release manifest FIRST!
        frozen_rec_by_mid: dict[str, MatchSplitRecord] = {}
        if full_manifest_rows:
            norm_full_rows: list[dict[str, Any]] = []
            for r in full_manifest_rows:
                mid_r = _norm_match_id_val(
                    r.get("match_id")
                    or r.get("demo_id")
                    or r.get("match_hash")
                    or r.get("match")
                    or ""
                )
                if not mid_r:
                    continue
                meta_j = pro_meta_join_index.get(mid_r, {})
                m_resolved = (
                    str(
                        r.get("map_name")
                        or r.get("map")
                        or meta_j.get("map_name")
                        or meta_j.get("map")
                        or hive_map_by_mid.get(mid_r)
                        or ""
                    )
                    .strip()
                    .lower()
                )
                if m_resolved in ("", "unknown") and not allow_unverified_pro_metadata:
                    raise ValueError(
                        f"Pro manifest row match_id={mid_r!r} has missing map_name! "
                        "Official `releases/1k/matches.parquet` omits `map` — pass "
                        "`--pro-metadata metadata/matches.parquet` so all maps (especially "
                        f"held-out {cfg.held_out_map!r}) are joined BEFORE freezing splits."
                    )
                norm_full_rows.append(
                    {
                        "match_id": mid_r,
                        "map_name": m_resolved or "unknown",
                        "hltv_url": str(
                            r.get("hltv_url") or meta_j.get("hltv_url") or ""
                        ).strip(),
                        "series_id": str(
                            r.get("series_id") or meta_j.get("series_id") or ""
                        ).strip(),
                        "split": str(r.get("split") or meta_j.get("split") or "").strip().lower(),
                        "release": str(
                            r.get("release") or meta_j.get("release") or "1k"
                        )
                        .strip()
                        .lower(),
                        "in_01k": bool(r.get("in_01k", meta_j.get("in_01k", False))),
                    }
                )
            if include_metadata_extras and pro_meta_rows:
                seen_full_mids = {str(x["match_id"]) for x in norm_full_rows}
                for rm in pro_meta_rows:
                    mid_m = _norm_match_id_val(
                        rm.get("match_id") or rm.get("demo_id") or rm.get("match_hash") or ""
                    )
                    if not mid_m or mid_m in seen_full_mids:
                        continue
                    seen_full_mids.add(mid_m)
                    m_res = (
                        str(
                            rm.get("map_name")
                            or rm.get("map")
                            or hive_map_by_mid.get(mid_m)
                            or ""
                        )
                        .strip()
                        .lower()
                    )
                    if m_res in ("", "unknown") and not allow_unverified_pro_metadata:
                        continue
                    norm_full_rows.append(
                        {
                            "match_id": mid_m,
                            "map_name": m_res or "unknown",
                            "hltv_url": str(rm.get("hltv_url") or "").strip(),
                            "series_id": str(rm.get("series_id") or "").strip(),
                            "split": str(rm.get("split") or "").strip().lower(),
                            "release": str(rm.get("release") or "10k").strip().lower(),
                            "in_01k": bool(rm.get("in_01k", False)),
                        }
                    )

            full_recs = build_series_disjoint_pro_splits(
                norm_full_rows,
                held_out_map=cfg.held_out_map,
                quarantined_series=cfg.quarantined_series_ids,
                require_known_maps=not allow_unverified_pro_metadata,
            )
            assert_zero_series_leakage(
                full_recs,
                held_out_map=cfg.held_out_map,
                quarantined_series=cfg.quarantined_series_ids,
            )
            for rec in full_recs:
                frozen_rec_by_mid[rec.match_id] = rec
            # Persist frozen split table so Stage 1 audio calibration joins exact canonical train!
            atomic_write_json(
                out_dir / "frozen_pro_splits.json",
                {
                    "held_out_map": cfg.held_out_map,
                    "quarantined_series_ids": list(cfg.quarantined_series_ids),
                    "records": {
                        r.match_id: {
                            "series_id": r.series_id,
                            "map_name": r.map_name,
                            "partition": r.partition,
                            "source_release": r.source_release,
                        }
                        for r in full_recs
                    },
                },
            )

        # Match local directories against frozen manifest BEFORE slicing `max_matches`!
        # When an authoritative `--pro-manifest` was supplied, skip unrequested extra folders
        # (e.g. 2,486 10K Dust2 dirs sharing HLTV series with 1K!) unless
        # `--include-metadata-extras` unified them into `frozen_rec_by_mid` above.
        local_recs: list[MatchSplitRecord] = []
        dir_by_id: dict[str, Path] = {}
        fallback_rows: list[dict[str, Any]] = []

        for d in all_pro_dirs:
            hive_map, hive_mid = _parse_hive_match_dir(d)
            meta_f = d / "meta.json"
            file_meta: dict[str, Any] = (
                json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.is_file() else {}
            )
            mid_cand = _norm_match_id_val(file_meta.get("match_id") or hive_mid or d.name)
            man_row = (
                pro_meta_index.get(mid_cand)
                or pro_meta_index.get(d.name)
                or pro_meta_join_index.get(mid_cand)
                or {}
            )
            mid = _norm_match_id_val(
                man_row.get("match_id") or man_row.get("demo_id") or mid_cand
            )

            if frozen_rec_by_mid:
                if mid not in frozen_rec_by_mid:
                    skipped_not_in_manifest += 1
                    continue
                rec = frozen_rec_by_mid[mid]
                if (
                    hive_map
                    and rec.map_name not in ("", "unknown")
                    and hive_map != rec.map_name
                ):
                    raise ValueError(
                        f"Map mismatch for match_id={mid!r}: manifest says {rec.map_name!r} "
                        f"but Hive path says {hive_map!r}!"
                    )
                dir_by_id[mid] = d
                local_recs.append(rec)
                continue

            dir_by_id[mid] = d
            # Fallback only when NO full manifest was supplied at all
            meta_j = pro_meta_join_index.get(mid, {})
            mname = (
                str(
                    man_row.get("map_name")
                    or man_row.get("map")
                    or meta_j.get("map_name")
                    or meta_j.get("map")
                    or file_meta.get("map_name")
                    or file_meta.get("map")
                    or hive_map
                    or ""
                )
                .strip()
                .lower()
            )
            hltv_url = str(
                man_row.get("hltv_url")
                or meta_j.get("hltv_url")
                or file_meta.get("hltv_url")
                or ""
            ).strip()
            sid = str(
                man_row.get("series_id")
                or meta_j.get("series_id")
                or file_meta.get("series_id")
                or ""
            ).strip()
            pub_split = str(
                man_row.get("split") or meta_j.get("split") or file_meta.get("split") or ""
            ).strip().lower()
            if not mname or (not sid and not hltv_url):
                if not allow_unverified_pro_metadata:
                    raise ValueError(
                        f"Missing authoritative map_name/series provenance for pro match dir {d}. "
                        "Supply --pro-manifest + --pro-metadata (or meta.json with map_name, "
                        "series_id/hltv_url, split), or pass --allow-unverified-pro-metadata."
                    )
                if not mname:
                    mname = "unknown"
                if not sid:
                    sid = mid.split("_")[0]
            fallback_rows.append(
                {
                    "match_id": mid,
                    "map_name": mname,
                    "hltv_url": hltv_url,
                    "series_id": sid,
                    "split": pub_split,
                    "release": str(
                        man_row.get("release")
                        or meta_j.get("release")
                        or file_meta.get("release")
                        or "1k"
                    ),
                }
            )

        if fallback_rows:
            fb_recs = build_series_disjoint_pro_splits(
                fallback_rows,
                held_out_map=cfg.held_out_map,
                quarantined_series=cfg.quarantined_series_ids,
                require_known_maps=not allow_unverified_pro_metadata,
            )
            local_recs.extend(fb_recs)

        # Round-robin across maps when `--max-matches` is set so pilots cover ALL maps evenly!
        if max_matches is not None and len(local_recs) > max_matches:
            by_map: dict[str, list[MatchSplitRecord]] = {}
            for rec_i in local_recs:
                by_map.setdefault(rec_i.map_name, []).append(rec_i)
            strat_recs: list[MatchSplitRecord] = []
            m_keys = sorted(by_map.keys())
            pos_m = 0
            while len(strat_recs) < max_matches:
                progressed = False
                for map_k in m_keys:
                    lst = by_map[map_k]
                    if pos_m < len(lst):
                        strat_recs.append(lst[pos_m])
                        progressed = True
                        if len(strat_recs) >= max_matches:
                            break
                if not progressed:
                    break
                pos_m += 1
            local_recs = strat_recs

        # Validate COMBINED records for zero series/Nuke leakage!
        assert_zero_series_leakage(
            local_recs,
            held_out_map=cfg.held_out_map,
            quarantined_series=cfg.quarantined_series_ids,
        )
        if skipped_not_in_manifest > 0:
            print(
                f"[prepare pro] matched {len(local_recs)} manifest matches "
                f"(skipped {skipped_not_in_manifest} extra non-manifest local match dirs).",
                flush=True,
            )

        for idx_m, rec in enumerate(local_recs):
            if rec.partition == "quarantine":
                continue
            if ("pro", rec.match_id) in done_matches:
                continue
            m_ctx = _get_map(rec.map_name)
            if m_ctx is None:
                continue
            mdir = dir_by_id[rec.match_id]
            rel_tag = rec.source_release.strip().lower().replace(".", "")
            src_ds = f"counterstrike_{rel_tag}" if rel_tag else "counterstrike_1k"
            rounds = load_counterstrike1k_match_parquets(
                mdir / "states.parquet",
                mdir / "actions.parquet",
                mdir / "events.parquet",
                map_name=rec.map_name,
                match_id=rec.match_id,
                source_dataset=src_ds,
                series_id=rec.series_id,
                step_hz=cfg.step_hz,
                smoke_max_duration_ticks=cfg.smoke_max_duration_ticks,
            )
            for rnd in rounds:
                manifest_entries.extend(
                    _save_round_both_povs(
                        rnd,
                        m_ctx,
                        cfg,
                        ac_model,
                        out_dir,
                        split_name=rec.partition,
                        domain="pro",
                        series_id=rec.series_id,
                        seed_base=10000 + idx_m * 100 + rnd.round_idx,
                        source_partition=f"pro_{rec.source_release}",
                    )
                )
            done_matches.add(("pro", rec.match_id))
            _flush(status="in_progress")
            if (idx_m + 1) % 10 == 0 or (idx_m + 1) == len(local_recs):
                print(
                    f"[prepare pro {idx_m + 1}/{len(local_recs)}] "
                    f"match={rec.match_id} map={rec.map_name} split={rec.partition} "
                    f"shards={len(manifest_entries)}",
                    flush=True,
                )

    # 2. CS2CD (recursive discovery under with_cheater_present/ & no_cheater_present/)
    if local_cs2cd_dir is not None and local_cs2cd_dir.is_dir():
        json_files = sorted(local_cs2cd_dir.rglob("*.json"))
        paired_files = [
            (jf, jf.with_suffix(".parquet"))
            for jf in json_files
            if jf.with_suffix(".parquet").is_file()
        ]
        if max_matches is not None:
            paired_files = paired_files[:max_matches]

        no_cheat_rows: list[dict[str, Any]] = []
        with_cheat_rows: list[dict[str, Any]] = []
        pair_by_key: dict[str, tuple[Path, Path]] = {}

        for jf, pf in paired_files:
            ann = extract_cs2cd_eval_annotations(jf, roster_ids=())
            parent_low = str(jf.parent).lower()
            dir_says_no = "no_cheater" in parent_low
            dir_says_yes = ("cheater" in parent_low) and (not dir_says_no)
            has_c = dir_says_yes or (len(ann.cheater_steamids) > 0)
            raw_mid = ann.match_id
            key = f"{'with_cheater' if has_c else 'no_cheater'}_{raw_mid}"
            if key in pair_by_key:
                raw_mid = f"{jf.parent.name}_{ann.match_id}"
                key = f"{'with_cheater' if has_c else 'no_cheater'}_{raw_mid}"
            pair_by_key[key] = (pf, jf)
            row_d = {"match_id": raw_mid, "map_name": ann.map_name}
            (with_cheat_rows if has_c else no_cheat_rows).append(row_d)

        cs2_recs = build_cs2cd_eval_splits(no_cheat_rows, with_cheat_rows)
        for idx_m, rec in enumerate(cs2_recs):
            if ("mm", rec.match_id) in done_matches:
                continue
            m_ctx = _get_map(rec.map_name)
            if m_ctx is None:
                continue
            pf, jf = pair_by_key[rec.match_id]
            rounds = load_cs2cd_match_json_and_parquet(
                pf,
                jf,
                match_id=rec.match_id,
                step_hz=cfg.step_hz,
                smoke_max_duration_ticks=cfg.smoke_max_duration_ticks,
            )
            if rounds:
                ann = extract_cs2cd_eval_annotations(
                    jf,
                    rounds[0].roster_ids,
                    match_id=rec.match_id,
                    partition=rec.source_release,
                )
                eval_annotations[rec.match_id] = {
                    "cheater_steamids": list(ann.cheater_steamids),
                    "cheater_slots": list(ann.cheater_slots),
                    "partition": ann.partition,
                    "map_name": rec.map_name,
                    "is_shared_map": bool(rec.is_shared_map),
                }
            for rnd in rounds:
                manifest_entries.extend(
                    _save_round_both_povs(
                        rnd,
                        m_ctx,
                        cfg,
                        ac_model,
                        out_dir,
                        split_name=rec.partition,
                        domain="mm",
                        series_id=rec.match_id,
                        seed_base=50000 + idx_m * 100 + rnd.round_idx,
                        source_partition=rec.source_release,
                    )
                )
            done_matches.add(("mm", rec.match_id))
            _flush(status="in_progress")
            if (idx_m + 1) % 10 == 0 or (idx_m + 1) == len(cs2_recs):
                print(
                    f"[prepare cs2cd {idx_m + 1}/{len(cs2_recs)}] "
                    f"match={rec.match_id} map={rec.map_name} split={rec.partition} "
                    f"shards={len(manifest_entries)}",
                    flush=True,
                )

    if not manifest_entries:
        raise RuntimeError(
            "Zero shards were produced! Check --local-pro-dir / --local-cs2cd-dir paths, "
            f"Parquet files, and maps (skipped={skipped_unsupported_maps})."
        )
    return _flush(status="complete")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare Path A frozen manifests & shards.")
    parser.add_argument("--config", type=str, default="configs/stage0.yaml")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--local-pro-dir", type=str, default=None)
    parser.add_argument("--pro-manifest", type=str, default=None)
    parser.add_argument("--pro-metadata", type=str, default=None)
    parser.add_argument("--local-cs2cd-dir", type=str, default=None)
    parser.add_argument("--acoustic-calibration", type=str, default=None)
    parser.add_argument("--pvs-cache-dir", type=str, default="data/pvs_cache")
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--allow-unverified-pro-metadata", action="store_true")
    parser.add_argument("--include-metadata-extras", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--rounds-per-split", type=int, default=6)
    args = parser.parse_args(argv)

    cfg = EAuditConfig.from_yaml(args.config) if Path(args.config).is_file() else EAuditConfig()
    out_dir = Path(args.out_dir)
    if args.synthetic_smoke:
        mp = prepare_synthetic_smoke_shards(out_dir, cfg, rounds_per_split=args.rounds_per_split)
    else:
        mp = prepare_real_local_shards(
            out_dir,
            cfg,
            local_pro_dir=Path(args.local_pro_dir) if args.local_pro_dir else None,
            local_cs2cd_dir=Path(args.local_cs2cd_dir) if args.local_cs2cd_dir else None,
            pvs_cache_dir=Path(args.pvs_cache_dir),
            pro_manifest_path=Path(args.pro_manifest) if args.pro_manifest else None,
            pro_metadata_path=Path(args.pro_metadata) if args.pro_metadata else None,
            acoustic_calibration_path=Path(args.acoustic_calibration)
            if args.acoustic_calibration
            else None,
            max_matches=args.max_matches,
            allow_unverified_pro_metadata=args.allow_unverified_pro_metadata,
            include_metadata_extras=args.include_metadata_extras,
            resume=not args.no_resume,
        )
    print(json.dumps({"manifest": str(mp)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
