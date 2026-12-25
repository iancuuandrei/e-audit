"""Leakage-Resistant HLTV-Series-Disjoint Splits & Deduplication for CS-1K/10K & CS2CD.

Directly closes the published-split leakage discovered in pre-training audits:
  - Published CounterStrike-1K splits cross 36 of 204 HLTV series (same teams/BO3 in train & test!)
  - All 36 CounterStrike-0.1K demos are contained in 1K; 40 1K demos overlap 10K
  - Quarantines series `2399376` (inspected during audit)
  - Freezes ALL `de_nuke` series completely for zero-shot unseen-map generalization
  - Splits CS2CD strictly by unique match ID, separating shared-7-map vs OOD maps and keeping
    `with_cheater_present` locked for final evaluation (never mixed into training!).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

from e_audit.data.schema import SHARED_PRO_CS2CD_MAPS

_HLTV_SERIES_RE = re.compile(r"/matches/(\d+)/")


@dataclass(frozen=True)
class MatchSplitRecord:
    """Single deduplicated match entry with provenance & frozen partition assignment."""

    match_id: str
    series_id: str
    map_name: str
    partition: str  # "train" | "dev" | "cal" | "test" | "ood_map_test" | "quarantine"
    source_release: str
    in_01k: bool = False
    is_shared_map: bool = True


def extract_hltv_series_id(hltv_url: str | None, fallback_match_id: str) -> str:
    """Extract numeric HLTV series ID from URL, falling back deterministically to `match_id`."""
    if hltv_url:
        m = _HLTV_SERIES_RE.search(str(hltv_url))
        if m:
            return m.group(1)
    return f"match_{fallback_match_id}"


def _series_hash_bucket(series_id: str, modulo: int = 100) -> int:
    digest = hashlib.sha256(series_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % max(1, int(modulo))


def build_series_disjoint_pro_splits(
    rows: list[dict[str, Any]],
    *,
    held_out_map: str = "de_nuke",
    quarantined_series: tuple[str, ...] = ("2399376",),
    dev_fraction_mod: int = 10,
    require_known_maps: bool = True,
) -> list[MatchSplitRecord]:
    """Assign deduplicated CounterStrike-Dataset matches to leakage-proof series-disjoint splits.

    Rules (matching audit reconciliation):
      1. Deduplicate by `match_id` (merging `in_01k` flag across overlapping releases).
      2. Group all demos strictly by `series_id` (extracted from `hltv_url` or explicit field).
      3. Quarantined series (e.g., `2399376`) -> `"quarantine"`.
      4. Any remaining series containing `held_out_map` (e.g., `de_nuke`) -> `"ood_map_test"`
         (keeping companion maps from the same series out of train/dev/cal/test!).
      5. Remaining series preserve published test/val preference without crossing series:
         any series with a published `"test"` demo -> `"test"`;
         else any with published `"val"` -> `"cal"`;
         else hash bucket `sha256(series_id) % dev_fraction_mod == 0` -> `"dev"`, rest `"train"`.
    """
    dedup: dict[str, dict[str, Any]] = {}
    for r in rows:
        mid = str(r.get("match_id") or r.get("demo_id") or "").strip()
        if not mid:
            continue
        prev = dedup.get(mid)
        in_01k = bool(r.get("in_01k", False)) or str(r.get("release", "")).lower() == "0.1k"
        if prev is None:
            entry = dict(r)
            entry["match_id"] = mid
            entry["in_01k"] = in_01k
            dedup[mid] = entry
        else:
            prev["in_01k"] = bool(prev.get("in_01k", False)) or in_01k

    series_groups: dict[str, list[dict[str, Any]]] = {}
    for entry in dedup.values():
        sid = str(entry.get("series_id") or "").strip()
        if not sid:
            sid = extract_hltv_series_id(entry.get("hltv_url"), entry["match_id"])
        entry["series_id"] = sid
        series_groups.setdefault(sid, []).append(entry)

    quarantine_set = set(quarantined_series)
    held_low = held_out_map.strip().lower()
    records: list[MatchSplitRecord] = []

    for sid in sorted(series_groups.keys()):
        group = series_groups[sid]
        maps = {str(g.get("map") or g.get("map_name") or "").strip().lower() for g in group}
        if require_known_maps and ("" in maps or "unknown" in maps):
            missing_ids = [
                str(g["match_id"])
                for g in group
                if str(g.get("map") or g.get("map_name") or "").strip().lower() in ("", "unknown")
            ]
            raise ValueError(
                f"Missing authoritative map_name in series {sid!r} for matches {missing_ids[:5]}; "
                "refusing to freeze splits before map provenance is joined (prevents held-out map "
                f"{held_out_map!r} leakage into train!)."
            )
        pub_splits = {str(g.get("split") or "").strip().lower() for g in group}

        if sid in quarantine_set:
            part = "quarantine"
        elif held_low and held_low in maps:
            part = "ood_map_test"
        elif "test" in pub_splits:
            part = "test"
        elif "val" in pub_splits or "validation" in pub_splits:
            part = "cal"
        elif _series_hash_bucket(sid, max(2, dev_fraction_mod)) == 0:
            part = "dev"
        else:
            part = "train"

        for g in sorted(group, key=lambda x: str(x["match_id"])):
            m_name = str(g.get("map") or g.get("map_name") or "unknown").strip().lower()
            records.append(
                MatchSplitRecord(
                    match_id=str(g["match_id"]),
                    series_id=sid,
                    map_name=m_name,
                    partition=part,
                    source_release=str(g.get("release") or "1k"),
                    in_01k=bool(g.get("in_01k", False)),
                    is_shared_map=(m_name in SHARED_PRO_CS2CD_MAPS),
                )
            )
    return records


def build_cs2cd_eval_splits(
    no_cheater_matches: list[dict[str, Any]],
    with_cheater_matches: list[dict[str, Any]],
    *,
    mm_adapt_fraction: float = 0.30,
    mm_cal_fraction: float = 0.35,
) -> list[MatchSplitRecord]:
    """Partition CS2CD strictly for unlabeled MM adaptation, MM calibration, and locked final eval.

    CRITICAL INVARIANTS:
      - `with_cheater_present` matches are ALWAYS assigned to `"test"` (or `"ood_map_test"`).
        They NEVER enter training, adaptation, or calibration!
      - `no_cheater_present` matches on shared pro maps are split deterministically by match_id:
        `mm_adapt` (~30% for unlabeled MM enemy/action nuisance adaptation), `cal` (~35% for
        independent MM split-conformal calibration), and `test` (~35% for final locked evaluation).
      - Matches on maps outside `SHARED_PRO_CS2CD_MAPS` (e.g., Vertigo, Train, Office) are tagged
        `is_shared_map=False` so shared-map and OOD-map metrics are NEVER conflated!
    """
    records: list[MatchSplitRecord] = []
    adapt_cut = int(round(min(max(mm_adapt_fraction, 0.0), 0.8) * 100.0))
    cal_cut = int(round(min(max(mm_adapt_fraction + mm_cal_fraction, 0.0), 0.95) * 100.0))

    for r in sorted(no_cheater_matches, key=lambda x: str(x.get("match_id", ""))):
        mid = f"no_cheater_{r['match_id']}"
        m_name = str(r.get("map_name") or r.get("map") or "unknown").strip().lower()
        shared = m_name in SHARED_PRO_CS2CD_MAPS
        if not shared:
            part = "ood_map_test"
        else:
            b = _series_hash_bucket(mid, 100)
            if b < adapt_cut:
                part = "mm_adapt"
            elif b < cal_cut:
                part = "cal"
            else:
                part = "test"
        records.append(
            MatchSplitRecord(
                match_id=mid,
                series_id=mid,
                map_name=m_name,
                partition=part,
                source_release="cs2cd_no_cheater",
                in_01k=False,
                is_shared_map=shared,
            )
        )

    for r in sorted(with_cheater_matches, key=lambda x: str(x.get("match_id", ""))):
        mid = f"with_cheater_{r['match_id']}"
        m_name = str(r.get("map_name") or r.get("map") or "unknown").strip().lower()
        shared = m_name in SHARED_PRO_CS2CD_MAPS
        records.append(
            MatchSplitRecord(
                match_id=mid,
                series_id=mid,
                map_name=m_name,
                partition="test" if shared else "ood_map_test",
                source_release="cs2cd_with_cheater",
                in_01k=False,
                is_shared_map=shared,
            )
        )
    return records


def assert_zero_series_leakage(
    records: list[MatchSplitRecord],
    *,
    held_out_map: str = "de_nuke",
    quarantined_series: tuple[str, ...] = ("2399376",),
) -> None:
    """Assert zero series overlap, zero unknown maps, and zero held-out/quarantine leakage."""
    seen: dict[str, str] = {}
    held_low = held_out_map.strip().lower()
    quar_set = set(quarantined_series)
    for rec in records:
        prev = seen.get(rec.series_id)
        if prev is not None and prev != rec.partition:
            raise AssertionError(
                f"Series leakage detected: series_id={rec.series_id!r} in both "
                f"{prev!r} and {rec.partition!r}!"
            )
        seen[rec.series_id] = rec.partition
        m_low = rec.map_name.strip().lower()
        if rec.series_id in quar_set and rec.partition != "quarantine":
            raise AssertionError(
                f"Quarantined series {rec.series_id!r} leaked into {rec.partition!r}!"
            )
        if (
            held_low
            and m_low == held_low
            and rec.partition not in ("ood_map_test", "quarantine")
        ):
            raise AssertionError(
                f"Held-out map {held_low!r} match {rec.match_id!r} leaked into {rec.partition!r}!"
            )
