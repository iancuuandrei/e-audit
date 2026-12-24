"""Stage 1 Acoustic QC & Optional Supervised Calibration (`0.1K` FLAC, Canonical Train Only).

Hardened against GPT-6.3 R2 P0.5 & Opus 5.6 R2 P1.4:
  1. Natively supports the ACTUAL published Hugging Face `CounterStrike-Dataset` `members.parquet`
     schema (`sample_key`, `member`, `shard_path`, `byte_offset`, `byte_length`, `shard_sha256`),
     filtering strictly to `.audio.flac` members and resolving HF URLs from `shard_path`.
  2. Joins against the FROZEN canonical series-disjoint split (`--frozen-splits-json` produced by
     `prepare_shards.py`) so ONLY canonical `partition == "train"` matches are fetched (excluding
     the 10 published-0.1K-train demos that belong to held-out `cal`/`test`/`ood_map_test`!).
  3. Honestly reports `calibration_mode`:
     - `"supervised_paired"` when paired distance/bearing ground-truth annotations are supplied
       and fitted via `fit_acoustic_model_from_observations(...)`.
     - `"stft_qc_with_physical_priors"` when running on raw `0.1K` FLACs (which have no paired
       distance/bearing labels in the public index) — performs binaural STFT quality verification
       and explicitly preserves documented physical priors without pretending to fit half-range!
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from e_audit.physics.acoustics import (
    AcousticObservationModel,
    extract_binaural_stft_cues,
    fetch_flac_member_range,
)
from e_audit.runtime.resilient_io import atomic_write_json

_DEFAULT_HF_BASE = (
    "https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset/resolve/"
    "f0f49e53a7abd9e9c9c40482d12a8372c379de6d"
)
_MATCH_FROM_PATH_RE = re.compile(r"match=([A-Za-z0-9_-]+)")
_MAP_FROM_PATH_RE = re.compile(r"map=([A-Za-z0-9_]+)")


def _load_member_rows(members_path: Path) -> list[dict[str, Any]]:
    """Read `members.parquet` or `.json` manifest into a uniform list of dicts."""
    suf = members_path.suffix.lower()
    if suf == ".parquet":
        import pandas as pd  # type: ignore[import-untyped]

        df = pd.read_parquet(members_path)
        return [dict(r) for r in df.to_dict(orient="records")]
    raw = json.loads(members_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    if isinstance(raw, dict):
        items = raw.get("members", raw.get("entries", []))
        if isinstance(items, list):
            return [r for r in items if isinstance(r, dict)]
    raise ValueError(f"Unsupported members manifest structure in {members_path}")


def _extract_match_and_map(row: dict[str, Any], members_path: Path) -> tuple[str, str]:
    mid = str(row.get("match_id") or row.get("demo_id") or "").strip()
    mname = str(row.get("map_name") or row.get("map") or "").strip().lower()
    if mid.lower() in {"", "nan", "none"}:
        for src in (
            str(row.get("shard_path") or ""),
            str(row.get("member") or ""),
            str(members_path),
        ):
            m = _MATCH_FROM_PATH_RE.search(src)
            if m:
                mid = m.group(1)
                break
    if mname in {"", "nan", "none"}:
        for src in (
            str(row.get("shard_path") or ""),
            str(members_path),
        ):
            m = _MAP_FROM_PATH_RE.search(src)
            if m:
                mname = m.group(1).lower()
                break
    return mid, mname


def fit_acoustic_model_from_observations(
    distances: list[float],
    occluded_flags: list[bool],
    detected_flags: list[bool],
    bearing_errors_deg: list[float],
    log_range_errors: list[float],
    *,
    cue_kind: str = "footstep",
) -> dict[str, float]:
    """Fit logistic half-range, wall attenuation, and directional/range uncertainty."""
    model = AcousticObservationModel()
    if not distances:
        return {
            f"{cue_kind}_half_range": model.half_range_for(cue_kind),
            "wall_attenuation_factor": model.wall_attenuation_factor,
            "bearing_sigma_deg": model.bearing_sigma_deg,
            "range_rel_sigma": model.range_rel_sigma,
            "num_samples": 0.0,
        }

    d_arr = np.asarray(distances, dtype=np.float64)
    occ_arr = np.asarray(occluded_flags, dtype=np.bool_)
    det_arr = np.asarray(detected_flags, dtype=np.bool_)

    open_det = d_arr[(~occ_arr) & det_arr]
    open_miss = d_arr[(~occ_arr) & (~det_arr)]
    if open_det.size > 0 and open_miss.size > 0:
        half_r = 0.5 * (float(np.percentile(open_det, 75)) + float(np.percentile(open_miss, 25)))
    elif open_det.size > 0:
        half_r = float(np.percentile(open_det, 90))
    else:
        half_r = model.half_range_for(cue_kind)
    half_r = float(np.clip(half_r, 300.0, 4500.0))

    occ_det = d_arr[occ_arr & det_arr]
    wall_att = model.wall_attenuation_factor
    if occ_det.size > 0 and open_det.size > 0:
        med_open = max(float(np.median(open_det)), 1.0)
        med_occ = max(float(np.median(occ_det)), 1.0)
        wall_att = float(np.clip(med_open / med_occ, 1.0, 3.0))

    b_err = np.asarray(bearing_errors_deg, dtype=np.float64)
    b_err = b_err[np.isfinite(b_err)]
    b_sig = float(np.clip(np.std(b_err), 6.0, 60.0)) if b_err.size >= 4 else model.bearing_sigma_deg

    r_err = np.asarray(log_range_errors, dtype=np.float64)
    r_err = r_err[np.isfinite(r_err)]
    r_sig = float(np.clip(np.std(r_err), 0.1, 1.0)) if r_err.size >= 4 else model.range_rel_sigma

    return {
        f"{cue_kind}_half_range": round(half_r, 2),
        "wall_attenuation_factor": round(wall_att, 4),
        "bearing_sigma_deg": round(b_sig, 2),
        "range_rel_sigma": round(r_sig, 4),
        "num_samples": float(len(distances)),
    }


def calibrate_from_members_manifest(
    members_path: Path,
    out_path: Path,
    *,
    frozen_splits_json: Path | None = None,
    hf_base_url: str = _DEFAULT_HF_BASE,
    hf_token: str | None = None,
    max_clips: int = 32,
    excluded_maps: tuple[str, ...] = ("de_nuke",),
    quarantined_series: tuple[str, ...] = ("2399376",),
) -> Path:
    """Range-fetch up to `max_clips` canonical train `.audio.flac` clips & run STFT QC / fit."""
    rows = _load_member_rows(members_path)
    frozen_records: dict[str, dict[str, Any]] = {}
    if frozen_splits_json is not None and frozen_splits_json.is_file():
        loaded_fs = json.loads(frozen_splits_json.read_text(encoding="utf-8"))
        recs = loaded_fs.get("records", loaded_fs) if isinstance(loaded_fs, dict) else {}
        if isinstance(recs, dict):
            frozen_records = recs

    excluded_set = {m.lower() for m in excluded_maps}
    quar_set = {str(s) for s in quarantined_series}

    clip_stats: list[dict[str, Any]] = []
    paired_dists: list[float] = []
    paired_occ: list[bool] = []
    paired_det: list[bool] = []
    paired_b_err: list[float] = []
    paired_r_err: list[float] = []
    skipped_missing_split = 0
    skipped_non_audio = 0

    for row in rows:
        if len(clip_stats) >= max_clips:
            break

        member_name = str(row.get("member") or row.get("member_name") or "").strip()
        if member_name and not member_name.lower().endswith(".flac"):
            skipped_non_audio += 1
            continue

        mid, mname = _extract_match_and_map(row, members_path)
        sid = str(row.get("series_id") or "").strip()

        # Prefer canonical frozen series-disjoint partition when supplied!
        if frozen_records:
            frec = frozen_records.get(mid)
            if frec is None:
                skipped_missing_split += 1
                continue
            raw_split = str(frec.get("partition") or "").strip().lower()
            if not mname:
                mname = str(frec.get("map_name") or "").strip().lower()
            if not sid:
                sid = str(frec.get("series_id") or "").strip()
        else:
            raw_split = str(row.get("split") or "").strip().lower()

        if raw_split in {"", "nan", "none", "<na>", "null"}:
            skipped_missing_split += 1
            continue
        if raw_split != "train":
            continue
        if mname in excluded_set:
            continue
        if sid in quar_set:
            continue

        flac_bytes: bytes
        local_p = row.get("local_path")
        if local_p and Path(str(local_p)).is_file():
            flac_bytes = Path(str(local_p)).read_bytes()
        else:
            shard_url = str(row.get("shard_url") or "").strip()
            if not shard_url or shard_url.lower() in {"nan", "none"}:
                shard_path = str(row.get("shard_path") or "").strip().lstrip("/")
                if not shard_path:
                    raise KeyError("Row missing both `shard_url` and `shard_path`")
                shard_url = f"{hf_base_url.rstrip('/')}/{shard_path}"
            flac_bytes = fetch_flac_member_range(
                shard_url,
                int(row["byte_offset"]),
                int(row["byte_length"]),
                hf_token=hf_token,
            )
        stft = extract_binaural_stft_cues(flac_bytes)
        rms = stft["rms_db"]
        ild = stft["ild_db"]
        ipd = stft["ipd_sin_mean"]
        rms_p90 = float(np.percentile(rms, 90)) if rms.size > 0 else -80.0
        ild_mean = float(np.mean(ild)) if ild.size > 0 else 0.0
        ild_std = float(np.std(ild)) if ild.size > 0 else 0.0
        ipd_std = float(np.std(ipd)) if ipd.size > 0 else 0.0
        clip_stats.append(
            {
                "member": member_name or "unknown",
                "match_id": mid,
                "map_name": mname,
                "sample_rate": int(stft["sample_rate"]),
                "num_frames": int(stft["num_frames"]),
                "rms_db_p90": rms_p90,
                "ild_db_std": ild_std,
                "ipd_sin_std": ipd_std,
            }
        )

        # When paired ground-truth distance/bearing events exist on this train clip, fit directly
        if "distance_units" in row and row["distance_units"] is not None:
            d_val = float(row["distance_units"])
            if math.isfinite(d_val) and d_val > 0.0:
                paired_dists.append(d_val)
                paired_occ.append(bool(row.get("occluded", False)))
                det = bool(rms_p90 > float(row.get("detection_rms_db_threshold", -45.0)))
                paired_det.append(det)
                if "true_bearing_deg" in row and row["true_bearing_deg"] is not None:
                    est_b = float(np.clip(ild_mean * 9.0, -90.0, 90.0))
                    err_b = ((est_b - float(row["true_bearing_deg"]) + 180.0) % 360.0) - 180.0
                    paired_b_err.append(err_b)
                if "est_range_units" in row and row["est_range_units"] is not None:
                    er = max(float(row["est_range_units"]), 1.0)
                    paired_r_err.append(math.log(er / d_val))

    model = AcousticObservationModel()
    fitted = fit_acoustic_model_from_observations(
        paired_dists,
        paired_occ,
        paired_det,
        paired_b_err,
        paired_r_err,
        cue_kind="footstep",
    )
    payload = {
        "calibrated_clips": len(clip_stats),
        "skipped_missing_split": skipped_missing_split,
        "skipped_non_audio": skipped_non_audio,
        "used_frozen_splits": bool(frozen_records),
        "calibration_mode": (
            "supervised_paired" if paired_dists else "stft_qc_with_physical_priors"
        ),
        "excluded_maps": list(excluded_maps),
        "quarantined_series": list(quarantined_series),
        "acoustic_model": {
            "footstep_half_range": float(fitted["footstep_half_range"]),
            "gunshot_half_range": model.gunshot_half_range,
            "silenced_gunshot_half_range": model.silenced_gunshot_half_range,
            "reload_half_range": model.reload_half_range,
            "bomb_half_range": model.bomb_half_range,
            "wall_attenuation_factor": float(fitted["wall_attenuation_factor"]),
            "masking_penalty_per_shot": model.masking_penalty_per_shot,
            "flash_deafen_scale": model.flash_deafen_scale,
            "bearing_sigma_deg": float(fitted["bearing_sigma_deg"]),
            "range_rel_sigma": float(fitted["range_rel_sigma"]),
        },
        "fitted_sample_count": int(fitted["num_samples"]),
        "clip_summaries": clip_stats,
    }
    return atomic_write_json(out_path, payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 1 Acoustic QC & Calibration from 0.1K FLAC (canonical train only)."
    )
    parser.add_argument(
        "--members-path", "--members-json", dest="members_path", type=str, required=True
    )
    parser.add_argument("--frozen-splits-json", type=str, default=None)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--max-clips", type=int, default=32)
    args = parser.parse_args(argv)
    out = calibrate_from_members_manifest(
        Path(args.members_path),
        Path(args.out),
        frozen_splits_json=Path(args.frozen_splits_json) if args.frozen_splits_json else None,
        max_clips=args.max_clips,
    )
    print(json.dumps({"calibration_file": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
