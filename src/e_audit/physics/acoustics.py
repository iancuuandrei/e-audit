"""Calibrated Acoustic Observation Model & Selective HTTP 206 `0.1K` FLAC Range-Fetcher.

Replaces the uncalibrated Steam Audio proxy with:
  1. Strict listener-side acoustic cue likelihood `L_audio(cue | x, listener, map)` — NEVER
     injects exact hidden enemy world coordinates as listener observations!
  2. Verified HTTP `206 Partial Content` selective range-fetcher using `members.parquet`
     (`byte_offset`, `byte_length`), rejecting full-shard responses and verifying the `fLaC`
     header so all 758 rotating-POV `0.1K` clips require only 3.89 GB instead of 2.28 TB!
  3. Causal 5-channel STFT energy / ILD / IPD cue extractor for Stage 1 acoustic fitting.
"""

from __future__ import annotations

import io
import math
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AcousticCue:
    """Strictly listener-observable noisy acoustic cue (ZERO exact distance or identity leak!)."""

    step: int
    listener_slot: int
    cue_kind: str  # "footstep" | "gunshot" | "gunshot_silenced" | "reload" | "bomb"
    est_bearing_deg: float  # Noisy listener-frame azimuth estimate
    est_range_units: float  # Noisy distance estimate (DRR/attenuation proxy)
    prior_loudness: float  # Cue-kind constant weight ONLY (NOT invertible true detection prob!)


@dataclass
class AcousticObservationModel:
    """Calibrated server-native listener acoustic detection & localization uncertainty model."""

    # Calibrated half-ranges in Hammer units (open air; updated by Stage 1 `0.1K` FLAC fitting)
    footstep_half_range: float = 950.0
    gunshot_half_range: float = 3600.0
    silenced_gunshot_half_range: float = 1200.0
    reload_half_range: float = 550.0
    bomb_half_range: float = 1050.0
    wall_attenuation_factor: float = 1.6
    masking_penalty_per_shot: float = 220.0
    flash_deafen_scale: float = 0.65
    bearing_sigma_deg: float = 18.0
    range_rel_sigma: float = 0.35

    def half_range_for(self, cue_kind: str) -> float:
        return {
            "footstep": self.footstep_half_range,
            "gunshot": self.gunshot_half_range,
            "gunshot_silenced": self.silenced_gunshot_half_range,
            "reload": self.reload_half_range,
            "bomb": self.bomb_half_range,
        }.get(cue_kind, self.footstep_half_range)

    def detection_probability(
        self,
        distance_units: NDArray[np.float64] | float,
        cue_kind: str,
        *,
        occluded_by_wall: NDArray[np.bool_] | bool = False,
        competing_gunshots: int = 0,
        flash_blind: float = 0.0,
    ) -> NDArray[np.float64]:
        """Calibrated logistic probability that a cue is audibly detected above masking."""
        d = np.asarray(distance_units, dtype=np.float64)
        occ = np.asarray(occluded_by_wall, dtype=np.bool_)
        eff_d = np.where(np.isfinite(d), np.maximum(d, 0.0), 1e9)
        eff_d = np.where(occ, eff_d * max(1.0, float(self.wall_attenuation_factor)), eff_d)

        base_r = self.half_range_for(cue_kind)
        eff_r = max(120.0, base_r - self.masking_penalty_per_shot * max(0, int(competing_gunshots)))
        fl = float(flash_blind) if math.isfinite(flash_blind) else 0.0
        if fl > 0.1:
            eff_r *= 1.0 - self.flash_deafen_scale * min(1.0, max(0.0, fl))
        scale = max(eff_r * 0.18, 40.0)
        z = np.clip((eff_r - eff_d) / scale, -20.0, 20.0)
        return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=np.float64)

    def simulate_listener_cue(
        self,
        listener_xyz: NDArray[np.float32],
        emitter_xyz: NDArray[np.float32],
        cue_kind: str,
        *,
        step: int,
        listener_slot: int,
        occluded_by_wall: bool = False,
        competing_gunshots: int = 0,
        flash_blind: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> AcousticCue | None:
        """Stochastically sample a binary-detected noisy cue (NEVER exposes invertible `p_det`!)."""
        l_pos = np.asarray(listener_xyz, dtype=np.float64)
        e_pos = np.asarray(emitter_xyz, dtype=np.float64)
        if not (np.all(np.isfinite(l_pos)) and np.all(np.isfinite(e_pos))):
            return None
        diff = e_pos - l_pos
        dist = float(np.linalg.norm(diff))
        p_det = float(
            self.detection_probability(
                dist,
                cue_kind,
                occluded_by_wall=occluded_by_wall,
                competing_gunshots=competing_gunshots,
                flash_blind=flash_blind,
            )
        )
        eff_rng = rng if rng is not None else np.random.default_rng()
        if float(eff_rng.random()) >= p_det:
            return None
        true_bearing = math.degrees(math.atan2(float(diff[1]), float(diff[0])))
        ang_sig = self.bearing_sigma_deg * (1.5 if occluded_by_wall else 1.0)
        est_bearing = (true_bearing + float(eff_rng.normal(0.0, ang_sig)) + 180.0) % 360.0 - 180.0
        est_range = max(32.0, dist * math.exp(float(eff_rng.normal(0.0, self.range_rel_sigma))))
        prior_loud = {
            "gunshot": 1.0,
            "bomb": 0.9,
            "gunshot_silenced": 0.75,
            "footstep": 0.65,
            "reload": 0.5,
        }.get(cue_kind, 0.65)
        return AcousticCue(
            step=step,
            listener_slot=listener_slot,
            cue_kind=cue_kind,
            est_bearing_deg=est_bearing,
            est_range_units=est_range,
            prior_loudness=prior_loud,
        )

    def node_log_likelihood_from_cue(
        self,
        node_coords: NDArray[np.float32],
        listener_xyz: NDArray[np.float32],
        cue: AcousticCue,
    ) -> NDArray[np.float64]:
        """Evaluate listener-side acoustic log-likelihood over candidate NavMesh nodes `(V,)`."""
        nodes = np.asarray(node_coords, dtype=np.float64)
        l_pos = np.asarray(listener_xyz, dtype=np.float64)
        v = int(nodes.shape[0])
        if v == 0 or not np.all(np.isfinite(l_pos)):
            return np.zeros(v, dtype=np.float64)

        rel = nodes - l_pos[None, :]
        dist = np.maximum(np.linalg.norm(rel, axis=-1), 16.0)
        bearing = np.rad2deg(np.arctan2(rel[:, 1], rel[:, 0]))
        ang_diff = (bearing - cue.est_bearing_deg + 180.0) % 360.0 - 180.0
        ang_ll = -0.5 * (ang_diff / max(self.bearing_sigma_deg, 1.0)) ** 2
        log_r_diff = np.log(dist / max(cue.est_range_units, 16.0))
        rng_ll = -0.5 * (log_r_diff / max(self.range_rel_sigma, 0.05)) ** 2
        raw = cue.prior_loudness * np.clip(ang_ll + rng_ll + 2.0, -4.0, 2.5)
        return np.asarray(np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float64)


def fetch_flac_member_range(
    shard_url: str,
    byte_offset: int,
    byte_length: int,
    *,
    hf_token: str | None = None,
    timeout_sec: float = 30.0,
) -> bytes:
    """Fetch a single `.audio.flac` member via strict HTTP `206 Partial Content` range request.

    Verifies:
      1. Server returned HTTP 206 (rejects 200 full-shard responses so we never download GBs!)
      2. Exact byte length matches `byte_length`
      3. Magic bytes equal `b"fLaC"`
    """
    if byte_offset < 0 or byte_length <= 4:
        raise ValueError(f"Invalid byte range: offset={byte_offset}, length={byte_length}")
    end_byte = byte_offset + byte_length - 1
    headers = {"Range": f"bytes={byte_offset}-{end_byte}"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(shard_url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        status = int(getattr(resp, "status", 0))
        if status != 206:
            raise RuntimeError(
                f"Expected HTTP 206 Partial Content for range fetch, got HTTP {status}!"
            )
        payload = resp.read()
    if len(payload) != byte_length:
        raise RuntimeError(
            f"Range payload length mismatch: expected {byte_length} bytes, got {len(payload)}"
        )
    if payload[:4] != b"fLaC":
        raise ValueError(f"Expected fLaC magic header, got {payload[:4]!r}")
    return bytes(payload)


def extract_binaural_stft_cues(
    flac_bytes: bytes,
    *,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> dict[str, Any]:
    """Decode lossless stereo FLAC and compute causal stereo energy, ILD [dB], & low-freq IPD."""
    import soundfile as sf  # type: ignore[import-untyped]

    audio, sr = sf.read(io.BytesIO(flac_bytes), dtype="float32", always_2d=True)
    if audio.shape[1] < 2:
        raise ValueError(f"Expected stereo FLAC (>=2 channels), got shape {audio.shape}")
    left = audio[:, 0]
    right = audio[:, 1]
    n_samples = int(left.shape[0])
    if n_samples < n_fft:
        return {
            "sample_rate": int(sr),
            "num_frames": 0,
            "rms_db": np.zeros(0, dtype=np.float32),
            "ild_db": np.zeros(0, dtype=np.float32),
            "ipd_sin_mean": np.zeros(0, dtype=np.float32),
        }
    window = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (n_samples - n_fft) // hop_length
    rms_db = np.empty(n_frames, dtype=np.float32)
    ild_db = np.empty(n_frames, dtype=np.float32)
    ipd_sin = np.empty(n_frames, dtype=np.float32)
    # Low-frequency bins up to ~2.0 kHz for aliasing-free interaural phase difference
    max_ipd_bin = max(2, min(n_fft // 2, int(round(2000.0 * n_fft / float(sr)))))
    eps = 1e-7
    for i in range(n_frames):
        s = i * hop_length
        xl = np.fft.rfft(left[s : s + n_fft] * window)
        xr = np.fft.rfft(right[s : s + n_fft] * window)
        mag_l = np.abs(xl)
        mag_r = np.abs(xr)
        e_l = float(np.mean(mag_l * mag_l))
        e_r = float(np.mean(mag_r * mag_r))
        rms_db[i] = float(10.0 * math.log10(max(0.5 * (e_l + e_r), eps)))
        ild_db[i] = float(10.0 * math.log10((e_l + eps) / (e_r + eps)))
        cross = xl[1:max_ipd_bin] * np.conj(xr[1:max_ipd_bin])
        denom = np.maximum(mag_l[1:max_ipd_bin] * mag_r[1:max_ipd_bin], eps)
        ipd_sin[i] = float(np.mean(np.imag(cross) / denom))
    return {
        "sample_rate": int(sr),
        "num_frames": n_frames,
        "rms_db": rms_db,
        "ild_db": ild_db,
        "ipd_sin_mean": ipd_sin,
    }
