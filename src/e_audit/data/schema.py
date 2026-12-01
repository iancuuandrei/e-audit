"""Unified Canonical Round Schema spanning CounterStrike-1K (HLTV pros) & CS2CD (VAC-banned)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

SOURCE_UNIT_TO_METERS: float = 0.0254

CS2_MAPS: tuple[str, ...] = (
    "de_ancient",
    "de_anubis",
    "de_cache",
    "de_dust2",
    "de_inferno",
    "de_mirage",
    "de_nuke",
    "de_overpass",
)


@dataclass
class CanonicalRound:
    """Identical 10-player server-telemetry representation for both CounterStrike-1K & CS2CD."""

    source_dataset: str                    # "counterstrike_1k" | "cs2cd" | "synthetic"
    match_id: str
    round_idx: int
    map_name: str
    step_hz: int                           # Default 8 Hz
    ticks: NDArray[np.int64]               # (T,) 64 Hz server ticks
    positions: NDArray[np.float32]         # (T, 10, 3) Hammer units
    velocities: NDArray[np.float32]        # (T, 10, 3) Hammer units/s
    yaws_deg: NDArray[np.float32]          # (T, 10)
    pitches_deg: NDArray[np.float32]       # (T, 10)
    alive: NDArray[np.bool_]               # (T, 10)
    team_num: NDArray[np.int8]             # (10,) 2=T, 3=CT
    flash_duration: NDArray[np.float32]    # (T, 10)
    is_walking: NDArray[np.bool_]          # (T, 10)
    is_firing: NDArray[np.bool_]           # (T, 10)
    is_footstep: NDArray[np.bool_]         # (T, 10)
    smoke_centers: list[NDArray[np.float32]]  # Length T; each (S_t, 3) active smoke clouds
    cheater_slots: tuple[int, ...] = ()    # Verified cheater indices in 0..9 (empty for HLTV pros)

    @property
    def num_steps(self) -> int:
        return int(self.ticks.shape[0])


def infer_deterministic_footsteps(
    velocities: NDArray[np.float32],
    alive: NDArray[np.bool_],
    is_walking: NDArray[np.bool_],
    *,
    speed_threshold: float = 135.0,
) -> NDArray[np.bool_]:
    """Deterministic CS2 footstep detector ensuring exact parity between CS-1K and CS2CD.

    CS2 emits audible running footsteps when an alive, grounded, non-shift-walking player moves
    above ~135 Hammer units/s. Validated offline against CounterStrike-0.1K audio.flac & CS2CD.
    """
    horiz_speed = np.hypot(velocities[..., 0], velocities[..., 1])
    return np.asarray(alive & (~is_walking) & (horiz_speed > speed_threshold), dtype=np.bool_)
