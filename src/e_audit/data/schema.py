"""Unified Canonical Round Schema spanning CounterStrike-1K (HLTV pros) & CS2CD (VAC-banned).

Verified live against `CS2CD` (222 Parquet columns) and `ArnieRamesh/CounterStrike-Dataset`
(`actions_states.py`, `events.py`, `visibility.py`), sharing Valve's exact `item_def_idx`.
"""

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

# Canonical weapon classes: 0=primary_rifle/smg, 1=pistol, 2=sniper, 3=knife, 4=grenade, 5=c4
WEAPON_CLASS_PRIMARY: int = 0
WEAPON_CLASS_PISTOL: int = 1
WEAPON_CLASS_SNIPER: int = 2
WEAPON_CLASS_KNIFE: int = 3
WEAPON_CLASS_GRENADE: int = 4
WEAPON_CLASS_C4: int = 5

# Exact Valve item_def_idx for silenced weapons (1,200 HU vs >4,000 HU unsilenced!)
SILENCED_WEAPON_IDS: frozenset[int] = frozenset({23, 60, 61})  # MP5-SD, M4A1-S, USP-S
SNIPER_WEAPON_IDS: frozenset[int] = frozenset({9, 11, 38, 40})  # AWP, G3SG1, SCAR-20, SSG08
PISTOL_WEAPON_IDS: frozenset[int] = frozenset({1, 2, 3, 4, 30, 31, 32, 36, 61, 63, 64})
GRENADE_WEAPON_IDS: frozenset[int] = frozenset({43, 44, 45, 46, 47, 48})
KNIFE_WEAPON_IDS: frozenset[int] = frozenset({42, 59})  # plus any item_def_idx >= 500


def classify_weapon_id(item_def_idx: int) -> int:
    """Map exact Valve `item_def_idx` to canonical weapon class in 0..5."""
    if item_def_idx == 49:
        return WEAPON_CLASS_C4
    if item_def_idx in GRENADE_WEAPON_IDS:
        return WEAPON_CLASS_GRENADE
    if item_def_idx in KNIFE_WEAPON_IDS or item_def_idx >= 500:
        return WEAPON_CLASS_KNIFE
    if item_def_idx in SNIPER_WEAPON_IDS:
        return WEAPON_CLASS_SNIPER
    if item_def_idx in PISTOL_WEAPON_IDS:
        return WEAPON_CLASS_PISTOL
    return WEAPON_CLASS_PRIMARY


def classify_weapon_name(name: str) -> tuple[int, bool]:
    """Map CS2 `active_weapon_name` string to `(weapon_class, is_silenced)`."""
    low = name.lower()
    is_silenced = (
        ("silencer" in low)
        or ("m4a1_s" in low)
        or ("m4a1-s" in low)
        or ("usp_s" in low)
        or ("usp-s" in low)
        or ("mp5sd" in low)
        or ("mp5-sd" in low)
    )
    if "c4" in low:
        return WEAPON_CLASS_C4, False
    if any(g in low for g in ("flash", "hegrenade", "smoke", "molotov", "incgrenade", "decoy")):
        return WEAPON_CLASS_GRENADE, False
    if "knife" in low or "bayonet" in low or "karambit" in low or "dagger" in low:
        return WEAPON_CLASS_KNIFE, False
    if any(s in low for s in ("awp", "ssg08", "scar20", "g3sg1")):
        return WEAPON_CLASS_SNIPER, False
    pistols = (
        "glock", "usp", "hkp2000", "p250", "deagle",
        "tec9", "fiveseven", "cz75", "elite", "revolver",
    )
    if any(p in low for p in pistols):
        return WEAPON_CLASS_PISTOL, is_silenced
    return WEAPON_CLASS_PRIMARY, is_silenced


def compute_vulnerability_weights(
    weapon_class: NDArray[np.int8] | None,
    is_reloading: NDArray[np.bool_] | None,
    steps: int,
    num_players: int = 10,
) -> NDArray[np.float32]:
    """Compute per-tick tactical vulnerability kappa(u_t) for DMA-radar hazard scoring S_vuln.

    High values when player holds a grenade (1.0), C4 (1.2), knife (0.9), or is reloading (0.85).
    """
    vuln = np.zeros((steps, num_players), dtype=np.float32)
    if weapon_class is not None:
        vuln = np.where(weapon_class == WEAPON_CLASS_KNIFE, 0.9, vuln)
        vuln = np.where(weapon_class == WEAPON_CLASS_GRENADE, 1.0, vuln)
        vuln = np.where(weapon_class == WEAPON_CLASS_C4, 1.2, vuln)
    if is_reloading is not None:
        vuln = np.maximum(vuln, np.where(is_reloading, 0.85, 0.0).astype(np.float32))
    return vuln


@dataclass
class CanonicalRound:
    """Identical 10-player server-telemetry representation for both CounterStrike-1K & CS2CD."""

    source_dataset: str                    # "counterstrike_1k" | "cs2cd" | "synthetic"
    match_id: str
    round_idx: int
    map_name: str
    step_hz: int                           # Default 8 Hz
    ticks: NDArray[np.int64]               # (T,) 64 Hz server ticks
    positions: NDArray[np.float32]         # (T, 10, 3) Hammer units (feet)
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
    # Extended v2 parity fields (optional for backward compatibility with existing callers)
    duck_amount: NDArray[np.float32] | None = None    # (T, 10) in [0, 1] -> eye Z = 64.09 - 18*duck
    grounded: NDArray[np.bool_] | None = None         # (T, 10) True when on ground
    is_reloading: NDArray[np.bool_] | None = None     # (T, 10)
    is_scoped: NDArray[np.bool_] | None = None        # (T, 10)
    weapon_class: NDArray[np.int8] | None = None      # (T, 10) canonical class 0..5
    is_silenced: NDArray[np.bool_] | None = None      # (T, 10) True for M4A1-S / USP-S / MP5-SD
    has_bomb: NDArray[np.bool_] | None = None         # (T, 10) bomb carrier mask
    he_centers: list[NDArray[np.float32]] | None = None  # Length T; active HE smoke-holes (2.5s)

    @property
    def num_steps(self) -> int:
        return int(self.ticks.shape[0])


def infer_deterministic_footsteps(
    velocities: NDArray[np.float32],
    alive: NDArray[np.bool_],
    is_walking: NDArray[np.bool_],
    *,
    grounded: NDArray[np.bool_] | None = None,
    speed_threshold: float = 135.0,
) -> NDArray[np.bool_]:
    """Deterministic CS2 footstep detector ensuring exact parity between CS-1K and CS2CD.

    CS2 emits audible running footsteps ONLY when an alive, grounded, non-shift-walking player
    moves above ~135 Hammer units/s (preventing mid-air bhops from emitting false footsteps).
    """
    horiz_speed = np.hypot(velocities[..., 0], velocities[..., 1])
    on_ground = (
        grounded
        if grounded is not None
        else (np.abs(velocities[..., 2]) < 25.0)
    )
    return np.asarray(
        alive & on_ground & (~is_walking) & (horiz_speed > speed_threshold),
        dtype=np.bool_,
    )
