"""Canonical Path A Round Schema (CS-1K / CS-10K / CS2CD) with Strict Truth/Eval Separation.

Key Stage 0 fixes over legacy schema:
  - Time-indexed `team_num` `(T, 10)` handling halftime/overtime side swaps without corruption
  - Explicit `valid_bits` `(T, 10)` uint32 bitmask (zero silent zero-imputation of missing NaNs!)
  - Separated `firearm_fired` (from firearm-filtered `weapon_fire` events) vs `button_fire_held`
  - Causal `(t_{k-1}, t_k]` binned `footstep_count` + `footstep_source_available` flag
  - `flash_elapsed_sec` & `flash_duration_total` (elapsed decay from onset, not flat duration!)
  - `bomb_planted`, `bomb_site`, `bomb_xyz`, `health`, `armor`, `money`, `equipment_value`
  - SEPARATE `MatchAnnotations` eval-only object (cheater labels NEVER enter roster/feature code!)
"""

from __future__ import annotations

from dataclasses import dataclass, field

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

# Shared maps between CounterStrike-1K/10K and CS2CD (de_cache is absent in CS2CD)
SHARED_PRO_CS2CD_MAPS: frozenset[str] = frozenset(
    {"de_ancient", "de_anubis", "de_dust2", "de_inferno", "de_mirage", "de_nuke", "de_overpass"}
)

# Canonical weapon classes: -1=unknown, 0=primary/smg, 1=pistol, 2=sniper, 3=knife, 4=nade, 5=c4
WEAPON_CLASS_UNKNOWN: int = -1
WEAPON_CLASS_PRIMARY: int = 0
WEAPON_CLASS_PISTOL: int = 1
WEAPON_CLASS_SNIPER: int = 2
WEAPON_CLASS_KNIFE: int = 3
WEAPON_CLASS_GRENADE: int = 4
WEAPON_CLASS_C4: int = 5

# Exact Valve item_def_idx tables (item_def_idx 31 = Zeus x27 -> classified with knife/taser!)
SILENCED_WEAPON_IDS: frozenset[int] = frozenset({23, 60, 61})  # MP5-SD, M4A1-S, USP-S
SNIPER_WEAPON_IDS: frozenset[int] = frozenset({9, 11, 38, 40})  # AWP, G3SG1, SCAR-20, SSG08
PISTOL_WEAPON_IDS: frozenset[int] = frozenset({1, 2, 3, 4, 30, 32, 36, 61, 63, 64})
GRENADE_WEAPON_IDS: frozenset[int] = frozenset({43, 44, 45, 46, 47, 48})
KNIFE_WEAPON_IDS: frozenset[int] = frozenset({31, 42, 59})  # Zeus (31) + knives (>= 500)
NON_FIREARM_CLASSES: frozenset[int] = frozenset(
    {WEAPON_CLASS_UNKNOWN, WEAPON_CLASS_KNIFE, WEAPON_CLASS_GRENADE, WEAPON_CLASS_C4}
)

# Per-slot validity bitflags in `valid_bits` (uint32)
VALID_POS: int = 1 << 0
VALID_VEL: int = 1 << 1
VALID_VIEW: int = 1 << 2
VALID_TEAM: int = 1 << 3
VALID_ALIVE: int = 1 << 4
VALID_GROUNDED: int = 1 << 5
VALID_WEAPON: int = 1 << 6
VALID_FLASH: int = 1 << 7


def classify_weapon_id(item_def_idx: int) -> int:
    """Map exact Valve `item_def_idx` to canonical weapon class (-1 if missing/0, else 0..5)."""
    if item_def_idx <= 0:
        return WEAPON_CLASS_UNKNOWN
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


def classify_weapon_name(name: str | None) -> tuple[int, bool]:
    """Map CS2 weapon name string to `(weapon_class, is_silenced_capable)`."""
    low = str(name).lower().strip() if name is not None else ""
    is_silenced = any(
        tok in low for tok in ("silencer", "m4a1_s", "m4a1-s", "usp_s", "usp-s", "mp5sd", "mp5-sd")
    )
    if "c4" in low or "bomb" in low:
        return WEAPON_CLASS_C4, False
    if any(
        g in low
        for g in (
            "flash",
            "hegrenade",
            "he grenade",
            "smoke",
            "molotov",
            "incgrenade",
            "incendiary",
            "decoy",
        )
    ):
        return WEAPON_CLASS_GRENADE, False
    if any(k in low for k in ("knife", "bayonet", "karambit", "dagger", "taser", "zeus")):
        return WEAPON_CLASS_KNIFE, False
    if any(s in low for s in ("awp", "ssg08", "ssg 08", "ssg-08", "scar20", "scar-20", "g3sg1")):
        return WEAPON_CLASS_SNIPER, False
    pistols = (
        "glock",
        "usp",
        "hkp2000",
        "p2000",
        "p250",
        "deagle",
        "tec9",
        "tec-9",
        "fiveseven",
        "five-seven",
        "cz75",
        "elite",
        "revolver",
    )
    if any(p in low for p in pistols):
        return WEAPON_CLASS_PISTOL, is_silenced
    return WEAPON_CLASS_PRIMARY, is_silenced


def is_firearm_weapon_name(name: str | None) -> bool:
    """Return True iff `weapon_fire` weapon name is an actual firearm (NOT knife/nade/C4)."""
    if name is None or not str(name).strip():
        return False
    w_cls, _ = classify_weapon_name(name)
    return w_cls not in NON_FIREARM_CLASSES


def is_firearm_weapon_id(item_def_idx: int) -> bool:
    """Return True iff Valve `item_def_idx` is a firearm (excludes knife, grenade, C4, 0)."""
    if item_def_idx <= 0:
        return False
    return classify_weapon_id(item_def_idx) not in NON_FIREARM_CLASSES


def flash_blind_fraction(
    flash_duration_total: NDArray[np.float32],
    flash_elapsed_sec: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Convert `(total_duration, elapsed_since_onset)` into effective blind fraction in [0, 1].

    CS2 `flash_duration` stays constant at total duration while flashed (not remaining time!).
    Full white-out lasts ~max(0, total - 1.5s), then decays linearly over the final ~1.5s.
    """
    tot = np.maximum(np.nan_to_num(flash_duration_total, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    el = np.maximum(np.nan_to_num(flash_elapsed_sec, nan=0.0, posinf=1e6, neginf=0.0), 0.0)
    rem = np.maximum(0.0, tot - el)
    # Effective blindness: 1.0 when remaining > 1.5s, linear ramp down to 0 over final 1.5s
    blind = np.where(tot > 0.1, np.clip(rem / 1.5, 0.0, 1.0), 0.0)
    return np.asarray(blind, dtype=np.float32)


@dataclass(frozen=True)
class SmokeInterval:
    """Typed smoke cloud interval with entity generation and expiry provenance."""

    start_tick: int
    end_tick: int
    xyz: tuple[float, float, float]
    entity_id: int = -1
    expiry_observed: bool = False


@dataclass(frozen=True)
class HEInterval:
    """Typed HE blast interval for volumetric smoke-hole carving (~2.5s)."""

    start_tick: int
    end_tick: int
    xyz: tuple[float, float, float]


@dataclass(frozen=True)
class KillEvent:
    """Public kill-feed event (observable strictly at or after `tick`)."""

    tick: int
    attacker_slot: int
    victim_slot: int
    weapon_class: int
    through_smoke: bool = False
    penetrated: bool = False
    attacker_blind: bool = False
    headshot: bool = False


@dataclass(frozen=True)
class MatchAnnotations:
    """EVALUATION-ONLY annotations, strictly decoupled from roster & feature construction."""

    source_dataset: str
    match_id: str
    partition: str  # "with_cheater_present" | "no_cheater_present" | "pro_clean"
    cheater_steamids: tuple[str, ...] = ()
    roster_steamids: tuple[str, ...] = ()
    cheater_slots: tuple[int, ...] = ()
    map_name: str = "unknown"
    series_id: str = ""


@dataclass
class CanonicalRound:
    """Label-blind canonical 10-player server-telemetry representation (Path A v3).

    Guarantees:
      - Strictly live play ticks (trimmed by event-driven FSM to `[freeze_end, round_end]`)
      - Zero ground-truth cheater label fields (annotations live in `MatchAnnotations` only!)
      - Explicit `valid_bits` `(T, 10)` preserving NaN/missing provenance
      - Time-indexed `team_num` `(T, 10)` so halftime/overtime swaps never corrupt labels
      - Causal `(t_{k-1}, t_k]` binned firearm shots & footsteps (zero lookahead!)
    """

    source_dataset: str  # "counterstrike_1k" | "counterstrike_10k" | "cs2cd" | "synthetic"
    match_id: str
    round_idx: int
    map_name: str
    step_hz: int
    ticks: NDArray[np.int64]  # (T,) monotonic 64 Hz server ticks
    dt_ticks: NDArray[np.int16]  # (T,) tick delta from previous step (0 at t=0)
    positions: NDArray[np.float32]  # (T, 10, 3) feet XYZ [HU] (NaN if missing!)
    velocities: NDArray[np.float32]  # (T, 10, 3) [HU/s]
    yaws_deg: NDArray[np.float32]  # (T, 10) [-180, 180]
    pitches_deg: NDArray[np.float32]  # (T, 10) [-89, 89]
    alive: NDArray[np.bool_]  # (T, 10)
    team_num: NDArray[np.int8]  # (T, 10) 2=T, 3=CT, 0=unknown/spec
    valid_bits: NDArray[np.uint32]  # (T, 10) bitmask of VALID_* flags
    grounded: NDArray[np.bool_]  # (T, 10) True when on ground
    duck_amount: NDArray[np.float32]  # (T, 10) in [0, 1]
    is_walking: NDArray[np.bool_]  # (T, 10)
    is_scoped: NDArray[np.bool_]  # (T, 10)
    is_reloading: NDArray[np.bool_]  # (T, 10)
    weapon_id: NDArray[np.int32]  # (T, 10) Valve item_def_idx
    weapon_class: NDArray[np.int8]  # (T, 10) 0..5
    is_silenced: NDArray[np.bool_]  # (T, 10) active silencer
    firearm_fired: NDArray[np.bool_]  # (T, 10) causal firearm weapon_fire in (t_{k-1}, t_k]
    button_fire_held: NDArray[np.bool_]  # (T, 10) raw FIRE input button (NOT gunshot!)
    footstep_count: NDArray[np.uint8]  # (T, 10) causal footstep count in (t_{k-1}, t_k]
    footstep_source_observed: bool  # True if explicit player_footstep events were present
    flash_duration_total: NDArray[np.float32]  # (T, 10) recorded total flash duration [s]
    flash_elapsed_sec: NDArray[np.float32]  # (T, 10) elapsed time since flash onset [s]
    has_bomb: NDArray[np.bool_]  # (T, 10)
    health: NDArray[np.int16]  # (T, 10)
    armor: NDArray[np.int16]  # (T, 10)
    equipment_value: NDArray[np.int32]  # (T, 10)
    bomb_planted: NDArray[np.bool_]  # (T,)
    bomb_site: NDArray[np.int8]  # (T,) -1=unplanted/unknown, 0=A, 1=B
    bomb_xyz: NDArray[np.float32]  # (T, 3) NaN when unknown
    smoke_intervals: tuple[SmokeInterval, ...] = ()
    he_intervals: tuple[HEInterval, ...] = ()
    kill_events: tuple[KillEvent, ...] = ()
    utility_thrown: NDArray[np.bool_] | None = None  # (T, 10) causal grenade weapon_fire
    roster_ids: tuple[str, ...] = ()
    dataset_revision: str = ""
    series_id: str = ""
    map_build: str = ""
    metadata: dict[str, str | int | float] = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        return int(self.ticks.shape[0])

    @property
    def num_players(self) -> int:
        return int(self.positions.shape[1]) if self.positions.ndim >= 2 else 0

    def active_smokes_per_step(self) -> list[NDArray[np.float32]]:
        """Materialize active smoke centers per step from typed intervals."""
        out: list[NDArray[np.float32]] = []
        for tk in self.ticks.tolist():
            pts = [s.xyz for s in self.smoke_intervals if s.start_tick <= tk <= s.end_tick]
            out.append(
                np.asarray(pts, dtype=np.float32) if pts else np.zeros((0, 3), dtype=np.float32)
            )
        return out

    def active_he_per_step(self) -> list[NDArray[np.float32]]:
        """Materialize active HE blast centers per step from typed intervals."""
        out: list[NDArray[np.float32]] = []
        for tk in self.ticks.tolist():
            pts = [h.xyz for h in self.he_intervals if h.start_tick <= tk <= h.end_tick]
            out.append(
                np.asarray(pts, dtype=np.float32) if pts else np.zeros((0, 3), dtype=np.float32)
            )
        return out

    def effective_flash_blind(self) -> NDArray[np.float32]:
        """Return effective flash blindness fraction in [0, 1] of shape (T, 10)."""
        return flash_blind_fraction(self.flash_duration_total, self.flash_elapsed_sec)

    def team_at_step(self, step: int) -> NDArray[np.int8]:
        return np.asarray(self.team_num[step], dtype=np.int8)

    def get_utility_thrown(self) -> NDArray[np.bool_]:
        """Return causal grenade-throw boolean array `(T, 10)` (zeros if absent)."""
        if self.utility_thrown is not None:
            return np.asarray(self.utility_thrown, dtype=np.bool_)
        return np.zeros((self.num_steps, self.num_players), dtype=np.bool_)


def infer_cadence_footsteps(
    ticks: NDArray[np.int64],
    velocities: NDArray[np.float32],
    alive: NDArray[np.bool_],
    is_walking: NDArray[np.bool_],
    grounded: NDArray[np.bool_],
    *,
    speed_threshold: float = 135.0,
    stride_distance_units: float = 82.0,
    tick_rate: int = 64,
) -> NDArray[np.uint8]:
    """Distance-integrated CS2 footstep cadence estimator (~3 steps/s @ 250 HU/s).

    Fixes the 15-25x footstep inflation between CS-1K continuous velocity predicates and CS2CD
    discrete `player_footstep` events: integrates horizontal ground distance traveled while
    running and emits 1 footstep event each time accumulated stride crosses `stride_distance_units`.
    """
    t_len = int(ticks.shape[0])
    n_p = int(alive.shape[1]) if alive.ndim >= 2 else 0
    counts = np.zeros((t_len, n_p), dtype=np.uint8)
    if t_len == 0 or n_p == 0:
        return counts
    safe_stride = max(float(stride_distance_units), 16.0)
    inv_tr = 1.0 / float(max(1, tick_rate))
    vel = np.asarray(velocities, dtype=np.float64)
    speed = np.where(np.all(np.isfinite(vel), axis=-1), np.hypot(vel[..., 0], vel[..., 1]), 0.0)
    running = alive & grounded & (~is_walking) & (speed > float(speed_threshold))

    accum = np.zeros(n_p, dtype=np.float64)
    for t in range(t_len):
        dt_sec = max(0.0, float(ticks[t] - ticks[t - 1]) * inv_tr) if t > 0 else (1.0 / 4.0)
        # Cap gap integration at 0.5s so tick gaps never invent bursts
        dt_sec = min(dt_sec, 0.5)
        for p in range(n_p):
            if not bool(running[t, p]):
                accum[p] = 0.0
                continue
            accum[p] += float(speed[t, p]) * dt_sec
            if accum[p] >= safe_stride:
                emitted = min(255, int(accum[p] // safe_stride))
                counts[t, p] = np.uint8(emitted)
                accum[p] -= float(emitted) * safe_stride
    return counts
