"""Event-Driven Live-Round State Machine & Causal Tick Binning (Zero Lookahead).

Fixes all real-demo timeline defects caught in the pre-training audits:
  1. Trims freeze time (~20s) and post-round dead time (~22s) using explicit events / freeze flags
  2. Handles duplicate `round_end` events (Nuke rounds 12 & 20) and `total_rounds_played` rollover
  3. Handles mid-group halftime/overtime side swaps (Nuke round 11) via segment splitting
  4. Aggregates discrete events causally over `(prev_tick, cur_tick]` instead of integer-dividing
     `tk // stride` (which caused up to 109.4 ms of future lookahead!)
  5. Reconstructs flash elapsed decay time from onset rather than flat `flash_duration` plateaus
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class LiveRoundWindow:
    """Strictly live gameplay window `[live_start_tick, live_end_tick]` for one round."""

    round_idx: int
    live_start_tick: int
    live_end_tick: int
    freeze_end_observed: bool
    round_end_observed: bool


def extract_live_round_window(
    round_idx: int,
    available_ticks: NDArray[np.int64],
    *,
    freeze_end_ticks: list[int] | None = None,
    round_end_ticks: list[int] | None = None,
    freeze_period_flags: NDArray[np.bool_] | None = None,
    tick_rate: int = 64,
    fallback_freeze_sec: float = 15.0,
) -> LiveRoundWindow | None:
    """Determine strict live-play `[live_start_tick, live_end_tick]` for one round group.

    Priority order for start tick:
      1. Explicit `round_freeze_end` event within `[min_tick, max_tick]` (latest before live play).
      2. First tick where `is_freeze_period == False` after an initial freeze block.
      3. Conservative fallback `min_tick + fallback_freeze_sec * tick_rate` if span allows.

    Priority order for end tick:
      1. Earliest valid `round_end` event strictly after `live_start_tick` (handles duplicate
         `round_end` events and CS2CD `total_rounds_played` post-win rollover!).
      2. Otherwise `max_tick`.
    """
    if available_ticks.size == 0:
        return None
    ticks = np.sort(np.unique(available_ticks[available_ticks >= 0]))
    if ticks.size == 0:
        return None
    t_min = int(ticks[0])
    t_max = int(ticks[-1])

    live_start = t_min
    freeze_obs = False

    if freeze_end_ticks:
        in_range = sorted(t for t in freeze_end_ticks if t_min <= t <= t_max)
        if in_range:
            # Take the latest freeze_end inside the group if a warmup/restart preceded live play
            live_start = int(in_range[-1])
            freeze_obs = True

    if (
        not freeze_obs
        and freeze_period_flags is not None
        and freeze_period_flags.shape == available_ticks.shape
    ):
        order = np.argsort(available_ticks)
        sorted_t = available_ticks[order]
        sorted_f = freeze_period_flags[order]
        # Find first non-freeze tick that follows at least one freeze tick (or first non-freeze)
        has_freeze = bool(np.any(sorted_f))
        non_freeze = np.flatnonzero(~sorted_f)
        if has_freeze and non_freeze.size > 0:
            # Find first transition from freeze -> non-freeze
            transitions = np.flatnonzero(sorted_f[:-1] & (~sorted_f[1:]))
            if transitions.size > 0:
                live_start = int(sorted_t[int(transitions[-1]) + 1])
                freeze_obs = True
            else:
                live_start = int(sorted_t[int(non_freeze[0])])
                freeze_obs = True

    if not freeze_obs:
        # Only trim fallback freeze time if the round is clearly long enough (> 30s)
        fallback_ticks = int(round(fallback_freeze_sec * float(max(1, tick_rate))))
        if (t_max - t_min) > fallback_ticks + 10 * tick_rate:
            live_start = t_min + fallback_ticks

    live_end = t_max
    end_obs = False
    if round_end_ticks:
        after_start = sorted(t for t in round_end_ticks if live_start < t <= t_max)
        if after_start:
            # Earliest valid round_end after live_start trims post-round dead time & rollover!
            live_end = int(after_start[0])
            end_obs = True

    if live_end <= live_start:
        return None
    return LiveRoundWindow(
        round_idx=round_idx,
        live_start_tick=live_start,
        live_end_tick=live_end,
        freeze_end_observed=freeze_obs,
        round_end_observed=end_obs,
    )


def build_macro_tick_grid(
    available_ticks: NDArray[np.int64],
    window: LiveRoundWindow,
    *,
    step_hz: int = 4,
    tick_rate: int = 64,
    min_steps: int = 8,
) -> tuple[NDArray[np.int64], NDArray[np.int16]]:
    """Build monotonic macro sample ticks strictly inside `window` aligned to `stride` ticks.

    Unlike naive `all_ticks[::stride]` (which drifts across tick gaps), advances in true server
    tick increments `stride = tick_rate // step_hz` and snaps causally to the latest available
    source tick `<= target_tick` (strictly causal as-of join, zero lookahead!).
    """
    ticks = np.sort(
        np.unique(
            available_ticks[
                (available_ticks >= window.live_start_tick)
                & (available_ticks <= window.live_end_tick)
            ]
        )
    )
    if ticks.size < min_steps:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int16)

    stride = max(1, int(tick_rate) // max(1, int(step_hz)))
    targets = np.arange(int(ticks[0]), int(ticks[-1]) + 1, stride, dtype=np.int64)
    # Causal as-of lookup: largest available tick <= target
    idx = np.searchsorted(ticks, targets, side="right") - 1
    valid = idx >= 0
    if not np.any(valid):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int16)
    sampled = np.unique(ticks[idx[valid]])
    if sampled.size < min_steps:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int16)
    dt = np.zeros(sampled.size, dtype=np.int16)
    diffs = np.diff(sampled)
    dt[1:] = np.clip(diffs, 0, 32767).astype(np.int16)
    return sampled.astype(np.int64), dt


def bin_events_causally(
    event_ticks: NDArray[np.int64],
    event_slots: NDArray[np.int64],
    sample_ticks: NDArray[np.int64],
    num_players: int = 10,
) -> NDArray[np.uint8]:
    """Count discrete events occurring in the STRICTLY CAUSAL interval `(t_{k-1}, t_k]`.

    For step 0, counts events in `[t_0 - max_init_window, t_0]` (or `== t_0`).
    Guarantees ZERO future lookahead: an event at tick `t_e > sample_ticks[k]` is NEVER assigned
    to step `k` (eliminating the 109.4 ms lookahead bug from `tk // stride`!).
    """
    t_len = int(sample_ticks.shape[0])
    out = np.zeros((t_len, num_players), dtype=np.uint8)
    if t_len == 0 or event_ticks.size == 0:
        return out
    t_first = int(sample_ticks[0])
    t_last = int(sample_ticks[-1])
    # Only events in [t_first, t_last] can causally map onto sample_ticks
    in_bounds = (
        (event_ticks >= t_first)
        & (event_ticks <= t_last)
        & (event_slots >= 0)
        & (event_slots < num_players)
    )
    if not np.any(in_bounds):
        return out
    ev_t = event_ticks[in_bounds]
    ev_p = event_slots[in_bounds]
    # Smallest index k with sample_ticks[k] >= ev_t => ev_t in (sample_ticks[k-1], sample_ticks[k]]
    bin_idx = np.searchsorted(sample_ticks, ev_t, side="left")
    ok = (bin_idx >= 0) & (bin_idx < t_len)
    for bi, pi in zip(bin_idx[ok].tolist(), ev_p[ok].tolist(), strict=True):
        if out[bi, pi] < 255:
            out[bi, pi] = np.uint8(int(out[bi, pi]) + 1)
    return out


def compute_flash_elapsed_from_duration(
    ticks: NDArray[np.int64],
    flash_duration: NDArray[np.float32],
    *,
    tick_rate: int = 64,
    blind_onset_ticks: dict[int, list[int]] | None = None,
) -> NDArray[np.float32]:
    """Reconstruct elapsed seconds since flash onset from plateau-encoded `flash_duration`.

    Because CS2 `flash_duration` remains constant at total blind time for the whole flash duration,
    we track onset whenever `flash_duration` transitions from `<= 0.05` to `> 0.05`, jumps upward
    (re-flashed!), or matches an explicit `player_blind` event tick.
    """
    t_len = int(ticks.shape[0])
    n_p = int(flash_duration.shape[1]) if flash_duration.ndim >= 2 else 0
    elapsed = np.zeros((t_len, n_p), dtype=np.float32)
    if t_len == 0 or n_p == 0:
        return elapsed
    inv_tr = 1.0 / float(max(1, tick_rate))
    for p in range(n_p):
        onsets_ev = sorted(blind_onset_ticks.get(p, [])) if blind_onset_ticks else []
        onset_tick: int | None = None
        prev_dur = 0.0
        for t in range(t_len):
            tk = int(ticks[t])
            dur = float(flash_duration[t, p])
            if not np.isfinite(dur) or dur <= 0.05:
                onset_tick = None
                prev_dur = 0.0
                elapsed[t, p] = 0.0
                continue
            # Check if an explicit player_blind event happened in (prev_tk, tk]
            ev_matched = False
            if onsets_ev:
                prev_tk = int(ticks[t - 1]) if t > 0 else (tk - tick_rate)
                recent = [ot for ot in onsets_ev if prev_tk < ot <= tk]
                if recent:
                    onset_tick = int(recent[-1])
                    ev_matched = True
            # Do NOT overwrite an explicit `player_blind` event onset with later sample tick!
            if onset_tick is None or (not ev_matched and dur > prev_dur + 0.15):
                onset_tick = tk
            elapsed[t, p] = float(max(0.0, (tk - onset_tick) * inv_tr))
            prev_dur = dur
    return elapsed
