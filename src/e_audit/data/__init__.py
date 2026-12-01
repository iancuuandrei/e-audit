"""Canonical round schema and Hugging Face loaders for CounterStrike-1K & CS2CD."""

from e_audit.data.loaders import (
    build_synthetic_corridor_arena,
    load_counterstrike1k_match_parquets,
    load_cs2cd_match_json_and_parquet,
    simulate_round_on_navgraph,
)
from e_audit.data.schema import (
    CS2_MAPS,
    SOURCE_UNIT_TO_METERS,
    CanonicalRound,
    infer_deterministic_footsteps,
)

__all__ = [
    "CS2_MAPS",
    "CanonicalRound",
    "SOURCE_UNIT_TO_METERS",
    "build_synthetic_corridor_arena",
    "infer_deterministic_footsteps",
    "load_counterstrike1k_match_parquets",
    "load_cs2cd_match_json_and_parquet",
    "simulate_round_on_navgraph",
]
