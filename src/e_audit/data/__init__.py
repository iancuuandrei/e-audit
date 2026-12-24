"""Data schemas, causal timeline engine, label-blind loaders, splits & shards."""

from e_audit.data.loaders import (
    extract_cs2cd_eval_annotations,
    load_counterstrike1k_match_parquets,
    load_cs2cd_match_json_and_parquet,
)
from e_audit.data.schema import (
    VALID_POS,
    VALID_VEL,
    VALID_VIEW,
    CanonicalRound,
    HEInterval,
    KillEvent,
    MatchAnnotations,
    SmokeInterval,
    infer_cadence_footsteps,
)
from e_audit.data.shards import (
    SeparatedRoundViews,
    build_separated_round_views,
    load_shard_tensors,
    save_shard_npz,
)
from e_audit.data.splits import (
    MatchSplitRecord,
    assert_zero_series_leakage,
    build_cs2cd_eval_splits,
    build_series_disjoint_pro_splits,
    extract_hltv_series_id,
)
from e_audit.data.timeline import (
    LiveRoundWindow,
    bin_events_causally,
    build_macro_tick_grid,
    extract_live_round_window,
)

__all__ = [
    "VALID_POS",
    "VALID_VEL",
    "VALID_VIEW",
    "CanonicalRound",
    "HEInterval",
    "KillEvent",
    "LiveRoundWindow",
    "MatchAnnotations",
    "MatchSplitRecord",
    "SeparatedRoundViews",
    "SmokeInterval",
    "assert_zero_series_leakage",
    "bin_events_causally",
    "build_cs2cd_eval_splits",
    "build_macro_tick_grid",
    "build_separated_round_views",
    "build_series_disjoint_pro_splits",
    "extract_cs2cd_eval_annotations",
    "extract_hltv_series_id",
    "extract_live_round_window",
    "infer_cadence_footsteps",
    "load_counterstrike1k_match_parquets",
    "load_cs2cd_match_json_and_parquet",
    "load_shard_tensors",
    "save_shard_npz",
]
