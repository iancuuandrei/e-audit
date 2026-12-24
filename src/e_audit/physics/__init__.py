"""Triangulated CS2 `MapContext`, dual visibility & calibrated acoustic observations."""

from e_audit.physics.acoustics import (
    AcousticCue,
    AcousticObservationModel,
    extract_binaural_stft_cues,
    fetch_flac_member_range,
)
from e_audit.physics.maps import (
    LOCATE_AIRBORNE,
    LOCATE_GROUNDED,
    LOCATE_INVALID_XYZ,
    LOCATE_UNSUPPORTED,
    LocateResult,
    MapContext,
    build_grid_map_context,
    load_awpy_map_context,
    map_context_from_awpy_object,
)
from e_audit.physics.observations import (
    compute_team_broad_potentials,
    compute_team_visibility_mask,
    in_3d_frustum,
)

__all__ = [
    "LOCATE_AIRBORNE",
    "LOCATE_GROUNDED",
    "LOCATE_INVALID_XYZ",
    "LOCATE_UNSUPPORTED",
    "AcousticCue",
    "AcousticObservationModel",
    "LocateResult",
    "MapContext",
    "build_grid_map_context",
    "compute_team_broad_potentials",
    "compute_team_visibility_mask",
    "extract_binaural_stft_cues",
    "fetch_flac_member_range",
    "in_3d_frustum",
    "load_awpy_map_context",
    "map_context_from_awpy_object",
]
