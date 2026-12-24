"""Native C++20 acceleration bindings."""

from e_audit.native.accel import (
    csr_log_transition_step,
    cusum_batch,
    kinetic_ctmc_step_native,
    locate_polygon_batch_native,
    native_available,
    native_backend_info,
    nav_apsp_native,
    nav_build_transitions,
    nearest_nodes_batch,
    occluded_align_scores_native,
    pmbm_exact5_batch,
    sb_rabiner_sample_round_native,
    sinkhorn_double_norm_batch,
    sparse_toggle_trajectory_batch,
    team_potentials_pvs_round_native,
)

__all__ = [
    "csr_log_transition_step",
    "cusum_batch",
    "kinetic_ctmc_step_native",
    "locate_polygon_batch_native",
    "native_available",
    "native_backend_info",
    "nav_apsp_native",
    "nav_build_transitions",
    "nearest_nodes_batch",
    "occluded_align_scores_native",
    "pmbm_exact5_batch",
    "sb_rabiner_sample_round_native",
    "sinkhorn_double_norm_batch",
    "sparse_toggle_trajectory_batch",
    "team_potentials_pvs_round_native",
]
