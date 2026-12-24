"""Path A Statistical Engine: Doubly Normalized Copula E-Values, Audit & Visualizer."""

from e_audit.eval.audit import (
    PlayerRoundAuditSummary,
    audit_round_path_a,
    infer_round_nuisance_priors,
)
from e_audit.eval.copula_evalues import (
    ProspectiveDecisionBatch,
    TemporalGCMResult,
    angle_to_compass_sector,
    bidirectional_ecrt_evalue,
    clopper_pearson_upper,
    contemporaneous_portfolio_eprocess,
    copula_decision_evalue,
    extract_prospective_decisions,
    fixed_budget_round_evalue,
    match_marginal_mean_evalue,
    model_x_ecrt_evalue,
    plain_ebh_ban_wave,
    sharp_tv_deflation_factor,
    sinkhorn_double_normalize,
    sparse_toggle_mixture_eprocess,
    sparse_toggle_wealth_trajectories,
    split_conformal_pvalues,
    temporal_gcm_statistic,
)
from e_audit.eval.visualizer import export_forensic_round_bundle

__all__ = [
    "PlayerRoundAuditSummary",
    "ProspectiveDecisionBatch",
    "TemporalGCMResult",
    "angle_to_compass_sector",
    "audit_round_path_a",
    "bidirectional_ecrt_evalue",
    "clopper_pearson_upper",
    "contemporaneous_portfolio_eprocess",
    "copula_decision_evalue",
    "export_forensic_round_bundle",
    "extract_prospective_decisions",
    "fixed_budget_round_evalue",
    "infer_round_nuisance_priors",
    "match_marginal_mean_evalue",
    "model_x_ecrt_evalue",
    "plain_ebh_ban_wave",
    "sharp_tv_deflation_factor",
    "sinkhorn_double_normalize",
    "sparse_toggle_mixture_eprocess",
    "sparse_toggle_wealth_trajectories",
    "split_conformal_pvalues",
    "temporal_gcm_statistic",
]
