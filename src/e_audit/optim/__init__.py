"""Fast optimizers for E-AUDIT."""

from e_audit.optim.muon import (
    HybridMuonAdamW,
    HybridNorMuonAdamW,
    build_hybrid_optimizer,
    newton_schulz5,
    polar_orthogonalize,
)

__all__ = [
    "HybridMuonAdamW",
    "HybridNorMuonAdamW",
    "build_hybrid_optimizer",
    "newton_schulz5",
    "polar_orthogonalize",
]
