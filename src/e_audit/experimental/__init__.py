"""Experimental & live-server-only modules quarantined outside the default Path A pipeline.

None of these modules are imported by default in `e_audit.__init__`. They are retained strictly
for explicit research ablations (`pmbm`, `kinetic_ctmc`, `muon`) or live-server protocol
simulation (`phantom_probes`, which requires server-side decoy packet injection).
"""

from e_audit.experimental.kinetic_ctmc import KineticNavBridge5V
from e_audit.experimental.muon import (
    HybridNorMuonAdamW,
    build_hybrid_optimizer,
    polar_orthogonalize,
)
from e_audit.experimental.phantom_probes import PhantomProbeResult, RandomizedPhantomProbeAuditor
from e_audit.experimental.pmbm import Exact5PMBMFilter

__all__ = [
    "Exact5PMBMFilter",
    "HybridNorMuonAdamW",
    "KineticNavBridge5V",
    "PhantomProbeResult",
    "RandomizedPhantomProbeAuditor",
    "build_hybrid_optimizer",
    "polar_orthogonalize",
]
