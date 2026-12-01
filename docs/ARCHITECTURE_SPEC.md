# Architecture Specification (`Server-Native E-AUDIT`)

`E-AUDIT` runs **100% server-native on `.dem` / Parquet tick telemetry** with zero rendered pixels or audio at runtime (<5 ms/round in C++20 + OpenMP).

## Modules

1. **Canonical Data Layer (`src/e_audit/data/{schema,loaders}.py`):** Maps both `ArnieRamesh/CounterStrike-Dataset` (Parquet-only HLTV pros) and `CS2CD` (317 real VAC-banned CS2 matches) into identical 8 Hz `CanonicalRound` tensors with parity-verified deterministic footstep extraction.
2. **Physics Layer (`src/e_audit/physics/{navmesh,sensor_envelope}.py`):** Loads Rust `awpy.NavMesh` graphs into sparse CSR structures with exact Neumann walls, and applies offline-calibrated acoustic masking (`P_audible`) + ray-sphere smoke occlusion (`P_visible`).
3. **Counterfactual World Engine (`src/e_audit/models/{schrodinger_bridge,pmbm}.py`, `native/e_audit_native.cpp`):** Exact C++20 log-domain Forward–Backward Twisted Reflected Schrödinger Bridge sampling $M = 64$ counterfactual trajectories per round + exact $5!$-PMBM silence-aware IMM filter.
4. **Occluded Scorers & Anytime-Valid Auditor (`src/e_audit/models/scorer.py`, `src/e_audit/eval/{epistemic_audit,pipeline,visualizer}.py`):**
   - **Zero-Param Geometric Scorer:** Pure occluded crosshair alignment (immune to aimbot contamination).
   - **Lean Neural GRO Scorer (`tiny` / `fast_1m` / `pro_4m`):** ~0.1M–4M parameter causal Transformer trained via GRO InfoNCE loss (`gro_ecrt_loss`) with Hybrid NorMuon + AdamW.
   - **Forensic Export:** Outputs compact minimap bundles comparing true hidden enemy trajectories against the 64 counterfactual ghosts.
