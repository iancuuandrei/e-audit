# Architecture Specification (Path A E-AUDIT)

## 1. End-to-End Dataflow

```text
Real CS2 Parquets (CS-1K/10K Hive + manifest & CS2CD nested folders, label-blind!)
   │
   ▼  src/e_audit/data/{timeline,loaders,splits}.py
Live-Round FSM (trim warmup/freeze/post-round/phantom rounds) -> 4 Hz Causal (t_{k-1}, t_k] CanonicalRound
   │
   ▼  src/e_audit/physics/{maps,observations,acoustics}.py
Triangulated awpy 3.7.0 MapContext (128-HU XY spatial grid + barycentric Z + 24-HU XY edge snap)
   ├── Direct multi-point eye-to-body VisibilityChecker rays (3D frustum + causal smoke/HE + flash)
   ├── Broad-phase (pvs_any_bits, pvs_frac_u8) — refuses pvs_any_bits=None (no X-ray LoS!)
   └── Anonymous stochastic AcousticObservationModel (PVS wall attenuation, optional 0.1K FLAC fit)
   │
   ▼  src/e_audit/data/shards.py
SeparatedRoundViews (.npz shards + verified split_manifest_sha256 + stable observer_ids)
   ├── ObservationBatch (strictly <= t-1 legal F_{t-}, ZERO audited yaw, observer/sighting areas)
   ├── WorldTruth (hidden enemy polygon areas & XYZ — targets/eval ONLY)
   └── ActionBatch (prospective actions + player_valid_bits)
   │
   ├──▶ src/e_audit/models/enemy_world.py   (Graph-wired EnemyWorldNet: GNN + S_{N,R} CRF + b_spatial -> q_hat)
   └──▶ src/e_audit/models/action_nuisance.py (CleanActionNuisanceNet: legal history + areas -> p_hat)
   │
   ▼  src/e_audit/eval/{copula_evalues,audit}.py
Fixed-Budget 5-Channel Doubly Normalized Copula E-Values (Aim + Readiness + Macro Rotation + Corner-Clearing + Utility)
   + Real Dispatched Comparators: FFBS Model-X E-CRT, Bartlett-PSD Temporal GCM, Empirical Trajectory Bank
   │
   ▼
Per-Account Halftime-Tracked Aggregation -> 1 Independent Unit / Match -> Split-Conformal + Clopper–Pearson + Test-Only Plain e-BH
```

---

## 2. Native C++20 + OpenMP Engine (`native/e_audit_native.cpp`)

Compiled with `-O3 -std=c++20 -fopenmp -Wall -Wextra -Wpedantic` (zero external dependencies). Every kernel has an exact NumPy parity fallback in `src/e_audit/native/accel.py`:

| Kernel | Purpose |
| :--- | :--- |
| `e_audit_locate_polygon_batch` | 128-HU XY spatial hash + 3D triangle barycentric Z + 24-HU nearest-edge XY snap + strict `z_tolerance` |
| `e_audit_sinkhorn_double_norm` | Batched Weighted Sinkhorn double normalization (`H = u G v`) with zero-support enforcement & full-matrix error |
| `e_audit_sparse_toggle_trajectory` | Exact uniform-prior Sparse-Toggle log-wealth trajectory with `-inf` zero-factor handling |
| `e_audit_nav_build_transitions` | True `stay_prob` column-stochastic incoming + outgoing CSR transitions (dedup-safe self-loops) |
| `e_audit_sb_rabiner_sample_round` | Linear-domain Rabiner FFBS with counter-based SplitMix64 RNG, optional beta skip & `out_inconsistent` |
| `e_audit_team_potentials_pvs_round` | Dual-bitset PVS + 3D vertical frustum + configurable eye height + HE-carved volumetric smoke potentials |
| `e_audit_occluded_align_scores` | Vectorized occluded geometric alignment comparator |
| `e_audit_nav_apsp` | Float64 Dijkstra APSP (used for unified static map features at all map sizes) |
| `e_audit_nearest_nodes_batch` | Fallback centroid lookup (used only when explicitly requested) |
| `e_audit_pmbm_exact5` / `e_audit_kinetic_ctmc_step` | Support kernels for quarantined `e_audit.experimental` ablations |
| `e_audit_cusum_batch` / `e_audit_csr_log_step` | Sequential CUSUM and log-domain sparse step utilities |

---

## 3. Model Presets & 2,000 Colab CU Compute Plan

| Preset | `d_model` | Layers (GNN / Temp) | Plans / Roles | Target Use |
| :--- | :---: | :---: | :---: | :--- |
| `tiny` | 64 | 2 / 2 | 2 / 5 | CI smoke & unit tests (full 5 roles, zero enemy truncation) |
| `fast_3m` | 128 | 3 / 3 | 4 / 5 | Rapid ablations & Dust II deep run |
| `base_6m` | 192 | 3 / 4 | 4 / 5 | Primary 8-map Stage 3 Path A model |

**Planned 2,000 CU Allocation (Colab L4/A100, Fused `AdamW`):**
Measured throughput on a local laptop RTX 5050: 2,000 `base_6m` steps ran in ~33 minutes (~0.4 epoch on 1K), so multi-epoch 7-map + Dust II training fits comfortably within a small fraction of 2,000 Colab CUs:
- **Stage 0–1 (~50 CU):** Real `awpy 3.7.0` PVS caches (~45–60 s/map on 32 threads), frozen HLTV series-disjoint 4-Hz shards (`frozen_pro_splits.json` + per-shard SHA-256 digests), optional HTTP 206 `0.1K` FLAC binaural STFT QC (canonical train split only, using documented physical priors unless paired labels exist).
- **Stage 2 (~0 GPU CU):** Strictly `dev`-only uniform Copula & Empirical Trajectory-Bank floor (zero test/OOD/label access).
- **Stage 3 (~250 CU):** Primary 7-map + Dust II `EnemyWorldNet` + `CleanActionNuisanceNet` multi-epoch training (`6,000+` steps) guided by stratified `dev` validation NLL.
- **Stage 4 (~150 CU):** Controlled horizon-conditioned JEPA `(1,2,4)` + SIGReg auxiliary ablation (`A2_jepa_sigreg_aux`).
- **Stage 5 (~50 CU, `--device cuda`):** Frozen final evaluation with incremental per-ablation persistence, domain-separated (`pro` vs `mm`) series-clustered split-conformal calibration, unseen-map `de_nuke` transfer, and `CS2CD` per-account AUROC & TPR@FPR.
- **Reserve (~1,500 CU):** Ample headroom for 10K scaling, multi-seed sweeps, and domain adaptation.
