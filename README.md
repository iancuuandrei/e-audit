# E-AUDIT (Path A): Server-Native Epistemic Auditing with Doubly Normalized Copula E-Values

**E-AUDIT** is a server-native, zero-pixel statistical framework for auditing whether a Counter-Strike 2 (CS2) player's decisions correlate with legally occluded enemy states beyond what is explainable by the team's legal visual, acoustic, and public game-state information.

> **Current Status (Round-2 Hardened — Ready for 7-Map Pilot & Full Training):**
> Physics, causal timeline, label-blind data loaders, 13-kernel C++20 native engine, graph-wired `EnemyWorldNet` + `CleanActionNuisanceNet`, full-round fixed-budget (`240/64`) Copula E-Values, tamper-verified shard manifests, and domain-separated series-clustered evaluation have passed dual adversarial reviews (`GPT-6.3 Astra` & `Opus 5.6`, including a local GPU pilot on real Mirage `CS-1K` + `CS2CD`). Full multi-map GPU benchmarks on `CounterStrike-Dataset` (`1K`/`10K`) and `CS2CD` will be logged in `results/` after running Stages 1–5.

---

## Core Path A Architecture

1. **Triangulated `MapContext` (`awpy 3.7.0`):** Exact 3D polygon fan triangulation + 128-HU XY spatial hash grid + barycentric surface-Z assignment with bounded nearest-edge XY snapping (`24 HU`), eliminating both multi-floor wrong-floor snapping (`de_nuke`, `de_mirage`) and boundary drop-outs. Dual visibility combines direct multi-point eye-to-body `VisibilityChecker` rays with broad-phase `(pvs_any_bits, pvs_frac_u8)` (cached ~45–60 s/map on 32 threads) and refuses X-ray line of sight if PVS is absent.
2. **Strict Pre-Decision (`<= t - 1`) Causality & Label-Blind Ingestion:** Event-driven live-round FSM trims warmup/freeze/post-round and phantom end-of-match rounds; strictly causal $(t_{k-1}, t_k]$ binning maps 64-Hz logs to 4-Hz macro steps; loaders separate firearm-only `weapon_fire` from held `FIRE` buttons, enforce causal smoke lifetimes ($\ge 1600$-tick horizon, real CS2 smokes ~1,412 ticks), use one unified cadence footstep definition across both `CS-1K/10K` and `CS2CD`, and never inspect `CS2CD` `cheaters` labels when constructing rosters or features.
3. **Anonymous Listener-Side Acoustics:** Stochastically sampled binary-detected directional/range acoustic cues using geometric PVS wall attenuation (zero invertible `detection_prob` or enemy-slot identity leakage), paired with selective HTTP `206 Partial Content` `0.1K` `.audio.flac` calibration (strictly `split == "train"`).
4. **Graph-Wired Map-Equivariant Kinematic CRF (`EnemyWorldNet`):** 3-layer directed GNN over 16 unified map-invariant static node features (exact C++20 APSP quantiles + exact BLAS $P^2..P^{32}$ return probabilities at all map sizes) and 8 relative edge features on speed-bounded multihop reachable edges $\mathcal{R}_{\Delta t}(u)$, exact normalized escape mass & restart handling, exact rectangular $S_{N,R}$ permanent role coupling ($\le 120$ permutations), differentiable spatial belief projection + last-seen area embeddings feeding $\hat{q}$, FP32-safe reductions under FP16/BF16 autocast, and optional multi-horizon Server-Native JEPA + SIGReg auxiliary loss.
5. **Fixed-Budget 5-Channel Doubly Normalized Copula E-Values:** Weighted Sinkhorn double normalization ([Bortolato & Roma, arXiv:2612.10837](https://arxiv.org/abs/2612.10837)) with zero-support row/column enforcement, pairing `EnemyWorldNet` ($\hat{q}$) and `CleanActionNuisanceNet` ($\hat{p}$) over strictly $\mathcal{F}_{t-}$-eligible prospective decisions (`<= t - 1` cutoff, zero audited yaw in legal observation inputs):
   - **Channel 0 (`aim`, 40%, budget `240`):** 12 contiguous $30^\circ$ world-frame aim sectors vs nearest $\mathcal{F}_{t-}$-occluded enemy bearing sector — detects BOTH sustained locked-on wallhack tracking (0–1° noise) AND snap glances without `HOLD` blindspots.
   - **Channel 1 (`readiness`, 10%, budget `64`):** strictly pre-vulnerable steps (valid weapon observation at $t-1$) switching knife/utility/reload $\to$ ready firearm vs occluded enemy proximity bins.
   - **Channel 2 (`rotation`, 25%, budget `240`):** 9-bin macro movement velocity heading (`stationary + 8 compass sectors`) vs the centroid of **all** occluded alive enemies (`0.65 toward + 0.35 avoid`) — catches 2D radar / macro closet cheaters rotating early toward hidden executes (CT) or dodging stacks (T) even with 100% clean crosshair aim.
   - **Channel 3 (`clearing`, 15%, budget `160`):** 3-bin moving posture (`careless/unarmed`, `forward W-key`, `active off-axis corner-clearing`) vs 4-level hidden proximity/ambush zone occupancy — catches closet wallhackers who skip clearing empty angles and only sweep corners when an enemy lurks nearby.
   - **Channel 4 (`utility`, 10%, budget `48`):** 13-bin grenade throw commitment (`no-throw + 12 throw compass sectors`, strictly eligible when holding a grenade at $t-1$) vs nearest occluded enemy sector — catches wallhack pre-nades/flashes while Sinkhorn neutralizes standard pro lineups.
   - Within-round decisions aggregate via **full-round fixed ex-ante opportunity budgets** and fixed ex-ante channel weights (`0.40 / 0.10 / 0.25 / 0.15 / 0.10`), while eval-only statistical knobs stay decoupled from trained checkpoint hashes (`model_config_dict()`).
   - Across rounds, all 10 accounts are tracked across halftime swaps by stable `(match_id, account_id)`. Split-conformal calibration and Clopper–Pearson clean FPR bounds are computed **strictly within domain** (`pro` vs `mm`) and clustered by independent units (`series_id` for `pro`, `match_id` for `mm`), reporting both `max_log_wealth` and match-length-invariant `mean_round_e` plus combined and per-channel AUROC and calibrated TPR@FPR.

---

## Quick Start

```bash
pip install -e ".[data,dev]"
python native/build_native.py --force

# Verification gates
ruff check src tests scripts native
mypy src
pytest -v

# CLI diagnostics & synthetic smoke check (explicitly non-real sanity check)
e-audit verify-backend
e-audit inspect-presets
e-audit validate-config configs/stage0.yaml
e-audit synthetic-smoke-audit --rounds 16 --alpha 0.01
```

---

## Repository Layout

| Path | Role |
| :--- | :--- |
| [src/e_audit/physics/](src/e_audit/physics/) | Triangulated `MapContext` (`awpy 3.7.0`), dual visibility & smoke/HE occlusion, listener-side `AcousticObservationModel` & HTTP 206 FLAC range-fetcher |
| [src/e_audit/data/](src/e_audit/data/) | Canonical schema, causal live-round FSM & binning, label-blind `CS-1K`/`CS2CD` loaders, HLTV series-disjoint splits, strictly pre-decision `SeparatedRoundViews` shards |
| [src/e_audit/models/](src/e_audit/models/) | Graph-wired Map-Equivariant `EnemyWorldNet` (normalized rectangular $S_{N,R}$ permanent CRF + multi-horizon JEPA/SIGReg) & `CleanActionNuisanceNet` |
| [src/e_audit/baselines/](src/e_audit/baselines/) | Zero-GPU `GraphFeynmanKacSmoother` (Rabiner FFBS with log-domain underflow fallback + centered additive $E_\infty$) & `EmpiricalTrajectoryBank` |
| [src/e_audit/eval/](src/e_audit/eval/) | Fixed-budget Doubly Normalized Copula E-Values, Bartlett-PSD Temporal GCM, FP64 Model-X E-CRT, Contemporaneous Portfolio, Marginal-Valid Match E-Value, test-only plain `e-BH`, split-conformal & Clopper–Pearson bounds, 3D forensic visualizer |
| [src/e_audit/experimental/](src/e_audit/experimental/) | Quarantined research/live-server modules (`Exact5PMBMFilter`, `KineticNavBridge5V`, `HybridNorMuonAdamW`, `RandomizedPhantomProbeAuditor`) — lazy-imported only on explicit request |
| [native/e_audit_native.cpp](native/e_audit_native.cpp) | 13-kernel C++20 + OpenMP engine (`-Wall -Wextra -Wpedantic`) with counter-based SplitMix64 RNG |
| [scripts/](scripts/) | `prepare_shards.py`, `calibrate_audio.py`, `train_world_model.py`, `evaluate_audit.py` |
| [notebooks/](notebooks/) | `00_prepare_and_calibrate.ipynb`, `01_train_and_eval_path_a.ipynb` (Colab-ready, Secrets-safe, fail-closed real-data guards) |
| [docs/](docs/) | [MATHEMATICAL_MODEL.md](docs/MATHEMATICAL_MODEL.md), [ARCHITECTURE_SPEC.md](docs/ARCHITECTURE_SPEC.md), [DATA_AND_LEAKAGE_CONTRACT.md](docs/DATA_AND_LEAKAGE_CONTRACT.md) |
