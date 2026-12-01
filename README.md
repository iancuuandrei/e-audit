<div align="center">

# E-AUDIT

**Server-Native Counterfactual Epistemic Auditing for Covert Wallhack & Side-Channel Detection**

*Zero rendered pixels at runtime. Zero cheat labels needed to train. Exact NavMesh Twisted Reflected Schrödinger Bridges, 5!-PMBM filtering, and Misspecification-Proof Model-X Trajectory E-CRT calibrated on real HLTV pros and VAC-banned CS2 matches.*

[![CI](https://github.com/iancuuandrei/e-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/iancuuandrei/e-audit/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![C++20 + OpenMP](https://img.shields.io/badge/C%2B%2B20-OpenMP-00599C?logo=cplusplus&logoColor=white)](native/e_audit_native.cpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

<p>
  <a href="docs/MATHEMATICAL_MODEL.md"><strong>Mathematical Model</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/ARCHITECTURE_SPEC.md"><strong>Architecture Spec</strong></a> &nbsp;&middot;&nbsp;
  <a href="docs/DATA_AND_LEAKAGE_CONTRACT.md"><strong>Data &amp; Leakage Contract</strong></a> &nbsp;&middot;&nbsp;
  <a href="results/README.md"><strong>Benchmarks</strong></a> &nbsp;&middot;&nbsp;
  <a href="notebooks/00_colab_real_data_e_audit.ipynb"><strong>1-Click Colab Audit</strong></a>
</p>

</div>

---

## Why This Exists

Modern kernel anti-cheats and binary telemetry classifiers face an unsolved bottleneck: **subtle "closet" PCIe DMA radar / wallhack cheaters**. Binary classifiers trained on old public cheats overfit to cheat software quirks, miss private DMA hardware, and hit a **4.1%+ false-positive wall** (e.g., XGuardian) on elite legitimate players—orders of magnitude above the `FPR ≤ 1e-4` threshold required for automated enforcement.

`e-audit` **throws away binary cheat classification completely** and operates **100% server-native on `.dem` / tick telemetry** (zero pixels rendered at runtime):

1. **Offline-Calibrated Physical Sensor Envelope & Steam Audio Mirror (`src/e_audit/physics/{sensor_envelope,steam_audio,navmesh}.py`):** O(1) Dual-Bitset PVS wall occlusion, 3D eye-height frustum (`64.09 - 18*duck`), HE-grenade-carved volumetric smoke, exact Valve `item_def_idx` silenced gunfire (`1,200 HU` M4A1-S/USP-S), and a zero-audio mirror of Valve's open-source Steam Audio `IPLPathEffect` separating **diffraction portal aiming** (clean pros) from **through-wall tracking** (wallhackers).
2. **Rabiner Linear-Domain NavMesh Schrödinger Bridge, 5V Kinetic CTMC & Joint-5 Strategy Mixture (`src/e_audit/models/schrodinger_bridge.py`, `native/e_audit_native.cpp`):** Runs barrier-free Rabiner scaled Forward–Backward OR **collider-free Causal Forward Filtering** (`1.13–1.70 ms/round` on a 2,025-node CS2 NavMesh — **640×–963× faster than Python**), plus non-reversible `5V` Jensen-uniformized kinetic CTMCs (`GSBoG` / `ScooBDoob` 2025–2026), Tier-1 Latent Tactical-Strategy Joint-5 counterfactuals (`Orland` 2025 / `EntangledSBM` 2026), and Dirichlet-smoothed `CounterStrike-1K` meta-priors.
3. **Exact 5!-Enumerated Rao-Blackwellized PMBM (`src/e_audit/models/pmbm.py`, C++20 `e_audit_pmbm_exact5`):** Because CS2 has at most 5 alive enemies (`5! = 120`), exact multi-target identity association runs in **0.49 ms per 1,000 steps (238× faster than Python)** while marginalizing `{still, walk, run}` so silence carries exact Bayesian evidence.
4. **2025–2026 E-Value Auditing Suite & Model-Free Phantom E-Probes (`src/e_audit/eval/{epistemic_audit,phantom_probes}.py`):**
   - **Doubly-Robust Residualized dCRT** (`Niu et al.` + `Reyero-Lobo 2026`), **Two-Sided Bidirectional E-CRT** (defeating look-away anti-alignment), and **Sequential Adaptive Betting** (`arXiv:2606.18993`).
   - **Multi-Modal 2D DMA-Radar Portfolio (Vovk–Wang / Ramdas & Wang 2025):** Fuses occluded aim, geodesic Time-to-Contact vulnerability (`S_vuln` — catching disciplined DMA radar users who *never* aim through walls!), asymmetric counter-strafe clearing (`S_clear`), macro bombsite rotation (`S_rot`), and Steam Audio portal contrast under global Ville `FPR ≤ 1e-4`.
   - **Match-Level Block Averaging + Fleet-Wide Stopped `e-BH` / `e-Closure` (`arXiv:2502.08539`, `arXiv:2509.02517`):** Preserves validity under within-match opponent habits/comms and guarantees fleet-wide FDR control across synchronized ban waves.
   - **100% Model-Free Randomized Occluded Phantom E-Probes:** Bridges passive `E-AUDIT` with active server deception (zero client suppression flag behind solid walls; exact model-free `E[E_probe | H₀] = 1` catching unfiltered DMA in 1–3 rounds!).

$$
\Delta U_{\mathcal{G}} \le \sqrt{\frac{H_{\text{eff}}\,\log(1/\alpha)}{2 R}} \xrightarrow{R \to \infty} 0
$$

## Architecture

```mermaid
flowchart LR
    A["Server Tick Telemetry<br/>(CS-1K Parquets / CS2CD / .dem)"] --> B["Team-Union Physical<br/>Sensor Envelope (LoS + Smoke + Sound)"]
    B --> C["C++20 Sparse NavMesh<br/>Twisted Reflected SB + 5!-PMBM"]
    C --> D["M=64 Counterfactual<br/>Hidden Enemy Trajectories"]
    D --> E["Occluded-Only Scorer<br/>(Zero-Param Geom / 1M GRO Net)"]
    E --> F["Model-X Trajectory E-CRT<br/>+ Sparse-Toggle E-Process (FPR <= 1e-4)"]
    F --> G["Forensic Minimap Bundle<br/>& No-Free-Advantage Curve"]
```

## Real-Data Evaluation Pillars (No 1.5 TB Video Download)

- **Clean H₀ Tier-1 Pro Ceiling (`ArnieRamesh/CounterStrike-Dataset`):** Standalone Parquets (`~28 MB/match`; all 318 HLTV pro matches of `1K` = `~8.8 GB`) proving `0.00%` FPR on real LAN pros.
- **Real VAC-Banned H₁ Evaluation (`CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection`, CC-BY-4.0):** 317 real CS2 matches with manually verified VAC-banned cheaters (`with_cheater_present/*.parquet` + `.json`), sharing exact `demoparser2` + `awpy.NavMesh` geometry.

## Native C++20 + OpenMP Acceleration

All 16 core hot paths run in a zero-dependency C++20 + OpenMP library (`native/e_audit_native.cpp`, compiles in ~2 s with automatic NumPy fallback). Verified live on a realistic 2,025-node CS2-scale NavMesh (`T = 64` steps, `M = 64` counterfactuals) and 10,000-match sequential sweeps:

| Kernel (`native/e_audit_native.cpp`) | Workload | Python / NumPy | C++20 + OpenMP | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `e_audit_sb_rabiner_sample_round` (Causal) | Collider-free Causal Filter + `M=64` paths (`V=2,025`) | 1,088.73 ms | **1.13 ms** | **963.5×** |
| `e_audit_sb_rabiner_sample_round` (Smooth) | Rabiner Scaled Bridge + `M=64` paths (`V=2,025`, `1.8e-16` parity) | 1,088.73 ms | **1.70 ms** | **640.4×** |
| `e_audit_cusum_batch` | 10,000 matches × 64 steps | 75.16 ms | **0.29 ms** | **260.9×** |
| `e_audit_pmbm_exact5` | Exact `5! = 120` PMBM marginals (1,000 steps) | 117.73 ms | **0.49 ms** | **238.4×** |
| `e_audit_team_potentials_round` | Full round (`T=64`, `V=2,025`, 5 teammates + smokes + sound) | 49.64 ms | **0.73 ms** | **68.3×** |
| `e_audit_nearest_nodes` | 640 3D queries × 2,025 NavMesh nodes | 14.23 ms | **0.32 ms** | **44.8×** |
| `e_audit_nav_build_transitions` | Column-stochastic CSR + transpose build (`V=2,025`) | 19.46 ms | **0.75 ms** | **26.1×** |
| `e_audit_mixture_and_esr` | Sparse-Toggle Mixture + e-SR (10,000 matches × 30 rounds) | 27.87 ms | **7.21 ms** | **3.9×** |

## Installation & Verification

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # Add `data` extra for awpy + Hugging Face Parquets

# Compile zero-dependency 16-kernel C++20 + OpenMP native engine (~2s)
python native/build_native.py --force

# Run lint, strict static typechecking, and full physics/math test suite
ruff check src tests scripts native
mypy src
pytest -v

# Run presets, Wallhack demo, 2025-2026 SOTA Look-Away DMA + Phantom E-Probe + e-BH benchmark, and GRO smoke train
python -m e_audit.cli inspect-presets
python -m e_audit.cli nav-audit-demo --rounds 25
python -m e_audit.cli benchmark-v2 --rounds 25
python -m e_audit.cli smoke-train --preset tiny --steps 3
```

## License

Code and mathematical formulations are released under the [MIT License](LICENSE). `CounterStrike-Dataset` is licensed under CC BY-NC 4.0 (non-commercial research only), `CS2CD` under CC BY 4.0, and Counter-Strike 2 assets remain Valve Corporation's property.
