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

1. **Offline Physical Sensor Envelope (`src/e_audit/physics/sensor_envelope.py`):** Calibrated *once offline* against `CounterStrike-0.1K`'s lossless Steam Audio FLAC and segmentation masks, modeling exact acoustic masking (gunfire/flash deafening) and ray-sphere smoke occlusion.
2. **Exact NavMesh Twisted Reflected Schrödinger Bridge (`src/e_audit/models/schrodinger_bridge.py`, `native/e_audit_native.cpp`):** Runs an exact log-domain sparse Forward–Backward pass on the map's Rust `awpy` NavMesh graph (exact zero-flux Neumann wall boundaries + Team-Union negative-LoS Feynman–Kac killing + acoustic likelihood) to sample **M = 64 exchangeable counterfactual hidden enemy trajectories** consistent with *everything* Team A legally saw and heard.
3. **Exact 5!-Enumerated Rao-Blackwellized PMBM (`src/e_audit/models/pmbm.py`):** Because CS2 has at most 5 alive enemies (`5! = 120`), multi-target identity association is **exact** in one vectorized op—marginalizing `{still, walk, run}` so silence itself carries exact Bayesian evidence.
4. **Misspecification-Proof Model-X Trajectory E-CRT + Sparse-Toggle E-Processes (`src/e_audit/eval/epistemic_audit.py`):** Tests strictly on **occluded / pre-peek ticks** (isolating wallhacks from aimbots) whether Player *i* tracks true hidden enemies better than the 64 counterfactual worlds. Because Player *i*'s unknown policy cancels out identically under the clean null H₀, skill rank cancels out (Gold Nova vs. Tier-1 Pro) and `E[E_r | H₀] = 1` holds for **any** misspecified scorer—enforcing Ville's inequality (`FPR ≤ 1e-4`) and the **No-Free-Advantage Theorem**:

$$
\Delta U \le \sqrt{\frac{H_{\text{eff}}\,\log(1/\alpha)}{2 R}} \xrightarrow{R \to \infty} 0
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

All core hot paths run in a zero-dependency C++20 + OpenMP library (`native/e_audit_native.cpp`, compiles in ~1 s with automatic NumPy fallback). Verified on a realistic 2,025-node CS2-scale NavMesh (`T = 64` steps, `M = 64` counterfactuals) and 10,000-match sequential sweeps:

| Kernel (`native/e_audit_native.cpp`) | Workload | Python / NumPy | C++20 + OpenMP | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| `e_audit_cusum_batch` | 10,000 matches × 64 steps | 75.16 ms | 0.29 ms | **260.9×** |
| `e_audit_team_potentials_round` | Full round (`T=64`, `V=2,025`, 5 teammates + smokes + sound) | 49.64 ms | 0.73 ms | **68.3×** |
| `e_audit_nearest_nodes` | 640 3D queries × 2,025 NavMesh nodes | 14.23 ms | 0.32 ms | **44.8×** |
| `e_audit_sb_sample_round` | Forward–Backward + `M=64` counterfactual sampling (`V=2,025`) | 1,088.73 ms | 27.99 ms | **38.9×** |
| `e_audit_nav_build_transitions` | Column-stochastic CSR + transpose build (`V=2,025`) | 19.46 ms | 0.75 ms | **26.1×** |
| `e_audit_mixture_and_esr` | Sparse-Toggle Mixture + e-SR (10,000 matches × 30 rounds) | 27.87 ms | 7.21 ms | **3.9×** |

## Installation & Verification

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # Add `data` extra for awpy + Hugging Face Parquets

# Compile zero-dependency C++20 + OpenMP NavMesh & E-Process native engine (~1s)
python native/build_native.py --force

# Run lint, strict static typechecking, and full physics/math test suite
ruff check src tests scripts native
mypy src
pytest -v

# Inspect presets, run NavMesh Model-X E-CRT demo, and GRO scorer smoke test
python -m e_audit.cli inspect-presets
python -m e_audit.cli nav-audit-demo --rounds 25
python -m e_audit.cli smoke-train --preset tiny --steps 3
```

## License

Code and mathematical formulations are released under the [MIT License](LICENSE). `CounterStrike-Dataset` is licensed under CC BY-NC 4.0 (non-commercial research only), `CS2CD` under CC BY 4.0, and Counter-Strike 2 assets remain Valve Corporation's property.
