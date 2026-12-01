# Benchmark Ledger (`E-AUDIT`)

This directory tracks reproducible evaluation tables across stratified visibility regimes, extreme-tail anti-cheat / side-channel detection, and teacher-to-telemetry distillation.

## Planned Primary Tables

1. **Table 1 — Stratified 3D Spatial Belief Calibration (`CounterStrike-0.1K` & `1K`, Unseen Map `de_nuke`):**
   - Regimes: `LOS-clear`, `smoke-occluded`, `wall-NLOS + active audio`, `wall-NLOS + silent`.
   - Metrics: `NLL ↓`, `Energy Score ES_1 (m) ↓`, `Brier ↓`, `HPD-80% Coverage`, `Recall@3m ↑`.
2. **Table 2 — Extreme-Tail Side-Channel / Closet-ESP Detection (`FPR <= 1e-4`):**
   - Models: Telemetry-only baselines (`HAWK`-style, `YAACS`-style), `E-AUDIT (Tier-0 Self)`, `E-AUDIT (Tier-1 Team-Bounded, Ville E-Process + CUSUM)`, and `Distilled Telemetry Student (<5M)`.
   - Metrics: `Empirical FPR on Clean Pro Test ↓`, `Recall @ FPR=1e-3 ↑`, `Recall @ FPR=1e-4 ↑`, `Mean Detection Delay (rounds) ↓`.
3. **Table 3 — Silent Team-Comms & Physical Bluff Quantification:**
   - Mean estimated comms rate `I_comms` (bits/sec) during coordinated executes vs. solo clutches; bluff ranking precision on `bomb_begindefuse -> bomb_abortdefuse` events.

*Run `python scripts/evaluate_benchmark.py` to populate results JSON and Markdown/LaTeX tables.*
