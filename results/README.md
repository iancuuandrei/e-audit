# Benchmark Results

**Status: Pre-Training (Stage 0 Verified).**

No real-dataset CS2 benchmark numbers are reported here yet because GPU training (Stages 1–5 on `CounterStrike-Dataset` and `CS2CD`) has not been executed yet.

Once Stages 1–5 complete on Colab, this directory will record versioned, manifest-hashed JSON reports covering:

1. **Stage 1:** Calibrated `AcousticObservationModel` parameters fitted strictly on train-split `0.1K` rotating-POV `.audio.flac` clips.
2. **Stage 2:** Zero-GPU Empirical Trajectory-Bank & uniform Copula null validity check on `val` (mean $E$ and 95% Clopper–Pearson bounds per map, side, and round window).
3. **Stage 3–4:** `EnemyWorldNet` forecasting NLL / top-$k$ area accuracy (in-distribution series-disjoint test + zero-shot unseen `de_nuke`) and controlled JEPA + SIGReg ablation (`A2_jepa_sigreg_aux`).
4. **Stage 5:**
   - Clean null calibration (`FPR` and 95% Clopper–Pearson upper bounds at $\alpha \in \{10^{-2}, 10^{-3}\}$).
   - Graded synthetic cheat-injection power (`TPR` at 1% and 0.1% calibrated FPR).
   - `CS2CD` shared-map AUROC and TPR at 1% FPR (using `no_cheater_present` negatives only, with contamination-adjusted split-conformal p-values and match-clustered intervals).
