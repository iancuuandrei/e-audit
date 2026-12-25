# Data, Provenance & Anti-Leakage Contract

## 1. Datasets & Pinned Revisions

1. **Clean Competitive Corpus (`ArnieRamesh/CounterStrike-Dataset`, pinned rev `f0f49e53`, CC BY-NC 4.0):**
   - Contains competitive HLTV matches (mostly online qualifiers, ESL Challenger League, CCT cups, and selected Major/LAN events — **not** exclusively Tier-1 LAN).
   - `1K` core Parquets (`labels/map=*/match=*/{states,actions,events}.parquet` + manifest): 318 matches across 8 maps (~10.94 GB raw).
   - Deduplicated `1K + 10K` union: 2,804 matches (2,526 on `de_dust2`, ~102.34 GB raw).
   - Selective rotating-POV `0.1K` `.audio.flac` (758 clips via HTTP `206 Partial Content` using `members.parquet`): ~3.89 GB total, strictly filtered to explicit `split == "train"` for Stage 1 acoustic calibration.
2. **VAC-Banned Matchmaking Benchmark (`CS2CD`, pinned rev `44e51296`):**
   - `with_cheater_present`: 317 matches (262 on the 7 shared pro maps; unsupported maps such as `de_edin`/`de_basalt` are skipped cleanly with counts recorded); **no cheat-type taxonomy** (aimbot/wallhack/radar are not separated in labels).
   - `no_cheater_present`: 478 unverified matchmaking lobbies (245 on shared pro maps). A ~2.8% per-player unverified-cheater floor corresponds to up to ~24.7% match-level contamination ($1 - (1 - 0.028)^{10}$) when calibrating at match level; `evaluate_audit.py` supports `--cal-contamination` to report contamination-adjusted conformal p-values.
   - **Hard Rule:** Non-banned players inside `with_cheater_present` lobbies are **NEVER** used as clean negatives.

---

## 2. Mandatory Anti-Leakage Invariants (Enforced in Code & Tests)

1. **Label-Blind Loading & Unified Footstep Scale:** `load_cs2cd_match_json_and_parquet` never reads `meta["cheaters"]`. Roster truncation (`>10` players/coaches) ranks slots solely by live tick count + alphabetical SteamID. Both `CS-1K/10K` and `CS2CD` use the same causal velocity-cadence footstep estimator (preventing 7–9× cross-dataset footstep scale mismatch and whole-match future event lookahead). Evaluation labels are extracted exclusively by `extract_cs2cd_eval_annotations` into `cs2cd_eval_annotations_DO_NOT_TRAIN.json` using canonical `rec.match_id` keys.
2. **HLTV Series-Disjoint Splits & Frozen Map:**
   - Official `CounterStrike-Dataset` splits leak 36 HLTV series across train/test and are never used directly.
   - `prepare_shards.py` requires authoritative `map_name` + `series_id`/`hltv_url` (from `--pro-manifest` or `meta.json`) and preserves published `split` preferences inside `build_series_disjoint_pro_splits`, grouping strictly by HLTV `series_id`, isolating `de_nuke` completely into `ood_map_test`, quarantining series `2399376`, and verifying zero series overlap via `assert_zero_series_leakage`.
3. **Strict Pre-Decision (`<= t - 1`) Temporal Causality:**
   - Live-round FSM (`extract_live_round_window`) strips warmup, freeze time, post-round ticks, and phantom end-of-match rounds; kills, smokes, and HE events are filtered strictly to the live window.
   - Events bin strictly over $(t_{k-1}, t_k]$, and smoke expiry deactivation is strictly causal (`default_t1 == max_t1 >= t1`).
   - `ObservationBatch` at step $t$ contains strictly `<= t - 1` team state (with zero audited player yaw/pitch), `<= t - 1` sightings, `<= t - 1` anonymous stochastic acoustic cues, and `<= t - 1` decision eligibility (`player_alive[t-1]`, `enemy_alive[t-1] & occluded[t-1]`). Perturbing `yaw[t]`, `pitch[t]`, or future truth leaves `ObservationBatch[:t+1]` bit-for-bit identical even after recomputing `compute_team_visibility_mask` and `_collect_listener_cues`.
4. **No Selection Bias on $A_t$ or $X_t$ (All 5 Channels):**
   - Channel 0 (`aim`): 12 contiguous $30^\circ$ world-compass sectors with zero `HOLD` blindspot and zero eligibility dependence on current aim.
   - Channel 1 (`readiness`): requires valid weapon observation (`VALID_WEAPON`) and pre-vulnerable state strictly at $t - 1$.
   - Channel 2 (`rotation`): eligible strictly on `VALID_POS | VALID_VEL` at $t - 1$; compares velocity heading at $t$ against the centroid of all $\mathcal{F}_{t-}$-occluded enemies without multi-step lookahead.
   - Channel 3 (`clearing`): eligible strictly on moving state (`speed_xy[t - 1] >= 50 HU/s`, `VALID_WEAPON`) at $t - 1$; compares moving posture at $t$ against hidden proximity/ambush threat relative to fixed `(p_xyz[t - 1], vel_heading[t - 1])`.
   - Channel 4 (`utility`): eligible strictly on holding a grenade (`weapon_class[t - 1] == WEAPON_CLASS_GRENADE`) at $t - 1$; scores causal `(t_{k-1}, t_k]` grenade `weapon_fire` throw direction at $t$ (uniformly parsed in both `CS-1K/10K` and `CS2CD` without contaminating `firearm_fired`).
5. **Full-Manifest Split Freeze & Per-Shard Tamper Protection:**
   - `prepare_shards.py` computes and freezes the full series-disjoint split table (`frozen_pro_splits.json`) over the ENTIRE release manifest *before* subsetting to locally downloaded matches or applying `--max-matches`, guaranteeing identical partition assignment regardless of partial preparation.
   - Every shard entry stores POSIX forward-slash `shard_relpath`, `series_id`, `domain` (`pro`/`mm`), and per-file `shard_sha256`. Final manifests are marked `"status": "complete"` (in-progress flushes are rejected by trainers/evaluators).
   - Both `train_world_model.py` and `evaluate_audit.py` recompute `split_manifest_sha256` AND verify each shard's `shard_sha256` + embedded `meta["split"]` on disk before loading tensors.
   - Stage 1 `calibrate_audio.py` consumes the published HF `members.parquet` schema (`member`/`shard_path`/`byte_offset`/`byte_length`), joins strictly against `frozen_pro_splits.json` (`partition == "train"` only), and honestly reports `"stft_qc_with_physical_priors"` when paired ground-truth distance/bearing labels are absent.
   - Checkpoints write mandatory `.receipt.json` files locking `model_config_dict()` (architecture/physics/training config) and `split_manifest_sha256` while keeping eval-only statistical knobs (`aim_decision_budget`, `alpha_fpr`, etc.) freely adjustable at evaluation time.
