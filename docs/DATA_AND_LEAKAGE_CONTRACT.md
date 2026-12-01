# Data & Leakage Contract (`Server-Native E-AUDIT`)

1. **Strict Separation of Clean $H_0$ vs. Contaminated Lobbbies:** `CS2CD`'s README documents that 44.4% of non-VAC-banned players inside `with_cheater_present` lobbies also exhibited cheating (Trust Factor matchmaking). Therefore:
   - Strict $H_0$ FPR calibration ($\alpha = 10^{-4}$) MUST run exclusively on **Tier-1 HLTV LAN pros** (`CounterStrike-1K`, match-disjoint `cal` / `test` splits).
   - `CS2CD/with_cheater_present` confirmed `cheaters` evaluate real-world $H_1$ recall; `CS2CD/no_cheater_present` is reported separately with its documented ~2.8% background noise floor.
2. **Skill-Rank Deconfounding:** Never train a binary `Pro vs CS2CD` classifier. Model-X E-CRT compares each player strictly against counterfactual worlds from their *own* round, cancelling skill rank mathematically. Always include a **purely physical NavMesh random-walk ablation** alongside any learned enemy drift prior.
3. **Aimbot Isolation:** Both geometric and neural scorers mask strictly to **occluded / pre-peek ticks** ($V_t^{\text{team}} = 0$) so visible-target aimbots do not confound wallhack recall.
4. **Sound-Event Parity:** Validate deterministic `states.parquet` footsteps (`grounded & !walk & speed > 135`) against both `CounterStrike-0.1K`'s lossless `audio.flac` and `CS2CD`'s explicit `player_footstep` events before running cross-dataset sweeps.
5. **Licensing:** Code is MIT; `CounterStrike-Dataset` is CC BY-NC 4.0 (non-commercial research only); `CS2CD` is CC BY 4.0.
