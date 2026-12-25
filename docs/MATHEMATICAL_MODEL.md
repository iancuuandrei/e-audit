# Mathematical Specification (Path A E-AUDIT)

This document states the exact statistical and probabilistic identities implemented in `e-audit`, including explicit scope boundaries where theoretical assumptions require empirical calibration.

---

## 1. Strict Pre-Decision Information Cutoff ($\mathcal{F}_{t-}$) & Null Hypothesis

At macro step $t \ge 1$ (default 4 Hz, causal stride $\Delta = 16$ server ticks at 64 Hz), let $\mathcal{F}_{t-}$ denote the **strictly pre-decision legal information** constructed solely from ticks $\le t - 1$:

- Teammate positions, velocities, health, equipment, crouch/reload/fire states strictly at $\le t - 1$, with **zero audited player yaw/pitch** anywhere in `team_features`.
- Public round state (round clock, bomb status, live-window kill feed, active smoke/HE intervals) strictly at $\le t - 1$.
- Confirmed visual sightings strictly at $\le t - 1$ (direct 3D multi-point `VisibilityChecker` rays, 3D frustum, smoke/HE occlusion, and flash decay).
- Anonymous stochastically detected listener-side acoustic cues strictly at $\le t - 1$ (sorted by noisy range, stripping enemy identity and exact detection probability).
- Decision eligibility (`player_alive[t-1]`, `enemy_alive[t-1] & occluded[t-1]`, observer reference position `p_xyz[t-1]`) determined **exclusively** from $\le t - 1$ so current action $A_t$ cannot alter eligibility or candidate selection.

For an $\mathcal{F}_{t-}$-eligible prospective decision $A_t$ and hidden legally occluded enemy state $X_t$, the clean-play conditional independence null is:

$$H_0 : A_t \perp X_t \mid \mathcal{F}_{t-}.$$

**Honest scope of $H_0$:** In real CS2 matches, unrecorded teammate voice communications and opponent reactions to the audited player's own noise can induce residual dependence even among legitimate players. Consequently, raw e-values are paired with **independent match-level split-conformal calibration** on series-disjoint clean matches.

---

## 2. Doubly Normalized Decision-Level Copula E-Values (Primary)

Following Bortolato & Roma (arXiv:2612.10837, Theorem 1), let $G \in \mathbb{R}_{>0}^{J \times L}$ be a positive interaction table, $\hat{p} = \hat{p}(\cdot \mid \mathcal{F}_{t-})$ be `CleanActionNuisanceNet`'s predicted action distribution over $J$ bins, and $\hat{q} = \hat{q}(\cdot \mid \mathcal{F}_{t-})$ be `EnemyWorldNet`'s predicted hidden enemy state distribution over $L$ bins.

Weighted Sinkhorn scaling solves for positive vectors $u \in \mathbb{R}_{>0}^J, v \in \mathbb{R}_{>0}^L$ such that $H(a, x) = u_a G(a, x) v_x$ satisfies:

$$\sum_{x=1}^{L} \hat{q}_x H(a, x) = 1 \quad \forall a \in \{1,\dots,J\}, \qquad \sum_{a=1}^{J} \hat{p}_a H(a, x) = 1 \quad \forall x \in \{1,\dots,L\},$$

including zero-estimated-support categories ($\hat{p}_a = 0$ scaled post-convergence so $\sum_x \hat{q}_x H(a, x) = 1$, and $\hat{q}_x = 0$ scaled so $\sum_a \hat{p}_a H(a, x) = 1$; cells with both $\hat{p}_a = 0$ and $\hat{q}_x = 0$ receive neutral $H(a, x) = 1$). The residual $\varepsilon$ is verified across **every** row and column of the returned matrix.

For betting fraction $\lambda \in [0, 1]$ and residual $\varepsilon$, the deflated decision e-value is:

$$E_t = (1 - \lambda) + \lambda \frac{H(A_t, X_t)}{1 + \varepsilon}.$$

### Exact Finite-Sample Product-Error Identity (Theorem 1)

Under $H_0$ with true conditional marginals $p, q$ and exact normalization ($\varepsilon = 0$):

$$\mathbb{E}_{H_0}[E_t \mid \mathcal{F}_{t-}] - 1 = \lambda (p - \hat{p})^\top (H - \mathbf{1}\mathbf{1}^\top)(q - \hat{q}).$$

Hence $\mathbb{E}_{H_0}[E_t \mid \mathcal{F}_{t-}] = 1$ **exactly** whenever *either* $\hat{p} = p$ *or* $\hat{q} = q$ — even on zero-estimated-support actions — and misspecification bias scales as the **product** of the two estimation errors.

### Within-Round Aggregation: Full-Round Fixed Ex-Ante Budget

Because round duration and the number of eligible decisions $D_r$ can depend on past outcomes within round $r$, dividing by random $D_r$ inflates $\mathbb{E}_{H_0}[\frac{1}{D_r}\sum_{t=1}^{D_r} E_{r,t}] > 1$. Path A aggregates within-round decisions using a **full-round fixed ex-ante opportunity budget** $B$ (default $B_{\text{aim}} = 240$ covering 60 s at 4 Hz so late-round wallhack tracking is captured; $B_{\text{rdy}} = 64$), assigning neutral evidence $1$ to unused slots:

$$E_r^{(B)} = \frac{1}{B} \sum_{j=1}^{\min(D_r, B)} E_{r,j} + \frac{\max(0, B - D_r)}{B} \cdot 1.$$

Under predictable inclusion (when $\{j \le D_r\}$ is $\mathcal{F}_{\tau_j-}$-measurable and no within-interval outcome censoring alters recorded $A_t$ or interval survival), linearity of expectation gives $\mathbb{E}_{H_0}[E_r^{(B)}] = 1$ under arbitrary within-round autocorrelation. All 5 orthogonal decision channels — **Aim** (`12×12`, $B=240$), **Readiness** (`2×6`, $B=64$), **Macro Rotation** (`9×8`, $B=240$, $0.65 E_{\text{toward}} + 0.35 E_{\text{avoid}}$ vs all-occluded-enemy centroid), **Corner-Clearing** (`3×4`, $B=160$, moving posture vs hidden ambush/occupancy), and **Utility Commitment** (`13×12`, $B=48$, grenade throw direction vs hidden enemy sector) — combine via fixed ex-ante weights (`0.40 / 0.10 / 0.25 / 0.15 / 0.10`). Because real CS2 rounds still involve death censoring, mid-interval visibility arrivals, and unrecorded teammate comms, raw scores are ALWAYS paired with **within-domain, series-clustered split-conformal calibration**.

---

## 3. Map-Equivariant Kinematic Graph CRF & Normalized Rectangular $S_{N,R}$ Permanent

`EnemyWorldNet` uses a 3-layer relabeling-equivariant directed GNN over unified 16-dim static node features $F(G)$ (exact C++20 APSP quantiles + exact BLAS $P^2, P^4, P^8, P^{16}, P^{32}$ return probabilities at all map sizes) and 8 relative edge features on speed-bounded multihop reachable edges $\mathcal{R}_{\Delta t}(u)$.

- **Exact Normalized Path Likelihood:** Every node $u$ with out-degree $d_{\text{out}}(u) < V$ allocates genuine normalized escape mass $\epsilon = 10^{-4}$ uniformly across off-graph nodes and scales in-graph transitions by $(1 - \epsilon)$, guaranteeing $\sum_{v=1}^{V} q(v \mid u) = 1$ identically. First-observed and post-gap steps use exact `init_log_probs`, guaranteeing $\sum_{W} q(W) = 1$ identically over observed/missing trajectories.
- **Rectangular Role Coupling:** For $1 \le N \le R \le 5$ alive enemies assigned to distinct tactical roles among $R$ roles, the joint log-likelihood sums exactly over all $R!/(R-N)! \le 120$ injective assignments:

$$\log q(W_{1:N} \mid C_0) = \log \sum_{z=1}^{K} \rho_z(C_0) \frac{\operatorname{per}_{N \times R}\!\left(B^z \odot \left[q_{z,r}(W_i \mid C_0)\right]_{i,r}\right)}{\operatorname{per}_{N \times R}(B^z)}.$$

- **Graph-Wired Tactical Beliefs ($\hat{q}$):** Differentiable graph-propagated spatial beliefs $b_{\text{spatial}} \in \Delta^{V-1}$ are projected onto map node embeddings and observer-relative world compass sectors / distance rings alongside last-seen area embeddings, ensuring 100% of graph parameters receive direct gradients from tactical prediction losses.

---

## 4. Comparators: Model-X E-CRT (FFBS), Temporal GCM & Empirical Trajectory Bank

1. **Model-X E-CRT (Exploratory Comparator):** Matched NavMesh coordinate quantization + counter-based SplitMix64 independent FFBS counterfactuals (with log-domain fallback before declaring structural inconsistency) + `float64` symmetric normalization + sharp TV deflation $C(K, \delta) = 1 + K \delta - \delta^K$. Because real conditional generator TV discrepancy $\delta$ is unknown on human play, E-CRT is evaluated as an exploratory comparator calibrated via match-level split-conformal p-values rather than an uncalibrated formal e-value.
2. **Exact Additive $E_\infty$:** Per-row mean-centered tilted forward pass (`max_log_e = 700.0` overflow guard) avoiding constant-offset distortion.
3. **Temporal GCM:** Bartlett HAC variance using consistent PSD $1/n$ autocovariance normalization with minimum sample guard (`min_samples = 4`).

---

## 5. Across-Round Aggregation, Honest Validity Contract & Sample-Size Bounds

1. **Marginal vs. Conditional Across-Round Contract:** A round e-value $E_r$ satisfying marginal $\mathbb{E}_{H_0}[E_r] \le 1$ is guaranteed to preserve validity under **marginal match averaging** (`match_marginal_mean_evalue`, $\bar{E}_{\text{match}} = \frac{1}{R}\sum_{r=1}^{R} E_r$, $\mathbb{E}_{H_0}[\bar{E}_{\text{match}}] \le 1$) even if latent nuisance states persist across rounds. By contrast, multiplicative cross-round compounding (`contemporaneous_portfolio_eprocess` / `sparse_toggle_wealth_trajectories`, uniform prior weights $1/K$) yields a formal anytime supermartingale **only** when conditional validity $\mathbb{E}_{H_0}[E_r \mid \mathcal{G}_{r-1}] \le 1$ holds given prior rounds' hidden states; in real matches where cross-round persistence may exist, portfolio log-wealth is treated as an **empirical match test statistic** calibrated via independent match-level split-conformal p-values!
2. **Exploratory `e-BH` Power Ceiling:** With bounded interaction tables (`aim G` in `[1, 11]`, `readiness G` in `[1, 4]`, `lambda = 0.5`), fixed-horizon marginal match e-values are bounded above (`<= 45.25`), which prevents sparse ban-wave rejections under plain `e-BH` at small $\alpha$. Primary calibrated operating points therefore use **within-domain, series-clustered split-conformal p-values** on both `max_log_wealth` and match-length-invariant `mean_round_e`.
3. **Domain-Separated Series-Clustered Units & Honest Sample-Size Limits:** Professional (`pro`) and matchmaking (`mm`) populations are **never pooled** in calibration or FPR reporting. Independent units are clustered by `series_id` (`pro`) and `match_id` (`mm`), and annotated cheater lobbies are strictly excluded from clean FPR counts. Zero false positives across $N$ clean independent clusters gives a 95% Clopper–Pearson upper bound $1 - 0.05^{1/N}$, and the minimum attainable contamination-adjusted conformal p-value is $\min(1, 1 / ((1 - \bar{\varepsilon})(N_{\text{cal}} + 1)))$.
