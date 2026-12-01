# Mathematical Model (`Server-Native E-AUDIT`)

---

## 1. Causal Null Hypothesis & Exact Policy Cancellation

For round $r$ of length $T$, let $O_{1:T}^{\text{team}}$ denote the 5-player team's causal observation history (union of unsmoked LoS cones + calibrated acoustic envelope + kill-feed), $W_{1:T}$ the hidden enemy trajectories, and $A_{1:T}$ the audited player's actions. Under the clean-player null $\mathcal{H}_0$, the unknown, arbitrary human policy $\prod_t \pi(A_t \mid O_{\le t}^{\text{team}}, A_{<t})$ **cancels identically** from the smoothed hidden-world posterior:

$$
P_{\mathcal{H}_0}\!\left(W_{1:T} \,\Big|\, O_{1:T}^{\text{team}}, A_{1:T}\right)
= \frac{\prod_{t=1}^T P(W_t \mid W_{<t}, A_{<t})\,P(O_t^{\text{team}} \mid W_{\le t}, A_{<t})}
       {\int \prod_{t=1}^T P(w_t \mid w_{<t}, A_{<t})\,P(O_t^{\text{team}} \mid w_{\le t}, A_{<t})\,dw_{1:T}}
\equiv b_r^{\text{smooth}}\!\left(W_{1:T} \mid O_{1:T}^{\text{team}}, A_{1:T}\right)
$$

**Consequence:** Player skill rank (Gold Nova vs. Tier-1 HLTV Pro) cancels out identically.

---

## 2. NavMesh Twisted Reflected Multi-Marginal Schrödinger Bridge

On a CS2 map's walkable NavMesh graph $G = (V, E)$ (`awpy.NavMesh`, $|V| \approx 1{,}500\text{–}3{,}500$), zero-flux Neumann wall boundaries hold **automatically** (no edges cross walls). Define the **Team-Union Feynman–Kac Potential** $V_t(x; O_t^{\text{team}})$:

$$
V_t(x) = \underbrace{\gamma_{\text{LoS}}\,\mathbb{I}\!\left[x \in \bigcup_{k \in \text{team}} (\mathcal{V}_t^k \setminus \text{Smoke}_t)\right]}_{\text{Negative LoS Killing (empty hallways)}}
       - \underbrace{\sum_{s \in \mathcal{S}_t} P_{\text{aud}}(s \to \text{team})\,\log\mathcal{L}(s \mid x)}_{\text{Calibrated Acoustic Attraction}}
$$

Given multi-marginal sighting pins $\mu_{t_k}$ (spawns, confirmed visual sightings, death ticks), exact log-domain Forward–Backward propagation over CSR edges (`e_audit_csr_log_step` in C++20 + OpenMP) solves the Twisted Reflected Schrödinger Bridge and draws $M = 64$ exchangeable counterfactual hidden trajectories $\widetilde{W}_r^{(1:M)}$ via exact backward ancestral sampling:

$$
P\!\left(X_t = j \,\Big|\, X_{t+1} = i, O_{1:T}^{\text{team}}\right) \propto \alpha_t(j)\, P(i \mid j)
$$

---

## 3. Exact 5!-Enumerated Rao-Blackwellized PMBM Filter

Because CS2 enforces at most 5 alive enemies (`5! = 120`), exact multi-target identity association enumerates all $N! \le 120$ permutations in one vectorized operation (zero Murty/Gibbs approximation). Discrete locomotion modes $m_t \in \{\text{still}, \text{walk}, \text{run}\}$ are marginalized analytically so **silence under high audibility** shifts posterior probability away from `run` toward `{still, walk}`.

---

## 4. Misspecification-Proof Model-X Trajectory E-CRT & No-Free-Advantage Theorem

Let $g_\theta(W_r, A_r, O_r) > 0$ be any occluded-only scorer (masked strictly to $V_t^{\text{team}} = 0$ ticks so pure aimbots do not confound wallhack detection). Given $M$ counterfactual trajectories $\widetilde{W}_r^{(1:M)} \sim b_r^{\text{smooth}}$:

$$
E_r^{\text{E-CRT}}(M) = \frac{g_\theta(W_r, A_r, O_r)}{\frac{1}{M+1}\!\left(g_\theta(W_r, A_r, O_r) + \sum_{m=1}^{M} g_\theta(\widetilde{W}_r^{(m)}, A_r, O_r)\right)}, \qquad \mathbb{E}_{\mathcal{H}_0}\!\left[E_r^{\text{E-CRT}}(M)\right] = 1
$$

### Sparse-Toggle Mixture E-Process

Catches clutch-only closet ESP at any unknown toggle rate $\rho \in (0, 1]$ without bleeding wealth on clean rounds:

$$
M_R^{\text{mix}} = \sum_{k=1}^K w_k \prod_{r=1}^R \Big[(1 - \rho_k) + \rho_k\, E_r^{\text{E-CRT}}(M)\Big], \qquad \mathbb{P}_{\mathcal{H}_0}\!\left(\exists R:\, M_R^{\text{mix}} \ge \frac{1}{\alpha}\right) \le \alpha
$$

### e-Shiryaev-Roberts Burst Detector

Catches sudden tournament-only cheating bursts with guaranteed average run length $\text{ARL}_0 \ge 1/\alpha$:

$$
R_r = (R_{r-1} + 1)\, E_r
$$

### No-Free-Advantage Theorem

Combining Russo–Zou sub-Gaussian bounds with Massey's causal Directed Information caps the win-rate gain $\Delta U$ of any closet cheater staying undetected over $R$ rounds at confidence $1 - \alpha$:

$$
\Delta U \le \sqrt{\frac{H_{\text{eff}}\,\log(1/\alpha)}{2 R}} \xrightarrow{R \to \infty} 0
$$
