# Formal Mathematical & Computational Specification: `stationary-stepdown` v0.1.0

**Organization:** Transfinite Capital Research (`contact@transfinitecapital.com`, [https://transfinitecapital.com](https://transfinitecapital.com))  
**Repository:** [https://github.com/TransfiniteCapital/stationary-stepdown](https://github.com/TransfiniteCapital/stationary-stepdown)  
**Companion Working Paper:** `TC-WP-2026-01`, *"Familywise Error Control After Adaptive Strategy Search in Dependent, Conditionally Heteroskedastic Time Series"* ([PDF](https://transfinitecapital.com/papers/TC-WP-2026-01.pdf))  
**License:** MIT OR Apache-2.0  
**Safety & Supply-Chain Guarantee:** `#![forbid(unsafe_code)]`, Rust MSRV `1.78` (matching `Cargo.lock` format v4), zero external Rust crate dependencies (`std` only).

---

## 1. Scope and Cross-Reference to `TC-WP-2026-01` (v2.0)

This specification defines the mathematical formulas, numerical stability conventions, algebraic invariants, computational complexity, and bit-exact PRNG golden test vectors shared by the Rust core (`src/*.rs`) and the pure-Python/NumPy implementation (`python/stationary_stepdown/reference.py`).

| Component | Rust Module | Python Module | Companion Paper (`TC-WP-2026-01` v2.0) Cross-Reference |
| --- | --- | --- | --- |
| Deterministic PRNG (`SplitMix64`, `Xoshiro256StarStar`) | `src/prng.rs` | `reference.py` | Reproducible Monte Carlo & Computational Note |
| Circular Stationary & Circular Block Bootstrap Samplers | `src/bootstrap.rs` | `reference.py` | Exact circular centering ($\mathbb{E}^*[\bar{X}_{n,j}^*] = \bar{X}_{n,j}$) vs. moving-block boundary bias |
| Politis–White (2004, fn. 3) / Patton–Politis–White (2009) Block Length | `src/bootstrap.rs` | `reference.py` | Stationary-bootstrap bandwidth scaling ($b_n \to \infty, b_n = o(n^{1/2})$) |
| Scale-Normalized Bartlett HAC Long-Run Variance & Studentization | `src/stepdown.rs` | `reference.py` | Appendix Lemma A.2 (Bootstrap Bartlett HAC Consistency; Gonçalves & White 2002; Gonçalves & Vogelsang 2011) |
| Romano–Wolf (2005, 2016) Stepdown FWER Adjusted $p$-Values | `src/stepdown.rs` | `reference.py` | Theorem 3.8 (Post-Search & Fixed-Subset Asymptotic FWER Control under Stationary $\beta$-Mixing) |
| Lehmann–Romano (2005) / Romano–Wolf (2007) $k$-FWER & FDP-StepM | `src/stepdown.rs` | `reference.py` | Generalized $k$-FWER / FDP-StepM extensions (Romano & Wolf 2007; Romano, Shaikh & Wolf 2008) |
| Generic Sub-Gaussian & Sub-Gamma MI Generalization Bounds | `src/adaptive.rs` | `reference.py` | Generic MI core of Lemma 3.1 / Theorem 3.2 (excluding external $\Delta_{\mathrm{mix}}$ and embargo $\beta(g)$ remainders) |
| Sparse Trigger-Count-Capped Holdout Transcript Bound (`sparse_holdout_bound`) | `src/adaptive.rs` | `reference.py` | Proposition 3.5 (Sparse Reusable-Holdout Transcript Bound $\log \sum_{j=0}^{\min(B_0, T)} \binom{T}{j} Q^j$) & Proposition 3.9 |

---

## 2. Deterministic PRNG & Unbiased Index Sampling (`src/prng.rs`)

### 2.1 `SplitMix64` Seed Expander
Given a 64-bit unsigned integer state $x_k \in \{0, \dots, 2^{64}-1\}$ initialized at `seed` (all additions, multiplications, and shifts modulo $2^{64}$):
$$x_{k+1} = (x_k + \mathtt{0x9e3779b97f4a7c15}) \bmod 2^{64}$$
$$z_1 = \bigl((x_{k+1} \oplus (x_{k+1} \gg 30)) \cdot \mathtt{0xbf58476d1ce4e5b9}\bigr) \bmod 2^{64}$$
$$z_2 = \bigl((z_1 \oplus (z_1 \gg 27)) \cdot \mathtt{0x94d049bb133111eb}\bigr) \bmod 2^{64}$$
$$\mathrm{out}_{k+1} = z_2 \oplus (z_2 \gg 31).$$

### 2.2 `Xoshiro256StarStar` State & Transition (Blackman & Vigna 2021)
From `seed: u64`, initialize $(s_0, s_1, s_2, s_3)$ as the first four consecutive outputs of `SplitMix64(seed)`. Each call to `next_u64()` computes:
$$\mathrm{result} = \bigl(\mathrm{rotl}_{64}((s_1 \cdot 5) \bmod 2^{64},\, 7) \cdot 9\bigr) \bmod 2^{64}$$
followed by:
$$t = (s_1 \ll 17) \bmod 2^{64}, \quad s_2 \leftarrow s_2 \oplus s_0, \quad s_3 \leftarrow s_3 \oplus s_1, \quad s_1 \leftarrow s_1 \oplus s_2,$$
$$s_0 \leftarrow s_0 \oplus s_3, \quad s_2 \leftarrow s_2 \oplus t, \quad s_3 \leftarrow \mathrm{rotl}_{64}(s_3, 45).$$

### 2.3 Uniform Floating-Point & Unbiased Discrete Index Draws
- **53-bit IEEE-754 uniform double** (`next_f64` $\in [0, 1)$): $U = \lfloor \mathrm{next\_u64}() / 2^{11} \rfloor \cdot 2^{-53}$.
- **Exact unbiased uniform index** (`gen_index(n)` $\in \{0, \dots, n-1\}$ for $n \ge 1$): let $\tau(n) = (2^{64} - n) \bmod n$. Draw $r = \mathrm{next\_u64}()$ until $r \ge \tau(n)$, then return $r \bmod n$ (zero modulo bias under the uniform-word model).

---

## 3. Time-Series Block Bootstraps & Automatic Block-Length Selection (`src/bootstrap.rs`)

### 3.1 Politis–Romano (1994) Stationary Bootstrap
For sample size $n \ge 1$ and expected block length $b \ge 1$ ($p = 1/b \in (0, 1]$):
1. Draw $I_0 = \mathrm{gen\_index}(n)$.
2. For $t = 1, \dots, n-1$: draw $u_t = \mathrm{next\_f64}()$. If $u_t < p$, draw $I_t = \mathrm{gen\_index}(n)$; otherwise set $I_t = (I_{t-1} + 1) \bmod n$.

By circular wraparound, $I_t \sim \mathrm{Unif}\{0, \dots, n-1\}$ marginally for every $t$, so $\mathbb{E}^*[\bar{X}_{n,j}^*] = \bar{X}_{n,j}$ identically. Note that very short samples ($n$ tiny) or overly long stationary blocks ($b \ge n$) degrade the finite-sample bootstrap variance approximation even though the index law remains well-defined.

### 3.2 Politis–Romano (1992) Circular Block Bootstrap
For integer block length $b \ge 1$, draw $\lceil n / b \rceil$ starting positions $s_r = \mathrm{gen\_index}(n)$ and concatenate circular blocks $(s_r + \ell) \bmod n$ ($\ell = 0, \dots, b-1$), truncating at length $n$.
- **Inferential domain guard**: When $b \ge n$, every circular block resample is a cyclic permutation of the full sample, making $\bar{X}_j^* = \bar{X}_j$ identically and yielding a degenerate centered mean-test distribution. Accordingly, all statistical inference entrypoints (`romano_wolf_stepdown`, `k_fwer_stepdown`, `fdp_stepdown`) strictly reject `method = "circular"` with `block_len >= n_obs` (`INVALID_PARAMETER`), while the standalone index generator `bootstrap_indices` permits any integer $b \ge 1$.

### 3.3 Politis–White (2004, fn. 3) / Patton–Politis–White (2009) Optimal Block Length
Given a finite univariate series $x_0, \dots, x_{n-1}$:
- **Short-series & constant policy**: Series with $n < 4$, exact constant series ($x_t = x_0\ \forall t$), or series whose shifted residual scale satisfies $\max_t |e_t| \le 10^{-14} \max_t |x_t|$ return $b_{\mathrm{SB}} = 1.0$, $b_{\mathrm{CB}} = 1.0$, $M = 0$.
- **Power-of-2 pre-scaling & double-double normalized residuals**: When $\max_t |x_t| > 10^{150}$ or $0 < \max_t |x_t| < 10^{-150}$, observations are pre-scaled losslessly by exact binary power $2^{-e_{\max}}$ (`ldexp`). The mean $(\bar{x}_{\mathrm{hi}}, \bar{x}_{\mathrm{lo}})$ and centered residuals $e_t = (x_t - \bar{x}_{\mathrm{hi}}) - \bar{x}_{\mathrm{lo}}$ are accumulated via identical 106-bit Dekker–Knuth double-double arithmetic in Rust and Python, then normalized directly by $u_t = e_t / s \in [-1, 1]$ where $s = \max_t |e_t|$ (avoiding reciprocal `1 / s` overflow at subnormal/extreme scales).
- **Normalized autocovariances**: $\hat{R}_u(k) = n^{-1}\sum_{t=0}^{n-1-k} u_t u_{t+k}$ computed via 106-bit double-double dot products for $k = 0, \dots, M_{\max}$, where $K_N = \max(5, \lceil \sqrt{\log_{10} n} \rceil)$ and $M_{\max} = \min(\lceil \sqrt{n} \rceil + K_N, n - 1)$.
- **Published Politis & White (2004, footnote 3) truncation lag**: Find the smallest positive integer $\hat{m} \ge 1$ with $\hat{m} + K_N \le M_{\max}$ such that
  $$\left|\frac{\hat{R}_u(\hat{m} + j)}{\hat{R}_u(0)}\right| < 2\sqrt{\frac{\log_{10}(n)}{n}} \qquad \text{for all } j = 1, \dots, K_N.$$
  Set $M = \min(2\hat{m}, M_{\max})$ if found, else $M = M_{\max}$.
- **Flat-top trapezoidal kernel & PPW (2009) variance constants**:
  $$\lambda(s) = \begin{cases} 1 & |s| \le 1/2, \\ 2(1 - |s|) & 1/2 < |s| \le 1, \\ 0 & |s| > 1, \end{cases} \qquad \hat{G}_u = 2\sum_{k=1}^M \lambda(k/M)\, k\, \hat{R}_u(k),$$
  $$\hat{g}_u(0) = \max\!\left(\hat{R}_u(0) + 2\sum_{k=1}^M \lambda(k/M)\hat{R}_u(k),\; 10^{-12}\hat{R}_u(0)\right), \qquad \hat{D}_{\mathrm{SB},u} = 2\hat{g}_u(0)^2, \quad \hat{D}_{\mathrm{CB},u} = \frac{4}{3}\hat{g}_u(0)^2.$$
- Optimal block lengths (scale-invariant because $s^4$ cancels in $\hat{G}^2/\hat{D}$) clamped to $[1.0, \max(1.0, \min(\lceil 3\sqrt{n} \rceil, n/3))]$:
  $$\hat{b}_{\mathrm{SB}} = \left(\frac{2\hat{G}_u^2}{\hat{D}_{\mathrm{SB},u}}\right)^{1/3} n^{1/3}, \qquad \hat{b}_{\mathrm{CB}} = \left(\frac{2\hat{G}_u^2}{\hat{D}_{\mathrm{CB},u}}\right)^{1/3} n^{1/3}.$$
  Note: Reconstructing the unnormalized spectral constants $\hat{G} = s^2 \hat{G}_u$ and $\hat{D}_{\mathrm{SB}}, \hat{D}_{\mathrm{CB}} \propto s^4$ can overflow IEEE-754 `f64` at extreme input magnitudes (e.g. $s \gtrsim 10^{77}$); when overflow occurs, `optimal_block_length` explicitly returns `NON_FINITE_INPUT` rather than a silent invalid value.
- `optimal_block_length_columns` validates a rectangular matrix (`n_obs >= 1`, `n_hypotheses >= 1`, rejecting ragged columns with `INVALID_DIMENSION`) and returns per-column estimates plus cross-sectional medians.

---

## 4. Scale-Normalized HAC Multiple Testing (`src/stepdown.rs`)

### 4.1 Scale-Normalized Bartlett HAC Studentized Statistics
Given $X \in \mathbb{R}^{n \times m}$ ($n \ge 2, m \ge 1$) and null mean vector $\mu_0 \in \mathbb{R}^m$ (default $0$):
- Default lag (Newey & West 1994): $L = \min(\lfloor 4(n/100)^{2/9} \rfloor,\, n - 1)$.
- For each column $j$, check exact constancy ($X_{t,j} = X_{0,j}\ \forall t$) **before** floating-point summation. For extreme magnitudes ($\max_t |X_{t,j}| > 10^{150}$ or $< 10^{-150}$), apply a lossless binary power-of-2 exponent shift $2^{-e_{\max}}$. Compute the 106-bit Dekker–Knuth double-double mean $(\bar{X}_{\mathrm{hi},j}, \bar{X}_{\mathrm{lo},j})$ (using Knuth `TwoSum` and non-FMA Veltkamp `TwoProd`, implemented identically in Rust and Python), preserve the low-order correction through centering $e_{t,j} = (X_{t,j} - \bar{X}_{\mathrm{hi},j}) - \bar{X}_{\mathrm{lo},j}$, and form residual scale $s_j = \max_t |e_{t,j}|$ and value scale $v_j = \max_t |X_{t,j}|$.
- **Scale-aware degeneracy guard**: If exact constant, or $s_j \le 10^{-14} v_j$, or unit-scaled Bartlett LRV $\hat{\omega}_{u,j}^2 \le 10^{-30}$:
  - If $|\bar{X}_j - \mu_{0,j}| \le 10^{-14} \max(v_j, |\mu_{0,j}|, 1.0)$: mark column as zero-variance null ($t_j = 0$, $\hat{\mathrm{SE}}_j = 0$, $t_j^{*(b)} = 0$ for all $b$).
  - Otherwise return `ZERO_VARIANCE`.
- Otherwise normalize $u_{t,j} = e_{t,j} / s_j \in [-1, 1]$, compute the 106-bit double-double Bartlett LRV $\hat{\omega}_{u,j}^2 = \max(0, \hat{\gamma}_{u,j}(0) + 2\sum_{\ell=1}^L (1 - \frac{\ell}{L+1})\hat{\gamma}_{u,j}(\ell))$ via identical axis-0 double-double inner products in both Rust and Python (eliminating scalar vs. `np.einsum` reduction drift), and evaluate the scale-invariant statistic in double-double precision before final binary64 rounding:
  $$t_j = \frac{\sqrt{n}\bigl((\bar{X}_j - \mu_{0,j}) / s_j\bigr)}{\hat{\omega}_{u,j}}, \qquad \hat{\mathrm{SE}}_j = \frac{s_j}{\sqrt{n}}\hat{\omega}_{u,j}.$$
  Every intermediate statistic is checked for finiteness (`NON_FINITE_INPUT` on overflow) and signed zero `-0.0` is canonicalized to `+0.0`.
- Alternative mapping: `greater` sets $T_j = t_j$; `two_sided` sets $T_j = |t_j|$.

### 4.2 Centered Bootstrap Studentization
A shared bootstrap index sequence $I^{(b)} \in \{0, \dots, n-1\}^n$ is applied jointly across all $m$ columns. To eliminate anchor-relative and translated-series cancellation, each bootstrap resample operates directly on the pre-centered unit-scaled residuals $z_{t,j}^{(b)} = u_{I_t^{(b)}, j} \in [-1, 1]$ using the identical 106-bit Dekker–Knuth double-double mean $(\bar{z}_{\mathrm{hi},j}^{(b)}, \bar{z}_{\mathrm{lo},j}^{(b)}) = n^{-1}\sum_{t=0}^{n-1} z_{t,j}^{(b)} = (\bar{X}_j^{*(b)} - \bar{X}_j)/s_j$. Resample residuals $r_{t,j}^{(b)} = (z_{t,j}^{(b)} - \bar{z}_{\mathrm{hi},j}^{(b)}) - \bar{z}_{\mathrm{lo},j}^{(b)}$ are scaled by $s_{r,j}^{(b)} = \max_t |r_{t,j}^{(b)}|$ and normalized to $w_{t,j}^{(b)} = r_{t,j}^{(b)} / s_{r,j}^{(b)}$ for identical 106-bit double-double Bartlett HAC evaluation across Rust and Python. If all raw sampled values are identical, or $s_{r,j}^{(b)} \le 10^{-14}\max(1, v_j/s_j)$, or $\hat{\omega}_{w,j}^{(b)2} \le 10^{-30}$, $t_j^{*(b)} = 0$ when $|\bar{z}_j^{(b)}| \le 10^{-14}$, else $t_j^{*(b)} = \sqrt{n}\,\bar{z}_j^{(b)} / \hat{\omega}_{u,j}$.

### 4.3 Romano–Wolf (2005, 2016) Stepdown FWER
Sort indices into $\pi = (r_0, \dots, r_{m-1})$ by descending $T_j$ (after canonicalizing `-0.0 -> +0.0`), breaking exact ties deterministically by ascending index $j$. To ensure mathematically exact rational ties (such as 1-ULP IEEE-754 `sqrt`/division rounding differences) are counted inclusively and identically across Rust and Python, every exceedance indicator $\mathbf{1}(a \ge b)$ is evaluated with scale-aware relative tie tolerance $a + 10^{-12}\max(|b|, 1) \ge b$. With suffix maxima $M_s^{*(b)} = \max_{u \ge s} T_{r_u}^{*(b)}$:
$$p_j^{\mathrm{raw}} = \frac{1 + \sum_{b=1}^{B} \mathbf{1}\!\left(T_j^{*(b)} \ge T_j\right)}{B + 1}, \qquad p_j^{\mathrm{ss}} = \frac{1 + \sum_{b=1}^{B} \mathbf{1}\!\left(M_0^{*(b)} \ge T_j\right)}{B + 1},$$
$$\tilde{p}_{r_s} = \frac{1 + \sum_{b=1}^{B} \mathbf{1}\!\left(M_s^{*(b)} \ge T_{r_s}\right)}{B + 1}, \qquad p_{r_0}^{\mathrm{adj}} = \tilde{p}_{r_0}, \qquad p_{r_s}^{\mathrm{adj}} = \max\!\left(p_{r_{s-1}}^{\mathrm{adj}},\; \tilde{p}_{r_s}\right).$$

**Separation of Algebraic Finite-Sample Properties vs. Asymptotic Statistical Control:**
- *Deterministic algebraic properties (hold for every finite $n, m, B$):* (i) all $p$-values lie on the discrete lattice $\{1/(B+1), \dots, 1\}$ (preventing zero Monte Carlo $p$-values); (ii) $p_j^{\mathrm{raw}} \le p_j^{\mathrm{adj}} \le p_j^{\mathrm{ss}}$ for all $j$; (iii) $p_{r_0}^{\mathrm{adj}} \le \dots \le p_{r_{m-1}}^{\mathrm{adj}}$ (non-decreasing along $\pi$); (iv) under ordinary 1-FWER, a zero-variance null column has $t_j = 0, p_j^{\mathrm{raw}} = 1 \implies p_j^{\mathrm{adj}} = 1$ and never rejects.
- *Statistical Type-I control (asymptotic):* Strong FWER control $\limsup_{n\to\infty}\mathrm{FWER}_n \le \alpha$ holds asymptotically under stationary $\beta$-mixing, moment, and bandwidth scaling ($b_n \to \infty, b_n = o(n^{1/2}), L_n \to \infty, L_n/b_n \to 0$) per `TC-WP-2026-01` Theorem 3.8 and Romano & Wolf (2005). Centered empirical block bootstrap does **not** guarantee exact finite-sample super-uniformity on tiny samples (e.g. $n = 2$).

### 4.4 Lehmann–Romano (2005) / Romano–Wolf (2007) $k$-FWER & Coherent FDP-StepM
For $1 \le k \le m$ ($k = 0$ or $k > m$ returns `INVALID_PARAMETER`), let $A_1 = \{0, \dots, m-1\}$ and $K_{\mathrm{full}}^{*(b)} = k\text{-}\max_{j \in A_1} T_j^{*(b)}$:
- **Initial stage ($0 \le s < k$)**: Because fewer than $k - 1$ hypotheses precede $r_s$ for $s < k - 1$ (and stepping down begins only after at least $k$ hypotheses have been rejected), the initial $k$ ordered hypotheses use the full-set $k$-maximum $K_{\mathrm{full}}^{*(b)}$:
  $$\tilde{p}_{r_s}^{(k)} = \frac{1 + \sum_{b=1}^{B} \mathbf{1}\!\left(K_{\mathrm{full}}^{*(b)} \ge T_{r_s}\right)}{B + 1}, \qquad p_{r_s}^{(k),\mathrm{adj}} = \max\!\left(p_{r_{s-1}}^{(k),\mathrm{adj}},\; \tilde{p}_{r_s}^{(k)}\right) \quad (0 \le s < k, \; p_{r_{-1}} = 0).$$
- **Stepdown stage ($k \le s < m$) — Exact fixed-subset branch (`k_step_mode = "exact"`, or `"auto"` when $\binom{s}{k-1} \le N_{\max}$)**: Implements the fixed-subset $k$-FWER stepdown construction of Romano & Wolf (2007, Algorithm 2.1 and Section 3.1) with inclusive Monte Carlo exceedance counts:
  $$\tilde{p}_{r_s}^{(k),\mathrm{exact}} = \max_{I \subset \{r_0,\dots,r_{s-1}\},\, |I| = k-1} \frac{1 + \sum_{b=1}^{B} \mathbf{1}\!\left(k\text{-}\max_{j \in I \cup N_s} T_j^{*(b)} \ge T_{r_s}\right)}{B + 1}.$$
- **Stepdown stage ($k \le s < m$) — Separately derived conservative pointwise envelope (`k_step_mode = "envelope"`, or fallback when $\binom{s}{k-1} > N_{\max}$)**: Uses
  $$U_b^{(k, s)} = \max_{|I|=k-1} k\text{-}\max_{j \in I \cup N_s} T_j^{*(b)} = \min\!\left(\max_{j \in N_s} T_j^{*(b)},\; K_{\mathrm{full}}^{*(b)}\right),$$
  which dominates every fixed-subset critical-value calculation ($\tilde{p}_{r_s}^{(k),\mathrm{env}} \ge \tilde{p}_{r_s}^{(k),\mathrm{exact}}$) and is provably non-increasing in $k$ pointwise for every $b$ and $s$.
- **Zero-variance null qualification under $k$-FWER**: Because $k$-FWER permits up to $k-1$ false rejections, a zero-variance null column ($T_j = 0$) can receive $p_j^{(k),\mathrm{adj}} < 1$ when $k$ approaches $m$ and the $k$-th largest bootstrap statistic is negative under one-sided testing; this is permitted by the $\limsup_{n\to\infty}\mathbb{P}(V \ge k) \le \alpha$ criterion.
- **Coherent cross-$k$ FDP-StepM (`fdp_stepdown`)**: Targets asymptotic FDP control $\limsup_{n\to\infty}\mathbb{P}(\mathrm{FDP} > \gamma) \le \alpha$ under stationary $\beta$-mixing conditions. To preserve the rejection-set nesting $\mathcal{R}_1 \subseteq \mathcal{R}_2 \subseteq \dots \subseteq \mathcal{R}_m$ required by Romano & Wolf (2007, Algorithm 4.1, Proof of Theorem 4.1), `fdp_stepdown` **never** mixes exact enumeration at small $k$ with the conservative pointwise envelope at larger $k$. Under `k_step_mode = "auto"`, if any active step along the sweep exceeds `max_subsets`, the entire sweep is evaluated coherently in `Envelope` mode from $k = 1$. Stopping evaluates the strict inequality $(N_k + 1)\gamma < k$ using **exact rational arithmetic** on the IEEE-754 binary rational value $\gamma = m_\gamma \cdot 2^{-s_\gamma}$ (i.e., exact integer test $(N_k + 1)\cdot m_\gamma < k \cdot 2^{s_\gamma}$ in Rust `u128` and Python `fractions.Fraction(gamma)`), eliminating floating-point product rounding at rational boundaries such as $\gamma \approx 1/3$.

---

## 5. Generic Mutual-Information & Sparse-Holdout Bounds (`src/adaptive.rs`)

All functions in `src/adaptive.rs` evaluate algebraic MI bounds given externally justified tail and effective-sample-size parameters. Dependent-data mixing remainders ($\Delta_{\mathrm{mix}}$) and holdout embargo terms ($\beta(g)$) from `TC-WP-2026-01` Theorem 3.2 and Proposition 3.5 are additive external terms not inferred automatically from $(n_{\mathrm{eff}}, \sigma, c)$.

- **Range-safe sub-Gaussian & sub-Gamma evaluation**: Forward evaluations of $\sigma\sqrt{2I/n_{\mathrm{eff}}}$, $\sqrt{2\nu I/n_{\mathrm{eff}}}$, and $cI/n_{\mathrm{eff}}$ use exact IEEE-754 binary exponent splitting (`frexp` / `ldexp`), preserving full 53-bit significand precision across the entire IEEE-754 exponent range without squaring $\sigma$ or prematurely dividing $I / n_{\mathrm{eff}}$. Log-space arithmetic is used for dual-optimizer (`optimal_lambda`) and inverse MI (`max_mutual_info_for_gap`) scaling. Any result exceeding finite `f64` range returns `NON_FINITE_INPUT` consistently in both Rust and Python.
- **Sub-Gamma interior optimizer**: An interior optimizer $\lambda^* \in (0, n_{\mathrm{eff}}/c)$ is attained iff $\nu > 0$ and $I > 0$; when $\nu = 0, c > 0, I > 0$, `optimal_lambda` is `None`.
- **Sequential adaptive query budget (`adaptive_query_budget`)**:
  - Worst-case chain-rule per-round leakage: $\iota_{\mathrm{naive}} = b_q \ln 2$.
  - Gated-channel per-round leakage (one silent symbol with probability $1-q$ plus $2^{b_q}$ triggered payload symbols with total probability $q$): $\iota_{\mathrm{gated}} = b_q \ln 2$ if $q = 1$, else $\min(h_2(q) + q b_q \ln 2,\; \ln(2^{b_q} + 1))$, where $h_2(q) = -p\ln p - (1-p)\operatorname{log1p}(-p)$ with $p = \min(q, 1-q)$ avoids catastrophic cancellation for small trigger probabilities (e.g. $q = 10^{-17}$).
  - Exact 64-bit monotone integer inversion: `cardinality_cap_unbounded` is evaluated via the forward-bound predicate $B(\ln M) \le \varepsilon$ (setting all three `max_queries_*` fields to `None` whenever true). Otherwise, each `max_queries_*` budget is computed by an exact 64-bit monotone binary search over $q \in [0, 2^{64}-1]$ using an exponent-normalized 106-bit double-double forward-gap predicate (including 106-bit $\ln q$ for non-adaptive budgets), establishing feasibility at $q_{\max}$, infeasibility at $q_{\max}+1$, and overflow-safe saturation to `u64::MAX` (`18446744073709551615`) when all 64-bit counts are feasible.
- **Sparse trigger-count-capped reusable holdout (`sparse_holdout_bound`, `TC-WP-2026-01` Prop. 3.5)**:
  Computes $I_{\mathrm{sparse}} = \min\!\bigl(\log \sum_{j=0}^{\min(B_0, T)} \binom{T}{j} Q^j,\; \ln M\bigr)$ in $O(1)$ memory: uses the exact $O(1)$ Binomial Theorem formula $T \ln(1 + Q)$ whenever $B_0 \ge T$, and an $O(1)$-memory streaming log-sum-exp accumulator for $0 < B_0 < T$ (capped at `MAX_SPARSE_EXACT_TRIGGERS = 1_000_000`, returning `INVALID_PARAMETER` above that cap in both Rust and Python).

---

## 6. JSON Protocol, Parallelism, Validation & Complexity

- **Lossless 64-bit integer JSON & RFC 8259 (`src/json.rs`)**: `JsonValue::Uint(u64)` and `JsonValue::Int(i64)` preserve exact 64-bit seeds ($> 2^{53}$) and `u64::MAX` query budgets without `f64` rounding. Rejects non-hex `\uXXXX`, unpaired surrogates, duplicate object keys, and nesting deeper than `MAX_JSON_DEPTH = 64`; decodes valid UTF-16 surrogate pairs (e.g. `\uD834\uDD1E`).
- **Unified Python validation (`core.py`)**: All argument types, `bool`-as-`int` rejections, `u64` seed bounds (`0 <= seed < 2^64`), circular integer `block_len < n_obs`, and finiteness checks execute before selecting Rust or pure-Python fallback, raising identical `StationaryStepdownError` codes.
- **Deterministic chunked parallelism**: Bootstrap index chunks (up to 256 draws) are generated sequentially from the single PRNG stream before `std::thread::scope` evaluates disjoint rows.

### Asymptotic Time & Space Complexity
Let $n$ be observations, $m$ hypotheses, $B$ bootstrap draws, $L$ Bartlett HAC lag ($L = \mathcal{O}(n^{2/9})$ by default), and $N_{\max}$ the subset cap:

| Procedure | Time Complexity | Working Memory |
| --- | --- | --- |
| Standalone CLI `bootstrap` ($B$ draws returned as JSON) | $\mathcal{O}(B n)$ | $\mathcal{O}(B n)$ |
| Inference precomputation (`prepare_bootstrap_context`) | $\mathcal{O}\!\bigl(B n m (L + 1) + m \log m\bigr)$ | $\mathcal{O}\!\bigl(n m + B m + \min(B, 256)\, n\bigr)$ |
| Romano–Wolf Stepdown FWER (`romano_wolf_stepdown`) | $\mathcal{O}\!\bigl(B n m (L + 1) + B m + m \log m\bigr)$ | $\mathcal{O}\!\bigl(n m + B m + \min(B, 256)\, n\bigr)$ |
| $k$-FWER StepM (`k_fwer_stepdown`) — `Auto` | $\mathcal{O}\!\bigl(B n m (L + 1) + B m^2 \max\{1, \min(\binom{m}{k-1}, N_{\max})\}\bigr)$ | $\mathcal{O}\!\bigl(n m + B m + \min(B, 256)\, n\bigr)$ |
| $k$-FWER StepM (`k_fwer_stepdown`) — `Exact` (uncapped) | $\mathcal{O}\!\bigl(B n m (L + 1) + B m^2 \binom{m}{k-1}\bigr)$ | $\mathcal{O}\!\bigl(n m + B m + \min(B, 256)\, n\bigr)$ |
| $k$-FWER StepM (`k_fwer_stepdown`) — `Envelope` | $\mathcal{O}\!\bigl(B n m (L + 1) + B m^2\bigr)$ | $\mathcal{O}\!\bigl(n m + B m + \min(B, 256)\, n\bigr)$ |
| Coherent FDP-StepM (`fdp_stepdown`) | Single $\mathcal{O}(B n m (L + 1))$ bootstrap pass + coherent sweep over $k = 1 \dots k_{\mathrm{final}}$ | $\mathcal{O}\!\bigl(n m + B m + \min(B, 256)\, n\bigr)$ |
| Patton–Politis–White block length (`optimal_block_length`) | $\mathcal{O}(n^{3/2})$ per column ($\mathcal{O}(m n^{3/2})$ matrix) | $\mathcal{O}(n)$ |
| Generic MI bounds, query budget & sparse holdout | $\mathcal{O}(1)$ (`sparse_holdout_bound`: $\mathcal{O}(1)$ when $B_0 = 0$ or $B_0 \ge T$; $\mathcal{O}(B_0)$ streaming when $0 < B_0 < T$) | $\mathcal{O}(1)$ |

---

## 7. Deterministic Golden Test Vectors

Verified literally in both `src/lib.rs` (`cargo test --release`) and `tests/test_differential.py` (`test_literal_prng_and_bootstrap_golden_vectors`):

### 7.1 `seed = 0`
- **`SplitMix64(0)` / `Xoshiro256StarStar::from_seed(0)` initial state**: `0xe220a8397b1dcdaf`, `0x6e789e6aa1b965f4`, `0x06c45d188009454f`, `0xf88bb8a8724c81ec`
- **`Xoshiro256StarStar::from_seed(0)` first 4 `next_u64()`**: `0x99ec5f36cb75f2b4`, `0xbf6e1f784956452a`, `0x1a5f849d4933e6e0`, `0x6aa594f1262d2d2c`
- **First 4 `next_f64()`**: `0.6012629994179048`, `0.7477740925472398`, `0.10301998939503632`, `0.4165890778296456`
- **First 8 `gen_index(10)`**: `[0, 2, 8, 2, 7, 8, 4, 3]`
- **`stationary_bootstrap_indices(10, 4.0, seed=0)`**: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 3]`
- **`circular_block_bootstrap_indices(10, 4, seed=0)`**: `[0, 1, 2, 3, 2, 3, 4, 5, 8, 9]`

### 7.2 `seed = 42`
- **`SplitMix64(42)` / `Xoshiro256StarStar::from_seed(42)` initial state**: `0xbdd732262feb6e95`, `0x28efe333b266f103`, `0x47526757130f9f52`, `0x581ce1ff0e4ae394`
- **`Xoshiro256StarStar::from_seed(42)` first 4 `next_u64()`**: `0x15780b2e0c2ec716`, `0x6104d9866d113a7e`, `0xae17533239e499a1`, `0xecb8ad4703b360a1`
- **First 4 `next_f64()`**: `0.08386297105988216`, `0.3789802506626686`, `0.6800434110281394`, `0.9246929453253876`
- **First 8 `gen_index(10)`**: `[2, 2, 9, 3, 6, 4, 4, 7]`
- **`stationary_bootstrap_indices(10, 4.0, seed=42)`**: `[2, 3, 4, 5, 6, 7, 8, 9, 0, 1]`
- **`circular_block_bootstrap_indices(10, 4, seed=42)`**: `[2, 3, 4, 5, 2, 3, 4, 5, 9, 0]`
