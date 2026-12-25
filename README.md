# stationary-stepdown

**Stationary-bootstrap Romano–Wolf stepdown multiple testing, $k$-FWER / FDP control, and information-theoretic adaptive generalization bounds for dependent time series.**

Developed and maintained by **Transfinite Capital Research** (`contact@transfinitecapital.com`, [transfinitecapital.com](https://transfinitecapital.com)).  
Source repository: [https://github.com/TransfiniteCapital/stationary-stepdown](https://github.com/TransfiniteCapital/stationary-stepdown) · Official Zenodo DOI: [10.5281/zenodo.25636244](https://doi.org/10.5281/zenodo.25636244).

---

## Design Principles

- **Zero external Rust crate dependencies**: Builds and tests 100% offline using only the Rust standard library (`std`, MSRV `1.78`).
- **Zero `unsafe` code**: Enforced crate-wide via `#![forbid(unsafe_code)]`.
- **Cross-language deterministic reproducibility**: Uses an explicitly specified `SplitMix64` + `Xoshiro256StarStar` PRNG with lossless 64-bit integer JSON transport, verified across Rust and the pure-Python/NumPy implementation (`python/stationary_stepdown/reference.py`) to `< 1e-10`.
- **Zero-friction Python interop**: The compiled Rust release binary (`stationary-stepdown`) exposes an RFC-8259 JSON stdin/stdout CLI wrapped by `python/stationary_stepdown/core.py` with unified pre-dispatch validation and transparent pure-NumPy fallback.
- **Formal specification & scholarly metadata**: Mathematical definitions, numerical guards, complexity bounds, and PRNG golden test vectors are documented in [`docs/SPECIFICATION.md`](docs/SPECIFICATION.md), accompanied by [`CITATION.cff`](CITATION.cff) (CFF 1.2.0), [`codemeta.json`](codemeta.json) (CodeMeta 2.0 + Schema.org), and a JOSS submission draft in [`docs/joss/paper.md`](docs/joss/paper.md).

---

## Implemented Statistical Methods

### 1. Deterministic Resampling & Automatic Block-Length Selection (`src/prng.rs`, `src/bootstrap.rs`)
- **Politis–Romano Stationary Bootstrap (1994)**: Geometric block lengths $L \sim \mathrm{Geom}(p)$ with expected block length $b = 1/p$ and circular wraparound (preserving exact marginal centering $\mathbb{E}^*[\bar{X}_{n,j}^*] = \bar{X}_{n,j}$).
- **Circular Block Bootstrap (Politis & Romano 1992)**: Fixed block length $b \ge 1$ with circular wraparound (`block_len < n_obs` enforced in mean-test inference APIs to exclude degenerate full-sample permutations; any $b \ge 1$ allowed in standalone `bootstrap_indices`).
- **Automatic Optimal Block-Length Selector**: Politis & White (2004, footnote 3) adaptive truncation rule with the Patton, Politis & White (2009) spectral variance correction ($\hat{D}_{\mathrm{SB}} = 2 \hat{g}(0)^2$, $\hat{D}_{\mathrm{CB}} = \frac{4}{3} \hat{g}(0)^2$), exact constant-column detection, and scale-normalized autocovariances.

### 2. Dependent Multiple Hypothesis Testing (`src/stepdown.rs`)
Given an $n \times m$ matrix of test-statistic observations across $n$ time steps and $m$ hypotheses:
- **Scale-Normalized Double-Double Newey–West / Bartlett HAC Studentized Statistics**: Exact constant-column detection, lossless binary power-of-2 pre-scaling at extreme magnitudes, 106-bit Dekker–Knuth double-double (`TwoSum` and non-FMA Veltkamp `TwoProd`) mean centering (`centered_t = (x_t - mean_hi) - mean_lo`), residual scale normalization, unit-residual bootstrap centering, and identical double-double Bartlett HAC inner-product reductions across Rust and Python (eliminating translated-series cancellation and cross-backend reduction drift), with positive semi-definite Bartlett long-run variance (automatic lag $L = \lfloor 4(n/100)^{2/9} \rfloor$ or user-supplied lag) and one-sided (`greater`) or two-sided (`two_sided`) Studentized statistics.
- **Romano–Wolf (2005, 2016) Stepdown FWER**: Centered bootstrap Studentized statistics across $B$ resamples yielding non-decreasing adjusted $p$-values on the discrete $\{1/(B+1), \dots, 1\}$ lattice with $p^{\mathrm{raw}} \le p^{\mathrm{adj}} \le p^{\mathrm{ss}}$ and asymptotic FWER control under stationary $\beta$-mixing conditions.
- **Lehmann–Romano (2005) / Romano–Wolf (2007) $k$-FWER StepM**: The exact branch implements the fixed-subset $k$-FWER stepdown construction of Romano & Wolf (2007, Algorithm 2.1 and Section 3.1) using inclusive Monte Carlo exceedance counts. When exhaustive enumeration exceeds `max_subsets` (or when `k_step_mode="envelope"`), the software applies a separately derived conservative pointwise envelope $U_b = \min(\max_{j \in N_s} T_j^{*(b)},\, k\text{-}\max_{j \in A_1} T_j^{*(b)})$ that dominates every fixed-subset critical-value calculation.
- **Coherent FDP-StepM (Romano & Wolf 2007, Algorithm 4.1)**: Targets asymptotic FDP control $\limsup_{n\to\infty}\mathbb{P}(\mathrm{FDP} > \gamma) \le \alpha$ using exact rational IEEE-754 stopping comparisons ($(N_k + 1)\gamma < k$) and a single coherent subset mode across all $k$, guaranteeing nested rejection sets $\mathcal{R}_1 \subseteq \mathcal{R}_2 \subseteq \dots \subseteq \mathcal{R}_m$.

### 3. Generic Mutual-Information & Sparse-Holdout Bounds (`src/adaptive.rs`)
Generic calculators requiring externally justified tail and effective-sample-size parameters (dependent mixing remainders $\Delta_{\mathrm{mix}}$ and holdout embargo terms $\beta(g)$ from `TC-WP-2026-01` are external additive corrections):
- **Range-Safe Sub-Gaussian & Sub-Gamma Bounds** (Russo & Zou 2020; Xu & Raginsky 2017): $\sigma \sqrt{2 I(S; W) / n_{\mathrm{eff}}}$ and $\sqrt{2 \nu I(S; W) / n_{\mathrm{eff}}} + c I(S; W) / n_{\mathrm{eff}}$ evaluated via exact IEEE-754 `frexp`/`ldexp` binary exponent splitting (with log-space dual-optimizer and inverse MI evaluation).
- **Sequential Adaptive Query Budget (`adaptive_query_budget`)**: Worst-case chain-rule, per-round gated-channel (`log1p(-p)` binary entropy), and non-adaptive logarithmic bounds with exact 64-bit monotone binary search over $[0, 2^{64}-1]$ (overflow-safe `u64::MAX` saturation and consistent finite-cardinality cap handling returning `None` when $B(\ln M) \le \varepsilon$).
- **Sparse Trigger-Count-Capped Holdout (`sparse_holdout_bound`)**: Numerically stable log-space evaluation of `TC-WP-2026-01` Proposition 3.5's transcript bound $\log \sum_{j=0}^{\min(B_0, T)} \binom{T}{j} Q^j$ and its logarithmic envelope $B_0 \log(Q T + 1)$.

---

## Installation, Build & Verification

### Rust Crate & Release Binary
```bash
cargo clippy --all-targets --release -- -D warnings
cargo test --release
cargo build --release
```
The compiled binary is written to `target/release/stationary-stepdown` (or `target/release/stationary-stepdown.exe` on Windows).

### Python Package & Binary Discovery
```bash
pip install .            # or editable: pip install -e .
```
Note: `pip install .` installs the Python package and pure-NumPy implementation without compiling Rust. When a compiled Rust binary is present, `stationary_stepdown.core` resolves it in the following order: (1) explicit `binary_path`, (2) `STATIONARY_STEPDOWN_BIN` environment variable, (3) package-local `target/release/stationary-stepdown(.exe)` or `target/debug/...`, (4) `stationary-stepdown` on `PATH`. Set `STATIONARY_STEPDOWN_FORCE_FALLBACK=1` to force the pure-NumPy backend.

### Differential & Regression Verification
```bash
python tests/test_differential.py
# or with pytest installed:
pytest
```

### Reproducible Performance Benchmark
```bash
python benches/run_benchmark.py
```
Measured on $n = 1{,}000$ observations, $m = 50$ AR(1) ($\rho = 0.5$) Student-$t_5$ hypotheses, $B = 2{,}000$ Stationary Bootstrap resamples ($b = 10$, Newey–West HAC lag $L = 6$, full bootstrap Studentization, seed `20261224`):

| Implementation | Median Wall Time (ms) | Speedup vs. Exact Reference | Speedup vs. Uncompensated NumPy |
| --- | ---: | ---: | ---: |
| **Rust release core (`compute_ms`, 106-bit double-double)** | **2,989.87 ms** | **33.44x** | **0.83x** |
| **Rust CLI end-to-end (JSON stdio, 106-bit double-double)** | **3,341.00 ms** | **29.92x** | **0.74x** |
| Uncompensated vectorized NumPy (`PCG64` + binary64 `einsum`) | 2,469.18 ms | 40.49x | 1.00x |
| Python / NumPy exact reference (`Xoshiro256**` + 106-bit double-double) | 99,974.09 ms | 1.00x | — |

Maximum absolute discrepancy across all 50 stepdown adjusted $p$-values between Rust and the exact reference implementation on the benchmark workload: **`0.0`** (`exact_rejection_match: true`, 3/50 rejected). Full run-level output, UTC timestamp (`generated_at_utc`), and executable digest (`binary_sha256`) are recorded in `benches/benchmark_results.json`. (The uncompensated binary64 NumPy `PCG64` baseline uses ~12x fewer floating-point operations per inner product than the 106-bit Dekker–Knuth double-double HAC kernel.)

---

## JSON CLI Usage

Every subcommand reads a single RFC-8259 JSON object from `stdin` and writes `{"ok": true, ...}` or `{"ok": false, "error": {"code": ..., "message": ...}}` to `stdout`. Subcommands: `bootstrap`, `block-length`, `stepdown`, `k-fwer`, `fdp`, `adaptive-bound`, `adaptive-budget`, `sparse-holdout`.

```bash
echo '{"data": [[0.2, -0.1], [0.4, 0.0], [0.1, 0.2], [0.5, -0.2]], "alternative": "greater", "method": "stationary", "block_len": 2.0, "n_bootstrap": 500, "seed": 42, "alpha": 0.05}' | ./target/release/stationary-stepdown stepdown
echo '{"n_eff": 1000.0, "sigma": 1.0, "n_queries": 1000, "max_triggers_b0": 2, "alphabet_size_q": 2}' | ./target/release/stationary-stepdown sparse-holdout
```

---

## Python API Usage

```python
import numpy as np
import stationary_stepdown as ss

rng = np.random.default_rng(42)
data = rng.standard_normal((500, 20))
data[:, 0] += 0.25

res = ss.romano_wolf_stepdown(
    data,
    alternative="greater",
    method="stationary",
    block_len=None,      # automatic Patton-Politis-White median block length
    hac_lags=None,       # automatic Newey-West lag floor(4 * (n / 100)^(2/9))
    n_bootstrap=2000,
    seed=42,
    alpha=0.05,
)
k_res = ss.k_fwer_stepdown(data, k=2, n_bootstrap=2000, seed=42, alpha=0.05)
fdp_res = ss.fdp_stepdown(data, gamma=0.2, n_bootstrap=2000, seed=42, alpha=0.05)
sparse = ss.sparse_holdout_bound(n_eff=500.0, sigma=1.0, n_queries=1000, max_triggers_b0=2, alphabet_size_q=2)
```

---

## References

- Blackman, D., & Vigna, S. (2021). Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4), Article 36, 1–32. (Preprint 2018.)
- Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O., & Roth, A. (2015). The reusable holdout: Preserving validity in adaptive data analysis. *Science*, 349(6248), 636–638.
- Gonçalves, S., & Vogelsang, T. J. (2011). Block bootstrap HAC robust tests: The sophistication of the naive bootstrap. *Econometric Theory*, 27(4), 745–791.
- Gonçalves, S., & White, H. (2002). The bootstrap of the mean for dependent heterogeneous arrays. *Econometric Theory*, 18(6), 1367–1384.
- Lehmann, E. L., & Romano, J. P. (2005). Generalizations of the familywise error rate. *The Annals of Statistics*, 33(3), 1138–1154.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- Newey, W. K., & West, K. D. (1994). Automatic lag selection in covariance matrix estimation. *The Review of Economic Studies*, 61(4), 631–653.
- Patton, A., Politis, D. N., & White, H. (2009). Correction to "Automatic block-length selection for the dependent bootstrap" by D. Politis and H. White. *Econometric Reviews*, 28(4), 372–375.
- Politis, D. N., & Romano, J. P. (1992). A circular block-resampling procedure for stationary data. In *Exploring the Limits of Bootstrap* (pp. 263–270). Wiley.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
- Politis, D. N., & White, H. (2004). Automatic block-length selection for the dependent bootstrap. *Econometric Reviews*, 23(1), 53–70.
- Romano, J. P., & Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. *Econometrica*, 73(4), 1237–1282.
- Romano, J. P., & Wolf, M. (2007). Control of generalized error rates in multiple testing. *The Annals of Statistics*, 35(4), 1378–1408.
- Romano, J. P., & Wolf, M. (2016). Efficient computation of adjusted p-values for resampling-based stepdown multiple testing. *Statistics & Probability Letters*, 113, 38–40.
- Russo, D., & Zou, J. (2020; early access 2019). How much does your data exploration overfit? Controlling bias via information usage. *IEEE Transactions on Information Theory*, 66(1), 302–323.
- Xu, A., & Raginsky, M. (2017). Information-theoretic analysis of generalization capability of learning algorithms. *Advances in Neural Information Processing Systems (NeurIPS)*, 30.

---

## Citation

If you use `stationary-stepdown` in academic or applied statistical research, please cite both the software release and its companion working paper `TC-WP-2026-01` (machine-readable metadata is provided in [`CITATION.cff`](CITATION.cff) and [`codemeta.json`](codemeta.json)):

```bibtex
@software{transfinite2026stationarystepdown,
  author       = {{Transfinite Capital Research}},
  title        = {{stationary-stepdown: Stationary-Bootstrap Romano-Wolf Stepdown Multiple Testing and Adaptive Generalization Bounds}},
  version      = {0.1.0},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25636244},
  url          = {https://github.com/TransfiniteCapital/stationary-stepdown},
  license      = {MIT OR Apache-2.0}
}

@techreport{transfinite2026wp01,
  author       = {{Transfinite Capital Research}},
  title        = {{Familywise Error Control After Adaptive Strategy Search in Dependent, Conditionally Heteroskedastic Time Series}},
  institution  = {Transfinite Capital Research},
  type         = {Working Paper Series},
  number       = {TC-WP-2026-01},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25636227},
  url          = {https://transfinitecapital.com/papers/TC-WP-2026-01.pdf}
}
```

---

## License

Dual-licensed under either of:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
