//! Scale-normalized Bartlett HAC Studentized test statistics, Romano-Wolf (2005, 2016)
//! Stepdown FWER, Lehmann-Romano (2005) / Romano-Wolf (2007) $k$-FWER StepM, and coherent FDP-StepM.

use std::thread;

use crate::adaptive::{
    dd_add, dd_div, dd_div_f64, dd_dot_unit, dd_mul, dd_mul_f64, dd_sqrt, dd_sum, frexp_pos,
    ldexp_f64,
};
use crate::bootstrap::{
    optimal_block_length_columns, sample_indices_into, validate_bootstrap_method, BootstrapMethod,
};
use crate::error::{Error, Result};
use crate::prng::Xoshiro256StarStar;

/// Maximum bootstrap statistic matrix entries (`n_bootstrap * n_hypotheses`) permitted
/// in a single inference call (shared identically with Python pre-dispatch validation).
pub const MAX_BOOTSTRAP_STAT_ELEMENTS: usize = 100_000_000;

/// Alternative hypothesis direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alternative {
    /// One-sided upper tail: $H_{0,j}: \mu_j \le \mu_{0,j}$ vs $H_{1,j}: \mu_j > \mu_{0,j}$ ($T_j = t_j$).
    Greater,
    /// Two-sided: $H_{0,j}: \mu_j = \mu_{0,j}$ vs $H_{1,j}: \mu_j \ne \mu_{0,j}$ ($T_j = |t_j|$).
    TwoSided,
}

/// Subset evaluation strategy for $k$-FWER and FDP-StepM procedures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KStepMode {
    /// For standalone `k_fwer_stepdown`, uses exact fixed-subset enumeration whenever
    /// $\binom{s}{k-1} \le \mathrm{max\_k\_subsets}$ and falls back to the conservative
    /// pointwise envelope otherwise. For `fdp_stepdown`, runs exact enumeration across
    /// all $k$ if no active step exceeds `max_k_subsets`, and otherwise switches the
    /// entire sweep coherently to `Envelope` mode from $k = 1$ to preserve cross-$k$ nesting.
    Auto,
    /// Exact fixed-subset enumeration of Romano & Wolf (2007, Algorithm 2.1 & Section 3.1)
    /// across all $(k-1)$-subsets (ignores `max_k_subsets`).
    Exact,
    /// Separately derived conservative pointwise envelope
    /// $U_b^{(k, s)} = \min(\max_{j \in N_s} T_j^{*(b)}, k\text{-}\max_{j \in A_1} T_j^{*(b)})$
    /// applied uniformly across all steps and all $k \ge 1$ (provably nested in $k$).
    Envelope,
}

/// Column-major validated finite data matrix ($n$ time observations $\times$ $m$ hypotheses).
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    n_obs: usize,
    n_hypotheses: usize,
    /// `cols[j]` has length `n_obs` for `0 <= j < n_hypotheses`.
    cols: Vec<Vec<f64>>,
}

impl Matrix {
    /// Constructs a validated matrix from row-major `rows` (`rows[t][j]`), requiring `n_obs >= 2`.
    pub fn from_rows(rows: &[Vec<f64>]) -> Result<Self> {
        let n_obs = rows.len();
        if n_obs < 2 {
            return Err(Error::InvalidDimension {
                message: "n_obs must be >= 2".to_string(),
            });
        }
        let n_hypotheses = rows[0].len();
        if n_hypotheses == 0 {
            return Err(Error::InvalidDimension {
                message: "n_hypotheses must be >= 1".to_string(),
            });
        }
        let mut cols = vec![Vec::with_capacity(n_obs); n_hypotheses];
        for (t, row) in rows.iter().enumerate() {
            if row.len() != n_hypotheses {
                return Err(Error::InvalidDimension {
                    message: format!(
                        "ragged matrix: row {t} has length {}, expected {n_hypotheses}",
                        row.len()
                    ),
                });
            }
            for (j, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(Error::NonFiniteInput {
                        context: format!("data[{t}][{j}]"),
                    });
                }
                cols[j].push(v);
            }
        }
        Ok(Self {
            n_obs,
            n_hypotheses,
            cols,
        })
    }

    /// Constructs a validated matrix from column vectors (`cols[j][t]`), requiring `n_obs >= 2`.
    pub fn from_columns(cols: Vec<Vec<f64>>) -> Result<Self> {
        let n_hypotheses = cols.len();
        if n_hypotheses == 0 {
            return Err(Error::InvalidDimension {
                message: "n_hypotheses must be >= 1".to_string(),
            });
        }
        let n_obs = cols[0].len();
        if n_obs < 2 {
            return Err(Error::InvalidDimension {
                message: "n_obs must be >= 2".to_string(),
            });
        }
        for (j, col) in cols.iter().enumerate() {
            if col.len() != n_obs {
                return Err(Error::InvalidDimension {
                    message: format!(
                        "column {j} has length {}, expected {n_obs}",
                        col.len()
                    ),
                });
            }
            for (t, &v) in col.iter().enumerate() {
                if !v.is_finite() {
                    return Err(Error::NonFiniteInput {
                        context: format!("data[{t}][{j}]"),
                    });
                }
            }
        }
        Ok(Self {
            n_obs,
            n_hypotheses,
            cols,
        })
    }

    /// Number of time observations $n$.
    #[inline]
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Number of hypotheses $m$.
    #[inline]
    pub fn n_hypotheses(&self) -> usize {
        self.n_hypotheses
    }

    /// Column slice for hypothesis `j`.
    #[inline]
    pub fn column(&self, j: usize) -> &[f64] {
        &self.cols[j]
    }

    /// All column slices.
    #[inline]
    pub fn columns(&self) -> &[Vec<f64>] {
        &self.cols
    }
}

/// Output of scale-normalized Newey-West / Bartlett HAC estimation for a single series.
#[derive(Debug, Clone, PartialEq)]
pub struct HacResult {
    /// Sample mean $\bar{X}$ computed via Neumaier compensated summation.
    pub mean: f64,
    /// Bartlett HAC long-run variance $\hat{\omega}^2$.
    pub long_run_variance: f64,
    /// HAC standard error of the mean $\hat{\omega} / \sqrt{n}$.
    pub std_error: f64,
    /// Studentized test statistic $\sqrt{n}(\bar{X} - \mu_0) / \hat{\omega}$.
    pub t_stat: f64,
    /// Bartlett truncation lag $L$ actually used.
    pub lags_used: usize,
    /// Whether the series had zero (or near-zero numerical) variance with $\bar{X} = \mu_0$.
    pub is_zero_variance: bool,
    /// Maximum absolute residual $\max_t |X_t - \bar{X}|$ (in pre-scaled units if pre-scaled).
    resid_scale: f64,
    /// Maximum absolute raw observation $\max_t |X_t|$ (in pre-scaled units if pre-scaled).
    val_scale: f64,
    /// 106-bit double-double unit-scaled Bartlett long-run standard deviation $\hat{\omega}_u$.
    omega_unit_dd: (f64, f64),
    /// Mean-subtracted, unit-scaled original residuals $u_t = (X_t - \bar{X}) / \mathrm{resid\_scale} \in [-1, 1]$.
    unit_residuals: Vec<f64>,
}

/// Configuration for Romano-Wolf Stepdown FWER, $k$-FWER, and FDP-StepM procedures.
#[derive(Debug, Clone, PartialEq)]
pub struct StepdownConfig {
    /// Optional null means $\mu_0$ (length $m$; defaults to all zeros).
    pub null_means: Option<Vec<f64>>,
    /// One-sided (`Greater`) or two-sided (`TwoSided`) alternative.
    pub alternative: Alternative,
    /// Bootstrap resampling scheme; `None` selects Stationary Bootstrap with automatic
    /// Politis-White / Patton-Politis-White median block length across columns.
    pub bootstrap_method: Option<BootstrapMethod>,
    /// Bartlett HAC truncation lag $L$; `None` uses Newey-West (1994) $\lfloor 4 (n/100)^{2/9} \rfloor$.
    pub hac_lags: Option<usize>,
    /// Number of bootstrap resamples $B \ge 1$.
    pub n_bootstrap: usize,
    /// Deterministic PRNG seed (`Xoshiro256StarStar` seeded via `SplitMix64`).
    pub seed: u64,
    /// Family-wise significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Whether to re-compute Bartlett HAC standard errors inside each bootstrap draw (default `true`).
    pub studentize_bootstrap: bool,
    /// Maximum subset evaluations $\binom{s}{k-1}$ before `KStepMode::Auto` switches to the
    /// conservative pointwise envelope.
    pub max_k_subsets: usize,
    /// Subset evaluation policy for $k$-FWER and FDP-StepM (`Auto`, `Exact`, or `Envelope`).
    pub k_step_mode: KStepMode,
}

impl Default for StepdownConfig {
    fn default() -> Self {
        Self {
            null_means: None,
            alternative: Alternative::Greater,
            bootstrap_method: None,
            hac_lags: None,
            n_bootstrap: 1000,
            seed: 42,
            alpha: 0.05,
            studentize_bootstrap: true,
            max_k_subsets: 500,
            k_step_mode: KStepMode::Auto,
        }
    }
}

/// Result of Romano-Wolf (2005, 2016) Stepdown FWER multiple testing.
#[derive(Debug, Clone, PartialEq)]
pub struct StepdownResult {
    pub n_obs: usize,
    pub n_hypotheses: usize,
    pub n_bootstrap: usize,
    pub hac_lags: usize,
    pub block_length_used: f64,
    pub means: Vec<f64>,
    pub hac_std_errors: Vec<f64>,
    pub t_stats: Vec<f64>,
    pub test_stats: Vec<f64>,
    pub raw_p_values: Vec<f64>,
    pub single_step_p_values: Vec<f64>,
    pub adjusted_p_values: Vec<f64>,
    pub rejected: Vec<bool>,
    pub order: Vec<usize>,
}

/// Result of Lehmann-Romano (2005) / Romano-Wolf (2007) $k$-FWER StepM control.
#[derive(Debug, Clone, PartialEq)]
pub struct KFwerResult {
    pub k: usize,
    pub alpha: f64,
    pub n_obs: usize,
    pub n_hypotheses: usize,
    pub n_bootstrap: usize,
    pub hac_lags: usize,
    pub block_length_used: f64,
    pub t_stats: Vec<f64>,
    pub test_stats: Vec<f64>,
    pub raw_p_values: Vec<f64>,
    pub single_step_k_p_values: Vec<f64>,
    pub adjusted_k_p_values: Vec<f64>,
    pub rejected: Vec<bool>,
    pub n_rejected: usize,
    pub order: Vec<usize>,
    pub used_conservative_bound: bool,
}

/// Single step summary in Romano-Wolf (2007) FDP-StepM trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdpStepSummary {
    pub k: usize,
    pub n_rejected: usize,
}

/// Result of Romano-Wolf (2007) Algorithm 4.1 FDP-StepM targeting asymptotic control
/// $\limsup_{n\to\infty}\mathbb{P}(\mathrm{FDP} > \gamma) \le \alpha$ under stationary mixing conditions.
#[derive(Debug, Clone, PartialEq)]
pub struct FdpResult {
    pub gamma: f64,
    pub alpha: f64,
    pub n_obs: usize,
    pub n_hypotheses: usize,
    pub n_bootstrap: usize,
    pub hac_lags: usize,
    pub block_length_used: f64,
    pub final_k: usize,
    pub n_rejected: usize,
    pub rejected: Vec<bool>,
    pub k_trajectory: Vec<FdpStepSummary>,
    pub t_stats: Vec<f64>,
    pub test_stats: Vec<f64>,
    pub raw_p_values: Vec<f64>,
    pub order: Vec<usize>,
    pub used_conservative_bound: bool,
}

/// Exact rational IEEE-754 test for `(n_rejected + 1) * gamma < k` where `gamma in (0, 1)`.
///
/// Decomposes the exact binary rational value `gamma = mantissa * 2^(-shift)` and evaluates
/// `(n_rejected + 1) * mantissa < k * 2^shift` in exact integer arithmetic (fixes FATAL-1 / m-01).
#[inline]
pub(crate) fn fdp_should_stop_exact(n_rejected: usize, gamma: f64, k: usize) -> bool {
    let bits = gamma.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mantissa, exp): (u64, i32) = if exp_bits == 0 {
        (frac, -1022 - 52)
    } else {
        ((1u64 << 52) | frac, exp_bits - 1023 - 52)
    };
    debug_assert!(exp < 0, "gamma in (0, 1) must have negative binary exponent");
    let shift = (-exp) as u32;
    let lhs = ((n_rejected as u128) + 1) * (mantissa as u128);
    let ku = k as u128;
    // lhs < 2^117 < 2^128 always; if k * 2^shift >= 2^128, then lhs < k * 2^shift strictly.
    if shift >= 128 || shift > ku.leading_zeros() {
        return true;
    }
    lhs < (ku << shift)
}

/// Canonicalizes `-0.0` to `+0.0` so signed-zero ordering matches Python numeric semantics.
#[inline]
fn canon_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// Scale-aware inclusive exceedance comparison (`val >= threshold` up to `1e-12` relative
/// IEEE-754 tie tolerance) so mathematically exact rational ties (e.g. 1-ULP `sqrt` rounding)
/// are counted identically across Rust and Python.
#[inline]
fn exceeds_tie_aware(val: f64, threshold: f64) -> bool {
    let tol = 1e-12 * threshold.abs().max(1.0);
    val + tol >= threshold
}

/// Newey-West (1994) automatic Bartlett lag rule: $\lfloor 4 (n / 100)^{2/9} \rfloor$, clamped to `< n`.
#[inline]
pub fn default_hac_lags(n_obs: usize) -> usize {
    if n_obs <= 1 {
        return 0;
    }
    let l = (4.0 * ((n_obs as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize;
    l.min(n_obs - 1)
}

/// Computes scale-normalized Newey-West / Bartlett HAC long-run variance and Studentized
/// $t$-statistic for `series` using exact constant detection and 106-bit Dekker–Knuth
/// double-double centering and HAC accumulation (bit-identical with Python `reference.py`).
pub fn newey_west_hac(
    series: &[f64],
    mu0: f64,
    lags: Option<usize>,
    hypothesis_idx: usize,
) -> Result<HacResult> {
    let n = series.len();
    if n < 2 {
        return Err(Error::InvalidDimension {
            message: "series length must be >= 2".to_string(),
        });
    }
    if !mu0.is_finite() {
        return Err(Error::NonFiniteInput {
            context: format!("null_means[{hypothesis_idx}]"),
        });
    }
    let mut val_scale_raw = 0.0f64;
    for (t, &v) in series.iter().enumerate() {
        if !v.is_finite() {
            return Err(Error::NonFiniteInput {
                context: format!("series[{t}]"),
            });
        }
        let av = v.abs();
        if av > val_scale_raw {
            val_scale_raw = av;
        }
    }

    let lags_used = lags.map(|l| l.min(n - 1)).unwrap_or_else(|| default_hac_lags(n));
    let nf = n as f64;
    let first = series[0];

    // Exact constant-series check before any floating-point accumulation (fixes F-01).
    if series.iter().all(|&v| v == first) {
        let diff = first - mu0;
        let tol = 1e-14 * first.abs().max(mu0.abs()).max(1.0);
        if diff.abs() <= tol {
            return Ok(HacResult {
                mean: first,
                long_run_variance: 0.0,
                std_error: 0.0,
                t_stat: 0.0,
                lags_used,
                is_zero_variance: true,
                resid_scale: 0.0,
                val_scale: first.abs(),
                omega_unit_dd: (0.0, 0.0),
                unit_residuals: vec![0.0; n],
            });
        }
        return Err(Error::ZeroVariance {
            hypothesis: hypothesis_idx,
        });
    }

    // Lossless power-of-2 pre-scaling for extreme magnitudes (> 1e150 or < 1e-150).
    let e_max = if val_scale_raw > 1e150 || (val_scale_raw > 0.0 && val_scale_raw < 1e-150) {
        frexp_pos(val_scale_raw).1
    } else {
        0
    };
    let scaled: Vec<f64> = if e_max == 0 {
        series.to_vec()
    } else {
        series.iter().map(|&v| ldexp_f64(v, -e_max)).collect()
    };
    let val_scale = if e_max == 0 {
        val_scale_raw
    } else {
        ldexp_f64(val_scale_raw, -e_max)
    };

    // 106-bit Dekker–Knuth double-double mean and residual centering (fixes F-01 & M-01).
    let mean_dd = dd_div_f64(dd_sum(&scaled), nf);
    if !mean_dd.0.is_finite() || !mean_dd.1.is_finite() {
        return Err(Error::NonFiniteInput {
            context: format!("mean overflow for hypothesis {hypothesis_idx}"),
        });
    }
    let mean_out = ldexp_f64(mean_dd.0 + mean_dd.1, e_max);
    if !mean_out.is_finite() {
        return Err(Error::NonFiniteInput {
            context: format!("mean overflow for hypothesis {hypothesis_idx}"),
        });
    }

    let mut centered = Vec::with_capacity(n);
    let mut resid_scale = 0.0f64;
    for &v in &scaled {
        let e_dd = dd_add((v, 0.0), (-mean_dd.0, -mean_dd.1));
        let e = e_dd.0 + e_dd.1;
        let ae = e.abs();
        if ae > resid_scale {
            resid_scale = ae;
        }
        centered.push(e);
    }

    let mu0_s = if e_max == 0 {
        mu0
    } else {
        ldexp_f64(mu0, -e_max)
    };
    if !mu0_s.is_finite() {
        return Err(Error::NonFiniteInput {
            context: format!("null_means scale overflow for hypothesis {hypothesis_idx}"),
        });
    }
    let diff_dd = dd_add(mean_dd, (-mu0_s, 0.0));
    let diff_abs_raw = (mean_out - mu0).abs();
    let null_tol = 1e-14 * val_scale_raw.max(mu0.abs()).max(1.0);

    // Scale-aware near-degeneracy check (fixes F-01 & M-07).
    if resid_scale == 0.0 || resid_scale <= 1e-14 * val_scale {
        if diff_abs_raw <= null_tol {
            return Ok(HacResult {
                mean: mean_out,
                long_run_variance: 0.0,
                std_error: 0.0,
                t_stat: 0.0,
                lags_used,
                is_zero_variance: true,
                resid_scale: 0.0,
                val_scale,
                omega_unit_dd: (0.0, 0.0),
                unit_residuals: vec![0.0; n],
            });
        }
        return Err(Error::ZeroVariance {
            hypothesis: hypothesis_idx,
        });
    }

    // Normalize residuals to [-1, 1] before Bartlett HAC and bootstrap resampling (fixes M-01 & M-07).
    for e in centered.iter_mut() {
        *e /= resid_scale;
    }

    let (gamma0_dd, omega_sq_dd) = bartlett_lrv_unit_dd(&centered, lags_used);
    let gamma0_u = gamma0_dd.0 + gamma0_dd.1;
    let omega_sq_u = omega_sq_dd.0 + omega_sq_dd.1;
    if gamma0_u <= 1e-30 || omega_sq_u <= 1e-30 {
        if diff_abs_raw <= null_tol {
            return Ok(HacResult {
                mean: mean_out,
                long_run_variance: 0.0,
                std_error: 0.0,
                t_stat: 0.0,
                lags_used,
                is_zero_variance: true,
                resid_scale: 0.0,
                val_scale,
                omega_unit_dd: (0.0, 0.0),
                unit_residuals: vec![0.0; n],
            });
        }
        return Err(Error::ZeroVariance {
            hypothesis: hypothesis_idx,
        });
    }

    let omega_unit_dd = dd_sqrt(omega_sq_dd);
    let sqrt_n_dd = dd_sqrt((nf, 0.0));
    let t_stat_dd = dd_div(dd_mul(sqrt_n_dd, dd_div_f64(diff_dd, resid_scale)), omega_unit_dd);
    let t_stat = canon_zero(t_stat_dd.0 + t_stat_dd.1);

    let omega_unit = omega_unit_dd.0 + omega_unit_dd.1;
    let std_error_s = (resid_scale / (sqrt_n_dd.0 + sqrt_n_dd.1)) * omega_unit;
    let std_error = ldexp_f64(std_error_s, e_max);
    if !std_error.is_finite() || !t_stat.is_finite() {
        return Err(Error::NonFiniteInput {
            context: format!("non-finite HAC statistic for hypothesis {hypothesis_idx}"),
        });
    }
    let omega = ldexp_f64(resid_scale * omega_unit, e_max);
    let long_run_variance = omega * omega;

    Ok(HacResult {
        mean: mean_out,
        long_run_variance,
        std_error,
        t_stat,
        lags_used,
        is_zero_variance: false,
        resid_scale,
        val_scale,
        omega_unit_dd,
        unit_residuals: centered,
    })
}

/// Computes unit-scaled 106-bit double-double `(gamma0_dd, omega_sq_dd)` using the Bartlett
/// kernel on residuals already normalized to `[-1, 1]` (identical reduction in Rust & Python).
#[inline]
fn bartlett_lrv_unit_dd(unit_centered: &[f64], lags: usize) -> ((f64, f64), (f64, f64)) {
    let n = unit_centered.len();
    let nf = n as f64;

    let gamma0_dd = dd_div_f64(dd_dot_unit(unit_centered, unit_centered), nf);
    let gamma0 = gamma0_dd.0 + gamma0_dd.1;
    if lags == 0 || gamma0 <= 1e-30 {
        let clamped = if gamma0 <= 0.0 { (0.0, 0.0) } else { gamma0_dd };
        return (gamma0_dd, clamped);
    }

    let mut omega_sq_dd = gamma0_dd;
    let denom = (lags + 1) as f64;
    for lag in 1..=lags {
        let w = 1.0 - (lag as f64) / denom;
        let left = &unit_centered[..n - lag];
        let right = &unit_centered[lag..];
        let gamma_l = dd_div_f64(dd_dot_unit(left, right), nf);
        omega_sq_dd = dd_add(omega_sq_dd, dd_mul_f64(gamma_l, 2.0 * w));
    }

    let clamped = if omega_sq_dd.0 + omega_sq_dd.1 <= 0.0 {
        (0.0, 0.0)
    } else {
        omega_sq_dd
    };
    (gamma0_dd, clamped)
}

#[inline]
fn apply_alternative(t_stat: f64, alternative: Alternative) -> f64 {
    let v = match alternative {
        Alternative::Greater => t_stat,
        Alternative::TwoSided => t_stat.abs(),
    };
    canon_zero(v)
}

/// Shared bootstrap precomputation reused across Stepdown FWER, $k$-FWER, and FDP-StepM.
struct BootstrapContext {
    n_obs: usize,
    n_hypotheses: usize,
    n_bootstrap: usize,
    hac_lags: usize,
    block_length_used: f64,
    means: Vec<f64>,
    hac_std_errors: Vec<f64>,
    t_stats: Vec<f64>,
    test_stats: Vec<f64>,
    order: Vec<usize>,
    /// Row-major `n_bootstrap * n_hypotheses` bootstrap test statistics $T_j^{*(b)}$.
    boot_stats: Vec<f64>,
}

/// Per-column original-sample metadata needed by bootstrap workers.
struct ColMeta {
    omega_unit_dd: (f64, f64),
    degen_unit_scale: f64,
    is_zero_variance: bool,
    /// Mean-subtracted unit-scaled residuals $u_{t,j} = (X_{t,j} - \bar{X}_j) / s_j$.
    unit_residuals: Vec<f64>,
}

fn prepare_bootstrap_context(data: &Matrix, config: &StepdownConfig) -> Result<BootstrapContext> {
    let n = data.n_obs();
    let m = data.n_hypotheses();

    if config.n_bootstrap == 0 {
        return Err(Error::InvalidParameter {
            parameter: "n_bootstrap".to_string(),
            message: "must be >= 1".to_string(),
        });
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(Error::InvalidParameter {
            parameter: "alpha".to_string(),
            message: "must lie strictly in (0, 1)".to_string(),
        });
    }

    let null_means: Vec<f64> = match &config.null_means {
        Some(v) => {
            if v.len() != m {
                return Err(Error::InvalidDimension {
                    message: format!(
                        "null_means length {} does not match n_hypotheses {m}",
                        v.len()
                    ),
                });
            }
            for (j, &val) in v.iter().enumerate() {
                if !val.is_finite() {
                    return Err(Error::NonFiniteInput {
                        context: format!("null_means[{j}]"),
                    });
                }
            }
            v.clone()
        }
        None => vec![0.0; m],
    };

    let (method, block_length_used) = match config.bootstrap_method {
        Some(bm) => {
            validate_bootstrap_method(bm)?;
            if let BootstrapMethod::Circular { block_len } = bm {
                if block_len >= n {
                    return Err(Error::InvalidParameter {
                        parameter: "block_len".to_string(),
                        message: format!(
                            "circular block bootstrap inference requires block_len < n_obs ({n}), got {block_len}"
                        ),
                    });
                }
            }
            let bl = match bm {
                BootstrapMethod::Stationary { avg_block_len } => avg_block_len,
                BootstrapMethod::Circular { block_len } => block_len as f64,
            };
            (bm, bl)
        }
        None => {
            let est = optimal_block_length_columns(data.columns())?;
            let bl = est.median_stationary;
            (BootstrapMethod::Stationary { avg_block_len: bl }, bl)
        }
    };

    let hac_lags = config
        .hac_lags
        .map(|l| l.min(n - 1))
        .unwrap_or_else(|| default_hac_lags(n));

    let mut means = Vec::with_capacity(m);
    let mut hac_std_errors = Vec::with_capacity(m);
    let mut t_stats = Vec::with_capacity(m);
    let mut test_stats = Vec::with_capacity(m);
    let mut col_meta = Vec::with_capacity(m);

    for (j, &mu0) in null_means.iter().enumerate().take(m) {
        let hac = newey_west_hac(data.column(j), mu0, Some(hac_lags), j)?;
        means.push(hac.mean);
        hac_std_errors.push(hac.std_error);
        t_stats.push(hac.t_stat);
        test_stats.push(apply_alternative(hac.t_stat, config.alternative));
        let ratio = if hac.is_zero_variance || hac.resid_scale == 0.0 {
            1.0
        } else {
            (hac.val_scale / hac.resid_scale).max(1.0)
        };
        col_meta.push(ColMeta {
            omega_unit_dd: hac.omega_unit_dd,
            degen_unit_scale: 1e-14 * ratio,
            is_zero_variance: hac.is_zero_variance,
            unit_residuals: hac.unit_residuals,
        });
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        test_stats[b]
            .total_cmp(&test_stats[a])
            .then_with(|| a.cmp(&b))
    });

    let b_total = config.n_bootstrap;
    let total_entries = b_total
        .checked_mul(m)
        .ok_or_else(|| Error::InvalidDimension {
            message: "n_bootstrap * n_hypotheses overflows usize".to_string(),
        })?;
    if total_entries > MAX_BOOTSTRAP_STAT_ELEMENTS {
        return Err(Error::InvalidDimension {
            message: format!(
                "requested {total_entries} bootstrap statistics exceeds limit {MAX_BOOTSTRAP_STAT_ELEMENTS}"
            ),
        });
    }
    let mut boot_stats = Vec::new();
    boot_stats
        .try_reserve_exact(total_entries)
        .map_err(|_| Error::InvalidDimension {
            message: format!("failed to allocate bootstrap statistic matrix of {total_entries} elements"),
        })?;
    boot_stats.resize(total_entries, 0.0f64);

    let mut prng = Xoshiro256StarStar::from_seed(config.seed);

    let n_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let use_parallel = n_threads > 1 && b_total >= 32 && n.saturating_mul(m) >= 1000;
    let chunk_size = 256usize;

    let sqrt_n_dd = dd_sqrt((n as f64, 0.0));
    let studentize = config.studentize_bootstrap;
    let alt = config.alternative;

    let mut idx_chunk: Vec<Vec<usize>> = (0..chunk_size.min(b_total))
        .map(|_| Vec::with_capacity(n))
        .collect();

    let mut offset = 0usize;
    while offset < b_total {
        let this_chunk = (b_total - offset).min(chunk_size);
        for slot in idx_chunk.iter_mut().take(this_chunk) {
            sample_indices_into(n, method, &mut prng, slot)?;
        }

        let out_slice = &mut boot_stats[offset * m..(offset + this_chunk) * m];
        let active_indices = &idx_chunk[..this_chunk];

        let mut chunk_err: Option<Error> = None;
        if use_parallel && this_chunk >= 16 {
            let workers = n_threads.min(this_chunk);
            let rows_per_worker = this_chunk.div_ceil(workers);
            let mut results: Vec<Result<()>> = Vec::with_capacity(workers);
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                let mut rem_out = out_slice;
                let mut start_row = 0usize;
                while start_row < this_chunk {
                    let count = (this_chunk - start_row).min(rows_per_worker);
                    let (worker_out, rest) = rem_out.split_at_mut(count * m);
                    rem_out = rest;
                    let worker_idx = &active_indices[start_row..start_row + count];

                    let cols_ref = data.columns();
                    let meta_ref = &col_meta;

                    handles.push(scope.spawn(move || {
                        eval_bootstrap_rows(
                            cols_ref,
                            meta_ref,
                            worker_idx,
                            hac_lags,
                            sqrt_n_dd,
                            studentize,
                            alt,
                            worker_out,
                        )
                    }));

                    start_row += count;
                }
                for h in handles {
                    results.push(h.join().unwrap_or_else(|_| {
                        Err(Error::InvalidParameter {
                            parameter: "worker".to_string(),
                            message: "bootstrap worker panicked".to_string(),
                        })
                    }));
                }
            });
            for r in results {
                if let Err(e) = r {
                    chunk_err = Some(e);
                    break;
                }
            }
        } else if let Err(e) = eval_bootstrap_rows(
            data.columns(),
            &col_meta,
            active_indices,
            hac_lags,
            sqrt_n_dd,
            studentize,
            alt,
            out_slice,
        ) {
            chunk_err = Some(e);
        }

        if let Some(e) = chunk_err {
            return Err(e);
        }

        offset += this_chunk;
    }

    Ok(BootstrapContext {
        n_obs: n,
        n_hypotheses: m,
        n_bootstrap: b_total,
        hac_lags,
        block_length_used,
        means,
        hac_std_errors,
        t_stats,
        test_stats,
        order,
        boot_stats,
    })
}

/// Evaluates centered Studentized bootstrap statistics directly on the pre-centered unit-scaled
/// residuals $u_{t,j} = (X_{t,j} - \bar{X}_j) / s_j$ using 106-bit Dekker–Knuth double-double
/// summation, centering, and Bartlett HAC inner products (identical with Python `reference.py`,
/// fixing M-01 & M-07).
#[allow(clippy::too_many_arguments)]
fn eval_bootstrap_rows(
    cols: &[Vec<f64>],
    meta: &[ColMeta],
    indices_batch: &[Vec<usize>],
    hac_lags: usize,
    sqrt_n_dd: (f64, f64),
    studentize: bool,
    alt: Alternative,
    out: &mut [f64],
) -> Result<()> {
    let m = cols.len();
    let n = cols[0].len();
    let nf = n as f64;
    let mut buf = vec![0.0f64; n];

    for (b_local, idx) in indices_batch.iter().enumerate() {
        let row_out = &mut out[b_local * m..(b_local + 1) * m];
        for j in 0..m {
            let cm = &meta[j];
            if cm.is_zero_variance {
                row_out[j] = 0.0;
                continue;
            }
            let raw_col = &cols[j];
            let raw_first = raw_col[idx[0]];
            let u_col = &cm.unit_residuals;
            let mut all_equal = true;
            for (dst, &src_i) in buf.iter_mut().zip(idx.iter()) {
                if raw_col[src_i] != raw_first {
                    all_equal = false;
                }
                *dst = u_col[src_i];
            }

            // 106-bit bar_z = (mean_b - mean) / resid_scale directly on pre-centered unit residuals.
            let bar_z_dd = if all_equal {
                (buf[0], 0.0)
            } else {
                dd_div_f64(dd_sum(&buf), nf)
            };
            let bar_z_abs = (bar_z_dd.0 + bar_z_dd.1).abs();

            let fallback_t = || -> f64 {
                if bar_z_abs <= 1e-14 {
                    0.0
                } else {
                    let t_dd = dd_div(dd_mul(sqrt_n_dd, bar_z_dd), cm.omega_unit_dd);
                    t_dd.0 + t_dd.1
                }
            };

            let t_star = if !studentize {
                let t_dd = dd_div(dd_mul(sqrt_n_dd, bar_z_dd), cm.omega_unit_dd);
                t_dd.0 + t_dd.1
            } else if all_equal {
                fallback_t()
            } else {
                let mut scale_r = 0.0f64;
                for v in buf.iter_mut() {
                    let r_dd = dd_add((*v, 0.0), (-bar_z_dd.0, -bar_z_dd.1));
                    let r = r_dd.0 + r_dd.1;
                    let ar = r.abs();
                    if ar > scale_r {
                        scale_r = ar;
                    }
                    *v = r;
                }
                if scale_r == 0.0 || scale_r <= cm.degen_unit_scale {
                    fallback_t()
                } else {
                    for v in buf.iter_mut() {
                        *v /= scale_r;
                    }
                    let (g0_dd, om_sq_dd) = bartlett_lrv_unit_dd(&buf, hac_lags);
                    let g0_u = g0_dd.0 + g0_dd.1;
                    let om_sq_u = om_sq_dd.0 + om_sq_dd.1;
                    if g0_u <= 1e-30 || om_sq_u <= 1e-30 {
                        fallback_t()
                    } else {
                        let om_dd = dd_sqrt(om_sq_dd);
                        let t_dd = dd_div(
                            dd_mul(sqrt_n_dd, dd_div_f64(bar_z_dd, scale_r)),
                            om_dd,
                        );
                        t_dd.0 + t_dd.1
                    }
                }
            };

            if !t_star.is_finite() {
                return Err(Error::NonFiniteInput {
                    context: format!("non-finite bootstrap statistic for hypothesis {j}"),
                });
            }
            row_out[j] = apply_alternative(t_star, alt);
        }
    }
    Ok(())
}

/// Runs Romano-Wolf (2005, 2016) Stepdown FWER multiple hypothesis testing.
pub fn romano_wolf_stepdown(data: &Matrix, config: &StepdownConfig) -> Result<StepdownResult> {
    let ctx = prepare_bootstrap_context(data, config)?;
    let m = ctx.n_hypotheses;
    let b_total = ctx.n_bootstrap;

    let mut raw_exceed = vec![0usize; m];
    let mut ss_exceed = vec![0usize; m];
    let mut step_exceed = vec![0usize; m];

    for b in 0..b_total {
        let row = &ctx.boot_stats[b * m..(b + 1) * m];
        let mut running_max = f64::NEG_INFINITY;
        for s in (0..m).rev() {
            let h = ctx.order[s];
            let val = row[h];
            let th = ctx.test_stats[h];
            if exceeds_tie_aware(val, th) {
                raw_exceed[h] += 1;
            }
            if val > running_max {
                running_max = val;
            }
            if exceeds_tie_aware(running_max, th) {
                step_exceed[s] += 1;
            }
        }
        for h in 0..m {
            if exceeds_tie_aware(running_max, ctx.test_stats[h]) {
                ss_exceed[h] += 1;
            }
        }
    }

    let denom = (b_total + 1) as f64;
    let raw_p_values: Vec<f64> = raw_exceed.iter().map(|&c| (1 + c) as f64 / denom).collect();
    let single_step_p_values: Vec<f64> = ss_exceed.iter().map(|&c| (1 + c) as f64 / denom).collect();

    let mut adjusted_p_values = vec![1.0f64; m];
    let mut prev = 0.0f64;
    for s in 0..m {
        let h = ctx.order[s];
        let p_tilde = (1 + step_exceed[s]) as f64 / denom;
        let p_adj = p_tilde.max(prev);
        adjusted_p_values[h] = p_adj;
        prev = p_adj;
    }

    let rejected: Vec<bool> = adjusted_p_values
        .iter()
        .map(|&p| p <= config.alpha)
        .collect();

    Ok(StepdownResult {
        n_obs: ctx.n_obs,
        n_hypotheses: m,
        n_bootstrap: b_total,
        hac_lags: ctx.hac_lags,
        block_length_used: ctx.block_length_used,
        means: ctx.means,
        hac_std_errors: ctx.hac_std_errors,
        t_stats: ctx.t_stats,
        test_stats: ctx.test_stats,
        raw_p_values,
        single_step_p_values,
        adjusted_p_values,
        rejected,
        order: ctx.order,
    })
}

/// Runs Lehmann-Romano (2005) / Romano-Wolf (2007) $k$-FWER StepM control.
///
/// Requires $1 \le k \le m$; returns `Err(Error::InvalidParameter)` otherwise.
pub fn k_fwer_stepdown(data: &Matrix, config: &StepdownConfig, k: usize) -> Result<KFwerResult> {
    let m = data.n_hypotheses();
    if k == 0 || k > m {
        return Err(Error::InvalidParameter {
            parameter: "k".to_string(),
            message: format!("k must satisfy 1 <= k <= n_hypotheses ({m}), got {k}"),
        });
    }
    let ctx = prepare_bootstrap_context(data, config)?;
    let inner = compute_k_fwer_from_ctx(
        &ctx,
        k,
        config.alpha,
        config.max_k_subsets,
        config.k_step_mode,
    );

    Ok(KFwerResult {
        k,
        alpha: config.alpha,
        n_obs: ctx.n_obs,
        n_hypotheses: ctx.n_hypotheses,
        n_bootstrap: ctx.n_bootstrap,
        hac_lags: ctx.hac_lags,
        block_length_used: ctx.block_length_used,
        t_stats: ctx.t_stats,
        test_stats: ctx.test_stats,
        raw_p_values: inner.raw_p_values,
        single_step_k_p_values: inner.single_step_k_p_values,
        adjusted_k_p_values: inner.adjusted_k_p_values,
        rejected: inner.rejected,
        n_rejected: inner.n_rejected,
        order: ctx.order,
        used_conservative_bound: inner.used_conservative_bound,
    })
}

/// Runs Romano-Wolf (2007) Algorithm 4.1 FDP-StepM targeting asymptotic FDP control
/// $\limsup_{n\to\infty}\mathbb{P}(\mathrm{FDP} > \gamma) \le \alpha$ under stationary
/// $\beta$-mixing conditions.
///
/// Uses exact rational IEEE-754 comparison for the stopping rule $(N_k + 1)\gamma < k$
/// and guarantees cross-$k$ nesting $\mathcal{R}_1 \subseteq \dots \subseteq \mathcal{R}_m$
/// via a single coherent subset mode across all $k$.
pub fn fdp_stepdown(data: &Matrix, config: &StepdownConfig, gamma: f64) -> Result<FdpResult> {
    if !gamma.is_finite() || gamma <= 0.0 || gamma >= 1.0 {
        return Err(Error::InvalidParameter {
            parameter: "gamma".to_string(),
            message: "must lie strictly in (0, 1)".to_string(),
        });
    }

    let ctx = prepare_bootstrap_context(data, config)?;
    let run_sweep = |mode: KStepMode, abort_on_cap: bool| -> Option<FdpResult> {
        let m = ctx.n_hypotheses;
        let mut k_trajectory = Vec::new();
        let mut final_k = 1usize;
        let mut final_rejected = vec![false; m];
        let mut final_n_rejected = 0usize;
        let mut raw_p_values = Vec::new();
        let mut any_conservative = false;

        let mut k = 1usize;
        while k <= m {
            if abort_on_cap && k >= 2 {
                let res = compute_k_fwer_from_ctx_abort_on_cap(
                    &ctx,
                    k,
                    config.alpha,
                    config.max_k_subsets,
                )?;
                if k == 1 {
                    raw_p_values = res.raw_p_values;
                }
                any_conservative |= res.used_conservative_bound;
                k_trajectory.push(FdpStepSummary {
                    k,
                    n_rejected: res.n_rejected,
                });
                final_k = k;
                final_rejected = res.rejected;
                final_n_rejected = res.n_rejected;
            } else {
                let res = compute_k_fwer_from_ctx(&ctx, k, config.alpha, config.max_k_subsets, mode);
                if k == 1 {
                    raw_p_values = res.raw_p_values;
                }
                any_conservative |= res.used_conservative_bound;
                k_trajectory.push(FdpStepSummary {
                    k,
                    n_rejected: res.n_rejected,
                });
                final_k = k;
                final_rejected = res.rejected;
                final_n_rejected = res.n_rejected;
            }

            // Exact rational stopping rule (fixes FATAL-1 / m-01): stop iff (N_k + 1) * gamma < k.
            if fdp_should_stop_exact(final_n_rejected, gamma, k) || final_n_rejected == m {
                break;
            }
            k += 1;
        }

        Some(FdpResult {
            gamma,
            alpha: config.alpha,
            n_obs: ctx.n_obs,
            n_hypotheses: m,
            n_bootstrap: ctx.n_bootstrap,
            hac_lags: ctx.hac_lags,
            block_length_used: ctx.block_length_used,
            final_k,
            n_rejected: final_n_rejected,
            rejected: final_rejected,
            k_trajectory,
            t_stats: ctx.t_stats.clone(),
            test_stats: ctx.test_stats.clone(),
            raw_p_values,
            order: ctx.order.clone(),
            used_conservative_bound: any_conservative,
        })
    };

    match config.k_step_mode {
        KStepMode::Exact => Ok(run_sweep(KStepMode::Exact, false).unwrap()),
        KStepMode::Envelope => Ok(run_sweep(KStepMode::Envelope, false).unwrap()),
        KStepMode::Auto => match run_sweep(KStepMode::Exact, true) {
            Some(res) => Ok(res),
            None => Ok(run_sweep(KStepMode::Envelope, false).unwrap()),
        },
    }
}

struct KFwerInner {
    raw_p_values: Vec<f64>,
    single_step_k_p_values: Vec<f64>,
    adjusted_k_p_values: Vec<f64>,
    rejected: Vec<bool>,
    n_rejected: usize,
    used_conservative_bound: bool,
}

fn compute_k_fwer_from_ctx_abort_on_cap(
    ctx: &BootstrapContext,
    k: usize,
    alpha: f64,
    max_subsets: usize,
) -> Option<KFwerInner> {
    let m = ctx.n_hypotheses;
    let b_total = ctx.n_bootstrap;
    let denom = (b_total + 1) as f64;

    let mut raw_exceed = vec![0usize; m];
    let mut full_k_max = vec![0.0f64; b_total];
    let mut scratch = Vec::with_capacity(m);

    for b in 0..b_total {
        let row = &ctx.boot_stats[b * m..(b + 1) * m];
        for h in 0..m {
            if exceeds_tie_aware(row[h], ctx.test_stats[h]) {
                raw_exceed[h] += 1;
            }
        }
        scratch.clear();
        scratch.extend_from_slice(row);
        full_k_max[b] = kth_largest_in_place(&mut scratch, k);
    }

    let raw_p_values: Vec<f64> = raw_exceed.iter().map(|&c| (1 + c) as f64 / denom).collect();
    let mut single_step_k_p_values = vec![1.0f64; m];
    for h in 0..m {
        let th = ctx.test_stats[h];
        let mut ex = 0usize;
        for &v in &full_k_max {
            if exceeds_tie_aware(v, th) {
                ex += 1;
            }
        }
        single_step_k_p_values[h] = (1 + ex) as f64 / denom;
    }

    let mut adjusted_k_p_values = vec![1.0f64; m];
    let mut prev = 0.0f64;
    for &h in ctx.order.iter().take(k.min(m)) {
        let p_adj = single_step_k_p_values[h].max(prev);
        adjusted_k_p_values[h] = p_adj;
        prev = p_adj;
    }

    let mut subset_buf = Vec::with_capacity(m);
    for s in k..m {
        let h = ctx.order[s];
        if prev > alpha {
            adjusted_k_p_values[h] = prev;
            continue;
        }
        let th = ctx.test_stats[h];
        let j_rej = &ctx.order[..s];
        let n_rem = &ctx.order[s..];
        let n_comb = binom_capped(s, k - 1, max_subsets.saturating_add(1));
        if n_comb > max_subsets {
            return None;
        }
        let mut max_ex = 0usize;
        let mut comb: Vec<usize> = (0..(k - 1)).collect();
        loop {
            let mut ex = 0usize;
            for b in 0..b_total {
                let row = &ctx.boot_stats[b * m..(b + 1) * m];
                subset_buf.clear();
                for &ci in &comb {
                    subset_buf.push(row[j_rej[ci]]);
                }
                for &idx in n_rem {
                    subset_buf.push(row[idx]);
                }
                if exceeds_tie_aware(kth_largest_in_place(&mut subset_buf, k), th) {
                    ex += 1;
                }
            }
            if ex > max_ex {
                max_ex = ex;
            }
            if !next_combination(&mut comb, s) {
                break;
            }
        }
        let p_tilde = (1 + max_ex) as f64 / denom;
        let p_adj = p_tilde.max(prev);
        adjusted_k_p_values[h] = p_adj;
        prev = p_adj;
    }

    let rejected: Vec<bool> = adjusted_k_p_values.iter().map(|&p| p <= alpha).collect();
    let n_rejected = rejected.iter().filter(|&&r| r).count();

    Some(KFwerInner {
        raw_p_values,
        single_step_k_p_values,
        adjusted_k_p_values,
        rejected,
        n_rejected,
        used_conservative_bound: false,
    })
}

fn compute_k_fwer_from_ctx(
    ctx: &BootstrapContext,
    k: usize,
    alpha: f64,
    max_subsets: usize,
    mode: KStepMode,
) -> KFwerInner {
    let m = ctx.n_hypotheses;
    let b_total = ctx.n_bootstrap;
    let denom = (b_total + 1) as f64;

    let mut raw_exceed = vec![0usize; m];
    let mut full_k_max = vec![0.0f64; b_total];
    let mut scratch = Vec::with_capacity(m);

    for b in 0..b_total {
        let row = &ctx.boot_stats[b * m..(b + 1) * m];
        for h in 0..m {
            if exceeds_tie_aware(row[h], ctx.test_stats[h]) {
                raw_exceed[h] += 1;
            }
        }
        scratch.clear();
        scratch.extend_from_slice(row);
        full_k_max[b] = kth_largest_in_place(&mut scratch, k);
    }

    let raw_p_values: Vec<f64> = raw_exceed.iter().map(|&c| (1 + c) as f64 / denom).collect();

    let mut single_step_k_p_values = vec![1.0f64; m];
    for h in 0..m {
        let th = ctx.test_stats[h];
        let mut ex = 0usize;
        for &v in &full_k_max {
            if exceeds_tie_aware(v, th) {
                ex += 1;
            }
        }
        single_step_k_p_values[h] = (1 + ex) as f64 / denom;
    }

    let mut adjusted_k_p_values = vec![1.0f64; m];
    let mut prev = 0.0f64;
    let mut used_conservative_bound = matches!(mode, KStepMode::Envelope);

    for &h in ctx.order.iter().take(k.min(m)) {
        let p_adj = single_step_k_p_values[h].max(prev);
        adjusted_k_p_values[h] = p_adj;
        prev = p_adj;
    }

    let mut subset_buf = Vec::with_capacity(m);
    for s in k..m {
        let h = ctx.order[s];
        let th = ctx.test_stats[h];
        let j_rej = &ctx.order[..s];
        let n_rem = &ctx.order[s..];

        let p_tilde = if k == 1 {
            let mut ex = 0usize;
            for b in 0..b_total {
                let row = &ctx.boot_stats[b * m..(b + 1) * m];
                let mut mx = f64::NEG_INFINITY;
                for &idx in n_rem {
                    if row[idx] > mx {
                        mx = row[idx];
                    }
                }
                if exceeds_tie_aware(mx, th) {
                    ex += 1;
                }
            }
            (1 + ex) as f64 / denom
        } else {
            let use_exact = match mode {
                KStepMode::Exact => true,
                KStepMode::Envelope => false,
                KStepMode::Auto => binom_capped(s, k - 1, max_subsets.saturating_add(1)) <= max_subsets,
            };
            if use_exact {
                let mut max_ex = 0usize;
                let mut comb: Vec<usize> = (0..(k - 1)).collect();
                loop {
                    let mut ex = 0usize;
                    for b in 0..b_total {
                        let row = &ctx.boot_stats[b * m..(b + 1) * m];
                        subset_buf.clear();
                        for &ci in &comb {
                            subset_buf.push(row[j_rej[ci]]);
                        }
                        for &idx in n_rem {
                            subset_buf.push(row[idx]);
                        }
                        if exceeds_tie_aware(kth_largest_in_place(&mut subset_buf, k), th) {
                            ex += 1;
                        }
                    }
                    if ex > max_ex {
                        max_ex = ex;
                    }
                    if !next_combination(&mut comb, s) {
                        break;
                    }
                }
                (1 + max_ex) as f64 / denom
            } else {
                used_conservative_bound = true;
                let mut ex = 0usize;
                for b in 0..b_total {
                    let row = &ctx.boot_stats[b * m..(b + 1) * m];
                    let mut mx = f64::NEG_INFINITY;
                    for &idx in n_rem {
                        if row[idx] > mx {
                            mx = row[idx];
                        }
                    }
                    let upper = mx.min(full_k_max[b]);
                    if exceeds_tie_aware(upper, th) {
                        ex += 1;
                    }
                }
                (1 + ex) as f64 / denom
            }
        };

        let p_adj = p_tilde.max(prev);
        adjusted_k_p_values[h] = p_adj;
        prev = p_adj;
    }

    let rejected: Vec<bool> = adjusted_k_p_values.iter().map(|&p| p <= alpha).collect();
    let n_rejected = rejected.iter().filter(|&&r| r).count();

    KFwerInner {
        raw_p_values,
        single_step_k_p_values,
        adjusted_k_p_values,
        rejected,
        n_rejected,
        used_conservative_bound,
    }
}

#[inline]
fn kth_largest_in_place(vals: &mut [f64], k: usize) -> f64 {
    let target = k - 1;
    let (_, nth, _) = vals.select_nth_unstable_by(target, |a, b| b.total_cmp(a));
    *nth
}

fn binom_capped(n: usize, r: usize, cap: usize) -> usize {
    if r > n {
        return 0;
    }
    let r = r.min(n - r);
    let mut res: u128 = 1;
    let cap128 = cap as u128;
    for i in 1..=r {
        res = res.saturating_mul((n - r + i) as u128) / (i as u128);
        if res >= cap128 {
            return cap;
        }
    }
    res as usize
}

fn next_combination(comb: &mut [usize], n: usize) -> bool {
    let r = comb.len();
    if r == 0 {
        return false;
    }
    for i in (0..r).rev() {
        if comb[i] < n - r + i {
            comb[i] += 1;
            for j in (i + 1)..r {
                comb[j] = comb[j - 1] + 1;
            }
            return true;
        }
    }
    false
}
