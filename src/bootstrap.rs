//! Time-series block bootstrap samplers and automatic optimal block-length selection.
//!
//! Implements:
//! - Politis & Romano (1994) Stationary Bootstrap with geometric block lengths $L \sim \mathrm{Geom}(p)$, $\mathbb{E}[L] = b = 1/p$.
//! - Politis & Romano (1992) Circular Block Bootstrap with fixed block length $b$.
//! - Politis & White (2004, footnote 3) / Patton, Politis & White (2009) automatic optimal block-length selector.

use crate::adaptive::{dd_add, dd_div_f64, dd_dot_unit, dd_sum, frexp_pos, ldexp_f64};
use crate::error::{Error, Result};
use crate::prng::Xoshiro256StarStar;

/// Bootstrap resampling scheme for dependent time series.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BootstrapMethod {
    /// Politis & Romano (1994) Stationary Bootstrap with expected block length `avg_block_len >= 1.0`.
    Stationary { avg_block_len: f64 },
    /// Politis & Romano (1992) Circular Block Bootstrap with integer `block_len >= 1`.
    Circular { block_len: usize },
}

/// Output of the Politis-White (2004) / Patton-Politis-White (2009) optimal block-length estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockLengthEstimate {
    /// Optimal expected block length for the Stationary Bootstrap ($b_{\mathrm{SB}}$).
    pub stationary: f64,
    /// Optimal fixed block length for the Circular Block Bootstrap ($b_{\mathrm{CB}}$).
    pub circular: f64,
    /// Adaptive flat-top spectral truncation bandwidth $M$.
    pub bandwidth_m: usize,
    /// Spectral bias constant $\hat{G} = 2 \sum_{k=1}^{M} \lambda(k/M) k \hat{R}(k)$.
    pub g_hat: f64,
    /// Stationary Bootstrap variance constant $\hat{D}_{\mathrm{SB}} = 2 \hat{g}(0)^2$.
    pub d_sb: f64,
    /// Circular Block Bootstrap variance constant $\hat{D}_{\mathrm{CB}} = \frac{4}{3} \hat{g}(0)^2$.
    pub d_cb: f64,
}

/// Matrix-level block-length summary across multiple hypothesis series.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixBlockLengthEstimate {
    /// Per-hypothesis block-length estimates.
    pub per_series: Vec<BlockLengthEstimate>,
    /// Median optimal Stationary Bootstrap block length across series.
    pub median_stationary: f64,
    /// Median optimal Circular Block Bootstrap block length across series.
    pub median_circular: f64,
}

/// Validates parameters for a [`BootstrapMethod`].
pub fn validate_bootstrap_method(method: BootstrapMethod) -> Result<()> {
    match method {
        BootstrapMethod::Stationary { avg_block_len } => {
            if !avg_block_len.is_finite() {
                return Err(Error::NonFiniteInput {
                    context: "avg_block_len".to_string(),
                });
            }
            if avg_block_len < 1.0 {
                return Err(Error::InvalidParameter {
                    parameter: "avg_block_len".to_string(),
                    message: "must be >= 1.0".to_string(),
                });
            }
            Ok(())
        }
        BootstrapMethod::Circular { block_len } => {
            if block_len < 1 {
                return Err(Error::InvalidParameter {
                    parameter: "block_len".to_string(),
                    message: "must be >= 1".to_string(),
                });
            }
            Ok(())
        }
    }
}

/// Draws a single Politis-Romano (1994) Stationary Bootstrap index sequence of length `n`
/// into `out` (which is resized to `n`).
///
/// The first index is drawn uniformly from `0..n`. Each subsequent position starts a new
/// uniform random block with probability $p = 1 / \mathrm{avg\_block\_len}$, or otherwise
/// continues circularly via `(prev + 1) % n`. Values `avg_block_len >= n` are valid in the
/// standalone index sampler and wrap circularly.
pub fn sample_stationary_indices_into(
    n: usize,
    avg_block_len: f64,
    prng: &mut Xoshiro256StarStar,
    out: &mut Vec<usize>,
) -> Result<()> {
    if n == 0 {
        return Err(Error::InvalidDimension {
            message: "n must be >= 1".to_string(),
        });
    }
    validate_bootstrap_method(BootstrapMethod::Stationary { avg_block_len })?;

    let p = 1.0 / avg_block_len;
    out.clear();
    if out.capacity() < n {
        out.try_reserve(n - out.capacity())
            .map_err(|_| Error::InvalidDimension {
                message: format!("failed to allocate bootstrap index buffer of length {n}"),
            })?;
    }

    let mut idx = prng.gen_index(n);
    out.push(idx);
    for _ in 1..n {
        let u = prng.next_f64();
        if u < p {
            idx = prng.gen_index(n);
        } else {
            idx += 1;
            if idx == n {
                idx = 0;
            }
        }
        out.push(idx);
    }
    Ok(())
}

/// Allocates and returns a single Politis-Romano (1994) Stationary Bootstrap index vector.
pub fn stationary_bootstrap_indices(
    n: usize,
    avg_block_len: f64,
    prng: &mut Xoshiro256StarStar,
) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    sample_stationary_indices_into(n, avg_block_len, prng, &mut out)?;
    Ok(out)
}

/// Draws a single Politis-Romano (1992) Circular Block Bootstrap index sequence of length `n`
/// into `out` (which is resized to `n`).
///
/// Draws $\lceil n / \mathrm{block\_len} \rceil$ starting indices uniformly from `0..n` and
/// fills contiguous circular blocks `(start + offset) % n`, truncating the final block to
/// length `n`. Values `block_len >= n` are valid in this standalone index sampler (though
/// disallowed in circular mean-test inference APIs where every resample would be a circular
/// permutation of the full sample).
pub fn sample_circular_indices_into(
    n: usize,
    block_len: usize,
    prng: &mut Xoshiro256StarStar,
    out: &mut Vec<usize>,
) -> Result<()> {
    if n == 0 {
        return Err(Error::InvalidDimension {
            message: "n must be >= 1".to_string(),
        });
    }
    validate_bootstrap_method(BootstrapMethod::Circular { block_len })?;

    out.clear();
    if out.capacity() < n {
        out.try_reserve(n - out.capacity())
            .map_err(|_| Error::InvalidDimension {
                message: format!("failed to allocate bootstrap index buffer of length {n}"),
            })?;
    }

    let mut remaining = n;
    while remaining > 0 {
        let start = prng.gen_index(n);
        let take = remaining.min(block_len);
        let mut idx = start;
        for _ in 0..take {
            out.push(idx);
            idx += 1;
            if idx == n {
                idx = 0;
            }
        }
        remaining -= take;
    }
    Ok(())
}

/// Allocates and returns a single Politis-Romano (1992) Circular Block Bootstrap index vector.
pub fn circular_block_bootstrap_indices(
    n: usize,
    block_len: usize,
    prng: &mut Xoshiro256StarStar,
) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    sample_circular_indices_into(n, block_len, prng, &mut out)?;
    Ok(out)
}

/// Draws a single bootstrap index sequence according to `method`.
pub fn sample_indices_into(
    n: usize,
    method: BootstrapMethod,
    prng: &mut Xoshiro256StarStar,
    out: &mut Vec<usize>,
) -> Result<()> {
    match method {
        BootstrapMethod::Stationary { avg_block_len } => {
            sample_stationary_indices_into(n, avg_block_len, prng, out)
        }
        BootstrapMethod::Circular { block_len } => {
            sample_circular_indices_into(n, block_len, prng, out)
        }
    }
}

/// Politis-Romano (1995) flat-top trapezoidal lag window.
#[inline]
fn flat_top_kernel(s: f64) -> f64 {
    let a = s.abs();
    if a <= 0.5 {
        1.0
    } else if a <= 1.0 {
        2.0 * (1.0 - a)
    } else {
        0.0
    }
}

/// Estimates optimal Stationary and Circular Block Bootstrap block lengths for a univariate
/// time series using Politis & White (2004, footnote 3) with the Patton, Politis & White (2009)
/// spectral variance correction.
///
/// Series shorter than 4 observations or constant (within scale-aware floating-point tolerance)
/// return `stationary = 1.0, circular = 1.0, bandwidth_m = 0`.
pub fn optimal_block_length(series: &[f64]) -> Result<BlockLengthEstimate> {
    let n = series.len();
    if n == 0 {
        return Err(Error::InvalidDimension {
            message: "series must be non-empty".to_string(),
        });
    }
    let mut max_abs_val = 0.0f64;
    for &v in series {
        if !v.is_finite() {
            return Err(Error::NonFiniteInput {
                context: "optimal_block_length series".to_string(),
            });
        }
        let av = v.abs();
        if av > max_abs_val {
            max_abs_val = av;
        }
    }
    if n < 4 {
        return Ok(BlockLengthEstimate {
            stationary: 1.0,
            circular: 1.0,
            bandwidth_m: 0,
            g_hat: 0.0,
            d_sb: 0.0,
            d_cb: 0.0,
        });
    }

    // Exact constant-series detection before any floating-point accumulation.
    let first = series[0];
    if series.iter().all(|&v| v == first) {
        return Ok(BlockLengthEstimate {
            stationary: 1.0,
            circular: 1.0,
            bandwidth_m: 0,
            g_hat: 0.0,
            d_sb: 0.0,
            d_cb: 0.0,
        });
    }

    // Lossless power-of-2 pre-scaling for extreme magnitudes (> 1e150 or < 1e-150) so
    // centering and double-double accumulation never overflow or underflow (fixes M-09).
    let e_max = if max_abs_val > 1e150 || (max_abs_val > 0.0 && max_abs_val < 1e-150) {
        frexp_pos(max_abs_val).1
    } else {
        0
    };
    let scaled: Vec<f64> = if e_max == 0 {
        series.to_vec()
    } else {
        series.iter().map(|&v| ldexp_f64(v, -e_max)).collect()
    };
    let max_abs_scaled = if e_max == 0 {
        max_abs_val
    } else {
        ldexp_f64(max_abs_val, -e_max)
    };

    let nf = n as f64;
    let mean_dd = dd_div_f64(dd_sum(&scaled), nf);
    if !mean_dd.0.is_finite() || !mean_dd.1.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "optimal_block_length mean overflow".to_string(),
        });
    }

    let mut centered = Vec::with_capacity(n);
    let mut max_abs_resid = 0.0f64;
    for &v in &scaled {
        let e_dd = dd_add((v, 0.0), (-mean_dd.0, -mean_dd.1));
        let e = e_dd.0 + e_dd.1;
        if !e.is_finite() {
            return Err(Error::NonFiniteInput {
                context: "optimal_block_length residual overflow".to_string(),
            });
        }
        let ae = e.abs();
        if ae > max_abs_resid {
            max_abs_resid = ae;
        }
        centered.push(e);
    }

    // Scale-aware degeneracy check to avoid magnifying floating-point rounding noise.
    if max_abs_resid == 0.0 || max_abs_resid <= 1e-14 * max_abs_scaled {
        return Ok(BlockLengthEstimate {
            stationary: 1.0,
            circular: 1.0,
            bandwidth_m: 0,
            g_hat: 0.0,
            d_sb: 0.0,
            d_cb: 0.0,
        });
    }

    // Direct division by max_abs_resid (never `1.0 / scale`, avoiding overflow at tiny scales).
    let scale = max_abs_resid;
    for e in centered.iter_mut() {
        *e /= scale;
    }

    let r0_dd = dd_div_f64(dd_dot_unit(&centered, &centered), nf);
    let r0_u = r0_dd.0 + r0_dd.1;
    if r0_u <= 1e-30 {
        return Ok(BlockLengthEstimate {
            stationary: 1.0,
            circular: 1.0,
            bandwidth_m: 0,
            g_hat: 0.0,
            d_sb: 0.0,
            d_cb: 0.0,
        });
    }

    let log10_n = nf.log10();
    let k_n = (log10_n.sqrt().ceil() as usize).max(5);
    let m_max = ((nf.sqrt().ceil() as usize) + k_n).min(n - 1);

    // Compute normalized sample autocovariances R_u(k) for k = 0..=m_max via double-double dot products.
    let mut r_hat_u = Vec::with_capacity(m_max + 1);
    r_hat_u.push(r0_u);
    for lag in 1..=m_max {
        let rl_dd = dd_div_f64(dd_dot_unit(&centered[..n - lag], &centered[lag..]), nf);
        r_hat_u.push(rl_dd.0 + rl_dd.1);
    }

    // Politis & White (2004, footnote 3) adaptive truncation lag m_hat:
    // smallest positive integer m_hat >= 1 with m_hat + K_N <= M_max such that
    // |rho(m_hat + j)| < 2 * sqrt(log10(n) / n) for j = 1..=K_N.
    let crit = 2.0 * (log10_n / nf).sqrt();
    let mut m_hat_found: Option<usize> = None;
    if m_max > k_n {
        let limit = m_max - k_n;
        for m in 1..=limit {
            let mut all_small = true;
            for j in 1..=k_n {
                if (r_hat_u[m + j] / r0_u).abs() >= crit {
                    all_small = false;
                    break;
                }
            }
            if all_small {
                m_hat_found = Some(m);
                break;
            }
        }
    }

    let bandwidth_m = match m_hat_found {
        Some(m) => (2 * m).min(m_max).max(1),
        None => m_max.max(1),
    };

    let mut g_hat_u = 0.0;
    let mut g0_u = r_hat_u[0];
    let mf = bandwidth_m as f64;
    for (lag, &rl) in r_hat_u.iter().enumerate().take(bandwidth_m + 1).skip(1) {
        let w = flat_top_kernel((lag as f64) / mf);
        g_hat_u += 2.0 * w * (lag as f64) * rl;
        g0_u += 2.0 * w * rl;
    }

    // Flat-top spectral density can occasionally dip non-positive in small samples;
    // clamp strictly positive for a well-defined MSE ratio.
    let g0_safe_u = g0_u.max(1e-12 * r0_u);
    let d_sb_u = 2.0 * g0_safe_u * g0_safe_u;
    let d_cb_u = (4.0 / 3.0) * g0_safe_u * g0_safe_u;

    // Scale cancels identically in G^2 / D!
    let b_max = (3.0 * nf.sqrt()).ceil().min(nf / 3.0).max(1.0);
    let b_sb = ((2.0 * g_hat_u * g_hat_u / d_sb_u).cbrt() * nf.cbrt()).clamp(1.0, b_max);
    let b_cb = ((2.0 * g_hat_u * g_hat_u / d_cb_u).cbrt() * nf.cbrt()).clamp(1.0, b_max);

    // Reconstruct unscaled spectral constants via exact exponent arithmetic (identical in Python).
    let (ms, es) = frexp_pos(scale);
    let total_e = es + e_max;
    let ms2 = ms * ms;
    let g_hat = ldexp_f64(g_hat_u * ms2, 2 * total_e);
    let g0_ms4 = (g0_safe_u * ms2) * (g0_safe_u * ms2);
    let d_sb = ldexp_f64(2.0 * g0_ms4, 4 * total_e);
    let d_cb = ldexp_f64((4.0 / 3.0) * g0_ms4, 4 * total_e);
    if !g_hat.is_finite() || !d_sb.is_finite() || !d_cb.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "optimal_block_length spectral constant overflow".to_string(),
        });
    }

    Ok(BlockLengthEstimate {
        stationary: b_sb,
        circular: b_cb,
        bandwidth_m,
        g_hat,
        d_sb,
        d_cb,
    })
}

/// Computes per-column optimal block-length estimates and their cross-sectional medians
/// for a rectangular column-major matrix (`columns[j]` is hypothesis `j` of length `n`).
pub fn optimal_block_length_columns(columns: &[Vec<f64>]) -> Result<MatrixBlockLengthEstimate> {
    if columns.is_empty() {
        return Err(Error::InvalidDimension {
            message: "matrix must have at least one column".to_string(),
        });
    }
    let expected_len = columns[0].len();
    if expected_len == 0 {
        return Err(Error::InvalidDimension {
            message: "matrix columns must be non-empty".to_string(),
        });
    }
    for (j, col) in columns.iter().enumerate() {
        if col.len() != expected_len {
            return Err(Error::InvalidDimension {
                message: format!(
                    "ragged matrix: column {j} has length {}, expected {expected_len}",
                    col.len()
                ),
            });
        }
    }

    let mut per_series = Vec::with_capacity(columns.len());
    let mut sbs = Vec::with_capacity(columns.len());
    let mut cbs = Vec::with_capacity(columns.len());
    for col in columns {
        let est = optimal_block_length(col)?;
        sbs.push(est.stationary);
        cbs.push(est.circular);
        per_series.push(est);
    }
    let median_stationary = median_slice(&mut sbs);
    let median_circular = median_slice(&mut cbs);
    Ok(MatrixBlockLengthEstimate {
        per_series,
        median_stationary,
        median_circular,
    })
}

fn median_slice(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len();
    if m % 2 == 1 {
        vals[m / 2]
    } else {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_bootstrap_mean_block_length_and_wrap() {
        let mut prng = Xoshiro256StarStar::from_seed(2026);
        let idx = stationary_bootstrap_indices(20, 50.0, &mut prng).unwrap();
        assert_eq!(idx.len(), 20);
        assert!(idx.iter().all(|&i| i < 20));

        // b = 1.0 corresponds to i.i.d. resampling.
        let iid = stationary_bootstrap_indices(100, 1.0, &mut prng).unwrap();
        assert_eq!(iid.len(), 100);
    }

    #[test]
    fn circular_bootstrap_handles_block_ge_n() {
        let mut prng = Xoshiro256StarStar::from_seed(77);
        let idx = circular_block_bootstrap_indices(10, 25, &mut prng).unwrap();
        assert_eq!(idx.len(), 10);
        for w in idx.windows(2) {
            assert_eq!(w[1], (w[0] + 1) % 10);
        }
    }

    #[test]
    fn ppw_footnote3_indexing_and_constant_series() {
        // Politis & White (2004, footnote 3): x = 1..=10 => m_hat = 1, M = 2.
        let x: Vec<f64> = (1..=10).map(|v| v as f64).collect();
        let est = optimal_block_length(&x).unwrap();
        assert_eq!(est.bandwidth_m, 2);
        assert!((est.stationary - 1.504104).abs() < 1e-5);
        assert!((est.circular - 1.721769).abs() < 1e-5);

        // Non-binary-exact decimal constant columns must return block_len = 1.0.
        for &val in &[0.1, 100.1, -std::f64::consts::PI] {
            let c = vec![val; 1000];
            let ec = optimal_block_length(&c).unwrap();
            assert_eq!(ec.stationary, 1.0);
            assert_eq!(ec.circular, 1.0);
            assert_eq!(ec.bandwidth_m, 0);
        }

        // Ragged matrix columns rejected cleanly.
        assert!(optimal_block_length_columns(&[vec![1.0; 10], vec![1.0; 9]]).is_err());
    }

    #[test]
    fn ppw_block_length_increases_with_persistence() {
        // Synthetic Gaussian AR(1) comparison using truncated-tail Box-Muller draws (u1 >= 1e-12).
        let mut prng = Xoshiro256StarStar::from_seed(999);
        let n = 1000;
        let mut eps = Vec::with_capacity(n);
        for _ in 0..n {
            let u1 = prng.next_f64().max(1e-12);
            let u2 = prng.next_f64();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            eps.push(z);
        }
        let mut ar = vec![0.0; n];
        for t in 1..n {
            ar[t] = 0.75 * ar[t - 1] + eps[t];
        }
        let est_wn = optimal_block_length(&eps).unwrap();
        let est_ar = optimal_block_length(&ar).unwrap();
        assert!(est_wn.stationary >= 1.0);
        assert!(
            est_ar.stationary > est_wn.stationary + 5.0,
            "expected AR(1) block length ({}) >> white noise ({})",
            est_ar.stationary,
            est_wn.stationary
        );
        assert!(est_ar.circular >= est_ar.stationary);
    }
}
