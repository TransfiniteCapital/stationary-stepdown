//! Generic information-theoretic generalization bound calculators for adaptive
//! sequential hypothesis selection.
//!
//! Implements range-safe evaluation (avoiding avoidable underflow/overflow at extreme
//! scales) for:
//! - Generic $\sigma$-sub-Gaussian mutual-information bound (Russo & Zou 2020; Xu & Raginsky 2017):
//!   $|\mathbb{E}[R(W) - \hat{R}_n(W)]| \le \sigma \sqrt{2 I(S; W) / n_{\mathrm{eff}}}$.
//! - Generic $(\nu, c)$-sub-Gamma mutual-information bound:
//!   $|\mathbb{E}[R(W) - \hat{R}_n(W)]| \le \sqrt{2 \nu I(S; W) / n_{\mathrm{eff}}} + c I(S; W) / n_{\mathrm{eff}}$.
//! - Sequential adaptive query budget calculator with forward/inverse consistency at
//!   finite hypothesis-space cardinality boundaries.
//! - Sparse trigger-count-capped reusable-holdout transcript bound (`TC-WP-2026-01`,
//!   Proposition 3.5): $O(1)$ Binomial Theorem formula when $B_0 \ge T$ and $O(1)$-memory
//!   streaming log-sum-exp when $0 < B_0 < T$.
//!
//! Note: These calculators evaluate generic MI inequalities under externally justified
//! tail and effective-sample-size parameters. Dependent-data mixing remainders ($\Delta_{\mathrm{mix}}$)
//! and holdout embargo terms ($\beta(g)$) from `TC-WP-2026-01` are additive external corrections.

use std::f64::consts::{FRAC_1_SQRT_2, LN_2};

use crate::error::{Error, Result};

/// Maximum exact summation steps permitted in `sparse_holdout_bound` when `0 < max_triggers_b0 < n_queries`.
/// When `max_triggers_b0 >= n_queries`, the exact $O(1)$ Binomial Theorem formula `T * ln(1 + Q)` applies
/// for arbitrary `T` with zero loop iterations.
pub const MAX_SPARSE_EXACT_TRIGGERS: usize = 1_000_000;

/// Result of a mutual-information generalization bound evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeneralizationBound {
    /// Upper bound on $|\mathbb{E}[R(W) - \hat{R}_n(W)]|$.
    pub bound: f64,
    /// Mutual information $I(S; W)$ in nats.
    pub mutual_info_nats: f64,
    /// Effective sample size $n_{\mathrm{eff}}$.
    pub n_eff: f64,
    /// Attained interior Legendre-Fenchel dual optimizer $\lambda^*$ (`None` when $I = 0$,
    /// when $\nu = 0, c > 0$ so the infimum is unattained on $(0, n_{\mathrm{eff}}/c)$, or
    /// when $\lambda^*$ exceeds finite `f64` range).
    pub optimal_lambda: Option<f64>,
}

/// Configuration for the sequential adaptive query budget calculator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveBudgetConfig {
    /// Effective sample size $n_{\mathrm{eff}} > 0$.
    pub n_eff: f64,
    /// Sub-Gaussian scale parameter $\sigma > 0$ (variance proxy $\nu = \sigma^2$).
    pub sigma: f64,
    /// Sub-Gamma tail scale $c \ge 0$ (`0.0` recovers pure $\sigma$-sub-Gaussian bounds).
    pub sub_gamma_c: f64,
    /// Number of sequential adaptive queries $T \ge 1$.
    pub n_queries: usize,
    /// Triggered payload bits revealed per query ($b_q \ge 0$; $2^{b_q}$ triggered states).
    pub bits_per_query: f64,
    /// Optional finite effective hypothesis space cardinality $M \ge 1$ ($I \le \ln M$).
    pub hypothesis_space_size: Option<usize>,
    /// Target generalization gap ceiling $\varepsilon > 0$.
    pub target_gap: f64,
    /// Per-query probability $q \in (0, 1]$ that a gated holdout emits a triggered response
    /// instead of a single silent symbol.
    pub threshold_trigger_prob: f64,
}

/// Output of the sequential adaptive query budget analysis.
///
/// Whenever `hypothesis_space_size` $M$ satisfies the forward-bound predicate
/// $B(\ln M) \le \varepsilon$ (or per-query leakage is zero), every query count $T \ge 1$
/// satisfies the stated capped bound and the corresponding `max_queries_*` field is `None`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveBudgetResult {
    /// Worst-case adaptive mutual information upper bound (nats).
    pub mutual_info_worst_case_nats: f64,
    /// Per-round gated-channel mutual information upper bound (nats).
    pub mutual_info_thresholded_nats: f64,
    /// Non-adaptive pre-committed logarithmic mutual information bound (nats).
    pub mutual_info_non_adaptive_nats: f64,
    /// Generalization gap upper bound under worst-case adaptive querying.
    pub worst_case_gap: f64,
    /// Generalization gap upper bound under per-round gated-channel querying.
    pub thresholded_holdout_gap: f64,
    /// Generalization gap upper bound under non-adaptive querying.
    pub non_adaptive_gap: f64,
    /// Maximum mutual information $I_{\max}(\varepsilon)$ (nats) compatible with `target_gap`.
    pub max_mutual_info_nats: f64,
    /// Maximum feasible adaptive queries under worst-case chain-rule leakage (`None` = unbounded).
    pub max_queries_worst_case: Option<u64>,
    /// Maximum feasible adaptive queries under gated-channel leakage (`None` = unbounded).
    pub max_queries_thresholded: Option<u64>,
    /// Maximum feasible non-adaptive queries (`None` = unbounded when cardinality-capped).
    pub max_queries_non_adaptive: Option<u64>,
    /// Whether `worst_case_gap <= target_gap`.
    pub within_target_worst_case: bool,
    /// Whether `thresholded_holdout_gap <= target_gap`.
    pub within_target_thresholded: bool,
    /// Whether the finite hypothesis-space cap already satisfies `target_gap` for all $T \ge 1$.
    pub cardinality_cap_unbounded: bool,
}

/// Configuration for the sparse trigger-count-capped reusable-holdout transcript bound
/// (`TC-WP-2026-01`, Proposition 3.5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseHoldoutConfig {
    /// Effective sample size $n_{\mathrm{eff}} > 0$.
    pub n_eff: f64,
    /// Sub-Gaussian scale parameter $\sigma > 0$ (variance proxy $\nu = \sigma^2$).
    pub sigma: f64,
    /// Sub-Gamma tail scale $c \ge 0$.
    pub sub_gamma_c: f64,
    /// Total number of adaptive holdout queries $T \ge 1$.
    pub n_queries: usize,
    /// Hard upper cap $B_0 \ge 0$ on the number of triggered holdout responses.
    pub max_triggers_b0: usize,
    /// Non-silent response alphabet cardinality $Q \ge 1$ per trigger event.
    pub alphabet_size_q: usize,
    /// Optional finite effective hypothesis space cardinality $M \ge 1$ ($I \le \ln M$).
    pub hypothesis_space_size: Option<usize>,
}

/// Output of the sparse trigger-count-capped reusable-holdout bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SparseHoldoutResult {
    /// Exact log-transcript-count MI bound $\min\bigl(\log \sum_{j=0}^{\min(B_0, T)} \binom{T}{j} Q^j,\, \ln M\bigr)$ (nats).
    pub exact_transcript_mi_nats: f64,
    /// Closed-form logarithmic upper envelope $\min(B_0 \log(Q T + 1), \ln M)$ (nats).
    pub log_envelope_mi_nats: f64,
    /// Generalization gap upper bound evaluated at `exact_transcript_mi_nats`.
    pub sparse_gap: f64,
    /// Generalization gap upper bound evaluated at `log_envelope_mi_nats`.
    pub log_envelope_gap: f64,
}

/// Converts information measured in bits ($\log_2$) to nats ($\ln$).
#[inline]
pub fn bits_to_nats(bits: f64) -> f64 {
    bits * LN_2
}

/// Stable `ln(exp(a) + exp(b))`.
#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + (-(a - b).abs()).exp().ln_1p()
}

/// Exact IEEE-754 `frexp`: decomposes positive finite `x` into `(m, e)` with `m in [0.5, 1.0)`
/// and `x == m * 2^e`.
#[inline]
pub(crate) fn frexp_pos(x: f64) -> (f64, i32) {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        // Subnormal: scale up by 2^54 to normalize exactly.
        let scaled = x * f64::from_bits(0x4350_0000_0000_0000); // 2^54
        let (m, e) = frexp_pos(scaled);
        return (m, e - 54);
    }
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3fe0_0000_0000_0000);
    let e = exp_bits - 1022;
    (m, e)
}

/// Exact IEEE-754 `ldexp`: returns `x * 2^exp` without intermediate underflow/overflow.
#[inline]
pub(crate) fn ldexp_f64(mut x: f64, mut exp: i32) -> f64 {
    if x == 0.0 || !x.is_finite() || exp == 0 {
        return x;
    }
    while exp > 1023 {
        x *= f64::from_bits(0x7fe0_0000_0000_0000); // 2^1023
        exp -= 1023;
        if !x.is_finite() {
            return x;
        }
    }
    while exp < -1022 {
        x *= f64::from_bits(0x0010_0000_0000_0000); // 2^-1022
        exp += 1022;
        if x == 0.0 {
            return 0.0;
        }
    }
    let factor = f64::from_bits(((exp + 1023) as u64) << 52);
    x * factor
}

/// 106-bit double-double constant for $\ln 2$.
pub(crate) const LN2_DD: (f64, f64) = (LN_2, 2.3190468138462996e-17);

/// Knuth's error-free `TwoSum` transformation (bit-identical across Rust and Python/NumPy).
#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Dekker's `QuickTwoSum` assuming `|a| >= |b|`.
#[inline]
pub(crate) fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let e = b - (s - a);
    (s, e)
}

/// Veltkamp splitting (`2^27 + 1`) for non-FMA bit-identical IEEE-754 `TwoProd`.
#[inline]
fn veltkamp_split(a: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let c = SPLIT * a;
    let hi = c - (c - a);
    let lo = a - hi;
    (hi, lo)
}

/// Dekker–Veltkamp error-free `TwoProd` (no FMA; bit-identical across Rust and Python/NumPy).
/// Scales inputs exceeding `1e290` by exact power-of-2 `2^-54` to prevent split overflow.
#[inline]
pub(crate) fn two_prod(mut a: f64, mut b: f64) -> (f64, f64) {
    let mut sh: i32 = 0;
    if a.abs() > 1e290 {
        a = ldexp_f64(a, -54);
        sh += 54;
    }
    if b.abs() > 1e290 {
        b = ldexp_f64(b, -54);
        sh += 54;
    }
    let p = a * b;
    let (a_hi, a_lo) = veltkamp_split(a);
    let (b_hi, b_lo) = veltkamp_split(b);
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    if sh != 0 {
        (ldexp_f64(p, sh), ldexp_f64(err, sh))
    } else {
        (p, err)
    }
}

/// Fast non-branching `TwoProd` for unit-bounded inputs `|a|, |b| <= 1.0`.
#[inline]
pub(crate) fn two_prod_unit(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (a_hi, a_lo) = veltkamp_split(a);
    let (b_hi, b_lo) = veltkamp_split(b);
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

/// Double-double addition `(a_hi, a_lo) + (b_hi, b_lo)`.
#[inline]
pub(crate) fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s_hi, s_lo) = two_sum(a.0, b.0);
    let (t_hi, t_lo) = two_sum(a.1, b.1);
    let (s_hi, s_lo) = quick_two_sum(s_hi, s_lo + t_hi);
    quick_two_sum(s_hi, s_lo + t_lo)
}

/// Double-double multiplication by a scalar `f64`.
#[inline]
pub(crate) fn dd_mul_f64(a: (f64, f64), b: f64) -> (f64, f64) {
    let (p_hi, p_lo) = two_prod(a.0, b);
    quick_two_sum(p_hi, p_lo + a.1 * b)
}

/// Double-double multiplication `(a_hi, a_lo) * (b_hi, b_lo)`.
#[inline]
pub(crate) fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (p_hi, p_lo) = two_prod(a.0, b.0);
    quick_two_sum(p_hi, p_lo + (a.0 * b.1 + a.1 * b.0))
}

/// Double-double division by a positive scalar `d`.
#[inline]
pub(crate) fn dd_div_f64(a: (f64, f64), d: f64) -> (f64, f64) {
    let q1 = a.0 / d;
    let (p_hi, p_lo) = two_prod(q1, d);
    let (r_hi, r_lo) = dd_add(a, (-p_hi, -p_lo));
    let q2 = (r_hi + r_lo) / d;
    quick_two_sum(q1, q2)
}

/// Double-double division `a / b`.
#[inline]
pub(crate) fn dd_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let q1 = a.0 / b.0;
    let (p_hi, p_lo) = dd_mul_f64(b, q1);
    let (r_hi, r_lo) = dd_add(a, (-p_hi, -p_lo));
    let q2 = (r_hi + r_lo) / b.0;
    quick_two_sum(q1, q2)
}

/// Double-double square root for `a >= 0`.
#[inline]
pub(crate) fn dd_sqrt(a: (f64, f64)) -> (f64, f64) {
    if a.0 <= 0.0 {
        return (0.0, 0.0);
    }
    let x = a.0.sqrt();
    let (sq_hi, sq_lo) = two_prod(x, x);
    let (rem_hi, rem_lo) = dd_add(a, (-sq_hi, -sq_lo));
    let dx = (rem_hi + rem_lo) / (2.0 * x);
    quick_two_sum(x, dx)
}

/// Double-double compensated sum of a slice of `f64`.
#[inline]
pub(crate) fn dd_sum(xs: &[f64]) -> (f64, f64) {
    let mut s = (0.0f64, 0.0f64);
    for &x in xs {
        let (hi, lo) = two_sum(s.0, x);
        s = quick_two_sum(hi, s.1 + lo);
    }
    s
}

/// Double-double dot product of two unit-bounded slices `|a[t]|, |b[t]| <= 1.0`.
#[inline]
pub(crate) fn dd_dot_unit(a: &[f64], b: &[f64]) -> (f64, f64) {
    let mut s = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (p_hi, p_lo) = two_prod_unit(x, y);
        s = dd_add(s, (p_hi, p_lo));
    }
    s
}

/// Exact lossless conversion of any `u64` into a 106-bit double-double.
#[inline]
fn dd_u64_to_dd(q: u64) -> (f64, f64) {
    let hi = ((q >> 32) as f64) * 4_294_967_296.0;
    let lo = (q & 0xffff_ffff) as f64;
    two_sum(hi, lo)
}

/// 106-bit double-double natural logarithm of any positive `u64` (`q >= 1`).
fn dd_ln_u64(q: u64) -> (f64, f64) {
    if q <= 1 {
        return (0.0, 0.0);
    }
    let q_dd = dd_u64_to_dd(q);
    let (_, mut e) = frexp_pos(q_dd.0);
    let mut x = (ldexp_f64(q_dd.0, -e), ldexp_f64(q_dd.1, -e));
    if x.0 < FRAC_1_SQRT_2 {
        x = (x.0 * 2.0, x.1 * 2.0);
        e -= 1;
    }
    let z = dd_div(dd_add(x, (-1.0, 0.0)), dd_add(x, (1.0, 0.0)));
    let z2 = dd_mul(z, z);
    let mut term = z;
    let mut acc = z;
    let mut k = 3u32;
    while k <= 43 {
        term = dd_mul(term, z2);
        acc = dd_add(acc, dd_div_f64(term, k as f64));
        k += 2;
    }
    let ln_x = (acc.0 * 2.0, acc.1 * 2.0);
    dd_add(dd_mul_f64(LN2_DD, e as f64), ln_x)
}

/// Normalizes a positive double-double `x` into `(mant, exp)` with `mant.0 in [0.5, 1.0)`.
#[inline]
fn dd_frexp_pos(x: (f64, f64)) -> ((f64, f64), i32) {
    let (_, e) = frexp_pos(x.0);
    ((ldexp_f64(x.0, -e), ldexp_f64(x.1, -e)), e)
}

/// Range-safe 106-bit double-double predicate checking whether
/// `sigma * sqrt(2 * I / n_eff) + c * I / n_eff <= target_gap`,
/// where `I = mi_mant * 2^{mi_exp}` with `mi_mant.0 in [0.25, 1.0)` (or zero if `mi_mant.0 <= 0`).
/// Completely immune to intermediate overflow and underflow across the entire `f64` exponent range.
fn range_safe_dd_gap_leq(
    sigma: f64,
    c: f64,
    mi_mant: (f64, f64),
    mi_exp: i32,
    n_eff: f64,
    target_gap: f64,
) -> bool {
    if mi_mant.0 <= 0.0 {
        return true;
    }
    let (ms, es) = frexp_pos(sigma);
    let (mn, en) = frexp_pos(n_eff);
    let (mt, et) = frexp_pos(target_gap);

    // Sqrt term: sigma * sqrt(2 * mi_mant * 2^{mi_exp} / n_eff)
    let diff = mi_exp - en;
    let half = diff.div_euclid(2);
    let rem = diff.rem_euclid(2);
    let rad_scale = if rem == 1 { 4.0 } else { 2.0 };
    let rad_dd = dd_div_f64(dd_mul_f64(mi_mant, rad_scale), mn);
    let s_mant = dd_mul_f64(dd_sqrt(rad_dd), ms);
    let s_exp_rel = es + half - et;

    if s_exp_rel > 4 {
        return false;
    }
    let (s_val, s_tiny) = if s_exp_rel < -120 {
        ((0.0, 0.0), true)
    } else {
        (
            (ldexp_f64(s_mant.0, s_exp_rel), ldexp_f64(s_mant.1, s_exp_rel)),
            false,
        )
    };

    // Linear term: c * mi_mant * 2^{mi_exp} / n_eff
    let (l_val, l_tiny) = if c == 0.0 {
        ((0.0, 0.0), false)
    } else {
        let (mc, ec) = frexp_pos(c);
        let l_mant = dd_div_f64(dd_mul_f64(mi_mant, mc), mn);
        let l_exp_rel = ec + mi_exp - en - et;
        if l_exp_rel > 4 {
            return false;
        }
        if l_exp_rel < -120 {
            ((0.0, 0.0), true)
        } else {
            (
                (ldexp_f64(l_mant.0, l_exp_rel), ldexp_f64(l_mant.1, l_exp_rel)),
                false,
            )
        }
    };

    let total = dd_add(s_val, l_val);
    let d = dd_add(total, (-mt, 0.0));
    if d.0 < 0.0 || (d.0 == 0.0 && d.1 < 0.0) {
        true
    } else if d.0 > 0.0 || (d.0 == 0.0 && d.1 > 0.0) {
        false
    } else {
        !s_tiny && !l_tiny
    }
}

/// Range-safe evaluation of `sigma * sqrt(2 * I / n_eff)` using exact power-of-2 exponent
/// splitting (full 53-bit precision across the entire IEEE-754 exponent range).
#[inline]
fn range_safe_sigma_sqrt_term(sigma: f64, mutual_info_nats: f64, n_eff: f64) -> Result<f64> {
    if sigma == 0.0 || mutual_info_nats == 0.0 {
        return Ok(0.0);
    }
    let (ms, es) = frexp_pos(sigma);
    let (mi, ei) = frexp_pos(mutual_info_nats);
    let (mn, en) = frexp_pos(n_eff);
    let diff = ei - en;
    let half = diff.div_euclid(2);
    let rem = diff.rem_euclid(2);
    let rad = (2.0 * mi / mn) * if rem == 1 { 2.0 } else { 1.0 };
    let val = ldexp_f64(ms * rad.sqrt(), es + half);
    if !val.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "sub_gaussian_bound overflow".to_string(),
        });
    }
    Ok(val)
}

/// Range-safe evaluation of `sqrt(2 * nu * I / n_eff)` using exact power-of-2 exponent splitting.
#[inline]
fn range_safe_nu_sqrt_term(nu: f64, mutual_info_nats: f64, n_eff: f64) -> Result<f64> {
    if nu == 0.0 || mutual_info_nats == 0.0 {
        return Ok(0.0);
    }
    let (mv, ev) = frexp_pos(nu);
    let (mi, ei) = frexp_pos(mutual_info_nats);
    let (mn, en) = frexp_pos(n_eff);
    let sum_e = ev + ei - en;
    let half = sum_e.div_euclid(2);
    let rem = sum_e.rem_euclid(2);
    let rad = (2.0 * mv * mi / mn) * if rem == 1 { 2.0 } else { 1.0 };
    let val = ldexp_f64(rad.sqrt(), half);
    if !val.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "sub_gamma_bound sqrt term overflow".to_string(),
        });
    }
    Ok(val)
}

/// Range-safe evaluation of `c * I / n_eff` using exact power-of-2 exponent splitting.
#[inline]
fn range_safe_linear_term(c: f64, mutual_info_nats: f64, n_eff: f64) -> Result<f64> {
    if c == 0.0 || mutual_info_nats == 0.0 {
        return Ok(0.0);
    }
    let (mc, ec) = frexp_pos(c);
    let (mi, ei) = frexp_pos(mutual_info_nats);
    let (mn, en) = frexp_pos(n_eff);
    let val = ldexp_f64((mc * mi) / mn, ec + ei - en);
    if !val.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "sub_gamma_bound linear term overflow".to_string(),
        });
    }
    Ok(val)
}

/// Range-safe evaluation of `sigma * sqrt(2 * I / n_eff) + c * I / n_eff` without squaring `sigma`.
fn range_safe_sub_gamma_from_sigma(
    sigma: f64,
    c: f64,
    mutual_info_nats: f64,
    n_eff: f64,
) -> Result<f64> {
    let s_term = range_safe_sigma_sqrt_term(sigma, mutual_info_nats, n_eff)?;
    let l_term = range_safe_linear_term(c, mutual_info_nats, n_eff)?;
    let total = s_term + l_term;
    if !total.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "sub_gamma_bound overflow".to_string(),
        });
    }
    Ok(total)
}

/// Binary Shannon entropy $h_2(q) = -q \ln q - (1 - q) \ln(1 - q)$ in nats for $q \in [0, 1]$,
/// using `log1p(-p)` on the smaller tail to prevent cancellation near $0$ and $1$.
pub fn binary_entropy_nats(q: f64) -> Result<f64> {
    if !q.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "binary_entropy_nats q".to_string(),
        });
    }
    if !(0.0..=1.0).contains(&q) {
        return Err(Error::InvalidParameter {
            parameter: "q".to_string(),
            message: "must lie in [0, 1]".to_string(),
        });
    }
    if q == 0.0 || q == 1.0 {
        return Ok(0.0);
    }
    let p = if q <= 0.5 { q } else { 1.0 - q };
    Ok(-(p * p.ln() + (1.0 - p) * (-p).ln_1p()))
}

/// Computes the generic $\sigma$-sub-Gaussian mutual-information generalization bound
/// using range-safe evaluation:
///
/// $$\left|\mathbb{E}[R(W) - \hat{R}_n(W)]\right| \le \sigma \sqrt{\frac{2 I(S; W)}{n_{\mathrm{eff}}}}.$$
pub fn sub_gaussian_bound(
    sigma: f64,
    mutual_info_nats: f64,
    n_eff: f64,
) -> Result<GeneralizationBound> {
    check_non_negative_finite("sigma", sigma)?;
    check_non_negative_finite("mutual_info_nats", mutual_info_nats)?;
    check_positive_finite("n_eff", n_eff)?;

    let bound = range_safe_sigma_sqrt_term(sigma, mutual_info_nats, n_eff)?;

    let optimal_lambda = if mutual_info_nats > 0.0 && sigma > 0.0 {
        let log_lam = 0.5 * (LN_2 + mutual_info_nats.ln() + n_eff.ln()) - sigma.ln();
        let lam = log_lam.exp();
        if lam.is_finite() && lam > 0.0 {
            Some(lam)
        } else {
            None
        }
    } else {
        None
    };

    Ok(GeneralizationBound {
        bound,
        mutual_info_nats,
        n_eff,
        optimal_lambda,
    })
}

/// Computes the generic $(\nu, c)$-sub-Gamma mutual-information generalization bound
/// using range-safe evaluation:
///
/// $$\left|\mathbb{E}[R(W) - \hat{R}_n(W)]\right| \le \sqrt{\frac{2 \nu I(S; W)}{n_{\mathrm{eff}}}} + \frac{c I(S; W)}{n_{\mathrm{eff}}}.$$
///
/// When $\nu = 0$ and $c > 0, I > 0$, the dual infimum $c I / n_{\mathrm{eff}}$ is only
/// approached at the excluded boundary $n_{\mathrm{eff}}/c$, so `optimal_lambda` is `None`.
pub fn sub_gamma_bound(
    nu: f64,
    c: f64,
    mutual_info_nats: f64,
    n_eff: f64,
) -> Result<GeneralizationBound> {
    check_non_negative_finite("nu", nu)?;
    check_non_negative_finite("c", c)?;
    check_non_negative_finite("mutual_info_nats", mutual_info_nats)?;
    check_positive_finite("n_eff", n_eff)?;

    let sqrt_term = range_safe_nu_sqrt_term(nu, mutual_info_nats, n_eff)?;
    let linear_term = range_safe_linear_term(c, mutual_info_nats, n_eff)?;
    let bound = sqrt_term + linear_term;
    if !bound.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "sub_gamma_bound overflow".to_string(),
        });
    }

    // Interior optimizer lambda* = 1 / (c / n_eff + sqrt(nu / (2 * I * n_eff))) in log-space.
    let optimal_lambda = if mutual_info_nats > 0.0 && nu > 0.0 {
        let log_term_b = 0.5 * (nu.ln() - LN_2 - mutual_info_nats.ln() - n_eff.ln());
        let log_inv_lam = if c > 0.0 {
            log_add_exp(c.ln() - n_eff.ln(), log_term_b)
        } else {
            log_term_b
        };
        let lam = (-log_inv_lam).exp();
        if lam.is_finite() && lam > 0.0 {
            Some(lam)
        } else {
            None
        }
    } else {
        None
    };

    Ok(GeneralizationBound {
        bound,
        mutual_info_nats,
        n_eff,
        optimal_lambda,
    })
}

/// Range-safe inverse of the $(\sigma^2, c)$-sub-Gamma bound in log-space, returning
/// $\ln I_{\max}(\varepsilon)$ without squaring $\sigma$ or overflowing intermediates.
fn log_max_mutual_info_from_sigma(sigma: f64, c: f64, n_eff: f64, target_gap: f64) -> f64 {
    let ln_eps = target_gap.ln();
    let ln_n = n_eff.ln();
    let ln_u = if c == 0.0 {
        ln_eps - 0.5 * LN_2 - sigma.ln()
    } else {
        let ln_2sig2 = LN_2 + 2.0 * sigma.ln();
        let ln_4ceps = 2.0 * LN_2 + c.ln() + ln_eps;
        let ln_disc = 0.5 * log_add_exp(ln_2sig2, ln_4ceps);
        let ln_s = 0.5 * LN_2 + sigma.ln();
        let ln_denom = log_add_exp(ln_s, ln_disc);
        LN_2 + ln_eps - ln_denom
    };
    ln_n + 2.0 * ln_u
}

/// Exact inverse of the $(\nu, c)$-sub-Gamma bound: solves
/// $\sqrt{2 \nu I / n_{\mathrm{eff}}} + c I / n_{\mathrm{eff}} = \varepsilon$
/// for $I_{\max}(\varepsilon) \ge 0$ without catastrophic cancellation or premature overflow.
pub fn max_mutual_info_for_gap(nu: f64, c: f64, n_eff: f64, target_gap: f64) -> Result<f64> {
    check_non_negative_finite("nu", nu)?;
    check_non_negative_finite("c", c)?;
    check_positive_finite("n_eff", n_eff)?;
    check_positive_finite("target_gap", target_gap)?;
    if nu == 0.0 && c == 0.0 {
        return Err(Error::InvalidParameter {
            parameter: "nu/c".to_string(),
            message: "at least one of nu or c must be strictly positive".to_string(),
        });
    }

    let max_mi = if nu == 0.0 {
        (n_eff.ln() + target_gap.ln() - c.ln()).exp()
    } else if (1e-100..=1e100).contains(&nu)
        && (0.0..=1e100).contains(&c)
        && (1e-100..=1e100).contains(&n_eff)
        && (1e-100..=1e100).contains(&target_gap)
    {
        let s = (2.0 * nu).sqrt();
        let disc = (2.0 * nu + 4.0 * c * target_gap).sqrt();
        let u = (2.0 * target_gap) / (s + disc);
        n_eff * u * u
    } else {
        let ln_eps = target_gap.ln();
        let ln_u = if c == 0.0 {
            ln_eps - 0.5 * (LN_2 + nu.ln())
        } else {
            let ln_2nu = LN_2 + nu.ln();
            let ln_4ceps = 2.0 * LN_2 + c.ln() + ln_eps;
            let ln_disc = 0.5 * log_add_exp(ln_2nu, ln_4ceps);
            let ln_s = 0.5 * ln_2nu;
            LN_2 + ln_eps - log_add_exp(ln_s, ln_disc)
        };
        (n_eff.ln() + 2.0 * ln_u).exp()
    };

    if !max_mi.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "max_mutual_info_for_gap overflow".to_string(),
        });
    }
    Ok(max_mi)
}

/// Computes the asymptotic effective sample size $n_{\mathrm{eff}} = n \frac{1 - \rho}{1 + \rho}$
/// for a stationary AR(1) process with autoregressive coefficient (lag-1 autocorrelation)
/// $\rho \in (-1, 1)$.
pub fn effective_sample_size_ar1(n: usize, rho: f64) -> Result<f64> {
    if n == 0 {
        return Err(Error::InvalidDimension {
            message: "n must be >= 1".to_string(),
        });
    }
    if !rho.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "rho".to_string(),
        });
    }
    if rho <= -1.0 || rho >= 1.0 {
        return Err(Error::InvalidParameter {
            parameter: "rho".to_string(),
            message: "must lie strictly in (-1, 1)".to_string(),
        });
    }
    Ok((n as f64) * (1.0 - rho) / (1.0 + rho))
}

/// Exact 64-bit monotone integer binary search over `q in [0, u64::MAX]` for a monotone
/// non-decreasing gap predicate `is_feasible(q)`.
///
/// Guarantees `is_feasible(q_max) == true` and (whenever `q_max < u64::MAX`)
/// `is_feasible(q_max + 1) == false`, cleanly saturating to `u64::MAX` when all
/// representable 64-bit query counts are feasible (fixes M-05 and M-07).
fn max_feasible_queries(is_feasible: impl Fn(u64) -> bool) -> u64 {
    if is_feasible(u64::MAX) {
        return u64::MAX;
    }
    if !is_feasible(1) {
        return 0;
    }
    let mut lo: u64 = 1;
    let mut hi: u64 = u64::MAX; // invariant: is_feasible(lo) && !is_feasible(hi)
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if is_feasible(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Computes sequential adaptive query generalization bounds and maximum feasible query budgets
/// comparing worst-case chain-rule leakage against a per-round gated channel (with one silent
/// symbol plus $2^{b_q}$ triggered payload symbols) and non-adaptive logarithmic querying.
///
/// For logarithmic trigger-count-capped reusable-holdout scaling (`TC-WP-2026-01`, Prop. 3.5),
/// use [`sparse_holdout_bound`].
pub fn adaptive_query_budget(config: &AdaptiveBudgetConfig) -> Result<AdaptiveBudgetResult> {
    check_positive_finite("n_eff", config.n_eff)?;
    check_positive_finite("sigma", config.sigma)?;
    check_non_negative_finite("sub_gamma_c", config.sub_gamma_c)?;
    check_non_negative_finite("bits_per_query", config.bits_per_query)?;
    check_positive_finite("target_gap", config.target_gap)?;
    if config.n_queries == 0 {
        return Err(Error::InvalidParameter {
            parameter: "n_queries".to_string(),
            message: "must be >= 1".to_string(),
        });
    }
    if let Some(m) = config.hypothesis_space_size {
        if m == 0 {
            return Err(Error::InvalidParameter {
                parameter: "hypothesis_space_size".to_string(),
                message: "must be >= 1 when specified".to_string(),
            });
        }
    }
    if !config.threshold_trigger_prob.is_finite()
        || config.threshold_trigger_prob <= 0.0
        || config.threshold_trigger_prob > 1.0
    {
        return Err(Error::InvalidParameter {
            parameter: "threshold_trigger_prob".to_string(),
            message: "must lie in (0, 1]".to_string(),
        });
    }

    let t_f = config.n_queries as f64;
    let per_query_naive = bits_to_nats(config.bits_per_query);
    let h_trig = binary_entropy_nats(config.threshold_trigger_prob)?;
    let per_query_thresh = if config.threshold_trigger_prob == 1.0 {
        per_query_naive
    } else {
        let alphabet_cap = if config.bits_per_query > 700.0 {
            per_query_naive
        } else {
            (2.0f64.powf(config.bits_per_query) + 1.0).ln()
        };
        (h_trig + config.threshold_trigger_prob * per_query_naive).min(alphabet_cap)
    };

    let cap_m = config.hypothesis_space_size.map(|m| (m as f64).ln());

    let mi_worst = apply_cap(t_f * per_query_naive, cap_m);
    let mi_thresh = apply_cap(t_f * per_query_thresh, cap_m);
    let mi_non_adaptive = apply_cap(t_f.ln(), cap_m);

    let worst_case_gap =
        range_safe_sub_gamma_from_sigma(config.sigma, config.sub_gamma_c, mi_worst, config.n_eff)?;
    let thresholded_holdout_gap =
        range_safe_sub_gamma_from_sigma(config.sigma, config.sub_gamma_c, mi_thresh, config.n_eff)?;
    let non_adaptive_gap = range_safe_sub_gamma_from_sigma(
        config.sigma,
        config.sub_gamma_c,
        mi_non_adaptive,
        config.n_eff,
    )?;

    let ln_max_mi = log_max_mutual_info_from_sigma(
        config.sigma,
        config.sub_gamma_c,
        config.n_eff,
        config.target_gap,
    );
    let max_mi = ln_max_mi.exp();
    if !max_mi.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "max_mutual_info_nats exceeds finite f64 range".to_string(),
        });
    }

    // Forward/inverse boundary consistency (fixes M-05):
    // Evaluate the exact forward gap at ln(M) directly instead of comparing rounded inverses.
    let cardinality_cap_unbounded = match cap_m {
        Some(ln_m) => {
            let cap_gap = range_safe_sub_gamma_from_sigma(
                config.sigma,
                config.sub_gamma_c,
                ln_m,
                config.n_eff,
            )?;
            cap_gap <= config.target_gap
        }
        None => false,
    };

    let max_queries_worst_case = if cardinality_cap_unbounded || per_query_naive == 0.0 {
        None
    } else {
        let (pm, pe) = frexp_pos(per_query_naive);
        Some(max_feasible_queries(|q| {
            let (qm, qe) = dd_frexp_pos(dd_u64_to_dd(q));
            let mi_m = dd_mul_f64(qm, pm);
            range_safe_dd_gap_leq(
                config.sigma,
                config.sub_gamma_c,
                mi_m,
                qe + pe,
                config.n_eff,
                config.target_gap,
            )
        }))
    };

    let max_queries_thresholded = if cardinality_cap_unbounded || per_query_thresh == 0.0 {
        None
    } else {
        let (pm, pe) = frexp_pos(per_query_thresh);
        Some(max_feasible_queries(|q| {
            let (qm, qe) = dd_frexp_pos(dd_u64_to_dd(q));
            let mi_m = dd_mul_f64(qm, pm);
            range_safe_dd_gap_leq(
                config.sigma,
                config.sub_gamma_c,
                mi_m,
                qe + pe,
                config.n_eff,
                config.target_gap,
            )
        }))
    };

    let max_queries_non_adaptive = if cardinality_cap_unbounded {
        None
    } else {
        Some(max_feasible_queries(|q| {
            if q <= 1 {
                return true;
            }
            let ln_q = dd_ln_u64(q);
            let (mi_m, mi_e) = dd_frexp_pos(ln_q);
            range_safe_dd_gap_leq(
                config.sigma,
                config.sub_gamma_c,
                mi_m,
                mi_e,
                config.n_eff,
                config.target_gap,
            )
        }))
    };

    Ok(AdaptiveBudgetResult {
        mutual_info_worst_case_nats: mi_worst,
        mutual_info_thresholded_nats: mi_thresh,
        mutual_info_non_adaptive_nats: mi_non_adaptive,
        worst_case_gap,
        thresholded_holdout_gap,
        non_adaptive_gap,
        max_mutual_info_nats: max_mi,
        max_queries_worst_case,
        max_queries_thresholded,
        max_queries_non_adaptive,
        within_target_worst_case: worst_case_gap <= config.target_gap,
        within_target_thresholded: thresholded_holdout_gap <= config.target_gap,
        cardinality_cap_unbounded,
    })
}

/// Evaluates the sparse trigger-count-capped reusable-holdout transcript bound
/// (`TC-WP-2026-01`, Proposition 3.5) in $O(1)$ memory without heap allocation:
///
/// $$I_{\mathrm{sparse}} \le \log\!\left(\sum_{j=0}^{\min(B_0, T)} \binom{T}{j} Q^j\right) \le B_0 \log(Q T + 1).$$
///
/// When $B_0 \ge T$, uses the exact $O(1)$ Binomial Theorem identity $T \ln(1 + Q)$ directly.
/// When $0 < B_0 < T$, uses an $O(1)$-memory streaming log-sum-exp accumulator and requires
/// `max_triggers_b0 <= MAX_SPARSE_EXACT_TRIGGERS` (`1_000_000`).
pub fn sparse_holdout_bound(config: &SparseHoldoutConfig) -> Result<SparseHoldoutResult> {
    check_positive_finite("n_eff", config.n_eff)?;
    check_positive_finite("sigma", config.sigma)?;
    check_non_negative_finite("sub_gamma_c", config.sub_gamma_c)?;
    if config.n_queries == 0 {
        return Err(Error::InvalidParameter {
            parameter: "n_queries".to_string(),
            message: "must be >= 1".to_string(),
        });
    }
    if config.alphabet_size_q == 0 {
        return Err(Error::InvalidParameter {
            parameter: "alphabet_size_q".to_string(),
            message: "must be >= 1".to_string(),
        });
    }
    if let Some(m) = config.hypothesis_space_size {
        if m == 0 {
            return Err(Error::InvalidParameter {
                parameter: "hypothesis_space_size".to_string(),
                message: "must be >= 1 when specified".to_string(),
            });
        }
    }

    let t = config.n_queries;
    let b0 = config.max_triggers_b0;
    let q_f = config.alphabet_size_q as f64;

    let raw_exact_mi = if b0 == 0 {
        0.0
    } else if b0 >= t {
        // Exact O(1) Binomial Theorem identity: sum_{j=0}^T C(T, j) Q^j = (1 + Q)^T (fixes M-08 panic).
        (t as f64) * q_f.ln_1p()
    } else {
        if b0 > MAX_SPARSE_EXACT_TRIGGERS {
            return Err(Error::InvalidParameter {
                parameter: "max_triggers_b0".to_string(),
                message: format!(
                    "exact streaming summation for 0 < max_triggers_b0 < n_queries requires max_triggers_b0 <= {MAX_SPARSE_EXACT_TRIGGERS}, got {b0}"
                ),
            });
        }
        // O(1)-memory streaming log-sum-exp accumulation (zero heap allocations).
        let ln_q = q_f.ln();
        let mut max_lt = 0.0f64;
        let mut sum_exp = 1.0f64; // j = 0 term: log_term = 0.0
        let mut log_binom = 0.0f64;
        for j in 1..=b0 {
            log_binom += ((t - j + 1) as f64).ln() - (j as f64).ln();
            let lt = log_binom + (j as f64) * ln_q;
            if lt > max_lt {
                sum_exp = sum_exp * (max_lt - lt).exp() + 1.0;
                max_lt = lt;
            } else {
                sum_exp += (lt - max_lt).exp();
            }
        }
        max_lt + sum_exp.ln()
    };

    if !raw_exact_mi.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "sparse_holdout_bound exact_transcript_mi_nats overflow".to_string(),
        });
    }

    // Closed-form logarithmic upper envelope B_0 * ln(Q * T + 1), avoiding Q*T float overflow.
    let qt = q_f * (t as f64);
    let ln_qt1 = if qt.is_finite() {
        qt.ln_1p()
    } else {
        q_f.ln() + (t as f64).ln()
    };
    let raw_env_mi = if b0 == 0 { 0.0 } else { (b0 as f64) * ln_qt1 };
    if !raw_env_mi.is_finite() {
        return Err(Error::NonFiniteInput {
            context: "sparse_holdout_bound log_envelope_mi_nats overflow".to_string(),
        });
    }

    let cap_m = config.hypothesis_space_size.map(|m| (m as f64).ln());
    let exact_mi = apply_cap(raw_exact_mi, cap_m);
    let env_mi = apply_cap(raw_env_mi, cap_m);

    let sparse_gap =
        range_safe_sub_gamma_from_sigma(config.sigma, config.sub_gamma_c, exact_mi, config.n_eff)?;
    let log_envelope_gap =
        range_safe_sub_gamma_from_sigma(config.sigma, config.sub_gamma_c, env_mi, config.n_eff)?;

    Ok(SparseHoldoutResult {
        exact_transcript_mi_nats: exact_mi,
        log_envelope_mi_nats: env_mi,
        sparse_gap,
        log_envelope_gap,
    })
}

fn apply_cap(value: f64, cap: Option<f64>) -> f64 {
    match cap {
        Some(c) => value.min(c),
        None => value,
    }
}

fn check_non_negative_finite(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::NonFiniteInput {
            context: name.to_string(),
        });
    }
    if value < 0.0 {
        return Err(Error::InvalidParameter {
            parameter: name.to_string(),
            message: "must be >= 0".to_string(),
        });
    }
    Ok(())
}

fn check_positive_finite(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::NonFiniteInput {
            context: name.to_string(),
        });
    }
    if value <= 0.0 {
        return Err(Error::InvalidParameter {
            parameter: name.to_string(),
            message: "must be > 0".to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sub_gaussian_and_sub_gamma_range_safe_identities() {
        let sg = sub_gaussian_bound(2.0, 3.5, 500.0).unwrap();
        let expected = 2.0 * (2.0 * 3.5 / 500.0_f64).sqrt();
        assert!((sg.bound - expected).abs() < 1e-15);

        // M-07 extreme-range fixtures
        let tiny = sub_gaussian_bound(1e-200, 1.0, 1.0).unwrap();
        assert!((tiny.bound - 1e-200 * 2.0_f64.sqrt()).abs() < 1e-214);

        let extreme_sg = sub_gaussian_bound(1e200, 1e-200, 1e200).unwrap();
        assert!((extreme_sg.bound - 2.0_f64.sqrt()).abs() < 1e-12);

        let extreme_gam = sub_gamma_bound(1e300, 1.0, 1e-200, 1e200).unwrap();
        let exp_gam = 2.0_f64.sqrt() * 1e-50;
        assert!((extreme_gam.bound - exp_gam).abs() / exp_gam < 1e-12);
        assert!(extreme_gam.optimal_lambda.is_some());

        // m-02: nu = 0, c > 0, I > 0 => optimal_lambda is unattained (None).
        let boundary = sub_gamma_bound(0.0, 1.5, 3.0, 100.0).unwrap();
        assert!((boundary.bound - 1.5 * 3.0 / 100.0).abs() < 1e-15);
        assert_eq!(boundary.optimal_lambda, None);

        let gamma = sub_gamma_bound(4.0, 1.25, 3.5, 500.0).unwrap();
        let expected_g = expected + 1.25 * 3.5 / 500.0;
        assert!((gamma.bound - expected_g).abs() < 1e-15);
    }

    #[test]
    fn inverse_max_mutual_info_round_trip() {
        for &c in &[0.0, 1e-8, 0.5, 3.0] {
            let eps = 0.15;
            let n_eff = 750.0;
            let nu = 1.5;
            let i_max = max_mutual_info_for_gap(nu, c, n_eff, eps).unwrap();
            let b = sub_gamma_bound(nu, c, i_max, n_eff).unwrap();
            assert!((b.bound - eps).abs() < 1e-13);
        }
    }

    #[test]
    fn adaptive_budget_m05_boundary_and_m08_sparse_holdout() {
        // M-05 exact boundary counterexample: n_eff=10, sigma=1, M=3, target_gap=0.4687456215620813.
        let bnd = adaptive_query_budget(&AdaptiveBudgetConfig {
            n_eff: 10.0,
            sigma: 1.0,
            sub_gamma_c: 0.0,
            n_queries: 100,
            bits_per_query: 8.0,
            hypothesis_space_size: Some(3),
            target_gap: 0.4687456215620813,
            threshold_trigger_prob: 0.05,
        })
        .unwrap();
        assert!(bnd.within_target_worst_case);
        assert!(bnd.cardinality_cap_unbounded);
        assert_eq!(bnd.max_queries_worst_case, None);
        assert_eq!(bnd.max_queries_thresholded, None);
        assert_eq!(bnd.max_queries_non_adaptive, None);

        // M-07: sparse holdout at sigma = 1e-200 must not underflow to 0.
        let sp_tiny = sparse_holdout_bound(&SparseHoldoutConfig {
            n_eff: 1000.0,
            sigma: 1e-200,
            sub_gamma_c: 0.0,
            n_queries: 1000,
            max_triggers_b0: 2,
            alphabet_size_q: 2,
            hypothesis_space_size: None,
        })
        .unwrap();
        assert!((sp_tiny.sparse_gap - 1.7034470e-201).abs() / 1.7034470e-201 < 1e-6);

        // M-08: B0 == T == 2^62 succeeds in O(1) with zero panic via Binomial Theorem!
        let huge = 4_611_686_018_427_387_904usize;
        let sp_huge = sparse_holdout_bound(&SparseHoldoutConfig {
            n_eff: 100.0,
            sigma: 1.0,
            sub_gamma_c: 0.0,
            n_queries: huge,
            max_triggers_b0: huge,
            alphabet_size_q: 2,
            hypothesis_space_size: None,
        })
        .unwrap();
        assert!((sp_huge.exact_transcript_mi_nats - (huge as f64) * 3.0_f64.ln()).abs() / sp_huge.exact_transcript_mi_nats < 1e-12);
    }
}
