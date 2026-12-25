//! # `stationary-stepdown`
//!
//! Zero-dependency, zero-`unsafe` Rust library for multiple hypothesis testing and
//! information-theoretic adaptive generalization bounds on dependent time series.
//!
//! ## Modules
//! - [`prng`]: Deterministic `SplitMix64` + `Xoshiro256StarStar` PRNG.
//! - [`bootstrap`]: Politis-Romano Stationary Bootstrap (1994), Circular Block Bootstrap (1992),
//!   and Politis-White (2004, footnote 3) / Patton-Politis-White (2009) automatic block-length selection.
//! - [`stepdown`]: Scale-normalized Newey-West / Bartlett HAC Studentized statistics, Romano-Wolf
//!   (2005, 2016) Stepdown FWER, Lehmann-Romano (2005) / Romano-Wolf (2007) $k$-FWER StepM, and FDP-StepM.
//! - [`adaptive`]: Generic sub-Gaussian and sub-Gamma mutual-information generalization bounds,
//!   sequential adaptive query budgets, and sparse trigger-count-capped reusable-holdout bounds.
//! - [`json`]: Self-contained RFC-8259 JSON parser and serializer powering the CLI binary.

#![forbid(unsafe_code)]

pub mod adaptive;
pub mod bootstrap;
pub mod error;
pub mod json;
pub mod prng;
pub mod stepdown;

pub use adaptive::{
    adaptive_query_budget, binary_entropy_nats, bits_to_nats, effective_sample_size_ar1,
    max_mutual_info_for_gap, sparse_holdout_bound, sub_gamma_bound, sub_gaussian_bound,
    AdaptiveBudgetConfig, AdaptiveBudgetResult, GeneralizationBound, SparseHoldoutConfig,
    SparseHoldoutResult,
};
pub use bootstrap::{
    circular_block_bootstrap_indices, optimal_block_length, optimal_block_length_columns,
    stationary_bootstrap_indices, BlockLengthEstimate, BootstrapMethod, MatrixBlockLengthEstimate,
};
pub use error::{Error, Result};
pub use prng::{SplitMix64, Xoshiro256StarStar};
pub use stepdown::{
    default_hac_lags, fdp_stepdown, k_fwer_stepdown, newey_west_hac, romano_wolf_stepdown,
    Alternative, FdpResult, FdpStepSummary, HacResult, KFwerResult, KStepMode, Matrix,
    StepdownConfig, StepdownResult,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic standard-normal helper using Box-Muller with lower uniform truncation
    /// `u1 >= 1e-12` (synthetic test-data generator, not an exact unbounded Gaussian sampler).
    fn next_normal(prng: &mut Xoshiro256StarStar) -> f64 {
        let u1 = prng.next_f64().max(1e-12);
        let u2 = prng.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Generates an $n \times m$ AR(1) matrix with persistence `rho` and cross-sectional means `mus`.
    fn simulate_ar1_matrix(n: usize, mus: &[f64], rho: f64, seed: u64) -> Matrix {
        let mut prng = Xoshiro256StarStar::from_seed(seed);
        let m = mus.len();
        let scale = (1.0 - rho * rho).sqrt();
        let mut cols = Vec::with_capacity(m);
        for &mu in mus {
            let mut col = Vec::with_capacity(n);
            let mut x = next_normal(&mut prng);
            col.push(mu + x);
            for _ in 1..n {
                x = rho * x + scale * next_normal(&mut prng);
                col.push(mu + x);
            }
            cols.push(col);
        }
        Matrix::from_columns(cols).unwrap()
    }

    #[test]
    fn stepdown_invariants_monotonicity_bounds_and_dominance() {
        let mus = [0.25, 0.15, 0.0, 0.0, 0.0, -0.05, 0.30, 0.0];
        let mat = simulate_ar1_matrix(300, &mus, 0.4, 202601);
        let cfg = StepdownConfig {
            alternative: Alternative::Greater,
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 8.0 }),
            hac_lags: Some(5),
            n_bootstrap: 500,
            seed: 777,
            alpha: 0.05,
            ..Default::default()
        };
        let res = romano_wolf_stepdown(&mat, &cfg).unwrap();
        let min_p = 1.0 / (cfg.n_bootstrap as f64 + 1.0);

        for j in 0..mus.len() {
            let p_raw = res.raw_p_values[j];
            let p_adj = res.adjusted_p_values[j];
            let p_ss = res.single_step_p_values[j];
            assert!(p_raw >= min_p - 1e-15 && p_raw <= 1.0 + 1e-15);
            assert!(p_adj >= min_p - 1e-15 && p_adj <= 1.0 + 1e-15);
            assert!(p_adj + 1e-15 >= p_raw);
            assert!(p_adj <= p_ss + 1e-15);
            assert_eq!(res.rejected[j], p_adj <= cfg.alpha);
        }

        // Non-decreasing adjusted p-values along sorted test statistic order.
        for pair in res.order.windows(2) {
            let a = pair[0];
            let b = pair[1];
            assert!(res.test_stats[a] >= res.test_stats[b]);
            assert!(res.adjusted_p_values[a] <= res.adjusted_p_values[b] + 1e-15);
        }
    }

    #[test]
    fn determinism_across_identical_seeds() {
        let mus = [0.1, 0.0, 0.0, -0.1, 0.2];
        let mat = simulate_ar1_matrix(200, &mus, 0.5, 111);
        let cfg = StepdownConfig {
            alternative: Alternative::TwoSided,
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 6.0 }),
            n_bootstrap: 250,
            seed: 987654321,
            ..Default::default()
        };
        let r1 = romano_wolf_stepdown(&mat, &cfg).unwrap();
        let r2 = romano_wolf_stepdown(&mat, &cfg).unwrap();
        assert_eq!(r1, r2);
    }

    #[test]
    fn empirical_ar1_null_fwer_regression() {
        // Empirical regression check under AR(1) global null (not a proof of finite-sample
        // exactness; asymptotic FWER validity holds as n -> infinity under mixing conditions).
        let n_trials = 80usize;
        let alpha = 0.05;
        let mus = [0.0; 10];
        let mut false_alarm_trials = 0usize;

        for trial in 0..n_trials {
            let mat = simulate_ar1_matrix(250, &mus, 0.5, 50_000 + trial as u64);
            let cfg = StepdownConfig {
                alternative: Alternative::Greater,
                bootstrap_method: Some(BootstrapMethod::Stationary {
                    avg_block_len: 10.0,
                }),
                hac_lags: Some(6),
                n_bootstrap: 199,
                seed: 90_000 + trial as u64,
                alpha,
                ..Default::default()
            };
            let res = romano_wolf_stepdown(&mat, &cfg).unwrap();
            if res.rejected.iter().any(|&r| r) {
                false_alarm_trials += 1;
            }
        }

        let emp_fwer = (false_alarm_trials as f64) / (n_trials as f64);
        assert!(
            emp_fwer <= 0.125,
            "empirical FWER under AR(1) global null exceeded regression bound: {emp_fwer:.3} ({false_alarm_trials}/{n_trials})"
        );
    }

    #[test]
    fn k_fwer_and_fdp_monotone_in_k() {
        let mus = [0.35, 0.30, 0.25, 0.20, 0.0, 0.0, 0.0, 0.0];
        let mat = simulate_ar1_matrix(250, &mus, 0.3, 4242);
        let cfg = StepdownConfig {
            alternative: Alternative::Greater,
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 6.0 }),
            hac_lags: Some(4),
            n_bootstrap: 300,
            seed: 555,
            alpha: 0.05,
            ..Default::default()
        };

        let rw = romano_wolf_stepdown(&mat, &cfg).unwrap();
        let k1 = k_fwer_stepdown(&mat, &cfg, 1).unwrap();
        let k2 = k_fwer_stepdown(&mat, &cfg, 2).unwrap();
        let k3 = k_fwer_stepdown(&mat, &cfg, 3).unwrap();

        for j in 0..mus.len() {
            assert!((rw.adjusted_p_values[j] - k1.adjusted_k_p_values[j]).abs() < 1e-15);
            assert_eq!(rw.rejected[j], k1.rejected[j]);
            assert!(k2.adjusted_k_p_values[j] <= k1.adjusted_k_p_values[j] + 1e-15);
            assert!(k3.adjusted_k_p_values[j] <= k2.adjusted_k_p_values[j] + 1e-15);
        }
        assert!(k1.n_rejected <= k2.n_rejected);
        assert!(k2.n_rejected <= k3.n_rejected);

        let fdp = fdp_stepdown(&mat, &cfg, 0.25).unwrap();
        assert!(fdp.n_rejected >= k1.n_rejected);
        for w in fdp.k_trajectory.windows(2) {
            assert!(w[1].n_rejected >= w[0].n_rejected);
        }
    }

    #[test]
    fn f01_constant_decimal_columns_never_false_reject() {
        // Regression for F-01: non-binary-exact decimal constants 100.1 and 0.1.
        for &(n, val) in &[(100usize, 100.1f64), (1000usize, 0.1f64)] {
            let mat = Matrix::from_columns(vec![vec![val; n]]).unwrap();
            for alt in [Alternative::Greater, Alternative::TwoSided] {
                let cfg = StepdownConfig {
                    null_means: Some(vec![val]),
                    alternative: alt,
                    bootstrap_method: None, // also exercises PPW on constant column
                    n_bootstrap: 200,
                    seed: 42,
                    alpha: 0.05,
                    ..Default::default()
                };
                let res = romano_wolf_stepdown(&mat, &cfg).unwrap();
                assert_eq!(res.t_stats[0], 0.0);
                assert_eq!(res.adjusted_p_values[0], 1.0);
                assert!(!res.rejected[0]);
                assert_eq!(res.block_length_used, 1.0);
            }
        }
    }

    #[test]
    fn f02_fdp_cross_k_nesting_when_subset_cap_triggers() {
        // Regression for F-02: m = 35, n = 64, gamma = 0.08 where binom(33, 2) = 528 > 500.
        let mut prng = Xoshiro256StarStar::from_seed(1234);
        let n = 64usize;
        let m = 35usize;
        let mut cols = Vec::with_capacity(m);
        for j in 0..m {
            let mut col: Vec<f64> = (0..n).map(|_| next_normal(&mut prng)).collect();
            let mean = col.iter().sum::<f64>() / (n as f64);
            for v in col.iter_mut() {
                *v -= mean;
            }
            if j < 33 {
                for v in col.iter_mut() {
                    *v += 2.0;
                }
            } else if j == 33 {
                let sd = (col.iter().map(|v| v * v).sum::<f64>() / (n as f64)).sqrt();
                for v in col.iter_mut() {
                    *v += 1.3 * sd / 8.0;
                }
            } else {
                for v in col.iter_mut() {
                    *v -= 3.0;
                }
            }
            cols.push(col);
        }
        let mat = Matrix::from_columns(cols).unwrap();

        for &cap in &[500usize, 1000] {
            let cfg = StepdownConfig {
                alternative: Alternative::Greater,
                bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 1.0 }),
                hac_lags: Some(0),
                n_bootstrap: 199,
                seed: 42,
                alpha: 0.05,
                max_k_subsets: cap,
                k_step_mode: KStepMode::Auto,
                ..Default::default()
            };
            let fdp = fdp_stepdown(&mat, &cfg, 0.08).unwrap();
            assert!(!fdp.k_trajectory.is_empty());
            for w in fdp.k_trajectory.windows(2) {
                assert!(
                    w[1].n_rejected >= w[0].n_rejected,
                    "FDP nesting violated at cap={cap}: {:?}",
                    fdp.k_trajectory
                );
            }
        }
    }

    #[test]
    fn m01_exact_three_observation_tie_and_m07_scale_invariance() {
        // M-01 exact rational tie regression: [[1],[2],[3]], null=[1], b=2, B=39, seed=42 => p = 3/40 = 0.075.
        let mat = Matrix::from_columns(vec![vec![1.0, 2.0, 3.0]]).unwrap();
        let cfg = StepdownConfig {
            null_means: Some(vec![1.0]),
            alternative: Alternative::Greater,
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 2.0 }),
            n_bootstrap: 39,
            seed: 42,
            alpha: 0.05,
            ..Default::default()
        };
        let res = romano_wolf_stepdown(&mat, &cfg).unwrap();
        assert!((res.adjusted_p_values[0] - 0.075).abs() < 1e-15);
        assert!(!res.rejected[0]);

        // M-01 four-observation cancellation regression: [0.1, -0.1, 5e-10, 0.0] => p = 0.10, reject = false.
        let mat4 = Matrix::from_columns(vec![vec![0.1, -0.1, 5e-10, 0.0]]).unwrap();
        let cfg4 = StepdownConfig {
            null_means: Some(vec![-0.081649657]),
            alternative: Alternative::Greater,
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 1.0 }),
            hac_lags: Some(0),
            n_bootstrap: 19,
            seed: 1,
            alpha: 0.05,
            ..Default::default()
        };
        let r4 = romano_wolf_stepdown(&mat4, &cfg4).unwrap();
        assert!((r4.adjusted_p_values[0] - 0.10).abs() < 1e-15);
        assert!(!r4.rejected[0]);

        // M-01 Counterexample A (translated 4-obs): [10.1, 9.9, 10.0000000005, 10.0], null=9.918350343 => p = 0.10, reject = false.
        let mat4t = Matrix::from_columns(vec![vec![10.1, 9.9, 10.0000000005, 10.0]]).unwrap();
        let cfg4t = StepdownConfig {
            null_means: Some(vec![9.918350343]),
            alternative: Alternative::Greater,
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 1.0 }),
            hac_lags: Some(0),
            n_bootstrap: 19,
            seed: 1,
            alpha: 0.05,
            ..Default::default()
        };
        let r4t = romano_wolf_stepdown(&mat4t, &cfg4t).unwrap();
        assert!((r4t.adjusted_p_values[0] - 0.10).abs() < 1e-15);
        assert!(!r4t.rejected[0]);
        let k4t = k_fwer_stepdown(&mat4t, &cfg4t, 1).unwrap();
        assert!((k4t.adjusted_k_p_values[0] - 0.10).abs() < 1e-15 && !k4t.rejected[0]);
        let f4t = fdp_stepdown(&mat4t, &cfg4t, 0.25).unwrap();
        assert_eq!(f4t.n_rejected, 0);

        // M-01 Counterexample B (8-obs HAC parity): 0..8, null=1.4506098468060304 => p = 0.05, reject = true.
        let mat8 = Matrix::from_columns(vec![vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]).unwrap();
        let cfg8 = StepdownConfig {
            null_means: Some(vec![1.4506098468060304]),
            alternative: Alternative::Greater,
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 1.0 }),
            hac_lags: Some(0),
            n_bootstrap: 19,
            seed: 1,
            alpha: 0.05,
            ..Default::default()
        };
        let r8 = romano_wolf_stepdown(&mat8, &cfg8).unwrap();
        assert!((r8.adjusted_p_values[0] - 0.05).abs() < 1e-15);
        assert!(r8.rejected[0]);
        let k8 = k_fwer_stepdown(&mat8, &cfg8, 1).unwrap();
        assert!((k8.adjusted_k_p_values[0] - 0.05).abs() < 1e-15 && k8.rejected[0]);
        let f8 = fdp_stepdown(&mat8, &cfg8, 0.25).unwrap();
        assert_eq!(f8.n_rejected, 1);

        // M-05 exact 64-bit monotone binary search at floor(e^40) = 235385266837019985.
        let bud_e40 = adaptive_query_budget(&AdaptiveBudgetConfig {
            n_eff: 80.0,
            sigma: 1.0,
            sub_gamma_c: 0.0,
            n_queries: 235_385_266_837_014_981,
            bits_per_query: 8.0,
            hypothesis_space_size: Some(1_000_000_000_000_000_000),
            target_gap: 1.0,
            threshold_trigger_prob: 0.05,
        })
        .unwrap();
        assert_eq!(bud_e40.max_queries_non_adaptive, Some(235_385_266_837_019_985));

        // M-07 overflow-safe u64::MAX saturation & log1p(-q) binary entropy at q = 1e-17.
        let bud_sat = adaptive_query_budget(&AdaptiveBudgetConfig {
            n_eff: 1.0,
            sigma: 1.0,
            sub_gamma_c: 0.0,
            n_queries: 100,
            bits_per_query: 1.0,
            hypothesis_space_size: None,
            target_gap: 1.7e154,
            threshold_trigger_prob: 0.05,
        })
        .unwrap();
        assert_eq!(bud_sat.max_queries_worst_case, Some(u64::MAX));
        assert_eq!(bud_sat.max_queries_thresholded, Some(u64::MAX));
        assert_eq!(bud_sat.max_queries_non_adaptive, Some(u64::MAX));

        let bud_tiny_q = adaptive_query_budget(&AdaptiveBudgetConfig {
            n_eff: 1.0,
            sigma: 1.0,
            sub_gamma_c: 0.0,
            n_queries: 10,
            bits_per_query: 1.0,
            hypothesis_space_size: None,
            target_gap: 9e-8,
            threshold_trigger_prob: 1e-17,
        })
        .unwrap();
        assert!((bud_tiny_q.mutual_info_thresholded_nats - 4.083_709_376_145_872e-15).abs() < 1e-28);
        assert!((bud_tiny_q.thresholded_holdout_gap - 9.037_377_248_013_798e-8).abs() < 1e-20);
        assert!(!bud_tiny_q.within_target_thresholded);

        // M-09 extreme-scale PPW alignment (1e-310 succeeds; 1e308 overflows spectral constants).
        let ppw_tiny = optimal_block_length(&[1e-310, 2e-310, 3e-310, 4e-310]).unwrap();
        assert!(ppw_tiny.stationary >= 1.0 && ppw_tiny.stationary.is_finite());
        assert!(matches!(
            optimal_block_length(&[1e308, -1e308, 1e308, -1e308]),
            Err(Error::NonFiniteInput { .. })
        ));

        // FATAL-1 exact rational FDP stopping boundary regression: gamma = 0.3333333333333333 < 1/3.
        let fdp_mat = Matrix::from_rows(&[vec![3.0, 3.0, 0.0], vec![2.0, 2.0, 1.0]]).unwrap();
        let fdp_cfg = StepdownConfig {
            alternative: Alternative::Greater,
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 1.0 }),
            hac_lags: Some(0),
            n_bootstrap: 99,
            seed: 42,
            alpha: 0.05,
            ..Default::default()
        };
        let fdp_res = fdp_stepdown(&fdp_mat, &fdp_cfg, 0.3333333333333333).unwrap();
        assert_eq!(fdp_res.final_k, 1);
        assert_eq!(fdp_res.n_rejected, 2);
        assert_eq!(fdp_res.rejected, vec![true, true, false]);

        // Verify exact rational boundary helper around 1/3, 1/2, and 0.1.
        assert!(stepdown::fdp_should_stop_exact(2, 0.3333333333333333, 1));
        assert!(!stepdown::fdp_should_stop_exact(2, 0.33333333333333337, 1));
        assert!(!stepdown::fdp_should_stop_exact(1, 0.5, 1));
        assert!(stepdown::fdp_should_stop_exact(1, f64::from_bits(0.5_f64.to_bits() - 1), 1));
        assert!(!stepdown::fdp_should_stop_exact(9, 0.1, 1));
        assert!(stepdown::fdp_should_stop_exact(9, f64::from_bits(0.1_f64.to_bits() - 1), 1));

        // M-07 scale invariance: a = 1.0 vs a = 2.2e-15 must produce identical p-values.
        let base = vec![0.0, 0.0, 1.0, 1.0];
        let a = 2.2e-15f64;
        let scaled: Vec<f64> = base.iter().map(|&v| v * a).collect();
        let cfg_base = StepdownConfig {
            null_means: Some(vec![0.15]),
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 1.0 }),
            hac_lags: Some(1),
            n_bootstrap: 999,
            seed: 42,
            ..Default::default()
        };
        let cfg_scaled = StepdownConfig {
            null_means: Some(vec![0.15 * a]),
            ..cfg_base.clone()
        };
        let r_base = romano_wolf_stepdown(&Matrix::from_columns(vec![base]).unwrap(), &cfg_base).unwrap();
        let r_scaled = romano_wolf_stepdown(&Matrix::from_columns(vec![scaled]).unwrap(), &cfg_scaled).unwrap();
        assert!((r_base.t_stats[0] - r_scaled.t_stats[0]).abs() < 1e-12);
        assert_eq!(r_base.adjusted_p_values[0], r_scaled.adjusted_p_values[0]);

        // M-07 large-scale overflow resistance: [0, 1, 2, 3] * 1e155 produces finite t and p.
        let big = Matrix::from_columns(vec![vec![0.0, 1e155, 2e155, 3e155]]).unwrap();
        let r_big = romano_wolf_stepdown(
            &big,
            &StepdownConfig {
                bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 1.0 }),
                hac_lags: Some(0),
                n_bootstrap: 99,
                seed: 7,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(r_big.t_stats[0].is_finite());
        assert!(r_big.adjusted_p_values[0].is_finite());
    }

    #[test]
    fn edge_cases_m1_zero_var_nan_inf_large_block_and_k_gt_m() {
        let mat1 = simulate_ar1_matrix(120, &[0.2], 0.3, 12);
        let cfg = StepdownConfig {
            bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 5.0 }),
            n_bootstrap: 150,
            seed: 7,
            ..Default::default()
        };
        let r1 = romano_wolf_stepdown(&mat1, &cfg).unwrap();
        assert_eq!(r1.n_hypotheses, 1);
        assert!((r1.adjusted_p_values[0] - r1.raw_p_values[0]).abs() < 1e-15);

        // Zero variance equal to null (all zeros) => finite t=0, p=1.0.
        let mat_zv_null = Matrix::from_columns(vec![
            vec![0.0; 40],
            simulate_ar1_matrix(40, &[0.0], 0.2, 99).column(0).to_vec(),
        ])
        .unwrap();
        let r_zv = romano_wolf_stepdown(&mat_zv_null, &cfg).unwrap();
        assert_eq!(r_zv.t_stats[0], 0.0);
        assert!((r_zv.raw_p_values[0] - 1.0).abs() < 1e-15);
        assert!((r_zv.adjusted_p_values[0] - 1.0).abs() < 1e-15);

        // Zero variance with non-zero null deviation => clean ZeroVariance error.
        let mat_zv_nonnull = Matrix::from_columns(vec![vec![3.0; 40]]).unwrap();
        assert!(matches!(
            romano_wolf_stepdown(&mat_zv_nonnull, &cfg),
            Err(Error::ZeroVariance { hypothesis: 0 })
        ));

        // NaN and Inf inputs => clean NonFiniteInput errors.
        assert!(matches!(
            Matrix::from_columns(vec![vec![1.0, f64::NAN, 2.0]]),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(matches!(
            Matrix::from_columns(vec![vec![1.0, f64::INFINITY, 2.0]]),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(matches!(
            sub_gaussian_bound(f64::NAN, 1.0, 100.0),
            Err(Error::NonFiniteInput { .. })
        ));
        assert!(matches!(
            sub_gamma_bound(1.0, f64::INFINITY, 1.0, 100.0),
            Err(Error::NonFiniteInput { .. })
        ));

        // Stationary bootstrap with b >= n still runs cleanly, while Circular inference with b >= n
        // is rejected cleanly (F-03).
        let cfg_big_sb = StepdownConfig {
            bootstrap_method: Some(BootstrapMethod::Stationary {
                avg_block_len: 500.0,
            }),
            n_bootstrap: 100,
            seed: 5,
            ..Default::default()
        };
        let r_big_sb = romano_wolf_stepdown(&mat1, &cfg_big_sb).unwrap();
        assert!(r_big_sb.adjusted_p_values[0].is_finite());

        let cfg_big_cb = StepdownConfig {
            bootstrap_method: Some(BootstrapMethod::Circular { block_len: 120 }),
            n_bootstrap: 100,
            seed: 5,
            ..Default::default()
        };
        assert!(matches!(
            romano_wolf_stepdown(&mat1, &cfg_big_cb),
            Err(Error::InvalidParameter { .. })
        ));

        // k > m and k == 0 rejected with clean InvalidParameter errors.
        assert!(matches!(
            k_fwer_stepdown(&mat1, &cfg, 2),
            Err(Error::InvalidParameter { .. })
        ));
        assert!(matches!(
            k_fwer_stepdown(&mat1, &cfg, 0),
            Err(Error::InvalidParameter { .. })
        ));
    }

    #[test]
    fn prng_and_bootstrap_golden_vectors_match_specification() {
        let mut sm0 = SplitMix64::new(0);
        let sm0_vals = [sm0.next_u64(), sm0.next_u64(), sm0.next_u64(), sm0.next_u64()];
        assert_eq!(
            sm0_vals,
            [
                0xe220_a839_7b1d_cdaf,
                0x6e78_9e6a_a1b9_65f4,
                0x06c4_5d18_8009_454f,
                0xf88b_b8a8_724c_81ec,
            ]
        );
        let mut xo0 = Xoshiro256StarStar::from_seed(0);
        assert_eq!(xo0.state(), sm0_vals);
        assert_eq!(
            [xo0.next_u64(), xo0.next_u64(), xo0.next_u64(), xo0.next_u64()],
            [
                0x99ec_5f36_cb75_f2b4,
                0xbf6e_1f78_4956_452a,
                0x1a5f_849d_4933_e6e0,
                0x6aa5_94f1_262d_2d2c,
            ]
        );
        let mut xo0_f = Xoshiro256StarStar::from_seed(0);
        let f0 = [
            xo0_f.next_f64(),
            xo0_f.next_f64(),
            xo0_f.next_f64(),
            xo0_f.next_f64(),
        ];
        let f0_exp: [f64; 4] = [
            0.6012629994179048,
            0.7477740925472398,
            0.10301998939503632,
            0.4165890778296456,
        ];
        for (got, exp) in f0.iter().zip(f0_exp.iter()) {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        let mut xo0_i = Xoshiro256StarStar::from_seed(0);
        let idx0: Vec<usize> = (0..8).map(|_| xo0_i.gen_index(10)).collect();
        assert_eq!(idx0, vec![0, 2, 8, 2, 7, 8, 4, 3]);
        assert_eq!(
            stationary_bootstrap_indices(10, 4.0, &mut Xoshiro256StarStar::from_seed(0)).unwrap(),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 3]
        );
        assert_eq!(
            circular_block_bootstrap_indices(10, 4, &mut Xoshiro256StarStar::from_seed(0)).unwrap(),
            vec![0, 1, 2, 3, 2, 3, 4, 5, 8, 9]
        );

        let mut sm42 = SplitMix64::new(42);
        let sm42_vals = [
            sm42.next_u64(),
            sm42.next_u64(),
            sm42.next_u64(),
            sm42.next_u64(),
        ];
        assert_eq!(
            sm42_vals,
            [
                0xbdd7_3226_2feb_6e95,
                0x28ef_e333_b266_f103,
                0x4752_6757_130f_9f52,
                0x581c_e1ff_0e4a_e394,
            ]
        );
        let mut xo42 = Xoshiro256StarStar::from_seed(42);
        assert_eq!(xo42.state(), sm42_vals);
        assert_eq!(
            [
                xo42.next_u64(),
                xo42.next_u64(),
                xo42.next_u64(),
                xo42.next_u64()
            ],
            [
                0x1578_0b2e_0c2e_c716,
                0x6104_d986_6d11_3a7e,
                0xae17_5332_39e4_99a1,
                0xecb8_ad47_03b3_60a1,
            ]
        );
        let mut xo42_f = Xoshiro256StarStar::from_seed(42);
        let f42 = [
            xo42_f.next_f64(),
            xo42_f.next_f64(),
            xo42_f.next_f64(),
            xo42_f.next_f64(),
        ];
        let f42_exp: [f64; 4] = [
            0.08386297105988216,
            0.3789802506626686,
            0.6800434110281394,
            0.9246929453253876,
        ];
        for (got, exp) in f42.iter().zip(f42_exp.iter()) {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        let mut xo42_i = Xoshiro256StarStar::from_seed(42);
        let idx42: Vec<usize> = (0..8).map(|_| xo42_i.gen_index(10)).collect();
        assert_eq!(idx42, vec![2, 2, 9, 3, 6, 4, 4, 7]);
        assert_eq!(
            stationary_bootstrap_indices(10, 4.0, &mut Xoshiro256StarStar::from_seed(42)).unwrap(),
            vec![2, 3, 4, 5, 6, 7, 8, 9, 0, 1]
        );
        assert_eq!(
            circular_block_bootstrap_indices(10, 4, &mut Xoshiro256StarStar::from_seed(42))
                .unwrap(),
            vec![2, 3, 4, 5, 2, 3, 4, 5, 9, 0]
        );
    }

    #[test]
    fn circular_centering_unbiasedness_and_uniform_index_coverage() {
        let n = 24usize;
        let b_len = 6.0f64;
        let mut x = vec![0.0f64; n];
        for (i, v) in x.iter_mut().enumerate() {
            if i < 4 || i >= n - 4 {
                *v = 5.0 + (i as f64) * 0.1;
            } else {
                *v = -2.0;
            }
        }
        let sample_mean = x.iter().sum::<f64>() / (n as f64);

        let n_draws = 40_000usize;
        let mut prng = Xoshiro256StarStar::from_seed(20261224);
        let mut visit_counts = vec![0usize; n];
        let mut sum_means = 0.0f64;
        let mut sum_sq_means = 0.0f64;
        for _ in 0..n_draws {
            let idx = stationary_bootstrap_indices(n, b_len, &mut prng).unwrap();
            let mut s = 0.0;
            for &i in &idx {
                visit_counts[i] += 1;
                s += x[i];
            }
            let m = s / (n as f64);
            sum_means += m;
            sum_sq_means += m * m;
        }
        let mc_mean = sum_means / (n_draws as f64);
        let mc_var = (sum_sq_means / (n_draws as f64)) - mc_mean * mc_mean;
        let mc_se = (mc_var / (n_draws as f64)).sqrt();
        assert!((mc_mean - sample_mean).abs() <= 4.0 * mc_se);

        let expected_visits = n_draws as f64;
        for (i, &cnt) in visit_counts.iter().enumerate() {
            let rel_err = ((cnt as f64) - expected_visits).abs() / expected_visits;
            assert!(
                rel_err < 0.03,
                "Non-uniform marginal index frequency at i={i}: cnt={cnt}, expected={expected_visits}"
            );
        }

        let mut cbb_exact_sum = 0.0f64;
        let block_len = 6usize;
        for start in 0..n {
            let mut s = 0.0;
            for off in 0..block_len {
                s += x[(start + off) % n];
            }
            cbb_exact_sum += s / (block_len as f64);
        }
        let cbb_exact_mean = cbb_exact_sum / (n as f64);
        assert!((cbb_exact_mean - sample_mean).abs() < 1e-13);
    }

    #[test]
    fn stepdown_discrete_pvalue_lattice_and_two_sided_null_regression() {
        // Verifies algebraic 1/(B+1) p-value lattice & non-decreasing adjusted p-values,
        // plus an empirical two-sided AR(1) null regression check.
        let mat = simulate_ar1_matrix(180, &[0.35, 0.25, 0.0, 0.0, 0.0, -0.30], 0.4, 31415);
        for &b in &[19usize, 99, 199] {
            let cfg = StepdownConfig {
                alternative: Alternative::TwoSided,
                bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 6.0 }),
                hac_lags: Some(4),
                n_bootstrap: b,
                seed: 271828,
                alpha: 0.05,
                ..Default::default()
            };
            let res = romano_wolf_stepdown(&mat, &cfg).unwrap();
            let denom = (b + 1) as f64;
            for &p in &res.adjusted_p_values {
                let k_rank = (p * denom).round();
                assert!((p - k_rank / denom).abs() < 1e-14);
                assert!(k_rank >= 1.0 && k_rank <= denom);
            }
            if b == 199 {
                assert!(res.rejected[0]);
                assert!(res.rejected[5]);
            }
        }

        let n_trials = 60usize;
        let alpha = 0.05;
        let mus = [0.0; 6];
        let mut any_false_reject = 0usize;
        for trial in 0..n_trials {
            let null_mat = simulate_ar1_matrix(220, &mus, 0.45, 70_000 + trial as u64);
            let cfg = StepdownConfig {
                alternative: Alternative::TwoSided,
                bootstrap_method: Some(BootstrapMethod::Stationary { avg_block_len: 8.0 }),
                hac_lags: Some(5),
                n_bootstrap: 199,
                seed: 80_000 + trial as u64,
                alpha,
                ..Default::default()
            };
            let res = romano_wolf_stepdown(&null_mat, &cfg).unwrap();
            if res.rejected.iter().any(|&r| r) {
                any_false_reject += 1;
            }
        }
        let emp_fwer = (any_false_reject as f64) / (n_trials as f64);
        assert!(
            emp_fwer <= 0.135,
            "two-sided AR(1) global-null FWER exceeded regression bound: {emp_fwer:.3} ({any_false_reject}/{n_trials})"
        );
    }
}
