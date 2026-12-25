//! Command-line JSON interface for `stationary-stepdown`.
//!
//! Reads a JSON object from `stdin` and writes a JSON response to `stdout`.
//! Zero external crates, zero `unsafe` code, lossless 64-bit integer JSON support.

#![forbid(unsafe_code)]

use std::env;
use std::io::{self, Read, Write};
use std::process;
use std::time::Instant;

use stationary_stepdown::json::{
    json_bool_vec, json_f64_vec, json_usize_vec, parse_json, JsonValue,
};
use stationary_stepdown::{
    adaptive_query_budget, circular_block_bootstrap_indices, fdp_stepdown, k_fwer_stepdown,
    optimal_block_length, optimal_block_length_columns, romano_wolf_stepdown, sparse_holdout_bound,
    stationary_bootstrap_indices, sub_gamma_bound, sub_gaussian_bound, AdaptiveBudgetConfig,
    Alternative, BootstrapMethod, Error, KStepMode, Matrix, Result, SparseHoldoutConfig,
    StepdownConfig, Xoshiro256StarStar,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const MAX_BOOTSTRAP_INDEX_ELEMENTS: usize = 100_000_000;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help" | "help") {
        print_help();
        return;
    }
    if matches!(args[1].as_str(), "-V" | "--version" | "version") {
        println!("stationary-stepdown {VERSION}");
        return;
    }

    let cmd = args[1].as_str();
    // Validate CLI command BEFORE reading/parsing stdin (fixes M-08).
    if !matches!(
        cmd,
        "bootstrap"
            | "block-length"
            | "stepdown"
            | "k-fwer"
            | "fdp"
            | "adaptive-bound"
            | "adaptive-budget"
            | "sparse-holdout"
    ) {
        emit_error(&Error::InvalidParameter {
            parameter: "command".to_string(),
            message: format!("unknown command `{cmd}`"),
        });
        process::exit(1);
    }

    let mut input = String::new();
    if let Err(e) = io::stdin().read_to_string(&mut input) {
        emit_error(&Error::JsonError {
            message: format!("failed to read stdin: {e}"),
        });
        process::exit(1);
    }

    match dispatch(cmd, &input) {
        Ok(val) => match val.to_json_string() {
            Ok(s) => {
                let mut stdout = io::stdout().lock();
                let _ = writeln!(stdout, "{s}");
            }
            Err(e) => {
                emit_error(&e);
                process::exit(1);
            }
        },
        Err(e) => {
            emit_error(&e);
            process::exit(1);
        }
    }
}

fn print_help() {
    println!(
        "stationary-stepdown {VERSION}
Stationary-bootstrap Romano-Wolf stepdown multiple testing & adaptive bounds CLI.

USAGE:
    stationary-stepdown <COMMAND> < request.json

COMMANDS:
    bootstrap        Generate Stationary or Circular Block Bootstrap index arrays
    block-length     Estimate Politis-White / Patton-Politis-White optimal block lengths
    stepdown         Run Romano-Wolf (2005, 2016) Stepdown FWER multiple testing
    k-fwer           Run Lehmann-Romano / Romano-Wolf k-FWER StepM control
    fdp              Run Romano-Wolf FDP-StepM targeting asymptotic FDP control
    adaptive-bound   Compute generic sub-Gaussian or sub-Gamma MI generalization bound
    adaptive-budget  Compute sequential adaptive query budget (worst-case vs gated channel)
    sparse-holdout   Compute sparse trigger-count-capped holdout transcript MI bound

OPTIONS:
    -h, --help       Print this help message
    -V, --version    Print version"
    );
}

fn emit_error(err: &Error) {
    let payload = JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(false)),
        (
            "error".to_string(),
            JsonValue::Object(vec![
                (
                    "code".to_string(),
                    JsonValue::String(err.code().to_string()),
                ),
                ("message".to_string(), JsonValue::String(err.to_string())),
            ]),
        ),
    ]);
    if let Ok(s) = payload.to_json_string() {
        let _ = writeln!(io::stdout().lock(), "{s}");
    }
}

fn dispatch(cmd: &str, input: &str) -> Result<JsonValue> {
    let req = parse_json(input)?;
    let _ = req.as_object()?;
    match cmd {
        "bootstrap" => cmd_bootstrap(&req),
        "block-length" => cmd_block_length(&req),
        "stepdown" => cmd_stepdown(&req),
        "k-fwer" => cmd_k_fwer(&req),
        "fdp" => cmd_fdp(&req),
        "adaptive-bound" => cmd_adaptive_bound(&req),
        "adaptive-budget" => cmd_adaptive_budget(&req),
        "sparse-holdout" => cmd_sparse_holdout(&req),
        _ => unreachable!(),
    }
}

fn require_field<'a>(obj: &'a JsonValue, key: &str) -> Result<&'a JsonValue> {
    obj.get(key).ok_or_else(|| Error::JsonError {
        message: format!("missing required field `{key}`"),
    })
}

fn parse_matrix(obj: &JsonValue) -> Result<Matrix> {
    let data_arr = require_field(obj, "data")?.as_array()?;
    let mut rows = Vec::with_capacity(data_arr.len());
    for row_val in data_arr {
        let items = row_val.as_array()?;
        let mut row = Vec::with_capacity(items.len());
        for item in items {
            row.push(item.as_f64()?);
        }
        rows.push(row);
    }
    Matrix::from_rows(&rows)
}

fn parse_circular_block_len(v: &JsonValue) -> Result<usize> {
    // Require exact integer JSON token within 1..=usize::MAX (rejects floats & 2^64, fixes M-08).
    let bl = v.as_usize().map_err(|_| Error::InvalidParameter {
        parameter: "block_len".to_string(),
        message: "circular bootstrap requires exact integer block_len in 1..=usize::MAX".to_string(),
    })?;
    if bl < 1 {
        return Err(Error::InvalidParameter {
            parameter: "block_len".to_string(),
            message: "circular bootstrap requires exact integer block_len >= 1".to_string(),
        });
    }
    Ok(bl)
}

fn parse_stepdown_config(obj: &JsonValue) -> Result<StepdownConfig> {
    let mut cfg = StepdownConfig::default();

    if let Some(v) = obj.get("null_means") {
        if !matches!(v, JsonValue::Null) {
            let arr = v.as_array()?;
            let mut nm = Vec::with_capacity(arr.len());
            for x in arr {
                nm.push(x.as_f64()?);
            }
            cfg.null_means = Some(nm);
        }
    }

    if let Some(v) = obj.get("alternative") {
        if !matches!(v, JsonValue::Null) {
            cfg.alternative = match v.as_str()? {
                "greater" => Alternative::Greater,
                "two_sided" => Alternative::TwoSided,
                other => {
                    return Err(Error::InvalidParameter {
                        parameter: "alternative".to_string(),
                        message: format!("expected `greater` or `two_sided`, got `{other}`"),
                    })
                }
            };
        }
    }

    let method_str = match obj.get("method") {
        Some(JsonValue::Null) | None => "stationary",
        Some(v) => v.as_str()?,
    };
    let block_len_val = match obj.get("block_len") {
        Some(JsonValue::Null) | None => None,
        Some(v) => Some(v),
    };

    cfg.bootstrap_method = match (method_str, block_len_val) {
        ("stationary", Some(v)) => Some(BootstrapMethod::Stationary {
            avg_block_len: v.as_f64()?,
        }),
        ("stationary", None) => None,
        ("circular", Some(v)) => Some(BootstrapMethod::Circular {
            block_len: parse_circular_block_len(v)?,
        }),
        ("circular", None) => {
            return Err(Error::InvalidParameter {
                parameter: "block_len".to_string(),
                message: "circular bootstrap requires explicit integer `block_len`".to_string(),
            })
        }
        (other, _) => {
            return Err(Error::InvalidParameter {
                parameter: "method".to_string(),
                message: format!("expected `stationary` or `circular`, got `{other}`"),
            })
        }
    };

    if let Some(v) = obj.get("hac_lags") {
        if !matches!(v, JsonValue::Null) {
            cfg.hac_lags = Some(v.as_usize()?);
        }
    }
    if let Some(v) = obj.get("n_bootstrap") {
        if !matches!(v, JsonValue::Null) {
            cfg.n_bootstrap = v.as_usize()?;
        }
    }
    if let Some(v) = obj.get("seed") {
        if !matches!(v, JsonValue::Null) {
            cfg.seed = v.as_u64()?;
        }
    }
    if let Some(v) = obj.get("alpha") {
        if !matches!(v, JsonValue::Null) {
            cfg.alpha = v.as_f64()?;
        }
    }
    if let Some(v) = obj.get("studentize_bootstrap") {
        if !matches!(v, JsonValue::Null) {
            cfg.studentize_bootstrap = v.as_bool()?;
        }
    }
    if let Some(v) = obj.get("max_subsets") {
        if !matches!(v, JsonValue::Null) {
            cfg.max_k_subsets = v.as_usize()?;
        }
    }
    if let Some(v) = obj.get("k_step_mode") {
        if !matches!(v, JsonValue::Null) {
            cfg.k_step_mode = match v.as_str()? {
                "auto" => KStepMode::Auto,
                "exact" => KStepMode::Exact,
                "envelope" => KStepMode::Envelope,
                other => {
                    return Err(Error::InvalidParameter {
                        parameter: "k_step_mode".to_string(),
                        message: format!("expected `auto`, `exact`, or `envelope`, got `{other}`"),
                    })
                }
            };
        }
    }

    Ok(cfg)
}

fn cmd_bootstrap(req: &JsonValue) -> Result<JsonValue> {
    let n_obs = require_field(req, "n_obs")?.as_usize()?;
    let n_bootstrap = req
        .get("n_bootstrap")
        .map(|v| v.as_usize())
        .transpose()?
        .unwrap_or(1);
    let seed = req
        .get("seed")
        .map(|v| v.as_u64())
        .transpose()?
        .unwrap_or(42);
    let method = req
        .get("method")
        .map(|v| v.as_str())
        .transpose()?
        .unwrap_or("stationary");
    let block_len_val = require_field(req, "block_len")?;

    // Validate complete request BEFORE entering the draw loop (fixes M-08).
    if n_obs == 0 {
        return Err(Error::InvalidDimension {
            message: "n_obs must be >= 1".to_string(),
        });
    }
    if n_bootstrap == 0 {
        return Err(Error::InvalidParameter {
            parameter: "n_bootstrap".to_string(),
            message: "must be >= 1".to_string(),
        });
    }
    let total_elems = n_bootstrap
        .checked_mul(n_obs)
        .ok_or_else(|| Error::InvalidDimension {
            message: "n_bootstrap * n_obs overflows usize".to_string(),
        })?;
    if total_elems > MAX_BOOTSTRAP_INDEX_ELEMENTS {
        return Err(Error::InvalidDimension {
            message: format!(
                "requested {total_elems} bootstrap indices exceeds limit {MAX_BOOTSTRAP_INDEX_ELEMENTS}"
            ),
        });
    }

    let parsed_method = match method {
        "stationary" => {
            let bl = block_len_val.as_f64()?;
            if !bl.is_finite() {
                return Err(Error::NonFiniteInput {
                    context: "block_len".to_string(),
                });
            }
            if bl < 1.0 {
                return Err(Error::InvalidParameter {
                    parameter: "block_len".to_string(),
                    message: "must be >= 1.0".to_string(),
                });
            }
            BootstrapMethod::Stationary { avg_block_len: bl }
        }
        "circular" => BootstrapMethod::Circular {
            block_len: parse_circular_block_len(block_len_val)?,
        },
        other => {
            return Err(Error::InvalidParameter {
                parameter: "method".to_string(),
                message: format!("expected `stationary` or `circular`, got `{other}`"),
            })
        }
    };

    let t0 = Instant::now();
    let mut prng = Xoshiro256StarStar::from_seed(seed);
    let mut rows = Vec::new();
    rows.try_reserve_exact(n_bootstrap)
        .map_err(|_| Error::InvalidDimension {
            message: format!("failed to allocate {n_bootstrap} bootstrap rows"),
        })?;
    for _ in 0..n_bootstrap {
        let idx = match parsed_method {
            BootstrapMethod::Stationary { avg_block_len } => {
                stationary_bootstrap_indices(n_obs, avg_block_len, &mut prng)?
            }
            BootstrapMethod::Circular { block_len } => {
                circular_block_bootstrap_indices(n_obs, block_len, &mut prng)?
            }
        };
        rows.push(json_usize_vec(&idx));
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("compute_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("indices".to_string(), JsonValue::Array(rows)),
    ]))
}

fn cmd_block_length(req: &JsonValue) -> Result<JsonValue> {
    let t0 = Instant::now();
    if let Some(series_val) = req.get("series") {
        let items = series_val.as_array()?;
        let mut series = Vec::with_capacity(items.len());
        for x in items {
            series.push(x.as_f64()?);
        }
        let est = optimal_block_length(&series)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        return Ok(JsonValue::Object(vec![
            ("ok".to_string(), JsonValue::Bool(true)),
            ("compute_ms".to_string(), JsonValue::Float(elapsed_ms)),
            ("stationary".to_string(), JsonValue::Float(est.stationary)),
            ("circular".to_string(), JsonValue::Float(est.circular)),
            (
                "bandwidth_m".to_string(),
                JsonValue::Uint(est.bandwidth_m as u64),
            ),
            ("g_hat".to_string(), JsonValue::Float(est.g_hat)),
            ("d_sb".to_string(), JsonValue::Float(est.d_sb)),
            ("d_cb".to_string(), JsonValue::Float(est.d_cb)),
        ]));
    }

    // Allow n_obs >= 1 rectangular matrices for PPW block-length estimation (fixes M-09 parity).
    let data_arr = require_field(req, "data")?.as_array()?;
    let n_obs = data_arr.len();
    if n_obs == 0 {
        return Err(Error::InvalidDimension {
            message: "data must have at least 1 row".to_string(),
        });
    }
    let first_row = data_arr[0].as_array()?;
    let n_cols = first_row.len();
    if n_cols == 0 {
        return Err(Error::InvalidDimension {
            message: "data must have at least 1 column".to_string(),
        });
    }
    let mut columns = vec![Vec::with_capacity(n_obs); n_cols];
    for (t, row_val) in data_arr.iter().enumerate() {
        let items = row_val.as_array()?;
        if items.len() != n_cols {
            return Err(Error::InvalidDimension {
                message: format!("ragged matrix: row {t} has length {}, expected {n_cols}", items.len()),
            });
        }
        for (j, item) in items.iter().enumerate() {
            let v = item.as_f64()?;
            if !v.is_finite() {
                return Err(Error::NonFiniteInput {
                    context: format!("data[{t}][{j}]"),
                });
            }
            columns[j].push(v);
        }
    }
    let est = optimal_block_length_columns(&columns)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let per_series: Vec<JsonValue> = est
        .per_series
        .iter()
        .map(|e| {
            JsonValue::Object(vec![
                ("stationary".to_string(), JsonValue::Float(e.stationary)),
                ("circular".to_string(), JsonValue::Float(e.circular)),
                (
                    "bandwidth_m".to_string(),
                    JsonValue::Uint(e.bandwidth_m as u64),
                ),
                ("g_hat".to_string(), JsonValue::Float(e.g_hat)),
                ("d_sb".to_string(), JsonValue::Float(e.d_sb)),
                ("d_cb".to_string(), JsonValue::Float(e.d_cb)),
            ])
        })
        .collect();

    Ok(JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("compute_ms".to_string(), JsonValue::Float(elapsed_ms)),
        (
            "median_stationary".to_string(),
            JsonValue::Float(est.median_stationary),
        ),
        (
            "median_circular".to_string(),
            JsonValue::Float(est.median_circular),
        ),
        ("per_series".to_string(), JsonValue::Array(per_series)),
    ]))
}

fn cmd_stepdown(req: &JsonValue) -> Result<JsonValue> {
    let mat = parse_matrix(req)?;
    let cfg = parse_stepdown_config(req)?;
    let t0 = Instant::now();
    let res = romano_wolf_stepdown(&mat, &cfg)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("compute_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("n_obs".to_string(), JsonValue::Uint(res.n_obs as u64)),
        (
            "n_hypotheses".to_string(),
            JsonValue::Uint(res.n_hypotheses as u64),
        ),
        (
            "n_bootstrap".to_string(),
            JsonValue::Uint(res.n_bootstrap as u64),
        ),
        ("hac_lags".to_string(), JsonValue::Uint(res.hac_lags as u64)),
        (
            "block_length_used".to_string(),
            JsonValue::Float(res.block_length_used),
        ),
        ("means".to_string(), json_f64_vec(&res.means)),
        (
            "hac_std_errors".to_string(),
            json_f64_vec(&res.hac_std_errors),
        ),
        ("t_stats".to_string(), json_f64_vec(&res.t_stats)),
        ("test_stats".to_string(), json_f64_vec(&res.test_stats)),
        ("raw_p_values".to_string(), json_f64_vec(&res.raw_p_values)),
        (
            "single_step_p_values".to_string(),
            json_f64_vec(&res.single_step_p_values),
        ),
        (
            "adjusted_p_values".to_string(),
            json_f64_vec(&res.adjusted_p_values),
        ),
        ("rejected".to_string(), json_bool_vec(&res.rejected)),
        ("order".to_string(), json_usize_vec(&res.order)),
    ]))
}

fn cmd_k_fwer(req: &JsonValue) -> Result<JsonValue> {
    let mat = parse_matrix(req)?;
    let cfg = parse_stepdown_config(req)?;
    let k = require_field(req, "k")?.as_usize()?;

    let t0 = Instant::now();
    let res = k_fwer_stepdown(&mat, &cfg, k)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("compute_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("k".to_string(), JsonValue::Uint(res.k as u64)),
        ("alpha".to_string(), JsonValue::Float(res.alpha)),
        ("n_obs".to_string(), JsonValue::Uint(res.n_obs as u64)),
        (
            "n_hypotheses".to_string(),
            JsonValue::Uint(res.n_hypotheses as u64),
        ),
        (
            "n_bootstrap".to_string(),
            JsonValue::Uint(res.n_bootstrap as u64),
        ),
        ("hac_lags".to_string(), JsonValue::Uint(res.hac_lags as u64)),
        (
            "block_length_used".to_string(),
            JsonValue::Float(res.block_length_used),
        ),
        ("t_stats".to_string(), json_f64_vec(&res.t_stats)),
        ("test_stats".to_string(), json_f64_vec(&res.test_stats)),
        ("raw_p_values".to_string(), json_f64_vec(&res.raw_p_values)),
        (
            "single_step_k_p_values".to_string(),
            json_f64_vec(&res.single_step_k_p_values),
        ),
        (
            "adjusted_k_p_values".to_string(),
            json_f64_vec(&res.adjusted_k_p_values),
        ),
        ("rejected".to_string(), json_bool_vec(&res.rejected)),
        (
            "n_rejected".to_string(),
            JsonValue::Uint(res.n_rejected as u64),
        ),
        ("order".to_string(), json_usize_vec(&res.order)),
        (
            "used_conservative_bound".to_string(),
            JsonValue::Bool(res.used_conservative_bound),
        ),
    ]))
}

fn cmd_fdp(req: &JsonValue) -> Result<JsonValue> {
    let mat = parse_matrix(req)?;
    let cfg = parse_stepdown_config(req)?;
    let gamma = require_field(req, "gamma")?.as_f64()?;

    let t0 = Instant::now();
    let res = fdp_stepdown(&mat, &cfg, gamma)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let traj: Vec<JsonValue> = res
        .k_trajectory
        .iter()
        .map(|s| {
            JsonValue::Object(vec![
                ("k".to_string(), JsonValue::Uint(s.k as u64)),
                (
                    "n_rejected".to_string(),
                    JsonValue::Uint(s.n_rejected as u64),
                ),
            ])
        })
        .collect();

    Ok(JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("compute_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("gamma".to_string(), JsonValue::Float(res.gamma)),
        ("alpha".to_string(), JsonValue::Float(res.alpha)),
        ("n_obs".to_string(), JsonValue::Uint(res.n_obs as u64)),
        (
            "n_hypotheses".to_string(),
            JsonValue::Uint(res.n_hypotheses as u64),
        ),
        (
            "n_bootstrap".to_string(),
            JsonValue::Uint(res.n_bootstrap as u64),
        ),
        ("hac_lags".to_string(), JsonValue::Uint(res.hac_lags as u64)),
        (
            "block_length_used".to_string(),
            JsonValue::Float(res.block_length_used),
        ),
        ("final_k".to_string(), JsonValue::Uint(res.final_k as u64)),
        (
            "n_rejected".to_string(),
            JsonValue::Uint(res.n_rejected as u64),
        ),
        ("rejected".to_string(), json_bool_vec(&res.rejected)),
        ("k_trajectory".to_string(), JsonValue::Array(traj)),
        ("t_stats".to_string(), json_f64_vec(&res.t_stats)),
        ("test_stats".to_string(), json_f64_vec(&res.test_stats)),
        ("raw_p_values".to_string(), json_f64_vec(&res.raw_p_values)),
        ("order".to_string(), json_usize_vec(&res.order)),
        (
            "used_conservative_bound".to_string(),
            JsonValue::Bool(res.used_conservative_bound),
        ),
    ]))
}

fn cmd_adaptive_bound(req: &JsonValue) -> Result<JsonValue> {
    let tail = req
        .get("tail")
        .map(|v| v.as_str())
        .transpose()?
        .unwrap_or("sub_gaussian");
    let mutual_info_nats = require_field(req, "mutual_info_nats")?.as_f64()?;
    let n_eff = require_field(req, "n_eff")?.as_f64()?;

    let t0 = Instant::now();
    let res = match tail {
        "sub_gaussian" => {
            let sigma = require_field(req, "sigma")?.as_f64()?;
            sub_gaussian_bound(sigma, mutual_info_nats, n_eff)?
        }
        "sub_gamma" => {
            let nu = require_field(req, "nu")?.as_f64()?;
            let c = require_field(req, "c")?.as_f64()?;
            sub_gamma_bound(nu, c, mutual_info_nats, n_eff)?
        }
        other => {
            return Err(Error::InvalidParameter {
                parameter: "tail".to_string(),
                message: format!("expected `sub_gaussian` or `sub_gamma`, got `{other}`"),
            })
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("compute_ms".to_string(), JsonValue::Float(elapsed_ms)),
        ("bound".to_string(), JsonValue::Float(res.bound)),
        (
            "mutual_info_nats".to_string(),
            JsonValue::Float(res.mutual_info_nats),
        ),
        ("n_eff".to_string(), JsonValue::Float(res.n_eff)),
        (
            "optimal_lambda".to_string(),
            match res.optimal_lambda {
                Some(l) => JsonValue::Float(l),
                None => JsonValue::Null,
            },
        ),
    ]))
}

fn cmd_adaptive_budget(req: &JsonValue) -> Result<JsonValue> {
    let cfg = AdaptiveBudgetConfig {
        n_eff: require_field(req, "n_eff")?.as_f64()?,
        sigma: require_field(req, "sigma")?.as_f64()?,
        sub_gamma_c: req
            .get("sub_gamma_c")
            .and_then(|v| {
                if matches!(v, JsonValue::Null) {
                    None
                } else {
                    Some(v.as_f64())
                }
            })
            .transpose()?
            .unwrap_or(0.0),
        n_queries: require_field(req, "n_queries")?.as_usize()?,
        bits_per_query: require_field(req, "bits_per_query")?.as_f64()?,
        hypothesis_space_size: req
            .get("hypothesis_space_size")
            .and_then(|v| {
                if matches!(v, JsonValue::Null) {
                    None
                } else {
                    Some(v.as_usize())
                }
            })
            .transpose()?,
        target_gap: require_field(req, "target_gap")?.as_f64()?,
        threshold_trigger_prob: req
            .get("threshold_trigger_prob")
            .and_then(|v| {
                if matches!(v, JsonValue::Null) {
                    None
                } else {
                    Some(v.as_f64())
                }
            })
            .transpose()?
            .unwrap_or(0.05),
    };

    let t0 = Instant::now();
    let res = adaptive_query_budget(&cfg)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("compute_ms".to_string(), JsonValue::Float(elapsed_ms)),
        (
            "mutual_info_worst_case_nats".to_string(),
            JsonValue::Float(res.mutual_info_worst_case_nats),
        ),
        (
            "mutual_info_thresholded_nats".to_string(),
            JsonValue::Float(res.mutual_info_thresholded_nats),
        ),
        (
            "mutual_info_non_adaptive_nats".to_string(),
            JsonValue::Float(res.mutual_info_non_adaptive_nats),
        ),
        (
            "worst_case_gap".to_string(),
            JsonValue::Float(res.worst_case_gap),
        ),
        (
            "thresholded_holdout_gap".to_string(),
            JsonValue::Float(res.thresholded_holdout_gap),
        ),
        (
            "non_adaptive_gap".to_string(),
            JsonValue::Float(res.non_adaptive_gap),
        ),
        (
            "max_mutual_info_nats".to_string(),
            JsonValue::Float(res.max_mutual_info_nats),
        ),
        (
            "max_queries_worst_case".to_string(),
            match res.max_queries_worst_case {
                Some(q) => JsonValue::Uint(q),
                None => JsonValue::Null,
            },
        ),
        (
            "max_queries_thresholded".to_string(),
            match res.max_queries_thresholded {
                Some(q) => JsonValue::Uint(q),
                None => JsonValue::Null,
            },
        ),
        (
            "max_queries_non_adaptive".to_string(),
            match res.max_queries_non_adaptive {
                Some(q) => JsonValue::Uint(q),
                None => JsonValue::Null,
            },
        ),
        (
            "within_target_worst_case".to_string(),
            JsonValue::Bool(res.within_target_worst_case),
        ),
        (
            "within_target_thresholded".to_string(),
            JsonValue::Bool(res.within_target_thresholded),
        ),
        (
            "cardinality_cap_unbounded".to_string(),
            JsonValue::Bool(res.cardinality_cap_unbounded),
        ),
    ]))
}

fn cmd_sparse_holdout(req: &JsonValue) -> Result<JsonValue> {
    let cfg = SparseHoldoutConfig {
        n_eff: require_field(req, "n_eff")?.as_f64()?,
        sigma: require_field(req, "sigma")?.as_f64()?,
        sub_gamma_c: req
            .get("sub_gamma_c")
            .and_then(|v| {
                if matches!(v, JsonValue::Null) {
                    None
                } else {
                    Some(v.as_f64())
                }
            })
            .transpose()?
            .unwrap_or(0.0),
        n_queries: require_field(req, "n_queries")?.as_usize()?,
        max_triggers_b0: require_field(req, "max_triggers_b0")?.as_usize()?,
        alphabet_size_q: req
            .get("alphabet_size_q")
            .and_then(|v| {
                if matches!(v, JsonValue::Null) {
                    None
                } else {
                    Some(v.as_usize())
                }
            })
            .transpose()?
            .unwrap_or(2),
        hypothesis_space_size: req
            .get("hypothesis_space_size")
            .and_then(|v| {
                if matches!(v, JsonValue::Null) {
                    None
                } else {
                    Some(v.as_usize())
                }
            })
            .transpose()?,
    };

    let t0 = Instant::now();
    let res = sparse_holdout_bound(&cfg)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(JsonValue::Object(vec![
        ("ok".to_string(), JsonValue::Bool(true)),
        ("compute_ms".to_string(), JsonValue::Float(elapsed_ms)),
        (
            "exact_transcript_mi_nats".to_string(),
            JsonValue::Float(res.exact_transcript_mi_nats),
        ),
        (
            "log_envelope_mi_nats".to_string(),
            JsonValue::Float(res.log_envelope_mi_nats),
        ),
        (
            "sparse_gap".to_string(),
            JsonValue::Float(res.sparse_gap),
        ),
        (
            "log_envelope_gap".to_string(),
            JsonValue::Float(res.log_envelope_gap),
        ),
    ]))
}
