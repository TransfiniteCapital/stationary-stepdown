"""Differential and regression verification suite comparing compiled Rust
`stationary-stepdown` against the pure-Python/NumPy implementation (`reference.py`).

Runnable via both `python tests/test_differential.py` and `pytest`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import stationary_stepdown as ss
from stationary_stepdown import reference

TOL = 1e-10


def _assert_close_vec(a: Sequence[float], b: Sequence[float], label: str, tol: float = TOL) -> None:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    assert arr_a.shape == arr_b.shape, f"{label}: shape mismatch {arr_a.shape} != {arr_b.shape}"
    max_diff = float(np.max(np.abs(arr_a - arr_b))) if arr_a.size else 0.0
    assert max_diff < tol, f"{label}: max abs diff {max_diff:.3e} >= {tol:.3e}"


def _simulate_ar1_student_t(n: int, mus: Sequence[float], rho: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = len(mus)
    eps = rng.standard_t(df=5.0, size=(n, m)) / math.sqrt(5.0 / 3.0)
    x = np.empty((n, m), dtype=np.float64)
    scale = math.sqrt(1.0 - rho * rho)
    x[0] = eps[0]
    for t in range(1, n):
        x[t] = rho * x[t - 1] + scale * eps[t]
    return x + np.asarray(mus, dtype=np.float64)[None, :]


def _run_cli_raw(command: str, raw_stdin: str) -> tuple[int, dict]:
    exe = ss.find_rust_binary()
    assert exe is not None and exe.is_file()
    proc = subprocess.run(
        [str(exe), command],
        input=raw_stdin.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return proc.returncode, json.loads(proc.stdout.decode("utf-8"))


def test_rust_binary_present() -> None:
    exe = ss.find_rust_binary()
    assert exe is not None and exe.is_file(), "Compiled Rust release binary must exist for differential testing"


def test_literal_prng_and_bootstrap_golden_vectors() -> None:
    """m-08: directly assert every published golden vector from docs/SPECIFICATION.md Section 7."""
    # seed = 0
    sm0 = reference.SplitMix64(0)
    assert [sm0.next_u64() for _ in range(4)] == [
        0xE220A8397B1DCDAF,
        0x6E789E6AA1B965F4,
        0x06C45D188009454F,
        0xF88BB8A8724C81EC,
    ]
    xo0 = reference.Xoshiro256StarStar(0)
    assert [xo0.next_u64() for _ in range(4)] == [
        0x99EC5F36CB75F2B4,
        0xBF6E1F784956452A,
        0x1A5F849D4933E6E0,
        0x6AA594F1262D2D2C,
    ]
    xo0_f = reference.Xoshiro256StarStar(0)
    assert [xo0_f.next_f64() for _ in range(4)] == [
        0.6012629994179048,
        0.7477740925472398,
        0.10301998939503632,
        0.4165890778296456,
    ]
    xo0_i = reference.Xoshiro256StarStar(0)
    assert [xo0_i.gen_index(10) for _ in range(8)] == [0, 2, 8, 2, 7, 8, 4, 3]
    assert ss.bootstrap_indices(10, 4.0, n_bootstrap=1, method="stationary", seed=0, use_rust=True)[0].tolist() == [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 3,
    ]
    assert ss.bootstrap_indices(10, 4, n_bootstrap=1, method="circular", seed=0, use_rust=True)[0].tolist() == [
        0, 1, 2, 3, 2, 3, 4, 5, 8, 9,
    ]

    # seed = 42
    sm42 = reference.SplitMix64(42)
    assert [sm42.next_u64() for _ in range(4)] == [
        0xBDD732262FEB6E95,
        0x28EFE333B266F103,
        0x47526757130F9F52,
        0x581CE1FF0E4AE394,
    ]
    xo42 = reference.Xoshiro256StarStar(42)
    assert [xo42.next_u64() for _ in range(4)] == [
        0x15780B2E0C2EC716,
        0x6104D9866D113A7E,
        0xAE17533239E499A1,
        0xECB8AD4703B360A1,
    ]
    xo42_f = reference.Xoshiro256StarStar(42)
    assert [xo42_f.next_f64() for _ in range(4)] == [
        0.08386297105988216,
        0.3789802506626686,
        0.6800434110281394,
        0.9246929453253876,
    ]
    xo42_i = reference.Xoshiro256StarStar(42)
    assert [xo42_i.gen_index(10) for _ in range(8)] == [2, 2, 9, 3, 6, 4, 4, 7]
    assert ss.bootstrap_indices(10, 4.0, n_bootstrap=1, method="stationary", seed=42, use_rust=True)[0].tolist() == [
        2, 3, 4, 5, 6, 7, 8, 9, 0, 1,
    ]
    assert ss.bootstrap_indices(10, 4, n_bootstrap=1, method="circular", seed=42, use_rust=True)[0].tolist() == [
        2, 3, 4, 5, 2, 3, 4, 5, 9, 0,
    ]


def test_differential_stationary_bootstrap_indices() -> None:
    for n, block_len, seed in [(50, 5.5, 101), (120, 1.0, 202), (25, 40.0, 303)]:
        rust_idx = ss.bootstrap_indices(n, block_len, n_bootstrap=25, method="stationary", seed=seed, use_rust=True)
        py_idx = ss.bootstrap_indices(n, block_len, n_bootstrap=25, method="stationary", seed=seed, use_rust=False)
        assert np.array_equal(rust_idx, py_idx), f"Stationary bootstrap index mismatch for n={n}, b={block_len}"


def test_differential_circular_block_bootstrap_indices() -> None:
    for n, block_len, seed in [(50, 7, 404), (64, 1, 505), (17, 30, 606)]:
        rust_idx = ss.bootstrap_indices(n, block_len, n_bootstrap=25, method="circular", seed=seed, use_rust=True)
        py_idx = ss.bootstrap_indices(n, block_len, n_bootstrap=25, method="circular", seed=seed, use_rust=False)
        assert np.array_equal(rust_idx, py_idx), f"Circular bootstrap index mismatch for n={n}, b={block_len}"


def test_differential_optimal_block_length() -> None:
    # M-02 Politis & White (2004, footnote 3) golden fixture: x = 1..10 => m_hat = 1, M = 2.
    x_seq = np.arange(1.0, 11.0)
    r_seq = ss.optimal_block_length(x_seq, use_rust=True)
    p_seq = ss.optimal_block_length(x_seq, use_rust=False)
    assert int(r_seq["bandwidth_m"]) == 2 and int(p_seq["bandwidth_m"]) == 2
    assert abs(r_seq["stationary"] - 1.504104) < 1e-5
    assert abs(r_seq["circular"] - 1.721769) < 1e-5
    assert abs(r_seq["stationary"] - p_seq["stationary"]) < TOL

    data = _simulate_ar1_student_t(300, [0.0, 0.1, -0.05, 0.2], rho=0.6, seed=707)
    rust_u = ss.optimal_block_length(data[:, 0], use_rust=True)
    py_u = ss.optimal_block_length(data[:, 0], use_rust=False)
    for key in ("stationary", "circular", "g_hat", "d_sb", "d_cb"):
        assert abs(rust_u[key] - py_u[key]) < TOL, f"univariate {key} mismatch"
    assert int(rust_u["bandwidth_m"]) == int(py_u["bandwidth_m"])

    rust_m = ss.optimal_block_length(data, use_rust=True)
    py_m = ss.optimal_block_length(data, use_rust=False)
    assert abs(rust_m["median_stationary"] - py_m["median_stationary"]) < TOL
    assert abs(rust_m["median_circular"] - py_m["median_circular"]) < TOL
    for j in range(data.shape[1]):
        assert abs(rust_m["per_series"][j]["stationary"] - py_m["per_series"][j]["stationary"]) < TOL


def test_differential_romano_wolf_stepdown() -> None:
    data = _simulate_ar1_student_t(180, [0.30, 0.18, 0.0, 0.0, -0.22, 0.05, 0.0, 0.25], rho=0.45, seed=808)

    configs = [
        dict(alternative="greater", method="stationary", block_len=7.5, hac_lags=4, n_bootstrap=250, seed=11, alpha=0.05, studentize_bootstrap=True),
        dict(alternative="two_sided", method="stationary", block_len=None, hac_lags=None, n_bootstrap=250, seed=22, alpha=0.05, studentize_bootstrap=True),
        dict(alternative="greater", method="circular", block_len=8, hac_lags=5, n_bootstrap=250, seed=33, alpha=0.10, studentize_bootstrap=False),
        dict(alternative="two_sided", method="stationary", block_len=5.0, hac_lags=0, n_bootstrap=200, seed=44, alpha=0.05, null_means=[0.05] * 8),
    ]

    for i, cfg in enumerate(configs):
        rust_res = ss.romano_wolf_stepdown(data, use_rust=True, **cfg)
        py_res = ss.romano_wolf_stepdown(data, use_rust=False, **cfg)
        assert abs(rust_res["block_length_used"] - py_res["block_length_used"]) < TOL
        assert int(rust_res["hac_lags"]) == int(py_res["hac_lags"])
        assert [int(x) for x in rust_res["order"]] == py_res["order"]
        assert rust_res["rejected"] == py_res["rejected"]
        for field in (
            "means",
            "hac_std_errors",
            "t_stats",
            "test_stats",
            "raw_p_values",
            "single_step_p_values",
            "adjusted_p_values",
        ):
            _assert_close_vec(rust_res[field], py_res[field], f"stepdown cfg[{i}].{field}")


def test_differential_k_fwer_and_fdp() -> None:
    data = _simulate_ar1_student_t(160, [0.40, 0.32, 0.28, 0.22, 0.16, 0.0, 0.0, 0.0, -0.05, 0.0], rho=0.35, seed=909)

    for k in (1, 2, 3):
        rust_k = ss.k_fwer_stepdown(
            data, k=k, alternative="greater", method="stationary", block_len=6.0, hac_lags=4, n_bootstrap=200, seed=55, alpha=0.05, use_rust=True
        )
        py_k = ss.k_fwer_stepdown(
            data, k=k, alternative="greater", method="stationary", block_len=6.0, hac_lags=4, n_bootstrap=200, seed=55, alpha=0.05, use_rust=False
        )
        assert rust_k["rejected"] == py_k["rejected"]
        assert int(rust_k["n_rejected"]) == int(py_k["n_rejected"])
        assert bool(rust_k["used_conservative_bound"]) == bool(py_k["used_conservative_bound"])
        for field in ("test_stats", "raw_p_values", "single_step_k_p_values", "adjusted_k_p_values"):
            _assert_close_vec(rust_k[field], py_k[field], f"k_fwer(k={k}).{field}")

    # Envelope mode parity
    rust_env = ss.k_fwer_stepdown(
        data, k=3, block_len=6.0, hac_lags=4, n_bootstrap=150, seed=55, k_step_mode="envelope", use_rust=True
    )
    py_env = ss.k_fwer_stepdown(
        data, k=3, block_len=6.0, hac_lags=4, n_bootstrap=150, seed=55, k_step_mode="envelope", use_rust=False
    )
    assert rust_env["used_conservative_bound"] is True and py_env["used_conservative_bound"] is True
    _assert_close_vec(rust_env["adjusted_k_p_values"], py_env["adjusted_k_p_values"], "k_fwer_envelope")

    for gamma in (0.15, 0.30):
        rust_fdp = ss.fdp_stepdown(
            data, gamma=gamma, block_len=6.0, hac_lags=4, n_bootstrap=200, seed=66, alpha=0.05, use_rust=True
        )
        py_fdp = ss.fdp_stepdown(
            data, gamma=gamma, block_len=6.0, hac_lags=4, n_bootstrap=200, seed=66, alpha=0.05, use_rust=False
        )
        assert int(rust_fdp["final_k"]) == int(py_fdp["final_k"])
        assert int(rust_fdp["n_rejected"]) == int(py_fdp["n_rejected"])
        assert rust_fdp["rejected"] == py_fdp["rejected"]
        assert rust_fdp["k_trajectory"] == py_fdp["k_trajectory"]


def test_differential_adaptive_bounds_budgets_and_sparse_holdout() -> None:
    for sigma, mi, n_eff in [(1.0, 2.5, 500.0), (0.35, 0.0, 120.0), (2.7, 11.4, 2500.0), (1e-200, 1.0, 1.0)]:
        r_sg = ss.sub_gaussian_bound(sigma, mi, n_eff, use_rust=True)
        p_sg = ss.sub_gaussian_bound(sigma, mi, n_eff, use_rust=False)
        assert abs(r_sg["bound"] - p_sg["bound"]) <= max(TOL, 1e-12 * abs(p_sg["bound"]))
        if sigma == 1e-200:
            assert r_sg["bound"] > 1e-200 and p_sg["bound"] > 1e-200

    for nu, c, mi, n_eff in [(1.5, 0.0, 3.0, 400.0), (2.0, 0.75, 4.2, 800.0), (0.0, 1.5, 3.0, 100.0)]:
        r_g = ss.sub_gamma_bound(nu, c, mi, n_eff, use_rust=True)
        p_g = ss.sub_gamma_bound(nu, c, mi, n_eff, use_rust=False)
        assert abs(r_g["bound"] - p_g["bound"]) < TOL
        if nu == 0.0:
            # m-02: unattained boundary optimizer must return None.
            assert r_g["optimal_lambda"] is None and p_g["optimal_lambda"] is None
        else:
            assert abs(r_g["optimal_lambda"] - p_g["optimal_lambda"]) < TOL

    # M-05 regression: cardinality cap ln(1000) <= I_max => all max_queries_* must be None (unbounded).
    capped_cfg = dict(
        n_eff=600.0, sigma=1.25, n_queries=100, bits_per_query=8.0, target_gap=0.35,
        sub_gamma_c=0.5, hypothesis_space_size=1000, threshold_trigger_prob=0.02,
    )
    r_cap = ss.adaptive_query_budget(use_rust=True, **capped_cfg)
    p_cap = ss.adaptive_query_budget(use_rust=False, **capped_cfg)
    assert r_cap["cardinality_cap_unbounded"] is True and p_cap["cardinality_cap_unbounded"] is True
    for k in ("max_queries_worst_case", "max_queries_thresholded", "max_queries_non_adaptive"):
        assert r_cap[k] is None and p_cap[k] is None

    uncapped_cfg = dict(
        n_eff=1000.0, sigma=1.0, n_queries=40, bits_per_query=4.0, target_gap=0.20,
        sub_gamma_c=0.0, hypothesis_space_size=None, threshold_trigger_prob=0.05,
    )
    r_unc = ss.adaptive_query_budget(use_rust=True, **uncapped_cfg)
    p_unc = ss.adaptive_query_budget(use_rust=False, **uncapped_cfg)
    for key in ("worst_case_gap", "thresholded_holdout_gap", "non_adaptive_gap", "max_mutual_info_nats"):
        assert abs(r_unc[key] - p_unc[key]) < TOL
    assert r_unc["max_queries_worst_case"] == p_unc["max_queries_worst_case"]
    assert r_unc["max_queries_thresholded"] == p_unc["max_queries_thresholded"]
    assert r_unc["max_queries_non_adaptive"] == p_unc["max_queries_non_adaptive"]

    # M-04: sparse trigger-count-capped reusable holdout (TC-WP-2026-01 Prop. 3.5).
    for sp_cfg in [
        dict(n_eff=1000.0, sigma=1.0, n_queries=1000, max_triggers_b0=2, alphabet_size_q=2, sub_gamma_c=0.0),
        dict(n_eff=500.0, sigma=1.2, n_queries=100_000, max_triggers_b0=5, alphabet_size_q=4, sub_gamma_c=0.25, hypothesis_space_size=10_000),
    ]:
        r_sp = ss.sparse_holdout_bound(use_rust=True, **sp_cfg)
        p_sp = ss.sparse_holdout_bound(use_rust=False, **sp_cfg)
        for key in ("exact_transcript_mi_nats", "log_envelope_mi_nats", "sparse_gap", "log_envelope_gap"):
            assert abs(r_sp[key] - p_sp[key]) < TOL


def test_codex_p0_p1_regressions() -> None:
    """Explicit counterexample regressions covering F-01..F-03, M-01, M-06..M-09, m-01."""
    # F-01: non-binary-exact decimal constant columns (100.1 and 0.1) must yield t=0, p=1, reject=False.
    for n, val in [(100, 100.1), (1000, 0.1)]:
        x = np.full((n, 1), val, dtype=np.float64)
        for alt in ("greater", "two_sided"):
            for use_rust in (True, False):
                res = ss.romano_wolf_stepdown(
                    x, null_means=[val], alternative=alt, n_bootstrap=200, seed=42, alpha=0.05, use_rust=use_rust
                )
                assert res["t_stats"] == [0.0]
                assert res["adjusted_p_values"] == [1.0]
                assert res["rejected"] == [False]
                assert res["block_length_used"] == 1.0
        for use_rust in (True, False):
            bl = ss.optimal_block_length(x[:, 0], use_rust=use_rust)
            assert bl["stationary"] == 1.0 and bl["circular"] == 1.0

    # F-02: exact Codex counterexample (m=35, n=64, gamma=0.08) must preserve nesting N(1) <= N(2) <= N(3).
    x_f02 = np.random.default_rng(0).standard_normal((64, 35))
    x_f02 -= x_f02.mean(axis=0)
    x_f02[:, :33] += 2.0
    x_f02[:, 33] += 1.3 * x_f02[:, 33].std() / 8.0
    x_f02[:, 34] -= 3.0
    for cap in (500, 1000):
        r_fdp = ss.fdp_stepdown(
            x_f02, gamma=0.08, block_len=1.0, hac_lags=0, n_bootstrap=199, seed=42, alpha=0.05, max_subsets=cap, use_rust=True
        )
        p_fdp = ss.fdp_stepdown(
            x_f02, gamma=0.08, block_len=1.0, hac_lags=0, n_bootstrap=199, seed=42, alpha=0.05, max_subsets=cap, use_rust=False
        )
        assert r_fdp["k_trajectory"] == p_fdp["k_trajectory"]
        counts = [step["n_rejected"] for step in r_fdp["k_trajectory"]]
        assert counts == sorted(counts), f"FDP cross-k nesting violated at cap={cap}: {counts}"

    # F-03: circular inference with block_len >= n_obs rejected cleanly in both backends.
    x4 = np.array([[-1.0], [0.0], [1.0], [2.0]])
    for use_rust in (True, False):
        try:
            ss.romano_wolf_stepdown(x4, method="circular", block_len=4, n_bootstrap=99, seed=42, use_rust=use_rust)
            raise AssertionError("expected error for circular block_len >= n_obs")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_PARAMETER"

    # M-01: exact three-observation tie returns p = 0.075, reject = False in BOTH backends.
    for use_rust in (True, False):
        r_m01 = ss.romano_wolf_stepdown(
            [[1.0], [2.0], [3.0]], null_means=[1.0], block_len=2.0, n_bootstrap=39, seed=42, alpha=0.05, use_rust=use_rust
        )
        assert abs(r_m01["adjusted_p_values"][0] - 0.075) < 1e-15
        assert r_m01["rejected"] == [False]

    # M-06: 64-bit seeds > 2^53 match bit-for-bit across Rust CLI and Python; 2^64 rejected in both.
    big_seed = (1 << 53) + 1
    r_seed = ss.bootstrap_indices(10, 4.0, n_bootstrap=5, method="stationary", seed=big_seed, use_rust=True)
    p_seed = ss.bootstrap_indices(10, 4.0, n_bootstrap=5, method="stationary", seed=big_seed, use_rust=False)
    assert np.array_equal(r_seed, p_seed)
    assert not np.array_equal(
        r_seed,
        ss.bootstrap_indices(10, 4.0, n_bootstrap=5, method="stationary", seed=(1 << 53), use_rust=True),
    )
    for bad_seed in (-1, 1 << 64):
        for use_rust in (True, False):
            try:
                ss.bootstrap_indices(10, 4.0, seed=bad_seed, use_rust=use_rust)
                raise AssertionError(f"expected error for seed={bad_seed}")
            except ss.StationaryStepdownError as exc:
                assert exc.code == "INVALID_PARAMETER"

    # M-07: scale invariance (a=1 vs a=2.2e-15) & large-scale (1e155) no NaN/overflow.
    base = np.array([[0.0], [0.0], [1.0], [1.0]])
    a = 2.2e-15
    for use_rust in (True, False):
        rb = ss.romano_wolf_stepdown(base, null_means=[0.15], block_len=1.0, hac_lags=1, n_bootstrap=999, seed=42, use_rust=use_rust)
        rs = ss.romano_wolf_stepdown(base * a, null_means=[0.15 * a], block_len=1.0, hac_lags=1, n_bootstrap=999, seed=42, use_rust=use_rust)
        assert abs(rb["t_stats"][0] - rs["t_stats"][0]) < 1e-12
        assert rb["adjusted_p_values"] == rs["adjusted_p_values"]
        rbig = ss.romano_wolf_stepdown(np.array([[0.0], [1e155], [2e155], [3e155]]), block_len=1.0, hac_lags=0, n_bootstrap=99, seed=7, use_rust=use_rust)
        assert math.isfinite(rbig["t_stats"][0]) and math.isfinite(rbig["adjusted_p_values"][0])

    # M-08: CLI RFC 8259 & upfront validation checks.
    code, resp = _run_cli_raw("no-such-cmd", "")
    assert code != 0 and resp["error"]["code"] == "INVALID_PARAMETER"

    code, resp = _run_cli_raw("bootstrap", '{"n_obs": 10, "n_bootstrap": 0, "block_len": 2}')
    assert code != 0 and resp["error"]["code"] == "INVALID_PARAMETER"

    code, resp = _run_cli_raw("bootstrap", '{"n_obs": 10, "n_obs": 10, "block_len": 2}')
    assert code != 0 and resp["error"]["code"] == "JSON_ERROR"

    code, resp = _run_cli_raw("bootstrap", r'{"n_obs": 10, "block_len": 2, "method": "\u+041"}')
    assert code != 0 and resp["error"]["code"] == "JSON_ERROR"

    # Valid UTF-16 surrogate pair in string value must be decoded cleanly (then fail method check, not JSON_ERROR).
    code, resp = _run_cli_raw("bootstrap", r'{"n_obs": 10, "block_len": 2, "method": "\uD834\uDD1E"}')
    assert code != 0 and resp["error"]["code"] == "INVALID_PARAMETER"

    # M-09: unified Python validation parity across use_rust=True and use_rust=False.
    for use_rust in (True, False):
        try:
            ss.bootstrap_indices(4, 1.5, method="circular", use_rust=use_rust)
            raise AssertionError("expected error for fractional circular block_len")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_PARAMETER"

    # m-01: strict FDP stopping inequality at gamma = 0.4999999999999 (k=1, N=1 => (1+1)*gamma < 1 => stop at k=1).
    x_m01 = np.array([[2.0, 0.0], [3.0, 0.0], [2.5, 0.0], [2.8, 0.0], [3.2, 0.0], [2.7, 0.0]])
    for use_rust in (True, False):
        fdp_edge = ss.fdp_stepdown(
            x_m01, gamma=0.4999999999999, block_len=1.0, hac_lags=0, n_bootstrap=99, seed=7, alpha=0.05, use_rust=use_rust
        )
        if fdp_edge["k_trajectory"][0]["n_rejected"] == 1:
            assert fdp_edge["final_k"] == 1


def test_codex_reaudit_counterexamples() -> None:
    """Explicit regressions for every FATAL/MAJOR finding from Codex blind re-audit."""
    # FATAL-1: exact rational FDP stopping rule on gamma = 0.3333333333333333 < 1/3.
    x_f1 = [[3.0, 3.0, 0.0], [2.0, 2.0, 1.0]]
    for use_rust in (True, False):
        r_f1 = ss.fdp_stepdown(
            x_f1, gamma=0.3333333333333333, block_len=1.0, hac_lags=0, n_bootstrap=99, seed=42, alpha=0.05, use_rust=use_rust
        )
        assert int(r_f1["final_k"]) == 1
        assert int(r_f1["n_rejected"]) == 2
        assert r_f1["rejected"] == [True, True, False]
        # Immediately above 1/3 (nextafter) allows continuing to k=2.
        r_f1_above = ss.fdp_stepdown(
            x_f1, gamma=float(np.nextafter(1.0 / 3.0, 1.0)), block_len=1.0, hac_lags=0, n_bootstrap=99, seed=42, alpha=0.05, use_rust=use_rust
        )
        assert int(r_f1_above["final_k"]) == 2
        assert r_f1_above["rejected"] == [True, True, True]

    # Exact rational boundary checks around 1/3, 1/2, and 0.1.
    assert reference._fdp_should_stop_exact(2, 0.3333333333333333, 1) is True
    assert reference._fdp_should_stop_exact(2, float(np.nextafter(1.0 / 3.0, 1.0)), 1) is False
    assert reference._fdp_should_stop_exact(1, 0.5, 1) is False
    assert reference._fdp_should_stop_exact(1, float(np.nextafter(0.5, 0.0)), 1) is True
    assert reference._fdp_should_stop_exact(9, 0.1, 1) is False
    assert reference._fdp_should_stop_exact(9, float(np.nextafter(0.1, 0.0)), 1) is True

    # M-01: 4-observation cancellation counterexample + scale invariance (1, 10, 2.2e-15, 1e155).
    x4 = np.array([[0.1], [-0.1], [5e-10], [0.0]], dtype=np.float64)
    mu4 = -0.081649657
    for scale in (1.0, 10.0, 2.2e-15, 1e155):
        for use_rust in (True, False):
            r4 = ss.romano_wolf_stepdown(
                x4 * scale, null_means=[mu4 * scale], block_len=1.0, hac_lags=0, n_bootstrap=19, seed=1, alpha=0.05, use_rust=use_rust
            )
            assert abs(r4["adjusted_p_values"][0] - 0.10) < 1e-15, f"scale={scale} use_rust={use_rust}: {r4['adjusted_p_values']}"
            assert r4["rejected"] == [False]

    # M-05: finite-cardinality inversion boundary across n_eff in {1, 10, 100, 500}.
    for n_eff in (1.0, 10.0, 100.0, 500.0):
        gap_at_cap = ss.sub_gaussian_bound(1.0, math.log(3.0), n_eff, use_rust=True)["bound"]
        for use_rust in (True, False):
            res_m05 = ss.adaptive_query_budget(
                n_eff=n_eff, sigma=1.0, n_queries=100, bits_per_query=8.0, hypothesis_space_size=3, target_gap=gap_at_cap, use_rust=use_rust
            )
            assert res_m05["within_target_worst_case"] is True
            assert res_m05["cardinality_cap_unbounded"] is True
            assert res_m05["max_queries_worst_case"] is None
            assert res_m05["max_queries_thresholded"] is None
            assert res_m05["max_queries_non_adaptive"] is None

    # M-07: extreme-range adaptive fixtures (no underflow to 0, no ZeroDivisionError, no inf on success).
    for use_rust in (True, False):
        sg_ext = ss.sub_gaussian_bound(1e200, 1e-200, 1e200, use_rust=use_rust)
        assert abs(sg_ext["bound"] - math.sqrt(2.0)) < 1e-12

        gam_ext = ss.sub_gamma_bound(1e300, 1.0, 1e-200, 1e200, use_rust=use_rust)
        exp_gam = math.sqrt(2.0) * 1e-50
        assert abs(gam_ext["bound"] - exp_gam) / exp_gam < 1e-12
        assert gam_ext["optimal_lambda"] is not None and math.isfinite(gam_ext["optimal_lambda"])

        sp_tiny = ss.sparse_holdout_bound(
            n_eff=1000.0, sigma=1e-200, n_queries=1000, max_triggers_b0=2, alphabet_size_q=2, use_rust=use_rust
        )
        assert abs(sp_tiny["sparse_gap"] - 1.7034470e-201) / 1.7034470e-201 < 1e-5

        # target_gap = 1e160 with c = 1.0 has finite I_max ~ 1e162 and succeeds cleanly.
        b_big_c = ss.adaptive_query_budget(
            n_eff=100.0, sigma=1.0, sub_gamma_c=1.0, n_queries=100, bits_per_query=8.0, hypothesis_space_size=1000, target_gap=1e160, use_rust=use_rust
        )
        assert math.isfinite(b_big_c["max_mutual_info_nats"]) and b_big_c["cardinality_cap_unbounded"] is True

        # target_gap = 1e160 with c = 0.0 overflows f64 I_max (~5e321): BOTH backends reject with NON_FINITE_INPUT (never return inf!).
        try:
            ss.adaptive_query_budget(
                n_eff=100.0, sigma=1.0, sub_gamma_c=0.0, n_queries=100, bits_per_query=8.0, hypothesis_space_size=1000, target_gap=1e160, use_rust=use_rust
            )
            raise AssertionError("expected NON_FINITE_INPUT for overflowing max_mutual_info_nats")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "NON_FINITE_INPUT"

    # M-08: sparse-holdout O(1) Binomial formula at T=B0=2^62 (zero panic!) + cap rejection + circular block_len=2^64.
    huge = 4_611_686_018_427_387_904
    for use_rust in (True, False):
        sp_h = ss.sparse_holdout_bound(n_eff=100.0, sigma=1.0, n_queries=huge, max_triggers_b0=huge, use_rust=use_rust)
        assert math.isfinite(sp_h["exact_transcript_mi_nats"])
        assert abs(sp_h["exact_transcript_mi_nats"] - float(huge) * math.log(3.0)) / sp_h["exact_transcript_mi_nats"] < 1e-12

        # 0 < B0 < T above MAX_SPARSE_EXACT_TRIGGERS returns structured INVALID_PARAMETER.
        try:
            ss.sparse_holdout_bound(n_eff=100.0, sigma=1.0, n_queries=huge, max_triggers_b0=2_000_000, use_rust=use_rust)
            raise AssertionError("expected INVALID_PARAMETER above streaming trigger cap")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_PARAMETER"

        # Circular block_len = 2^64 rejected identically in both backends.
        try:
            ss.bootstrap_indices(10, 1 << 64, method="circular", use_rust=use_rust)
            raise AssertionError("expected INVALID_PARAMETER for circular block_len=2^64")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_PARAMETER"

    # Direct CLI check for circular block_len = 2^64.
    code, resp = _run_cli_raw("bootstrap", '{"n_obs": 10, "method": "circular", "block_len": 18446744073709551616}')
    assert code != 0 and resp["error"]["code"] == "INVALID_PARAMETER"

    # M-09: unified validation parity for 1-row PPW matrix, hac_lags=2^64, and invalid null_means=["bad"].
    r_1row = ss.optimal_block_length([[1.0, 2.0]], use_rust=True)
    p_1row = ss.optimal_block_length([[1.0, 2.0]], use_rust=False)
    assert r_1row["median_stationary"] == 1.0 and p_1row["median_stationary"] == 1.0
    assert r_1row["median_circular"] == 1.0 and p_1row["median_circular"] == 1.0

    for use_rust in (True, False):
        try:
            ss.romano_wolf_stepdown([[1.0], [2.0], [3.0]], hac_lags=(1 << 64), n_bootstrap=10, use_rust=use_rust)
            raise AssertionError("expected INVALID_PARAMETER for hac_lags=2^64")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_PARAMETER"

        try:
            ss.romano_wolf_stepdown([[1.0], [2.0], [3.0]], null_means=["bad"], n_bootstrap=10, use_rust=use_rust)  # type: ignore[list-item]
            raise AssertionError("expected INVALID_PARAMETER for non-numeric null_means")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_PARAMETER"

    # --- Codex Re-Audit 2 counterexamples (M-01 A/B, M-05 e^40, M-07 sat/log1p, M-09 full parity) ---
    # M-01 Counterexample A (translated 4-obs): MUST return p = 0.10, reject = False across all 3 entrypoints.
    x_m01_a = [[10.1], [9.9], [10.0000000005], [10.0]]
    cfg_m01_a = dict(null_means=[9.918350343], block_len=1.0, hac_lags=0, n_bootstrap=19, seed=1, alpha=0.05)
    for use_rust in (True, False):
        r_rw = ss.romano_wolf_stepdown(x_m01_a, use_rust=use_rust, **cfg_m01_a)
        assert abs(r_rw["adjusted_p_values"][0] - 0.10) < 1e-15 and r_rw["rejected"] == [False]
        r_kf = ss.k_fwer_stepdown(x_m01_a, k=1, use_rust=use_rust, **cfg_m01_a)
        assert abs(r_kf["adjusted_k_p_values"][0] - 0.10) < 1e-15 and r_kf["rejected"] == [False]
        r_fd = ss.fdp_stepdown(x_m01_a, gamma=0.25, use_rust=use_rust, **cfg_m01_a)
        assert r_fd["n_rejected"] == 0 and r_fd["rejected"] == [False]

    # M-01 Counterexample B (8-obs HAC parity): MUST return p = 0.05, reject = True identically in BOTH backends.
    x_m01_b = np.arange(8, dtype=np.float64)[:, None]
    cfg_m01_b = dict(null_means=[1.4506098468060304], block_len=1.0, hac_lags=0, n_bootstrap=19, seed=1, alpha=0.05)
    rb_rust = ss.romano_wolf_stepdown(x_m01_b, use_rust=True, **cfg_m01_b)
    rb_py = ss.romano_wolf_stepdown(x_m01_b, use_rust=False, **cfg_m01_b)
    assert rb_rust["hac_std_errors"] == rb_py["hac_std_errors"]
    assert rb_rust["t_stats"] == rb_py["t_stats"]
    for use_rust in (True, False):
        r_rw = ss.romano_wolf_stepdown(x_m01_b, use_rust=use_rust, **cfg_m01_b)
        assert abs(r_rw["adjusted_p_values"][0] - 0.05) < 1e-15 and r_rw["rejected"] == [True]
        r_kf = ss.k_fwer_stepdown(x_m01_b, k=1, use_rust=use_rust, **cfg_m01_b)
        assert abs(r_kf["adjusted_k_p_values"][0] - 0.05) < 1e-15 and r_kf["rejected"] == [True]
        r_fd = ss.fdp_stepdown(x_m01_b, gamma=0.25, use_rust=use_rust, **cfg_m01_b)
        assert r_fd["n_rejected"] == 1 and r_fd["rejected"] == [True]

    # M-05 exact 64-bit monotone binary search at floor(e^40) = 235385266837019985.
    for use_rust in (True, False):
        r_e40 = ss.adaptive_query_budget(
            n_eff=80.0,
            sigma=1.0,
            n_queries=235385266837014981,
            bits_per_query=8.0,
            hypothesis_space_size=10**18,
            target_gap=1.0,
            use_rust=use_rust,
        )
        assert r_e40["max_queries_non_adaptive"] == 235385266837019985

    # M-07 Counterexample A: overflow-safe u64::MAX saturation without error.
    u64_max = (1 << 64) - 1
    for use_rust in (True, False):
        r_sat1 = ss.adaptive_query_budget(
            n_eff=1.0, sigma=1.0, n_queries=100, bits_per_query=1.0, target_gap=1.7e154, use_rust=use_rust
        )
        assert r_sat1["within_target_worst_case"] is True
        assert r_sat1["max_queries_worst_case"] == u64_max
        assert r_sat1["max_queries_thresholded"] == u64_max
        assert r_sat1["max_queries_non_adaptive"] == u64_max

        r_sat2 = ss.adaptive_query_budget(
            n_eff=1.0, sigma=1.0, n_queries=100, bits_per_query=1e-310, hypothesis_space_size=3, target_gap=1.0, use_rust=use_rust
        )
        assert r_sat2["max_queries_worst_case"] == u64_max

    # M-07 Counterexample B: log1p(-q) binary entropy at q = 1e-17.
    for use_rust in (True, False):
        r_ent = ss.adaptive_query_budget(
            n_eff=1.0, sigma=1.0, n_queries=10, bits_per_query=1.0, threshold_trigger_prob=1e-17, target_gap=9e-8, use_rust=use_rust
        )
        assert abs(r_ent["mutual_info_thresholded_nats"] - 4.083709376145872e-15) < 1e-28
        assert abs(r_ent["thresholded_holdout_gap"] - 9.037377248013798e-8) < 1e-20
        assert r_ent["within_target_thresholded"] is False

    # M-09: OverflowError -> INVALID_PARAMETER, huge dimensions -> INVALID_DIMENSION, extreme PPW alignment.
    for use_rust in (True, False):
        try:
            ss.romano_wolf_stepdown([[1.0], [2.0], [3.0]], null_means=[10**400], n_bootstrap=10, use_rust=use_rust)
            raise AssertionError("expected INVALID_PARAMETER for null_means=[10**400]")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_PARAMETER"

        try:
            ss.romano_wolf_stepdown([[1.0], [2.0], [3.0]], alpha=10**400, n_bootstrap=10, use_rust=use_rust)
            raise AssertionError("expected INVALID_PARAMETER for alpha=10**400")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_PARAMETER"

        try:
            ss.romano_wolf_stepdown([[1.0], [2.0], [3.0]], n_bootstrap=u64_max, use_rust=use_rust)
            raise AssertionError("expected INVALID_DIMENSION for n_bootstrap=2**64-1")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_DIMENSION"

        try:
            ss.bootstrap_indices(u64_max, 1.0, use_rust=use_rust)
            raise AssertionError("expected INVALID_DIMENSION for bootstrap_indices(2**64-1, 1)")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "INVALID_DIMENSION"

    r_ppw_tiny = ss.optimal_block_length([[1e-310], [2e-310], [3e-310], [4e-310]], use_rust=True)
    p_ppw_tiny = ss.optimal_block_length([[1e-310], [2e-310], [3e-310], [4e-310]], use_rust=False)
    assert abs(r_ppw_tiny["median_stationary"] - p_ppw_tiny["median_stationary"]) < TOL
    assert r_ppw_tiny["per_series"][0]["bandwidth_m"] == p_ppw_tiny["per_series"][0]["bandwidth_m"]

    for use_rust in (True, False):
        try:
            ss.optimal_block_length([[1e308], [-1e308], [1e308], [-1e308]], use_rust=use_rust)
            raise AssertionError("expected NON_FINITE_INPUT for 1e308 PPW spectral constant overflow")
        except ss.StationaryStepdownError as exc:
            assert exc.code == "NON_FINITE_INPUT"


def main() -> int:
    tests = [
        test_rust_binary_present,
        test_literal_prng_and_bootstrap_golden_vectors,
        test_differential_stationary_bootstrap_indices,
        test_differential_circular_block_bootstrap_indices,
        test_differential_optimal_block_length,
        test_differential_romano_wolf_stepdown,
        test_differential_k_fwer_and_fdp,
        test_differential_adaptive_bounds_budgets_and_sparse_holdout,
        test_codex_p0_p1_regressions,
        test_codex_reaudit_counterexamples,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(tests)} differential & regression test suites passed (tolerance < {TOL:.0e}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
