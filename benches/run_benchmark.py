"""Reproducible performance benchmark comparing the compiled Rust `stationary-stepdown`
release binary against the pure-Python/NumPy reference oracle and an idiomatic
vectorized NumPy PCG64 baseline on n=1000, m=50, B=2000.

Saves verified benchmark metrics to `benches/benchmark_results.json` with zero host paths.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import stationary_stepdown as ss
from stationary_stepdown import reference


def simulate_workload(n_obs: int, n_hypotheses: int, rho: float, seed: int) -> np.ndarray:
    """Generates a dependent AR(1) Student-t5 matrix with 5 true alternatives and m-5 nulls."""
    rng = np.random.default_rng(seed)
    eps = rng.standard_t(df=5.0, size=(n_obs, n_hypotheses)) / math.sqrt(5.0 / 3.0)
    x = np.empty((n_obs, n_hypotheses), dtype=np.float64)
    scale = math.sqrt(1.0 - rho * rho)
    x[0] = eps[0]
    for t in range(1, n_obs):
        x[t] = rho * x[t - 1] + scale * eps[t]
    mus = np.zeros(n_hypotheses, dtype=np.float64)
    mus[:5] = np.array([0.22, 0.18, 0.15, 0.12, 0.10])
    return x + mus[None, :]


def _fast_bartlett_lrv_matrix(centered: np.ndarray, lags: int) -> np.ndarray:
    """Standard binary64 NumPy einsum Bartlett LRV used by the idiomatic PCG64 baseline."""
    n = float(centered.shape[0])
    gamma0 = np.einsum("ij,ij->j", centered, centered) / n
    if lags == 0:
        return np.maximum(gamma0, 0.0)
    omega_sq = gamma0.copy()
    denom = float(lags + 1)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / denom
        omega_sq += 2.0 * w * (np.einsum("ij,ij->j", centered[:-lag], centered[lag:]) / n)
    return np.maximum(omega_sq, 0.0)


def vectorized_numpy_pcg64_stepdown(
    arr: np.ndarray,
    block_len: float,
    hac_lags: int,
    n_bootstrap: int,
    seed: int,
) -> np.ndarray:
    """Idiomatic vectorized NumPy implementation using NumPy's C-level PCG64 generator
    so comparison does not penalize NumPy for pure-Python PRNG loops.
    """
    n, m = arr.shape
    rng = np.random.default_rng(seed)
    means = np.mean(arr, axis=0)
    centered = arr - means
    omega_sq = _fast_bartlett_lrv_matrix(centered, hac_lags)
    omegas = np.sqrt(omega_sq)
    sqrt_n = math.sqrt(n)
    t_stats = sqrt_n * means / omegas
    order = np.argsort(-t_stats, kind="mergesort")

    p = 1.0 / block_len
    boot_stats = np.empty((n_bootstrap, m), dtype=np.float64)
    for b in range(n_bootstrap):
        restarts = rng.random(n) < p
        restarts[0] = True
        starts = rng.integers(0, n, size=n)
        # Vectorized block-index expansion via cumulative run lengths.
        run_id = np.cumsum(restarts) - 1
        restart_positions = np.flatnonzero(restarts)
        block_starts = starts[restart_positions]
        offsets = np.arange(n) - restart_positions[run_id]
        idx = (block_starts[run_id] + offsets) % n

        xb = arr[idx]
        mean_b = np.mean(xb, axis=0)
        eb = xb - mean_b
        om_b_sq = _fast_bartlett_lrv_matrix(eb, hac_lags)
        boot_stats[b] = sqrt_n * (mean_b - means) / np.sqrt(np.maximum(om_b_sq, 1e-30))

    ordered_boot = boot_stats[:, order]
    suffix_max = np.maximum.accumulate(ordered_boot[:, ::-1], axis=1)[:, ::-1]
    ordered_stats = t_stats[order]
    p_tilde = (1.0 + np.sum(suffix_max >= ordered_stats[None, :], axis=0)) / float(n_bootstrap + 1)
    p_adj_ord = np.maximum.accumulate(p_tilde)
    p_adj = np.empty(m, dtype=np.float64)
    p_adj[order] = p_adj_ord
    return p_adj


def run_benchmark() -> Dict[str, object]:
    n_obs = 1000
    n_hypotheses = 50
    n_bootstrap = 2000
    block_len = 10.0
    hac_lags = 6
    seed = 20261224
    alpha = 0.05
    n_rust_runs = 5
    n_py_runs = 3

    exe = ss.find_rust_binary()
    if exe is None:
        raise RuntimeError("Compiled Rust release binary not found. Run `cargo build --release` first.")
    binary_sha256 = hashlib.sha256(exe.read_bytes()).hexdigest()
    generated_at_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    data = simulate_workload(n_obs, n_hypotheses, rho=0.5, seed=seed)

    # Warmup Rust binary once
    rust_warm = ss.romano_wolf_stepdown(
        data,
        alternative="greater",
        method="stationary",
        block_len=block_len,
        hac_lags=hac_lags,
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        use_rust=True,
    )

    rust_compute_ms_runs: List[float] = []
    rust_e2e_ms_runs: List[float] = []
    rust_last = rust_warm
    for _ in range(n_rust_runs):
        t0 = time.perf_counter()
        rust_last = ss.romano_wolf_stepdown(
            data,
            alternative="greater",
            method="stationary",
            block_len=block_len,
            hac_lags=hac_lags,
            n_bootstrap=n_bootstrap,
            seed=seed,
            alpha=alpha,
            use_rust=True,
        )
        t1 = time.perf_counter()
        rust_e2e_ms_runs.append((t1 - t0) * 1000.0)
        rust_compute_ms_runs.append(float(rust_last["compute_ms"]))

    py_ref_ms_runs: List[float] = []
    py_ref_last = None
    for _ in range(n_py_runs):
        t0 = time.perf_counter()
        py_ref_last = reference.romano_wolf_stepdown(
            data,
            alternative="greater",
            method="stationary",
            block_len=block_len,
            hac_lags=hac_lags,
            n_bootstrap=n_bootstrap,
            seed=seed,
            alpha=alpha,
        )
        t1 = time.perf_counter()
        py_ref_ms_runs.append((t1 - t0) * 1000.0)

    np_vec_ms_runs: List[float] = []
    for _ in range(n_py_runs):
        t0 = time.perf_counter()
        _ = vectorized_numpy_pcg64_stepdown(data, block_len, hac_lags, n_bootstrap, seed)
        t1 = time.perf_counter()
        np_vec_ms_runs.append((t1 - t0) * 1000.0)

    # Differential verification on the exact benchmark workload!
    assert py_ref_last is not None
    max_abs_diff = float(
        np.max(
            np.abs(
                np.asarray(rust_last["adjusted_p_values"], dtype=np.float64)
                - np.asarray(py_ref_last["adjusted_p_values"], dtype=np.float64)
            )
        )
    )
    assert max_abs_diff < 1e-10, f"Benchmark differential mismatch: {max_abs_diff}"

    rust_compute_med = statistics.median(rust_compute_ms_runs)
    rust_e2e_med = statistics.median(rust_e2e_ms_runs)
    py_ref_med = statistics.median(py_ref_ms_runs)
    np_vec_med = statistics.median(np_vec_ms_runs)

    results = {
        "package": "stationary-stepdown",
        "version": ss.__version__,
        "generated_at_utc": generated_at_utc,
        "binary_sha256": binary_sha256,
        "workload": {
            "n_obs": n_obs,
            "n_hypotheses": n_hypotheses,
            "n_bootstrap": n_bootstrap,
            "method": "stationary",
            "block_len": block_len,
            "hac_lags": hac_lags,
            "alternative": "greater",
            "studentize_bootstrap": True,
            "seed": seed,
            "alpha": alpha,
            "ar1_rho": 0.5,
            "innovations": "student_t_df5_unit_variance",
        },
        "environment": {
            "os": platform.system(),
            "architecture": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "timings_ms": {
            "rust_compute_median_ms": round(rust_compute_med, 3),
            "rust_compute_runs_ms": [round(x, 3) for x in rust_compute_ms_runs],
            "rust_cli_end_to_end_median_ms": round(rust_e2e_med, 3),
            "rust_cli_end_to_end_runs_ms": [round(x, 3) for x in rust_e2e_ms_runs],
            "numpy_reference_median_ms": round(py_ref_med, 3),
            "numpy_reference_runs_ms": [round(x, 3) for x in py_ref_ms_runs],
            "numpy_vectorized_pcg64_median_ms": round(np_vec_med, 3),
            "numpy_vectorized_pcg64_runs_ms": [round(x, 3) for x in np_vec_ms_runs],
        },
        "speedup": {
            "rust_compute_vs_numpy_reference": round(py_ref_med / rust_compute_med, 2),
            "rust_compute_vs_numpy_vectorized_pcg64": round(np_vec_med / rust_compute_med, 2),
            "rust_cli_e2e_vs_numpy_reference": round(py_ref_med / rust_e2e_med, 2),
            "rust_cli_e2e_vs_numpy_vectorized_pcg64": round(np_vec_med / rust_e2e_med, 2),
        },
        "verification": {
            "max_abs_diff_adjusted_p_values": max_abs_diff,
            "exact_rejection_match": rust_last["rejected"] == py_ref_last["rejected"],
            "n_rejected_at_alpha": sum(1 for r in rust_last["rejected"] if r),
        },
    }

    out_path = REPO_ROOT / "benches" / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("=== stationary-stepdown Benchmark (n=1000, m=50, B=2000) ===")
    print(f"Rust release compute (median):         {rust_compute_med:8.2f} ms")
    print(f"Rust CLI end-to-end JSON (median):     {rust_e2e_med:8.2f} ms")
    print(f"NumPy vectorized PCG64 (median):       {np_vec_med:8.2f} ms")
    print(f"Python/NumPy exact reference (median): {py_ref_med:8.2f} ms")
    print(
        f"Speedup (Rust compute vs NumPy ref):   {results['speedup']['rust_compute_vs_numpy_reference']:.2f}x"
    )
    print(
        f"Speedup (Rust compute vs NumPy PCG64): {results['speedup']['rust_compute_vs_numpy_vectorized_pcg64']:.2f}x"
    )
    print(
        f"Speedup (Rust CLI E2E vs NumPy ref):   {results['speedup']['rust_cli_e2e_vs_numpy_reference']:.2f}x"
    )
    print(f"Max |p_adj_rust - p_adj_ref|:          {max_abs_diff:.3e}")
    print(f"Saved: benches/benchmark_results.json")
    return results


if __name__ == "__main__":
    run_benchmark()
