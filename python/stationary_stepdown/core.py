"""Python wrapper invoking the compiled Rust `stationary-stepdown` release binary
over JSON stdin/stdout when available, with unified pre-dispatch input validation
and transparent fallback to the pure-NumPy reference implementation.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from . import reference

U64_MAX = (1 << 64) - 1
MAX_BOOTSTRAP_INDEX_ELEMENTS = 100_000_000
MAX_BOOTSTRAP_STAT_ELEMENTS = 100_000_000


class StationaryStepdownError(RuntimeError):
    """Structured error raised when validation or the Rust CLI rejects an input."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def find_rust_binary(explicit_path: Optional[str | Path] = None) -> Optional[Path]:
    """Locates the compiled `stationary-stepdown` binary if present.

    Search order:
    1. `explicit_path` if supplied;
    2. `STATIONARY_STEPDOWN_BIN` environment variable;
    3. Package-local `target/release/stationary-stepdown(.exe)` then `target/debug/...`;
    4. `stationary-stepdown` on system `PATH`.

    Set `STATIONARY_STEPDOWN_FORCE_FALLBACK=1` to bypass binary discovery and force
    the pure-NumPy implementation.
    """
    if os.environ.get("STATIONARY_STEPDOWN_FORCE_FALLBACK") == "1" and explicit_path is None:
        return None

    candidates = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))

    env_path = os.environ.get("STATIONARY_STEPDOWN_BIN")
    if env_path:
        candidates.append(Path(env_path))

    pkg_root = Path(__file__).resolve().parents[2]
    exe_name = "stationary-stepdown.exe" if os.name == "nt" else "stationary-stepdown"
    candidates.append(pkg_root / "target" / "release" / exe_name)
    candidates.append(pkg_root / "target" / "debug" / exe_name)

    which_bin = shutil.which("stationary-stepdown")
    if which_bin:
        candidates.append(Path(which_bin))

    for path in candidates:
        if path.is_file():
            return path
    return None


def _require_int(name: str, val: Any, *, min_val: int = 0, max_val: Optional[int] = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise StationaryStepdownError(
            "INVALID_PARAMETER", f"`{name}` must be an exact integer, got {val!r}"
        )
    iv = int(val)
    if iv < min_val or (max_val is not None and iv > max_val):
        hi = "inf" if max_val is None else str(max_val)
        raise StationaryStepdownError(
            "INVALID_PARAMETER", f"`{name}` must lie in [{min_val}, {hi}], got {iv}"
        )
    return iv


def _require_finite_float(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise StationaryStepdownError(
            "INVALID_PARAMETER", f"`{name}` must be a real number, got {val!r}"
        )
    try:
        fv = float(val)
    except OverflowError as exc:
        raise StationaryStepdownError(
            "INVALID_PARAMETER", f"`{name}` overflows finite float64: {exc}"
        ) from exc
    if not math.isfinite(fv):
        raise StationaryStepdownError("NON_FINITE_INPUT", f"`{name}` must be finite")
    return fv


def _validate_matrix(data: Sequence[Sequence[float]] | np.ndarray, *, min_obs: int = 2) -> np.ndarray:
    try:
        arr = np.asarray(data, dtype=np.float64)
    except OverflowError as exc:
        raise StationaryStepdownError(
            "INVALID_PARAMETER", f"data contains value overflowing float64: {exc}"
        ) from exc
    except (ValueError, TypeError) as exc:
        raise StationaryStepdownError("INVALID_DIMENSION", f"invalid data matrix: {exc}") from exc
    if arr.ndim != 2:
        raise StationaryStepdownError("INVALID_DIMENSION", "data must be a 2D array")
    if arr.shape[0] < min_obs or arr.shape[1] < 1:
        raise StationaryStepdownError(
            "INVALID_DIMENSION", f"data must have shape (>= {min_obs}, >= 1), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise StationaryStepdownError("NON_FINITE_INPUT", "data contains NaN or Inf")
    return arr


def _validate_stepdown_args(
    arr: np.ndarray,
    *,
    null_means: Optional[Sequence[float]],
    alternative: str,
    method: str,
    block_len: Optional[float],
    hac_lags: Optional[int],
    n_bootstrap: int,
    seed: int,
    alpha: float,
    studentize_bootstrap: bool,
    max_subsets: Optional[int] = None,
    k_step_mode: Optional[str] = None,
) -> Dict[str, Any]:
    n, m = arr.shape
    nm_list: Optional[list] = None
    if null_means is not None:
        try:
            nm_arr = np.asarray(null_means, dtype=np.float64)
        except (ValueError, TypeError, OverflowError) as exc:
            raise StationaryStepdownError(
                "INVALID_PARAMETER", f"invalid null_means: {exc}"
            ) from exc
        if nm_arr.ndim != 1 or nm_arr.shape[0] != m:
            raise StationaryStepdownError(
                "INVALID_DIMENSION",
                f"null_means length {nm_arr.shape} does not match n_hypotheses {m}",
            )
        if not np.all(np.isfinite(nm_arr)):
            raise StationaryStepdownError("NON_FINITE_INPUT", "null_means contains NaN or Inf")
        nm_list = nm_arr.tolist()

    if alternative not in ("greater", "two_sided"):
        raise StationaryStepdownError(
            "INVALID_PARAMETER", f"alternative must be 'greater' or 'two_sided', got {alternative!r}"
        )
    if method not in ("stationary", "circular"):
        raise StationaryStepdownError(
            "INVALID_PARAMETER", f"method must be 'stationary' or 'circular', got {method!r}"
        )

    bl_out: Optional[int | float]
    if method == "stationary":
        if block_len is None:
            bl_out = None
        else:
            bl_f = _require_finite_float("block_len", block_len)
            if bl_f < 1.0:
                raise StationaryStepdownError("INVALID_PARAMETER", "block_len must be >= 1.0")
            bl_out = bl_f
    else:
        if block_len is None:
            raise StationaryStepdownError(
                "INVALID_PARAMETER", "circular bootstrap requires explicit integer block_len"
            )
        bl_i = _require_int("block_len", block_len, min_val=1, max_val=U64_MAX)
        if bl_i >= n:
            raise StationaryStepdownError(
                "INVALID_PARAMETER",
                f"circular block bootstrap inference requires block_len < n_obs ({n}), got {bl_i}",
            )
        bl_out = bl_i

    lags_out = None if hac_lags is None else _require_int("hac_lags", hac_lags, min_val=0, max_val=U64_MAX)
    n_boot = _require_int("n_bootstrap", n_bootstrap, min_val=1, max_val=U64_MAX)
    if n_boot * m > MAX_BOOTSTRAP_STAT_ELEMENTS:
        raise StationaryStepdownError(
            "INVALID_DIMENSION",
            f"requested {n_boot * m} bootstrap statistics exceeds limit {MAX_BOOTSTRAP_STAT_ELEMENTS}",
        )
    seed_u64 = _require_int("seed", seed, min_val=0, max_val=U64_MAX)
    alpha_f = _require_finite_float("alpha", alpha)
    if alpha_f <= 0.0 or alpha_f >= 1.0:
        raise StationaryStepdownError("INVALID_PARAMETER", "alpha must lie strictly in (0, 1)")
    if not isinstance(studentize_bootstrap, bool):
        raise StationaryStepdownError("INVALID_PARAMETER", "studentize_bootstrap must be a bool")

    validated: Dict[str, Any] = {
        "null_means": nm_list,
        "alternative": alternative,
        "method": method,
        "block_len": bl_out,
        "hac_lags": lags_out,
        "n_bootstrap": n_boot,
        "seed": seed_u64,
        "alpha": alpha_f,
        "studentize_bootstrap": studentize_bootstrap,
    }
    if max_subsets is not None:
        validated["max_subsets"] = _require_int("max_subsets", max_subsets, min_val=0, max_val=U64_MAX)
    if k_step_mode is not None:
        if k_step_mode not in ("auto", "exact", "envelope"):
            raise StationaryStepdownError(
                "INVALID_PARAMETER",
                f"k_step_mode must be 'auto', 'exact', or 'envelope', got {k_step_mode!r}",
            )
        validated["k_step_mode"] = k_step_mode
    return validated


def _wrap_fallback(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        msg = str(exc)
        if "zero HAC variance" in msg:
            raise StationaryStepdownError("ZERO_VARIANCE", msg) from exc
        if "NaN" in msg or "Inf" in msg or "finite" in msg or "overflow" in msg or isinstance(exc, OverflowError):
            raise StationaryStepdownError("NON_FINITE_INPUT", msg) from exc
        raise StationaryStepdownError("INVALID_PARAMETER", msg) from exc


def _call_rust_cli(
    command: str,
    payload: Dict[str, Any],
    binary_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    exe = find_rust_binary(binary_path)
    if exe is None:
        raise FileNotFoundError("compiled stationary-stepdown Rust binary not found")

    encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
    proc = subprocess.run(
        [str(exe), command],
        input=encoded,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    stdout_text = proc.stdout.decode("utf-8", errors="replace").strip()
    if not stdout_text:
        stderr_text = proc.stderr.decode("utf-8", errors="replace").strip()
        raise StationaryStepdownError(
            "CLI_EXECUTION_ERROR",
            f"binary exited with code {proc.returncode}: {stderr_text}",
        )
    resp = json.loads(stdout_text)
    if not resp.get("ok", False):
        err = resp.get("error", {})
        raise StationaryStepdownError(
            str(err.get("code", "UNKNOWN_ERROR")),
            str(err.get("message", "unknown CLI error")),
        )
    return resp


def bootstrap_indices(
    n_obs: int,
    block_len: float,
    *,
    n_bootstrap: int = 1,
    method: str = "stationary",
    seed: int = 42,
    use_rust: bool = True,
    binary_path: Optional[str | Path] = None,
) -> np.ndarray:
    """Generates Stationary or Circular Block Bootstrap index matrix of shape `(n_bootstrap, n_obs)`."""
    n_int = _require_int("n_obs", n_obs, min_val=1, max_val=U64_MAX)
    n_boot = _require_int("n_bootstrap", n_bootstrap, min_val=1, max_val=U64_MAX)
    if n_int * n_boot > MAX_BOOTSTRAP_INDEX_ELEMENTS:
        raise StationaryStepdownError(
            "INVALID_DIMENSION",
            f"requested {n_int * n_boot} bootstrap indices exceeds limit {MAX_BOOTSTRAP_INDEX_ELEMENTS}",
        )
    seed_u64 = _require_int("seed", seed, min_val=0, max_val=U64_MAX)
    if method not in ("stationary", "circular"):
        raise StationaryStepdownError(
            "INVALID_PARAMETER", f"method must be 'stationary' or 'circular', got {method!r}"
        )
    if method == "stationary":
        bl_val: int | float = _require_finite_float("block_len", block_len)
        if bl_val < 1.0:
            raise StationaryStepdownError("INVALID_PARAMETER", "block_len must be >= 1.0")
    else:
        bl_val = _require_int("block_len", block_len, min_val=1, max_val=U64_MAX)

    if use_rust and find_rust_binary(binary_path) is not None:
        resp = _call_rust_cli(
            "bootstrap",
            {
                "n_obs": n_int,
                "n_bootstrap": n_boot,
                "method": method,
                "block_len": bl_val,
                "seed": seed_u64,
            },
            binary_path=binary_path,
        )
        return np.asarray(resp["indices"], dtype=np.int64)

    def _run_py_bootstrap() -> np.ndarray:
        prng = reference.Xoshiro256StarStar(seed_u64)
        rows = []
        for _ in range(n_boot):
            if method == "stationary":
                rows.append(reference.stationary_bootstrap_indices(n_int, float(bl_val), prng))
            else:
                rows.append(reference.circular_block_bootstrap_indices(n_int, int(bl_val), prng))
        return np.vstack(rows)

    return _wrap_fallback(_run_py_bootstrap)


def optimal_block_length(
    data: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
    *,
    use_rust: bool = True,
    binary_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Politis-White (2004, footnote 3) / Patton-Politis-White (2009) automatic block-length estimator."""
    try:
        arr = np.asarray(data, dtype=np.float64)
    except OverflowError as exc:
        raise StationaryStepdownError(
            "INVALID_PARAMETER", f"input contains value overflowing float64: {exc}"
        ) from exc
    except (ValueError, TypeError) as exc:
        raise StationaryStepdownError("INVALID_DIMENSION", f"invalid input: {exc}") from exc
    if arr.ndim not in (1, 2) or arr.size == 0:
        raise StationaryStepdownError("INVALID_DIMENSION", "input must be a non-empty 1D or 2D array")
    if not np.all(np.isfinite(arr)):
        raise StationaryStepdownError("NON_FINITE_INPUT", "input contains NaN or Inf")

    if use_rust and find_rust_binary(binary_path) is not None:
        payload = {"series": arr.tolist()} if arr.ndim == 1 else {"data": arr.tolist()}
        return _call_rust_cli("block-length", payload, binary_path=binary_path)

    if arr.ndim == 1:
        return _wrap_fallback(reference.optimal_block_length, arr)
    return _wrap_fallback(reference.optimal_block_length_matrix, arr)


def romano_wolf_stepdown(
    data: Sequence[Sequence[float]] | np.ndarray,
    *,
    null_means: Optional[Sequence[float]] = None,
    alternative: str = "greater",
    method: str = "stationary",
    block_len: Optional[float] = None,
    hac_lags: Optional[int] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
    studentize_bootstrap: bool = True,
    use_rust: bool = True,
    binary_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Romano-Wolf (2005, 2016) Stepdown FWER adjusted p-values and rejection decisions."""
    arr = _validate_matrix(data, min_obs=2)
    args = _validate_stepdown_args(
        arr,
        null_means=null_means,
        alternative=alternative,
        method=method,
        block_len=block_len,
        hac_lags=hac_lags,
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        studentize_bootstrap=studentize_bootstrap,
    )
    if use_rust and find_rust_binary(binary_path) is not None:
        payload = {"data": arr.tolist(), **args}
        return _call_rust_cli("stepdown", payload, binary_path=binary_path)

    return _wrap_fallback(reference.romano_wolf_stepdown, arr, **args)


def k_fwer_stepdown(
    data: Sequence[Sequence[float]] | np.ndarray,
    k: int,
    *,
    null_means: Optional[Sequence[float]] = None,
    alternative: str = "greater",
    method: str = "stationary",
    block_len: Optional[float] = None,
    hac_lags: Optional[int] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
    studentize_bootstrap: bool = True,
    max_subsets: int = 500,
    k_step_mode: str = "auto",
    use_rust: bool = True,
    binary_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Lehmann-Romano (2005) / Romano-Wolf (2007) k-FWER StepM control."""
    arr = _validate_matrix(data, min_obs=2)
    k_int = _require_int("k", k, min_val=1, max_val=arr.shape[1])
    args = _validate_stepdown_args(
        arr,
        null_means=null_means,
        alternative=alternative,
        method=method,
        block_len=block_len,
        hac_lags=hac_lags,
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        studentize_bootstrap=studentize_bootstrap,
        max_subsets=max_subsets,
        k_step_mode=k_step_mode,
    )
    if use_rust and find_rust_binary(binary_path) is not None:
        payload = {"data": arr.tolist(), "k": k_int, **args}
        return _call_rust_cli("k-fwer", payload, binary_path=binary_path)

    return _wrap_fallback(reference.k_fwer_stepdown, arr, k=k_int, **args)


def fdp_stepdown(
    data: Sequence[Sequence[float]] | np.ndarray,
    gamma: float,
    *,
    null_means: Optional[Sequence[float]] = None,
    alternative: str = "greater",
    method: str = "stationary",
    block_len: Optional[float] = None,
    hac_lags: Optional[int] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
    studentize_bootstrap: bool = True,
    max_subsets: int = 500,
    k_step_mode: str = "auto",
    use_rust: bool = True,
    binary_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Romano-Wolf (2007) Algorithm 4.1 FDP-StepM targeting asymptotic FDP control
    limsup_{n->inf} P(FDP > gamma) <= alpha under stationary mixing conditions."""
    arr = _validate_matrix(data, min_obs=2)
    gamma_f = _require_finite_float("gamma", gamma)
    if gamma_f <= 0.0 or gamma_f >= 1.0:
        raise StationaryStepdownError("INVALID_PARAMETER", "gamma must lie strictly in (0, 1)")
    args = _validate_stepdown_args(
        arr,
        null_means=null_means,
        alternative=alternative,
        method=method,
        block_len=block_len,
        hac_lags=hac_lags,
        n_bootstrap=n_bootstrap,
        seed=seed,
        alpha=alpha,
        studentize_bootstrap=studentize_bootstrap,
        max_subsets=max_subsets,
        k_step_mode=k_step_mode,
    )
    if use_rust and find_rust_binary(binary_path) is not None:
        payload = {"data": arr.tolist(), "gamma": gamma_f, **args}
        return _call_rust_cli("fdp", payload, binary_path=binary_path)

    return _wrap_fallback(reference.fdp_stepdown, arr, gamma=gamma_f, **args)


def sub_gaussian_bound(
    sigma: float,
    mutual_info_nats: float,
    n_eff: float,
    *,
    use_rust: bool = True,
    binary_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Generic sub-Gaussian MI generalization bound: sigma * sqrt(2 I / n_eff)."""
    s_f = _require_finite_float("sigma", sigma)
    mi_f = _require_finite_float("mutual_info_nats", mutual_info_nats)
    n_f = _require_finite_float("n_eff", n_eff)
    if s_f < 0.0 or mi_f < 0.0 or n_f <= 0.0:
        raise StationaryStepdownError("INVALID_PARAMETER", "sigma >= 0, mutual_info_nats >= 0, n_eff > 0 required")
    if use_rust and find_rust_binary(binary_path) is not None:
        return _call_rust_cli(
            "adaptive-bound",
            {"tail": "sub_gaussian", "sigma": s_f, "mutual_info_nats": mi_f, "n_eff": n_f},
            binary_path=binary_path,
        )
    return _wrap_fallback(reference.sub_gaussian_bound, s_f, mi_f, n_f)


def sub_gamma_bound(
    nu: float,
    c: float,
    mutual_info_nats: float,
    n_eff: float,
    *,
    use_rust: bool = True,
    binary_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Generic sub-Gamma MI generalization bound: sqrt(2 nu I / n_eff) + c I / n_eff."""
    nu_f = _require_finite_float("nu", nu)
    c_f = _require_finite_float("c", c)
    mi_f = _require_finite_float("mutual_info_nats", mutual_info_nats)
    n_f = _require_finite_float("n_eff", n_eff)
    if nu_f < 0.0 or c_f < 0.0 or mi_f < 0.0 or n_f <= 0.0:
        raise StationaryStepdownError("INVALID_PARAMETER", "nu >= 0, c >= 0, mutual_info_nats >= 0, n_eff > 0 required")
    if use_rust and find_rust_binary(binary_path) is not None:
        return _call_rust_cli(
            "adaptive-bound",
            {"tail": "sub_gamma", "nu": nu_f, "c": c_f, "mutual_info_nats": mi_f, "n_eff": n_f},
            binary_path=binary_path,
        )
    return _wrap_fallback(reference.sub_gamma_bound, nu_f, c_f, mi_f, n_f)


def adaptive_query_budget(
    *,
    n_eff: float,
    sigma: float,
    n_queries: int,
    bits_per_query: float,
    target_gap: float,
    sub_gamma_c: float = 0.0,
    hypothesis_space_size: Optional[int] = None,
    threshold_trigger_prob: float = 0.05,
    use_rust: bool = True,
    binary_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Sequential adaptive query generalization bounds and maximum feasible query budgets."""
    n_f = _require_finite_float("n_eff", n_eff)
    s_f = _require_finite_float("sigma", sigma)
    c_f = _require_finite_float("sub_gamma_c", sub_gamma_c)
    t_i = _require_int("n_queries", n_queries, min_val=1, max_val=U64_MAX)
    b_f = _require_finite_float("bits_per_query", bits_per_query)
    g_f = _require_finite_float("target_gap", target_gap)
    q_f = _require_finite_float("threshold_trigger_prob", threshold_trigger_prob)
    m_i = None if hypothesis_space_size is None else _require_int("hypothesis_space_size", hypothesis_space_size, min_val=1, max_val=U64_MAX)

    if n_f <= 0.0 or s_f <= 0.0 or c_f < 0.0 or b_f < 0.0 or g_f <= 0.0 or q_f <= 0.0 or q_f > 1.0:
        raise StationaryStepdownError("INVALID_PARAMETER", "out-of-domain parameter for adaptive_query_budget")

    payload = {
        "n_eff": n_f,
        "sigma": s_f,
        "sub_gamma_c": c_f,
        "n_queries": t_i,
        "bits_per_query": b_f,
        "hypothesis_space_size": m_i,
        "target_gap": g_f,
        "threshold_trigger_prob": q_f,
    }
    if use_rust and find_rust_binary(binary_path) is not None:
        return _call_rust_cli("adaptive-budget", payload, binary_path=binary_path)
    return _wrap_fallback(reference.adaptive_query_budget, **payload)


def sparse_holdout_bound(
    *,
    n_eff: float,
    sigma: float,
    n_queries: int,
    max_triggers_b0: int,
    alphabet_size_q: int = 2,
    sub_gamma_c: float = 0.0,
    hypothesis_space_size: Optional[int] = None,
    use_rust: bool = True,
    binary_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Sparse trigger-count-capped reusable-holdout transcript MI bound (TC-WP-2026-01 Prop. 3.5)."""
    n_f = _require_finite_float("n_eff", n_eff)
    s_f = _require_finite_float("sigma", sigma)
    c_f = _require_finite_float("sub_gamma_c", sub_gamma_c)
    t_i = _require_int("n_queries", n_queries, min_val=1, max_val=U64_MAX)
    b0_i = _require_int("max_triggers_b0", max_triggers_b0, min_val=0, max_val=U64_MAX)
    q_i = _require_int("alphabet_size_q", alphabet_size_q, min_val=1, max_val=U64_MAX)
    m_i = None if hypothesis_space_size is None else _require_int("hypothesis_space_size", hypothesis_space_size, min_val=1, max_val=U64_MAX)

    if n_f <= 0.0 or s_f <= 0.0 or c_f < 0.0:
        raise StationaryStepdownError("INVALID_PARAMETER", "out-of-domain parameter for sparse_holdout_bound")

    payload = {
        "n_eff": n_f,
        "sigma": s_f,
        "sub_gamma_c": c_f,
        "n_queries": t_i,
        "max_triggers_b0": b0_i,
        "alphabet_size_q": q_i,
        "hypothesis_space_size": m_i,
    }
    if use_rust and find_rust_binary(binary_path) is not None:
        return _call_rust_cli("sparse-holdout", payload, binary_path=binary_path)
    return _wrap_fallback(reference.sparse_holdout_bound, **payload)
