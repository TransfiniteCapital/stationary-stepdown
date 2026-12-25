"""Independent pure-Python / NumPy reference implementation for `stationary-stepdown`.

Implements the exact deterministic PRNG (`SplitMix64` + `Xoshiro256StarStar`), shared
Neumaier compensated accumulation, exact rational FDP stopping, range-safe adaptive
bounds, and all statistical procedures for cross-language differential verification
and fallback execution.
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

MASK64 = (1 << 64) - 1
TWO_POW_64 = 1 << 64
SCALE_F64 = 1.0 / float(1 << 53)
LN_2 = math.log(2.0)
LN2_DD = (0.6931471805599453, 2.3190468138462996e-17)
VELTKAMP_SPLIT = 134217729.0  # 2^27 + 1
MAX_SPARSE_EXACT_TRIGGERS = 1_000_000


def _rotl64(x: int, k: int) -> int:
    return ((x << k) & MASK64) | (x >> (64 - k))


def _check_u64_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an exact integer in [0, 2^64 - 1]")
    s = int(seed)
    if s < 0 or s > MASK64:
        raise ValueError(f"seed must lie in [0, 2^64 - 1], got {s}")
    return s


def _two_sum(a: Any, b: Any) -> Tuple[Any, Any]:
    """Knuth's error-free TwoSum matching Rust `two_sum` bit-for-bit."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _quick_two_sum(a: Any, b: Any) -> Tuple[Any, Any]:
    s = a + b
    e = b - (s - a)
    return s, e


def _veltkamp_split(a: Any) -> Tuple[Any, Any]:
    c = VELTKAMP_SPLIT * a
    hi = c - (c - a)
    lo = a - hi
    return hi, lo


def _two_prod_unit(a: Any, b: Any) -> Tuple[Any, Any]:
    """Non-FMA Dekker-Veltkamp TwoProd for unit-bounded values `|a|, |b| <= 1.0`."""
    p = a * b
    a_hi, a_lo = _veltkamp_split(a)
    b_hi, b_lo = _veltkamp_split(b)
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err


def _two_prod(a: Any, b: Any) -> Tuple[Any, Any]:
    """Overflow-safe non-FMA Dekker-Veltkamp TwoProd matching Rust `two_prod` bit-for-bit."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a_arr = np.asarray(a, dtype=np.float64)
        b_arr = np.asarray(b, dtype=np.float64)
        a_big = np.abs(a_arr) > 1e290
        b_big = np.abs(b_arr) > 1e290
        if np.any(a_big) or np.any(b_big):
            a_s = np.where(a_big, np.ldexp(a_arr, -54), a_arr)
            b_s = np.where(b_big, np.ldexp(b_arr, -54), b_arr)
            p, err = _two_prod_unit(a_s, b_s)
            sh = np.where(a_big, 54, 0) + np.where(b_big, 54, 0)
            return np.ldexp(p, sh), np.ldexp(err, sh)
        return _two_prod_unit(a_arr, b_arr)
    sh = 0
    if abs(a) > 1e290:
        a = math.ldexp(a, -54)
        sh += 54
    if abs(b) > 1e290:
        b = math.ldexp(b, -54)
        sh += 54
    p, err = _two_prod_unit(a, b)
    if sh != 0:
        return math.ldexp(p, sh), math.ldexp(err, sh)
    return p, err


def _dd_add(a_hi: Any, a_lo: Any, b_hi: Any, b_lo: Any) -> Tuple[Any, Any]:
    s_hi, s_lo = _two_sum(a_hi, b_hi)
    t_hi, t_lo = _two_sum(a_lo, b_lo)
    s_hi, s_lo = _quick_two_sum(s_hi, s_lo + t_hi)
    return _quick_two_sum(s_hi, s_lo + t_lo)


def _dd_mul_f64(a_hi: Any, a_lo: Any, b: Any) -> Tuple[Any, Any]:
    p_hi, p_lo = _two_prod(a_hi, b)
    return _quick_two_sum(p_hi, p_lo + a_lo * b)


def _dd_mul(a_hi: Any, a_lo: Any, b_hi: Any, b_lo: Any) -> Tuple[Any, Any]:
    p_hi, p_lo = _two_prod(a_hi, b_hi)
    return _quick_two_sum(p_hi, p_lo + (a_hi * b_lo + a_lo * b_hi))


def _dd_div_f64(a_hi: Any, a_lo: Any, d: Any) -> Tuple[Any, Any]:
    q1 = a_hi / d
    p_hi, p_lo = _two_prod(q1, d)
    r_hi, r_lo = _dd_add(a_hi, a_lo, -p_hi, -p_lo)
    q2 = (r_hi + r_lo) / d
    return _quick_two_sum(q1, q2)


def _dd_div(a_hi: Any, a_lo: Any, b_hi: Any, b_lo: Any) -> Tuple[Any, Any]:
    q1 = a_hi / b_hi
    p_hi, p_lo = _dd_mul_f64(b_hi, b_lo, q1)
    r_hi, r_lo = _dd_add(a_hi, a_lo, -p_hi, -p_lo)
    q2 = (r_hi + r_lo) / b_hi
    return _quick_two_sum(q1, q2)


def _dd_sqrt(a_hi: Any, a_lo: Any) -> Tuple[Any, Any]:
    if isinstance(a_hi, np.ndarray):
        pos = a_hi > 0.0
        safe_hi = np.where(pos, a_hi, 1.0)
        safe_lo = np.where(pos, a_lo, 0.0)
        x = np.sqrt(safe_hi)
        sq_hi, sq_lo = _two_prod(x, x)
        r_hi, r_lo = _dd_add(safe_hi, safe_lo, -sq_hi, -sq_lo)
        dx = (r_hi + r_lo) / (2.0 * x)
        hi, lo = _quick_two_sum(x, dx)
        return np.where(pos, hi, 0.0), np.where(pos, lo, 0.0)
    if a_hi <= 0.0:
        return 0.0, 0.0
    x = math.sqrt(a_hi)
    sq_hi, sq_lo = _two_prod(x, x)
    r_hi, r_lo = _dd_add(a_hi, a_lo, -sq_hi, -sq_lo)
    dx = (r_hi + r_lo) / (2.0 * x)
    return _quick_two_sum(x, dx)


def _dd_sum_axis(arr: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray]:
    """106-bit Dekker-Knuth double-double sum along `axis` matching Rust `dd_sum` bit-for-bit."""
    moved = np.moveaxis(arr, axis, 0)
    s_hi = np.zeros(moved.shape[1:], dtype=np.float64)
    s_lo = np.zeros(moved.shape[1:], dtype=np.float64)
    for t in range(moved.shape[0]):
        hi, lo = _two_sum(s_hi, moved[t])
        s_hi, s_lo = _quick_two_sum(hi, s_lo + lo)
    return s_hi, s_lo


def _dd_dot_unit_axis(a: np.ndarray, b: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray]:
    """106-bit double-double dot product along `axis` for unit-bounded arrays matching Rust `dd_dot_unit`."""
    ma = np.moveaxis(a, axis, 0)
    mb = np.moveaxis(b, axis, 0)
    s_hi = np.zeros(ma.shape[1:], dtype=np.float64)
    s_lo = np.zeros(ma.shape[1:], dtype=np.float64)
    for t in range(ma.shape[0]):
        p_hi, p_lo = _two_prod_unit(ma[t], mb[t])
        s_hi, s_lo = _dd_add(s_hi, s_lo, p_hi, p_lo)
    return s_hi, s_lo


def _dd_u64_to_dd(q: int) -> Tuple[float, float]:
    hi = float(q >> 32) * 4294967296.0
    lo = float(q & 0xFFFFFFFF)
    return _two_sum(hi, lo)


def _dd_ln_u64(q: int) -> Tuple[float, float]:
    if q <= 1:
        return 0.0, 0.0
    q_hi, q_lo = _dd_u64_to_dd(q)
    _, e = math.frexp(q_hi)
    x_hi, x_lo = math.ldexp(q_hi, -e), math.ldexp(q_lo, -e)
    if x_hi < 0.7071067811865476:
        x_hi, x_lo = x_hi * 2.0, x_lo * 2.0
        e -= 1
    num_hi, num_lo = _dd_add(x_hi, x_lo, -1.0, 0.0)
    den_hi, den_lo = _dd_add(x_hi, x_lo, 1.0, 0.0)
    z_hi, z_lo = _dd_div(num_hi, num_lo, den_hi, den_lo)
    z2_hi, z2_lo = _dd_mul(z_hi, z_lo, z_hi, z_lo)
    term_hi, term_lo = z_hi, z_lo
    acc_hi, acc_lo = z_hi, z_lo
    for k in range(3, 45, 2):
        term_hi, term_lo = _dd_mul(term_hi, term_lo, z2_hi, z2_lo)
        q_k_hi, q_k_lo = _dd_div_f64(term_hi, term_lo, float(k))
        acc_hi, acc_lo = _dd_add(acc_hi, acc_lo, q_k_hi, q_k_lo)
    ln_x_hi, ln_x_lo = acc_hi * 2.0, acc_lo * 2.0
    e_hi, e_lo = _dd_mul_f64(LN2_DD[0], LN2_DD[1], float(e))
    return _dd_add(e_hi, e_lo, ln_x_hi, ln_x_lo)


def _dd_frexp_pos(x_hi: float, x_lo: float) -> Tuple[Tuple[float, float], int]:
    _, e = math.frexp(x_hi)
    return (math.ldexp(x_hi, -e), math.ldexp(x_lo, -e)), e


def _range_safe_dd_gap_leq(
    sigma: float,
    c: float,
    mi_mant: Tuple[float, float],
    mi_exp: int,
    n_eff: float,
    target_gap: float,
) -> bool:
    if mi_mant[0] <= 0.0:
        return True
    ms, es = math.frexp(sigma)
    mn, en = math.frexp(n_eff)
    mt, et = math.frexp(target_gap)

    half, rem = divmod(mi_exp - en, 2)
    rad_scale = 4.0 if rem == 1 else 2.0
    r_hi, r_lo = _dd_div_f64(*_dd_mul_f64(mi_mant[0], mi_mant[1], rad_scale), mn)
    s_hi, s_lo = _dd_mul_f64(*_dd_sqrt(r_hi, r_lo), ms)
    s_exp_rel = es + half - et
    if s_exp_rel > 4:
        return False
    if s_exp_rel < -120:
        s_val = (0.0, 0.0)
        s_tiny = True
    else:
        s_val = (math.ldexp(s_hi, s_exp_rel), math.ldexp(s_lo, s_exp_rel))
        s_tiny = False

    if c == 0.0:
        l_val = (0.0, 0.0)
        l_tiny = False
    else:
        mc, ec = math.frexp(c)
        l_hi, l_lo = _dd_div_f64(*_dd_mul_f64(mi_mant[0], mi_mant[1], mc), mn)
        l_exp_rel = ec + mi_exp - en - et
        if l_exp_rel > 4:
            return False
        if l_exp_rel < -120:
            l_val = (0.0, 0.0)
            l_tiny = True
        else:
            l_val = (math.ldexp(l_hi, l_exp_rel), math.ldexp(l_lo, l_exp_rel))
            l_tiny = False

    tot_hi, tot_lo = _dd_add(s_val[0], s_val[1], l_val[0], l_val[1])
    d_hi, d_lo = _dd_add(tot_hi, tot_lo, -mt, 0.0)
    if d_hi < 0.0 or (d_hi == 0.0 and d_lo < 0.0):
        return True
    if d_hi > 0.0 or (d_hi == 0.0 and d_lo > 0.0):
        return False
    return (not s_tiny) and (not l_tiny)


def _fdp_should_stop_exact(n_rejected: int, gamma: float, k: int) -> bool:
    """Exact rational comparison for `(n_rejected + 1) * gamma < k` on exact IEEE-754 `gamma`."""
    return Fraction(int(n_rejected) + 1) * Fraction(float(gamma)) < Fraction(int(k))


def _log_add_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


class SplitMix64:
    """Deterministic 64-bit SplitMix64 PRNG matching Rust `SplitMix64`."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = _check_u64_seed(seed)

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64


class Xoshiro256StarStar:
    """Deterministic `xoshiro256**` PRNG matching Rust `Xoshiro256StarStar`."""

    __slots__ = ("s0", "s1", "s2", "s3")

    def __init__(self, seed: int) -> None:
        sm = SplitMix64(seed)
        self.s0 = sm.next_u64()
        self.s1 = sm.next_u64()
        self.s2 = sm.next_u64()
        self.s3 = sm.next_u64()

    def next_u64(self) -> int:
        s0, s1, s2, s3 = self.s0, self.s1, self.s2, self.s3
        result = (_rotl64((s1 * 5) & MASK64, 7) * 9) & MASK64
        t = (s1 << 17) & MASK64

        s2 ^= s0
        s3 ^= s1
        s1 ^= s2
        s0 ^= s3
        s2 ^= t
        s3 = _rotl64(s3, 45)

        self.s0, self.s1, self.s2, self.s3 = s0, s1, s2, s3
        return result

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * SCALE_F64

    def gen_index(self, bound: int) -> int:
        if bound <= 0:
            raise ValueError("bound must be positive")
        threshold = (TWO_POW_64 - bound) % bound
        while True:
            r = self.next_u64()
            if r >= threshold:
                return r % bound


def stationary_bootstrap_indices(
    n: int,
    avg_block_len: float,
    prng: Xoshiro256StarStar,
) -> np.ndarray:
    """Politis & Romano (1994) Stationary Bootstrap index vector of length `n`."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError("n must be an integer >= 1")
    n_int = int(n)
    if isinstance(avg_block_len, bool) or not math.isfinite(float(avg_block_len)) or float(avg_block_len) < 1.0:
        raise ValueError("avg_block_len must be finite and >= 1.0")

    p = 1.0 / float(avg_block_len)
    out = np.empty(n_int, dtype=np.int64)
    idx = prng.gen_index(n_int)
    out[0] = idx
    for t in range(1, n_int):
        if prng.next_f64() < p:
            idx = prng.gen_index(n_int)
        else:
            idx += 1
            if idx == n_int:
                idx = 0
        out[t] = idx
    return out


def circular_block_bootstrap_indices(
    n: int,
    block_len: int,
    prng: Xoshiro256StarStar,
) -> np.ndarray:
    """Politis & Romano (1992) Circular Block Bootstrap index vector of length `n`."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError("n must be an integer >= 1")
    if isinstance(block_len, bool) or not isinstance(block_len, (int, np.integer)) or int(block_len) < 1 or int(block_len) > MASK64:
        raise ValueError("block_len must be an integer in [1, 2^64 - 1]")
    n_int = int(n)
    bl = int(block_len)
    out = np.empty(n_int, dtype=np.int64)
    pos = 0
    while pos < n_int:
        start = prng.gen_index(n_int)
        take = min(n_int - pos, bl)
        idx = start
        for _ in range(take):
            out[pos] = idx
            pos += 1
            idx += 1
            if idx == n_int:
                idx = 0
    return out


def _flat_top_kernel(s: float) -> float:
    a = abs(s)
    if a <= 0.5:
        return 1.0
    if a <= 1.0:
        return 2.0 * (1.0 - a)
    return 0.0


def optimal_block_length(series: Sequence[float] | np.ndarray) -> Dict[str, Any]:
    """Politis & White (2004, footnote 3) / Patton, Politis & White (2009) automatic block-length estimator."""
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("series must be a non-empty 1D sequence")
    if not np.all(np.isfinite(x)):
        raise ValueError("series contains NaN or Inf")
    n = int(x.size)
    if n < 4:
        return {
            "stationary": 1.0,
            "circular": 1.0,
            "bandwidth_m": 0,
            "g_hat": 0.0,
            "d_sb": 0.0,
            "d_cb": 0.0,
        }

    first = float(x[0])
    if bool(np.all(x == first)):
        return {
            "stationary": 1.0,
            "circular": 1.0,
            "bandwidth_m": 0,
            "g_hat": 0.0,
            "d_sb": 0.0,
            "d_cb": 0.0,
        }

    # Lossless power-of-2 pre-scaling for extreme magnitudes (> 1e150 or < 1e-150) (fixes M-09).
    max_abs_val = float(np.max(np.abs(x)))
    e_max = math.frexp(max_abs_val)[1] if (max_abs_val > 1e150 or (0.0 < max_abs_val < 1e-150)) else 0
    scaled = x if e_max == 0 else np.ldexp(x, -e_max)
    max_abs_scaled = max_abs_val if e_max == 0 else math.ldexp(max_abs_val, -e_max)

    nf = float(n)
    sum_hi, sum_lo = _dd_sum_axis(scaled, 0)
    mean_hi, mean_lo = _dd_div_f64(float(sum_hi), float(sum_lo), nf)
    if not (math.isfinite(mean_hi) and math.isfinite(mean_lo)):
        raise ValueError("mean overflow in optimal_block_length")

    e_hi, e_lo = _dd_add(scaled, 0.0, -mean_hi, -mean_lo)
    centered = e_hi + e_lo
    if not np.all(np.isfinite(centered)):
        raise ValueError("residual overflow in optimal_block_length")
    max_abs_resid = float(np.max(np.abs(centered)))
    if max_abs_resid == 0.0 or max_abs_resid <= 1e-14 * max_abs_scaled:
        return {
            "stationary": 1.0,
            "circular": 1.0,
            "bandwidth_m": 0,
            "g_hat": 0.0,
            "d_sb": 0.0,
            "d_cb": 0.0,
        }

    scale = max_abs_resid
    u = centered / scale
    r0_hi, r0_lo = _dd_div_f64(*_dd_dot_unit_axis(u, u, 0), nf)
    r0_u = float(r0_hi + r0_lo)
    if r0_u <= 1e-30:
        return {
            "stationary": 1.0,
            "circular": 1.0,
            "bandwidth_m": 0,
            "g_hat": 0.0,
            "d_sb": 0.0,
            "d_cb": 0.0,
        }

    log10_n = math.log10(n)
    k_n = max(5, int(math.ceil(math.sqrt(log10_n))))
    m_max = min(int(math.ceil(math.sqrt(n))) + k_n, n - 1)

    r_hat_u = np.empty(m_max + 1, dtype=np.float64)
    r_hat_u[0] = r0_u
    for lag in range(1, m_max + 1):
        rl_hi, rl_lo = _dd_div_f64(*_dd_dot_unit_axis(u[:-lag], u[lag:], 0), nf)
        r_hat_u[lag] = float(rl_hi + rl_lo)

    crit = 2.0 * math.sqrt(log10_n / n)
    m_hat_found: Optional[int] = None
    if m_max > k_n:
        limit = m_max - k_n
        for m in range(1, limit + 1):
            if all(abs(r_hat_u[m + j] / r0_u) < crit for j in range(1, k_n + 1)):
                m_hat_found = m
                break

    if m_hat_found is not None:
        bandwidth_m = max(1, min(2 * m_hat_found, m_max))
    else:
        bandwidth_m = max(1, m_max)

    g_hat_u = 0.0
    g0_u = float(r_hat_u[0])
    for lag in range(1, bandwidth_m + 1):
        w = _flat_top_kernel(lag / float(bandwidth_m))
        g_hat_u += 2.0 * w * lag * float(r_hat_u[lag])
        g0_u += 2.0 * w * float(r_hat_u[lag])

    g0_safe_u = max(g0_u, 1e-12 * r0_u)
    d_sb_u = 2.0 * g0_safe_u * g0_safe_u
    d_cb_u = (4.0 / 3.0) * g0_safe_u * g0_safe_u

    b_max = max(1.0, min(math.ceil(3.0 * math.sqrt(n)), n / 3.0))
    b_sb = min(max(((2.0 * g_hat_u * g_hat_u / d_sb_u) ** (1.0 / 3.0)) * (n ** (1.0 / 3.0)), 1.0), b_max)
    b_cb = min(max(((2.0 * g_hat_u * g_hat_u / d_cb_u) ** (1.0 / 3.0)) * (n ** (1.0 / 3.0)), 1.0), b_max)

    ms, es = math.frexp(scale)
    total_e = es + e_max
    ms2 = ms * ms
    g0_ms4 = (g0_safe_u * ms2) * (g0_safe_u * ms2)
    try:
        g_hat = math.ldexp(g_hat_u * ms2, 2 * total_e)
        d_sb = math.ldexp(2.0 * g0_ms4, 4 * total_e)
        d_cb = math.ldexp((4.0 / 3.0) * g0_ms4, 4 * total_e)
    except OverflowError as exc:
        raise ValueError("spectral constant overflow in optimal_block_length") from exc
    if not (math.isfinite(g_hat) and math.isfinite(d_sb) and math.isfinite(d_cb)):
        raise ValueError("spectral constant overflow in optimal_block_length")

    return {
        "stationary": float(b_sb),
        "circular": float(b_cb),
        "bandwidth_m": int(bandwidth_m),
        "g_hat": float(g_hat),
        "d_sb": float(d_sb),
        "d_cb": float(d_cb),
    }


def optimal_block_length_matrix(data: Sequence[Sequence[float]] | np.ndarray) -> Dict[str, Any]:
    """Column-wise Patton-Politis-White optimal block lengths and cross-sectional medians."""
    arr = _validate_matrix(data, min_obs=1)
    per_series = [optimal_block_length(arr[:, j]) for j in range(arr.shape[1])]
    med_sb = float(np.median([e["stationary"] for e in per_series]))
    med_cb = float(np.median([e["circular"] for e in per_series]))
    return {
        "median_stationary": med_sb,
        "median_circular": med_cb,
        "per_series": per_series,
    }


def default_hac_lags(n_obs: int) -> int:
    """Newey & West (1994) automatic Bartlett lag rule."""
    if n_obs <= 1:
        return 0
    return min(int(math.floor(4.0 * ((n_obs / 100.0) ** (2.0 / 9.0)))), n_obs - 1)


def _validate_matrix(data: Sequence[Sequence[float]] | np.ndarray, min_obs: int = 2) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("data must be a 2D array of shape (n_obs, n_hypotheses)")
    n_obs, n_hyp = arr.shape
    if n_obs < min_obs:
        raise ValueError(f"n_obs must be >= {min_obs}")
    if n_hyp < 1:
        raise ValueError("n_hypotheses must be >= 1")
    if not np.all(np.isfinite(arr)):
        raise ValueError("data contains NaN or Inf")
    return arr


def _bartlett_lrv_unit_dd_matrix(
    unit_centered: np.ndarray, lags: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """106-bit double-double Bartlett HAC LRV along axis 0 for 2D `(n, m)` or axis 1 for 3D `(c, n, m)`.
    Matches Rust `bartlett_lrv_unit_dd` operation-for-operation (fixes M-01)."""
    axis = 0 if unit_centered.ndim == 2 else 1
    n = float(unit_centered.shape[axis])
    sum0_hi, sum0_lo = _dd_dot_unit_axis(unit_centered, unit_centered, axis)
    g0_hi, g0_lo = _dd_div_f64(sum0_hi, sum0_lo, n)
    g0_val = g0_hi + g0_lo
    if lags == 0:
        pos = g0_val > 0.0
        return g0_hi, g0_lo, np.where(pos, g0_hi, 0.0), np.where(pos, g0_lo, 0.0)

    om_hi = g0_hi.copy()
    om_lo = g0_lo.copy()
    denom = float(lags + 1)
    for lag in range(1, lags + 1):
        w = 1.0 - lag / denom
        if axis == 0:
            left = unit_centered[:-lag]
            right = unit_centered[lag:]
        else:
            left = unit_centered[:, :-lag, :]
            right = unit_centered[:, lag:, :]
        sl_hi, sl_lo = _dd_dot_unit_axis(left, right, axis)
        gl_hi, gl_lo = _dd_div_f64(sl_hi, sl_lo, n)
        tw_hi, tw_lo = _dd_mul_f64(gl_hi, gl_lo, 2.0 * w)
        om_hi, om_lo = _dd_add(om_hi, om_lo, tw_hi, tw_lo)

    tiny_g0 = g0_val <= 1e-30
    g0_pos = g0_val > 0.0
    om_pos = (om_hi + om_lo) > 0.0
    out_hi = np.where(tiny_g0, np.where(g0_pos, g0_hi, 0.0), np.where(om_pos, om_hi, 0.0))
    out_lo = np.where(tiny_g0, np.where(g0_pos, g0_lo, 0.0), np.where(om_pos, om_lo, 0.0))
    return g0_hi, g0_lo, out_hi, out_lo


def _prepare_bootstrap_context(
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
) -> Dict[str, Any]:
    arr = _validate_matrix(data, min_obs=2)
    n, m = arr.shape
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or int(n_bootstrap) < 1:
        raise ValueError("n_bootstrap must be an integer >= 1")
    n_boot = int(n_bootstrap)
    seed_u64 = _check_u64_seed(seed)
    if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
        raise ValueError("alpha must lie strictly in (0, 1)")
    if alternative not in ("greater", "two_sided"):
        raise ValueError(f"alternative must be 'greater' or 'two_sided', got {alternative!r}")
    if method not in ("stationary", "circular"):
        raise ValueError(f"method must be 'stationary' or 'circular', got {method!r}")

    if null_means is None:
        mu0 = np.zeros(m, dtype=np.float64)
    else:
        mu0 = np.asarray(null_means, dtype=np.float64)
        if mu0.shape != (m,) or not np.all(np.isfinite(mu0)):
            raise ValueError("null_means must be a finite 1D vector of length n_hypotheses")

    if method == "stationary":
        if block_len is None:
            bl_used = optimal_block_length_matrix(arr)["median_stationary"]
        else:
            bl_used = float(block_len)
            if not math.isfinite(bl_used) or bl_used < 1.0:
                raise ValueError("block_len must be finite and >= 1.0")
    else:
        if block_len is None:
            raise ValueError("circular bootstrap requires explicit integer block_len")
        if isinstance(block_len, bool) or not math.isfinite(float(block_len)) or float(block_len) < 1.0 or float(block_len) % 1.0 != 0.0:
            raise ValueError("circular bootstrap requires integer block_len >= 1")
        bl_int = int(block_len)
        if bl_int >= n:
            raise ValueError(f"circular block bootstrap inference requires block_len < n_obs ({n}), got {bl_int}")
        bl_used = float(bl_int)

    if hac_lags is None:
        lags_used = default_hac_lags(n)
    else:
        if isinstance(hac_lags, bool) or not isinstance(hac_lags, (int, np.integer)) or int(hac_lags) < 0 or int(hac_lags) > MASK64:
            raise ValueError("hac_lags must be an integer in [0, 2^64 - 1]")
        lags_used = min(int(hac_lags), n - 1)

    nf = float(n)
    sqrt_n_hi, sqrt_n_lo = _dd_sqrt(nf, 0.0)
    sqrt_n_val = sqrt_n_hi + sqrt_n_lo
    first = arr[0]
    exact_const = np.all(arr == first[None, :], axis=0)

    # Lossless per-column power-of-2 pre-scaling for extreme magnitudes (> 1e150 or < 1e-150).
    val_scales_raw = np.max(np.abs(arr), axis=0)
    e_max = np.zeros(m, dtype=np.int32)
    for j in range(m):
        vr = float(val_scales_raw[j])
        if (not exact_const[j]) and (vr > 1e150 or (0.0 < vr < 1e-150)):
            e_max[j] = math.frexp(vr)[1]
    scaled = np.ldexp(arr, -e_max[None, :])
    val_scales = np.ldexp(val_scales_raw, -e_max)

    sum_hi, sum_lo = _dd_sum_axis(scaled, 0)
    mean_hi, mean_lo = _dd_div_f64(sum_hi, sum_lo, nf)
    mean_hi = np.where(exact_const, scaled[0], mean_hi)
    mean_lo = np.where(exact_const, 0.0, mean_lo)
    if not (np.all(np.isfinite(mean_hi)) and np.all(np.isfinite(mean_lo))):
        raise ValueError("mean overflow")
    means = np.where(exact_const, first, np.ldexp(mean_hi + mean_lo, e_max))
    if not np.all(np.isfinite(means)):
        raise ValueError("mean overflow")

    e_hi, e_lo = _dd_add(scaled, 0.0, -mean_hi[None, :], -mean_lo[None, :])
    centered = np.where(exact_const[None, :], 0.0, e_hi + e_lo)
    resid_scales = np.max(np.abs(centered), axis=0)
    near_const = exact_const | (resid_scales == 0.0) | (resid_scales <= 1e-14 * val_scales)

    mu0_s = np.ldexp(mu0, -e_max)
    if not np.all(np.isfinite(mu0_s)):
        raise ValueError("null_means scale overflow")
    diff_hi, diff_lo = _dd_add(mean_hi, mean_lo, -mu0_s, 0.0)

    safe_scales = np.where(near_const, 1.0, resid_scales)
    unit_centered = np.where(near_const[None, :], 0.0, centered / safe_scales[None, :])
    g0_hi, g0_lo, omsq_hi, omsq_lo = _bartlett_lrv_unit_dd_matrix(unit_centered, lags_used)
    gamma0_u = g0_hi + g0_lo
    omega_sq_u = omsq_hi + omsq_lo

    zero_var = near_const | (gamma0_u <= 1e-30) | (omega_sq_u <= 1e-30)
    diffs_raw = means - mu0
    null_tols = 1e-14 * np.maximum(np.maximum(val_scales_raw, np.abs(mu0)), 1.0)
    for j in range(m):
        if zero_var[j] and abs(float(diffs_raw[j])) > float(null_tols[j]):
            raise ValueError(f"zero HAC variance with non-zero null deviation for hypothesis {j}")

    safe_omsq_hi = np.where(zero_var, 1.0, omsq_hi)
    safe_omsq_lo = np.where(zero_var, 0.0, omsq_lo)
    safe_om_hi, safe_om_lo = _dd_sqrt(safe_omsq_hi, safe_omsq_lo)
    om_unit_hi = np.where(zero_var, 0.0, safe_om_hi)
    om_unit_lo = np.where(zero_var, 0.0, safe_om_lo)
    omega_units = om_unit_hi + om_unit_lo
    hac_std_errors = np.where(zero_var, 0.0, np.ldexp((resid_scales / sqrt_n_val) * omega_units, e_max))

    ds_hi, ds_lo = _dd_div_f64(diff_hi, diff_lo, safe_scales)
    num_hi, num_lo = _dd_mul(sqrt_n_hi, sqrt_n_lo, ds_hi, ds_lo)
    t_hi, t_lo = _dd_div(num_hi, num_lo, safe_om_hi, safe_om_lo)
    t_stats = np.where(zero_var, 0.0, t_hi + t_lo)
    t_stats = np.where(t_stats == 0.0, 0.0, t_stats)
    if not (np.all(np.isfinite(hac_std_errors)) and np.all(np.isfinite(t_stats))):
        raise ValueError("non-finite HAC statistic")

    test_stats = t_stats.copy() if alternative == "greater" else np.abs(t_stats)
    test_stats = np.where(test_stats == 0.0, 0.0, test_stats)

    order = sorted(range(m), key=lambda idx: (-float(test_stats[idx]), idx))

    # Evaluate centered bootstrap statistics directly on unit_centered using 106-bit double-double
    # summation, centering, and Bartlett HAC inner products (identical to Rust eval_bootstrap_rows).
    prng = Xoshiro256StarStar(seed_u64)
    boot_stats = np.empty((n_boot, m), dtype=np.float64)
    ratios = np.where(zero_var, 1.0, np.maximum(val_scales / safe_scales, 1.0))
    degen_unit_scales = 1e-14 * ratios

    max_chunk_elems = 4_000_000
    chunk_b = max(1, min(64, max_chunk_elems // max(1, n * m)))

    offset = 0
    while offset < n_boot:
        c = min(chunk_b, n_boot - offset)
        idx_mat = np.empty((c, n), dtype=np.int64)
        for bi in range(c):
            if method == "stationary":
                idx_mat[bi] = stationary_bootstrap_indices(n, bl_used, prng)
            else:
                idx_mat[bi] = circular_block_bootstrap_indices(n, int(bl_used), prng)

        raw_chunk = arr[idx_mat]  # (c, n, m)
        all_eq_b = np.all(raw_chunk == raw_chunk[:, :1, :], axis=1)  # (c, m)
        z_chunk = unit_centered[idx_mat]  # (c, n, m)
        bz_sum_hi, bz_sum_lo = _dd_sum_axis(z_chunk, 1)
        bz_hi, bz_lo = _dd_div_f64(bz_sum_hi, bz_sum_lo, nf)
        bar_z_hi = np.where(all_eq_b, z_chunk[:, 0, :], bz_hi)
        bar_z_lo = np.where(all_eq_b, 0.0, bz_lo)
        bar_z_abs = np.abs(bar_z_hi + bar_z_lo)

        fb_num_hi, fb_num_lo = _dd_mul(sqrt_n_hi, sqrt_n_lo, bar_z_hi, bar_z_lo)
        fb_t_hi, fb_t_lo = _dd_div(fb_num_hi, fb_num_lo, safe_om_hi[None, :], safe_om_lo[None, :])
        fallback_t = np.where(bar_z_abs <= 1e-14, 0.0, fb_t_hi + fb_t_lo)

        if not studentize_bootstrap:
            t_star = np.where(zero_var[None, :], 0.0, fb_t_hi + fb_t_lo)
        else:
            r_hi, r_lo = _dd_add(z_chunk, 0.0, -bar_z_hi[:, None, :], -bar_z_lo[:, None, :])
            r_chunk = r_hi + r_lo
            scale_r = np.max(np.abs(r_chunk), axis=1)
            degen_b = all_eq_b | (scale_r == 0.0) | (scale_r <= degen_unit_scales[None, :])
            safe_scale_r = np.where(degen_b | zero_var[None, :], 1.0, scale_r)
            w_chunk = np.where((degen_b | zero_var[None, :])[:, None, :], 0.0, r_chunk / safe_scale_r[:, None, :])
            g0_b_hi, g0_b_lo, omsq_b_hi, omsq_b_lo = _bartlett_lrv_unit_dd_matrix(w_chunk, lags_used)
            g0_ub = g0_b_hi + g0_b_lo
            om_sq_ub = omsq_b_hi + omsq_b_lo
            degen_total = degen_b | (g0_ub <= 1e-30) | (om_sq_ub <= 1e-30)
            s_omsq_b_hi = np.where(degen_total | zero_var[None, :], 1.0, omsq_b_hi)
            s_omsq_b_lo = np.where(degen_total | zero_var[None, :], 0.0, omsq_b_lo)
            om_b_hi, om_b_lo = _dd_sqrt(s_omsq_b_hi, s_omsq_b_lo)
            bzs_hi, bzs_lo = _dd_div_f64(bar_z_hi, bar_z_lo, safe_scale_r)
            vnum_hi, vnum_lo = _dd_mul(sqrt_n_hi, sqrt_n_lo, bzs_hi, bzs_lo)
            vt_hi, vt_lo = _dd_div(vnum_hi, vnum_lo, om_b_hi, om_b_lo)
            valid_t = vt_hi + vt_lo
            t_star = np.where(zero_var[None, :], 0.0, np.where(degen_total, fallback_t, valid_t))

        if not np.all(np.isfinite(t_star)):
            raise ValueError("non-finite bootstrap statistic")
        rows = t_star if alternative == "greater" else np.abs(t_star)
        boot_stats[offset : offset + c] = np.where(rows == 0.0, 0.0, rows)
        offset += c

    return {
        "n_obs": n,
        "n_hypotheses": m,
        "n_bootstrap": n_boot,
        "hac_lags": lags_used,
        "block_length_used": bl_used,
        "means": means,
        "hac_std_errors": hac_std_errors,
        "t_stats": t_stats,
        "test_stats": test_stats,
        "order": order,
        "boot_stats": boot_stats,
        "alpha": float(alpha),
    }


def _tie_tol(threshold: np.ndarray | float) -> np.ndarray | float:
    return 1e-12 * np.maximum(np.abs(threshold), 1.0)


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
) -> Dict[str, Any]:
    """Reference Romano-Wolf (2005, 2016) Stepdown FWER adjusted p-values."""
    ctx = _prepare_bootstrap_context(
        data,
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
    m = ctx["n_hypotheses"]
    b_total = ctx["n_bootstrap"]
    denom = float(b_total + 1)
    boot_stats = ctx["boot_stats"]
    test_stats = ctx["test_stats"]
    order = ctx["order"]

    tol_vec = _tie_tol(test_stats)
    raw_exceed = np.sum(boot_stats + tol_vec[None, :] >= test_stats[None, :], axis=0)
    raw_p = (1.0 + raw_exceed) / denom

    full_max = np.max(boot_stats, axis=1)
    ss_exceed = np.sum(full_max[:, None] + tol_vec[None, :] >= test_stats[None, :], axis=0)
    ss_p = (1.0 + ss_exceed) / denom

    ordered_boot = boot_stats[:, order]
    suffix_max = np.maximum.accumulate(ordered_boot[:, ::-1], axis=1)[:, ::-1]
    ordered_stats = test_stats[order]
    ordered_tol = _tie_tol(ordered_stats)
    step_exceed = np.sum(suffix_max + ordered_tol[None, :] >= ordered_stats[None, :], axis=0)
    p_tilde = (1.0 + step_exceed) / denom
    p_adj_ordered = np.maximum.accumulate(p_tilde)

    adjusted_p = np.empty(m, dtype=np.float64)
    for s, h in enumerate(order):
        adjusted_p[h] = p_adj_ordered[s]

    rejected = [bool(p <= ctx["alpha"]) for p in adjusted_p]

    return {
        "n_obs": ctx["n_obs"],
        "n_hypotheses": m,
        "n_bootstrap": b_total,
        "hac_lags": ctx["hac_lags"],
        "block_length_used": float(ctx["block_length_used"]),
        "means": ctx["means"].tolist(),
        "hac_std_errors": ctx["hac_std_errors"].tolist(),
        "t_stats": ctx["t_stats"].tolist(),
        "test_stats": test_stats.tolist(),
        "raw_p_values": raw_p.tolist(),
        "single_step_p_values": ss_p.tolist(),
        "adjusted_p_values": adjusted_p.tolist(),
        "rejected": rejected,
        "order": list(order),
    }


def _kth_largest_rows(mat: np.ndarray, k: int) -> np.ndarray:
    idx = mat.shape[1] - k
    return np.partition(mat, idx, axis=1)[:, idx]


def _k_fwer_from_ctx_abort_on_cap(
    ctx: Dict[str, Any],
    k: int,
    max_subsets: int = 500,
) -> Optional[Dict[str, Any]]:
    m = ctx["n_hypotheses"]
    b_total = ctx["n_bootstrap"]
    denom = float(b_total + 1)
    boot_stats = ctx["boot_stats"]
    test_stats = ctx["test_stats"]
    order = ctx["order"]
    alpha = ctx["alpha"]

    tol_vec = _tie_tol(test_stats)
    raw_p = (1.0 + np.sum(boot_stats + tol_vec[None, :] >= test_stats[None, :], axis=0)) / denom
    full_k_max = _kth_largest_rows(boot_stats, k)
    ss_k_p = (1.0 + np.sum(full_k_max[:, None] + tol_vec[None, :] >= test_stats[None, :], axis=0)) / denom

    adjusted = np.ones(m, dtype=np.float64)
    prev = 0.0
    for s in range(min(k, m)):
        h = order[s]
        p_adj = max(float(ss_k_p[h]), prev)
        adjusted[h] = p_adj
        prev = p_adj

    for s in range(k, m):
        h = order[s]
        if prev > alpha:
            adjusted[h] = prev
            continue
        th = float(test_stats[h])
        tol_th = float(_tie_tol(th))
        j_rej = order[:s]
        n_rem = order[s:]
        if math.comb(s, k - 1) > max_subsets:
            return None
        max_ex = 0
        for comb in itertools.combinations(j_rej, k - 1):
            cols = list(comb) + n_rem
            kvals = _kth_largest_rows(boot_stats[:, cols], k)
            ex = int(np.sum(kvals + tol_th >= th))
            if ex > max_ex:
                max_ex = ex
        p_tilde = (1.0 + max_ex) / denom
        p_adj = max(p_tilde, prev)
        adjusted[h] = p_adj
        prev = p_adj

    rejected = [bool(p <= alpha) for p in adjusted]
    return {
        "raw_p_values": raw_p.tolist(),
        "single_step_k_p_values": ss_k_p.tolist(),
        "adjusted_k_p_values": adjusted.tolist(),
        "rejected": rejected,
        "n_rejected": sum(1 for r in rejected if r),
        "used_conservative_bound": False,
    }


def _k_fwer_from_ctx(
    ctx: Dict[str, Any],
    k: int,
    max_subsets: int = 500,
    k_step_mode: str = "auto",
) -> Dict[str, Any]:
    if k_step_mode not in ("auto", "exact", "envelope"):
        raise ValueError(f"k_step_mode must be 'auto', 'exact', or 'envelope', got {k_step_mode!r}")
    m = ctx["n_hypotheses"]
    b_total = ctx["n_bootstrap"]
    denom = float(b_total + 1)
    boot_stats = ctx["boot_stats"]
    test_stats = ctx["test_stats"]
    order = ctx["order"]

    tol_vec = _tie_tol(test_stats)
    raw_p = (1.0 + np.sum(boot_stats + tol_vec[None, :] >= test_stats[None, :], axis=0)) / denom
    full_k_max = _kth_largest_rows(boot_stats, k)
    ss_k_p = (1.0 + np.sum(full_k_max[:, None] + tol_vec[None, :] >= test_stats[None, :], axis=0)) / denom

    adjusted = np.ones(m, dtype=np.float64)
    prev = 0.0
    used_conservative = k_step_mode == "envelope"

    for s in range(min(k, m)):
        h = order[s]
        p_adj = max(float(ss_k_p[h]), prev)
        adjusted[h] = p_adj
        prev = p_adj

    for s in range(k, m):
        h = order[s]
        th = float(test_stats[h])
        tol_th = float(_tie_tol(th))
        j_rej = order[:s]
        n_rem = order[s:]

        if k == 1:
            mx = np.max(boot_stats[:, n_rem], axis=1)
            p_tilde = (1.0 + int(np.sum(mx + tol_th >= th))) / denom
        else:
            if k_step_mode == "exact":
                use_exact = True
            elif k_step_mode == "envelope":
                use_exact = False
            else:
                use_exact = math.comb(s, k - 1) <= max_subsets

            if use_exact:
                max_ex = 0
                for comb in itertools.combinations(j_rej, k - 1):
                    cols = list(comb) + n_rem
                    kvals = _kth_largest_rows(boot_stats[:, cols], k)
                    ex = int(np.sum(kvals + tol_th >= th))
                    if ex > max_ex:
                        max_ex = ex
                p_tilde = (1.0 + max_ex) / denom
            else:
                used_conservative = True
                mx = np.max(boot_stats[:, n_rem], axis=1)
                upper = np.minimum(mx, full_k_max)
                p_tilde = (1.0 + int(np.sum(upper + tol_th >= th))) / denom

        p_adj = max(p_tilde, prev)
        adjusted[h] = p_adj
        prev = p_adj

    rejected = [bool(p <= ctx["alpha"]) for p in adjusted]
    return {
        "raw_p_values": raw_p.tolist(),
        "single_step_k_p_values": ss_k_p.tolist(),
        "adjusted_k_p_values": adjusted.tolist(),
        "rejected": rejected,
        "n_rejected": sum(1 for r in rejected if r),
        "used_conservative_bound": used_conservative,
    }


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
) -> Dict[str, Any]:
    """Reference Lehmann-Romano (2005) / Romano-Wolf (2007) k-FWER StepM control."""
    arr = _validate_matrix(data, min_obs=2)
    m = arr.shape[1]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1 or int(k) > m:
        raise ValueError(f"k must satisfy 1 <= k <= n_hypotheses ({m}), got {k}")
    k_int = int(k)
    ctx = _prepare_bootstrap_context(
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
    inner = _k_fwer_from_ctx(ctx, k_int, max_subsets=max_subsets, k_step_mode=k_step_mode)
    return {
        "k": k_int,
        "alpha": ctx["alpha"],
        "n_obs": ctx["n_obs"],
        "n_hypotheses": ctx["n_hypotheses"],
        "n_bootstrap": ctx["n_bootstrap"],
        "hac_lags": ctx["hac_lags"],
        "block_length_used": float(ctx["block_length_used"]),
        "t_stats": ctx["t_stats"].tolist(),
        "test_stats": ctx["test_stats"].tolist(),
        "raw_p_values": inner["raw_p_values"],
        "single_step_k_p_values": inner["single_step_k_p_values"],
        "adjusted_k_p_values": inner["adjusted_k_p_values"],
        "rejected": inner["rejected"],
        "n_rejected": inner["n_rejected"],
        "order": list(ctx["order"]),
        "used_conservative_bound": inner["used_conservative_bound"],
    }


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
) -> Dict[str, Any]:
    """Reference Romano-Wolf (2007) Algorithm 4.1 FDP-StepM with exact rational stopping
    and coherent cross-k nesting."""
    if not math.isfinite(gamma) or gamma <= 0.0 or gamma >= 1.0:
        raise ValueError("gamma must lie strictly in (0, 1)")
    if k_step_mode not in ("auto", "exact", "envelope"):
        raise ValueError(f"k_step_mode must be 'auto', 'exact', or 'envelope', got {k_step_mode!r}")

    ctx = _prepare_bootstrap_context(
        data,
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

    def _run_sweep(mode: str, abort_on_cap: bool) -> Optional[Dict[str, Any]]:
        m = ctx["n_hypotheses"]
        k_trajectory: List[Dict[str, int]] = []
        final_k = 1
        final_rejected = [False] * m
        final_n_rejected = 0
        raw_p: List[float] = []
        any_conservative = False

        for k in range(1, m + 1):
            if abort_on_cap and k >= 2:
                inner = _k_fwer_from_ctx_abort_on_cap(ctx, k, max_subsets=max_subsets)
                if inner is None:
                    return None
            else:
                inner = _k_fwer_from_ctx(ctx, k, max_subsets=max_subsets, k_step_mode=mode)
            if k == 1:
                raw_p = inner["raw_p_values"]
            any_conservative = any_conservative or inner["used_conservative_bound"]
            final_k = k
            final_rejected = inner["rejected"]
            final_n_rejected = inner["n_rejected"]
            k_trajectory.append({"k": k, "n_rejected": final_n_rejected})
            if _fdp_should_stop_exact(final_n_rejected, float(gamma), k) or final_n_rejected == m:
                break

        return {
            "gamma": float(gamma),
            "alpha": ctx["alpha"],
            "n_obs": ctx["n_obs"],
            "n_hypotheses": m,
            "n_bootstrap": ctx["n_bootstrap"],
            "hac_lags": ctx["hac_lags"],
            "block_length_used": float(ctx["block_length_used"]),
            "final_k": final_k,
            "n_rejected": final_n_rejected,
            "rejected": final_rejected,
            "k_trajectory": k_trajectory,
            "t_stats": ctx["t_stats"].tolist(),
            "test_stats": ctx["test_stats"].tolist(),
            "raw_p_values": raw_p,
            "order": list(ctx["order"]),
            "used_conservative_bound": any_conservative,
        }

    if k_step_mode == "exact":
        res = _run_sweep("exact", False)
        assert res is not None
        return res
    if k_step_mode == "envelope":
        res = _run_sweep("envelope", False)
        assert res is not None
        return res

    res = _run_sweep("exact", True)
    if res is not None:
        return res
    fallback = _run_sweep("envelope", False)
    assert fallback is not None
    return fallback


def _range_safe_sigma_sqrt(sigma: float, mi: float, n_eff: float) -> float:
    if sigma == 0.0 or mi == 0.0:
        return 0.0
    ms, es = math.frexp(sigma)
    mm, ei = math.frexp(mi)
    mn, en = math.frexp(n_eff)
    half, rem = divmod(ei - en, 2)
    rad = (2.0 * mm / mn) * (2.0 if rem == 1 else 1.0)
    try:
        val = math.ldexp(ms * math.sqrt(rad), es + half)
    except OverflowError as exc:
        raise ValueError("sub_gaussian_bound overflow") from exc
    if not math.isfinite(val):
        raise ValueError("sub_gaussian_bound overflow")
    return val


def _range_safe_nu_sqrt(nu: float, mi: float, n_eff: float) -> float:
    if nu == 0.0 or mi == 0.0:
        return 0.0
    mv, ev = math.frexp(nu)
    mm, ei = math.frexp(mi)
    mn, en = math.frexp(n_eff)
    half, rem = divmod(ev + ei - en, 2)
    rad = (2.0 * mv * mm / mn) * (2.0 if rem == 1 else 1.0)
    try:
        val = math.ldexp(math.sqrt(rad), half)
    except OverflowError as exc:
        raise ValueError("sub_gamma_bound overflow") from exc
    if not math.isfinite(val):
        raise ValueError("sub_gamma_bound overflow")
    return val


def _range_safe_linear(c: float, mi: float, n_eff: float) -> float:
    if c == 0.0 or mi == 0.0:
        return 0.0
    mc, ec = math.frexp(c)
    mm, ei = math.frexp(mi)
    mn, en = math.frexp(n_eff)
    try:
        val = math.ldexp((mc * mm) / mn, ec + ei - en)
    except OverflowError as exc:
        raise ValueError("sub_gamma_bound linear term overflow") from exc
    if not math.isfinite(val):
        raise ValueError("sub_gamma_bound linear term overflow")
    return val


def _range_safe_sub_gamma_from_sigma(sigma: float, c: float, mi: float, n_eff: float) -> float:
    total = _range_safe_sigma_sqrt(sigma, mi, n_eff) + _range_safe_linear(c, mi, n_eff)
    if not math.isfinite(total):
        raise ValueError("sub_gamma_bound overflow")
    return total


def sub_gaussian_bound(sigma: float, mutual_info_nats: float, n_eff: float) -> Dict[str, Any]:
    """Range-safe generic sub-Gaussian MI generalization bound: sigma * sqrt(2 I / n_eff)."""
    for name, val in (("sigma", sigma), ("mutual_info_nats", mutual_info_nats), ("n_eff", n_eff)):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if sigma < 0.0 or mutual_info_nats < 0.0 or n_eff <= 0.0:
        raise ValueError("invalid domain for sub_gaussian_bound")
    bound = _range_safe_sigma_sqrt(float(sigma), float(mutual_info_nats), float(n_eff))
    opt_lam: Optional[float] = None
    if mutual_info_nats > 0.0 and sigma > 0.0:
        log_lam = 0.5 * (LN_2 + math.log(mutual_info_nats) + math.log(n_eff)) - math.log(sigma)
        try:
            cand = math.exp(log_lam)
            if math.isfinite(cand) and cand > 0.0:
                opt_lam = cand
        except OverflowError:
            opt_lam = None
    return {
        "bound": bound,
        "mutual_info_nats": float(mutual_info_nats),
        "n_eff": float(n_eff),
        "optimal_lambda": opt_lam,
    }


def sub_gamma_bound(nu: float, c: float, mutual_info_nats: float, n_eff: float) -> Dict[str, Any]:
    """Range-safe generic sub-Gamma MI generalization bound: sqrt(2 nu I / n_eff) + c I / n_eff."""
    for name, val in (("nu", nu), ("c", c), ("mutual_info_nats", mutual_info_nats), ("n_eff", n_eff)):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if nu < 0.0 or c < 0.0 or mutual_info_nats < 0.0 or n_eff <= 0.0:
        raise ValueError("invalid domain for sub_gamma_bound")
    bound = _range_safe_nu_sqrt(float(nu), float(mutual_info_nats), float(n_eff)) + _range_safe_linear(
        float(c), float(mutual_info_nats), float(n_eff)
    )
    if not math.isfinite(bound):
        raise ValueError("sub_gamma_bound overflow")
    opt_lam: Optional[float] = None
    if mutual_info_nats > 0.0 and nu > 0.0:
        log_term_b = 0.5 * (math.log(nu) - LN_2 - math.log(mutual_info_nats) - math.log(n_eff))
        log_inv_lam = _log_add_exp(math.log(c) - math.log(n_eff), log_term_b) if c > 0.0 else log_term_b
        try:
            cand = math.exp(-log_inv_lam)
            if math.isfinite(cand) and cand > 0.0:
                opt_lam = cand
        except OverflowError:
            opt_lam = None
    return {
        "bound": bound,
        "mutual_info_nats": float(mutual_info_nats),
        "n_eff": float(n_eff),
        "optimal_lambda": opt_lam,
    }


def binary_entropy_nats(q: float) -> float:
    """Binary Shannon entropy using log1p(-p) on the smaller tail to avoid cancellation near 0 and 1."""
    if not math.isfinite(q) or q < 0.0 or q > 1.0:
        raise ValueError("q must lie in [0, 1]")
    if q == 0.0 or q == 1.0:
        return 0.0
    p = q if q <= 0.5 else 1.0 - q
    return -(p * math.log(p) + (1.0 - p) * math.log1p(-p))


def _max_feasible_queries(is_feasible: Callable[[int], bool]) -> int:
    """Exact 64-bit monotone integer binary search over [0, 2^64 - 1] (fixes M-05 and M-07)."""
    if is_feasible(MASK64):
        return MASK64
    if not is_feasible(1):
        return 0
    lo = 1
    hi = MASK64
    while hi - lo > 1:
        mid = lo + (hi - lo) // 2
        if is_feasible(mid):
            lo = mid
        else:
            hi = mid
    return lo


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
) -> Dict[str, Any]:
    """Reference sequential adaptive query budget calculator with range-safe math and
    forward/inverse consistency at cardinality boundaries."""
    for name, val in (
        ("n_eff", n_eff),
        ("sigma", sigma),
        ("sub_gamma_c", sub_gamma_c),
        ("bits_per_query", bits_per_query),
        ("target_gap", target_gap),
        ("threshold_trigger_prob", threshold_trigger_prob),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if n_eff <= 0.0 or sigma <= 0.0 or sub_gamma_c < 0.0 or bits_per_query < 0.0 or target_gap <= 0.0:
        raise ValueError("invalid parameter domain")
    if isinstance(n_queries, bool) or not isinstance(n_queries, (int, np.integer)) or int(n_queries) < 1:
        raise ValueError("n_queries must be an integer >= 1")
    if hypothesis_space_size is not None and (
        isinstance(hypothesis_space_size, bool)
        or not isinstance(hypothesis_space_size, (int, np.integer))
        or int(hypothesis_space_size) < 1
    ):
        raise ValueError("hypothesis_space_size must be an integer >= 1")
    if threshold_trigger_prob <= 0.0 or threshold_trigger_prob > 1.0:
        raise ValueError("threshold_trigger_prob must lie in (0, 1]")

    per_naive = bits_per_query * LN_2
    h_trig = binary_entropy_nats(threshold_trigger_prob)
    if threshold_trigger_prob == 1.0:
        per_thresh = per_naive
    else:
        alphabet_cap = per_naive if bits_per_query > 700.0 else math.log((2.0 ** bits_per_query) + 1.0)
        per_thresh = min(h_trig + threshold_trigger_prob * per_naive, alphabet_cap)

    cap_m = math.log(float(hypothesis_space_size)) if hypothesis_space_size is not None else None
    cap = (lambda v: min(v, cap_m)) if cap_m is not None else (lambda v: v)

    mi_worst = cap(float(n_queries) * per_naive)
    mi_thresh = cap(float(n_queries) * per_thresh)
    mi_non_adaptive = cap(math.log(float(n_queries)))

    worst_gap = _range_safe_sub_gamma_from_sigma(sigma, sub_gamma_c, mi_worst, n_eff)
    thresh_gap = _range_safe_sub_gamma_from_sigma(sigma, sub_gamma_c, mi_thresh, n_eff)
    non_adaptive_gap = _range_safe_sub_gamma_from_sigma(sigma, sub_gamma_c, mi_non_adaptive, n_eff)

    # Log-space inverse avoiding premature overflow/underflow.
    ln_eps = math.log(target_gap)
    if sub_gamma_c == 0.0:
        ln_u = ln_eps - 0.5 * LN_2 - math.log(sigma)
    else:
        ln_2sig2 = LN_2 + 2.0 * math.log(sigma)
        ln_4ceps = 2.0 * LN_2 + math.log(sub_gamma_c) + ln_eps
        ln_disc = 0.5 * _log_add_exp(ln_2sig2, ln_4ceps)
        ln_s = 0.5 * LN_2 + math.log(sigma)
        ln_u = LN_2 + ln_eps - _log_add_exp(ln_s, ln_disc)
    ln_max_mi = math.log(n_eff) + 2.0 * ln_u
    try:
        max_mi = math.exp(ln_max_mi)
    except OverflowError as exc:
        raise ValueError("max_mutual_info_nats exceeds finite f64 range") from exc
    if not math.isfinite(max_mi):
        raise ValueError("max_mutual_info_nats exceeds finite f64 range")

    # Forward-bound predicate for cardinality saturation (fixes M-05).
    cardinality_cap_unbounded = False
    if cap_m is not None:
        cap_gap = _range_safe_sub_gamma_from_sigma(sigma, sub_gamma_c, cap_m, n_eff)
        cardinality_cap_unbounded = cap_gap <= target_gap

    if cardinality_cap_unbounded or per_naive == 0.0:
        max_q_worst: Optional[int] = None
    else:
        pm_n, pe_n = math.frexp(per_naive)

        def _feas_worst(q: int) -> bool:
            qm, qe = _dd_frexp_pos(*_dd_u64_to_dd(q))
            mi_m = _dd_mul_f64(qm[0], qm[1], pm_n)
            return _range_safe_dd_gap_leq(sigma, sub_gamma_c, mi_m, qe + pe_n, n_eff, target_gap)

        max_q_worst = _max_feasible_queries(_feas_worst)

    if cardinality_cap_unbounded or per_thresh == 0.0:
        max_q_thresh: Optional[int] = None
    else:
        pm_t, pe_t = math.frexp(per_thresh)

        def _feas_thresh(q: int) -> bool:
            qm, qe = _dd_frexp_pos(*_dd_u64_to_dd(q))
            mi_m = _dd_mul_f64(qm[0], qm[1], pm_t)
            return _range_safe_dd_gap_leq(sigma, sub_gamma_c, mi_m, qe + pe_t, n_eff, target_gap)

        max_q_thresh = _max_feasible_queries(_feas_thresh)

    if cardinality_cap_unbounded:
        max_q_non_adaptive: Optional[int] = None
    else:
        def _feas_non_adaptive(q: int) -> bool:
            if q <= 1:
                return True
            ln_q = _dd_ln_u64(q)
            mi_m, mi_e = _dd_frexp_pos(ln_q[0], ln_q[1])
            return _range_safe_dd_gap_leq(sigma, sub_gamma_c, mi_m, mi_e, n_eff, target_gap)

        max_q_non_adaptive = _max_feasible_queries(_feas_non_adaptive)

    return {
        "mutual_info_worst_case_nats": mi_worst,
        "mutual_info_thresholded_nats": mi_thresh,
        "mutual_info_non_adaptive_nats": mi_non_adaptive,
        "worst_case_gap": worst_gap,
        "thresholded_holdout_gap": thresh_gap,
        "non_adaptive_gap": non_adaptive_gap,
        "max_mutual_info_nats": max_mi,
        "max_queries_worst_case": max_q_worst,
        "max_queries_thresholded": max_q_thresh,
        "max_queries_non_adaptive": max_q_non_adaptive,
        "within_target_worst_case": bool(worst_gap <= target_gap),
        "within_target_thresholded": bool(thresh_gap <= target_gap),
        "cardinality_cap_unbounded": bool(cardinality_cap_unbounded),
    }


def sparse_holdout_bound(
    *,
    n_eff: float,
    sigma: float,
    n_queries: int,
    max_triggers_b0: int,
    alphabet_size_q: int = 2,
    sub_gamma_c: float = 0.0,
    hypothesis_space_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Reference sparse trigger-count-capped reusable-holdout transcript bound (TC-WP-2026-01 Prop. 3.5)."""
    for name, val in (("n_eff", n_eff), ("sigma", sigma), ("sub_gamma_c", sub_gamma_c)):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite")
    if n_eff <= 0.0 or sigma <= 0.0 or sub_gamma_c < 0.0:
        raise ValueError("invalid parameter domain")
    if isinstance(n_queries, bool) or not isinstance(n_queries, (int, np.integer)) or int(n_queries) < 1:
        raise ValueError("n_queries must be an integer >= 1")
    if isinstance(max_triggers_b0, bool) or not isinstance(max_triggers_b0, (int, np.integer)) or int(max_triggers_b0) < 0:
        raise ValueError("max_triggers_b0 must be an integer >= 0")
    if isinstance(alphabet_size_q, bool) or not isinstance(alphabet_size_q, (int, np.integer)) or int(alphabet_size_q) < 1:
        raise ValueError("alphabet_size_q must be an integer >= 1")
    if hypothesis_space_size is not None and (
        isinstance(hypothesis_space_size, bool)
        or not isinstance(hypothesis_space_size, (int, np.integer))
        or int(hypothesis_space_size) < 1
    ):
        raise ValueError("hypothesis_space_size must be an integer >= 1")

    t = int(n_queries)
    b0 = int(max_triggers_b0)
    q = int(alphabet_size_q)

    if b0 == 0:
        raw_exact_mi = 0.0
    elif b0 >= t:
        # Exact O(1) Binomial Theorem identity: sum_{j=0}^T C(T, j) Q^j = (1 + Q)^T.
        raw_exact_mi = float(t) * math.log1p(float(q))
    else:
        if b0 > MAX_SPARSE_EXACT_TRIGGERS:
            raise ValueError(
                f"exact streaming summation for 0 < max_triggers_b0 < n_queries requires max_triggers_b0 <= {MAX_SPARSE_EXACT_TRIGGERS}, got {b0}"
            )
        ln_q = math.log(float(q))
        max_lt = 0.0
        sum_exp = 1.0
        log_binom = 0.0
        for j in range(1, b0 + 1):
            log_binom += math.log(float(t - j + 1)) - math.log(float(j))
            lt = log_binom + float(j) * ln_q
            if lt > max_lt:
                sum_exp = sum_exp * math.exp(max_lt - lt) + 1.0
                max_lt = lt
            else:
                sum_exp += math.exp(lt - max_lt)
        raw_exact_mi = max_lt + math.log(sum_exp)

    if not math.isfinite(raw_exact_mi):
        raise ValueError("sparse_holdout_bound exact_transcript_mi_nats overflow")

    qt = float(q) * float(t)
    ln_qt1 = math.log1p(qt) if math.isfinite(qt) else math.log(float(q)) + math.log(float(t))
    raw_env_mi = 0.0 if b0 == 0 else float(b0) * ln_qt1
    if not math.isfinite(raw_env_mi):
        raise ValueError("sparse_holdout_bound log_envelope_mi_nats overflow")

    cap_m = math.log(float(hypothesis_space_size)) if hypothesis_space_size is not None else None
    exact_mi = min(raw_exact_mi, cap_m) if cap_m is not None else raw_exact_mi
    env_mi = min(raw_env_mi, cap_m) if cap_m is not None else raw_env_mi

    sparse_gap = _range_safe_sub_gamma_from_sigma(sigma, sub_gamma_c, exact_mi, n_eff)
    log_env_gap = _range_safe_sub_gamma_from_sigma(sigma, sub_gamma_c, env_mi, n_eff)

    return {
        "exact_transcript_mi_nats": exact_mi,
        "log_envelope_mi_nats": env_mi,
        "sparse_gap": sparse_gap,
        "log_envelope_gap": log_env_gap,
    }
