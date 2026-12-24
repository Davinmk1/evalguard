"""Safe Anytime-Valid Inference (SAVI) for sequential ML and LLM evaluation.

Provides non-asymptotic mixture e-values and anytime-valid confidence sequences
guaranteed by Ville's inequality to control Type-I error under arbitrary
optional stopping and continuous monitoring.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy import special, stats

_Q_NODES_RAW, _Q_WEIGHTS_RAW = np.polynomial.legendre.leggauss(16)
_Q_GRID: np.ndarray = 0.5 * (_Q_NODES_RAW + 1.0)
_LOG_Q_WEIGHTS: np.ndarray = np.log(0.5 * _Q_WEIGHTS_RAW)

_GH_NODES_RAW, _GH_WEIGHTS_RAW = np.polynomial.hermite.hermgauss(15)
_Z_GRID: np.ndarray = math.sqrt(2.0) * _GH_NODES_RAW
_LOG_Z_WEIGHTS: np.ndarray = np.log(_GH_WEIGHTS_RAW / math.sqrt(math.pi))
_LOG_MIX_WEIGHTS: np.ndarray = _LOG_Q_WEIGHTS[:, None] + _LOG_Z_WEIGHTS[None, :]


class SequentialTestResult(BaseModel):
    """Result of an anytime-valid sequential hypothesis test."""

    evalue: float = Field(ge=0.0)
    anytime_p_value: float = Field(ge=0.0, le=1.0)
    reject: bool
    alpha: float = Field(gt=0.0, lt=1.0)
    tau: float = Field(gt=0.0)
    n_a: int = Field(ge=0)
    n_b: int = Field(ge=0)
    estimate_a: float | None = None
    estimate_b: float | None = None
    delta_estimate: float | None = None


class ConfidenceSequenceResult(BaseModel):
    """Running anytime-valid (1 - alpha) confidence sequence."""

    alpha: float = Field(gt=0.0, lt=1.0)
    tau: float = Field(gt=0.0)
    sigma: float | None = None
    means: list[float]
    lower: list[float]
    upper: list[float]

    def contains_all(self, value: float) -> bool:
        """Return True iff value lies inside [lower[t], upper[t]] for all t."""
        return all(lo <= value <= hi for lo, hi in zip(self.lower, self.upper, strict=True))

    def latest(self) -> tuple[float, float]:
        """Return the final (lower, upper) interval."""
        if not self.lower:
            return (-math.inf, math.inf)
        return (self.lower[-1], self.upper[-1])

    def first_rejection_step(self, null_mean: float = 0.0) -> int | None:
        """Return 1-indexed step where null_mean is first excluded, or None."""
        for idx, (lo, hi) in enumerate(zip(self.lower, self.upper, strict=True), start=1):
            if null_mean < lo or null_mean > hi:
                return idx
        return None

    def rejects_null(self, null_mean: float = 0.0) -> bool:
        """Return True iff null_mean is excluded at any step in the sequence."""
        return self.first_rejection_step(null_mean=null_mean) is not None


class FixedHorizonTestResult(BaseModel):
    """Result of a classical fixed-horizon test (not valid under peeking)."""

    statistic: float
    p_value: float = Field(ge=0.0, le=1.0)
    reject: bool
    alpha: float = Field(gt=0.0, lt=1.0)


def _validate_tau(tau: float) -> None:
    if tau <= 0.0 or not math.isfinite(tau):
        raise ValueError(f"tau must be positive and finite, got {tau}")


def bernoulli_mixture_evalue_vec(
    k_a: np.ndarray,
    n_a: np.ndarray,
    k_b: np.ndarray,
    n_b: np.ndarray,
    tau: float = 0.15,
    *,
    allocation_ratio: float | None = None,
) -> np.ndarray:
    """Vectorized Turner-Grunwald RIPr Bernoulli-mixture e-value for two arms.

    For any baseline q in (0, 1), allocation weights (w_a, w_b) with w_a + w_b = 1,
    and difference delta keeping p_a = q - w_b * delta and p_b = q + w_a * delta in
    (0, 1), each component likelihood ratio against the Reverse Information Projection
    (RIPr) null Bernoulli(q) satisfies:

        E_p[ (p_a/q)^X ((1-p_a)/(1-q))^(1-X) ]^(w_a)
        * E_p[ (p_b/q)^Y ((1-p_b)/(1-q))^(1-Y) ]^(w_b) <= 1

    for EVERY unknown null rate p in [0, 1] simultaneously. Mixing over a fixed
    quadrature prior on (q, delta) yields a nonnegative supermartingale; by Ville's
    inequality, P_H0(exists t >= 1: E_t >= 1/alpha) <= alpha under arbitrary
    optional stopping.
    """
    _validate_tau(tau)
    if allocation_ratio is not None and not (0.0 < allocation_ratio < 1.0):
        raise ValueError(f"allocation_ratio must be in (0, 1), got {allocation_ratio}")

    ka = np.asarray(k_a, dtype=np.float64)
    na = np.asarray(n_a, dtype=np.float64)
    kb = np.asarray(k_b, dtype=np.float64)
    nb = np.asarray(n_b, dtype=np.float64)

    if np.any(na < 0) or np.any(nb < 0) or np.any(ka < 0) or np.any(kb < 0):
        raise ValueError("Counts and sample sizes must be non-negative.")
    if np.any(ka > na) or np.any(kb > nb):
        raise ValueError("Success counts cannot exceed sample sizes.")

    orig_shape = ka.shape
    ka_f = ka.reshape(-1)
    na_f = na.reshape(-1)
    kb_f = kb.reshape(-1)
    nb_f = nb.reshape(-1)
    active = (na_f > 0.0) & (nb_f > 0.0)
    out = np.ones(ka_f.size, dtype=np.float64)
    if not np.any(active):
        return out.reshape(orig_shape)

    ka_a = ka_f[active]
    na_a = na_f[active]
    kb_a = kb_f[active]
    nb_a = nb_f[active]

    if allocation_ratio is not None:
        wa_a = np.full_like(na_a, allocation_ratio)
    else:
        wa_a = na_a / (na_a + nb_a)

    # Chunk flattened inputs to keep peak memory bounded during large Monte Carlo runs.
    chunk_size = 4096
    res_active = np.empty(ka_a.size, dtype=np.float64)
    q_grid = _Q_GRID.reshape(1, -1, 1)
    log_q = np.log(q_grid)
    log_1mq = np.log1p(-q_grid)
    raw_d = (_Z_GRID * tau).reshape(1, 1, -1)
    log_w = _LOG_MIX_WEIGHTS.reshape(1, _Q_GRID.size, _Z_GRID.size)

    for start in range(0, ka_a.size, chunk_size):
        end = min(start + chunk_size, ka_a.size)
        ka_c = ka_a[start:end, None, None]
        na_c = na_a[start:end, None, None]
        kb_c = kb_a[start:end, None, None]
        nb_c = nb_a[start:end, None, None]
        wa_c = wa_a[start:end, None, None]
        wb_c = 1.0 - wa_c

        d_lo = np.maximum(-q_grid / wa_c, -(1.0 - q_grid) / wb_c)
        d_hi = np.minimum((1.0 - q_grid) / wa_c, q_grid / wb_c)
        scale_pos = np.maximum(0.99 * d_hi, 1e-12)
        scale_neg = np.maximum(-0.99 * d_lo, 1e-12)
        delta = np.where(
            raw_d >= 0.0,
            scale_pos * np.tanh(raw_d / scale_pos),
            scale_neg * np.tanh(raw_d / scale_neg),
        )
        pa = q_grid - wb_c * delta
        pb = q_grid + wa_c * delta

        log_lr = (
            ka_c * (np.log(pa) - log_q)
            + (na_c - ka_c) * (np.log1p(-pa) - log_1mq)
            + kb_c * (np.log(pb) - log_q)
            + (nb_c - kb_c) * (np.log1p(-pb) - log_1mq)
        )
        log_e = special.logsumexp(log_lr + log_w, axis=(1, 2))
        res_active[start:end] = np.exp(np.minimum(log_e, 700.0))

    out[active] = res_active
    return out.reshape(orig_shape)


def bernoulli_mixture_evalue(
    k_a: int,
    n_a: int,
    k_b: int,
    n_b: int,
    tau: float = 0.15,
    *,
    allocation_ratio: float | None = None,
) -> float:
    """Compute anytime-valid e-value testing H0: p_a = p_b for two Bernoulli arms.

    Args:
        k_a: Number of successes in arm A.
        n_a: Total trials in arm A.
        k_b: Number of successes in arm B.
        n_b: Total trials in arm B.
        tau: Prior standard deviation scale for p_b - p_a under the alternative.
        allocation_ratio: Optional fixed arm-A allocation probability in (0, 1).
            Defaults to n_a / (n_a + n_b).

    Returns:
        Non-negative e-value. Reject H0 at anytime-valid level alpha when E >= 1 / alpha.
    """
    _validate_tau(tau)
    if n_a < 0 or n_b < 0 or k_a < 0 or k_b < 0:
        raise ValueError("Counts and sample sizes must be non-negative.")
    if k_a > n_a or k_b > n_b:
        raise ValueError("Success counts cannot exceed sample sizes.")
    if n_a == 0 or n_b == 0:
        return 1.0

    val = bernoulli_mixture_evalue_vec(
        np.asarray(k_a, dtype=np.float64),
        np.asarray(n_a, dtype=np.float64),
        np.asarray(k_b, dtype=np.float64),
        np.asarray(n_b, dtype=np.float64),
        tau=tau,
        allocation_ratio=allocation_ratio,
    )
    return float(val)


def sequential_ab_test(
    k_a: int,
    n_a: int,
    k_b: int,
    n_b: int,
    *,
    alpha: float = 0.05,
    tau: float = 0.15,
) -> SequentialTestResult:
    """Run an anytime-valid two-arm Bernoulli A/B test with structured output."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    evalue = bernoulli_mixture_evalue(k_a, n_a, k_b, n_b, tau=tau)
    anytime_p = min(1.0, 1.0 / evalue) if evalue > 0.0 else 1.0
    est_a = (k_a / n_a) if n_a > 0 else None
    est_b = (k_b / n_b) if n_b > 0 else None
    delta = (est_b - est_a) if (est_a is not None and est_b is not None) else None
    return SequentialTestResult(
        evalue=evalue,
        anytime_p_value=anytime_p,
        reject=evalue >= (1.0 / alpha),
        alpha=alpha,
        tau=tau,
        n_a=n_a,
        n_b=n_b,
        estimate_a=est_a,
        estimate_b=est_b,
        delta_estimate=delta,
    )


def _validate_diffs(
    diffs: Sequence[float] | np.ndarray,
    tau: float,
    sigma: float | None,
) -> np.ndarray:
    if tau <= 0.0 or not math.isfinite(tau):
        raise ValueError(f"tau must be positive and finite, got {tau}")
    if sigma is not None and (sigma <= 0.0 or not math.isfinite(sigma)):
        raise ValueError(f"sigma must be positive and finite, got {sigma}")
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"diffs must be 1D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("diffs must contain only finite values.")
    return arr


def paired_normal_evalue(
    diffs: Sequence[float] | np.ndarray,
    tau: float = 0.25,
    *,
    null_mean: float = 0.0,
    sigma: float | None = None,
) -> float:
    """Compute anytime-valid mixture e-value for paired evaluation score differences.

    When ``sigma`` is provided, computes the exact Robbins/Howard normal-mixture
    mSPRT e-value valid for all ``sigma``-sub-Gaussian differences with mean
    ``null_mean``.

    When ``sigma`` is ``None`` (unknown variance), computes the exact
    scale-invariant sequential t-mixture e-value (Perez-Ortiz et al., 2024,
    Annals of Statistics) with Normal(0, tau^2) prior on standardized effect
    size (mu - null_mean) / sigma. This forms an exact nonnegative martingale
    for every unknown sigma > 0 under Gaussian differences.
    """
    arr = _validate_diffs(diffs, tau=tau, sigma=sigma)
    t = arr.size
    if t == 0:
        return 1.0

    x = arr - null_mean
    if sigma is not None:
        s_t = float(np.sum(x))
        var = sigma * sigma
        tau2 = tau * tau
        denom = var + t * tau2
        log_e = -0.5 * math.log1p(t * tau2 / var) + (tau2 * s_t * s_t) / (2.0 * var * denom)
        return float(math.exp(min(log_e, 700.0)))

    if t == 1:
        return 1.0

    mean_x = float(np.mean(x))
    sse = float(np.sum((x - mean_x) ** 2))
    q_t = sse + t * mean_x * mean_x
    if q_t <= 0.0:
        return 1.0

    r = 1.0 + t * tau * tau
    log_e = 0.5 * (t - 1) * math.log(r) - 0.5 * t * math.log1p((t * tau * tau * sse) / q_t)
    return float(math.exp(min(log_e, 700.0)))


def paired_normal_evalue_path(
    diffs: Sequence[float] | np.ndarray,
    tau: float = 0.25,
    *,
    null_mean: float = 0.0,
    sigma: float | None = None,
) -> np.ndarray:
    """Compute the full running trajectory of paired_normal_evalue for t = 1..n."""
    arr = _validate_diffs(diffs, tau=tau, sigma=sigma)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)

    x = arr - null_mean
    t = np.arange(1, n + 1, dtype=np.float64)
    csum = np.cumsum(x)

    if sigma is not None:
        var = sigma * sigma
        tau2 = tau * tau
        denom = var + t * tau2
        log_e = -0.5 * np.log1p(t * tau2 / var) + (tau2 * csum * csum) / (2.0 * var * denom)
        return np.exp(np.minimum(log_e, 700.0))

    csum_sq = np.cumsum(x * x)
    sse = np.maximum(0.0, csum_sq - (csum * csum) / t)
    q_t = csum_sq
    r = 1.0 + t * (tau * tau)

    log_e = np.zeros(n, dtype=np.float64)
    valid = (t >= 2.0) & (q_t > 0.0)
    ratio = np.zeros(n, dtype=np.float64)
    ratio[valid] = (t[valid] * (tau * tau) * sse[valid]) / q_t[valid]
    log_e[valid] = (
        0.5 * (t[valid] - 1.0) * np.log(r[valid])
        - 0.5 * t[valid] * np.log1p(ratio[valid])
    )
    return np.exp(np.minimum(log_e, 700.0))


def confidence_sequence(
    diffs: Sequence[float] | np.ndarray,
    alpha: float = 0.05,
    *,
    tau: float = 0.25,
    sigma: float | None = None,
) -> ConfidenceSequenceResult:
    """Construct an anytime-valid (1 - alpha) confidence sequence for the mean diff.

    Guarantees P(exists t >= 1: true_delta not in [lower[t], upper[t]]) <= alpha
    by exact inversion of ``paired_normal_evalue``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr = _validate_diffs(diffs, tau=tau, sigma=sigma)
    n = arr.size
    if n == 0:
        return ConfidenceSequenceResult(
            alpha=alpha,
            tau=tau,
            sigma=sigma,
            means=[],
            lower=[],
            upper=[],
        )

    t = np.arange(1, n + 1, dtype=np.float64)
    csum = np.cumsum(arr)
    means = csum / t

    if sigma is not None:
        rho = (tau * tau) / (sigma * sigma)
        factor = 1.0 + t * rho
        half_width = sigma * np.sqrt((factor / (t * t * rho)) * np.log(factor / (alpha * alpha)))
        lower = means - half_width
        upper = means + half_width
        return ConfidenceSequenceResult(
            alpha=alpha,
            tau=tau,
            sigma=sigma,
            means=means.tolist(),
            lower=lower.tolist(),
            upper=upper.tolist(),
        )

    csum_sq = np.cumsum(arr * arr)
    sse = np.maximum(0.0, csum_sq - (csum * csum) / t)
    r = 1.0 + t * (tau * tau)

    lower = np.full(n, -np.inf, dtype=np.float64)
    upper = np.full(n, np.inf, dtype=np.float64)

    if n >= 2:
        t2 = t[1:]
        r2 = r[1:]
        log_c = (np.log(r2) - 2.0 * math.log(alpha)) / t2
        log_r = np.log(r2)
        bounded = log_c < log_r
        if np.any(bounded):
            c_b = np.exp(log_c[bounded])
            r_b = r2[bounded]
            t_b = t2[bounded]
            sse_b = sse[1:][bounded]
            u_b = (c_b - 1.0) / (1.0 - c_b / r_b)
            hw = np.sqrt((sse_b * u_b) / t_b)
            idx = np.nonzero(bounded)[0] + 1
            lower[idx] = means[idx] - hw
            upper[idx] = means[idx] + hw

    return ConfidenceSequenceResult(
        alpha=alpha,
        tau=tau,
        sigma=None,
        means=means.tolist(),
        lower=lower.tolist(),
        upper=upper.tolist(),
    )


def naive_two_proportion_ztest(
    k_a: int,
    n_a: int,
    k_b: int,
    n_b: int,
    *,
    alpha: float = 0.05,
) -> FixedHorizonTestResult:
    """Fixed-horizon two-proportion pooled z-test (invalid under optional stopping)."""
    if n_a <= 0 or n_b <= 0:
        raise ValueError("Sample sizes must be positive.")
    if not (0 <= k_a <= n_a and 0 <= k_b <= n_b):
        raise ValueError("Success counts must be within [0, n].")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    p_a = k_a / n_a
    p_b = k_b / n_b
    p_pool = (k_a + k_b) / (n_a + n_b)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b))
    if se == 0.0:
        return FixedHorizonTestResult(statistic=0.0, p_value=1.0, reject=False, alpha=alpha)

    z = (p_b - p_a) / se
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return FixedHorizonTestResult(statistic=z, p_value=p_val, reject=p_val < alpha, alpha=alpha)


def naive_paired_ttest(
    diffs: Sequence[float] | np.ndarray,
    *,
    null_mean: float = 0.0,
    alpha: float = 0.05,
) -> FixedHorizonTestResult:
    """Fixed-horizon one-sample paired t-test (invalid under optional stopping)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    arr = np.asarray(diffs, dtype=np.float64) - null_mean
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("diffs must be a 1D sequence with at least 2 observations.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("diffs must contain only finite values.")

    n = arr.size
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0:
        if mean == 0.0:
            return FixedHorizonTestResult(statistic=0.0, p_value=1.0, reject=False, alpha=alpha)
        return FixedHorizonTestResult(
            statistic=math.copysign(math.inf, mean),
            p_value=0.0,
            reject=True,
            alpha=alpha,
        )

    t_stat = mean / (sd / math.sqrt(n))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    return FixedHorizonTestResult(
        statistic=t_stat,
        p_value=p_val,
        reject=p_val < alpha,
        alpha=alpha,
    )
