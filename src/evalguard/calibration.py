"""Noisy LLM-judge calibration and binary evaluation confidence intervals.

Implements Rogan-Gladen prevalence correction with full propagation of both
evaluation-set and calibration-set variance (delta-method and Jeffreys
Beta-posterior bootstrap), Wilson score binomial intervals, and the exact
two-sided McNemar test for paired binary outcomes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy import stats


class RoganGladenResult(BaseModel):
    """Prevalence-corrected pass-rate estimate and uncertainty bounds."""

    raw_pass_rate: float = Field(ge=0.0, le=1.0)
    theta_raw: float
    theta_hat: float = Field(ge=0.0, le=1.0)
    ci_lower: float = Field(ge=0.0, le=1.0)
    ci_upper: float = Field(ge=0.0, le=1.0)
    standard_error: float = Field(ge=0.0)
    se_eval_only: float = Field(ge=0.0)
    q1_tpr: float = Field(ge=0.0, le=1.0)
    q0_tnr: float = Field(ge=0.0, le=1.0)
    youden_j: float = Field(gt=0.0, le=1.0)
    n_eval: int = Field(ge=1)
    n_pos_cal: int = Field(ge=1)
    n_neg_cal: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    method: Literal["delta", "bootstrap"]


class BinomialCIResult(BaseModel):
    """Wilson score binomial confidence interval."""

    estimate: float = Field(ge=0.0, le=1.0)
    lower: float = Field(ge=0.0, le=1.0)
    upper: float = Field(ge=0.0, le=1.0)
    k: int = Field(ge=0)
    n: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)


class McNemarResult(BaseModel):
    """Exact two-sided McNemar test result for paired binary outcomes."""

    n01_b_wins: int = Field(ge=0)
    n10_a_wins: int = Field(ge=0)
    discordant: int = Field(ge=0)
    n_total: int | None = None
    delta_estimate: float | None = None
    odds_ratio: float | None = None
    p_value: float = Field(ge=0.0, le=1.0)
    reject: bool
    alpha: float = Field(gt=0.0, lt=1.0)


def rogan_gladen_calibrate(
    k_eval: int,
    n_eval: int,
    tp_cal: int,
    n_pos_cal: int,
    tn_cal: int,
    n_neg_cal: int,
    *,
    alpha: float = 0.05,
    method: Literal["delta", "bootstrap"] = "delta",
    n_bootstrap: int = 4000,
    seed: int | None = None,
) -> RoganGladenResult:
    """Correct a noisy judge's observed pass rate via Rogan-Gladen estimation.

    Given an automated judge evaluated on ``n_eval`` unlabeled tasks with
    ``k_eval`` predicted passes, plus a gold-labeled calibration set measuring
    sensitivity ``q1 = tp_cal / n_pos_cal`` and specificity
    ``q0 = tn_cal / n_neg_cal``, estimates the true pass rate:

        theta_hat = clip((p_hat + q0 - 1) / (q1 + q0 - 1), 0, 1)

    and propagates both evaluation-set and calibration-set binomial uncertainty
    into the (1 - alpha) confidence interval.
    """
    if n_eval < 1 or n_pos_cal < 1 or n_neg_cal < 1:
        raise ValueError("n_eval, n_pos_cal, and n_neg_cal must all be >= 1.")
    if not (0 <= k_eval <= n_eval):
        raise ValueError("k_eval must be in [0, n_eval].")
    if not (0 <= tp_cal <= n_pos_cal):
        raise ValueError("tp_cal must be in [0, n_pos_cal].")
    if not (0 <= tn_cal <= n_neg_cal):
        raise ValueError("tn_cal must be in [0, n_neg_cal].")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if method not in ("delta", "bootstrap"):
        raise ValueError(f"method must be 'delta' or 'bootstrap', got {method!r}")

    p_hat = k_eval / n_eval
    q1 = tp_cal / n_pos_cal
    q0 = tn_cal / n_neg_cal
    denom = q1 + q0 - 1.0
    if denom <= 0.0:
        raise ValueError(
            f"Degenerate judge: q1 + q0 = {q1 + q0:.4f} <= 1.0; "
            "true pass rate is unidentifiable."
        )

    theta_raw = (p_hat + q0 - 1.0) / denom
    theta_hat = float(np.clip(theta_raw, 0.0, 1.0))

    # Laplace-smoothed binomial variance components prevent zero-variance collapse
    # when calibration or eval counts hit 0 or n while agreeing closely in the interior.
    p_var = ((k_eval + 1.0) / (n_eval + 2.0)) * (1.0 - (k_eval + 1.0) / (n_eval + 2.0)) / (
        n_eval + 2.0
    )
    q1_var = ((tp_cal + 1.0) / (n_pos_cal + 2.0)) * (
        1.0 - (tp_cal + 1.0) / (n_pos_cal + 2.0)
    ) / (n_pos_cal + 2.0)
    q0_var = ((tn_cal + 1.0) / (n_neg_cal + 2.0)) * (
        1.0 - (tn_cal + 1.0) / (n_neg_cal + 2.0)
    ) / (n_neg_cal + 2.0)

    var_eval_only = p_var / (denom * denom)
    var_total = (
        p_var + (theta_hat * theta_hat) * q1_var + ((1.0 - theta_hat) ** 2) * q0_var
    ) / (denom * denom)
    se_eval_only = math.sqrt(var_eval_only)
    se_total = math.sqrt(var_total)

    if method == "delta":
        z = float(stats.norm.ppf(1.0 - alpha / 2.0))
        ci_lower = float(np.clip(theta_hat - z * se_total, 0.0, 1.0))
        ci_upper = float(np.clip(theta_hat + z * se_total, 0.0, 1.0))
    else:
        if n_bootstrap < 100:
            raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap}")
        rng = np.random.default_rng(seed)
        p_s = rng.beta(k_eval + 0.5, n_eval - k_eval + 0.5, size=n_bootstrap)
        q1_s = rng.beta(tp_cal + 0.5, n_pos_cal - tp_cal + 0.5, size=n_bootstrap)
        q0_s = rng.beta(tn_cal + 0.5, n_neg_cal - tn_cal + 0.5, size=n_bootstrap)
        denom_s = q1_s + q0_s - 1.0
        valid = denom_s > 1e-6
        if not np.any(valid):
            raise ValueError("All bootstrap draws produced degenerate judges (q1 + q0 <= 1).")
        theta_s = np.clip((p_s[valid] + q0_s[valid] - 1.0) / denom_s[valid], 0.0, 1.0)
        ci_lower = float(np.quantile(theta_s, alpha / 2.0))
        ci_upper = float(np.quantile(theta_s, 1.0 - alpha / 2.0))
        se_total = float(np.std(theta_s, ddof=1))

    return RoganGladenResult(
        raw_pass_rate=p_hat,
        theta_raw=theta_raw,
        theta_hat=theta_hat,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        standard_error=se_total,
        se_eval_only=se_eval_only,
        q1_tpr=q1,
        q0_tnr=q0,
        youden_j=denom,
        n_eval=n_eval,
        n_pos_cal=n_pos_cal,
        n_neg_cal=n_neg_cal,
        alpha=alpha,
        method=method,
    )


def _to_binary_array(values: Sequence[int | bool] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D sequence.")
    if arr.dtype == bool:
        return arr.astype(np.int64)
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError(f"{name} must contain only binary values (0/1 or bool).")
    return arr.astype(np.int64)


def calibrate_judge_from_arrays(
    eval_preds: Sequence[int | bool] | np.ndarray,
    cal_preds: Sequence[int | bool] | np.ndarray,
    cal_labels: Sequence[int | bool] | np.ndarray,
    *,
    alpha: float = 0.05,
    method: Literal["delta", "bootstrap"] = "delta",
    n_bootstrap: int = 4000,
    seed: int | None = None,
) -> RoganGladenResult:
    """Run Rogan-Gladen calibration directly from binary prediction/label arrays."""
    ev = _to_binary_array(eval_preds, "eval_preds")
    cp = _to_binary_array(cal_preds, "cal_preds")
    cl = _to_binary_array(cal_labels, "cal_labels")
    if cp.size != cl.size:
        raise ValueError("cal_preds and cal_labels must have equal length.")

    pos_mask = cl == 1
    neg_mask = cl == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Calibration set must contain both positive (1) and negative (0) labels.")

    tp = int(np.sum(cp[pos_mask] == 1))
    tn = int(np.sum(cp[neg_mask] == 0))
    return rogan_gladen_calibrate(
        k_eval=int(np.sum(ev)),
        n_eval=int(ev.size),
        tp_cal=tp,
        n_pos_cal=n_pos,
        tn_cal=tn,
        n_neg_cal=n_neg,
        alpha=alpha,
        method=method,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def wilson_ci(k: int, n: int, *, alpha: float = 0.05) -> BinomialCIResult:
    """Compute the Wilson score (1 - alpha) confidence interval for a binomial proportion."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if not (0 <= k <= n):
        raise ValueError(f"k must be in [0, {n}], got {k}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    p = k / n
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))

    return BinomialCIResult(
        estimate=p,
        lower=max(0.0, center - half),
        upper=min(1.0, center + half),
        k=k,
        n=n,
        alpha=alpha,
    )


def mcnemar_exact_counts(
    n01_b_wins: int,
    n10_a_wins: int,
    *,
    n_total: int | None = None,
    alpha: float = 0.05,
) -> McNemarResult:
    """Run exact two-sided McNemar test from discordant pair counts.

    Args:
        n01_b_wins: Tasks where A failed (0) and B passed (1).
        n10_a_wins: Tasks where A passed (1) and B failed (0).
        n_total: Optional total number of paired tasks (for delta_estimate).
        alpha: Significance threshold.
    """
    if n01_b_wins < 0 or n10_a_wins < 0:
        raise ValueError("Discordant counts must be non-negative.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    discordant = n01_b_wins + n10_a_wins
    if n_total is not None and n_total < discordant:
        raise ValueError("n_total cannot be smaller than n01 + n10.")

    if discordant == 0:
        p_val = 1.0
        odds_ratio: float | None = 1.0
    else:
        p_val = float(
            stats.binomtest(n01_b_wins, discordant, p=0.5, alternative="two-sided").pvalue
        )
        odds_ratio = math.inf if n10_a_wins == 0 else (n01_b_wins / n10_a_wins)

    delta = ((n01_b_wins - n10_a_wins) / n_total) if (n_total is not None and n_total > 0) else None

    return McNemarResult(
        n01_b_wins=n01_b_wins,
        n10_a_wins=n10_a_wins,
        discordant=discordant,
        n_total=n_total,
        delta_estimate=delta,
        odds_ratio=odds_ratio,
        p_value=p_val,
        reject=p_val < alpha,
        alpha=alpha,
    )


def mcnemar_exact_test(
    outcomes_a: Sequence[int | bool] | np.ndarray,
    outcomes_b: Sequence[int | bool] | np.ndarray,
    *,
    alpha: float = 0.05,
) -> McNemarResult:
    """Run exact two-sided McNemar test on paired binary evaluation outcomes."""
    a = _to_binary_array(outcomes_a, "outcomes_a")
    b = _to_binary_array(outcomes_b, "outcomes_b")
    if a.size != b.size:
        raise ValueError("outcomes_a and outcomes_b must have equal length.")

    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    return mcnemar_exact_counts(n01, n10, n_total=int(a.size), alpha=alpha)
