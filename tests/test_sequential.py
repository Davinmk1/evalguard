"""Monte Carlo and analytical verification for evalguard.sequential (SAVI)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from evalguard.sequential import (
    bernoulli_mixture_evalue,
    bernoulli_mixture_evalue_vec,
    confidence_sequence,
    naive_paired_ttest,
    naive_two_proportion_ztest,
    paired_normal_evalue,
    paired_normal_evalue_path,
    sequential_ab_test,
)


def test_bernoulli_mixture_type1_error_under_continuous_peeking() -> None:
    """Ville's inequality bound: empirical FPR <= alpha under peeking every 10 tasks."""
    rng = np.random.default_rng(202601)
    n_trials = 2000
    n_max = 500
    peeks = np.arange(10, n_max + 1, 10)
    alpha = 0.05
    threshold = 1.0 / alpha

    for p0 in (0.50, 0.85):
        a = rng.binomial(1, p0, size=(n_trials, n_max))
        b = rng.binomial(1, p0, size=(n_trials, n_max))
        ka = np.cumsum(a, axis=1)[:, peeks - 1]
        kb = np.cumsum(b, axis=1)[:, peeks - 1]
        na = np.broadcast_to(peeks[None, :], ka.shape)
        nb = na

        evals = bernoulli_mixture_evalue_vec(ka, na, kb, nb, tau=0.15)
        savi_fpr = float(np.mean(np.any(evals >= threshold, axis=1)))
        assert savi_fpr <= alpha, f"SAVI FPR {savi_fpr:.4f} exceeded alpha={alpha} at p0={p0}"

        # Confirm naive fixed-horizon z-test severely violates Type-I error under peeking.
        p_pool = (ka + kb) / (2.0 * na)
        with np.errstate(divide="ignore", invalid="ignore"):
            se = np.sqrt(p_pool * (1.0 - p_pool) * (2.0 / na))
            z = np.where(se > 0, (kb - ka) / (na * se), 0.0)
        z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
        naive_fpr = float(np.mean(np.any(np.abs(z) >= z_crit, axis=1)))
        assert naive_fpr > 0.20, f"Expected naive peeking FPR > 0.20, got {naive_fpr:.4f}"


def test_bernoulli_mixture_unbalanced_type1_and_power() -> None:
    """Valid under unbalanced allocation and high power (> 0.90) under real lift."""
    rng = np.random.default_rng(202602)
    alpha = 0.05

    # Unbalanced null: arm A gets 2/3 of traffic, arm B gets 1/3.
    n_trials = 1000
    peeks_a = np.arange(20, 401, 20)
    peeks_b = np.arange(10, 201, 10)
    a = rng.binomial(1, 0.60, size=(n_trials, 400))
    b = rng.binomial(1, 0.60, size=(n_trials, 200))
    ka = np.cumsum(a, axis=1)[:, peeks_a - 1]
    kb = np.cumsum(b, axis=1)[:, peeks_b - 1]
    evals_null = bernoulli_mixture_evalue_vec(
        ka,
        np.broadcast_to(peeks_a[None, :], ka.shape),
        kb,
        np.broadcast_to(peeks_b[None, :], kb.shape),
        tau=0.15,
    )
    assert float(np.mean(np.any(evals_null >= 1.0 / alpha, axis=1))) <= alpha

    # Alternative: p_a = 0.50 vs p_b = 0.70 at N = 300 per arm -> power > 0.90.
    n_power = 500
    n_arm = 300
    ka_alt = rng.binomial(n_arm, 0.50, size=n_power)
    kb_alt = rng.binomial(n_arm, 0.70, size=n_power)
    evals_alt = bernoulli_mixture_evalue_vec(
        ka_alt,
        np.full(n_power, n_arm),
        kb_alt,
        np.full(n_power, n_arm),
        tau=0.15,
    )
    power = float(np.mean(evals_alt >= 1.0 / alpha))
    assert power > 0.90, f"Expected Bernoulli SAVI power > 0.90, got {power:.4f}"


def test_paired_normal_evalue_type1_and_power() -> None:
    """Scale-invariant t-mixture and known-sigma mSPRT hold FPR <= alpha and power > 0.90."""
    rng = np.random.default_rng(202603)
    alpha = 0.05
    threshold = 1.0 / alpha

    # Null under continuous peeking at every single step t = 1..300 (unknown sigma = 2.3).
    n_trials = 2000
    n_max = 300
    diffs_null = rng.normal(0.0, 2.3, size=(n_trials, n_max))

    savi_rejects = 0
    known_sigma_rejects = 0
    naive_rejects = 0
    peeks = np.arange(10, n_max + 1, 10)
    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df=peeks - 1)

    for i in range(n_trials):
        row = diffs_null[i]
        path = paired_normal_evalue_path(row, tau=0.25)
        if np.any(path >= threshold):
            savi_rejects += 1

        path_known = paired_normal_evalue_path(row, tau=0.25 * 2.3, sigma=2.3)
        if np.any(path_known >= threshold):
            known_sigma_rejects += 1

        csum = np.cumsum(row)[peeks - 1]
        csum_sq = np.cumsum(row * row)[peeks - 1]
        means = csum / peeks
        var = np.maximum(0.0, (csum_sq - csum * csum / peeks) / (peeks - 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stats = np.where(var > 0, np.abs(means) / np.sqrt(var / peeks), 0.0)
        if np.any(t_stats >= t_crit):
            naive_rejects += 1

    assert savi_rejects / n_trials <= alpha
    assert known_sigma_rejects / n_trials <= alpha
    assert naive_rejects / n_trials > 0.20

    # Alternative power: standardized effect 0.30 over N = 250 -> power > 0.90.
    n_power = 500
    diffs_alt = rng.normal(0.30, 1.0, size=(n_power, 250))
    hits = sum(
        1 for i in range(n_power) if paired_normal_evalue(diffs_alt[i], tau=0.25) >= threshold
    )
    power = hits / n_power
    assert power > 0.90, f"Expected paired SAVI power > 0.90, got {power:.4f}"


def test_confidence_sequence_exact_duality_and_simultaneous_coverage() -> None:
    """Confidence sequence endpoints invert E(mu) == 1/alpha and hold simultaneous coverage."""
    rng = np.random.default_rng(202604)
    alpha = 0.05

    # Exact algebraic duality between confidence_sequence and paired_normal_evalue.
    sample = rng.normal(0.4, 1.7, size=80)
    for sigma in (None, 1.7):
        cs = confidence_sequence(sample, alpha=alpha, tau=0.3, sigma=sigma)
        lo, hi = cs.latest()
        assert math.isfinite(lo) and math.isfinite(hi) and lo < hi
        e_lo = paired_normal_evalue(sample, tau=0.3, null_mean=lo, sigma=sigma)
        e_hi = paired_normal_evalue(sample, tau=0.3, null_mean=hi, sigma=sigma)
        assert math.isclose(e_lo, 1.0 / alpha, rel_tol=1e-6)
        assert math.isclose(e_hi, 1.0 / alpha, rel_tol=1e-6)

    # Simultaneous time-uniform coverage P(forall t in 1..200: true_delta in CS_t) >= 1 - alpha.
    n_trials = 1500
    true_delta = 0.35
    covered = 0
    for _ in range(n_trials):
        diffs = rng.normal(true_delta, 1.5, size=200)
        cs = confidence_sequence(diffs, alpha=alpha, tau=0.25)
        if cs.contains_all(true_delta):
            covered += 1

    coverage = covered / n_trials
    # Binomial SE at p=0.95, n=1500 is ~0.0056; exact martingale guarantees true coverage >= 0.95.
    assert coverage >= 0.94, f"Simultaneous CS coverage {coverage:.4f} dropped below 0.94"


def test_sequential_edge_cases_and_wrappers() -> None:
    assert bernoulli_mixture_evalue(0, 0, 0, 0) == 1.0
    assert bernoulli_mixture_evalue(0, 50, 0, 50) <= 1.0
    assert bernoulli_mixture_evalue(50, 50, 50, 50) <= 1.0
    assert paired_normal_evalue([]) == 1.0
    assert paired_normal_evalue([0.0, 0.0, 0.0, 0.0]) == 1.0
    assert paired_normal_evalue([1.5]) == 1.0

    res = sequential_ab_test(50, 200, 120, 200, alpha=0.05, tau=0.15)
    assert res.reject is True
    assert res.evalue >= 20.0
    assert res.anytime_p_value <= 0.05
    assert math.isclose(res.delta_estimate or 0.0, 0.35)

    z_res = naive_two_proportion_ztest(50, 200, 120, 200)
    assert z_res.reject is True and z_res.p_value < 0.001

    t_res = naive_paired_ttest([0.5, 0.6, 0.4, 0.7, 0.5, 0.8])
    assert t_res.reject is True and t_res.p_value < 0.01

    cs_empty = confidence_sequence([])
    assert cs_empty.latest() == (-math.inf, math.inf)
    assert cs_empty.rejects_null() is False

    with pytest.raises(ValueError):
        bernoulli_mixture_evalue(10, 5, 1, 5)
    with pytest.raises(ValueError):
        bernoulli_mixture_evalue(1, 5, 1, 5, tau=0.0)
    with pytest.raises(ValueError):
        paired_normal_evalue([1.0, 2.0], tau=-0.1)
    with pytest.raises(ValueError):
        confidence_sequence([1.0, 2.0], alpha=1.2)
