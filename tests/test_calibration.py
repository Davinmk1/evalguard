"""Verification tests for evalguard.calibration."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from evalguard.calibration import (
    calibrate_judge_from_arrays,
    mcnemar_exact_counts,
    mcnemar_exact_test,
    rogan_gladen_calibrate,
    wilson_ci,
)


def test_rogan_gladen_exact_population_recovery() -> None:
    """In the noiseless population limit, Rogan-Gladen recovers true prevalence exactly."""
    q1 = 0.88
    q0 = 0.72
    for theta in (0.10, 0.35, 0.60, 0.90):
        p_obs = theta * q1 + (1.0 - theta) * (1.0 - q0)
        n_eval = 10_000
        k_eval = round(p_obs * n_eval)
        res = rogan_gladen_calibrate(
            k_eval=k_eval,
            n_eval=n_eval,
            tp_cal=880,
            n_pos_cal=1000,
            tn_cal=720,
            n_neg_cal=1000,
        )
        assert abs(res.theta_hat - theta) < 1e-3
        assert res.standard_error > res.se_eval_only
        assert res.ci_lower <= theta <= res.ci_upper


def test_rogan_gladen_unbiasedness_and_coverage_monte_carlo() -> None:
    """Monte Carlo verification of unbiasedness and ~95% CI coverage under noisy judge."""
    rng = np.random.default_rng(202611)
    q1_true = 0.88
    q0_true = 0.72
    n_eval = 500
    n_pos_cal = 100
    n_neg_cal = 100
    n_trials = 1000

    for theta_true in (0.15, 0.50, 0.85):
        p_obs_true = theta_true * q1_true + (1.0 - theta_true) * (1.0 - q0_true)
        k_evals = rng.binomial(n_eval, p_obs_true, size=n_trials)
        tps = rng.binomial(n_pos_cal, q1_true, size=n_trials)
        tns = rng.binomial(n_neg_cal, q0_true, size=n_trials)

        thetas: list[float] = []
        delta_hits = 0
        raw_means: list[float] = []

        for i in range(n_trials):
            res = rogan_gladen_calibrate(
                int(k_evals[i]),
                n_eval,
                int(tps[i]),
                n_pos_cal,
                int(tns[i]),
                n_neg_cal,
                alpha=0.05,
                method="delta",
            )
            thetas.append(res.theta_hat)
            raw_means.append(res.raw_pass_rate)
            if res.ci_lower <= theta_true <= res.ci_upper:
                delta_hits += 1

        mean_theta = float(np.mean(thetas))
        coverage = delta_hits / n_trials
        assert abs(mean_theta - theta_true) < 0.015, (
            f"Bias too large at theta={theta_true}: mean={mean_theta:.4f}"
        )
        assert 0.92 <= coverage <= 0.985, (
            f"Delta CI coverage out of range at theta={theta_true}: {coverage:.4f}"
        )
        if theta_true == 0.15:
            # Raw biased judge severely overstates low pass rates (~+20 pts).
            assert float(np.mean(raw_means)) - theta_true > 0.18

    # Verify bootstrap CI coverage on 300 trials at theta = 0.25.
    p_obs_25 = 0.25 * q1_true + 0.75 * (1.0 - q0_true)
    boot_hits = 0
    for i in range(300):
        res = rogan_gladen_calibrate(
            int(rng.binomial(n_eval, p_obs_25)),
            n_eval,
            int(rng.binomial(n_pos_cal, q1_true)),
            n_pos_cal,
            int(rng.binomial(n_neg_cal, q0_true)),
            n_neg_cal,
            alpha=0.05,
            method="bootstrap",
            n_bootstrap=1000,
            seed=10_000 + i,
        )
        if res.ci_lower <= 0.25 <= res.ci_upper:
            boot_hits += 1
    assert boot_hits / 300 >= 0.91


def test_rogan_gladen_rejects_degenerate_judge() -> None:
    """Degenerate or inverted judges (q1 + q0 <= 1) must raise ValueError."""
    with pytest.raises(ValueError, match="Degenerate judge"):
        rogan_gladen_calibrate(50, 100, 50, 100, 50, 100)
    with pytest.raises(ValueError, match="Degenerate judge"):
        rogan_gladen_calibrate(50, 100, 40, 100, 50, 100)
    with pytest.raises(ValueError, match="Degenerate judge"):
        rogan_gladen_calibrate(50, 100, 0, 50, 50, 50)


def test_calibrate_judge_from_arrays_and_clipping() -> None:
    eval_preds = [1] * 95 + [0] * 5
    cal_labels = [1] * 20 + [0] * 20
    cal_preds = [1] * 18 + [0] * 2 + [0] * 16 + [1] * 4
    res = calibrate_judge_from_arrays(eval_preds, cal_preds, cal_labels)
    assert res.theta_raw > 1.0
    assert res.theta_hat == 1.0
    assert res.q1_tpr == 0.90
    assert res.q0_tnr == 0.80


def test_wilson_ci_bounds_and_coverage() -> None:
    """Wilson score interval respects [0, 1], handles extremes, and achieves nominal coverage."""
    ci0 = wilson_ci(0, 50)
    assert ci0.estimate == 0.0
    assert ci0.lower == 0.0
    assert 0.05 < ci0.upper < 0.10

    ci1 = wilson_ci(50, 50)
    assert ci1.estimate == 1.0
    assert 0.90 < ci1.lower < 0.95
    assert ci1.upper == 1.0

    ci_mid = wilson_ci(50, 100)
    assert math.isclose(ci_mid.estimate, 0.5)
    assert math.isclose(ci_mid.lower + ci_mid.upper, 1.0, rel_tol=1e-9)

    # Exact analytical binomial coverage across p in [0.05, 0.95] at n = 100.
    n = 100
    intervals = [wilson_ci(k, n) for k in range(n + 1)]
    exact_coverages = []
    for p_true in np.linspace(0.05, 0.95, 19):
        pmf = stats.binom.pmf(np.arange(n + 1), n, p_true)
        cov = sum(
            float(pmf[k])
            for k in range(n + 1)
            if intervals[k].lower <= p_true <= intervals[k].upper
        )
        exact_coverages.append(cov)
    assert float(np.mean(exact_coverages)) >= 0.945
    assert min(exact_coverages) >= 0.93


def test_mcnemar_exact_paired_accuracy() -> None:
    """Exact McNemar matches binomial discordant test and captures paired accuracy delta."""
    res_tie = mcnemar_exact_counts(12, 12, n_total=100)
    assert res_tie.p_value == 1.0
    assert res_tie.reject is False
    assert res_tie.delta_estimate == 0.0

    res_zero = mcnemar_exact_counts(0, 0, n_total=50)
    assert res_zero.p_value == 1.0
    assert res_zero.reject is False

    outcomes_a = [1] * 60 + [0] * 25 + [1] * 5 + [0] * 10
    outcomes_b = [1] * 60 + [1] * 25 + [0] * 5 + [0] * 10
    res = mcnemar_exact_test(outcomes_a, outcomes_b)
    expected_p = float(stats.binomtest(25, 30, p=0.5, alternative="two-sided").pvalue)
    assert res.n01_b_wins == 25
    assert res.n10_a_wins == 5
    assert res.discordant == 30
    assert math.isclose(res.p_value, expected_p, rel_tol=1e-12)
    assert math.isclose(res.delta_estimate or 0.0, 0.20, rel_tol=1e-12)
    assert res.reject is True
