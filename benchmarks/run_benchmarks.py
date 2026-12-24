"""Reproducible empirical benchmarks for evalguard.

Runs three quantitative experiments and writes verified metrics to
``benchmarks/results.json`` plus publication-grade figures to ``figures/``:

1. Optional-stopping Type-I error & power (5,000 Monte Carlo trials, peeking
   every 10 tasks up to N=500): naive fixed-horizon z/t tests vs SAVI e-values.
2. Biased LLM-judge calibration (2,000 Monte Carlo trials per prevalence,
   TPR=0.88, TNR=0.72): raw judge vs Rogan-Gladen with full eval + calibration
   variance propagation.
3. Planted contamination canary benchmark: 200 clean code/text items + 60
   planted leaks (20 exact, 20 whitespace/comment-perturbed, 20 AST-renamed).
"""

from __future__ import annotations

import ast
import builtins
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from evalguard.calibration import rogan_gladen_calibrate, wilson_ci
from evalguard.contamination import ContaminationAuditor
from evalguard.sequential import bernoulli_mixture_evalue_vec, paired_normal_evalue_path

ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "figures"
RESULTS_PATH = ROOT / "benchmarks" / "results.json"

# Desaturated publication palette
NAVY = "#1B365D"
CRIMSON = "#B22222"
TEAL = "#1F7A8C"
AMBER = "#C67B0E"
SLATE = "#5C6B73"
LIGHT_BG = "#F7F9FB"


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 8.8,
            "figure.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def run_peeking_benchmark() -> dict[str, Any]:
    """5,000-trial Monte Carlo optional-stopping simulation (N=10..500, step 10)."""
    rng = np.random.default_rng(20261224)
    n_trials = 5000
    n_max = 500
    peeks = np.arange(10, n_max + 1, 10)
    alpha = 0.05
    e_threshold = 1.0 / alpha
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    t_crit = stats.t.ppf(1.0 - alpha / 2.0, df=peeks - 1)

    # --- H0: Bernoulli A/B (p_a = p_b = 0.50) ---
    a_null = rng.binomial(1, 0.50, size=(n_trials, n_max))
    b_null = rng.binomial(1, 0.50, size=(n_trials, n_max))
    ka_null = np.cumsum(a_null, axis=1)[:, peeks - 1]
    kb_null = np.cumsum(b_null, axis=1)[:, peeks - 1]
    na_grid = np.broadcast_to(peeks[None, :], ka_null.shape)

    # Compute Bernoulli mixture e-values in chunks to keep memory modest.
    bern_e_null = np.empty_like(ka_null, dtype=np.float64)
    chunk = 500
    for start in range(0, n_trials, chunk):
        end = min(start + chunk, n_trials)
        bern_e_null[start:end] = bernoulli_mixture_evalue_vec(
            ka_null[start:end],
            na_grid[start:end],
            kb_null[start:end],
            na_grid[start:end],
            tau=0.15,
        )

    p_pool = (ka_null + kb_null) / (2.0 * na_grid)
    with np.errstate(divide="ignore", invalid="ignore"):
        se_z = np.sqrt(p_pool * (1.0 - p_pool) * (2.0 / na_grid))
        z_stat = np.where(se_z > 0.0, (kb_null - ka_null) / (na_grid * se_z), 0.0)

    naive_z_cum_fpr = np.mean(
        np.maximum.accumulate(np.abs(z_stat) >= z_crit, axis=1), axis=0
    )
    savi_bern_cum_fpr = np.mean(
        np.maximum.accumulate(bern_e_null >= e_threshold, axis=1), axis=0
    )

    # --- H0: Paired Normal (mu = 0, sigma = 1.0) ---
    diffs_null = rng.normal(0.0, 1.0, size=(n_trials, n_max))
    csum = np.cumsum(diffs_null, axis=1)[:, peeks - 1]
    csum_sq = np.cumsum(diffs_null * diffs_null, axis=1)[:, peeks - 1]
    means = csum / peeks[None, :]
    var = np.maximum(0.0, (csum_sq - (csum * csum) / peeks[None, :]) / (peeks[None, :] - 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(var > 0.0, np.abs(means) / np.sqrt(var / peeks[None, :]), 0.0)
    naive_t_cum_fpr = np.mean(
        np.maximum.accumulate(t_stat >= t_crit[None, :], axis=1), axis=0
    )

    paired_e_null = np.empty((n_trials, peeks.size), dtype=np.float64)
    for i in range(n_trials):
        paired_e_null[i] = paired_normal_evalue_path(diffs_null[i], tau=0.25)[peeks - 1]
    savi_paired_cum_fpr = np.mean(
        np.maximum.accumulate(paired_e_null >= e_threshold, axis=1), axis=0
    )

    # --- H1: Power under real effect sizes (2,000 trials) ---
    n_power = 2000
    a_alt = rng.binomial(1, 0.50, size=(n_power, n_max))
    b_alt = rng.binomial(1, 0.65, size=(n_power, n_max))
    ka_alt = np.cumsum(a_alt, axis=1)[:, peeks - 1]
    kb_alt = np.cumsum(b_alt, axis=1)[:, peeks - 1]
    na_alt = np.broadcast_to(peeks[None, :], ka_alt.shape)
    bern_e_alt = np.empty_like(ka_alt, dtype=np.float64)
    for start in range(0, n_power, chunk):
        end = min(start + chunk, n_power)
        bern_e_alt[start:end] = bernoulli_mixture_evalue_vec(
            ka_alt[start:end],
            na_alt[start:end],
            kb_alt[start:end],
            na_alt[start:end],
            tau=0.15,
        )
    savi_bern_power = np.mean(
        np.maximum.accumulate(bern_e_alt >= e_threshold, axis=1), axis=0
    )

    diffs_alt = rng.normal(0.25, 1.0, size=(n_power, n_max))
    paired_e_alt = np.empty((n_power, peeks.size), dtype=np.float64)
    for i in range(n_power):
        paired_e_alt[i] = paired_normal_evalue_path(diffs_alt[i], tau=0.25)[peeks - 1]
    savi_paired_power = np.mean(
        np.maximum.accumulate(paired_e_alt >= e_threshold, axis=1), axis=0
    )

    # --- Plot figures/peeking_fpr.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))

    ax1.axhspan(0.0, alpha, color="#E6F4F1", alpha=0.7, zorder=0)
    ax1.axhline(alpha, color="#222222", linestyle="--", linewidth=1.1, label="Nominal alpha = 0.05")
    ax1.plot(
        peeks,
        naive_t_cum_fpr,
        color=CRIMSON,
        linewidth=2.0,
        label=f"Naive paired t-test (p < 0.05): {naive_t_cum_fpr[-1]:.1%}",
    )
    ax1.plot(
        peeks,
        naive_z_cum_fpr,
        color=AMBER,
        linewidth=2.0,
        linestyle="-.",
        label=f"Naive 2-prop z-test (p < 0.05): {naive_z_cum_fpr[-1]:.1%}",
    )
    ax1.plot(
        peeks,
        savi_paired_cum_fpr,
        color=NAVY,
        linewidth=2.2,
        label=f"evalguard paired e-value (E >= 20): {savi_paired_cum_fpr[-1]:.2%}",
    )
    ax1.plot(
        peeks,
        savi_bern_cum_fpr,
        color=TEAL,
        linewidth=2.2,
        linestyle="--",
        label=f"evalguard Bernoulli e-value (E >= 20): {savi_bern_cum_fpr[-1]:.2%}",
    )
    ax1.set_title("Type-I Error Under Optional Stopping (H0: delta = 0)")
    ax1.set_xlabel("Maximum evaluation horizon N (peeking every 10 tasks)")
    ax1.set_ylabel("Cumulative empirical FPR (5,000 trials)")
    ax1.set_xlim(10, n_max)
    ax1.set_ylim(0.0, max(0.47, float(max(naive_t_cum_fpr[-1], naive_z_cum_fpr[-1])) + 0.14))
    ax1.legend(loc="upper left")

    ax2.axhline(0.90, color=SLATE, linestyle=":", linewidth=1.0, label="90% power reference")
    ax2.plot(
        peeks,
        savi_paired_power,
        color=NAVY,
        linewidth=2.2,
        label=f"Paired e-value (delta=0.25 sigma): {savi_paired_power[-1]:.1%}",
    )
    ax2.plot(
        peeks,
        savi_bern_power,
        color=TEAL,
        linewidth=2.2,
        linestyle="--",
        label=f"Bernoulli e-value (0.50 vs 0.65): {savi_bern_power[-1]:.1%}",
    )
    ax2.set_title("Anytime Detection Power Under Real Lift (H1)")
    ax2.set_xlabel("Maximum evaluation horizon N (peeking every 10 tasks)")
    ax2.set_ylabel("Cumulative detection power (2,000 trials)")
    ax2.set_xlim(10, n_max)
    ax2.set_ylim(0.0, 1.03)
    ax2.legend(loc="lower right")

    fig.tight_layout(pad=1.6)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "peeking_fpr.png")
    plt.close(fig)

    return {
        "n_trials_h0": n_trials,
        "n_trials_h1": n_power,
        "n_max": n_max,
        "peek_every": 10,
        "alpha": alpha,
        "naive_z_fpr_at_500": float(naive_z_cum_fpr[-1]),
        "naive_t_fpr_at_500": float(naive_t_cum_fpr[-1]),
        "savi_bernoulli_fpr_at_500": float(savi_bern_cum_fpr[-1]),
        "savi_paired_fpr_at_500": float(savi_paired_cum_fpr[-1]),
        "savi_bernoulli_power_at_500_050_vs_065": float(savi_bern_power[-1]),
        "savi_paired_power_at_500_d025": float(savi_paired_power[-1]),
    }


def run_judge_calibration_benchmark() -> dict[str, Any]:
    """2,000-trial simulation of biased LLM judge (TPR=0.88, TNR=0.72)."""
    rng = np.random.default_rng(20261225)
    n_trials = 2000
    q1_true = 0.88
    q0_true = 0.72
    n_eval = 500
    n_pos_cal = 100
    n_neg_cal = 100
    alpha = 0.05
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    thetas = [0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.90]

    per_theta: list[dict[str, Any]] = []

    for theta in thetas:
        p_obs = theta * q1_true + (1.0 - theta) * (1.0 - q0_true)
        k_evals = rng.binomial(n_eval, p_obs, size=n_trials)
        tps = rng.binomial(n_pos_cal, q1_true, size=n_trials)
        tns = rng.binomial(n_neg_cal, q0_true, size=n_trials)

        raw_rates = np.empty(n_trials)
        rg_hats = np.empty(n_trials)
        raw_wilson_cov = 0
        eval_only_cov = 0
        rg_delta_cov = 0
        rg_boot_cov = 0

        for i in range(n_trials):
            ke = int(k_evals[i])
            tp = int(tps[i])
            tn = int(tns[i])

            w = wilson_ci(ke, n_eval, alpha=alpha)
            raw_rates[i] = w.estimate
            if w.lower <= theta <= w.upper:
                raw_wilson_cov += 1

            rg = rogan_gladen_calibrate(
                ke, n_eval, tp, n_pos_cal, tn, n_neg_cal, alpha=alpha, method="delta"
            )
            rg_hats[i] = rg.theta_hat
            if rg.ci_lower <= theta <= rg.ci_upper:
                rg_delta_cov += 1

            lo_ev = max(0.0, rg.theta_hat - z * rg.se_eval_only)
            hi_ev = min(1.0, rg.theta_hat + z * rg.se_eval_only)
            if lo_ev <= theta <= hi_ev:
                eval_only_cov += 1

        # Vectorized Jeffreys Beta-posterior bootstrap across all 2,000 trials (600 draws/trial).
        n_boot = 600
        p_s = rng.beta(
            k_evals[:, None] + 0.5, (n_eval - k_evals)[:, None] + 0.5, size=(n_trials, n_boot)
        )
        q1_s = rng.beta(
            tps[:, None] + 0.5, (n_pos_cal - tps)[:, None] + 0.5, size=(n_trials, n_boot)
        )
        q0_s = rng.beta(
            tns[:, None] + 0.5, (n_neg_cal - tns)[:, None] + 0.5, size=(n_trials, n_boot)
        )
        denom_s = np.maximum(q1_s + q0_s - 1.0, 1e-6)
        theta_s = np.clip((p_s + q0_s - 1.0) / denom_s, 0.0, 1.0)
        b_lo = np.quantile(theta_s, alpha / 2.0, axis=1)
        b_hi = np.quantile(theta_s, 1.0 - alpha / 2.0, axis=1)
        rg_boot_cov = int(np.sum((b_lo <= theta) & (theta <= b_hi)))

        per_theta.append(
            {
                "true_theta": theta,
                "raw_mean": float(np.mean(raw_rates)),
                "raw_bias": float(np.mean(raw_rates) - theta),
                "rg_mean": float(np.mean(rg_hats)),
                "rg_bias": float(np.mean(rg_hats) - theta),
                "rg_std": float(np.std(rg_hats, ddof=1)),
                "raw_wilson_coverage": raw_wilson_cov / n_trials,
                "rg_eval_only_coverage": eval_only_cov / n_trials,
                "rg_delta_coverage": rg_delta_cov / n_trials,
                "rg_bootstrap_coverage": rg_boot_cov / n_trials,
            }
        )

    # --- Plot figures/judge_calibration.png ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    xs = [row["true_theta"] for row in per_theta]
    raw_means = [row["raw_mean"] for row in per_theta]
    rg_means = [row["rg_mean"] for row in per_theta]
    rg_stds = [row["rg_std"] for row in per_theta]

    ax1.plot(
        [0.05, 0.95],
        [0.05, 0.95],
        color="#222222",
        linestyle="--",
        linewidth=1.1,
        label="Unbiased identity (y = x)",
    )
    ax1.plot(
        xs,
        raw_means,
        color=CRIMSON,
        marker="o",
        linewidth=2.0,
        label="Raw noisy judge (TPR=0.88, TNR=0.72)",
    )
    ax1.plot(
        xs,
        rg_means,
        color=NAVY,
        marker="s",
        linewidth=2.2,
        label="evalguard Rogan-Gladen corrected",
    )
    ax1.fill_between(
        xs,
        [m - s for m, s in zip(rg_means, rg_stds, strict=True)],
        [m + s for m, s in zip(rg_means, rg_stds, strict=True)],
        color=NAVY,
        alpha=0.14,
        label="Rogan-Gladen +/- 1 SD",
    )
    bias_10 = per_theta[0]["raw_bias"]
    ax1.annotate(
        f"+{bias_10 * 100:.1f} pp raw bias",
        xy=(0.10, raw_means[0] + 0.015),
        xytext=(0.13, 0.56),
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 1.2},
        fontsize=9.0,
        color=CRIMSON,
        fontweight="bold",
    )
    ax1.set_title("Pass-Rate Recovery Under Biased LLM Judge")
    ax1.set_xlabel("True pass rate (theta)")
    ax1.set_ylabel("Mean reported pass rate (2,000 trials)")
    ax1.set_xlim(0.05, 0.95)
    ax1.set_ylim(0.0, 1.0)
    ax1.legend(loc="lower right")

    ax2.axhline(0.95, color="#222222", linestyle="--", linewidth=1.1, label="Nominal 95% coverage")
    ax2.plot(
        xs,
        [r["raw_wilson_coverage"] for r in per_theta],
        color=CRIMSON,
        marker="o",
        linewidth=2.0,
        label="Raw judge + Wilson CI",
    )
    ax2.plot(
        xs,
        [r["rg_eval_only_coverage"] for r in per_theta],
        color=AMBER,
        marker="^",
        linewidth=1.9,
        linestyle="-.",
        label="Rogan-Gladen (eval variance only)",
    )
    ax2.plot(
        xs,
        [r["rg_delta_coverage"] for r in per_theta],
        color=NAVY,
        marker="s",
        linewidth=2.2,
        label="evalguard RG delta CI (full variance)",
    )
    ax2.plot(
        xs,
        [r["rg_bootstrap_coverage"] for r in per_theta],
        color=TEAL,
        marker="D",
        linewidth=1.9,
        linestyle="--",
        label="evalguard RG Beta-bootstrap CI",
    )
    ax2.set_title("Empirical 95% CI Coverage (n_eval=500, n_cal=200)")
    ax2.set_xlabel("True pass rate (theta)")
    ax2.set_ylabel("Empirical CI coverage (2,000 trials)")
    ax2.set_xlim(0.05, 0.95)
    ax2.set_ylim(-0.03, 1.05)
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.36))

    fig.tight_layout(pad=1.6)
    fig.savefig(FIGURES_DIR / "judge_calibration.png")
    plt.close(fig)

    return {
        "n_trials_per_theta": n_trials,
        "tpr": q1_true,
        "tnr": q0_true,
        "n_eval": n_eval,
        "n_pos_cal": n_pos_cal,
        "n_neg_cal": n_neg_cal,
        "per_theta": per_theta,
        "mean_rg_delta_coverage": float(np.mean([r["rg_delta_coverage"] for r in per_theta])),
        "mean_rg_bootstrap_coverage": float(
            np.mean([r["rg_bootstrap_coverage"] for r in per_theta])
        ),
        "mean_rg_eval_only_coverage": float(
            np.mean([r["rg_eval_only_coverage"] for r in per_theta])
        ),
        "mean_raw_wilson_coverage": float(np.mean([r["raw_wilson_coverage"] for r in per_theta])),
    }


def _generate_distinct_python_function(
    idx: int, rng: np.random.Generator, *, split: str = "train"
) -> str:
    """Generate structurally distinct Python functions with disjoint train/clean families."""
    pattern = (idx % 10) + (0 if split == "train" else 10)
    c1 = int(rng.integers(3, 97))
    c2 = int(rng.integers(101, 499))
    c3 = int(rng.integers(2, 19))
    c4 = int(rng.integers(500, 997))
    tag = f"{split}_{idx:03d}"

    if pattern == 0:
        return (
            f"def {tag}_window(series, limit={c1}):\n"
            f"    acc = {c2}\n"
            f"    best = -{c4}\n"
            f"    for pos, val in enumerate(series):\n"
            f"        if pos % {c3} == 0:\n"
            f"            acc += val * {c1}\n"
            f"        else:\n"
            f"            acc -= val // {c3}\n"
            f"        if acc > best and pos < limit:\n"
            f"            best = acc + {idx}\n"
            f"    return best\n"
        )
    if pattern == 1:
        return (
            f"def {tag}_matrix(rows, scale={c3}):\n"
            f"    out = []\n"
            f"    bias = {c2} + {idx}\n"
            f"    for r_idx, row in enumerate(rows):\n"
            f"        row_sum = 0\n"
            f"        for c_idx, cell in enumerate(row):\n"
            f"            if (r_idx + c_idx) % 2 == 0:\n"
            f"                row_sum += cell * scale\n"
            f"            else:\n"
            f"                row_sum += cell + {c1}\n"
            f"        out.append(row_sum - bias)\n"
            f"    return out\n"
        )
    if pattern == 2:
        return (
            f"def {tag}_search(table, key):\n"
            f"    lo, hi = 0, len(table) - 1\n"
            f"    steps = {c3}\n"
            f"    while lo <= hi and steps < {c4}:\n"
            f"        mid = (lo + hi) // 2\n"
            f"        probe = table[mid] + {idx}\n"
            f"        if probe == key:\n"
            f"            return mid * {c1}\n"
            f"        if probe < key:\n"
            f"            lo = mid + 1\n"
            f"        else:\n"
            f"            hi = mid - 1\n"
            f"        steps += 1\n"
            f"    return -{c2}\n"
        )
    if pattern == 3:
        return (
            f"def {tag}_buckets(items):\n"
            f"    counts = {{}}\n"
            f"    floor_val = {c1} + {idx}\n"
            f"    for raw in items:\n"
            f"        bucket = (raw * {c3} + {c2}) % {c4}\n"
            f"        counts[bucket] = counts.get(bucket, 0) + 1\n"
            f"    return [k for k, v in counts.items() if v >= floor_val % 5 + 1]\n"
        )
    if pattern == 4:
        return (
            f"def {tag}_dp(weights, cap={c2}):\n"
            f"    dp = [{idx}] + [0] * cap\n"
            f"    for w in weights:\n"
            f"        step = w + {c3}\n"
            f"        for j in range(cap, step - 1, -1):\n"
            f"            cand = dp[j - step] + {c1}\n"
            f"            if cand > dp[j]:\n"
            f"                dp[j] = cand\n"
            f"    return dp[cap] % {c4}\n"
        )
    if pattern == 5:
        return (
            f"def {tag}_graph(edges, n_nodes={c1}):\n"
            f"    adj = [[] for _ in range(n_nodes)]\n"
            f"    for u, v in edges:\n"
            f"        if 0 <= u < n_nodes and 0 <= v < n_nodes:\n"
            f"            adj[u].append((v, {c3} + {idx}))\n"
            f"    scores = [len(nbrs) * {c2} for nbrs in adj]\n"
            f"    return sum(scores) % {c4}\n"
        )
    if pattern == 6:
        return (
            f"def {tag}_poly(coeffs, x):\n"
            f"    total = {idx}\n"
            f"    power = 1\n"
            f"    for coef in coeffs:\n"
            f"        total = (total + coef * power + {c1}) % {c4}\n"
            f"        power = (power * (x + {c3})) % {c2}\n"
            f"    return total\n"
        )
    if pattern == 7:
        return (
            f"def {tag}_pairs(values):\n"
            f"    found = 0\n"
            f"    target = {c2} + {idx}\n"
            f"    seen = set()\n"
            f"    for v in values:\n"
            f"        comp = target - v * {c3}\n"
            f"        if comp in seen:\n"
            f"            found += {c1}\n"
            f"        seen.add(v)\n"
            f"    return found % {c4}\n"
        )
    if pattern == 8:
        return (
            f"def {tag}_stack(tokens):\n"
            f"    stack = [{c1}]\n"
            f"    for tok in tokens:\n"
            f"        if tok > {c3}:\n"
            f"            stack.append(tok + {idx})\n"
            f"        elif len(stack) > 1:\n"
            f"            top = stack.pop()\n"
            f"            stack[-1] = (stack[-1] + top * {c2}) % {c4}\n"
            f"    return stack[-1]\n"
        )
    if pattern == 9:
        return (
            f"def {tag}_recur(n):\n"
            f"    a, b = {c1}, {c3} + {idx}\n"
            f"    for step in range(n):\n"
            f"        nxt = (a * {c3} + b + step + {c2}) % {c4}\n"
            f"        a, b = b, nxt\n"
            f"    return b\n"
        )
    if pattern == 10:
        return (
            f"def {tag}_rle(stream):\n"
            f"    encoded = []\n"
            f"    if not stream:\n"
            f"        return encoded\n"
            f"    prev, run = stream[0], 1\n"
            f"    for ch in stream[1:]:\n"
            f"        if ch == prev:\n"
            f"            run += 1\n"
            f"        else:\n"
            f"            encoded.append((prev, run + {c3}))\n"
            f"            prev, run = ch, 1\n"
            f"    encoded.append((prev, run + {idx}))\n"
            f"    return encoded\n"
        )
    if pattern == 11:
        return (
            f"def {tag}_merge_intervals(spans):\n"
            f"    ordered = sorted(spans)\n"
            f"    merged = []\n"
            f"    pad = {c3} + {idx} % 7\n"
            f"    for lo, hi in ordered:\n"
            f"        if not merged or lo > merged[-1][1] + pad:\n"
            f"            merged.append([lo, hi])\n"
            f"        elif hi > merged[-1][1]:\n"
            f"            merged[-1][1] = hi\n"
            f"    return len(merged) * {c1} + {c2}\n"
        )
    if pattern == 12:
        return (
            f"def {tag}_transpose(grid):\n"
            f"    nrows = len(grid)\n"
            f"    ncols = len(grid[0]) if nrows else 0\n"
            f"    trans = [[grid[r][c] + {c1} for r in range(nrows)] for c in range(ncols)]\n"
            f"    return sum(row[0] for row in trans if row) % {c4} + {idx}\n"
        )
    if pattern == 13:
        return (
            f"def {tag}_sliding_max(nums, win={c3}):\n"
            f"    deq = []\n"
            f"    peaks = []\n"
            f"    for i, x in enumerate(nums):\n"
            f"        while deq and nums[deq[-1]] <= x:\n"
            f"            deq.pop()\n"
            f"        deq.append(i)\n"
            f"        if deq[0] <= i - win:\n"
            f"            deq.pop(0)\n"
            f"        if i >= win - 1:\n"
            f"            peaks.append(nums[deq[0]] + {c2} + {idx})\n"
            f"    return peaks\n"
        )
    if pattern == 14:
        return (
            f"def {tag}_union_find(n, links):\n"
            f"    parent = list(range(n))\n"
            f"    def find(node):\n"
            f"        while parent[node] != node:\n"
            f"            parent[node] = parent[parent[node]]\n"
            f"            node = parent[node]\n"
            f"        return node\n"
            f"    for x, y in links:\n"
            f"        rx, ry = find(x), find(y)\n"
            f"        if rx != ry:\n"
            f"            parent[rx] = ry\n"
            f"    return len({{find(i) for i in range(n)}}) * {c1} + {idx}\n"
        )
    if pattern == 15:
        return (
            f"def {tag}_gcd_fold(values):\n"
            f"    cur = {c2} + {idx}\n"
            f"    for v in values:\n"
            f"        a, b = abs(cur), abs(v) + {c3}\n"
            f"        while b:\n"
            f"            a, b = b, a % b\n"
            f"        cur = a + {c1}\n"
            f"    return cur % {c4}\n"
        )
    if pattern == 16:
        return (
            f"def {tag}_histogram(words):\n"
            f"    freq = {{}}\n"
            f"    for word in words:\n"
            f"        key = (len(word), word[:2])\n"
            f"        freq[key] = freq.get(key, 0) + {c3}\n"
            f"    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))\n"
            f"    return ranked[: {c1} % 7 + 1], {idx} + {c2}\n"
        )
    if pattern == 17:
        return (
            f"def {tag}_prefix_xor(arr, queries):\n"
            f"    pref = [{c1}]\n"
            f"    for x in arr:\n"
            f"        pref.append(pref[-1] ^ (x + {c3}))\n"
            f"    ans = []\n"
            f"    for left, right in queries:\n"
            f"        ans.append((pref[right] ^ pref[left]) + {idx})\n"
            f"    return ans\n"
        )
    if pattern == 18:
        return (
            f"def {tag}_newton_sqrt(target):\n"
            f"    guess = max(1.0, float(target) / {c3})\n"
            f"    for _ in range({c1} % 12 + 4):\n"
            f"        guess = 0.5 * (guess + target / guess)\n"
            f"    return round(guess, 4) + {idx} / {c4}\n"
        )
    return (
        f"def {tag}_spiral_border(mat):\n"
        f"    if not mat or not mat[0]:\n"
        f"        return {c2}\n"
        f"    top = sum(mat[0])\n"
        f"    bottom = sum(mat[-1]) if len(mat) > 1 else 0\n"
        f"    sides = sum(row[0] + row[-1] for row in mat[1:-1])\n"
        f"    return (top + bottom + sides + {c1} + {idx}) % {c4}\n"
    )


def _generate_distinct_prose(idx: int, rng: np.random.Generator) -> str:
    """Generate distinct evaluation prose items with non-overlapping n-grams."""
    domains = [
        "hydrodynamics", "photogrammetry", "cryptography", "seismology", "metallurgy",
        "spectroscopy", "astrometry", "thermodynamics", "biomechanics", "cartography",
        "acoustics", "electrochemistry", "mycology", "paleoclimatology", "tribology",
        "aerodynamics", "crystallography", "epidemiology", "geodesy", "optomechanics",
    ]
    methods = [
        "kalman", "galerkin", "chebyshev", "lanczos", "krylov", "boltzmann", "laplace",
        "helmholtz", "neumann", "dirichlet", "pade", "legendre", "hermite", "jacobi",
        "arnoldi", "householder", "cholesky", "givens", "runge", "simpson",
    ]
    artifacts = [
        "interferometer", "calorimeter", "spectrometer", "viscometer", "barometer",
        "magnetometer", "diffractometer", "pyrometer", "goniometer", "tensometer",
        "bolometer", "polarimeter", "refractometer", "dilatometer", "dosimeter",
    ]
    d = domains[idx % len(domains)]
    m = methods[(idx * 7 + 3) % len(methods)]
    a = artifacts[(idx * 11 + 5) % len(artifacts)]
    n1 = int(rng.integers(1000, 9999))
    n2 = int(rng.integers(100, 999))
    n3 = int(rng.integers(10, 99))
    w_pool = [
        f"tok{idx}a{int(rng.integers(10, 99))}",
        f"sym{idx}b{int(rng.integers(10, 99))}",
        f"ref{idx}c{int(rng.integers(10, 99))}",
        f"obs{idx}d{int(rng.integers(10, 99))}",
        f"mod{idx}e{int(rng.integers(10, 99))}",
    ]
    return (
        f"Benchmark case {idx:04d} ({w_pool[0]}): In {d}, calibrate a {a} using the "
        f"{m} solver {w_pool[1]} over {n1} grid intervals with damping factor {n2} "
        f"and residual tolerance 1e-{n3}. Verify boundary condition {w_pool[2]} against "
        f"reference channel {w_pool[3]} and report stability index {w_pool[4]}."
    )


class _LeakRenamer(ast.NodeTransformer):
    """Synthesize realistic AST variable/parameter/function-renamed code leaks."""

    def __init__(self, suffix: str) -> None:
        self._suffix = suffix
        self._map: dict[str, str] = {}
        self._builtins = set(dir(builtins))
        self._idx = 0

    def _rename(self, name: str) -> str:
        if name in self._builtins:
            return name
        if name not in self._map:
            self._map[name] = f"renamed_{self._suffix}_{self._idx}"
            self._idx += 1
        return self._map[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.name = f"leaked_fn_{self._suffix}"
        for arg in node.args.args:
            arg.arg = self._rename(arg.arg)
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self._rename(node.id)
        return node


def _perturb_whitespace_and_comments(doc: str, is_code: bool, idx: int) -> str:
    if is_code:
        lines = doc.splitlines()
        out = [f"# Planted whitespace/comment leak #{idx}"]
        for ln_i, ln in enumerate(lines):
            if ln_i == 1:
                out.append(f'    """Synthetic reformatted docstring variant {idx}."""')
            out.append(ln.replace(", ", " ,  ").replace(" = ", "   =   "))
        return "\n".join(out) + "\n"
    return (
        doc.upper()
        .replace(",", " ; ")
        .replace("(", " [ ")
        .replace(")", " ] ")
        .replace(" ", "   ")
    )


def _rename_ast_leak(code: str, idx: int) -> str:
    tree = ast.parse(code)
    renamed = _LeakRenamer(suffix=f"k{idx}").visit(tree)
    ast.fix_missing_locations(renamed)
    return f"# Variable-renamed leak #{idx}\n" + ast.unparse(renamed) + "\n"


def run_contamination_benchmark() -> dict[str, Any]:
    """200 clean code/text items + 60 planted leaks (20 exact, 20 ws/comment, 20 AST-renamed)."""
    rng = np.random.default_rng(20261226)

    # 260 training items: 160 distinct Python functions + 100 distinct prose items.
    train_code = [_generate_distinct_python_function(i, rng, split="train") for i in range(160)]
    train_prose = [_generate_distinct_prose(i, rng) for i in range(100)]
    train_docs = train_code + train_prose
    train_ids = [f"train_code_{i}" for i in range(160)] + [f"train_prose_{i}" for i in range(100)]

    # 200 clean eval items: 100 distinct Python functions + 100 distinct prose items.
    clean_code = [
        _generate_distinct_python_function(1000 + i, rng, split="clean") for i in range(100)
    ]
    clean_prose = [_generate_distinct_prose(1000 + i, rng) for i in range(100)]
    eval_docs: list[str] = clean_code + clean_prose
    eval_ids: list[str] = [f"clean_code_{i}" for i in range(100)] + [
        f"clean_prose_{i}" for i in range(100)
    ]
    eval_labels: list[str] = ["clean"] * 200

    # 20 exact leaks (10 code + 10 prose).
    for i in range(10):
        eval_docs.append(train_code[i])
        eval_ids.append(f"leak_exact_code_{i}")
        eval_labels.append("exact")
    for i in range(10):
        eval_docs.append(train_prose[i])
        eval_ids.append(f"leak_exact_prose_{i}")
        eval_labels.append("exact")

    # 20 whitespace/comment/punctuation-perturbed leaks (10 code + 10 prose).
    for i in range(10):
        eval_docs.append(_perturb_whitespace_and_comments(train_code[20 + i], True, i))
        eval_ids.append(f"leak_ws_code_{i}")
        eval_labels.append("whitespace_comment")
    for i in range(10):
        eval_docs.append(_perturb_whitespace_and_comments(train_prose[20 + i], False, i))
        eval_ids.append(f"leak_ws_prose_{i}")
        eval_labels.append("whitespace_comment")

    # 20 AST variable/function/parameter-renamed leaks.
    for i in range(20):
        eval_docs.append(_rename_ast_leak(train_code[40 + i], i))
        eval_ids.append(f"leak_ast_{i}")
        eval_labels.append("ast_renamed")

    auditor = ContaminationAuditor(
        ngram_k=5,
        num_perm=128,
        jaccard_threshold=0.5,
        ast_jaccard_threshold=0.75,
        enable_ast=True,
    )
    report = auditor.audit(train_docs, eval_docs, train_ids=train_ids, eval_ids=eval_ids)

    # Baseline without AST normalization (text n-gram/MinHash only) for ablation comparison.
    text_only_auditor = ContaminationAuditor(
        ngram_k=5,
        num_perm=128,
        jaccard_threshold=0.5,
        enable_ast=False,
    )
    text_only_report = text_only_auditor.audit(
        train_docs, eval_docs, train_ids=train_ids, eval_ids=eval_ids
    )

    flagged = {m.eval_index for m in report.matches}
    flagged_text_only = {m.eval_index for m in text_only_report.matches}

    tp = sum(1 for i, lbl in enumerate(eval_labels) if lbl != "clean" and i in flagged)
    fp = sum(1 for i, lbl in enumerate(eval_labels) if lbl == "clean" and i in flagged)
    fn = sum(1 for i, lbl in enumerate(eval_labels) if lbl != "clean" and i not in flagged)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0

    per_category: dict[str, dict[str, Any]] = {}
    for cat in ("exact", "whitespace_comment", "ast_renamed"):
        idxs = [i for i, lbl in enumerate(eval_labels) if lbl == cat]
        caught = sum(1 for i in idxs if i in flagged)
        caught_text_only = sum(1 for i in idxs if i in flagged_text_only)
        per_category[cat] = {
            "total": len(idxs),
            "caught_full": caught,
            "recall_full": caught / len(idxs),
            "caught_text_only": caught_text_only,
            "recall_text_only": caught_text_only / len(idxs),
        }

    return {
        "n_train": len(train_docs),
        "n_eval_clean": 200,
        "n_eval_leaks": 60,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0,
        "per_category": per_category,
        "elapsed_seconds": report.elapsed_seconds,
        "docs_per_second": report.docs_per_second,
    }


def main() -> None:
    _configure_matplotlib()
    peeking = run_peeking_benchmark()
    calibration = run_judge_calibration_benchmark()
    contamination = run_contamination_benchmark()

    results = {
        "peeking_optional_stopping": peeking,
        "judge_calibration": calibration,
        "contamination_canary": contamination,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("=== evalguard benchmark results ===")
    print(
        f"[1] Optional stopping (5,000 trials, N=10..500): "
        f"naive z FPR={peeking['naive_z_fpr_at_500']:.4f}, "
        f"naive t FPR={peeking['naive_t_fpr_at_500']:.4f}, "
        f"SAVI Bernoulli FPR={peeking['savi_bernoulli_fpr_at_500']:.4f}, "
        f"SAVI paired FPR={peeking['savi_paired_fpr_at_500']:.4f}"
    )
    bern_pow = peeking["savi_bernoulli_power_at_500_050_vs_065"]
    pair_pow = peeking["savi_paired_power_at_500_d025"]
    print(
        f"    Power at N=500: Bernoulli(0.50 vs 0.65)={bern_pow:.4f}, "
        f"Paired(d=0.25)={pair_pow:.4f}"
    )
    t0 = calibration["per_theta"][0]
    print(
        f"[2] Judge calibration (2,000 trials/theta, TPR=0.88, TNR=0.72): "
        f"at theta=0.10 raw={t0['raw_mean']:.4f} (bias={t0['raw_bias']:+.4f}) "
        f"vs RG={t0['rg_mean']:.4f} (bias={t0['rg_bias']:+.4f})"
    )
    print(
        f"    Mean 95% CI coverage: raw Wilson={calibration['mean_raw_wilson_coverage']:.4f}, "
        f"RG eval-only={calibration['mean_rg_eval_only_coverage']:.4f}, "
        f"RG delta={calibration['mean_rg_delta_coverage']:.4f}, "
        f"RG bootstrap={calibration['mean_rg_bootstrap_coverage']:.4f}"
    )
    print(
        f"[3] Contamination canary (200 clean + 60 leaks): "
        f"TP={contamination['true_positives']}/60, FP={contamination['false_positives']}/200, "
        f"precision={contamination['precision']:.4f}, recall={contamination['recall']:.4f}, "
        f"throughput={contamination['docs_per_second']:.1f} docs/s"
    )
    for cat, stats_cat in contamination["per_category"].items():
        print(
            f"    {cat}: full={stats_cat['caught_full']}/{stats_cat['total']} "
            f"vs text-only={stats_cat['caught_text_only']}/{stats_cat['total']}"
        )
    print(f"Saved results to {RESULTS_PATH} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
