# evalguard

Statistically sound, contamination-resistant evaluation primitives for ML and LLM systems.

`evalguard` addresses four recurring failure modes in automated model and agent evaluation:

1. **Optional-stopping false positives** when teams peek at benchmark runs or A/B evaluations continuously (`evalguard.sequential`).
2. **Biased LLM-as-a-judge pass rates** and under-covering confidence intervals that ignore judge calibration uncertainty (`evalguard.calibration`).
3. **Train-vs-eval contamination**, including whitespace/comment edits and variable-renamed Python code leakage missed by surface n-grams (`evalguard.contamination`).
4. **Held-out set tampering and evaluator drift**, where coding or optimization agents modify eval harnesses alongside candidate prompts/models (`evalguard.sealing`).

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python 3.11+. Core dependencies: `numpy`, `scipy`, `pydantic`, `matplotlib`.

## Empirical Verification

All numbers and figures below are reproduced directly by `python benchmarks/run_benchmarks.py` (fixed seeds, outputs saved to `benchmarks/results.json`).

### 1. Optional-Stopping Type-I Error Control (SAVI)

5,000 Monte Carlo trials under $H_0: \Delta = 0$, peeking every 10 tasks up to $N = 500$ (nominal $\alpha = 0.05$, SAVI rejection rule $E_t \ge 1/\alpha = 20$), plus 2,000-trial anytime power curves under $H_1$:

![Optional stopping FPR and power](figures/peeking_fpr.png)

| Method | Empirical FPR under $H_0$ ($N \le 500$) | Anytime Power at $N = 500$ |
|---|---:|---:|
| Naive fixed-horizon 2-proportion z-test ($p < 0.05$) | 32.06% | -- |
| Naive fixed-horizon paired t-test ($p < 0.05$) | 32.84% | -- |
| `evalguard.bernoulli_mixture_evalue` ($E \ge 20$) | **0.78%** | **95.15%** ($p_A = 0.50$ vs $p_B = 0.65$) |
| `evalguard.paired_normal_evalue` ($E \ge 20$, unknown $\sigma$) | **2.24%** | **99.65%** ($\Delta = 0.25\sigma$) |

### 2. Noisy LLM-Judge Calibration (Rogan-Gladen)

2,000 Monte Carlo trials per true pass rate $\theta \in \{0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.90\}$ with a noisy automated judge ($\text{TPR} = 0.88$, $\text{TNR} = 0.72$), $n_{\text{eval}} = 500$ unlabeled items, and a $200$-item gold calibration split ($100$ positive, $100$ negative):

![Biased LLM judge calibration and 95% CI coverage](figures/judge_calibration.png)

| Estimator / Interval | Estimate at $\theta = 0.10$ (Bias) | Mean 95% CI Coverage Across $\theta$ |
|---|---:|---:|
| Raw judge + Wilson CI | 0.3398 (+23.98 pp) | 17.66% |
| Rogan-Gladen (eval variance only) | 0.0976 (-0.24 pp) | 71.70% |
| `evalguard` Rogan-Gladen delta CI (eval + cal variance) | **0.0976 (-0.24 pp)** | **96.00%** |
| `evalguard` Rogan-Gladen Beta-bootstrap CI | **0.0976 (-0.24 pp)** | **95.01%** |

### 3. Planted Contamination Canary Audit

260 training documents (160 Python functions + 100 prose items) audited against 260 evaluation documents (200 clean items + 60 planted leaks):

| Leak Category | Planted | `evalguard` (Full) | Text n-gram/MinHash Only |
|---|---:|---:|---:|
| Exact copy | 20 | **20 / 20** (100%) | 20 / 20 (100%) |
| Whitespace / comment / punctuation perturbed | 20 | **20 / 20** (100%) | 19 / 20 (95%) |
| AST variable / parameter / function renamed | 20 | **20 / 20** (100%) | 0 / 20 (0%) |
| Clean non-leaked items (false positives) | 200 | **0 / 200** (0.0%) | 0 / 200 (0.0%) |

Overall detection on the 260-item evaluation split: **Precision = 1.0000**, **Recall = 1.0000**, **F1 = 1.0000**, throughput **1,778.5 docs/sec** on CPU.

## Python API

### Sequential A/B Testing & Confidence Sequences (`evalguard.sequential`)

```python
from evalguard import (
    bernoulli_mixture_evalue,
    confidence_sequence,
    paired_normal_evalue,
    sequential_ab_test,
)

# Two-arm Bernoulli A/B test under continuous monitoring (Turner-Grunwald RIPr mixture)
e_val = bernoulli_mixture_evalue(k_a=120, n_a=250, k_b=165, n_b=250, tau=0.15)
result = sequential_ab_test(k_a=120, n_a=250, k_b=165, n_b=250, alpha=0.05)

# Paired per-task score differences (scale-invariant sequential t-mixture when sigma=None)
diffs = [0.2, 0.5, -0.1, 0.4, 0.3, 0.6, 0.2, 0.4]
e_paired = paired_normal_evalue(diffs, tau=0.25)
cs = confidence_sequence(diffs, alpha=0.05, tau=0.25)
lower, upper = cs.latest()
```

- `bernoulli_mixture_evalue(k_a, n_a, k_b, n_b, tau=0.15)` mixes Reverse Information Projection (RIPr) Bernoulli likelihood ratios over a fixed quadrature prior so each component is a nonnegative supermartingale for every unknown $p \in [0, 1]$. By Ville's inequality, $P_{H_0}(\exists t : E_t \ge 1/\alpha) \le \alpha$.
- `paired_normal_evalue(diffs, tau=0.25, sigma=None)` computes the exact Robbins/Howard normal-mixture mSPRT when `sigma` is known, and the exact scale-invariant sequential $t$-mixture martingale (Perez-Ortiz et al., 2024) when `sigma` is unknown.
- `confidence_sequence(diffs, alpha=0.05, tau=0.25, sigma=None)` algebraically inverts `paired_normal_evalue` at every prefix $t = 1, \dots, n$, guaranteeing $P(\exists t : \Delta \notin \text{CS}_t) \le \alpha$.

### Noisy Judge Calibration & Paired Binary Tests (`evalguard.calibration`)

```python
from evalguard import mcnemar_exact_test, rogan_gladen_calibrate, wilson_ci

# Correct a noisy LLM judge (TPR=88/100, TNR=72/100) evaluated on 500 unlabeled tasks
cal = rogan_gladen_calibrate(
    k_eval=170,
    n_eval=500,
    tp_cal=88,
    n_pos_cal=100,
    tn_cal=72,
    n_neg_cal=100,
    alpha=0.05,
    method="delta",  # or method="bootstrap" for Jeffreys Beta-posterior resampling
)
print(cal.theta_hat, cal.ci_lower, cal.ci_upper)

# Wilson score binomial CI and exact two-sided McNemar test
w = wilson_ci(k=42, n=50, alpha=0.05)
mcn = mcnemar_exact_test(outcomes_a=[1, 0, 0, 1, 0], outcomes_b=[1, 1, 0, 1, 1])
```

Rejects degenerate or inverted judges ($\hat{q}_1 + \hat{q}_0 \le 1$) with `ValueError`.

### Contamination & AST Code-Leakage Auditing (`evalguard.contamination`)

```python
from evalguard import ContaminationAuditor, normalize_python_ast

auditor = ContaminationAuditor(
    ngram_k=5,
    num_perm=128,
    jaccard_threshold=0.5,
    ast_jaccard_threshold=0.75,
    enable_ast=True,
)
report = auditor.audit(train_docs=train_corpus, eval_docs=eval_corpus)
print(report.flagged_eval_count, report.contamination_rate)
```

Layers applied in order: exact SHA-256 hash, Python AST alpha-normalized structural SHA-256 hash and AST MinHash/LSH near-duplicate scan (stripping comments, docstrings, and type annotations while canonicalizing user-defined function, class, parameter, and local variable identifiers), and normalized whitespace/punctuation 5-gram MinHash/LSH with exact Jaccard verification.

### Cryptographic Sealing & Evaluator-Boundary Guard (`evalguard.sealing`)

```python
from evalguard import check_boundary_diff, seal_dataset, verify_seal

manifest = seal_dataset("datasets/heldout.jsonl")
manifest.to_json_file("datasets/heldout.seal.json")

check = verify_seal("datasets/heldout.jsonl", manifest)
assert check.valid

guard = check_boundary_diff(
    changed_files=["src/agent/prompt.py", "eval/judge.py"],
    eval_globs=["eval/**", "datasets/heldout/**"],
    candidate_globs=["src/agent/**", "prompts/**"],
)
assert not guard.passed  # Blocks mixed PRs editing both eval and candidate surfaces
```

`seal_dataset` computes per-row domain-separated SHA-256 digests (`\x00 || row_bytes`), an order-sensitive binary Merkle root (`\x01 || left || right`), and a raw file SHA-256 digest. `verify_seal` diagnoses 1-byte tampering, row deletion, row insertion, and row reordering.

## Command-Line Interface

```bash
evalguard seal datasets/heldout.jsonl -o datasets/heldout.seal.json
evalguard verify datasets/heldout.jsonl -m datasets/heldout.seal.json
evalguard audit-contamination --train train.jsonl --eval eval.jsonl --fail-on-leak
evalguard boundary-check --git-diff-base main --eval-glob "eval/**" --candidate-glob "src/**"
```

## Development & Verification

```bash
ruff check src tests benchmarks
pytest -v
python benchmarks/run_benchmarks.py
```

## References

- Ville, J. (1939). *Etude critique de la notion de collectif*. Gauthier-Villars.
- Robbins, H. (1970). Statistical methods related to the law of the iterated logarithm. *Annals of Mathematical Statistics*, 41(5), 1397-1409.
- Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *Annals of Statistics*, 49(2), 1055-1080.
- Turner, R., Ly, A., & Grunwald, P. (2024). Generic E-variables for exact sequential k-sample tests that allow for optional stopping. *Journal of the Royal Statistical Society Series B*, 86(2), 427-449.
- Perez-Ortiz, M. F., Lardy, T., de Heide, R., & Grunwald, P. D. (2024). E-statistics, group invariance and anytime-valid testing in smooth models. *Annals of Statistics*, 52(4), 1410-1432.
- Rogan, W. J., & Gladen, B. (1978). Estimating prevalence from the results of a screening test. *American Journal of Epidemiology*, 107(1), 71-76.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209-212.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153-157.

## License

MIT. Copyright (c) 2026 Davin Kaufmann.
