# A/B Testing & Experimentation Framework

A statistics-first experimentation library built from scratch — covering the full lifecycle of running rigorous A/B tests.

## What's inside

| Module | What it does |
|---|---|
| `core.py` | Power analysis, Z-test, sequential testing, CUPED, FDR correction |
| `simulate.py` | Demos: peeking problem, CUPED benefit, sequential boundaries |

## Key concepts implemented

**Power Analysis** — compute required sample size given baseline rate, MDE, alpha, power.

**Sequential Testing (O'Brien-Fleming)** — stop early when effect is clear, without inflating false positive rate. The boundary tightens as information fraction grows.

**CUPED** — reduce required sample size by using pre-experiment covariate to remove noise. Variance reduction directly translates to smaller experiments.

**FDR Correction (Benjamini-Hochberg)** — control false discovery rate when running many simultaneous tests (e.g. 20 metrics at once).

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```python
from core import required_sample_size, proportion_ztest, sequential_test, cuped_ttest, fdr_correction

# How many users do I need?
n = required_sample_size(baseline_rate=0.10, mde=0.02)
print(n)  # 3842 per variant

# Did the experiment work?
result = proportion_ztest(conversions_a=410, n_a=4000,
                          conversions_b=450, n_b=4000)
print(result)
# {'p_b': 0.1125, 'lift': 12.5, 'p_value': 0.021, 'significant': True, ...}

# Should I stop early?
seq = sequential_test(conv_a, n_a, conv_b, n_b, max_n_per_variant=4000)
print(seq["stop_early"])

# Multiple metrics at once
fdr = fdr_correction([0.03, 0.12, 0.001, 0.08, 0.45])
print(fdr["rejected"])  # [True, False, True, False, False]
```

## Run demos

```bash
python simulate.py
```

Outputs:
- False positive rate with vs without peeking (~5% vs ~26%)
- CUPED variance reduction and sample size savings
- Sequential test walk showing O'Brien-Fleming boundaries

## Roadmap (v2)
- [ ] Bayesian A/B testing
- [ ] Bootstrap-based CI for non-normal metrics
- [ ] Streamlit dashboard
