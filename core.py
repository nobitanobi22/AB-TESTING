"""
A/B Testing & Experimentation Framework
Core statistical functions: power analysis, sequential testing,
CUPED variance reduction, FDR correction.
"""

import numpy as np
from scipy import stats
from typing import Tuple, Optional


# ── Power Analysis ──────────────────────────────────────────────────────────

def required_sample_size(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
    two_sided: bool = True
) -> int:
    """
    Calculate required sample size per variant for a proportion test.

    Args:
        baseline_rate: current conversion rate (e.g. 0.10 for 10%)
        mde:           minimum detectable effect (absolute, e.g. 0.02)
        alpha:         significance level
        power:         desired statistical power
        two_sided:     whether to use two-sided test

    Returns:
        n per variant (integer)

    Example:
        >>> required_sample_size(0.10, 0.02)
        3842
    """
    p1 = baseline_rate
    p2 = baseline_rate + mde
    p_bar = (p1 + p2) / 2

    z_alpha = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    z_beta  = stats.norm.ppf(power)

    n = (z_alpha * np.sqrt(2 * p_bar * (1 - p_bar)) +
         z_beta  * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (mde ** 2)

    return int(np.ceil(n))


# ── Standard Z-test for Proportions ─────────────────────────────────────────

def proportion_ztest(
    conversions_a: int, n_a: int,
    conversions_b: int, n_b: int,
    alpha: float = 0.05
) -> dict:
    """
    Two-proportion Z-test.

    Returns dict with: z_stat, p_value, significant, lift, ci_lower, ci_upper
    """
    p_a = conversions_a / n_a
    p_b = conversions_b / n_b
    diff = p_b - p_a

    p_pool = (conversions_a + conversions_b) / (n_a + n_b)
    se     = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
    z      = diff / se if se > 0 else 0.0
    p_val  = 2 * (1 - stats.norm.cdf(abs(z)))

    # 95% CI on the difference
    se_diff  = np.sqrt(p_a*(1-p_a)/n_a + p_b*(1-p_b)/n_b)
    z_crit   = stats.norm.ppf(1 - alpha / 2)
    ci_lower = diff - z_crit * se_diff
    ci_upper = diff + z_crit * se_diff

    return {
        "p_a":         round(p_a, 6),
        "p_b":         round(p_b, 6),
        "lift":        round(diff / p_a * 100, 2) if p_a > 0 else 0,  # relative %
        "z_stat":      round(z, 4),
        "p_value":     round(p_val, 6),
        "significant": p_val < alpha,
        "ci_lower":    round(ci_lower, 6),
        "ci_upper":    round(ci_upper, 6),
    }


# ── Sequential Testing (alpha-spending, O'Brien-Fleming) ─────────────────────

def obrien_fleming_boundary(t: float, alpha: float = 0.05) -> float:
    """
    O'Brien-Fleming alpha-spending boundary at information fraction t ∈ (0,1].
    Returns the z-score threshold at this interim look.

    This prevents inflated false positive rate from peeking at results early.
    """
    if t <= 0 or t > 1:
        raise ValueError("t must be in (0, 1]")
    z_final = stats.norm.ppf(1 - alpha / 2)
    return z_final / np.sqrt(t)


def sequential_test(
    conversions_a: int, n_a: int,
    conversions_b: int, n_b: int,
    max_n_per_variant: int,
    alpha: float = 0.05
) -> dict:
    """
    Evaluate whether to stop early using O'Brien-Fleming boundary.

    Args:
        max_n_per_variant: planned maximum sample size per variant
    Returns:
        dict with: stop_early, boundary_z, observed_z, p_value
    """
    t = min((n_a + n_b) / (2 * max_n_per_variant), 1.0)
    boundary = obrien_fleming_boundary(t, alpha)

    result = proportion_ztest(conversions_a, n_a, conversions_b, n_b, alpha)
    z      = abs(result["z_stat"])

    return {
        "information_fraction": round(t, 4),
        "boundary_z":           round(boundary, 4),
        "observed_z":           round(z, 4),
        "stop_early":           z >= boundary,
        "p_value":              result["p_value"],
        "significant":          result["significant"],
    }


# ── CUPED Variance Reduction ─────────────────────────────────────────────────

def cuped_adjustment(
    y: np.ndarray,
    y_pre: np.ndarray,
) -> np.ndarray:
    """
    CUPED (Controlled-experiment Using Pre-Experiment Data).
    Adjusts post-experiment metric using pre-experiment covariate to
    reduce variance and lower required sample size.

    y_adj = y - theta * (y_pre - mean(y_pre))
    where theta = cov(y, y_pre) / var(y_pre)

    Args:
        y:     post-experiment metric values (1D array)
        y_pre: pre-experiment metric values (same users, same order)

    Returns:
        y_adj: variance-reduced outcome
    """
    theta = np.cov(y, y_pre)[0, 1] / np.var(y_pre)
    return y - theta * (y_pre - np.mean(y_pre))


def cuped_ttest(
    y_a: np.ndarray, y_pre_a: np.ndarray,
    y_b: np.ndarray, y_pre_b: np.ndarray,
    alpha: float = 0.05
) -> dict:
    """
    Two-sample t-test on CUPED-adjusted outcomes.

    Returns variance reduction % and test results.
    """
    y_a_adj = cuped_adjustment(y_a, y_pre_a)
    y_b_adj = cuped_adjustment(y_b, y_pre_b)

    t_stat, p_val = stats.ttest_ind(y_a_adj, y_b_adj)

    var_reduction = (1 - np.var(y_b_adj) / np.var(y_b)) * 100

    return {
        "mean_a_adj":      round(np.mean(y_a_adj), 6),
        "mean_b_adj":      round(np.mean(y_b_adj), 6),
        "lift":            round((np.mean(y_b_adj) - np.mean(y_a_adj)) / abs(np.mean(y_a_adj)) * 100, 2),
        "t_stat":          round(t_stat, 4),
        "p_value":         round(p_val, 6),
        "significant":     p_val < alpha,
        "variance_reduction_pct": round(var_reduction, 2),
    }


# ── FDR Correction (Benjamini-Hochberg) ──────────────────────────────────────

def fdr_correction(p_values: list, alpha: float = 0.05) -> dict:
    """
    Benjamini-Hochberg FDR correction for multiple hypothesis testing.
    Controls the expected proportion of false discoveries among rejections.

    Args:
        p_values: list of raw p-values from multiple tests
        alpha:    FDR threshold

    Returns:
        dict with: rejected (list of bools), adjusted_p_values, n_rejected
    """
    n   = len(p_values)
    idx = np.argsort(p_values)
    p_sorted = np.array(p_values)[idx]

    bh_threshold = (np.arange(1, n + 1) / n) * alpha
    below        = p_sorted <= bh_threshold
    # All tests up to the last rejected one are also rejected
    if below.any():
        last = np.where(below)[0][-1]
        below[:last + 1] = True

    # Adjusted p-values
    adjusted = np.minimum(1.0, p_sorted * n / np.arange(1, n + 1))
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]

    # Map back to original order
    result_rejected = np.empty(n, dtype=bool)
    result_adjusted = np.empty(n)
    result_rejected[idx] = below
    result_adjusted[idx] = adjusted

    return {
        "rejected":         result_rejected.tolist(),
        "adjusted_p_values": np.round(result_adjusted, 6).tolist(),
        "n_rejected":        int(below.sum()),
        "n_total":           n,
    }
