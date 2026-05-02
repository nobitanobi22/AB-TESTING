"""
Simulation: demonstrate the peeking problem and CUPED benefit.

Run:
    python simulate.py
"""

import numpy as np
from core import proportion_ztest, sequential_test, cuped_ttest, required_sample_size

np.random.seed(42)


def demo_peeking_problem(n_simulations: int = 1000, n_per_variant: int = 500,
                          alpha: float = 0.05):
    """
    Show that naive peeking inflates false positive rate.
    Under the null (no real effect), we expect ~5% false positives.
    With peeking every 50 samples, the rate rises significantly.
    """
    print("\n── Peeking Problem Demo ─────────────────────────────────────")
    print(f"  Null hypothesis: no effect (p_a = p_b = 0.10)")
    print(f"  Nominal alpha: {alpha}")

    naive_fp = 0      # just test at end, no peeking
    peeking_fp = 0    # test every 50 samples

    for _ in range(n_simulations):
        # Generate data under null
        a = np.random.binomial(1, 0.10, n_per_variant)
        b = np.random.binomial(1, 0.10, n_per_variant)

        # Naive: test once at the end
        res = proportion_ztest(a.sum(), len(a), b.sum(), len(b), alpha)
        if res["significant"]:
            naive_fp += 1

        # Peeking: check every 50 samples
        for t in range(50, n_per_variant + 1, 50):
            r = proportion_ztest(a[:t].sum(), t, b[:t].sum(), t, alpha)
            if r["significant"]:
                peeking_fp += 1
                break

    print(f"\n  False positive rate (no peeking): {naive_fp/n_simulations:.1%}  (expected ~5%)")
    print(f"  False positive rate (peek every 50): {peeking_fp/n_simulations:.1%}  (inflated)")


def demo_cuped(n: int = 1000):
    """Show variance reduction from CUPED."""
    print("\n── CUPED Variance Reduction Demo ────────────────────────────")

    # Simulate users with pre-experiment behavior correlated with post
    noise   = np.random.normal(0, 1, n)
    pre_a   = np.random.normal(5, 2, n)
    pre_b   = np.random.normal(5, 2, n)
    post_a  = 0.6 * pre_a + noise[:n//2*2:2] if n > 1 else pre_a
    post_a  = 0.6 * pre_a + np.random.normal(0, 1, n)
    post_b  = 0.6 * pre_b + np.random.normal(0, 1, n) + 0.3  # real effect

    result = cuped_ttest(post_a, pre_a, post_b, pre_b)
    n_naive = required_sample_size(0.10, 0.02, power=0.80)
    n_cuped = int(n_naive * (1 - result["variance_reduction_pct"] / 100))

    print(f"  Variance reduction:        {result['variance_reduction_pct']:.1f}%")
    print(f"  Sample size (naive):       {n_naive:,}")
    print(f"  Sample size (with CUPED):  ~{n_cuped:,}  (estimated)")
    print(f"  Significant effect found:  {result['significant']}  (p={result['p_value']})")


def demo_sequential(n_per_variant: int = 1000, alpha: float = 0.05):
    """Show sequential testing with O'Brien-Fleming boundary."""
    print("\n── Sequential Testing Demo (O'Brien-Fleming) ────────────────")
    a = np.random.binomial(1, 0.10, n_per_variant)
    b = np.random.binomial(1, 0.12, n_per_variant)  # real effect

    for t in range(100, n_per_variant + 1, 100):
        res = sequential_test(
            a[:t].sum(), t, b[:t].sum(), t,
            max_n_per_variant=n_per_variant, alpha=alpha
        )
        status = "STOP ✓" if res["stop_early"] else "continue"
        print(f"  n={t:4d}  t={res['information_fraction']:.2f}  "
              f"|z|={res['observed_z']:.3f}  boundary={res['boundary_z']:.3f}  "
              f"→ {status}")
        if res["stop_early"]:
            break


if __name__ == "__main__":
    demo_peeking_problem(n_simulations=2000)
    demo_cuped()
    demo_sequential()
    print("\nDone.")
