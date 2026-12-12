"""
Tests for entropy-weighted ensemble fusion.

The important ones are the last two: they check that the method helps in the
situation it is designed for, and does NOT invent a gain when there is none.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.ensemble import (apply_temperature, brier_score, entropy_weights,
                         fit_temperature, fuse, shannon_entropy, tune_beta)

C = 7


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def test_entropy_bounds():
    certain = np.zeros(C); certain[0] = 1.0
    uniform = np.full(C, 1.0 / C)
    assert abs(shannon_entropy(certain)) < 1e-6
    assert abs(shannon_entropy(uniform) - 1.0) < 1e-9
    print(f"  H(certain)={shannon_entropy(certain):.4f}  H(uniform)={shannon_entropy(uniform):.4f}")


def test_beta_zero_is_exactly_simple_averaging():
    rng = np.random.default_rng(0)
    stack = softmax(rng.normal(size=(3, 200, C)) * 2)
    assert np.allclose(fuse(stack, "entropy", beta=0.0), fuse(stack, "mean"), atol=1e-12)
    print("  beta=0 reproduces simple averaging to 1e-12")


def test_weights_normalised_and_favour_confidence():
    confident = np.zeros((1, 1, C)); confident[0, 0, 0] = 0.97
    confident[0, 0, 1:] = 0.03 / (C - 1)
    unsure = np.full((1, 1, C), 1.0 / C)
    stack = np.concatenate([confident, unsure], axis=0)
    w = entropy_weights(stack, beta=5.0)
    assert np.allclose(w.sum(axis=0), 1.0)
    assert w[0, 0] > w[1, 0], "confident model should outweigh the unsure one"
    print(f"  weights -> confident {w[0,0]:.3f} | unsure {w[1,0]:.3f}")


def test_fused_rows_are_distributions():
    rng = np.random.default_rng(1)
    stack = softmax(rng.normal(size=(3, 50, C)))
    for m, kw in [("mean", {}), ("entropy", {"beta": 3.0}),
                  ("inverse_entropy", {"k": 1.0}),
                  ("fixed", {"model_weights": [0.5, 0.3, 0.2]})]:
        out = fuse(stack, m, **kw)
        assert np.allclose(out.sum(axis=1), 1.0), m
        assert (out >= 0).all(), m
    print("  all four fusion methods return valid distributions")


def test_helps_when_entropy_tracks_reliability():
    """The regime entropy weighting is actually FOR.

    Both models put a similar amount of mass on their top class, so plain
    averaging is nearly a coin flip. They differ in the SHAPE of the rest of
    the distribution: the reliable model concentrates its remaining mass,
    the unreliable one spreads it flat. That difference is invisible to the
    top-1 probability but shows up clearly in entropy.
    """
    rng = np.random.default_rng(7)
    n = 3000
    labels = rng.integers(0, C, size=n)
    a = np.empty((n, C)); b = np.empty((n, C))
    a_expert = rng.random(n) < 0.5

    def expert_row(true_c):
        """Peak 0.45 on the true class, 0.35 on one other -> LOW entropy."""
        row = np.full(C, 0.04)
        other = rng.choice([c for c in range(C) if c != true_c])
        row[true_c], row[other] = 0.45, 0.35
        return row / row.sum()

    def novice_row(true_c):
        """Peak 0.50 on a WRONG class, flat tail -> HIGH entropy."""
        row = np.full(C, 0.0833)
        wrong = rng.choice([c for c in range(C) if c != true_c])
        row[wrong] = 0.50
        return row / row.sum()

    for i in range(n):
        t = labels[i]
        a[i], b[i] = (expert_row(t), novice_row(t)) if a_expert[i] else (novice_row(t), expert_row(t))

    stack = np.stack([a, b])
    res = tune_beta(stack, labels)
    acc_mean = (fuse(stack, "mean").argmax(1) == labels).mean()
    acc_ew = (fuse(stack, "entropy", beta=res["best_beta"]).argmax(1) == labels).mean()

    h_expert = shannon_entropy(expert_row(0)); h_novice = shannon_entropy(novice_row(0))
    print(f"  H(reliable)={h_expert:.3f} < H(unreliable)={h_novice:.3f} "
          f"despite a LOWER top-1 (0.45 vs 0.50)")
    print(f"  beta*={res['best_beta']:.2f}  mean={100*acc_mean:.2f}%  "
          f"entropy-weighted={100*acc_ew:.2f}%  ({100*(acc_ew-acc_mean):+.2f} pp)")
    assert res["best_beta"] > 0, "should select a non-zero beta here"
    assert acc_ew > acc_mean


def test_limitation_no_gain_when_one_model_is_sharply_peaked():
    """Documents WHERE THE METHOD CANNOT HELP.

    When the reliable model is very sharply peaked (top-1 ~0.95), simple
    averaging already carries its vote, so there is no decision left for
    entropy weighting to flip. Any `beta` gives the same answer. This is why
    we must not assume a gain on HAM10000 -- it has to be measured.
    """
    rng = np.random.default_rng(13)
    n = 2000
    labels = rng.integers(0, C, size=n)
    a = np.empty((n, C)); b = np.empty((n, C))
    for i in range(n):
        a[i] = 0.05 / (C - 1); a[i, labels[i]] = 0.95     # sharp and correct
        b[i] = softmax(rng.normal(size=C) * 0.4)          # near-uniform noise

    stack = np.stack([a, b])
    acc_mean = (fuse(stack, "mean").argmax(1) == labels).mean()
    acc_ew = (fuse(stack, "entropy", beta=8.0).argmax(1) == labels).mean()
    print(f"  mean={100*acc_mean:.2f}%  entropy(beta=8)={100*acc_ew:.2f}%  "
          f"-> no headroom, gain={100*(acc_ew-acc_mean):+.2f} pp")
    assert abs(acc_ew - acc_mean) < 0.01


def test_does_not_fabricate_a_gain_when_there_is_none():
    """Two statistically identical models: the honest answer is 'no gain'."""
    rng = np.random.default_rng(11)
    n = 3000
    labels = rng.integers(0, C, size=n)
    stack = np.empty((2, n, C))
    for m in range(2):
        logits = rng.normal(size=(n, C)) * 0.8
        logits[np.arange(n), labels] += 1.6      # both mildly informative
        stack[m] = softmax(logits)

    res = tune_beta(stack, labels)
    print(f"  beta*={res['best_beta']:.2f}  val macro-F1 gain="
          f"{res['val_macro_f1_gain_pp']:+.3f} pp "
          f"(reduces to averaging: {res['reduces_to_simple_averaging']})")
    assert res["val_macro_f1_gain_pp"] < 1.0, "suspiciously large gain on noise"


def test_temperature_scaling_improves_calibration():
    rng = np.random.default_rng(3)
    n = 2000
    labels = rng.integers(0, C, size=n)
    logits = rng.normal(size=(n, C)); logits[np.arange(n), labels] += 1.2
    overconfident = softmax(logits * 3.0)        # deliberately too sharp
    t = fit_temperature(overconfident, labels)
    before = brier_score(overconfident, labels)
    after = brier_score(apply_temperature(overconfident, t), labels)
    assert after <= before
    print(f"  T*={t:.2f}  Brier {before:.4f} -> {after:.4f}")


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                print(f"\n{name}")
                fn()
                print("  PASS")
            except Exception as exc:
                failures += 1
                print(f"  FAIL: {type(exc).__name__}: {exc}")
    print("\n" + ("ALL TESTS PASSED" if not failures else f"{failures} FAILURE(S)"))
    sys.exit(1 if failures else 0)
