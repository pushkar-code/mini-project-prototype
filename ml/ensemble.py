"""
Ensemble fusion: simple averaging (the published baseline) versus
entropy-weighted fusion (this project's proposed improvement).

THE IDEA
--------
Every paper we compare against fuses its CNNs with an unweighted mean of the
softmax outputs ("soft voting"):

    p_avg(c) = (1/M) * sum_m p_m(c)

That treats a model which is sure (one class at 0.95) exactly like a model
which is guessing (all seven classes near 0.14). Predictive Shannon entropy
measures that uncertainty directly, so we down-weight the uncertain model:

    H(p_m)      = -sum_c p_m(c) * log p_m(c)
    H_norm(p_m) = H(p_m) / log(C)                      -> in [0, 1]
    w_m         = softmax_m( -beta * H_norm(p_m) )
    p_ens(c)    = sum_m w_m * p_m(c)

WHY THIS FORM, NOT exp(1/H)
---------------------------
The obvious "inverse entropy" weighting w_m ~ exp(1/H_m) blows up as H_m
approaches 0 (exp of a huge number), so a single confident model silently
takes the entire weight and the ensemble degenerates into picking one model.
The softmax-of-negative-entropy form is bounded, numerically stable, and has
one interpretable knob.

WHY beta=0 IS IN THE SEARCH GRID
--------------------------------
At beta = 0 the weights are exactly uniform, so the method reduces EXACTLY to
simple averaging. The baseline is therefore a special case of the proposal.
We tune beta on the VALIDATION set only. If validation selects beta = 0, the
honest conclusion is that entropy weighting did not help on this dataset, and
that is what we report.
"""
from __future__ import annotations

import numpy as np

from .config import NUM_CLASSES

EPS = 1e-12


# ── Uncertainty ──────────────────────────────────────────────────────────
def shannon_entropy(probs: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Entropy of each probability row.

    probs: (..., C). Returns (...,). With normalize=True the result is
    divided by log(C), mapping it onto [0, 1] where 0 = completely certain
    and 1 = uniform over all seven classes.
    """
    probs = np.asarray(probs, dtype=np.float64)
    h = -np.sum(probs * np.log(probs + EPS), axis=-1)
    if normalize:
        h = h / np.log(probs.shape[-1])
    return h


# ── Fusion ───────────────────────────────────────────────────────────────
def entropy_weights(probs_stack: np.ndarray, beta: float) -> np.ndarray:
    """Per-sample model weights from predictive entropy.

    probs_stack: (M, N, C) -> returns (M, N), columns summing to 1.
    beta = 0 gives uniform weights (i.e. plain averaging).
    """
    h = shannon_entropy(probs_stack, normalize=True)      # (M, N)
    logits = -float(beta) * h
    logits -= logits.max(axis=0, keepdims=True)           # stabilise
    w = np.exp(logits)
    return w / w.sum(axis=0, keepdims=True)


def inverse_entropy_weights(probs_stack: np.ndarray, k: float = 1.0,
                            eps: float = 0.05) -> np.ndarray:
    """The exp(k/(H+eps)) variant, kept so we can compare against it.

    Included for completeness because it is the form written in the original
    project README. It is numerically fragile — see the module docstring.
    """
    h = shannon_entropy(probs_stack, normalize=True)
    logits = float(k) / (h + eps)
    logits -= logits.max(axis=0, keepdims=True)
    w = np.exp(logits)
    return w / w.sum(axis=0, keepdims=True)


def fuse(probs_stack: np.ndarray, method: str = "mean", beta: float = 0.0,
         k: float = 1.0, model_weights: np.ndarray | None = None) -> np.ndarray:
    """Combine per-model probabilities into one distribution per sample.

    probs_stack: (M, N, C). Returns (N, C), each row summing to 1.

    method:
      'mean'            unweighted soft voting   (published baseline)
      'entropy'         softmax(-beta * H_norm)  (proposed)
      'inverse_entropy' exp(k / (H_norm + eps))  (README variant)
      'fixed'           constant per-model weights tuned on validation
    """
    probs_stack = np.asarray(probs_stack, dtype=np.float64)
    if probs_stack.ndim != 3:
        raise ValueError(f"expected (M, N, C), got {probs_stack.shape}")

    if method == "mean":
        fused = probs_stack.mean(axis=0)
    elif method == "entropy":
        w = entropy_weights(probs_stack, beta)[:, :, None]       # (M, N, 1)
        fused = (w * probs_stack).sum(axis=0)
    elif method == "inverse_entropy":
        w = inverse_entropy_weights(probs_stack, k)[:, :, None]
        fused = (w * probs_stack).sum(axis=0)
    elif method == "fixed":
        if model_weights is None:
            raise ValueError("method='fixed' needs model_weights")
        w = np.asarray(model_weights, dtype=np.float64).reshape(-1, 1, 1)
        w = w / w.sum()
        fused = (w * probs_stack).sum(axis=0)
    else:
        raise ValueError(f"unknown fusion method {method!r}")

    return fused / fused.sum(axis=1, keepdims=True)


# ── Validation-only hyperparameter selection ─────────────────────────────
def _accuracy(probs: np.ndarray, labels: np.ndarray) -> float:
    return float((probs.argmax(axis=1) == labels).mean())


def _macro_f1(probs: np.ndarray, labels: np.ndarray, n_classes=NUM_CLASSES) -> float:
    pred = probs.argmax(axis=1)
    f1s = []
    for c in range(n_classes):
        tp = float(((pred == c) & (labels == c)).sum())
        fp = float(((pred == c) & (labels != c)).sum())
        fn = float(((pred != c) & (labels == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


def tune_beta(val_probs_stack: np.ndarray, val_labels: np.ndarray,
              grid: np.ndarray | None = None) -> dict:
    """Choose beta on the VALIDATION set. The test set is never touched here.

    Selection criterion is macro-F1, not plain accuracy: on a dataset where
    67% of images are `nv`, accuracy is dominated by one class, whereas
    macro-F1 rewards getting the rare and clinically important classes right.
    Ties are broken by accuracy.
    """
    if grid is None:
        grid = np.concatenate([[0.0], np.linspace(0.25, 12.0, 48)])

    labels = np.asarray(val_labels)
    rows = []
    for beta in grid:
        fused = fuse(val_probs_stack, method="entropy", beta=float(beta))
        rows.append({"beta": float(beta),
                     "val_accuracy": _accuracy(fused, labels),
                     "val_macro_f1": _macro_f1(fused, labels)})

    best = max(rows, key=lambda r: (r["val_macro_f1"], r["val_accuracy"]))
    baseline = next(r for r in rows if r["beta"] == 0.0)

    return {
        "best_beta": best["beta"],
        "best_val_accuracy": best["val_accuracy"],
        "best_val_macro_f1": best["val_macro_f1"],
        "baseline_val_accuracy": baseline["val_accuracy"],
        "baseline_val_macro_f1": baseline["val_macro_f1"],
        "val_macro_f1_gain_pp": 100 * (best["val_macro_f1"] - baseline["val_macro_f1"]),
        "val_accuracy_gain_pp": 100 * (best["val_accuracy"] - baseline["val_accuracy"]),
        "reduces_to_simple_averaging": bool(best["beta"] == 0.0),
        "sweep": rows,
    }


# ── Post-hoc calibration ─────────────────────────────────────────────────
def fit_temperature(val_probs: np.ndarray, val_labels: np.ndarray,
                    grid: np.ndarray | None = None) -> float:
    """Single-parameter temperature scaling, fitted on validation only.

    Deep networks are usually over-confident. Dividing the logits by a
    learned T > 1 softens the distribution so the number the app shows the
    user is closer to an honest probability. T is chosen by negative
    log-likelihood, which is a proper scoring rule.
    """
    if grid is None:
        grid = np.linspace(0.5, 5.0, 91)

    logits = np.log(np.asarray(val_probs, dtype=np.float64) + EPS)
    labels = np.asarray(val_labels)
    best_t, best_nll = 1.0, np.inf
    for t in grid:
        z = logits / t
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        nll = float(-np.mean(np.log(p[np.arange(len(labels)), labels] + EPS)))
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return best_t


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply a fitted temperature to probability rows."""
    if temperature == 1.0:
        return np.asarray(probs, dtype=np.float64)
    z = np.log(np.asarray(probs, dtype=np.float64) + EPS) / float(temperature)
    z -= z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def brier_score(probs: np.ndarray, labels: np.ndarray,
                n_classes: int = NUM_CLASSES) -> float:
    """Multi-class Brier score (lower is better)."""
    onehot = np.zeros((len(labels), n_classes))
    onehot[np.arange(len(labels)), np.asarray(labels)] = 1.0
    return float(np.mean(np.sum((np.asarray(probs) - onehot) ** 2, axis=1)))
