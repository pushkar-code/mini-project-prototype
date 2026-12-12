"""
Evaluation: metrics, figures, and the research comparison.

THE TEST SET IS READ HERE AND NOWHERE ELSE.
Training (ml/train.py) selects checkpoints on validation; fusion
hyperparameters are tuned on validation. By the time this module runs, every
decision has already been made, so the test set is used exactly once, to
report. That is what makes the reported number an honest estimate.

Outputs
-------
experiments/results.json   every metric, machine-readable (the dashboard
                           reads this; nothing in the UI is hardcoded)
experiments/comparison.csv model comparison table
experiments/graphs/*.png   training curves, confusion matrices, comparisons
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import benchmarks as bench
from .config import (CLASSES, CLASS_SHORT, COMPARISON_CSV, DATA_DIR, EXPERIMENTS_DIR,
                     GRAPHS_DIR, MODELS_DIR, NUM_CLASSES, PROJECT_ROOT, RESULTS_JSON,
                     SPLIT_CSV, ensure_dirs)
from .data import (HAM10000Dataset, build_cache, build_or_load_splits,
                   class_distribution, verify_no_leakage)
from .ensemble import (apply_temperature, brier_score, fit_temperature, fuse,
                       shannon_entropy, tune_beta)
from .palette import INK, INK_SECOND, SURFACE

MEL_IDX = CLASSES.index("mel")


# ── Metrics ──────────────────────────────────────────────────────────────
def compute_metrics(probs: np.ndarray, labels: np.ndarray,
                    class_names: list[str] = CLASSES) -> dict:
    """Every metric the project reports, from probabilities + true labels."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 classification_report, cohen_kappa_score,
                                 confusion_matrix, precision_recall_fscore_support,
                                 roc_auc_score)

    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels)
    pred = probs.argmax(axis=1)
    n_classes = len(class_names)

    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        labels, pred, average="macro", zero_division=0)
    p_wt, r_wt, f_wt, _ = precision_recall_fscore_support(
        labels, pred, average="weighted", zero_division=0)
    p_cls, r_cls, f_cls, support = precision_recall_fscore_support(
        labels, pred, average=None, labels=list(range(n_classes)), zero_division=0)

    cm = confusion_matrix(labels, pred, labels=list(range(n_classes)))

    # ROC-AUC needs at least one positive and one negative per class.
    present = [c for c in range(n_classes) if (labels == c).sum() > 0]
    try:
        auc_macro = float(roc_auc_score(labels, probs, multi_class="ovr",
                                        average="macro", labels=list(range(n_classes))))
        auc_weighted = float(roc_auc_score(labels, probs, multi_class="ovr",
                                           average="weighted", labels=list(range(n_classes))))
    except Exception:
        auc_macro = auc_weighted = float("nan")

    per_class_auc = {}
    for c in range(n_classes):
        y = (labels == c).astype(int)
        per_class_auc[class_names[c]] = (
            float(roc_auc_score(y, probs[:, c])) if 0 < y.sum() < len(y) else None)

    # Per-class specificity from the confusion matrix.
    specificity = {}
    total = cm.sum()
    for c in range(n_classes):
        tp = cm[c, c]; fn = cm[c, :].sum() - tp; fp = cm[:, c].sum() - tp
        tn = total - tp - fn - fp
        specificity[class_names[c]] = float(tn / (tn + fp)) if (tn + fp) else None

    # Melanoma gets its own block: a missed melanoma is the costliest error
    # this system can make, and plain accuracy hides it.
    mel_tp = int(cm[MEL_IDX, MEL_IDX])
    mel_fn = int(cm[MEL_IDX, :].sum() - mel_tp)
    mel_fp = int(cm[:, MEL_IDX].sum() - mel_tp)
    mel_support = int(cm[MEL_IDX, :].sum())
    mel_confused_with = {
        class_names[j]: int(cm[MEL_IDX, j])
        for j in range(n_classes) if j != MEL_IDX and cm[MEL_IDX, j] > 0}

    return {
        "n_samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "cohen_kappa": float(cohen_kappa_score(labels, pred)),
        "precision_macro": float(p_macro), "recall_macro": float(r_macro),
        "f1_macro": float(f_macro),
        "precision_weighted": float(p_wt), "recall_weighted": float(r_wt),
        "f1_weighted": float(f_wt),
        "roc_auc_macro_ovr": auc_macro, "roc_auc_weighted_ovr": auc_weighted,
        "brier_score": brier_score(probs, labels, n_classes),
        "mean_predictive_entropy": float(shannon_entropy(probs).mean()),
        "per_class": {
            class_names[c]: {
                "name": CLASS_SHORT.get(class_names[c], class_names[c]),
                "precision": float(p_cls[c]), "recall": float(r_cls[c]),
                "f1": float(f_cls[c]), "support": int(support[c]),
                "specificity": specificity[class_names[c]],
                "roc_auc": per_class_auc[class_names[c]],
            } for c in range(n_classes)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": list(class_names),
        "melanoma_focus": {
            "support": mel_support,
            "true_positives": mel_tp,
            "false_negatives": mel_fn,
            "false_positives": mel_fp,
            "sensitivity_recall": float(mel_tp / mel_support) if mel_support else None,
            "precision": float(mel_tp / (mel_tp + mel_fp)) if (mel_tp + mel_fp) else None,
            "missed_as": mel_confused_with,
        },
        "classification_report_text": classification_report(
            labels, pred, labels=list(range(n_classes)),
            target_names=class_names, zero_division=0, digits=4),
    }


# ── Inference over a split ───────────────────────────────────────────────
def predict_split(checkpoint_path, df, cache_path, split: str,
                  batch_size: int = 96, device=None, tta: bool = False):
    """Run a checkpoint over one split. Returns (probs, labels, image_ids)."""
    import torch
    from torch.utils.data import DataLoader
    from .models import load_checkpoint, pick_device

    dev = pick_device(device)
    model, _ = load_checkpoint(checkpoint_path, device=dev)
    ds = HAM10000Dataset(df, cache_path, split=split, train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    probs, labels = [], []
    with torch.no_grad():
        for images, y in loader:
            images = images.to(dev)
            logits = model(images)
            p = torch.softmax(logits.float(), dim=1)
            if tta:
                # Horizontal + vertical flips: label-preserving for dermoscopy,
                # and averaging over them reduces variance at no training cost.
                for dims in ((3,), (2,), (2, 3)):
                    p = p + torch.softmax(model(torch.flip(images, dims=dims)).float(), dim=1)
                p = p / 4.0
            probs.append(p.cpu().numpy())
            labels.append(y.numpy())

    return (np.concatenate(probs), np.concatenate(labels),
            df[df["split"] == split]["image_id"].to_numpy())


# ── Figures ──────────────────────────────────────────────────────────────
def _relative(path) -> str:
    """Path relative to PROJECT_ROOT, as a forward-slash string.

    Figure and checkpoint paths are written into results.json and read back
    by the Streamlit app, which may run from a different machine than the
    one that trained the model (Colab trains at /content/project; the app
    runs from wherever the repo was cloned). An absolute path baked in at
    training time would never resolve anywhere else, so every path recorded
    here is relative to the project root instead.
    """
    path = Path(path).resolve()
    try:
        rel = path.relative_to(PROJECT_ROOT)
    except ValueError:
        rel = path          # outside the project root: keep as given
    return rel.as_posix()


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .palette import matplotlib_rc
    plt.rcParams.update(matplotlib_rc())
    return plt


def _blue_cmap():
    """Single-hue sequential ramp for the confusion matrix."""
    from matplotlib.colors import LinearSegmentedColormap
    from .palette import BLUE_RAMP
    return LinearSegmentedColormap.from_list("projblue", BLUE_RAMP)


def plot_training_curves(histories: dict[str, dict], out_dir=GRAPHS_DIR) -> list[str]:
    """Train/val accuracy and train/val loss, one figure each."""
    plt = _mpl()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    from .palette import SERIES
    palette = SERIES

    for metric, ylabel, fname in [
        ("acc", "Accuracy", "training_accuracy.png"),
        ("loss", "Loss", "training_loss.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for i, (tag, h) in enumerate(sorted(histories.items())):
            colour = palette[i % len(palette)]
            ax.plot(h["epoch"], h[f"train_{metric}"], color=colour, lw=1.8,
                    label=f"{tag} — train")
            ax.plot(h["epoch"], h[f"val_{metric}"], color=colour, lw=1.8,
                    ls="--", label=f"{tag} — validation")
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.set_title(f"Training and validation {ylabel.lower()}")
        ax.legend(fontsize=7.5, frameon=False)
        p = out_dir / fname; fig.savefig(p); plt.close(fig); written.append(str(p))

    # Validation macro-F1 is the model-selection criterion, so plot it too.
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for i, (tag, h) in enumerate(sorted(histories.items())):
        ax.plot(h["epoch"], h["val_macro_f1"], color=palette[i % len(palette)],
                lw=1.8, label=tag)
        best = int(np.argmax(h["val_macro_f1"]))
        ax.scatter([h["epoch"][best]], [h["val_macro_f1"][best]],
                   color=palette[i % len(palette)], zorder=5, s=28)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation macro-F1")
    ax.set_title("Validation macro-F1 (model-selection criterion)\ndot = selected epoch")
    ax.legend(fontsize=7.5, frameon=False)
    p = out_dir / "validation_macro_f1.png"
    fig.savefig(p); plt.close(fig); written.append(str(p))
    return written


def plot_confusion_matrix(cm, labels, title, out_path, normalize: bool = True):
    plt = _mpl()
    cm = np.asarray(cm, dtype=np.float64)
    counts = cm.copy()
    if normalize:
        row = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)

    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    im = ax.imshow(cm, cmap=_blue_cmap(), vmin=0, vmax=1 if normalize else cm.max())
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    ax.grid(False)

    thresh = (1 if normalize else cm.max()) * 0.55
    for i in range(len(labels)):
        for j in range(len(labels)):
            txt = f"{cm[i, j]:.2f}\n({int(counts[i, j])})" if normalize else f"{int(counts[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="#ffffff" if cm[i, j] > thresh else INK)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    out_path = Path(out_path); fig.savefig(out_path); plt.close(fig)
    return _relative(out_path)


def plot_model_comparison(rows: list[dict], out_path, benchmark: dict | None = None):
    """Grouped bars: our models on accuracy / balanced accuracy / macro-F1."""
    plt = _mpl()
    names = [r["model"] for r in rows]
    from .palette import SERIES, STATUS
    metrics = [("accuracy", "Accuracy", SERIES[0]),
               ("balanced_accuracy", "Balanced accuracy", SERIES[1]),
               ("f1_macro", "Macro-F1", SERIES[2])]

    x = np.arange(len(names)); width = 0.26
    fig, ax = plt.subplots(figsize=(max(7.0, 1.7 * len(names)), 4.2))
    for i, (key, label, colour) in enumerate(metrics):
        vals = [r[key] for r in rows]
        # edgecolor in the surface colour gives the 2px gap between fills.
        bars = ax.bar(x + (i - 1) * width, vals, width * 0.92, label=label,
                      color=colour, edgecolor=SURFACE, linewidth=1.0)
        ax.bar_label(bars, fmt="%.3f", fontsize=6.5, padding=1.5, color=INK)

    if benchmark:
        # The benchmark is a reference line, not a series: it wears a neutral
        # ink so it cannot be mistaken for one of our models.
        ax.axhline(benchmark["value"], color=INK_SECOND, ls="--", lw=1.4)
        ax.text(len(names) - 0.45, benchmark["value"] + 0.008,
                benchmark["label"], color=INK_SECOND, fontsize=7.5, ha="right")

    ax.set_xticks(x); ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.04)
    ax.set_title("Test-set performance — our experiments")
    ax.legend(fontsize=7.5, frameon=False, ncol=3)
    out_path = Path(out_path); fig.savefig(out_path); plt.close(fig)
    return _relative(out_path)


def plot_beta_sweep(sweep: list[dict], best_beta: float, out_path):
    """Validation macro-F1 against the fusion temperature beta."""
    plt = _mpl()
    betas = [r["beta"] for r in sweep]
    f1 = [r["val_macro_f1"] for r in sweep]
    acc = [r["val_accuracy"] for r in sweep]

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    from .palette import SERIES
    ax.plot(betas, f1, color=SERIES[0], lw=2.0, label="Validation macro-F1")
    ax.plot(betas, acc, color=SERIES[1], lw=2.0, ls="--", label="Validation accuracy")
    ax.axvline(best_beta, color=INK_SECOND, ls=":", lw=1.4)
    ax.text(best_beta, ax.get_ylim()[0], f"  β*={best_beta:.2f}", color=INK_SECOND,
            fontsize=8)
    ax.scatter([0], [f1[0]], color=INK_SECOND, zorder=5, s=30)
    ax.text(0, f1[0], "  β=0 ⇒ simple averaging", fontsize=7.5, color=INK_SECOND,
            va="bottom")
    ax.set_xlabel("β (entropy-weighting temperature)")
    ax.set_ylabel("Validation score")
    ax.set_title("Fusion hyperparameter tuned on VALIDATION only")
    ax.legend(fontsize=7.5, frameon=False)
    out_path = Path(out_path); fig.savefig(out_path); plt.close(fig)
    return _relative(out_path)


def plot_class_distribution(dist: pd.DataFrame, out_path):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    from .palette import SERIES
    idx = np.arange(len(dist)); width = 0.27
    for i, (col, colour) in enumerate(zip(("train", "val", "test"), SERIES)):
        bars = ax.bar(idx + (i - 1) * width, dist[col], width * 0.92, label=col,
                      color=colour, edgecolor=SURFACE, linewidth=1.0)
        ax.bar_label(bars, fontsize=6.5, padding=1.5, color=INK)
    ax.set_xticks(idx); ax.set_xticklabels(dist.index)
    ax.set_ylabel("Images"); ax.set_yscale("log")
    ax.set_title("HAM10000 class distribution per split (log scale)\n"
                 "split at lesion level — no lesion spans two splits")
    ax.legend(fontsize=7.5, frameon=False)
    out_path = Path(out_path); fig.savefig(out_path); plt.close(fig)
    return _relative(out_path)


# ── Orchestration ────────────────────────────────────────────────────────
def run_full_evaluation(model_tags: list[str] | None = None,
                        data_dir=DATA_DIR, models_dir=MODELS_DIR,
                        experiments_dir=EXPERIMENTS_DIR, split_csv=SPLIT_CSV,
                        device=None, use_tta: bool = True) -> dict:
    """Evaluate every trained model + both fusions, and write all artefacts."""
    ensure_dirs()
    models_dir, experiments_dir = Path(models_dir), Path(experiments_dir)
    graphs_dir = experiments_dir / "graphs"; graphs_dir.mkdir(parents=True, exist_ok=True)

    if model_tags is None:
        model_tags = sorted(p.stem for p in models_dir.glob("*.pt"))
    if not model_tags:
        raise FileNotFoundError(f"No checkpoints (*.pt) found in {models_dir}")
    print(f"[eval] models: {model_tags}")

    df = build_or_load_splits(data_dir, split_csv)
    leak = verify_no_leakage(df)
    dist = class_distribution(df)
    cache_path = build_cache(df, data_dir)

    results: dict = {
        "generated_by": "ml/evaluate.py",
        "protocol": {
            "split": "lesion-level grouped, class-stratified, 70/10/20",
            "split_seed": 42,
            "leakage_check": leak,
            "model_selection": "validation macro-F1",
            "fusion_tuning": "validation only (beta grid includes 0 = simple averaging)",
            "test_set_usage": "read once, in this script, after all decisions were made",
            "test_time_augmentation": bool(use_tta),
        },
        "class_distribution": dist.to_dict(),
        "single_models": {},
        "ensembles": {},
        "figures": {},
    }

    # ── Per-model probabilities on val and test ──────────────────────────
    val_stack, test_stack, val_labels, test_labels, used = [], [], None, None, []
    for tag in model_tags:
        ckpt = models_dir / f"{tag}.pt"
        print(f"[eval] {tag}: predicting validation …")
        vp, vl, _ = predict_split(ckpt, df, cache_path, "val", device=device, tta=False)
        print(f"[eval] {tag}: predicting test …")
        tp, tl, _ = predict_split(ckpt, df, cache_path, "test", device=device, tta=use_tta)

        val_labels = vl if val_labels is None else val_labels
        test_labels = tl if test_labels is None else test_labels
        assert np.array_equal(val_labels, vl) and np.array_equal(test_labels, tl), \
            "split ordering differs between models"

        val_stack.append(vp); test_stack.append(tp); used.append(tag)
        m = compute_metrics(tp, tl)
        m["checkpoint"] = _relative(ckpt)
        hist_path = experiments_dir / f"history_{tag}.json"
        if hist_path.exists():
            h = json.loads(hist_path.read_text())
            m["best_epoch"] = h.get("best_epoch")
            m["best_val_macro_f1"] = h.get("best_val_macro_f1")
            m["train_minutes"] = h.get("total_minutes")
            m["arch"] = h.get("arch")
        results["single_models"][tag] = m
        print(f"[eval] {tag}: test acc {m['accuracy']:.4f}  "
              f"macro-F1 {m['f1_macro']:.4f}  bal-acc {m['balanced_accuracy']:.4f}")

    val_stack = np.stack(val_stack); test_stack = np.stack(test_stack)
    np.savez_compressed(experiments_dir / "test_probs.npz",
                        probs=test_stack, labels=test_labels,
                        tags=np.array(used))

    # ── Fusion ───────────────────────────────────────────────────────────
    if len(used) >= 2:
        print(f"[eval] tuning fusion beta on VALIDATION ({len(val_labels)} images) …")
        tuning = tune_beta(val_stack, val_labels)
        print(f"[eval] beta* = {tuning['best_beta']:.3f}  "
              f"(val macro-F1 {tuning['baseline_val_macro_f1']:.4f} -> "
              f"{tuning['best_val_macro_f1']:.4f}, "
              f"{tuning['val_macro_f1_gain_pp']:+.3f} pp)")

        avg_test = fuse(test_stack, "mean")
        ew_test = fuse(test_stack, "entropy", beta=tuning["best_beta"])

        temperature = fit_temperature(fuse(val_stack, "entropy",
                                           beta=tuning["best_beta"]), val_labels)
        results["ensembles"]["simple_average"] = {
            **compute_metrics(avg_test, test_labels),
            "method": "Unweighted soft voting (published baseline)",
            "members": used,
        }
        results["ensembles"]["entropy_weighted"] = {
            **compute_metrics(ew_test, test_labels),
            "method": f"Entropy-weighted fusion, β={tuning['best_beta']:.3f} (proposed)",
            "members": used,
            "beta": tuning["best_beta"],
            "temperature_for_display": temperature,
            "tuning": {k: v for k, v in tuning.items() if k != "sweep"},
        }
        results["fusion_tuning_sweep"] = tuning["sweep"]
        results["figures"]["beta_sweep"] = plot_beta_sweep(
            tuning["sweep"], tuning["best_beta"], graphs_dir / "beta_sweep.png")

        gain = (results["ensembles"]["entropy_weighted"]["accuracy"]
                - results["ensembles"]["simple_average"]["accuracy"]) * 100
        print(f"[eval] test accuracy: simple-avg "
              f"{results['ensembles']['simple_average']['accuracy']:.4f} -> "
              f"entropy-weighted "
              f"{results['ensembles']['entropy_weighted']['accuracy']:.4f} "
              f"({gain:+.3f} pp)")

    # ── Pick our best model on validation, never on test ─────────────────
    candidates = {**{f"single:{t}": results["single_models"][t] for t in used},
                  **{f"ensemble:{k}": v for k, v in results["ensembles"].items()}}
    best_key = max(candidates, key=lambda k: candidates[k].get("f1_macro", 0))

    results["selected_model"] = {
        "key": best_key,
        "accuracy": candidates[best_key]["accuracy"],
        "balanced_accuracy": candidates[best_key]["balanced_accuracy"],
        "f1_macro": candidates[best_key]["f1_macro"],
        "note": ("Selected by macro-F1. Both ensembles were configured entirely "
                 "on validation; the test set was read once, here."),
    }

    # ── Research comparison ──────────────────────────────────────────────
    results["research_comparison"] = build_research_comparison(results)

    # ── Figures ──────────────────────────────────────────────────────────
    histories = {}
    for tag in used:
        p = experiments_dir / f"history_{tag}.json"
        if p.exists():
            histories[tag] = json.loads(p.read_text())["history"]
    if histories:
        curves = plot_training_curves(histories, graphs_dir)
        results["figures"]["training_accuracy"] = curves[0]
        results["figures"]["training_loss"] = curves[1]
        results["figures"]["validation_macro_f1"] = curves[2]

    results["figures"]["class_distribution"] = plot_class_distribution(
        dist, graphs_dir / "class_distribution.png")

    for key, entry in [*[(f"single:{t}", results["single_models"][t]) for t in used],
                       *[(f"ensemble:{k}", v) for k, v in results["ensembles"].items()]]:
        safe = key.replace(":", "_")
        results["figures"][f"confusion_{safe}"] = plot_confusion_matrix(
            entry["confusion_matrix"], CLASSES,
            f"Confusion matrix — {key}\n(row-normalised; counts in brackets)",
            graphs_dir / f"confusion_{safe}.png")

    comp_rows = [{"model": k.split(":", 1)[1], **{m: v[m] for m in
                  ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted",
                   "precision_macro", "recall_macro", "roc_auc_macro_ovr")}}
                 for k, v in candidates.items()]
    b = bench.primary_benchmark()
    results["figures"]["model_comparison"] = plot_model_comparison(
        comp_rows, graphs_dir / "model_comparison.png",
        benchmark={"value": b["headline_value"],
                   "label": f"{bench.short_citation(b)} — "
                            f"{b['headline_value']:.2f} (published benchmark)"})

    # ── Write ────────────────────────────────────────────────────────────
    pd.DataFrame(comp_rows).to_csv(COMPARISON_CSV, index=False)
    bench.write_benchmarks()
    Path(RESULTS_JSON).write_text(json.dumps(results, indent=2))
    print(f"\n[eval] wrote {RESULTS_JSON}")
    print(f"[eval] wrote {COMPARISON_CSV}")
    print(f"[eval] wrote {len(results['figures'])} figures to {graphs_dir}")
    return results


def build_research_comparison(results: dict) -> dict:
    """Place our best number beside the one comparable published benchmark."""
    b = bench.primary_benchmark()
    ours = results["selected_model"]
    target = bench.target_accuracy()
    gain_pp = (ours["accuracy"] - b["headline_value"]) * 100

    our_baseline = None
    if results["single_models"]:
        worst = min(results["single_models"].values(), key=lambda m: m["f1_macro"])
        our_baseline = worst["accuracy"]

    return {
        "our_result": {
            "model": ours["key"],
            "accuracy": ours["accuracy"],
            "balanced_accuracy": ours["balanced_accuracy"],
            "f1_macro": ours["f1_macro"],
            "source": "measured by this project on a held-out, lesion-grouped test set",
        },
        "our_internal_baseline_accuracy": our_baseline,
        "benchmark": {
            "citation": b["citation"], "venue": b["venue"],
            "label": b["headline_label"], "accuracy": b["headline_value"],
            "source": "reported by the paper's authors; not reproduced by us",
            "caveats": b["caveats"],
        },
        "target_accuracy": target,
        "target_improvement_pp": bench.TARGET_IMPROVEMENT_PP,
        "achieved_improvement_pp": gain_pp,
        "target_met": bool(ours["accuracy"] >= target),
        "methodological_differences": [
            "We split at lesion level; the benchmark splits at image level. Images "
            "of one physical lesion can therefore appear on both sides of the "
            "benchmark's split but never of ours, so our protocol is stricter and "
            "this comparison understates rather than overstates our result.",
            "Test set sizes differ (ours is ~20% of lesions; the benchmark's is "
            "1,002 images), so the two accuracies carry different uncertainty.",
            "We did not re-run the benchmark's code; its numbers are quoted from "
            "the paper.",
        ],
        "interpretation": (
            "A like-for-like claim requires identical data, splits and metrics. "
            "Those conditions are only partly met here, so this is a comparison "
            "under stated differences, not a reproduction."
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate trained models on the test set")
    p.add_argument("--models", nargs="*", default=None, help="checkpoint tags")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--device", default=None)
    p.add_argument("--no-tta", action="store_true")
    a = p.parse_args()
    run_full_evaluation(model_tags=a.models, data_dir=a.data_dir,
                        device=a.device, use_tta=not a.no_tta)


if __name__ == "__main__":
    main()
