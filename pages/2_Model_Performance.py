"""
Model Performance dashboard.

Every number and every chart on this page is derived from
experiments/results.json, which ml/evaluate.py writes after a single pass over
the held-out test set. Nothing here is hardcoded; if the file is absent the
page says so rather than showing placeholders.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from app_common import (get_results, note, page_header, pill, require_results,
                        section, setup_page, sidebar_status, source_line)
from ml.config import CLASS_NAMES, CLASS_SHORT, CLASSES
from ml.palette import INK, INK_SECOND, SERIES, STATUS, BLUE_RAMP

setup_page("Model Performance", "📊")
sidebar_status()

page_header(
    "Model Performance",
    "Measured on the held-out test set. The test set was read once, after "
    "every model and fusion decision had already been made on validation.",
)

results = require_results("the performance dashboard")
if results is None:
    st.stop()

# ── Assemble every evaluated model ───────────────────────────────────────
entries: dict[str, dict] = {}
for tag, m in results.get("single_models", {}).items():
    entries[tag] = m
for name, m in results.get("ensembles", {}).items():
    entries[name] = m

selected_key = results["selected_model"]["key"].split(":", 1)[1]
options = list(entries)
default_idx = options.index(selected_key) if selected_key in options else 0

choice = st.selectbox(
    "Model", options, index=default_idx,
    format_func=lambda k: f"{k}  —  selected by validation macro-F1"
    if k == selected_key else k,
)
m = entries[choice]

proto = results.get("protocol", {})
source_line(
    f"Split: {proto.get('split','—')} · selection: {proto.get('model_selection','—')} · "
    f"test-time augmentation: {proto.get('test_time_augmentation', False)} · "
    f"test images: {m.get('n_samples','—')}"
)

# ── Headline metrics ─────────────────────────────────────────────────────
section("Headline metrics")
c = st.columns(4)
c[0].metric("Accuracy", f"{m['accuracy']*100:.2f}%")
c[1].metric("Balanced accuracy", f"{m['balanced_accuracy']*100:.2f}%")
c[2].metric("Macro F1", f"{m['f1_macro']:.4f}")
c[3].metric("Weighted F1", f"{m['f1_weighted']:.4f}")

c = st.columns(4)
c[0].metric("Macro precision", f"{m['precision_macro']:.4f}")
c[1].metric("Macro recall", f"{m['recall_macro']:.4f}")
auc = m.get("roc_auc_macro_ovr")
c[2].metric("ROC-AUC (macro, OvR)", "—" if auc != auc else f"{auc:.4f}")
c[3].metric("Cohen's κ", f"{m['cohen_kappa']:.4f}")

note(
    "<b>Balanced accuracy matters more than accuracy here.</b> 67% of HAM10000 "
    "is melanocytic nevi, so a model that answered <code>nv</code> for every "
    "image would score about 0.67 accuracy while detecting no melanoma at all. "
    "Balanced accuracy and macro-F1 average performance across the seven "
    "classes, so they refuse to reward that."
)

# ── Melanoma ─────────────────────────────────────────────────────────────
section("Melanoma detection")
mf = m["melanoma_focus"]
c = st.columns(4)
c[0].metric("Melanomas in test set", mf["support"])
c[1].metric("Correctly detected", mf["true_positives"])
c[2].metric("Missed (false negatives)", mf["false_negatives"])
sens = mf.get("sensitivity_recall")
c[3].metric("Sensitivity", "—" if sens is None else f"{sens*100:.1f}%")

if mf["false_negatives"] > 0:
    missed = ", ".join(f"{k} ({v})" for k, v in mf["missed_as"].items())
    st.warning(
        f"**{mf['false_negatives']} melanomas were missed**, classified instead "
        f"as: {missed}. A false negative is the costliest error this system can "
        "make, which is why it is reported separately from overall accuracy.",
        icon="⚠️")
else:
    st.success("No melanomas were missed in this test set.", icon="✅")

# ── Per-class ────────────────────────────────────────────────────────────
section("Per-class performance")
per_class = m["per_class"]
df = pd.DataFrame([{
    "Class": c_, "Diagnosis": per_class[c_]["name"],
    "Support": per_class[c_]["support"],
    "Precision": per_class[c_]["precision"],
    "Recall": per_class[c_]["recall"],
    "F1": per_class[c_]["f1"],
    "Specificity": per_class[c_]["specificity"],
    "ROC-AUC": per_class[c_]["roc_auc"],
} for c_ in CLASSES])

st.dataframe(
    df, hide_index=True, width='stretch',
    column_config={
        col: st.column_config.ProgressColumn(col, min_value=0.0, max_value=1.0,
                                             format="%.3f")
        for col in ("Precision", "Recall", "F1", "Specificity", "ROC-AUC")
    })
st.caption(
    "Support is the number of test images of that class. The rare classes "
    "(df, vasc, akiec) have small support, so their scores carry wide "
    "uncertainty — a couple of images changing side moves them noticeably."
)

# ── Confusion matrix ─────────────────────────────────────────────────────
section("Confusion matrix")
import plotly.graph_objects as go
import numpy as np

cm = np.array(m["confusion_matrix"], dtype=float)
row_sums = cm.sum(axis=1, keepdims=True)
cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

view = st.radio("Values", ["Row-normalised (recall per class)", "Raw counts"],
                horizontal=True, label_visibility="collapsed")
normalized = view.startswith("Row")
z = cm_norm if normalized else cm

fig = go.Figure(go.Heatmap(
    z=z, x=CLASSES, y=CLASSES,
    colorscale=[[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)],
    zmin=0, zmax=1 if normalized else cm.max(),
    xgap=2, ygap=2,
    text=[[f"{cm_norm[i][j]:.2f}<br>({int(cm[i][j])})" if normalized
           else f"{int(cm[i][j])}" for j in range(len(CLASSES))]
          for i in range(len(CLASSES))],
    texttemplate="%{text}", textfont=dict(size=10),
    hovertemplate="true <b>%{y}</b> → predicted <b>%{x}</b>"
                  "<br>%{z:.3f}<extra></extra>",
    colorbar=dict(title=dict(text="recall" if normalized else "images",
                             font=dict(size=11, color=INK_SECOND)),
                  tickfont=dict(size=10, color=INK_SECOND), thickness=14),
))
fig.update_layout(
    height=480, margin=dict(l=0, r=0, t=10, b=0),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    xaxis=dict(title="Predicted", side="bottom",
               title_font=dict(size=12, color=INK_SECOND),
               tickfont=dict(size=11, color=INK)),
    yaxis=dict(title="True", autorange="reversed",
               title_font=dict(size=12, color=INK_SECOND),
               tickfont=dict(size=11, color=INK)),
)
st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})
st.caption("Diagonal = correct. Row-normalised values are per-class recall; "
           "raw counts are in brackets.")

# ── Model comparison ─────────────────────────────────────────────────────
section("Model comparison")
st.caption("All models evaluated on the identical test set.")

comp = pd.DataFrame([{
    "Model": k,
    "Accuracy": v["accuracy"],
    "Balanced accuracy": v["balanced_accuracy"],
    "Macro F1": v["f1_macro"],
    "Weighted F1": v["f1_weighted"],
} for k, v in entries.items()])

metrics_to_plot = ["Accuracy", "Balanced accuracy", "Macro F1"]
fig = go.Figure()
for i, metric in enumerate(metrics_to_plot):
    fig.add_bar(
        name=metric, x=comp["Model"], y=comp[metric],
        marker=dict(color=SERIES[i], line=dict(color="#ffffff", width=2)),
        text=[f"{v:.3f}" for v in comp[metric]], textposition="outside",
        textfont=dict(size=10, color=INK),
        hovertemplate=f"<b>%{{x}}</b><br>{metric}: %{{y:.4f}}<extra></extra>",
    )
fig.update_layout(
    barmode="group", height=400, margin=dict(l=0, r=0, t=40, b=0),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    yaxis=dict(range=[0, 1.08], gridcolor="#e7e7e7", zeroline=False,
               title="Score", title_font=dict(size=12, color=INK_SECOND),
               tickfont=dict(size=10, color=INK_SECOND)),
    xaxis=dict(tickfont=dict(size=11, color=INK)),
    legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11, color=INK_SECOND)),
    bargap=0.25, bargroupgap=0.08,
)
st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})

with st.expander("Table view"):
    st.dataframe(comp.round(4), hide_index=True, width='stretch')
    csv_path = Path("experiments/comparison.csv")
    if csv_path.exists():
        st.download_button("Download comparison.csv", csv_path.read_bytes(),
                           "comparison.csv", "text/csv")

# ── Training curves ──────────────────────────────────────────────────────
section("Training history")
figures = results.get("figures", {})
curve_keys = [("training_accuracy", "Accuracy"), ("training_loss", "Loss"),
              ("validation_macro_f1", "Validation macro-F1")]
available = [(k, lbl) for k, lbl in curve_keys
             if k in figures and Path(figures[k]).exists()]

if available:
    tabs = st.tabs([lbl for _, lbl in available])
    for tab, (key, lbl) in zip(tabs, available):
        with tab:
            st.image(figures[key], width='stretch')
    st.caption(
        "Solid lines are training, dashed are validation. The gap between them "
        "is the overfitting signal: a training curve that keeps improving while "
        "validation flattens means the model is memorising rather than "
        "generalising. The selected epoch is the one with the best validation "
        "macro-F1, not the last epoch."
    )
else:
    st.info("Training-curve figures were not found in experiments/graphs/.",
            icon="ℹ️")

# ── Calibration ──────────────────────────────────────────────────────────
section("Calibration and uncertainty")
c = st.columns(3)
c[0].metric("Brier score", f"{m['brier_score']:.4f}",
            help="Lower is better. Measures how well the probabilities "
                 "themselves are calibrated, not just which class wins.")
c[1].metric("Mean predictive entropy", f"{m['mean_predictive_entropy']:.4f}",
            help="0 = always certain, 1 = uniform across all seven classes.")
if "beta" in m:
    c[2].metric("Fusion β", f"{m['beta']:.3f}",
                help="Entropy-weighting temperature, tuned on validation only. "
                     "β = 0 is exactly simple averaging.")

# ── Classification report ────────────────────────────────────────────────
with st.expander("Full scikit-learn classification report"):
    st.code(m["classification_report_text"], language="text")

with st.expander("Evaluation protocol (how these numbers were produced)"):
    st.json(proto)
