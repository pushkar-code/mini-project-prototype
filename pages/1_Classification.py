"""
Classification page — upload a dermoscopic image and get a real prediction.

Every number shown comes from a forward pass through the trained network.
There is no fallback that invents a result: if no checkpoint is present the
page says so and the Classify button stays disabled.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import streamlit as st

from app_common import (DISCLAIMER, class_badge, get_predictor, note,
                        page_header, pill, section, setup_page, sidebar_status,
                        source_line)
from ml.config import CLASS_NAMES, CLASS_SHORT, CLASSES
from ml.palette import INK, INK_SECOND, SERIES, STATUS, sequential_colors

setup_page("Classification", "🔬")
sidebar_status()

page_header(
    "Skin Lesion Classification",
    "Upload a dermoscopic image. The trained model returns a probability for "
    "each of the seven HAM10000 categories.",
)

predictor = get_predictor()

if not predictor.available:
    st.error(f"**Model unavailable.** {predictor.load_error}", icon="🚫")
    note(
        "The app will not fabricate a prediction. Train the model with "
        "<code>notebooks/train_ham10000_colab.ipynb</code>, then unzip the "
        "results bundle into this folder and reload the page."
    )
    st.stop()

# ── Input ────────────────────────────────────────────────────────────────
SAMPLES_DIR = Path("static/samples")
manifest_path = SAMPLES_DIR / "manifest.json"
real_samples = []
if manifest_path.exists():
    try:
        real_samples = json.loads(manifest_path.read_text())
    except json.JSONDecodeError:
        real_samples = []

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("##### 1 · Choose an image")
    uploaded = st.file_uploader(
        "Dermoscopic image", type=["jpg", "jpeg", "png", "bmp", "webp"],
        label_visibility="collapsed",
        help="JPEG, PNG, BMP or WEBP. The image is resized to 256×256 and "
             "centre-cropped to 224×224 — the same pipeline used in training.",
    )

    chosen_path, chosen_truth = None, None
    if real_samples:
        st.caption("…or pick a held-out test image (never seen during training):")
        labels = ["—"] + [f"{s['true_class']} · {s['image_id']}" for s in real_samples]
        pick = st.selectbox("Sample", labels, label_visibility="collapsed")
        if pick != "—":
            s = real_samples[labels.index(pick) - 1]
            chosen_path = SAMPLES_DIR / s["file"]
            chosen_truth = s["true_class"]
    else:
        st.caption(
            "No real sample images are present yet — they ship in the results "
            "bundle produced by the training notebook."
        )

source_image, source_label = None, None
if uploaded is not None:
    source_image, source_label = uploaded, f"uploaded · {uploaded.name}"
elif chosen_path is not None and chosen_path.exists():
    source_image, source_label = chosen_path, f"test sample · {chosen_path.name}"

with right:
    st.markdown("##### 2 · Preview")
    if source_image is None:
        st.info("Choose an image to begin.", icon="📁")
    else:
        try:
            from PIL import Image
            from ml.preprocessing import load_and_resize
            preview = load_and_resize(source_image)
            st.image(preview, caption=f"{source_label} — as the model sees it "
                                      "(256×256 RGB)", width=300)
            if chosen_truth and uploaded is None:
                st.caption(f"Ground-truth label: **{chosen_truth}** "
                           f"({CLASS_SHORT[chosen_truth]})")
        except Exception as exc:
            st.error(f"Could not read that image: {type(exc).__name__}: {exc}",
                     icon="🚫")
            source_image = None

st.markdown("")
run = st.button("Classify image", type="primary", disabled=source_image is None,
                width='content')

# ── Prediction ───────────────────────────────────────────────────────────
if run and source_image is not None:
    try:
        with st.spinner("Running inference…"):
            t0 = time.time()
            result = predictor.predict(source_image)
            elapsed = time.time() - t0
    except Exception as exc:
        st.error(f"Inference failed: {type(exc).__name__}: {exc}", icon="🚫")
        st.stop()

    st.session_state["last_result"] = result
    st.session_state["last_elapsed"] = elapsed
    st.session_state["last_truth"] = chosen_truth if uploaded is None else None

result = st.session_state.get("last_result")
if result:
    elapsed = st.session_state.get("last_elapsed", 0.0)
    truth = st.session_state.get("last_truth")

    section("Prediction")
    top = result["predicted_class"]
    label, kind = class_badge(top)

    c1, c2, c3 = st.columns([1.5, 1, 1])
    with c1:
        st.markdown(f"##### {CLASS_SHORT[top]} &nbsp; {pill(label, kind)}",
                    unsafe_allow_html=True)
        st.caption(CLASS_NAMES[top])
    c2.metric("Confidence", f"{result['confidence']*100:.1f}%")
    c3.metric("Inference time", f"{elapsed*1000:.0f} ms")

    if truth:
        correct = truth == top
        st.markdown(
            f"{pill('correct' if correct else 'incorrect', 'good' if correct else 'crit')} "
            f"&nbsp;ground truth: <b>{truth}</b> ({CLASS_SHORT[truth]})",
            unsafe_allow_html=True)

    # Uncertainty, stated in words rather than left to the colour of a bar.
    ent = result["entropy"]
    if ent > 0.55:
        st.warning(
            f"**The model is uncertain** (normalised entropy {ent:.2f} of a "
            "maximum 1.00). Its probability mass is spread across several "
            "classes, so the top class should not be read as a confident "
            "answer.", icon="⚠️")

    # ── All seven probabilities ──────────────────────────────────────────
    st.markdown("##### Confidence across all seven categories")
    st.caption(
        "One series showing magnitude, so the bars share a single hue and get "
        "darker with probability. Exact values are printed on every bar."
    )

    import plotly.graph_objects as go

    ranked = result["ranked"]
    names = [f"{r['name']} ({r['class']})" for r in ranked][::-1]
    vals = [r["probability"] * 100 for r in ranked][::-1]
    colors = sequential_colors(vals)

    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker=dict(color=colors, line=dict(color="#ffffff", width=2)),
        text=[f"{v:.1f}%" for v in vals], textposition="outside",
        textfont=dict(size=11, color=INK),
        hovertemplate="<b>%{y}</b><br>probability %{x:.2f}%<extra></extra>",
        showlegend=False,
    ))
    fig.update_layout(
        height=300, margin=dict(l=0, r=60, t=8, b=8),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        xaxis=dict(title="Probability (%)", range=[0, max(vals) * 1.22],
                   gridcolor="#e7e7e7", zeroline=False,
                   title_font=dict(size=11, color=INK_SECOND),
                   tickfont=dict(size=10, color=INK_SECOND)),
        yaxis=dict(tickfont=dict(size=11, color=INK), showgrid=False),
        bargap=0.3,
    )
    st.plotly_chart(fig, width='stretch',
                    config={"displayModeBar": False})

    with st.expander("Table view of the same numbers"):
        st.dataframe(
            [{"Class": r["class"], "Diagnosis": CLASS_NAMES[r["class"]],
              "Probability": f"{r['probability']*100:.2f}%"} for r in ranked],
            hide_index=True, width='stretch')

    # ── How the ensemble reached it ──────────────────────────────────────
    if result["n_models"] > 1:
        section("How the ensemble reached this")
        f = result["fusion"]
        st.caption(
            f"Fusion method: **{f['method']}**"
            + (f" (β = {f['beta']:.3f})" if f["method"] == "entropy" else "")
            + f" · configuration read from {f['source']}"
        )

        cols = st.columns(result["n_models"])
        for col, (tag, m) in zip(cols, result["per_model"].items()):
            with col:
                st.markdown(f"**{tag}**")
                st.metric(f"{CLASS_SHORT[m['top_class']]}",
                          f"{m['confidence']*100:.1f}%")
                st.caption(f"entropy {m['entropy']:.3f} · "
                           f"ensemble weight {f['weights'].get(tag, 0):.3f}")

        note(
            "Each network predicts independently; the ensemble combines their "
            "probability distributions. Under entropy weighting a network that "
            "is uncertain on <i>this particular image</i> contributes less. "
            "At β = 0 the weights are uniform and this is exactly the simple "
            "averaging used in the published work we compare against."
        )

    with st.expander("Technical detail"):
        st.json({
            "predicted_class": result["predicted_class"],
            "category": result["category"],
            "normalised_entropy": round(result["entropy"], 4),
            "fusion": result["fusion"],
            "probabilities_displayed": {
                k: round(v, 4) for k, v in result["probabilities"].items()},
            "probabilities_before_temperature_scaling": {
                k: round(v, 4) for k, v in result["raw_fused_probabilities"].items()},
            "models": predictor.model_tags,
        })
        st.caption(
            "Displayed probabilities have a temperature fitted on the "
            "validation set applied, which corrects the over-confidence "
            "typical of deep networks. The raw fused values are shown above "
            "for comparison; the predicted class is unaffected."
        )

section("Important")
st.markdown(f'<div class="note">{DISCLAIMER}</div>', unsafe_allow_html=True)
