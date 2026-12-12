"""
Pre-Trained Models for Classification of Skin Lesion Images — Streamlit application (home page).

Run with:   streamlit run app_streamlit.py

This file never trains anything. Training lives in ml/train.py and is run
from the Colab notebook; the app only loads a saved checkpoint and reads
experiments/results.json.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from app_common import (APP_CAPTION, APP_TITLE, DISCLAIMER, note, page_header,
                        pill, pipeline_status, section, setup_page,
                        sidebar_status, source_line)
from ml.config import CLASS_NAMES, CLASSES, MALIGNANT, PRECANCEROUS

setup_page("Overview")
sidebar_status()

page_header(
    APP_TITLE,
    "Transfer learning with ImageNet-pretrained CNNs, fine-tuned on HAM10000 to "
    "classify dermoscopic images into seven diagnostic categories. " + APP_CAPTION,
)

status = pipeline_status()

# ── Current state of the pipeline ────────────────────────────────────────
if not status["has_models"]:
    st.warning(
        "**No trained model is loaded yet.** The classification page will not "
        "make predictions until a checkpoint is present in `models/`.",
        icon="⚠️")
    note(
        "This app deliberately shows nothing rather than simulating a result. "
        "To train the model, open <code>notebooks/train_ham10000_colab.ipynb</code> "
        "in Google Colab, run it end to end, then unzip the results bundle it "
        "produces into this folder."
    )
else:
    results = status["results"]
    if results:
        sel = results["selected_model"]
        rc = results.get("research_comparison", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test accuracy", f"{sel['accuracy']*100:.2f}%")
        c2.metric("Balanced accuracy", f"{sel['balanced_accuracy']*100:.2f}%")
        c3.metric("Macro F1", f"{sel['f1_macro']:.4f}")
        c4.metric("Best model", sel["key"].split(":", 1)[1])
        source_line(
            "Measured on a held-out, lesion-grouped test set that was read "
            "once, after all model and fusion choices were fixed on validation. "
            "Every figure on these pages is read from "
            "<code>experiments/results.json</code>."
        )
    else:
        st.info("Model checkpoints found, but evaluation has not run yet.",
                icon="ℹ️")

# ── What the project does ────────────────────────────────────────────────
section("What this project does")

col_a, col_b = st.columns([1.15, 1])
with col_a:
    st.markdown(
        """
**Classification** — upload a dermoscopic image and the trained network returns a
probability for each of the seven HAM10000 categories. The image is preprocessed
with exactly the code used in training, so what the model sees at demo time
matches what it saw while learning.

**Model performance** — accuracy, balanced accuracy, macro and weighted F1,
per-class precision and recall, ROC-AUC, confusion matrices and training curves,
all loaded from the saved evaluation output.

**Research comparison** — our measured result placed beside published HAM10000
benchmarks, with the differences in experimental protocol stated rather than
glossed over.
        """
    )
with col_b:
    st.markdown("##### Method at a glance")
    st.markdown(
        """
| Stage | Choice |
|---|---|
| Split | lesion-level, stratified, 70/10/20 |
| Backbones | EfficientNet-B0, DenseNet-121 |
| Transfer | ImageNet, warm-up then fine-tune |
| Imbalance | class-weighted loss |
| Selection | validation macro-F1 |
| Fusion | entropy-weighted vs averaging |
| Test set | read once, at the end |
        """
    )

# ── The seven classes ────────────────────────────────────────────────────
section("The seven diagnostic categories")
st.caption(
    "Risk wording below is for interface context only. It is not produced by "
    "the model, which outputs the seven probabilities and nothing else."
)

rows = []
for c in CLASSES:
    group = ("Malignant" if c in MALIGNANT else
             "Pre-cancerous" if c in PRECANCEROUS else "Benign")
    rows.append({"Code": c, "Diagnosis": CLASS_NAMES[c], "Group": group})
st.dataframe(rows, hide_index=True, width='stretch')

# ── Honest framing ───────────────────────────────────────────────────────
section("Scope and limitations")
st.markdown(
    """
- **Not a diagnostic tool.** This is coursework, not a validated clinical system.
- **Skin-tone coverage is narrow.** HAM10000 was collected in Austria and
  Australia and is overwhelmingly light-skinned. Adhikari (2025) reviewed 21
  public skin-image datasets covering more than 100,000 images and found only
  2,436 with any Fitzpatrick annotation — of which **10 were type V and 1 was
  type VI**. Accuracy reported here should not be assumed to transfer to
  darker skin.
- **A confidence score is not a probability of disease.** It is a softmax
  output over seven training categories, and the model has no category for
  "something I have never seen".
- **Single dataset.** No external validation set was used, so these numbers
  describe HAM10000, not dermatology in general.
    """
)
st.markdown(f'<div class="note">{DISCLAIMER}</div>', unsafe_allow_html=True)
