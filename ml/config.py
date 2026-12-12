"""
Central configuration for the HAM10000 skin-lesion classification project.

Every constant that must stay IDENTICAL between training and inference lives
here. If you change IMG_SIZE or NORM_MEAN/NORM_STD you must retrain, because
the Streamlit app reads these same values when it preprocesses an upload.
"""
from __future__ import annotations

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
# PROJECT_ROOT is the folder containing this `ml/` package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR        = Path(os.environ.get("SLC_DATA_DIR", PROJECT_ROOT / "data"))
MODELS_DIR      = Path(os.environ.get("SLC_MODELS_DIR", PROJECT_ROOT / "models"))
EXPERIMENTS_DIR = Path(os.environ.get("SLC_EXPERIMENTS_DIR", PROJECT_ROOT / "experiments"))
GRAPHS_DIR      = EXPERIMENTS_DIR / "graphs"

# Files produced by the pipeline
SPLIT_CSV       = EXPERIMENTS_DIR / "splits.csv"          # auditable split assignment
RESULTS_JSON    = EXPERIMENTS_DIR / "results.json"        # all metrics, machine-readable
COMPARISON_CSV  = EXPERIMENTS_DIR / "comparison.csv"      # model comparison table
BENCHMARKS_JSON = EXPERIMENTS_DIR / "benchmarks.json"     # published-paper numbers

# ── The seven HAM10000 diagnostic classes ────────────────────────────────
# Order is FIXED. Model output index i always means CLASSES[i].
CLASSES: list[str] = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

CLASS_NAMES: dict[str, str] = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc":   "Basal cell carcinoma",
    "bkl":   "Benign keratosis-like lesions",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic nevi",
    "vasc":  "Vascular lesions",
}

CLASS_SHORT: dict[str, str] = {
    "akiec": "Actinic keratosis",
    "bcc":   "Basal cell carcinoma",
    "bkl":   "Benign keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic nevus",
    "vasc":  "Vascular lesion",
}

# Clinical grouping used only for display / triage wording in the app.
# NOT used by the model and NOT a clinical instrument.
MALIGNANT    = {"mel", "bcc"}
PRECANCEROUS = {"akiec"}

# ── Image preprocessing (shared by training AND inference) ───────────────
CACHE_SIZE = 256   # images are cached on disk at CACHE_SIZE x CACHE_SIZE
IMG_SIZE   = 224   # network input is IMG_SIZE x IMG_SIZE

# ImageNet statistics — the backbones are ImageNet-pretrained, so inputs must
# be normalised the same way the pretrained weights expect.
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD  = (0.229, 0.224, 0.225)

# ── Split configuration ──────────────────────────────────────────────────
# Fractions are applied at LESION level (not image level) to prevent leakage:
# HAM10000 contains several images of the same physical lesion.
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.10, "test": 0.20}
SPLIT_SEED = 42

# ── Reproducibility ──────────────────────────────────────────────────────
SEED = 42

# ── Training defaults (overridable from the CLI / notebook) ──────────────
DEFAULT_TRAIN = {
    "epochs": 18,
    "batch_size": 48,
    "lr_head": 1e-3,
    "lr_backbone": 1e-4,
    "weight_decay": 1e-4,
    "warmup_epochs": 2,      # epochs with the backbone frozen
    "label_smoothing": 0.05,
    "num_workers": 2,
}

SUPPORTED_ARCHS = ["efficientnet_b0", "resnet50", "densenet121"]


def ensure_dirs() -> None:
    """Create every output directory the pipeline writes into."""
    for d in (DATA_DIR, MODELS_DIR, EXPERIMENTS_DIR, GRAPHS_DIR):
        d.mkdir(parents=True, exist_ok=True)
