"""
HAM10000 dataset handling: metadata, leakage-safe splitting, image cache.

THE LEAKAGE PROBLEM
-------------------
HAM10000 contains 10,015 images of only ~7,470 distinct lesions: many
lesions were photographed more than once. A plain random image-level split
therefore puts near-duplicate photographs of the SAME physical lesion into
both the training and the test set. The model can then score well by
recognising a lesion it has already memorised, which inflates test accuracy
without any real generalisation.

We split at LESION level (`lesion_id`), stratified by diagnosis, so every
image of a lesion lands in exactly one of train / val / test. This is a
strictly harder and more honest protocol than the image-level split used by
several published HAM10000 papers, and we say so when we compare numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (CACHE_SIZE, CLASS_TO_IDX, CLASSES, DATA_DIR, SPLIT_CSV,
                     SPLIT_FRACTIONS, SPLIT_SEED)
from .preprocessing import image_to_uint8_array

METADATA_NAMES = ("HAM10000_metadata.csv", "HAM10000_metadata")


# ── Locating the raw download ────────────────────────────────────────────
def find_metadata(data_dir: Path | str = DATA_DIR) -> Path:
    """Locate HAM10000_metadata.csv anywhere under data_dir."""
    data_dir = Path(data_dir)
    for name in METADATA_NAMES:
        hits = sorted(data_dir.rglob(name))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"HAM10000_metadata.csv not found under {data_dir}. "
        "Download the dataset first (see README)."
    )


def find_image_index(data_dir: Path | str = DATA_DIR) -> dict[str, Path]:
    """Map image_id -> path for every HAM10000 .jpg under data_dir.

    The Kaggle archive ships images split across HAM10000_images_part_1/ and
    HAM10000_images_part_2/, and some mirrors nest them one level deeper, so
    we just walk the tree rather than assuming a layout.
    """
    data_dir = Path(data_dir)
    index: dict[str, Path] = {}
    for p in data_dir.rglob("*.jpg"):
        stem = p.stem
        if stem.startswith("ISIC_"):
            index.setdefault(stem, p)
    if not index:
        raise FileNotFoundError(f"No ISIC_*.jpg images found under {data_dir}.")
    return index


def load_metadata(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Read the metadata CSV and attach the integer label column."""
    df = pd.read_csv(find_metadata(data_dir))
    required = {"lesion_id", "image_id", "dx"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {missing}")

    unknown = set(df["dx"].unique()) - set(CLASSES)
    if unknown:
        raise ValueError(f"Unexpected diagnosis codes in metadata: {unknown}")

    df = df.copy()
    df["label"] = df["dx"].map(CLASS_TO_IDX).astype(int)
    return df


# ── Leakage-safe, class-stratified, lesion-level split ───────────────────
def make_splits(df: pd.DataFrame, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Assign every image to train / val / test, grouping by lesion_id.

    Method, per diagnosis class:
      1. collect the distinct lesion_ids of that class
      2. shuffle them with a fixed seed
      3. slice 70% / 10% / 20% into train / val / test
      4. map the assignment back onto every image of those lesions

    Stratifying inside each class keeps the class proportions of the three
    splits close to the full dataset even though the unit being split is the
    lesion, not the image.
    """
    rng = np.random.default_rng(seed)

    # One row per lesion. A lesion always carries a single diagnosis in
    # HAM10000; we assert that rather than trusting it silently.
    per_lesion = df.groupby("lesion_id")["dx"].agg(["nunique", "first"])
    ambiguous = per_lesion[per_lesion["nunique"] > 1]
    if len(ambiguous):
        raise ValueError(f"{len(ambiguous)} lesion_ids carry more than one dx")
    lesion_dx = per_lesion["first"]

    assignment: dict[str, str] = {}
    for cls in CLASSES:
        lesions = lesion_dx[lesion_dx == cls].index.to_numpy()
        lesions = np.sort(lesions)          # deterministic starting order
        rng.shuffle(lesions)

        n = len(lesions)
        n_train = int(round(n * SPLIT_FRACTIONS["train"]))
        n_val = int(round(n * SPLIT_FRACTIONS["val"]))
        # Guarantee val and test are non-empty even for the tiny `df` class.
        n_val = max(n_val, 1) if n >= 3 else n_val
        n_train = min(n_train, n - n_val - 1) if n >= 3 else n_train

        for lid in lesions[:n_train]:
            assignment[lid] = "train"
        for lid in lesions[n_train:n_train + n_val]:
            assignment[lid] = "val"
        for lid in lesions[n_train + n_val:]:
            assignment[lid] = "test"

    out = df.copy()
    out["split"] = out["lesion_id"].map(assignment)
    if out["split"].isna().any():
        raise RuntimeError("Some images were not assigned to a split")
    return out


def verify_no_leakage(df: pd.DataFrame) -> dict:
    """Hard check that no lesion_id spans two splits. Raises if it does."""
    spans = df.groupby("lesion_id")["split"].nunique()
    offenders = spans[spans > 1]
    if len(offenders):
        raise AssertionError(
            f"LEAKAGE: {len(offenders)} lesion_ids appear in more than one "
            f"split, e.g. {list(offenders.index[:5])}"
        )
    return {
        "n_images": int(len(df)),
        "n_lesions": int(df["lesion_id"].nunique()),
        "images_per_split": df["split"].value_counts().to_dict(),
        "lesions_per_split": df.groupby("split")["lesion_id"].nunique().to_dict(),
        "leakage_free": True,
    }


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Images per class per split, plus the full-dataset column."""
    tab = pd.crosstab(df["dx"], df["split"])
    for col in ("train", "val", "test"):
        if col not in tab.columns:
            tab[col] = 0
    tab = tab[["train", "val", "test"]]
    tab["total"] = tab.sum(axis=1)
    return tab.reindex(CLASSES)


def build_or_load_splits(data_dir: Path | str = DATA_DIR,
                         split_csv: Path | str = SPLIT_CSV,
                         force: bool = False) -> pd.DataFrame:
    """Return the split table, reusing the saved CSV when it already exists.

    Reusing the saved CSV is what makes every later experiment comparable:
    the baseline and the improved model are evaluated on the very same test
    images.
    """
    split_csv = Path(split_csv)
    if split_csv.exists() and not force:
        return pd.read_csv(split_csv)

    df = make_splits(load_metadata(data_dir))
    verify_no_leakage(df)
    split_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(split_csv, index=False)
    return df


# ── Image cache ──────────────────────────────────────────────────────────
def build_cache(df: pd.DataFrame,
                data_dir: Path | str = DATA_DIR,
                cache_path: Path | str | None = None,
                size: int = CACHE_SIZE,
                progress: bool = True) -> Path:
    """Decode every image once into a uint8 memmap of shape (N, size, size, 3).

    Decoding 10,015 JPEGs every epoch makes training I/O-bound. Caching them
    as raw uint8 (~2 GB at 256px) turns each epoch into pure compute.
    Row i of the cache corresponds to row i of `df`.
    """
    cache_path = Path(cache_path or (Path(data_dir) / f"ham10000_cache_{size}.npy"))
    meta_path = cache_path.with_suffix(".meta.json")

    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("n") == len(df) and meta.get("size") == size:
            return cache_path

    index = find_image_index(data_dir)
    missing = [i for i in df["image_id"] if i not in index]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images listed in metadata are missing from disk, "
            f"e.g. {missing[:5]}"
        )

    arr = np.lib.format.open_memmap(
        cache_path, mode="w+", dtype=np.uint8, shape=(len(df), size, size, 3)
    )
    iterator = enumerate(df["image_id"].tolist())
    if progress:
        try:
            from tqdm.auto import tqdm
            iterator = tqdm(iterator, total=len(df), desc=f"caching @{size}px")
        except ImportError:
            pass

    for i, image_id in iterator:
        arr[i] = image_to_uint8_array(index[image_id], size)
    arr.flush()
    del arr

    meta_path.write_text(json.dumps({
        "n": int(len(df)), "size": int(size),
        "image_ids": df["image_id"].tolist(),
    }))
    return cache_path


# Inherit from torch's Dataset when torch is installed, and from `object`
# otherwise, so this module stays importable for metadata-only work (EDA,
# the split tests) in an environment without torch. CPython does not allow
# reassigning __bases__ after the fact, so the base is chosen here.
try:
    from torch.utils.data import Dataset as _BaseDataset
except ImportError:                                    # pragma: no cover
    _BaseDataset = object


class HAM10000Dataset(_BaseDataset):
    """torch Dataset backed by the uint8 cache."""

    def __init__(self, df: pd.DataFrame, cache_path, split: str | None = None,
                 train: bool = False, cache_row_ids: list[str] | None = None):
        from PIL import Image
        from .preprocessing import build_transforms

        self._Image = Image
        full = np.load(cache_path, mmap_mode="r")

        # Map image_id -> row in the cache, so a split subset can index it.
        if cache_row_ids is None:
            meta_path = Path(cache_path).with_suffix(".meta.json")
            cache_row_ids = json.loads(meta_path.read_text())["image_ids"]
        row_of = {img: i for i, img in enumerate(cache_row_ids)}

        sub = df if split is None else df[df["split"] == split].reset_index(drop=True)
        self.df = sub
        self.rows = np.array([row_of[i] for i in sub["image_id"]], dtype=np.int64)
        self.labels = sub["label"].to_numpy(dtype=np.int64)
        self.cache = full
        self.transform = build_transforms(train=train)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        img = self._Image.fromarray(np.asarray(self.cache[self.rows[i]]))
        return self.transform(img), int(self.labels[i])


# ── Class imbalance helpers ──────────────────────────────────────────────
def compute_class_weights(df: pd.DataFrame, split: str = "train") -> np.ndarray:
    """Inverse-frequency weights, normalised to mean 1.

    HAM10000 is severely imbalanced (nv has ~6,700 images, df has ~115).
    Without reweighting, a model can reach ~67% accuracy by predicting `nv`
    for everything while never detecting a melanoma.
    """
    sub = df[df["split"] == split]
    counts = np.array([(sub["label"] == i).sum() for i in range(len(CLASSES))],
                      dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(CLASSES) * counts)
    return weights / weights.mean()


def make_weighted_sampler(df: pd.DataFrame, split: str = "train"):
    """WeightedRandomSampler so each epoch sees classes near-uniformly."""
    from torch.utils.data import WeightedRandomSampler

    sub = df[df["split"] == split]
    counts = sub["label"].value_counts().to_dict()
    sample_w = np.array([1.0 / counts[int(l)] for l in sub["label"]], dtype=np.float64)
    return WeightedRandomSampler(
        weights=sample_w.tolist(), num_samples=len(sample_w), replacement=True
    )
