"""
Tests for the leakage-safe lesion-level split.

These run WITHOUT the real dataset: they build synthetic metadata that
reproduces HAM10000's structure (true per-class counts, several images per
lesion) so the splitting logic can be verified before the 3.6 GB download.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.config import CLASSES, SPLIT_FRACTIONS
from ml.data import (class_distribution, make_splits, verify_no_leakage)

# Real HAM10000 per-class image counts (Tschandl et al. 2018).
REAL_COUNTS = {"akiec": 327, "bcc": 514, "bkl": 1099, "df": 115,
               "mel": 1113, "nv": 6705, "vasc": 142}


def synthetic_metadata(seed: int = 0) -> pd.DataFrame:
    """Metadata with the real class counts and realistic lesion multiplicity."""
    rng = np.random.default_rng(seed)
    rows, lesion_n = [], 0
    for cls, n_images in REAL_COUNTS.items():
        produced = 0
        while produced < n_images:
            # ~75% of lesions have 1 image, the rest have 2-6 (as in HAM10000)
            k = 1 if rng.random() < 0.75 else int(rng.integers(2, 7))
            k = min(k, n_images - produced)
            lid = f"HAM_{lesion_n:07d}"
            lesion_n += 1
            for j in range(k):
                rows.append({"lesion_id": lid,
                             "image_id": f"ISIC_{len(rows):07d}",
                             "dx": cls})
            produced += k
    return pd.DataFrame(rows)


def test_no_lesion_spans_two_splits():
    df = make_splits(synthetic_metadata())
    report = verify_no_leakage(df)          # raises on leakage
    assert report["leakage_free"]
    print(f"  lesions={report['n_lesions']}  images={report['n_images']}")


def test_naive_image_split_would_leak():
    """Demonstrates the problem the lesion split exists to solve."""
    df = synthetic_metadata()
    rng = np.random.default_rng(0)
    df = df.copy()
    df["split"] = rng.choice(["train", "val", "test"], size=len(df),
                             p=[0.7, 0.1, 0.2])
    spans = df.groupby("lesion_id")["split"].nunique()
    n_leaked = int((spans > 1).sum())
    assert n_leaked > 0, "expected a naive image-level split to leak"
    leaked_imgs = int(df[df["lesion_id"].isin(spans[spans > 1].index)].shape[0])
    print(f"  naive split leaks {n_leaked} lesions "
          f"({leaked_imgs} images, {100*leaked_imgs/len(df):.1f}% of data)")


def test_split_proportions_are_close_to_target():
    df = make_splits(synthetic_metadata())
    frac = df["split"].value_counts(normalize=True)
    for name, target in SPLIT_FRACTIONS.items():
        assert abs(frac[name] - target) < 0.04, f"{name}={frac[name]:.3f}"
    print("  image fractions:",
          {k: round(float(frac[k]), 3) for k in ("train", "val", "test")})


def test_every_class_present_in_every_split():
    tab = class_distribution(make_splits(synthetic_metadata()))
    assert (tab[["train", "val", "test"]] > 0).all().all(), f"\n{tab}"
    print("  smallest class (df) per split:", tab.loc["df"].to_dict())


def test_split_is_deterministic():
    a = make_splits(synthetic_metadata(), seed=42)
    b = make_splits(synthetic_metadata(), seed=42)
    assert a["split"].equals(b["split"])
    c = make_splits(synthetic_metadata(), seed=7)
    assert not a["split"].equals(c["split"]), "different seeds gave same split"
    print("  same seed -> identical split; different seed -> different split")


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
