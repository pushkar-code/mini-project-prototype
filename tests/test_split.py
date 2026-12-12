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

# The true images-per-lesion distribution, read off the real HAM10000
# metadata: 7,470 lesions for 10,015 images. 5,514 lesions were photographed
# once, 1,423 twice, 490 three times, and a handful up to six.
# These proportions decide how badly a naive split leaks, so the synthetic
# fixture reproduces them rather than guessing.
LESION_MULTIPLICITY = {1: 5514, 2: 1423, 3: 490, 4: 34, 5: 5, 6: 4}


def synthetic_metadata(seed: int = 0) -> pd.DataFrame:
    """Metadata with HAM10000's real class counts AND its real lesion
    multiplicity, so leakage measurements here match the real dataset."""
    rng = np.random.default_rng(seed)

    # Build the pool of lesion sizes and shuffle it.
    sizes = np.array([k for k, n in LESION_MULTIPLICITY.items() for _ in range(n)])
    rng.shuffle(sizes)

    rows, lesion_n, cursor = [], 0, 0
    for cls, n_images in REAL_COUNTS.items():
        produced = 0
        while produced < n_images:
            k = min(int(sizes[cursor % len(sizes)]), n_images - produced)
            cursor += 1
            lid = f"HAM_{lesion_n:07d}"
            lesion_n += 1
            for _ in range(k):
                rows.append({"lesion_id": lid,
                             "image_id": f"ISIC_{len(rows):07d}",
                             "dx": cls})
            produced += k
    return pd.DataFrame(rows)


def test_no_lesion_spans_two_splits():
    df = make_splits(synthetic_metadata())
    report = verify_no_leakage(df)          # raises on leakage
    assert report["leakage_free"]
    # The fixture should also land close to HAM10000's real shape.
    assert report["n_images"] == 10015
    assert 7200 < report["n_lesions"] < 7700, report["n_lesions"]
    print(f"  lesions={report['n_lesions']} (real HAM10000: 7470)  "
          f"images={report['n_images']} (real: 10015)")


def test_naive_image_split_would_leak():
    """Demonstrates the problem the lesion split exists to solve.

    Measured on the real HAM10000 metadata, a naive image-level split places
    about 24% of images in lesions that straddle two splits. This fixture
    reproduces that figure; the live measurement is in the Colab notebook.
    """
    df = synthetic_metadata()
    pcts = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        d = df.copy()
        d["split"] = rng.choice(["train", "val", "test"], size=len(d),
                                p=[0.7, 0.1, 0.2])
        spans = d.groupby("lesion_id")["split"].nunique()
        leaked = d[d["lesion_id"].isin(spans[spans > 1].index)]
        pcts.append(100 * len(leaked) / len(d))

    mean_pct = float(np.mean(pcts))
    assert mean_pct > 15, "expected a naive image-level split to leak heavily"
    print(f"  naive image-level split leaks {mean_pct:.1f}% of images "
          f"(10 seeds, range {min(pcts):.1f}–{max(pcts):.1f}%)")
    print(f"  our lesion-level split leaks 0.0%")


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
