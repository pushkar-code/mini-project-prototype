"""
Published results from the supplied papers, recorded as data.

RULE OBSERVED THROUGHOUT THIS PROJECT
-------------------------------------
Numbers in this file were REPORTED BY OTHER AUTHORS. They were not produced
by our code and were not reproduced by us. Everything we measure ourselves
lives in experiments/results.json. The Streamlit Research Comparison page
labels the two sources differently and never mixes them in one column
without saying so.

`comparable` marks whether a row can be placed beside our result honestly:
same dataset, same seven-class task, and an evaluation protocol whose
weaknesses we can state. `caveats` is never empty for a non-comparable row.
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import BENCHMARKS_JSON

PAPERS: list[dict] = [
    {
        "key": "umadevi2025",
        "citation": "Umadevi V., Shivaram J.M., Guggari S., Okoye K. (2025)",
        "title": "Ensemble Method of Pre-Trained Models for Classification of Skin Lesion Images",
        "venue": "Applied Sciences 15(24), 13083",
        "year": 2025,
        "doi": "10.3390/app152413083",
        "dataset": "HAM10000",
        "n_classes": 7,
        "models": "MobileNet + EfficientNetB0 + DenseNet121",
        "fusion": "Grid-searched weighted average; also stacking with Random Forest",
        "split": "Stratified image-level, 7210 / 1803 / 1002",
        "input_size": "224 x 224",
        "lesion_grouped": False,
        "results": {
            "MobileNet": 0.81,
            "EfficientNetB0": 0.80,
            "DenseNet121": 0.77,
            "Ensemble (hard voting)": 0.82,
            "Ensemble (soft voting)": 0.82,
            "Ensemble (weighted average)": 0.83,
            "Stacking (Random Forest meta-learner)": 0.84,
        },
        "headline_metric": "accuracy",
        "headline_value": 0.84,
        "headline_label": "Stacking (Random Forest meta-learner)",
        "comparable": True,
        "caveats": [
            "Split is image-level and stratified, not grouped by lesion_id, so "
            "images of the same physical lesion can appear in both train and test. "
            "Our lesion-grouped protocol is therefore STRICTER, which makes our "
            "comparison conservative rather than flattering.",
            "Paper states a 60/20/20 split but Table 1 lists 7210/1803/1002, "
            "which is 72/18/10.",
            "Table 9 reports accuracy 0.6892 +/- 0.0201 over five runs, which does "
            "not reconcile with the 0.81-0.84 headline figures.",
        ],
        "why_chosen": (
            "Primary benchmark. Same dataset, same seven-class task, overlapping "
            "backbones (EfficientNetB0, DenseNet121), an ensemble-fusion "
            "contribution directly comparable to ours, and plausible accuracies. "
            "It is also from the Dept. of CSE, B.M.S. College of Engineering, and "
            "this project's title deliberately echoes it: the work here re-examines "
            "that approach under a stricter, lesion-grouped evaluation protocol and "
            "asks whether the fusion step can be improved. The comparison is "
            "therefore the point of the project, not an afterthought."
        ),
    },
    {
        "key": "thwin2024",
        "citation": "Thwin S.M., Park H.-S. (2024)",
        "title": "Skin Lesion Classification Using a Deep Ensemble Model",
        "venue": "Applied Sciences 14(13), 5599",
        "year": 2024,
        "doi": "10.3390/app14135599",
        "dataset": "HAM10000 (3-class subset) and ISIC 2018",
        "n_classes": 3,
        "models": "VGG16 + Inception-V3 + ResNet-50",
        "fusion": "Weighted averaging",
        "split": "75 / 25 image-level",
        "input_size": "224 x 224 (299 for Inception-V3)",
        "lesion_grouped": False,
        "results": {
            "HAM10000 subset, original (unbalanced)": 0.90,
            "HAM10000 subset, oversampled": 0.96,
            "ISIC 2018, original": 0.91,
            "ISIC 2018, oversampled": 0.97,
        },
        "headline_metric": "accuracy",
        "headline_value": 0.90,
        "headline_label": "HAM10000 subset, original (unbalanced)",
        "comparable": False,
        "caveats": [
            "Uses only 3 of the 7 HAM10000 classes (mel, akiec, bcc), so the task "
            "is substantially easier than ours and the accuracies are not "
            "comparable to a 7-class result.",
            "The 96-97% figures are measured AFTER random oversampling. Duplicating "
            "minority images before splitting places identical images in both train "
            "and test.",
        ],
        "why_chosen": "Context only - different number of classes.",
    },
    {
        "key": "gabani2026",
        "citation": "Gabani V., Navamani T.M., Shyamala K., Vaswani Rajpal V.K. (2026)",
        "title": "Multimodal skin lesion classification for early cancer diagnosis using deep learning",
        "venue": "Frontiers in Physiology 17, 1717517",
        "year": 2026,
        "doi": "10.3389/fphys.2026.1717517",
        "dataset": "HAM10000",
        "n_classes": 7,
        "models": "DenseNet201 + InceptionV3 + VGG16",
        "fusion": "Soft voting (probability averaging)",
        "split": "Stated as lesion-wise 70 / 10 / 20",
        "input_size": "75 x 100",
        "lesion_grouped": True,
        "results": {
            "Fine-tuned DenseNet201": 0.9607,
            "Fine-tuned InceptionV3": 0.9454,
            "Fine-tuned VGG16": 0.9533,
            "Ensemble (soft voting)": 0.9814,
        },
        "headline_metric": "accuracy",
        "headline_value": 0.9814,
        "headline_label": "Ensemble (soft voting)",
        "comparable": False,
        "caveats": [
            "Figure 13's confusion matrices show roughly 500 test images PER CLASS "
            "(~3,500 total). HAM10000 contains only 115 dermatofibroma images in "
            "total, so a 500-image df test set cannot consist of real held-out "
            "images - augmented or oversampled copies appear to have reached the "
            "test set.",
            "Table 5 reports fine-tuned VGG16 at 95.33% accuracy while Table 6 "
            "reports 99.28% for the same model. The two tables disagree.",
            "Images are downsized to 75 x 100, which the authors themselves list "
            "as a limitation.",
        ],
        "why_chosen": (
            "Listed for transparency and because its lesion-wise split and "
            "Grad-CAM discussion informed our design, but its headline accuracy "
            "is not a sound comparison target."
        ),
    },
    {
        "key": "chowdhury2026",
        "citation": "Chowdhury S.J., Mashiat L., Sultana S., Shormi F.A., Mim U.M. (2026)",
        "title": "Advanced Convolutional Ensemble Learning for Classification of Skin Lesions",
        "venue": "IEEE QPAIN 2026",
        "year": 2026,
        "doi": None,
        "dataset": "HAM10000",
        "n_classes": 7,
        "models": "VGG16 + VGG19 + MobileNetV2",
        "fusion": "Probability averaging",
        "split": "Oversampled first, then split into train / val / test",
        "input_size": "36 x 36",
        "lesion_grouped": False,
        "results": {
            "VGG16": 0.96, "VGG19": 0.96, "MobileNetV2": 0.94,
            "Ensemble (averaging)": 0.9767,
        },
        "headline_metric": "accuracy",
        "headline_value": 0.9767,
        "headline_label": "Ensemble (averaging)",
        "comparable": False,
        "caveats": [
            "Figure 1 places RandomOverSampling BEFORE the train/test split, so "
            "duplicated minority images appear on both sides of the split. The "
            "confusion matrix confirms this: ~1,350 test images per class, versus "
            "115 real dermatofibroma images in the whole dataset.",
            "Images are resized to 36 x 36 pixels, which discards almost all of the "
            "dermoscopic texture that distinguishes these classes.",
        ],
        "why_chosen": "Not a sound comparison target; recorded for completeness.",
    },
    {
        "key": "adhikari2025",
        "citation": "Adhikari E. (2025)",
        "title": "The Colorblind Algorithm? Racial Bias in AI-Powered Skin Cancer Detection Models",
        "venue": "Preprint (not peer reviewed), DOI 10.22541/au.176523640.07809881/v1",
        "year": 2025,
        "doi": "10.22541/au.176523640.07809881/v1",
        "dataset": "Review of public dermatology datasets",
        "n_classes": None,
        "models": None,
        "fusion": None,
        "split": None,
        "input_size": None,
        "lesion_grouped": None,
        "results": {},
        "headline_metric": None,
        "headline_value": None,
        "headline_label": None,
        "comparable": False,
        "caveats": [
            "A review, not a benchmark - it reports no model of its own."
        ],
        "why_chosen": (
            "Source for our limitations section. Across 21 public skin-image "
            "datasets with >100,000 images, only 2,436 carried any Fitzpatrick "
            "annotation, of which 10 were type V and 1 type VI. HAM10000 is "
            "overwhelmingly light-skinned, so our reported accuracy should not be "
            "assumed to transfer to darker skin."
        ),
    },
]

# The single row our 0.5 percentage-point target is measured against.
PRIMARY_BENCHMARK_KEY = "umadevi2025"
TARGET_IMPROVEMENT_PP = 0.5


def short_citation(paper: dict) -> str:
    """'Umadevi V., Shivaram J.M., ... (2025)' -> 'Umadevi et al. 2025'."""
    authors = paper["citation"].split("(")[0].strip().rstrip(",")
    first = authors.split(",")[0].strip().split()[0]
    suffix = " et al." if "," in authors else ""
    return f"{first}{suffix} {paper['year']}"


def primary_benchmark() -> dict:
    return next(p for p in PAPERS if p["key"] == PRIMARY_BENCHMARK_KEY)


def target_accuracy() -> float:
    """Accuracy we must reach to claim +0.5 percentage points."""
    return primary_benchmark()["headline_value"] + TARGET_IMPROVEMENT_PP / 100.0


def write_benchmarks(path: Path | str = BENCHMARKS_JSON) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "source": "published literature - NOT produced by this project",
        "primary_benchmark_key": PRIMARY_BENCHMARK_KEY,
        "target_improvement_pp": TARGET_IMPROVEMENT_PP,
        "target_accuracy": target_accuracy(),
        "papers": PAPERS,
    }, indent=2))
    return path


if __name__ == "__main__":
    p = write_benchmarks()
    b = primary_benchmark()
    print(f"wrote {p}")
    print(f"primary benchmark : {b['citation']} - {b['headline_label']} = "
          f"{b['headline_value']:.4f}")
    print(f"our target        : {target_accuracy():.4f} "
          f"(+{TARGET_IMPROVEMENT_PP} pp)")
    print(f"comparable papers : "
          f"{[p_['key'] for p_ in PAPERS if p_['comparable']]}")
