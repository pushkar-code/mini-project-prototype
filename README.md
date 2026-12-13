# Pre-Trained Models for Classification of Skin Lesion Images

Fine-tuning ImageNet-pretrained convolutional networks on HAM10000 to classify
dermoscopic images into seven diagnostic categories, with a Streamlit
application for demonstration and a research comparison against published
HAM10000 benchmarks.

**BMSCE · CSE · 5th-semester mini-project**

> **This is an educational research prototype, not a medical device.** It has
> not been clinically validated and must not be used for any health decision.
> See [Limitations](#limitations).

---

## Quick start

```bash
# 1. Environment (once)
uv venv --python 3.13 .venv
UV_HTTP_TIMEOUT=600 uv pip install -r requirements.txt

# 2. Run the tests that do not need the dataset
.venv/bin/python tests/test_split.py
.venv/bin/python tests/test_ensemble.py

# 3. Launch the application
.venv/bin/streamlit run app_streamlit.py
```

The app opens at <http://localhost:8501>. Until a trained checkpoint is present
it shows an honest "no model yet" state rather than placeholder numbers.

### Training the model

Training runs on a free Google Colab GPU; nothing large is downloaded to your
laptop.

```bash
.venv/bin/python scripts/package_for_colab.py     # writes ml_package.zip (~33 KB)
```

Then open `notebooks/train_ham10000_colab.ipynb` in Colab, set the runtime to
**T4 GPU**, and run it top to bottom. It will ask you to upload `ml_package.zip`
and your Kaggle token. About 60–90 minutes end to end.

It produces `ham10000_results_bundle.zip` (~50 MB). Back on your laptop:

```bash
unzip -o ~/Downloads/ham10000_results_bundle.zip -d .
.venv/bin/streamlit run app_streamlit.py
```

Launching the app **never** triggers training. The two are completely separate.

---

## Why the numbers in this project are trustworthy

Four design decisions do the work, and each is the answer to a specific way
image-classification results get inflated.

### 1. The split groups by lesion, not by image

HAM10000 contains **10,015 images of only 7,470 distinct lesions**. 1,956 lesions
(26.2%) were photographed more than once, one of them six times, and those repeat
lesions account for **4,501 images — 44.9% of the dataset**. A random image-level
split puts near-duplicate photographs of the *same physical lesion* into both
train and test, so the model scores well by recognising something it has already
memorised.

Measured directly on the real HAM10000 metadata, averaged over 20 random seeds:

```
naive image-level split : 24.0% of images sit in lesions that straddle splits
our lesion-level split  :  0.0%
```

`tests/test_split.py` reproduces this without needing the images — its fixture
carries HAM10000's true per-class counts *and* its true images-per-lesion
distribution, and lands on 7,471 lesions and 24.2% leakage. The notebook
recomputes it live on the real data in Step 4.

### 2. The test set is read exactly once

`ml/train.py` never opens it. Model selection uses validation macro-F1; the
fusion hyperparameter β and the display temperature are tuned on validation.
`ml/evaluate.py` is the only module that touches the test set, and it runs after
every decision is already fixed.

### 3. Selection is on macro-F1, not accuracy

67% of HAM10000 is melanocytic nevi. A model that answers `nv` for every image
scores about **0.67 accuracy** while detecting no melanoma at all. Macro-F1
averages per-class F1, so it refuses to reward that. Balanced accuracy is
reported alongside, and melanoma gets its own block with an explicit
false-negative count.

### 4. "No improvement" is a reachable outcome

The proposed fusion is tuned over a β grid that **includes β = 0**, where the
weights are uniform and the method is *exactly* the simple averaging used by the
published work. If validation picks β = 0, the project reports that entropy
weighting did not help. The dashboard says so in words.

---

## Method

| Stage | Choice | Why |
|---|---|---|
| Split | lesion-level, stratified, 70/10/20, seed 42 | prevents the leakage above |
| Preprocessing | resize 256×256, centre-crop 224 | one code path for train and inference |
| Backbones | EfficientNet-B0, DenseNet-121 | both used by our primary benchmark |
| Transfer | ImageNet; 2 warm-up epochs frozen, then fine-tune | protects pretrained features from the random head's early gradients |
| Imbalance | class-weighted cross-entropy + label smoothing | `nv` is 58× larger than `df` |
| Augmentation | flips, rotation, mild colour jitter | dermoscopy has no canonical orientation; colour *is* diagnostic, so jitter stays mild |
| Selection | best validation macro-F1 | see above |
| Fusion | entropy-weighted vs simple averaging | the research contribution |
| Test-time | 4-way flip augmentation | variance reduction at no training cost |

### The research contribution

Published HAM10000 ensembles fuse their networks with an unweighted mean of the
softmax outputs, giving a confident network and a guessing one equal say. We
weight each network by its predictive Shannon entropy *on that image*:

```
H_norm(p) = −Σ p(c)·log p(c) / log C          ∈ [0, 1]
w_m       = softmax_m( −β · H_norm(p_m) )
p_ens(c)  = Σ_m w_m · p_m(c)
```

The original project README proposed `w ∝ exp(1/H)`. That form was replaced
because it diverges as `H → 0`: a single confident model silently takes the
entire weight and the "ensemble" degenerates into picking one network.
`softmax(−β·H)` is bounded, has one interpretable knob, and recovers simple
averaging exactly at β = 0.

`tests/test_ensemble.py` establishes where this can and cannot help:

| Scenario | β\* selected | Result |
|---|---|---|
| Entropy tracks reliability, similar top-1 | > 0 | clear gain |
| One model sharply peaked (top-1 ≈ 0.95) | any | **no gain** — averaging already carries the vote |
| Two statistically identical models | **0** | correctly reports no improvement |

Whether it helps on HAM10000 is an empirical question, answered on the Research
Comparison page by measurement rather than assumption.

---

## Results

Results are **not** written into this README. They live in
`experiments/results.json`, produced by `ml/evaluate.py`, and the dashboard reads
that file directly. Nothing in the UI is hardcoded, so the two can never
disagree.

| Artefact | Contents |
|---|---|
| `experiments/results.json` | every metric, per model and per ensemble |
| `experiments/comparison.csv` | model comparison table |
| `experiments/benchmarks.json` | published numbers, with per-paper caveats |
| `experiments/splits.csv` | the exact split assignment, auditable |
| `experiments/graphs/*.png` | curves, confusion matrices, comparisons |

### The comparison target

Our benchmark is **Umadevi V. et al. (2025)**, *Applied Sciences* 15(24), 13083 —
HAM10000, seven classes, MobileNet + EfficientNet-B0 + DenseNet-121, reporting
**83%** for a weighted-average ensemble and **84%** for stacking. Target:
**84.50%**, i.e. +0.5 percentage points.

It was chosen over the other supplied papers because it is the only one that is
honestly comparable. Two of the others report 97%+ on HAM10000 but their own
figures contradict it:

- **Gabani et al. (2026)** — confusion matrices show ~500 test images *per class*
  (~3,500 total). HAM10000 holds only **115 dermatofibroma images in total**, so a
  500-image `df` test set cannot be real held-out data. Table 5 also reports
  fine-tuned VGG16 at 95.33% while Table 6 reports 99.28% for the same model.
- **Chowdhury et al. (2026)** — their pipeline figure places RandomOverSampling
  *before* the train/test split, so duplicated minority images land on both
  sides. Images are also resized to **36×36 px**.

Four further papers are recorded in `experiments/benchmarks.json` from a
literature-survey slide deck, not from the full papers: Rajib & Tonu (2025),
Roy, Kundu & Halder (2026), Mamidi et al. (2026) and Selvaraj et al. (2024).
None are used as a comparison target, and for a different reason than Gabani
or Chowdhury above — those two were *read in full* and shown to contradict
themselves; these four were not supplied in full, so their numbers (where
given at all) are recorded as reported, not checked. Rajib & Tonu claim
99.12%, the highest figure encountered anywhere in this project's review,
which is exactly why it cannot be taken at face value absent the paper
itself — see `ml/benchmarks.py` for what is and is not known about each.

Beating 84% under a *stricter* protocol is the defensible position. Being able
to explain why the 97%+ numbers are not a target is worth more in a viva than
matching them.

---

## Project structure

```
app_streamlit.py            application entry point
app_common.py               shared UI: theme, cached loaders, empty states
pages/
  1_Classification.py       upload an image, get a real prediction
  2_Model_Performance.py    metrics dashboard, all read from results.json
  3_Research_Comparison.py  our results vs published benchmarks
ml/
  config.py                 class order, image size, normalisation — one source of truth
  preprocessing.py          the single preprocessing pipeline (train AND inference)
  data.py                   metadata, lesion-grouped split, image cache
  models.py                 backbone builders, freezing, checkpoint I/O
  ensemble.py               simple averaging vs entropy-weighted fusion
  train.py                  training loop — never reads the test set
  evaluate.py               the only module that reads the test set
  inference.py              app-facing predictor
  benchmarks.py             published results as data, with caveats
  palette.py                validated chart colours, shared by figures and app
assets/samples/             real HAM10000 test images for the demo (from the
                            results bundle; not committed)
notebooks/
  train_ham10000_colab.ipynb
scripts/package_for_colab.py
tests/                      split-leakage and fusion-correctness tests
prototype/                  the original Flask prototype — SUPERSEDED, kept as
                            a design reference only. See prototype/README.md.
docs/PROTOTYPE_README.md    the prototype's original README, as written
```

### A note on `ml/preprocessing.py`

Training (in Colab) and inference (in the Streamlit app) import the *same*
module. This is deliberate. If the app reimplemented resizing or normalisation,
the two would drift and uploaded images would be processed differently from
training images — which corrupts every prediction silently, with no error. For
the same reason `ml/inference.py` refuses to load a checkpoint whose stored
preprocessing config disagrees with `ml/config.py`.

---

## Reproducibility

- Fixed seeds (42) for the split, NumPy, Python and PyTorch.
- The split is written to `experiments/splits.csv` and reused, so the baseline
  and the improved model are evaluated on identical test images.
- Every checkpoint stores its training config, class order and normalisation
  statistics.
- `scripts/package_for_colab.py` stamps a git commit and per-file SHA-256 into
  the upload, and the notebook verifies them — so the code running in Colab is
  provably the code on your laptop.

---

## Limitations

- **Skin-tone coverage is narrow.** HAM10000 was collected in Austria and
  Australia and is overwhelmingly light-skinned. Adhikari (2025) reviewed 21
  public skin-image datasets spanning >100,000 images and found only 2,436 with
  any Fitzpatrick annotation — of which **10 were type V and 1 type VI**.
  Accuracy reported here should not be assumed to transfer to darker skin.
- **Single dataset, no external validation.** These numbers describe HAM10000.
- **Rare classes have small support.** `df` and `vasc` have few test images, so
  their per-class scores carry wide uncertainty.
- **A confidence score is not a probability of disease.** It is a softmax over
  seven training categories, and the model has no category for "something I have
  never seen".
- **The benchmark comparison is not a reproduction.** We quote the paper's
  numbers; we did not re-run its code, and the protocols differ.

---

## The original prototype

Everything from the pre-ML prototype now lives in [`prototype/`](prototype/),
isolated so it cannot be mistaken for the deliverable. It is kept as a design
reference: its slate/teal palette and card layout carry over into the Streamlit
app.

It produced **simulated** predictions — a random generator seeded from a hash of
the image bytes, drawing probabilities from a Dirichlet distribution, with a
"+0.5% improvement" that was the hardcoded constant
`target_gain = 0.0051 + (simple_conf * 0.0004)` applied to a single image's
*confidence*. A confidence delta on one image is not an accuracy gain on a test
set, and replacing that conflation with a measured number is the point of this
work.

See [`prototype/README.md`](prototype/README.md) for the full account.
