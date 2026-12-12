# Original Flask prototype — SUPERSEDED

> **This folder is kept as a design reference only. It is not the project.**
> The working project is the Streamlit application in the parent folder.
> See [`../README.md`](../README.md).

## What this was

A static UI mockup built before any model existed, to demonstrate the intended
interface. It renders an eight-step "pipeline", a segmentation gallery, model
comparison panels, a reliability diagram and a Grad-CAM-style overlay.

## What it does NOT do

**It does not classify anything.** Its predictions are simulated:

- [`app.py`](app.py) hashes the image bytes with SHA-256 and uses the result to
  seed a NumPy random generator, then draws "probabilities" from a Dirichlet
  distribution. No model is ever loaded.
- The headline "+0.5% improvement" is the hardcoded constant
  `target_gain = 0.0051 + (simple_conf * 0.0004)`, applied to a single image's
  *confidence*. A confidence delta on one image is not an accuracy gain on a
  test set — conflating the two is precisely the error the real project exists
  to correct.

Anyone evaluating this work should run the Streamlit application, which performs
genuine inference with weights fine-tuned on HAM10000 and reports metrics
measured on a held-out, lesion-grouped test set.

## What was carried forward

The visual design. The slate/teal/cobalt palette and the card-per-section layout
in [`static/css/style.css`](static/css/style.css) are reused in the Streamlit
app's theme. The data-series colours are *not* reused — those were replaced with
a palette checked by a colour-vision validator (see `../ml/palette.py`).

The idea behind the fusion method also started here: the entropy-weighted
ensemble in `../ml/ensemble.py` began as this prototype's `exp(1/H)` formula.
That form was replaced because it diverges as `H → 0`, letting one confident
model silently absorb the entire weight.

## Running it (if you want to see the original UI)

```bash
cd prototype
../.venv/bin/python app.py      # http://localhost:5000
```

Nothing it displays is a measurement.
