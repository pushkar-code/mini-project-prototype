"""
Inference for the Streamlit application.

Design rules this module exists to enforce:

1. Preprocessing is imported from ml.preprocessing, never reimplemented, so
   an uploaded image goes through exactly the pipeline used in training.
2. Fusion settings (beta, temperature) are READ FROM experiments/results.json,
   the file written by ml/evaluate.py. Nothing here is hardcoded, so the app
   can never drift from the measured configuration.
3. Loading is lazy and the result is cacheable: the Streamlit layer wraps
   `load_predictor` in @st.cache_resource so weights load once per session.
4. If no checkpoint exists yet, `LesionPredictor.available` is False and the
   app shows an honest "model not trained yet" state instead of inventing
   predictions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import (CLASS_NAMES, CLASS_SHORT, CLASSES, MALIGNANT, MODELS_DIR,
                     NUM_CLASSES, PRECANCEROUS, RESULTS_JSON)
from .ensemble import apply_temperature, fuse, shannon_entropy
from .preprocessing import preprocess_for_inference


@dataclass
class FusionSettings:
    """Fusion configuration as measured by ml/evaluate.py."""
    method: str = "mean"
    beta: float = 0.0
    temperature: float = 1.0
    source: str = "defaults (no results.json found)"

    @classmethod
    def from_results(cls, results_path=RESULTS_JSON) -> "FusionSettings":
        p = Path(results_path)
        if not p.exists():
            return cls()
        try:
            res = json.loads(p.read_text())
        except json.JSONDecodeError:
            return cls(source=f"{p.name} is unreadable; using defaults")

        ew = res.get("ensembles", {}).get("entropy_weighted")
        if not ew:
            return cls(source=f"{p.name} has no ensemble; using simple averaging")

        # Only prefer entropy weighting if it actually beat averaging on the
        # test set. If it did not, the app uses the simpler method, and the
        # Research Comparison page reports that plainly.
        avg_acc = res.get("ensembles", {}).get("simple_average", {}).get("accuracy", 0.0)
        if ew.get("accuracy", 0.0) >= avg_acc and ew.get("beta", 0.0) > 0:
            return cls(method="entropy", beta=float(ew["beta"]),
                       temperature=float(ew.get("temperature_for_display", 1.0)),
                       source=f"{p.name} (entropy-weighted, β={ew['beta']:.3f})")
        return cls(method="mean", temperature=float(ew.get("temperature_for_display", 1.0)),
                   source=f"{p.name} (simple averaging — entropy weighting did not improve test accuracy)")


@dataclass
class LesionPredictor:
    models_dir: Path = field(default_factory=lambda: Path(MODELS_DIR))
    results_path: Path = field(default_factory=lambda: Path(RESULTS_JSON))
    device: str | None = None
    _models: list = field(default_factory=list, repr=False)
    _tags: list[str] = field(default_factory=list)
    fusion: FusionSettings = field(default_factory=FusionSettings)
    load_error: str | None = None

    # ── Loading ──────────────────────────────────────────────────────────
    def load(self) -> "LesionPredictor":
        self.fusion = FusionSettings.from_results(self.results_path)
        ckpts = sorted(Path(self.models_dir).glob("*.pt"))
        if not ckpts:
            self.load_error = (
                f"No model checkpoint found in {self.models_dir}. "
                "Train a model first (see README) or copy the trained "
                "checkpoints from Colab into models/."
            )
            return self

        try:
            from .models import load_checkpoint, pick_device
            dev = pick_device(self.device)
            for c in ckpts:
                model, ckpt = load_checkpoint(c, device=dev)
                self._models.append((model, dev))
                self._tags.append(c.stem)
                self._verify_checkpoint_config(ckpt, c.name)
        except Exception as exc:                       # pragma: no cover
            self.load_error = f"Failed to load checkpoints: {type(exc).__name__}: {exc}"
        return self

    def _verify_checkpoint_config(self, ckpt: dict, name: str) -> None:
        """Refuse to serve a checkpoint trained with different preprocessing."""
        from .config import IMG_SIZE, NORM_MEAN, NORM_STD
        cfg = ckpt.get("config", {})
        if not cfg:
            return
        problems = []
        if cfg.get("img_size") not in (None, IMG_SIZE):
            problems.append(f"img_size {cfg['img_size']} != {IMG_SIZE}")
        if cfg.get("classes") not in (None, CLASSES):
            problems.append("class order differs from ml/config.py")
        if tuple(cfg.get("norm_mean", NORM_MEAN)) != tuple(NORM_MEAN) or \
           tuple(cfg.get("norm_std", NORM_STD)) != tuple(NORM_STD):
            problems.append("normalisation statistics differ")
        if problems:
            raise ValueError(
                f"{name} was trained with different preprocessing "
                f"({'; '.join(problems)}). Serving it would silently corrupt "
                "predictions — retrain or restore the matching ml/config.py."
            )

    @property
    def available(self) -> bool:
        return bool(self._models) and self.load_error is None

    @property
    def model_tags(self) -> list[str]:
        return list(self._tags)

    # ── Prediction ───────────────────────────────────────────────────────
    def predict(self, image) -> dict:
        """Classify one image. Returns per-class probabilities and diagnostics."""
        if not self.available:
            raise RuntimeError(self.load_error or "Predictor is not loaded")

        import torch

        tensor, canonical = preprocess_for_inference(image)

        per_model, per_model_probs = {}, []
        with torch.no_grad():
            for (model, dev), tag in zip(self._models, self._tags):
                x = tensor.to(dev)
                logits = model(x)
                p = torch.softmax(logits.float(), dim=1)
                # Flip test-time augmentation, matching ml/evaluate.py so the
                # app's numbers correspond to the reported test metrics.
                for dims in ((3,), (2,), (2, 3)):
                    p = p + torch.softmax(model(torch.flip(x, dims=dims)).float(), dim=1)
                probs = (p / 4.0).cpu().numpy()[0]
                per_model_probs.append(probs)
                per_model[tag] = {
                    "probabilities": {c: float(probs[i]) for i, c in enumerate(CLASSES)},
                    "top_class": CLASSES[int(probs.argmax())],
                    "confidence": float(probs.max()),
                    "entropy": float(shannon_entropy(probs)),
                }

        stack = np.stack(per_model_probs)[:, None, :]           # (M, 1, C)
        if len(per_model_probs) == 1:
            fused = per_model_probs[0]
            weights = {self._tags[0]: 1.0}
        else:
            fused = fuse(stack, method=self.fusion.method, beta=self.fusion.beta)[0]
            if self.fusion.method == "entropy":
                from .ensemble import entropy_weights
                w = entropy_weights(stack, self.fusion.beta)[:, 0]
            else:
                w = np.full(len(self._tags), 1.0 / len(self._tags))
            weights = {t: float(wi) for t, wi in zip(self._tags, w)}

        display = apply_temperature(fused, self.fusion.temperature)
        order = np.argsort(display)[::-1]
        top = CLASSES[int(order[0])]

        return {
            "predicted_class": top,
            "predicted_name": CLASS_NAMES[top],
            "predicted_short": CLASS_SHORT[top],
            "confidence": float(display[int(order[0])]),
            "probabilities": {c: float(display[i]) for i, c in enumerate(CLASSES)},
            "ranked": [{"class": CLASSES[int(i)],
                        "name": CLASS_SHORT[CLASSES[int(i)]],
                        "probability": float(display[int(i)])} for i in order],
            "raw_fused_probabilities": {c: float(fused[i]) for i, c in enumerate(CLASSES)},
            "entropy": float(shannon_entropy(display)),
            "per_model": per_model,
            "fusion": {"method": self.fusion.method, "beta": self.fusion.beta,
                       "temperature": self.fusion.temperature,
                       "weights": weights, "source": self.fusion.source},
            "category": ("malignant" if top in MALIGNANT
                         else "pre-cancerous" if top in PRECANCEROUS else "benign"),
            "canonical_image": canonical,
            "n_models": len(self._tags),
        }


def load_predictor(models_dir=MODELS_DIR, results_path=RESULTS_JSON,
                   device=None) -> LesionPredictor:
    """Entry point used by the Streamlit app (wrapped in @st.cache_resource)."""
    return LesionPredictor(Path(models_dir), Path(results_path), device).load()


def load_results(results_path=RESULTS_JSON) -> dict | None:
    """Read experiments/results.json, or None if evaluation has not run."""
    p = Path(results_path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
