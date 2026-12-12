"""
Image preprocessing — the single source of truth for both training and
inference.

WHY THIS FILE MATTERS
---------------------
A model only produces meaningful probabilities when the image it sees at
inference time has been through exactly the same pipeline as the images it
was trained on. Keeping the transforms in one module (imported by both
ml/train.py and ml/inference.py, and therefore by the Streamlit app) makes
a train/inference mismatch structurally impossible.

PIPELINE
--------
Cache step (offline, once):
    any image  ->  RGB  ->  resize to 256x256  ->  stored as uint8

Training:
    256x256 cache -> RandomResizedCrop(224) -> flips -> rotation
                  -> colour jitter -> tensor -> ImageNet normalise

Validation / test / live inference:
    256x256       -> CenterCrop(224) -> tensor -> ImageNet normalise

The resize to 256x256 does not preserve the original 4:3 aspect ratio of
HAM10000 (600x450). That is deliberate: it keeps the entire lesion in frame
(dermoscopic lesions are roughly centred and can be wide), it is what most
published HAM10000 pipelines do, and — most importantly — it is applied
identically everywhere, so there is no distribution shift between training
and deployment.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .config import CACHE_SIZE, IMG_SIZE, NORM_MEAN, NORM_STD


# ── Stage 1: any image -> canonical cached array ─────────────────────────
def load_and_resize(path_or_image, size: int = CACHE_SIZE) -> Image.Image:
    """Open an image (or accept a PIL image) and return RGB at size x size.

    This is the ONLY place the raw-image -> canonical-image step is defined.
    Used by the dataset cache builder and by live inference on uploads.
    """
    if isinstance(path_or_image, Image.Image):
        img = path_or_image
    else:
        img = Image.open(path_or_image)

    # `exif_transpose` honours the orientation tag that phone cameras write;
    # without it an uploaded photo can arrive rotated 90 degrees.
    try:
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    img = img.convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return img


def image_to_uint8_array(path_or_image, size: int = CACHE_SIZE) -> np.ndarray:
    """Canonical image as HxWx3 uint8 — the format stored in the cache."""
    return np.asarray(load_and_resize(path_or_image, size), dtype=np.uint8)


# ── Stage 2: cached array -> model input tensor ──────────────────────────
def build_transforms(train: bool):
    """torchvision transform pipeline operating on a PIL image of CACHE_SIZE.

    Imported lazily so that modules which only need `load_and_resize`
    (for example a lightweight EDA script) do not have to import torch.
    """
    from torchvision import transforms

    normalize = transforms.Normalize(mean=NORM_MEAN, std=NORM_STD)

    if train:
        return transforms.Compose([
            # Scale 0.75-1.0 keeps the lesion in frame while still varying
            # framing; a more aggressive crop can cut the lesion out entirely
            # and teach the network from background skin only.
            transforms.RandomResizedCrop(
                IMG_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.11),
                antialias=True,
            ),
            # Dermoscopic images have no canonical orientation, so both flips
            # and free rotation are label-preserving.
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            # Mild jitter only: colour IS diagnostic information for lesions
            # (pigment, erythema), so heavy jitter destroys real signal.
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            transforms.ToTensor(),
            normalize,
        ])

    return transforms.Compose([
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        normalize,
    ])


def preprocess_for_inference(path_or_image):
    """Raw upload -> 1x3x224x224 float tensor ready for the model.

    Returns (tensor, display_image) where display_image is the 256x256 RGB
    PIL image, so the UI can show the user exactly what the model was given.
    """
    import torch  # local import keeps this module importable without torch

    canonical = load_and_resize(path_or_image, CACHE_SIZE)
    tensor = build_transforms(train=False)(canonical).unsqueeze(0)
    assert tensor.shape == (1, 3, IMG_SIZE, IMG_SIZE), f"bad shape {tensor.shape}"
    return tensor, canonical


def denormalize(tensor):
    """Undo ImageNet normalisation — used for Grad-CAM style overlays."""
    import torch
    mean = torch.tensor(NORM_MEAN).view(-1, 1, 1)
    std = torch.tensor(NORM_STD).view(-1, 1, 1)
    return (tensor.detach().cpu() * std + mean).clamp(0, 1)
