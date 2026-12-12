"""
Transfer-learning backbones for 7-class skin-lesion classification.

All three architectures are ImageNet-pretrained and reshaped to 7 outputs.
We never train from scratch: HAM10000 has ~7,000 training images, which is
far too few to learn useful low-level visual features from nothing, and the
papers we compare against all use transfer learning too.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

from .config import NUM_CLASSES, SUPPORTED_ARCHS


def build_model(arch: str = "efficientnet_b0",
                num_classes: int = NUM_CLASSES,
                pretrained: bool = True,
                dropout: float = 0.3) -> nn.Module:
    """Return an ImageNet-pretrained backbone with a fresh 7-way head."""
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"arch must be one of {SUPPORTED_ARCHS}, got {arch!r}")

    if arch == "efficientnet_b0":
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_features, num_classes)
        )

    elif arch == "resnet50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = tvm.resnet50(weights=weights)
        model.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes)
        )

    else:  # densenet121
        weights = tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.densenet121(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.classifier.in_features, num_classes)
        )

    model.arch = arch
    return model


def classifier_parameters(model: nn.Module, arch: str):
    """The freshly initialised head — trained at a higher learning rate."""
    head = model.fc if arch == "resnet50" else model.classifier
    return list(head.parameters())


def backbone_parameters(model: nn.Module, arch: str):
    """Everything except the head — fine-tuned at a lower learning rate."""
    head_ids = {id(p) for p in classifier_parameters(model, arch)}
    return [p for p in model.parameters() if id(p) not in head_ids]


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    """Freeze / unfreeze the backbone.

    We warm up for a couple of epochs with the backbone frozen so the random
    head stops producing huge gradients, then unfreeze. Fine-tuning from
    epoch 0 lets those initial gradients wreck the pretrained features.
    """
    for p in backbone_parameters(model, arch):
        p.requires_grad = trainable


def param_groups(model: nn.Module, arch: str, lr_head: float, lr_backbone: float):
    """Discriminative learning rates: small for pretrained, large for head."""
    return [
        {"params": backbone_parameters(model, arch), "lr": lr_backbone},
        {"params": classifier_parameters(model, arch), "lr": lr_head},
    ]


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def pick_device(prefer: str | None = None) -> torch.device:
    """CUDA (Colab) > MPS (Apple Silicon) > CPU."""
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(model: nn.Module, path, arch: str, metrics: dict,
                    config_snapshot: dict) -> None:
    """Save weights together with everything needed to reproduce inference."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": arch,
        "state_dict": model.state_dict(),
        "num_classes": NUM_CLASSES,
        "metrics": metrics,
        "config": config_snapshot,
    }, path)


def load_checkpoint(path, device=None, strict: bool = True):
    """Rebuild the model from a checkpoint. Returns (model, checkpoint_dict)."""
    device = device or pick_device()
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], ckpt.get("num_classes", NUM_CLASSES),
                        pretrained=False)
    model.load_state_dict(ckpt["state_dict"], strict=strict)
    model.to(device).eval()
    return model, ckpt
