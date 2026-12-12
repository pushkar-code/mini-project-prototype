"""
Training a single backbone on HAM10000.

PROTOCOL
--------
* train split: gradient updates
* val split  : early-stopping / model selection / later, fusion tuning
* test split : NEVER touched here. See ml/evaluate.py.

Model selection uses validation MACRO-F1, not accuracy. 67% of HAM10000 is
`nv`, so a model that predicts `nv` for every image already scores ~0.67
accuracy while missing every melanoma. Macro-F1 averages the per-class F1
scores and so refuses to reward that.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import (CACHE_SIZE, CLASSES, DATA_DIR, DEFAULT_TRAIN, EXPERIMENTS_DIR,
                     IMG_SIZE, MODELS_DIR, NORM_MEAN, NORM_STD, NUM_CLASSES, PROJECT_ROOT,
                     SEED, SPLIT_CSV, ensure_dirs)
from .data import (HAM10000Dataset, build_cache, build_or_load_splits,
                   class_distribution, compute_class_weights, verify_no_leakage)
from .models import (build_model, count_parameters, param_groups, pick_device,
                     save_checkpoint, set_backbone_trainable)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def macro_f1(pred: np.ndarray, labels: np.ndarray, n: int = NUM_CLASSES) -> float:
    f1s = []
    for c in range(n):
        tp = float(((pred == c) & (labels == c)).sum())
        fp = float(((pred == c) & (labels != c)).sum())
        fn = float(((pred != c) & (labels == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(f1s))


@torch.no_grad()
def predict_probabilities(model, loader, device) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (probabilities, labels, mean_loss) for a whole loader."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    probs_all, labels_all, loss_sum, n = [], [], 0.0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels_d = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += float(criterion(logits, labels_d).detach()) * images.size(0)
        n += images.size(0)
        probs_all.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        labels_all.append(labels.numpy())
    return (np.concatenate(probs_all), np.concatenate(labels_all),
            loss_sum / max(n, 1))


def train_one_model(arch: str = "efficientnet_b0",
                    data_dir=DATA_DIR,
                    split_csv=SPLIT_CSV,
                    out_dir=MODELS_DIR,
                    experiments_dir=EXPERIMENTS_DIR,
                    tag: str | None = None,
                    device: str | None = None,
                    **overrides) -> dict:
    """Fine-tune one backbone. Returns a summary dict and writes artefacts."""
    ensure_dirs()
    cfg = {**DEFAULT_TRAIN, **overrides}
    tag = tag or arch
    seed_everything(cfg.get("seed", SEED))

    dev = pick_device(device)
    out_dir, experiments_dir = Path(out_dir), Path(experiments_dir)

    # ── Data ─────────────────────────────────────────────────────────────
    df = build_or_load_splits(data_dir, split_csv)
    leak = verify_no_leakage(df)
    print(f"[data] {leak['n_images']} images / {leak['n_lesions']} lesions, "
          f"leakage-free={leak['leakage_free']}")
    print(class_distribution(df).to_string())

    cache_path = build_cache(df, data_dir)
    train_ds = HAM10000Dataset(df, cache_path, split="train", train=True)
    val_ds = HAM10000Dataset(df, cache_path, split="val", train=False)

    pin = dev.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=pin,
                              drop_last=True, persistent_workers=cfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"] * 2, shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=pin,
                            persistent_workers=cfg["num_workers"] > 0)
    print(f"[data] train={len(train_ds)}  val={len(val_ds)}  device={dev}")

    # ── Model, loss, optimiser ───────────────────────────────────────────
    model = build_model(arch, pretrained=True).to(dev)
    class_w = torch.tensor(compute_class_weights(df), dtype=torch.float32, device=dev)
    print(f"[loss] class weights: "
          f"{ {c: round(float(w), 2) for c, w in zip(CLASSES, class_w)} }")

    criterion = nn.CrossEntropyLoss(weight=class_w,
                                    label_smoothing=cfg["label_smoothing"])
    optimizer = torch.optim.AdamW(
        param_groups(model, arch, cfg["lr_head"], cfg["lr_backbone"]),
        weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg["epochs"] - cfg["warmup_epochs"], 1))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Warm up with a frozen backbone so the randomly-initialised head's large
    # early gradients do not damage the pretrained features.
    set_backbone_trainable(model, arch, False)
    print(f"[model] {arch}  params={count_parameters(model)}")

    history = {k: [] for k in ("epoch", "train_loss", "train_acc",
                               "val_loss", "val_acc", "val_macro_f1", "lr", "secs")}
    best = {"val_macro_f1": -1.0, "epoch": -1}
    ckpt_path = out_dir / f"{tag}.pt"
    t_start = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        if epoch == cfg["warmup_epochs"] + 1:
            set_backbone_trainable(model, arch, True)
            print(f"[epoch {epoch}] backbone unfrozen "
                  f"({count_parameters(model)['trainable']:,} trainable params)")

        model.train()
        t0, run_loss, correct, seen = time.time(), 0.0, 0, 0
        for images, labels in train_loader:
            images = images.to(dev, non_blocking=True)
            labels = labels.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            run_loss += float(loss.detach()) * images.size(0)
            correct += int((logits.detach().argmax(1) == labels).sum())
            seen += images.size(0)

        if epoch > cfg["warmup_epochs"]:
            scheduler.step()

        val_probs, val_labels, val_loss = predict_probabilities(model, val_loader, dev)
        val_pred = val_probs.argmax(1)
        val_acc = float((val_pred == val_labels).mean())
        val_f1 = macro_f1(val_pred, val_labels)
        secs = time.time() - t0

        history["epoch"].append(epoch)
        history["train_loss"].append(run_loss / max(seen, 1))
        history["train_acc"].append(correct / max(seen, 1))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["secs"].append(secs)

        marker = ""
        if val_f1 > best["val_macro_f1"]:
            best = {"val_macro_f1": val_f1, "val_acc": val_acc,
                    "val_loss": val_loss, "epoch": epoch}
            save_checkpoint(model, ckpt_path, arch, metrics=best,
                            config_snapshot={
                                "img_size": IMG_SIZE, "cache_size": CACHE_SIZE,
                                "norm_mean": NORM_MEAN, "norm_std": NORM_STD,
                                "classes": CLASSES, "train_config": cfg,
                                "split_seed": int(df.attrs.get("seed", SEED)),
                            })
            np.savez_compressed(experiments_dir / f"val_probs_{tag}.npz",
                                probs=val_probs, labels=val_labels,
                                image_ids=np.array(
                                    df[df["split"] == "val"]["image_id"].tolist()))
            marker = "  <- best"

        print(f"[epoch {epoch:>2}/{cfg['epochs']}] "
              f"train loss {history['train_loss'][-1]:.4f} acc {history['train_acc'][-1]:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} macroF1 {val_f1:.4f} | "
              f"{secs:.0f}s{marker}")

    summary = {
        "tag": tag, "arch": arch, "device": str(dev),
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["val_macro_f1"],
        "best_val_accuracy": best.get("val_acc"),
        "epochs_run": cfg["epochs"],
        "total_minutes": round((time.time() - t_start) / 60, 2),
        "config": cfg,
        # Relative to the project root: see the identical comment on
        # ml.evaluate._relative — a path baked in as absolute at training
        # time (e.g. Colab's /content/project/...) would not resolve once
        # the checkpoint is used from a different machine.
        "checkpoint": Path(ckpt_path).resolve().relative_to(PROJECT_ROOT).as_posix(),
        "history": history,
        "n_train_images": len(train_ds), "n_val_images": len(val_ds),
    }
    (experiments_dir / f"history_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[done] {tag}: best val macro-F1 {best['val_macro_f1']:.4f} "
          f"(epoch {best['epoch']}) in {summary['total_minutes']} min")
    print(f"[done] checkpoint -> {ckpt_path}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Train one backbone on HAM10000")
    p.add_argument("--arch", default="efficientnet_b0")
    p.add_argument("--tag", default=None)
    p.add_argument("--epochs", type=int, default=DEFAULT_TRAIN["epochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_TRAIN["batch_size"])
    p.add_argument("--lr-head", type=float, default=DEFAULT_TRAIN["lr_head"])
    p.add_argument("--lr-backbone", type=float, default=DEFAULT_TRAIN["lr_backbone"])
    p.add_argument("--warmup-epochs", type=int, default=DEFAULT_TRAIN["warmup_epochs"])
    p.add_argument("--num-workers", type=int, default=DEFAULT_TRAIN["num_workers"])
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--device", default=None)
    a = p.parse_args()
    train_one_model(arch=a.arch, tag=a.tag, data_dir=a.data_dir, device=a.device,
                    epochs=a.epochs, batch_size=a.batch_size, lr_head=a.lr_head,
                    lr_backbone=a.lr_backbone, warmup_epochs=a.warmup_epochs,
                    num_workers=a.num_workers)


if __name__ == "__main__":
    main()
