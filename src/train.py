import argparse
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from src.data import (
    KITTIDataset,
    build_image_sampling_weights,
    build_kitti_splits,
    collect_class_frequencies,
)
from src.models import BaselineCNNDetector, HybridCNNTransformerDetector
from src.utils import detection_loss, evaluate_map50


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    images = torch.stack([x[0] for x in batch], dim=0)
    keys = [k for k in batch[0][1].keys() if k != "image_id"]
    targets: Dict[str, torch.Tensor] = {k: torch.stack([x[1][k] for x in batch], dim=0) for k in keys}
    targets["image_id"] = [x[1]["image_id"] for x in batch]
    return images, targets


def build_model(cfg):
    name = cfg["model"]["name"]
    common = {
        "num_classes": cfg["model"]["num_classes"],
        "grid_size": cfg["model"]["grid_size"],
        "backbone_channels": cfg["model"].get("backbone_channels", 256),
    }
    if name == "baseline_cnn":
        return BaselineCNNDetector(**common)
    if name == "hybrid_cnn_transformer":
        return HybridCNNTransformerDetector(
            **common,
            transformer_heads=cfg["model"].get("transformer_heads", 8),
            transformer_layers=cfg["model"].get("transformer_layers", 2),
            transformer_dropout=cfg["model"].get("transformer_dropout", 0.1),
            transformer_ffn_ratio=cfg["model"].get("transformer_ffn_ratio", 4),
            refinement_sigma=cfg["model"].get("refinement_sigma", 0.12),
        )
    raise ValueError(f"Unknown model name: {name}")


def _auto_class_weights(class_counts):
    max_count = max(max(class_counts), 1)
    raw = [max_count / max(c, 1) for c in class_counts]
    mean_val = sum(raw) / len(raw)
    return [x / mean_val for x in raw]


def _build_cosine_warmup_scheduler(optimizer, total_epochs: int, warmup_epochs: int):
    warmup_epochs = max(0, min(warmup_epochs, max(total_epochs - 1, 0)))

    def lr_lambda(epoch: int) -> float:
        if total_epochs <= 1:
            return 1.0
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs - 1))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))

    device_name = cfg["train"].get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ids, val_ids = build_kitti_splits(
        root=cfg["data"]["root"],
        train_split=cfg["data"].get("train_split", 0.8),
        seed=cfg.get("seed", 42),
    )
    max_train_samples = cfg["data"].get("max_train_samples")
    max_val_samples = cfg["data"].get("max_val_samples")
    if max_train_samples is not None:
        train_ids = train_ids[: int(max_train_samples)]
    if max_val_samples is not None:
        val_ids = val_ids[: int(max_val_samples)]

    class_counts = collect_class_frequencies(cfg["data"]["root"], train_ids, cfg["classes"])
    print(f"[data] train class-image-counts={dict(zip(cfg['classes'], class_counts))}")

    train_ds = KITTIDataset(
        root=cfg["data"]["root"],
        image_ids=train_ids,
        classes=cfg["classes"],
        img_size=cfg["data"].get("img_size", 512),
        grid_size=cfg["model"].get("grid_size", 16),
        augment=True,
    )
    val_ds = KITTIDataset(
        root=cfg["data"]["root"],
        image_ids=val_ids,
        classes=cfg["classes"],
        img_size=cfg["data"].get("img_size", 512),
        grid_size=cfg["model"].get("grid_size", 16),
        augment=False,
    )

    batch_size = cfg["data"].get("batch_size", 4)
    num_workers = cfg["data"].get("num_workers", 2)

    use_weighted_sampler = cfg["data"].get("use_weighted_sampler", False)
    sampler = None
    shuffle = True
    if use_weighted_sampler:
        boost = float(cfg["data"].get("sampler_boost", 1.0))
        sample_weights = build_image_sampling_weights(
            root=cfg["data"]["root"],
            image_ids=train_ids,
            classes=cfg["classes"],
            boost=boost,
        )
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False
        print(f"[data] weighted sampler enabled (boost={boost})")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    model = build_model(cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["optim"].get("lr", 3e-4),
        weight_decay=cfg["optim"].get("weight_decay", 1e-4),
    )
    scheduler = None
    scheduler_name = cfg["train"].get("lr_scheduler")
    epochs = cfg["train"].get("epochs", 30)
    if scheduler_name == "cosine_warmup":
        warmup_epochs = int(cfg["train"].get("warmup_epochs", 1))
        scheduler = _build_cosine_warmup_scheduler(optimizer, epochs, warmup_epochs)
        print(f"[optim] scheduler=cosine_warmup warmup_epochs={warmup_epochs}")

    loss_cfg = cfg.get("loss", {})
    class_weights = None
    if loss_cfg.get("class_weights", None) == "auto":
        auto = _auto_class_weights(class_counts)
        class_weights = torch.tensor(auto, dtype=torch.float32, device=device)
        print(f"[loss] auto class weights={auto}")

    obj_focal_gamma = float(loss_cfg.get("obj_focal_gamma", 0.0))
    cls_focal_gamma = float(loss_cfg.get("cls_focal_gamma", 0.0))

    best_map = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for images, targets in pbar:
            images = images.to(device)
            targets = {k: v.to(device) if torch.is_tensor(v) else v for k, v in targets.items()}

            outputs = model(images)
            loss, stats = detection_loss(
                outputs,
                targets,
                class_weights=class_weights,
                obj_focal_gamma=obj_focal_gamma,
                cls_focal_gamma=cls_focal_gamma,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running += stats["loss"]
            pbar.set_postfix(loss=f"{stats['loss']:.4f}")

        train_loss = running / max(len(train_loader), 1)

        metrics = evaluate_map50(
            model,
            val_loader,
            device=device,
            conf_thresh=cfg["infer"].get("conf_thresh", 0.3),
            nms_iou=cfg["infer"].get("nms_iou", 0.5),
            num_classes=cfg["model"]["num_classes"],
        )

        epoch_log = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mAP50": metrics["mAP50"],
            "val_AP_per_class": metrics["AP_per_class"],
        }
        history.append(epoch_log)

        print(
            f"[Epoch {epoch}] train_loss={train_loss:.4f} val_mAP50={metrics['mAP50']:.4f} "
            f"AP={metrics['AP_per_class']}"
        )

        if metrics["mAP50"] > best_map:
            best_map = metrics["mAP50"]
            ckpt = {
                "model_state": model.state_dict(),
                "config": cfg,
                "epoch": epoch,
                "best_map50": best_map,
            }
            torch.save(ckpt, output_dir / "best.pt")

        if scheduler is not None:
            scheduler.step()

    with (output_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Training complete. Best val mAP50={best_map:.4f}. Saved to {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
