import argparse

import torch
import yaml
from torch.utils.data import DataLoader

from src.data import KITTIDataset, build_kitti_splits
from src.models import BaselineCNNDetector, HybridCNNTransformerDetector
from src.train import collate_fn
from src.utils import evaluate_map50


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
            refinement_sigma=cfg["model"].get("refinement_sigma", 0.12),
        )
    raise ValueError(f"Unknown model name: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device_name = cfg["train"].get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    _, val_ids = build_kitti_splits(
        root=cfg["data"]["root"],
        train_split=cfg["data"].get("train_split", 0.8),
        seed=cfg.get("seed", 42),
    )
    max_val_samples = cfg["data"].get("max_val_samples")
    if max_val_samples is not None:
        val_ids = val_ids[: int(max_val_samples)]

    val_ds = KITTIDataset(
        root=cfg["data"]["root"],
        image_ids=val_ids,
        classes=cfg["classes"],
        img_size=cfg["data"].get("img_size", 512),
        grid_size=cfg["model"].get("grid_size", 16),
        augment=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"].get("batch_size", 4),
        shuffle=False,
        num_workers=cfg["data"].get("num_workers", 2),
        collate_fn=collate_fn,
        pin_memory=True,
    )

    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    metrics = evaluate_map50(
        model,
        val_loader,
        device=device,
        conf_thresh=cfg["infer"].get("conf_thresh", 0.3),
        nms_iou=cfg["infer"].get("nms_iou", 0.5),
        num_classes=cfg["model"]["num_classes"],
    )

    print("Evaluation complete")
    print(f"mAP@0.5: {metrics['mAP50']:.4f}")
    for i, ap in enumerate(metrics["AP_per_class"]):
        print(f"Class {cfg['classes'][i]} AP@0.5: {ap:.4f}")


if __name__ == "__main__":
    main()
