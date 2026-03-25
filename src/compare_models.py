import argparse

import torch
import yaml
from torch.utils.data import DataLoader

from src.data import KITTIDataset, build_kitti_splits
from src.evaluate import build_model
from src.train import collate_fn
from src.utils import evaluate_map50


def run_eval(config_path, checkpoint_path):
    with open(config_path, "r", encoding="utf-8") as f:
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
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    metrics = evaluate_map50(
        model,
        val_loader,
        device=device,
        conf_thresh=cfg["infer"].get("conf_thresh", 0.3),
        nms_iou=cfg["infer"].get("nms_iou", 0.5),
        num_classes=cfg["model"]["num_classes"],
    )
    return cfg, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-config", required=True)
    parser.add_argument("--baseline-checkpoint", required=True)
    parser.add_argument("--hybrid-config", required=True)
    parser.add_argument("--hybrid-checkpoint", required=True)
    args = parser.parse_args()

    b_cfg, b_metrics = run_eval(args.baseline_config, args.baseline_checkpoint)
    h_cfg, h_metrics = run_eval(args.hybrid_config, args.hybrid_checkpoint)

    print("Baseline:")
    print(f"  model={b_cfg['model']['name']} mAP@0.5={b_metrics['mAP50']:.4f}")
    for i, ap in enumerate(b_metrics["AP_per_class"]):
        print(f"  {b_cfg['classes'][i]} AP@0.5={ap:.4f}")

    print("Hybrid:")
    print(f"  model={h_cfg['model']['name']} mAP@0.5={h_metrics['mAP50']:.4f}")
    for i, ap in enumerate(h_metrics["AP_per_class"]):
        print(f"  {h_cfg['classes'][i]} AP@0.5={ap:.4f}")

    delta = h_metrics["mAP50"] - b_metrics["mAP50"]
    print(f"Delta (Hybrid - Baseline) mAP@0.5 = {delta:+.4f}")


if __name__ == "__main__":
    main()
