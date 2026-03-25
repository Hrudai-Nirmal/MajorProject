import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

from src.models import BaselineCNNDetector, HybridCNNTransformerDetector
from src.utils.losses import decode_predictions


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


def draw_and_save(image_np, preds, class_names, out_path):
    h, w = image_np.shape[:2]
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(image_np)
    ax.axis("off")

    boxes = preds["boxes"].cpu().numpy()
    scores = preds["scores"].cpu().numpy()
    labels = preds["labels"].cpu().numpy()

    for box, score, label in zip(boxes, scores, labels):
        x1, y1, x2, y2 = box
        x1 *= w
        x2 *= w
        y1 *= h
        y2 *= h

        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, linewidth=2)
        ax.add_patch(rect)
        ax.text(
            x1,
            max(0, y1 - 4),
            f"{class_names[int(label)]}: {score:.2f}",
            fontsize=9,
            bbox={"facecolor": "yellow", "alpha": 0.6, "pad": 1},
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device_name = cfg["train"].get("device", "cuda")
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    img = Image.open(args.image).convert("RGB")
    orig = np.asarray(img)

    resized = img.resize((cfg["data"].get("img_size", 512), cfg["data"].get("img_size", 512)))
    x = torch.from_numpy(np.asarray(resized, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    x = x.to(device)

    with torch.no_grad():
        outputs = model(x)
        preds = decode_predictions(
            outputs,
            conf_thresh=cfg["infer"].get("conf_thresh", 0.3),
            nms_iou=cfg["infer"].get("nms_iou", 0.5),
        )[0]

    draw_and_save(orig, preds, cfg["classes"], Path(args.out))
    print(f"Saved visualization to {args.out}")


if __name__ == "__main__":
    main()
