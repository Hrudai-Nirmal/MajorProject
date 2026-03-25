from typing import Dict, List

import numpy as np
import torch

from .losses import decode_predictions


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union


def _targets_to_gt(target: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    obj = target["obj"].cpu().numpy()
    box = target["box"].cpu().numpy()
    cls = target["cls"].cpu().numpy()

    s = obj.shape[0]
    gts = []
    labels = []
    for y in range(s):
        for x in range(s):
            if obj[y, x] <= 0:
                continue
            cx_cell, cy_cell, w, h = box[y, x]
            cx = (x + cx_cell) / s
            cy = (y + cy_cell) / s
            x1 = np.clip(cx - 0.5 * w, 0.0, 1.0)
            y1 = np.clip(cy - 0.5 * h, 0.0, 1.0)
            x2 = np.clip(cx + 0.5 * w, 0.0, 1.0)
            y2 = np.clip(cy + 0.5 * h, 0.0, 1.0)
            gts.append([x1, y1, x2, y2])
            labels.append(int(cls[y, x]))

    if not gts:
        return {"boxes": np.zeros((0, 4)), "labels": np.zeros((0,), dtype=np.int64)}
    return {"boxes": np.array(gts), "labels": np.array(labels, dtype=np.int64)}


def _ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 11):
        p = precisions[recalls >= t]
        ap += np.max(p) if p.size else 0.0
    return ap / 11.0


def evaluate_map50(model, dataloader, device, conf_thresh=0.3, nms_iou=0.5, num_classes=3):
    model.eval()

    cls_scores: List[List[float]] = [[] for _ in range(num_classes)]
    cls_matches: List[List[int]] = [[] for _ in range(num_classes)]
    cls_gt_count = [0 for _ in range(num_classes)]

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = {k: v.to(device) if torch.is_tensor(v) else v for k, v in targets.items()}

            outputs = model(images)
            preds = decode_predictions(outputs, conf_thresh=conf_thresh, nms_iou=nms_iou)

            batch_size = images.shape[0]
            for i in range(batch_size):
                gt = _targets_to_gt({k: targets[k][i] for k in ["obj", "box", "cls"]})
                gt_boxes = gt["boxes"]
                gt_labels = gt["labels"]
                used = np.zeros(len(gt_boxes), dtype=bool)

                for cls_id in range(num_classes):
                    cls_gt_count[cls_id] += int(np.sum(gt_labels == cls_id))

                p_boxes = preds[i]["boxes"].detach().cpu().numpy()
                p_scores = preds[i]["scores"].detach().cpu().numpy()
                p_labels = preds[i]["labels"].detach().cpu().numpy()

                order = np.argsort(-p_scores)
                p_boxes = p_boxes[order]
                p_scores = p_scores[order]
                p_labels = p_labels[order]

                for box, score, label in zip(p_boxes, p_scores, p_labels):
                    cls_scores[label].append(float(score))

                    candidate = np.where(gt_labels == label)[0]
                    best_iou = 0.0
                    best_j = -1
                    for j in candidate:
                        if used[j]:
                            continue
                        iou = _iou_xyxy(box, gt_boxes[j])
                        if iou > best_iou:
                            best_iou = iou
                            best_j = j

                    if best_iou >= 0.5 and best_j >= 0:
                        used[best_j] = True
                        cls_matches[label].append(1)
                    else:
                        cls_matches[label].append(0)

    ap_per_class = []
    for c in range(num_classes):
        scores = np.array(cls_scores[c])
        matches = np.array(cls_matches[c])
        gt_count = cls_gt_count[c]

        if gt_count == 0 or scores.size == 0:
            ap_per_class.append(0.0)
            continue

        order = np.argsort(-scores)
        matches = matches[order]

        tp = np.cumsum(matches)
        fp = np.cumsum(1 - matches)

        recalls = tp / max(gt_count, 1)
        precisions = tp / np.maximum(tp + fp, 1e-8)
        ap_per_class.append(_ap_from_pr(recalls, precisions))

    mAP50 = float(np.mean(ap_per_class)) if ap_per_class else 0.0
    return {
        "mAP50": mAP50,
        "AP_per_class": ap_per_class,
        "GT_per_class": cls_gt_count,
    }
