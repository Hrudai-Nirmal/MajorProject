from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torchvision.ops import nms


def _decode_boxes(box_raw: torch.Tensor, grid_size: int) -> torch.Tensor:
    """
    Convert raw box predictions to normalized xyxy.
    box_raw [..., 0:2] -> local cell offsets (sigmoid)
    box_raw [..., 2:4] -> width/height (exp, clamped)
    """
    tx_ty = torch.sigmoid(box_raw[..., 0:2])
    tw_th = torch.exp(torch.clamp(box_raw[..., 2:4], min=-4.0, max=4.0)) / grid_size

    device = box_raw.device
    s = grid_size
    ys, xs = torch.meshgrid(
        torch.arange(s, device=device),
        torch.arange(s, device=device),
        indexing="ij",
    )
    cell = torch.stack([xs, ys], dim=-1).float()
    cell = cell.unsqueeze(0)

    center = (cell + tx_ty) / s
    w_h = torch.clamp(tw_th, min=1e-4, max=1.0)

    x1y1 = center - 0.5 * w_h
    x2y2 = center + 0.5 * w_h
    boxes = torch.cat([x1y1, x2y2], dim=-1)
    boxes = boxes.clamp(0.0, 1.0)
    return boxes


def decode_predictions(
    outputs: Dict[str, torch.Tensor],
    conf_thresh: float,
    nms_iou: float,
) -> List[Dict[str, torch.Tensor]]:
    obj_logits = outputs["obj_logits"]
    box_raw = outputs["box_raw"]
    class_logits = outputs["class_logits"]

    b, s, _, _ = class_logits.shape
    obj_prob = torch.sigmoid(obj_logits)
    boxes_xyxy = _decode_boxes(box_raw, grid_size=s)

    cls_prob = torch.softmax(class_logits, dim=-1)
    cls_score, cls_idx = torch.max(cls_prob, dim=-1)
    score = obj_prob * cls_score

    results: List[Dict[str, torch.Tensor]] = []
    for i in range(b):
        scores_i = score[i].reshape(-1)
        keep = scores_i >= conf_thresh

        if keep.sum() == 0:
            results.append(
                {
                    "boxes": torch.zeros((0, 4), device=score.device),
                    "scores": torch.zeros((0,), device=score.device),
                    "labels": torch.zeros((0,), dtype=torch.long, device=score.device),
                }
            )
            continue

        boxes_i = boxes_xyxy[i].reshape(-1, 4)[keep]
        scores_i = scores_i[keep]
        labels_i = cls_idx[i].reshape(-1)[keep]

        keep_idx = nms(boxes_i, scores_i, nms_iou)
        results.append(
            {
                "boxes": boxes_i[keep_idx],
                "scores": scores_i[keep_idx],
                "labels": labels_i[keep_idx],
            }
        )

    return results


def _focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if gamma <= 0:
        return bce.mean()

    p = torch.sigmoid(logits)
    pt = p * targets + (1.0 - p) * (1.0 - targets)
    focal = (1.0 - pt).pow(gamma)
    return (focal * bce).mean()


def detection_loss(
    outputs: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    class_weights: Optional[torch.Tensor] = None,
    obj_focal_gamma: float = 0.0,
    cls_focal_gamma: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    obj_t = targets["obj"]
    box_t = targets["box"]
    cls_t = targets["cls"]
    cls_mask = targets["cls_mask"]

    obj_logits = outputs["obj_logits"]
    box_raw = outputs["box_raw"]
    class_logits = outputs["class_logits"]

    obj_loss = _focal_bce_with_logits(obj_logits, obj_t, gamma=obj_focal_gamma)

    pred_xy = torch.sigmoid(box_raw[..., 0:2])
    pred_wh = torch.exp(torch.clamp(box_raw[..., 2:4], min=-4.0, max=4.0)) / obj_t.shape[-1]
    pred_box = torch.cat([pred_xy, pred_wh], dim=-1)

    if cls_mask.any():
        box_loss = F.smooth_l1_loss(pred_box[cls_mask], box_t[cls_mask])

        cls_logits_pos = class_logits[cls_mask]
        cls_targets_pos = cls_t[cls_mask]

        cls_ce = F.cross_entropy(
            cls_logits_pos,
            cls_targets_pos,
            weight=class_weights,
            reduction="none",
        )

        if cls_focal_gamma > 0:
            probs = torch.softmax(cls_logits_pos, dim=-1)
            pt = probs.gather(1, cls_targets_pos.unsqueeze(1)).squeeze(1).clamp(min=1e-8, max=1.0)
            cls_ce = (1.0 - pt).pow(cls_focal_gamma) * cls_ce

        cls_loss = cls_ce.mean()
    else:
        box_loss = torch.zeros((), device=obj_t.device)
        cls_loss = torch.zeros((), device=obj_t.device)

    total = obj_loss + 5.0 * box_loss + cls_loss
    stats = {
        "loss": float(total.item()),
        "obj_loss": float(obj_loss.item()),
        "box_loss": float(box_loss.item()),
        "cls_loss": float(cls_loss.item()),
    }
    return total, stats
