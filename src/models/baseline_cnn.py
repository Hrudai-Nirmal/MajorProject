from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import CNNBackbone


class BaselineCNNDetector(nn.Module):
    def __init__(self, num_classes: int, grid_size: int = 16, backbone_channels: int = 256):
        super().__init__()
        self.grid_size = grid_size
        self.num_classes = num_classes

        self.backbone = CNNBackbone(out_channels=backbone_channels)

        self.head = nn.Sequential(
            nn.Conv2d(backbone_channels, backbone_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(backbone_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(backbone_channels, 1 + 4 + num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.backbone(x)
        feat = F.adaptive_avg_pool2d(feat, (self.grid_size, self.grid_size))
        pred = self.head(feat)
        pred = pred.permute(0, 2, 3, 1).contiguous()

        out = {
            "obj_logits": pred[..., 0],
            "box_raw": pred[..., 1:5],
            "class_logits": pred[..., 5:],
        }
        return out
