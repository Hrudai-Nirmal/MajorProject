from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import CNNBackbone


class HybridCNNTransformerDetector(nn.Module):
    def __init__(
        self,
        num_classes: int,
        grid_size: int = 16,
        backbone_channels: int = 256,
        transformer_heads: int = 8,
        transformer_layers: int = 2,
        transformer_dropout: float = 0.1,
        transformer_ffn_ratio: int = 4,
        refinement_sigma: float = 0.12,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_classes = num_classes
        self.refinement_sigma = refinement_sigma

        self.backbone = CNNBackbone(out_channels=backbone_channels)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=backbone_channels,
            nhead=transformer_heads,
            dim_feedforward=backbone_channels * transformer_ffn_ratio,
            dropout=transformer_dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid_size * grid_size, backbone_channels))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.head = nn.Sequential(
            nn.Conv2d(backbone_channels, backbone_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(backbone_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(backbone_channels, 1 + 4 + num_classes, kernel_size=1),
        )

        self.refine_mlp = nn.Sequential(
            nn.Linear(backbone_channels, backbone_channels),
            nn.ReLU(inplace=True),
            nn.Linear(backbone_channels, 1 + 4 + num_classes),
        )

    def _uncertainty_gate(self, conf: torch.Tensor) -> torch.Tensor:
        # Highest around confidence ~0.5, lower for very certain predictions.
        return torch.exp(-((conf - 0.5) ** 2) / (2.0 * self.refinement_sigma**2))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat = self.backbone(x)
        feat = F.adaptive_avg_pool2d(feat, (self.grid_size, self.grid_size))

        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed[:, : h * w, :]
        tokens = self.encoder(tokens)
        feat_ctx = tokens.transpose(1, 2).reshape(b, c, h, w)

        pred = self.head(feat_ctx).permute(0, 2, 3, 1).contiguous()
        obj_logits = pred[..., 0]
        box_raw = pred[..., 1:5]
        class_logits = pred[..., 5:]

        conf = torch.sigmoid(obj_logits)
        gate = self._uncertainty_gate(conf).unsqueeze(-1)

        refine_delta = self.refine_mlp(tokens).reshape(b, h, w, -1)
        delta_obj = refine_delta[..., 0]
        delta_box = refine_delta[..., 1:5]
        delta_cls = refine_delta[..., 5:]

        obj_logits_ref = obj_logits + gate.squeeze(-1) * delta_obj
        box_raw_ref = box_raw + gate * delta_box
        class_logits_ref = class_logits + gate * delta_cls

        return {
            "obj_logits": obj_logits_ref,
            "box_raw": box_raw_ref,
            "class_logits": class_logits_ref,
            "obj_logits_base": obj_logits,
            "box_raw_base": box_raw,
            "class_logits_base": class_logits,
            "refine_gate": gate.squeeze(-1),
        }
