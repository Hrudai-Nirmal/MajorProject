import torch
import torch.nn as nn
import torchvision.models as models


class CNNBackbone(nn.Module):
    """ResNet18 backbone with a lightweight channel adapter."""

    def __init__(self, out_channels: int = 256):
        super().__init__()
        try:
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except Exception:
            base = models.resnet18(weights=None)
        self.stem = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
        )
        self.adapter = nn.Sequential(
            nn.Conv2d(512, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.adapter(x)
        return x
