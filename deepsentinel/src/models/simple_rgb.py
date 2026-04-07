import timm
import torch
import torch.nn as nn


class SimpleRGBDetector(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained,
            num_classes=0,
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)

    def forward(self, x_rgb: torch.Tensor, x_freq: torch.Tensor = None) -> torch.Tensor:
        feats = self.backbone(x_rgb)
        pooled = self.global_pool(feats)
        flattened = torch.flatten(pooled, 1)
        return self.dropout(flattened)
