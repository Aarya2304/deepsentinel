import timm
import torch
import torch.nn as nn

from src.models.attention_fusion import CrossAttentionFusion
from src.models.frequency_branch import FrequencyBranch


class DualBranchDetector(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.rgb_branch = timm.create_model(
            "efficientnet_b4",
            pretrained=pretrained,
            features_only=True,
            out_indices=(4,),
        )
        self.freq_branch = FrequencyBranch()
        rgb_channels = self.rgb_branch.feature_info.channels()[0]
        self.rgb_project = nn.Conv2d(rgb_channels, 256, kernel_size=1, bias=False)
        self.freq_project = nn.Conv2d(128, 256, kernel_size=1, bias=False)
        self.fusion = CrossAttentionFusion(d_model=256, n_heads=8)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)

    def forward(self, x_rgb: torch.Tensor, x_freq: torch.Tensor) -> torch.Tensor:
        rgb_feats = self.rgb_branch(x_rgb)[0]
        freq_feats = self.freq_branch(x_freq)
        rgb_proj = self.rgb_project(rgb_feats)
        freq_proj = self.freq_project(freq_feats)
        fused = self.fusion(rgb_proj, freq_proj)
        pooled = self.global_pool(fused)
        flattened = torch.flatten(pooled, 1)
        return self.dropout(flattened)
