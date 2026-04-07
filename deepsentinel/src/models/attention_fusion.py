import torch
import torch.nn as nn


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(channels // reduction, channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        scale = x.mean(dim=(2, 3))
        scale = self.fc1(scale)
        scale = self.relu(scale)
        scale = self.fc2(scale)
        scale = self.sigmoid(scale).view(b, c, 1, 1)
        return x * scale


class CrossAttentionFusion(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8) -> None:
        super().__init__()
        self.rgb_proj = nn.Conv2d(d_model, d_model, kernel_size=1, bias=False)
        self.freq_proj = nn.Conv2d(d_model, d_model, kernel_size=1, bias=False)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
        self.fusion_conv = nn.Conv2d(d_model * 2, d_model, kernel_size=1, bias=False)
        self.se = SqueezeExcitation(d_model)

    def _apply_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        output, _ = self.attn(query, key, value)
        return output

    def forward(self, rgb_feat: torch.Tensor, freq_feat: torch.Tensor) -> torch.Tensor:
        rgb_proj = self.rgb_proj(rgb_feat)
        freq_proj = self.freq_proj(freq_feat)
        b, c, h, w = rgb_proj.size()
        seq_len = h * w
        rgb_flat = rgb_proj.view(b, c, seq_len).permute(0, 2, 1)
        freq_flat = freq_proj.view(b, c, seq_len).permute(0, 2, 1)
        rgb_attended = self._apply_attention(rgb_flat, freq_flat, freq_flat)
        freq_attended = self._apply_attention(freq_flat, rgb_flat, rgb_flat)
        rgb_attended = rgb_attended.permute(0, 2, 1).view(b, c, h, w)
        freq_attended = freq_attended.permute(0, 2, 1).view(b, c, h, w)
        fused = torch.cat([rgb_attended, freq_attended], dim=1)
        fused = self.fusion_conv(fused)
        fused = self.se(fused)
        return fused
