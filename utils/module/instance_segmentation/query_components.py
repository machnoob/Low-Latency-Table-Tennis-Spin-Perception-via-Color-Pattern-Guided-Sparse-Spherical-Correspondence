"""Reusable CNN encoder and query-decoder building blocks for dot detectors."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int) -> int:
    """Use up to eight GroupNorm groups while always dividing channels."""
    return next(group for group in range(min(8, channels), 0, -1) if channels % group == 0)


class ConvNormAct(nn.Module):
    """Two local convolutions with GroupNorm and GELU."""

    def __init__(self, channels_in: int, channels_out: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels_out), channels_out),
            nn.GELU(),
            nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(channels_out), channels_out),
            nn.GELU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.block(values)


class PixelEncoder(nn.Module):
    """Small high-resolution encoder for 60x60 pattern-dot ROIs."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        half_dim = hidden_dim // 2
        self.stem = ConvNormAct(3, half_dim)
        self.down = ConvNormAct(half_dim, hidden_dim, stride=2)
        self.middle = ConvNormAct(hidden_dim, hidden_dim)
        self.fuse = ConvNormAct(hidden_dim + half_dim, hidden_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        high = self.stem(images)
        low = self.middle(self.down(high))
        low = F.interpolate(low, size=high.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([high, low], dim=1))


class QueryDecoderLayer(nn.Module):
    """Self-attention, image cross-attention, and feed-forward query update."""

    def __init__(self, hidden_dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4), nn.GELU(), nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm_self = nn.LayerNorm(hidden_dim)
        self.norm_cross = nn.LayerNorm(hidden_dim)
        self.norm_ffn = nn.LayerNorm(hidden_dim)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        values, _ = self.self_attention(queries, queries, queries, need_weights=False)
        queries = self.norm_self(queries + values)
        values, _ = self.cross_attention(queries, memory, memory, need_weights=False)
        queries = self.norm_cross(queries + values)
        return self.norm_ffn(queries + self.feed_forward(queries))


__all__ = ["PixelEncoder", "QueryDecoderLayer"]
