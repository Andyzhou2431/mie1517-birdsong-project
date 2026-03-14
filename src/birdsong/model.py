from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .settings import ModelConfig


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(
            torch.arange(half, device=timesteps.device, dtype=torch.float32)
            * (-math.log(10000.0) / max(half - 1, 1))
        )
        angles = timesteps.float().unsqueeze(1) * freq.unsqueeze(0)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, emb_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = _group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = _group_norm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_channels)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(emb)).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ConditionalUNet(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        vocab_size = cfg.label_vocab_size or cfg.num_classes
        self.null_label_idx = vocab_size - 1 if vocab_size > cfg.num_classes else None
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(cfg.time_embedding_dim),
            nn.Linear(cfg.time_embedding_dim, cfg.time_embedding_dim * 2),
            nn.SiLU(),
            nn.Linear(cfg.time_embedding_dim * 2, cfg.time_embedding_dim),
        )
        self.label_embed = nn.Embedding(vocab_size, cfg.label_embedding_dim)
        self.cond_plane = nn.Linear(cfg.label_embedding_dim, cfg.cond_plane_channels)
        self.label_to_time = nn.Sequential(
            nn.Linear(cfg.label_embedding_dim, cfg.time_embedding_dim),
            nn.SiLU(),
            nn.Linear(cfg.time_embedding_dim, cfg.time_embedding_dim),
        )

        in_channels = cfg.in_channels + (cfg.cond_plane_channels if cfg.use_conditioning else 0)
        self.stem = nn.Conv2d(in_channels, cfg.base_channels, kernel_size=3, padding=1)

        c1 = cfg.base_channels
        c2 = cfg.base_channels * 2
        c3 = cfg.base_channels * 4

        self.down1 = ResBlock(c1, c1, cfg.time_embedding_dim, cfg.dropout)
        self.downsample1 = Downsample(c1)
        self.down2 = ResBlock(c1, c2, cfg.time_embedding_dim, cfg.dropout)
        self.downsample2 = Downsample(c2)
        self.mid1 = ResBlock(c2, c3, cfg.time_embedding_dim, cfg.dropout)
        self.mid2 = ResBlock(c3, c3, cfg.time_embedding_dim, cfg.dropout)
        self.upsample2 = Upsample(c3)
        self.up2 = ResBlock(c3 + c2, c2, cfg.time_embedding_dim, cfg.dropout)
        self.upsample1 = Upsample(c2)
        self.up1 = ResBlock(c2 + c1, c1, cfg.time_embedding_dim, cfg.dropout)
        self.out_norm = _group_norm(c1)
        self.out_conv = nn.Conv2d(c1, cfg.in_channels, kernel_size=3, padding=1)

    def _conditioning_plane(self, labels: torch.Tensor, spatial_size: tuple[int, int]) -> torch.Tensor:
        plane = self.cond_plane(self.label_embed(labels))
        return plane.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, spatial_size[0], spatial_size[1])

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        label_embedding = None
        if self.cfg.use_conditioning:
            if labels is None:
                raise ValueError("labels are required when conditioning is enabled")
            label_embedding = self.label_embed(labels)
            cond = self.cond_plane(label_embedding).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x.shape[-2], x.shape[-1])
            x = torch.cat([x, cond], dim=1)
        emb = self.time_embed(timesteps)
        if label_embedding is not None:
            emb = emb + self.label_to_time(label_embedding)

        x0 = self.stem(x)
        x1 = self.down1(x0, emb)
        x2 = self.down2(self.downsample1(x1), emb)
        x3 = self.mid2(self.mid1(self.downsample2(x2), emb), emb)
        u2 = self.upsample2(x3)
        u2 = self.up2(torch.cat([u2, x2], dim=1), emb)
        u1 = self.upsample1(u2)
        u1 = self.up1(torch.cat([u1, x1], dim=1), emb)
        return self.out_conv(F.silu(self.out_norm(u1)))
