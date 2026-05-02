"""
ViT-based vision encoder for VL-JEPA.
Supports context encoding (masked input) and full-image encoding.
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 768):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.grid_size = img_size // patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) → (B, N, D)
        x = self.proj(x)                                # (B, D, H/P, W/P)
        B, D, h, w = x.shape
        return x.flatten(2).transpose(1, 2)             # (B, N, D)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj_drop(self.proj(x))


class ViTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0, attn_drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class VisionTransformer(nn.Module):
    """ViT backbone shared between context and target encoders."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        use_cls_token: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_cls_token = use_cls_token

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if use_cls_token else None
        n_pos = num_patches + (1 if use_cls_token else 0)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_pos, embed_dim))

        self.blocks = nn.ModuleList([
            ViTBlock(embed_dim, num_heads, mlp_ratio, drop_rate, attn_drop_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, keep_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x:        (B, C, H, W)
            keep_ids: (B, N_keep) patch indices to keep; None = keep all
        Returns:
            (B, N_out, D) — includes CLS token when use_cls_token=True
        """
        B = x.shape[0]
        x = self.patch_embed(x)   # (B, N, D)

        if keep_ids is not None:
            x = torch.gather(x, 1, keep_ids.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

        # Positional embeddings (patch positions only; CLS added separately)
        offset = 1 if self.use_cls_token else 0
        x = x + self.pos_embed[:, offset: x.shape[1] + offset]

        if self.cls_token is not None:
            cls = self.cls_token.expand(B, -1, -1) + self.pos_embed[:, :1]
            x = torch.cat([cls, x], dim=1)

        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class ContextVisionEncoder(nn.Module):
    """Wraps VisionTransformer with a projection head."""

    def __init__(self, vit: VisionTransformer, proj_dim: int = 256):
        super().__init__()
        self.vit = vit
        self.proj = nn.Sequential(
            nn.Linear(vit.embed_dim, vit.embed_dim),
            nn.GELU(),
            nn.Linear(vit.embed_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor, keep_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.proj(self.vit(x, keep_ids))

    @torch.no_grad()
    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        """Global image embedding via CLS token or mean pool."""
        feats = self.vit(x)
        vec = feats[:, 0] if self.vit.use_cls_token else feats.mean(1)
        return self.proj(vec)
