"""
VL-JEPA Predictor: cross-modal transformer that predicts target patch
representations from context vision tokens + language tokens.
"""
import torch
import torch.nn as nn


class SelfAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(drop)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = x + self.proj((attn @ v).transpose(1, 2).reshape(B, N, D))
        x = x + self.ff(self.norm2(x))
        return x


class CrossAttnBlock(nn.Module):
    """Queries attend to a context sequence (vision context + language tokens)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.attn_drop = nn.Dropout(drop)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_ff = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, Nq, D = queries.shape
        Nc = context.shape[1]
        q = self.q_proj(self.norm_q(queries)).reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm_kv(context)).reshape(B, Nc, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = self.out_proj((attn @ v).transpose(1, 2).reshape(B, Nq, D))
        queries = queries + out
        queries = queries + self.ff(self.norm_ff(queries))
        return queries


class VLPredictor(nn.Module):
    """
    Predicts target encoder representations at masked patch positions.

    Context = projected context vision patches + projected language tokens.
    Queries  = learnable mask tokens conditioned on target patch positions.
    """

    def __init__(
        self,
        vision_proj_dim: int = 256,
        lang_embed_dim: int = 512,
        pred_dim: int = 768,
        out_dim: int = 256,
        num_patches: int = 196,
        depth: int = 6,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
    ):
        super().__init__()
        self.vision_in = nn.Linear(vision_proj_dim, pred_dim)
        self.lang_in = nn.Linear(lang_embed_dim, pred_dim)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, pred_dim))

        self.self_attn = nn.ModuleList([
            SelfAttnBlock(pred_dim, num_heads, mlp_ratio, drop_rate) for _ in range(depth)
        ])
        self.cross_attn = nn.ModuleList([
            CrossAttnBlock(pred_dim, num_heads, mlp_ratio, drop_rate) for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(pred_dim)
        self.head = nn.Linear(pred_dim, out_dim)

        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        context_vision: torch.Tensor,   # (B, N_ctx, vision_proj_dim)
        language_feats: torch.Tensor,   # (B, T, lang_embed_dim)
        target_ids: torch.Tensor,       # (B, N_tgt) patch indices
    ) -> torch.Tensor:
        """Returns predicted representations (B, N_tgt, out_dim)."""
        B, N_tgt = target_ids.shape

        ctx_v = self.vision_in(context_vision)   # (B, N_ctx, pred_dim)
        ctx_l = self.lang_in(language_feats)      # (B, T,     pred_dim)
        context = torch.cat([ctx_v, ctx_l], dim=1)

        # Mask queries: mask_token + positional encoding at target positions
        target_pos = torch.gather(
            self.pos_embed.expand(B, -1, -1), dim=1,
            index=target_ids.unsqueeze(-1).expand(-1, -1, self.pos_embed.shape[-1])
        )
        queries = self.mask_token.expand(B, N_tgt, -1) + target_pos  # (B, N_tgt, pred_dim)

        for sa, ca in zip(self.self_attn, self.cross_attn):
            queries = sa(queries)
            queries = ca(queries, context)

        return self.head(self.norm(queries))   # (B, N_tgt, out_dim)
