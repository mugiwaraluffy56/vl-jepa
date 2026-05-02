"""
VL-JEPA: Vision-Language Joint Embedding Predictive Architecture.

Self-supervised pre-training objective:
  1. Sample an image-text pair.
  2. Block-mask 15–75% of image patches (target patches).
  3. Context encoder processes the remaining (unmasked) patches.
  4. Language encoder processes the caption tokens.
  5. Predictor uses context vision features + language features to predict
     the target encoder's representations at masked positions.
  6. Loss: smooth-L1 between L2-normalized predictions and stop-grad targets.
  7. Target encoder weights are updated via EMA of the context encoder.
"""
import copy
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_encoder import VisionTransformer, ContextVisionEncoder
from language_encoder import LanguageTransformer
from predictor import VLPredictor


class VLJEPA(nn.Module):
    def __init__(
        self,
        # Vision
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        vision_embed_dim: int = 768,
        vision_depth: int = 12,
        vision_num_heads: int = 12,
        vision_mlp_ratio: float = 4.0,
        vision_drop_rate: float = 0.0,
        use_cls_token: bool = True,
        # Language
        vocab_size: int = 49408,
        max_seq_len: int = 77,
        lang_embed_dim: int = 512,
        lang_depth: int = 8,
        lang_num_heads: int = 8,
        lang_mlp_ratio: float = 4.0,
        lang_drop_rate: float = 0.0,
        # Shared latent / projection
        vision_proj_dim: int = 256,
        lang_proj_dim: int = 256,
        latent_dim: int = 256,
        # Predictor
        pred_depth: int = 6,
        pred_num_heads: int = 12,
        pred_mlp_ratio: float = 4.0,
        pred_drop_rate: float = 0.0,
        # EMA
        ema_momentum: float = 0.996,
        ema_momentum_end: float = 1.0,
    ):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2

        # ----- Context vision encoder (trained) -----
        ctx_vit = VisionTransformer(
            img_size=img_size, patch_size=patch_size, in_channels=in_channels,
            embed_dim=vision_embed_dim, depth=vision_depth, num_heads=vision_num_heads,
            mlp_ratio=vision_mlp_ratio, drop_rate=vision_drop_rate, use_cls_token=use_cls_token,
        )
        self.ctx_encoder = ContextVisionEncoder(ctx_vit, vision_proj_dim)

        # ----- Target vision encoder (EMA, frozen params) -----
        tgt_vit = copy.deepcopy(ctx_vit)
        self.tgt_encoder = ContextVisionEncoder(tgt_vit, vision_proj_dim)
        for p in self.tgt_encoder.parameters():
            p.requires_grad = False

        # ----- Language encoder -----
        self.lang_encoder = LanguageTransformer(
            vocab_size=vocab_size, max_seq_len=max_seq_len,
            embed_dim=lang_embed_dim, depth=lang_depth, num_heads=lang_num_heads,
            mlp_ratio=lang_mlp_ratio, drop_rate=lang_drop_rate, proj_dim=lang_proj_dim,
        )

        # ----- Predictor -----
        self.predictor = VLPredictor(
            vision_proj_dim=vision_proj_dim,
            lang_embed_dim=lang_embed_dim,
            pred_dim=vision_embed_dim,
            out_dim=latent_dim,
            num_patches=num_patches,
            depth=pred_depth,
            num_heads=pred_num_heads,
            mlp_ratio=pred_mlp_ratio,
            drop_rate=pred_drop_rate,
        )

        # Project target reps to latent_dim for loss comparison
        self.target_proj = nn.Linear(vision_proj_dim, latent_dim)

        self.ema_momentum = ema_momentum
        self.ema_momentum_end = ema_momentum_end
        self._use_cls = use_cls_token

    # ------------------------------------------------------------------
    # EMA update
    # ------------------------------------------------------------------
    @torch.no_grad()
    def update_target_encoder(self, momentum: float):
        for p_q, p_k in zip(self.ctx_encoder.parameters(), self.tgt_encoder.parameters()):
            p_k.data.mul_(momentum).add_(p_q.data, alpha=1.0 - momentum)

    @staticmethod
    def cosine_momentum(step: int, total: int, base: float, end: float) -> float:
        return end - (end - base) * (math.cos(math.pi * step / total) + 1) / 2.0

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(
        self,
        images: torch.Tensor,           # (B, C, H, W)
        tokens: torch.Tensor,           # (B, T)
        attention_mask: torch.Tensor,   # (B, T)
        context_ids: torch.Tensor,      # (B, N_ctx)  — unmasked patch indices
        target_ids: torch.Tensor,       # (B, N_tgt)  — masked patch indices
    ) -> Dict[str, torch.Tensor]:

        # 1. Target representations (no grad through target encoder)
        with torch.no_grad():
            tgt_feats = self.tgt_encoder(images)                 # (B, N+1, vision_proj_dim)
            offset = 1 if self._use_cls else 0
            patch_feats = tgt_feats[:, offset:]                  # (B, N, D)
            tgt_reps = torch.gather(
                patch_feats, 1,
                target_ids.unsqueeze(-1).expand(-1, -1, patch_feats.shape[-1])
            )                                                    # (B, N_tgt, vision_proj_dim)
            tgt_reps = self.target_proj(tgt_reps)               # (B, N_tgt, latent_dim)

        # 2. Context vision features
        ctx_feats = self.ctx_encoder(images, context_ids)        # (B, N_ctx+1, vision_proj_dim)

        # 3. Language features (full sequence for cross-attention conditioning)
        lang_feats = self.lang_encoder(tokens, attention_mask)   # (B, T, lang_embed_dim)

        # 4. Predict target reps
        preds = self.predictor(ctx_feats, lang_feats, target_ids)  # (B, N_tgt, latent_dim)

        # 5. Smooth-L1 loss on L2-normalised vectors
        loss = F.smooth_l1_loss(
            F.normalize(preds, dim=-1),
            F.normalize(tgt_reps.detach(), dim=-1),
        )

        return {"loss": loss, "predictions": preds, "targets": tgt_reps}

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------
    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return self.ctx_encoder.encode_image(images)

    @torch.no_grad()
    def encode_text(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.lang_encoder.encode_text(tokens, mask)

    @torch.no_grad()
    def encode_multimodal(
        self,
        images: torch.Tensor,
        tokens: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fused image+text embedding (simple average in shared latent space)."""
        v = self.encode_image(images)
        t = self.encode_text(tokens, mask)
        return F.normalize((v + t) / 2.0, dim=-1)


def build_vl_jepa(cfg: dict) -> VLJEPA:
    """Instantiate VLJEPA from config dict loaded from config.yaml."""
    m = cfg["model"]
    return VLJEPA(
        img_size=m["img_size"],
        patch_size=m["patch_size"],
        in_channels=m["in_channels"],
        vision_embed_dim=m["vision_embed_dim"],
        vision_depth=m["vision_depth"],
        vision_num_heads=m["vision_num_heads"],
        vision_mlp_ratio=m["vision_mlp_ratio"],
        vision_drop_rate=m["vision_drop_rate"],
        use_cls_token=m["use_cls_token"],
        vocab_size=m["vocab_size"],
        max_seq_len=m["max_seq_len"],
        lang_embed_dim=m["lang_embed_dim"],
        lang_depth=m["lang_depth"],
        lang_num_heads=m["lang_num_heads"],
        lang_mlp_ratio=m["lang_mlp_ratio"],
        lang_drop_rate=m["lang_drop_rate"],
        vision_proj_dim=m["vision_proj_dim"],
        lang_proj_dim=m["lang_proj_dim"],
        latent_dim=m["latent_dim"],
        pred_depth=m["pred_depth"],
        pred_num_heads=m["pred_num_heads"],
        pred_mlp_ratio=m["pred_mlp_ratio"],
        pred_drop_rate=m["pred_drop_rate"],
        ema_momentum=m["ema_momentum"],
        ema_momentum_end=m["ema_momentum_end"],
    )
