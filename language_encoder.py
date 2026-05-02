"""
Transformer-based language encoder for VL-JEPA.
Encodes tokenized text into patch-level and global representations.
"""
from typing import Optional, List, Tuple

import torch
import torch.nn as nn


class LangAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(drop)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if key_padding_mask is not None:
            attn = attn.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, T, D)
        return self.proj(x)


class LangBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = LangAttention(dim, num_heads, drop)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_padding_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class LanguageTransformer(nn.Module):
    """
    Bidirectional transformer that encodes text tokens into dense representations.
    """

    def __init__(
        self,
        vocab_size: int = 49408,
        max_seq_len: int = 77,
        embed_dim: int = 512,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        proj_dim: int = 256,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_seq_len, embed_dim)
        self.emb_norm = nn.LayerNorm(embed_dim)

        self.blocks = nn.ModuleList([
            LangBlock(embed_dim, num_heads, mlp_ratio, drop_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.token_emb.weight, std=0.02)
        nn.init.trunc_normal_(self.pos_emb.weight, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, tokens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            tokens:         (B, T) int64 token IDs
            attention_mask: (B, T) 1=keep, 0=pad
        Returns:
            token features: (B, T, embed_dim)
        """
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device).unsqueeze(0)
        x = self.emb_norm(self.token_emb(tokens) + self.pos_emb(pos))

        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0  # True = ignore

        for block in self.blocks:
            x = block(x, key_padding_mask)
        return self.norm(x)

    def encode_text(self, tokens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pool token features → global text vector → projected."""
        feats = self.forward(tokens, attention_mask)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()
            vec = (feats * mask).sum(1) / mask.sum(1).clamp(min=1)
        else:
            vec = feats.mean(1)
        return self.proj(vec)


class SimpleTokenizer:
    """
    Minimal character-level tokenizer for offline / no-internet use.
    Swap for CLIPTokenizer / HuggingFace tokenizer in production.
    """

    BOS_ID = 49406
    EOS_ID = 49407
    PAD_ID = 0

    def __init__(self, vocab_size: int = 49408, max_seq_len: int = 77):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self._ch2id = {chr(i): (i % (vocab_size - 3)) + 1 for i in range(256)}

    def __call__(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = [self.BOS_ID]
        for ch in text.lower().strip()[: self.max_seq_len - 2]:
            tokens.append(self._ch2id.get(ch, 1))
        tokens.append(self.EOS_ID)
        length = len(tokens)
        tokens += [self.PAD_ID] * (self.max_seq_len - length)
        ids = torch.tensor(tokens[: self.max_seq_len], dtype=torch.long)
        mask = (ids != self.PAD_ID).long()
        return ids, mask

    def batch_encode(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        pairs = [self(t) for t in texts]
        return torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])


def build_tokenizer(vocab_size: int = 49408, max_seq_len: int = 77) -> SimpleTokenizer:
    """Return the best available tokenizer (HuggingFace CLIP if installed)."""
    try:
        from transformers import CLIPTokenizer  # type: ignore

        hf = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")

        class _Wrapper:
            def __init__(self, tok, msl):
                self.vocab_size = tok.vocab_size
                self.max_seq_len = msl
                self._tok = tok

            def __call__(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
                enc = self._tok(text, max_length=self.max_seq_len, padding="max_length",
                                truncation=True, return_tensors="pt")
                return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

            def batch_encode(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
                enc = self._tok(texts, max_length=self.max_seq_len, padding="max_length",
                                truncation=True, return_tensors="pt")
                return enc["input_ids"], enc["attention_mask"]

        return _Wrapper(hf, max_seq_len)
    except Exception:
        return SimpleTokenizer(vocab_size, max_seq_len)
