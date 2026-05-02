#!/usr/bin/env python3
"""
VL-JEPA inference example.

Demonstrates:
  1. Loading a trained (or randomly initialised) model
  2. Encoding images → image embeddings
  3. Encoding text  → text embeddings
  4. Computing image-text similarity scores

Run from repo root:
    python examples/inference_example.py
    python examples/inference_example.py --checkpoint checkpoints/demo/checkpoint_epoch0003.pt
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import torch.nn.functional as F
import yaml

from vl_jepa import build_vl_jepa
from language_encoder import build_tokenizer
from dataset import make_dummy_pairs

try:
    from PIL import Image
    import torchvision.transforms as T
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def load_image(path: str, img_size: int = 224) -> torch.Tensor:
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    tf = T.Compose([
        T.Resize(img_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return tf(Image.open(path).convert("RGB")).unsqueeze(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Shrink model for quick demo if no checkpoint provided
    if args.checkpoint is None:
        cfg["model"].update({
            "vision_embed_dim": 192, "vision_depth": 3, "vision_num_heads": 3,
            "lang_embed_dim": 128, "lang_depth": 2, "lang_num_heads": 2,
            "pred_depth": 2, "pred_num_heads": 3,
            "vision_proj_dim": 64, "lang_proj_dim": 64, "latent_dim": 64,
        })

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_vl_jepa(cfg)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint provided — using randomly initialised weights.")

    model.to(device).eval()
    tokenizer = build_tokenizer(cfg["model"]["vocab_size"], cfg["model"]["max_seq_len"])

    # ── Synthetic images (use real images if available) ────────────────────
    pairs = make_dummy_pairs(n=4, img_size=cfg["data"]["image_size"])
    images = []
    for pair in pairs:
        if HAS_PIL:
            images.append(load_image(pair.image_path, cfg["data"]["image_size"]))
        else:
            images.append(torch.randn(1, 3, cfg["data"]["image_size"], cfg["data"]["image_size"]))
    images = torch.cat(images).to(device)

    # ── Captions ───────────────────────────────────────────────────────────
    captions = [
        "a dog running on the beach",
        "a cat sitting on a windowsill",
        "mountains covered in snow",
        "a cup of coffee on a wooden table",
    ]
    token_ids, attn_mask = tokenizer.batch_encode(captions)
    token_ids  = token_ids.to(device)
    attn_mask  = attn_mask.to(device)

    # ── Encode ────────────────────────────────────────────────────────────
    with torch.no_grad():
        image_embs = model.encode_image(images)                     # (4, latent_dim)
        text_embs  = model.encode_text(token_ids, attn_mask)        # (4, latent_dim)
        mm_embs    = model.encode_multimodal(images, token_ids, attn_mask)  # (4, latent_dim)

    image_embs = F.normalize(image_embs, dim=-1)
    text_embs  = F.normalize(text_embs,  dim=-1)

    sim = image_embs @ text_embs.T   # (4, 4)

    print("\n── Image-Text Similarity Matrix ──")
    print("         ", "  ".join(f"T{i}" for i in range(len(captions))))
    for i in range(len(images)):
        row = "  ".join(f"{sim[i, j].item():+.3f}" for j in range(len(captions)))
        print(f"  Image {i}: {row}")

    print("\n── Embedding shapes ──")
    print(f"  image_embs : {tuple(image_embs.shape)}")
    print(f"  text_embs  : {tuple(text_embs.shape)}")
    print(f"  mm_embs    : {tuple(mm_embs.shape)}")

    # Diagonal should be highest for a trained model
    diagonal_mean = sim.diag().mean().item()
    print(f"\n  Diagonal mean similarity: {diagonal_mean:.4f}")
    print("  (expect ~1.0 for a well-trained model, ~0.0 for random weights)")


if __name__ == "__main__":
    main()
