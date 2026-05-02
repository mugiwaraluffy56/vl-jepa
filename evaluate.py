#!/usr/bin/env python3
"""
VL-JEPA evaluation script.

Tasks:
  1. linear probe — train a linear classifier on frozen VL-JEPA image embeddings
  2. retrieval    — image→text and text→image recall@k using the vector DB
  3. embed        — export all embeddings to a FAISS vector store

Usage:
    python evaluate.py --checkpoint checkpoints/checkpoint_epoch0100.pt --task linear_probe
    python evaluate.py --checkpoint checkpoints/checkpoint_epoch0100.pt --task retrieval
    python evaluate.py --checkpoint checkpoints/checkpoint_epoch0100.pt --task embed --output my_store
"""
import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from vl_jepa import build_vl_jepa
from dataset import VLJEPADataset, make_dummy_pairs
from masking import BlockMaskCollator
from vector_db import EmbeddingStore


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--task", choices=["linear_probe", "retrieval", "embed"], default="embed")
    p.add_argument("--output", default="eval_store")
    p.add_argument("--dummy_data", action="store_true")
    p.add_argument("--k", type=int, default=5, help="Recall@k for retrieval task")
    p.add_argument("--device", default=None)
    return p.parse_args()


@torch.no_grad()
def extract_embeddings(model, loader, device):
    """Extract image and text embeddings for the whole dataset."""
    model.eval()
    image_embs, text_embs, captions_all = [], [], []
    for batch in loader:
        images = batch["images"].to(device)
        tokens = batch["tokens"].to(device)
        mask   = batch["attention_mask"].to(device)
        ie = model.encode_image(images)
        te = model.encode_text(tokens, mask)
        image_embs.append(ie.cpu())
        text_embs.append(te.cpu())
        captions_all.extend(batch.get("caption", [""] * len(images)))
    return torch.cat(image_embs), torch.cat(text_embs), captions_all


def recall_at_k(image_embs: torch.Tensor, text_embs: torch.Tensor, k: int) -> dict:
    """Compute image→text and text→image recall@k."""
    ie = F.normalize(image_embs, dim=-1)
    te = F.normalize(text_embs, dim=-1)
    sim = ie @ te.T    # (N, N)
    N = sim.shape[0]

    # image→text
    _, i2t_top = sim.topk(k, dim=1)
    gt = torch.arange(N).unsqueeze(1)
    i2t_r = (i2t_top == gt).any(1).float().mean().item()

    # text→image
    _, t2i_top = sim.T.topk(k, dim=1)
    t2i_r = (t2i_top == gt).any(1).float().mean().item()

    return {f"R@{k}_i2t": i2t_r, f"R@{k}_t2i": t2i_r}


def linear_probe(image_embs: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    """Train a logistic regression head on frozen embeddings."""
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.preprocessing import normalize
    import numpy as np

    X = normalize(image_embs.numpy())
    y = labels.numpy()
    mid = int(0.8 * len(X))
    clf = LogisticRegression(max_iter=1000, C=1.0)
    clf.fit(X[:mid], y[:mid])
    acc = clf.score(X[mid:], y[mid:])
    return float(acc)


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Load model
    model = build_vl_jepa(cfg)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    print(f"Loaded checkpoint from {args.checkpoint}")

    # Data
    d_cfg = cfg["data"]
    if args.dummy_data or not os.path.exists(d_cfg["data_root"]):
        pairs = make_dummy_pairs(n=128, img_size=d_cfg["image_size"])
    else:
        pairs = None

    collator = BlockMaskCollator(
        img_size=d_cfg["image_size"],
        patch_size=cfg["model"]["patch_size"],
    )
    dataset = VLJEPADataset(pairs=pairs, data_root=None if pairs else d_cfg["data_root"], split="val")
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collator)

    image_embs, text_embs, captions = extract_embeddings(model, loader, device)
    print(f"Extracted {len(image_embs)} embeddings (dim={image_embs.shape[1]})")

    if args.task == "retrieval":
        results = recall_at_k(image_embs, text_embs, args.k)
        for k, v in results.items():
            print(f"  {k}: {v:.4f}")

    elif args.task == "linear_probe":
        # Use fake integer labels (class index from caption) for demonstration
        import hashlib
        labels = torch.tensor([int(hashlib.md5(c.encode()).hexdigest(), 16) % 10 for c in captions])
        acc = linear_probe(image_embs, labels, num_classes=10)
        print(f"  Linear probe accuracy (dummy labels): {acc:.4f}")

    elif args.task == "embed":
        store = EmbeddingStore(dim=image_embs.shape[1])
        metadata = [{"caption": cap, "index": i} for i, cap in enumerate(captions)]
        store.add(image_embs, metadata)
        store.save(args.output)
        print(f"Saved {len(store)} embeddings → {args.output}")
        print(f"  Stats: {store.stats()}")


if __name__ == "__main__":
    main()
