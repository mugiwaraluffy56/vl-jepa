#!/usr/bin/env python3
"""
Minimal end-to-end VL-JEPA training example using synthetic (dummy) data.

Run from the repo root:
    python examples/train_example.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from torch.utils.data import DataLoader

from vl_jepa import build_vl_jepa
from dataset import make_dummy_pairs, VLJEPADataset
from masking import BlockMaskCollator
from trainer import VLJEPATrainer
from utils import set_seed, print_model_summary

set_seed(42)

# ── Config ─────────────────────────────────────────────────────────────────
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# Shrink model for quick demo
cfg["model"].update({
    "vision_embed_dim": 192,
    "vision_depth": 3,
    "vision_num_heads": 3,
    "lang_embed_dim": 128,
    "lang_depth": 2,
    "lang_num_heads": 2,
    "pred_depth": 2,
    "pred_num_heads": 3,
    "vision_proj_dim": 64,
    "lang_proj_dim": 64,
    "latent_dim": 64,
})
cfg["training"].update({"epochs": 3, "batch_size": 8, "num_workers": 0, "use_amp": False})

# ── Model ───────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_vl_jepa(cfg)
print_model_summary(model)

# ── Data ────────────────────────────────────────────────────────────────────
pairs = make_dummy_pairs(n=64, img_size=cfg["data"]["image_size"])
dataset = VLJEPADataset(pairs=pairs)

collator = BlockMaskCollator(
    img_size=cfg["data"]["image_size"],
    patch_size=cfg["model"]["patch_size"],
)
loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collator)

# ── Trainer ─────────────────────────────────────────────────────────────────
trainer = VLJEPATrainer(
    model=model,
    train_loader=loader,
    lr=1e-4,
    epochs=3,
    warmup_epochs=1,
    use_amp=False,
    checkpoint_dir="checkpoints/demo",
    save_every=3,
    log_every=1,
    device=device,
)

print("\n── Starting 3-epoch demo training ──")
trainer.train()
print("\nDone! Checkpoint saved to checkpoints/demo/")
