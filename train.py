#!/usr/bin/env python3
"""
VL-JEPA training entry-point.

Usage:
    python train.py                            # uses config.yaml defaults
    python train.py --config config.yaml --batch_size 64 --epochs 50
    python train.py --resume checkpoints/checkpoint_epoch0010.pt
"""
import argparse
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

from vl_jepa import build_vl_jepa
from dataset import VLJEPADataset, make_dummy_pairs
from masking import BlockMaskCollator
from trainer import VLJEPATrainer

try:
    import torchvision.transforms as T
    def _build_transforms(cfg, is_train):
        m = cfg["data"]
        img_size = m["image_size"]
        mean = m["mean"]
        std  = m["std"]
        if is_train:
            return T.Compose([
                T.RandomResizedCrop(img_size, scale=(0.4, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.4, 0.4, 0.2, 0.1),
                T.RandomGrayscale(0.2),
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ])
        return T.Compose([
            T.Resize(img_size + 32, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
except ImportError:
    def _build_transforms(cfg, is_train):
        return None


def parse_args():
    p = argparse.ArgumentParser(description="Train VL-JEPA")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--data_root", default=None, help="Override data root from config")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    p.add_argument("--dummy_data", action="store_true", help="Use synthetic dummy data for testing")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # CLI overrides
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.lr:
        cfg["training"]["lr"] = args.lr
    if args.data_root:
        cfg["data"]["data_root"] = args.data_root

    t_cfg = cfg["training"]
    m_cfg = cfg["masking"]
    d_cfg = cfg["data"]

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Model
    model = build_vl_jepa(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params / 1e6:.1f}M")

    # Collator
    collator = BlockMaskCollator(
        img_size=d_cfg["image_size"],
        patch_size=cfg["model"]["patch_size"],
        mask_ratio_min=m_cfg["mask_ratio_min"],
        mask_ratio_max=m_cfg["mask_ratio_max"],
        aspect_ratio_min=m_cfg["aspect_ratio_min"],
        aspect_ratio_max=m_cfg["aspect_ratio_max"],
        num_blocks=m_cfg["num_blocks"],
    )

    # Dataset
    if args.dummy_data or not os.path.exists(d_cfg["data_root"]):
        print("Using synthetic dummy data (pass --data_root to use real data).")
        train_pairs = make_dummy_pairs(n=256, img_size=d_cfg["image_size"])
        val_pairs   = make_dummy_pairs(n=32,  img_size=d_cfg["image_size"])
    else:
        train_pairs = None
        val_pairs   = None

    train_dataset = VLJEPADataset(
        pairs=train_pairs,
        data_root=None if train_pairs else d_cfg["data_root"],
        split="train",
        transform=_build_transforms(cfg, is_train=True),
    )
    val_dataset = VLJEPADataset(
        pairs=val_pairs,
        data_root=None if val_pairs else d_cfg["data_root"],
        split="val",
        transform=_build_transforms(cfg, is_train=False),
    ) if (val_pairs or os.path.exists(os.path.join(d_cfg["data_root"], "val"))) else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=t_cfg["batch_size"],
        shuffle=True,
        num_workers=t_cfg["num_workers"],
        pin_memory=t_cfg["pin_memory"] and device.type == "cuda",
        collate_fn=collator,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=t_cfg["batch_size"],
        shuffle=False,
        num_workers=t_cfg["num_workers"],
        pin_memory=t_cfg["pin_memory"] and device.type == "cuda",
        collate_fn=collator,
    ) if val_dataset else None

    print(f"Train samples: {len(train_dataset)}"
          + (f"  Val samples: {len(val_dataset)}" if val_dataset else ""))

    # Trainer
    trainer = VLJEPATrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=t_cfg["lr"],
        weight_decay=t_cfg["weight_decay"],
        betas=tuple(t_cfg["betas"]),
        eps=t_cfg["eps"],
        epochs=t_cfg["epochs"],
        warmup_epochs=t_cfg["warmup_epochs"],
        min_lr=t_cfg["min_lr"],
        clip_grad=t_cfg["clip_grad"],
        use_amp=t_cfg["use_amp"] and device.type == "cuda",
        checkpoint_dir=t_cfg["checkpoint_dir"],
        save_every=t_cfg["save_every"],
        log_every=t_cfg["log_every"],
        use_wandb=t_cfg["use_wandb"],
        wandb_project=t_cfg["wandb_project"],
        device=device,
    )

    start_epoch = 0
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume)
        print(f"Resumed from {args.resume} (epoch {start_epoch})")

    trainer.train(start_epoch=start_epoch)


if __name__ == "__main__":
    main()
