"""
VL-JEPA Trainer.

Handles:
  - Mixed-precision training (AMP)
  - EMA target encoder updates with cosine-annealed momentum
  - Cosine LR schedule with warmup
  - Gradient clipping
  - Checkpoint save / resume
  - Optional W&B logging
"""
import math
import os
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from vl_jepa import VLJEPA
from losses import VLJEPALoss


class VLJEPATrainer:
    def __init__(
        self,
        model: VLJEPA,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        # Optimiser
        lr: float = 1.5e-4,
        weight_decay: float = 0.05,
        betas: tuple = (0.9, 0.95),
        eps: float = 1e-8,
        # Schedule
        epochs: int = 100,
        warmup_epochs: int = 10,
        min_lr: float = 1e-6,
        # Training
        clip_grad: float = 1.0,
        use_amp: bool = True,
        # Loss
        lambda_jepa: float = 1.0,
        lambda_align: float = 0.0,
        lambda_var: float = 0.0,
        lambda_cov: float = 0.0,
        temperature: float = 0.07,
        # Logging / checkpointing
        checkpoint_dir: str = "checkpoints",
        save_every: int = 10,
        log_every: int = 50,
        use_wandb: bool = False,
        wandb_project: str = "vl-jepa",
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr
        self.clip_grad = clip_grad
        self.use_amp = use_amp
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_every = save_every
        self.log_every = log_every
        self.use_wandb = use_wandb
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        self.model.to(self.device)

        self.loss_fn = VLJEPALoss(
            lambda_jepa=lambda_jepa,
            lambda_align=lambda_align,
            lambda_var=lambda_var,
            lambda_cov=lambda_cov,
            temperature=temperature,
        )

        # Only optimise context encoder, language encoder, predictor (NOT target encoder)
        trainable = (
            list(self.model.ctx_encoder.parameters()) +
            list(self.model.lang_encoder.parameters()) +
            list(self.model.predictor.parameters()) +
            list(self.model.target_proj.parameters())
        )
        self.optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)
        self.scaler = GradScaler(enabled=use_amp)

        self.lr = lr
        self._total_steps = epochs * len(train_loader)
        self._step = 0

        if use_wandb:
            try:
                import wandb
                wandb.init(project=wandb_project, config={
                    "lr": lr, "weight_decay": weight_decay, "epochs": epochs,
                    "batch_size": train_loader.batch_size,
                })
                self._wandb = wandb
            except ImportError:
                self.use_wandb = False

    # ------------------------------------------------------------------
    # LR schedule
    # ------------------------------------------------------------------
    def _get_lr(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            return self.lr * (epoch + 1) / self.warmup_epochs
        progress = (epoch - self.warmup_epochs) / max(1, self.epochs - self.warmup_epochs)
        return self.min_lr + 0.5 * (self.lr - self.min_lr) * (1 + math.cos(math.pi * progress))

    def _set_lr(self, lr: float):
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    # ------------------------------------------------------------------
    # Train one epoch
    # ------------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> dict:
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        t0 = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            images        = batch["images"].to(self.device, non_blocking=True)
            tokens        = batch["tokens"].to(self.device, non_blocking=True)
            attention_mask= batch["attention_mask"].to(self.device, non_blocking=True)
            context_ids   = batch["context_ids"].to(self.device, non_blocking=True)
            target_ids    = batch["target_ids"].to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp):
                out = self.model(images, tokens, attention_mask, context_ids, target_ids)
                loss_dict = self.loss_fn(out["predictions"], out["targets"])
                loss = loss_dict["loss"]

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()

            if self.clip_grad > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            # EMA update
            momentum = VLJEPA.cosine_momentum(
                self._step, self._total_steps,
                self.model.ema_momentum, self.model.ema_momentum_end
            )
            self.model.update_target_encoder(momentum)
            self._step += 1

            total_loss += loss.item()

            if batch_idx % self.log_every == 0:
                elapsed = time.time() - t0
                print(
                    f"  [epoch {epoch+1:3d} | step {batch_idx:4d}/{num_batches}] "
                    f"loss={loss.item():.4f}  lr={self.optimizer.param_groups[0]['lr']:.2e}  "
                    f"mom={momentum:.4f}  t={elapsed:.1f}s"
                )
                if self.use_wandb:
                    self._wandb.log({**loss_dict, "lr": self.optimizer.param_groups[0]["lr"], "momentum": momentum})

        return {"loss": total_loss / num_batches}

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _validate(self) -> dict:
        if self.val_loader is None:
            return {}
        self.model.eval()
        total_loss = 0.0
        for batch in self.val_loader:
            images         = batch["images"].to(self.device, non_blocking=True)
            tokens         = batch["tokens"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            context_ids    = batch["context_ids"].to(self.device, non_blocking=True)
            target_ids     = batch["target_ids"].to(self.device, non_blocking=True)

            with autocast(enabled=self.use_amp):
                out = self.model(images, tokens, attention_mask, context_ids, target_ids)
                loss_dict = self.loss_fn(out["predictions"], out["targets"])
            total_loss += loss_dict["loss"].item()
        return {"val_loss": total_loss / len(self.val_loader)}

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------
    def train(self, start_epoch: int = 0):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(start_epoch, self.epochs):
            lr = self._get_lr(epoch)
            self._set_lr(lr)

            print(f"\n[Epoch {epoch+1}/{self.epochs}]  lr={lr:.2e}")
            train_stats = self._train_epoch(epoch)
            val_stats = self._validate()

            print(f"  train_loss={train_stats['loss']:.4f}", end="")
            if val_stats:
                print(f"  val_loss={val_stats['val_loss']:.4f}", end="")
            print()

            if (epoch + 1) % self.save_every == 0 or epoch == self.epochs - 1:
                self.save_checkpoint(epoch)

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def save_checkpoint(self, epoch: int):
        path = self.checkpoint_dir / f"checkpoint_epoch{epoch+1:04d}.pt"
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "step": self._step,
        }, path)
        print(f"  Saved checkpoint → {path}")

    def load_checkpoint(self, path: str) -> int:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        self._step = ckpt.get("step", 0)
        return ckpt["epoch"] + 1
