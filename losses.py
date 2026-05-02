"""
Loss functions for VL-JEPA training.

Primary:
  - jepa_loss: smooth-L1 on L2-normalised predicted vs target reps

Auxiliary (optional):
  - contrastive_loss: image-text InfoNCE (like CLIP) for alignment
  - variance_loss: VICReg variance term to prevent collapse
  - covariance_loss: VICReg covariance term to decorrelate dimensions
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def jepa_loss(predictions: torch.Tensor, targets: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """
    Core VL-JEPA objective: smooth-L1 between L2-normalised reps.

    Args:
        predictions: (B, N, D) predictor output
        targets:     (B, N, D) target encoder output (stop-grad applied externally)
        beta:        smooth-L1 transition point
    """
    p = F.normalize(predictions, dim=-1)
    t = F.normalize(targets.detach(), dim=-1)
    return F.smooth_l1_loss(p, t, beta=beta)


def contrastive_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """
    InfoNCE / CLIP-style contrastive loss for global image-text alignment.
    Both inputs should already be L2-normalised (N, D).
    """
    image_emb = F.normalize(image_emb, dim=-1)
    text_emb = F.normalize(text_emb, dim=-1)
    logits = image_emb @ text_emb.T / temperature   # (N, N)
    labels = torch.arange(len(logits), device=logits.device)
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)
    return (loss_i + loss_t) / 2.0


def variance_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """
    VICReg variance term: penalise dimensions whose std < 1.
    z: (B, D) or (B, N, D); treated as (*, D).
    """
    z = z.reshape(-1, z.shape[-1])
    std = z.std(dim=0)
    return F.relu(1.0 - std + eps).mean()


def covariance_loss(z: torch.Tensor) -> torch.Tensor:
    """
    VICReg covariance term: penalise off-diagonal elements of the covariance matrix.
    z: (B, D) or (B, N, D); treated as (*, D).
    """
    z = z.reshape(-1, z.shape[-1])
    N, D = z.shape
    z = z - z.mean(dim=0)
    cov = (z.T @ z) / (N - 1)
    off_diag = cov.masked_fill(torch.eye(D, dtype=torch.bool, device=cov.device), 0.0)
    return (off_diag ** 2).sum() / D


class VLJEPALoss(nn.Module):
    """
    Combined VL-JEPA training loss.

    L = λ_jepa  * jepa_loss(predictions, targets)
      + λ_align * contrastive_loss(image_emb, text_emb)    [optional]
      + λ_var   * variance_loss(predictions)               [optional]
      + λ_cov   * covariance_loss(predictions)             [optional]
    """

    def __init__(
        self,
        lambda_jepa: float = 1.0,
        lambda_align: float = 0.1,
        lambda_var: float = 0.0,
        lambda_cov: float = 0.0,
        temperature: float = 0.07,
        smooth_l1_beta: float = 1.0,
    ):
        super().__init__()
        self.lambda_jepa = lambda_jepa
        self.lambda_align = lambda_align
        self.lambda_var = lambda_var
        self.lambda_cov = lambda_cov
        self.temperature = temperature
        self.smooth_l1_beta = smooth_l1_beta

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        image_emb: torch.Tensor = None,
        text_emb: torch.Tensor = None,
    ) -> dict:
        jl = jepa_loss(predictions, targets, self.smooth_l1_beta)
        total = self.lambda_jepa * jl
        log = {"jepa_loss": jl.item(), "total_loss": total.item()}

        if self.lambda_align > 0 and image_emb is not None and text_emb is not None:
            cl = contrastive_loss(image_emb, text_emb, self.temperature)
            total = total + self.lambda_align * cl
            log["contrastive_loss"] = cl.item()

        if self.lambda_var > 0:
            vl = variance_loss(predictions)
            total = total + self.lambda_var * vl
            log["variance_loss"] = vl.item()

        if self.lambda_cov > 0:
            covl = covariance_loss(predictions)
            total = total + self.lambda_cov * covl
            log["covariance_loss"] = covl.item()

        log["total_loss"] = total.item()
        return {"loss": total, **log}
