"""
Utility functions for VL-JEPA: reproducibility, logging, parameter counting,
checkpoint helpers, and visualisation.
"""
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Parameter counting
# ---------------------------------------------------------------------------
def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def print_model_summary(model: nn.Module, model_name: str = "VL-JEPA"):
    stats = count_parameters(model)
    print(f"\n{'='*50}")
    print(f"  {model_name} Model Summary")
    print(f"{'='*50}")
    print(f"  Total params   : {stats['total']:>12,}")
    print(f"  Trainable      : {stats['trainable']:>12,}")
    print(f"  Frozen (EMA)   : {stats['frozen']:>12,}")
    print(f"{'='*50}\n")


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_checkpoint(state: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)   # atomic rename


def load_checkpoint(path: str, device: torch.device) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device)


def find_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    d = Path(checkpoint_dir)
    if not d.exists():
        return None
    checkpoints = sorted(d.glob("checkpoint_epoch*.pt"))
    return str(checkpoints[-1]) if checkpoints else None


# ---------------------------------------------------------------------------
# AverageMeter for tracking metrics
# ---------------------------------------------------------------------------
class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(1, self.count)

    def __repr__(self):
        return f"{self.avg:.4f}"


# ---------------------------------------------------------------------------
# Timer
# ---------------------------------------------------------------------------
class Timer:
    def __init__(self):
        self._start = time.time()

    def elapsed(self) -> float:
        return time.time() - self._start

    def reset(self):
        self._start = time.time()

    def lap(self) -> float:
        t = self.elapsed()
        self.reset()
        return t


# ---------------------------------------------------------------------------
# Embedding visualisation (2-D projection via PCA or UMAP)
# ---------------------------------------------------------------------------
def visualise_embeddings(
    embeddings: torch.Tensor,
    labels: Optional[List[Any]] = None,
    method: str = "pca",
    title: str = "VL-JEPA Embeddings",
    save_path: Optional[str] = None,
):
    """
    Project embeddings to 2-D and scatter-plot them.

    Args:
        embeddings: (N, D) tensor or array
        labels:     optional list of N label strings / ints for colouring
        method:     "pca" or "umap" (requires umap-learn)
        save_path:  if set, saves the figure to this path; else calls plt.show()
    """
    import matplotlib.pyplot as plt

    arr = embeddings.detach().cpu().numpy() if isinstance(embeddings, torch.Tensor) else np.asarray(embeddings)

    if method == "umap":
        try:
            from umap import UMAP  # type: ignore
            proj = UMAP(n_components=2, random_state=42).fit_transform(arr)
        except ImportError:
            print("umap-learn not installed, falling back to PCA.")
            method = "pca"

    if method == "pca":
        from sklearn.decomposition import PCA  # type: ignore
        proj = PCA(n_components=2, random_state=42).fit_transform(arr)

    fig, ax = plt.subplots(figsize=(8, 6))
    if labels is not None:
        unique = sorted(set(labels))
        cmap = plt.cm.get_cmap("tab20", len(unique))
        label_to_idx = {l: i for i, l in enumerate(unique)}
        colors = [cmap(label_to_idx[l]) for l in labels]
        scatter = ax.scatter(proj[:, 0], proj[:, 1], c=colors, s=10, alpha=0.7)
        handles = [plt.Line2D([0], [0], marker="o", color="w",
                               markerfacecolor=cmap(i), markersize=8, label=str(l))
                   for i, l in enumerate(unique)]
        ax.legend(handles=handles, loc="best", fontsize=7)
    else:
        ax.scatter(proj[:, 0], proj[:, 1], s=10, alpha=0.7)

    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved plot → {save_path}")
    else:
        plt.show()
    plt.close(fig)
