"""
Block masking strategy for VL-JEPA.

Samples rectangular (block) masks in the image patch grid, ensuring:
  - A minimum and maximum mask ratio are respected.
  - Multiple overlapping blocks can compose the target region.
  - Context = all patches NOT in the target set.
"""
import math
import random
from typing import List, Tuple

import torch


def sample_block_mask(
    grid_h: int,
    grid_w: int,
    mask_ratio_min: float = 0.15,
    mask_ratio_max: float = 0.75,
    aspect_ratio_min: float = 0.3,
    aspect_ratio_max: float = 3.3,
    num_blocks: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample target and context patch indices for a single sample.

    Returns:
        context_ids: 1D LongTensor of context patch indices (sorted)
        target_ids:  1D LongTensor of target  patch indices (sorted)
    """
    num_patches = grid_h * grid_w
    target_ratio = random.uniform(mask_ratio_min, mask_ratio_max)
    target_count = int(num_patches * target_ratio)

    masked = set()
    for _ in range(num_blocks):
        if len(masked) >= target_count:
            break
        aspect = math.exp(random.uniform(math.log(aspect_ratio_min), math.log(aspect_ratio_max)))
        # block area scaled to hit target_count / num_blocks patches roughly
        block_area = max(1, (target_count // num_blocks))
        bh = max(1, int(round(math.sqrt(block_area * aspect))))
        bw = max(1, int(round(math.sqrt(block_area / aspect))))
        bh = min(bh, grid_h)
        bw = min(bw, grid_w)

        top = random.randint(0, grid_h - bh)
        left = random.randint(0, grid_w - bw)

        for r in range(top, top + bh):
            for c in range(left, left + bw):
                masked.add(r * grid_w + c)

    if not masked:
        masked = set(random.sample(range(num_patches), max(1, target_count)))

    target_ids = torch.tensor(sorted(masked), dtype=torch.long)
    all_ids = set(range(num_patches))
    context_ids = torch.tensor(sorted(all_ids - masked), dtype=torch.long)

    return context_ids, target_ids


class BlockMaskCollator:
    """
    Callable collator that:
      1. Stacks images and text tensors into batches.
      2. Independently samples a block mask per sample.
      3. Pads context/target index sequences to the same length within the batch.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        mask_ratio_min: float = 0.15,
        mask_ratio_max: float = 0.75,
        aspect_ratio_min: float = 0.3,
        aspect_ratio_max: float = 3.3,
        num_blocks: int = 4,
    ):
        self.grid = img_size // patch_size
        self.mask_ratio_min = mask_ratio_min
        self.mask_ratio_max = mask_ratio_max
        self.aspect_ratio_min = aspect_ratio_min
        self.aspect_ratio_max = aspect_ratio_max
        self.num_blocks = num_blocks

    def __call__(self, batch: List[dict]) -> dict:
        images = torch.stack([s["image"] for s in batch])
        tokens = torch.stack([s["tokens"] for s in batch])
        attention_mask = torch.stack([s["attention_mask"] for s in batch])

        all_ctx, all_tgt = [], []
        for _ in batch:
            ctx, tgt = sample_block_mask(
                self.grid, self.grid,
                self.mask_ratio_min, self.mask_ratio_max,
                self.aspect_ratio_min, self.aspect_ratio_max,
                self.num_blocks,
            )
            all_ctx.append(ctx)
            all_tgt.append(tgt)

        # Pad to max length within the batch
        ctx_lens = [len(c) for c in all_ctx]
        tgt_lens = [len(t) for t in all_tgt]
        max_ctx = max(ctx_lens)
        max_tgt = max(tgt_lens)

        ctx_padded = torch.zeros(len(batch), max_ctx, dtype=torch.long)
        tgt_padded = torch.zeros(len(batch), max_tgt, dtype=torch.long)
        for i, (ctx, tgt) in enumerate(zip(all_ctx, all_tgt)):
            ctx_padded[i, :len(ctx)] = ctx
            tgt_padded[i, :len(tgt)] = tgt

        return {
            "images": images,
            "tokens": tokens,
            "attention_mask": attention_mask,
            "context_ids": ctx_padded,
            "target_ids": tgt_padded,
        }
