"""
Dataset utilities for VL-JEPA.

Supports loading image-text pairs from:
  - A directory with images + a companion TSV/JSON file of captions
  - An in-memory list of (image_path, caption) tuples (for examples / testing)
"""
import json
import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import torch
from PIL import Image
from torch.utils.data import Dataset

from language_encoder import SimpleTokenizer, build_tokenizer


class ImageTextPair:
    """Lightweight container for an image path and its caption(s)."""

    __slots__ = ("image_path", "captions")

    def __init__(self, image_path: str, captions: Union[str, List[str]]):
        self.image_path = image_path
        self.captions = [captions] if isinstance(captions, str) else captions

    def random_caption(self) -> str:
        import random
        return random.choice(self.captions)


class VLJEPADataset(Dataset):
    """
    Dataset for VL-JEPA pre-training.

    Each __getitem__ returns a dict:
        image:          (C, H, W) float tensor
        tokens:         (T,) int64 tensor
        attention_mask: (T,) int64 tensor
        caption:        raw caption string

    The BlockMaskCollator then creates context_ids / target_ids at collation time.

    Data sources supported:
      1. data_root with a `metadata.json` file containing a list of
         {"image": "relative/path.jpg", "caption": "..."} entries.
      2. data_root with a `captions.tsv` (tab-separated: image_path \\t caption).
      3. Directly passing a list of ImageTextPair objects (in-memory).
    """

    def __init__(
        self,
        pairs: Optional[List[ImageTextPair]] = None,
        data_root: Optional[str] = None,
        split: str = "train",
        transform: Optional[Callable] = None,
        tokenizer=None,
        max_seq_len: int = 77,
    ):
        if pairs is not None:
            self.pairs = pairs
        elif data_root is not None:
            self.pairs = self._load_from_root(data_root, split)
        else:
            raise ValueError("Either `pairs` or `data_root` must be provided.")

        self.transform = transform
        self.tokenizer = tokenizer or build_tokenizer(max_seq_len=max_seq_len)

    # ------------------------------------------------------------------
    def _load_from_root(self, root: str, split: str) -> List[ImageTextPair]:
        root = Path(root)
        split_dir = root / split

        metadata_file = split_dir / "metadata.json"
        tsv_file = split_dir / "captions.tsv"

        if metadata_file.exists():
            return self._load_json(split_dir, metadata_file)
        elif tsv_file.exists():
            return self._load_tsv(split_dir, tsv_file)
        else:
            # Walk the directory and try to pair images with same-name .txt files
            return self._load_directory(split_dir)

    def _load_json(self, root: Path, meta: Path) -> List[ImageTextPair]:
        with open(meta) as f:
            records = json.load(f)
        pairs = []
        for rec in records:
            img_path = str(root / rec["image"])
            cap = rec.get("caption") or rec.get("captions", "")
            if isinstance(cap, list):
                cap = cap[0] if cap else ""
            pairs.append(ImageTextPair(img_path, cap))
        return pairs

    def _load_tsv(self, root: Path, tsv: Path) -> List[ImageTextPair]:
        pairs = []
        with open(tsv) as f:
            for line in f:
                parts = line.strip().split("\t", 1)
                if len(parts) == 2:
                    img_path = str(root / parts[0])
                    pairs.append(ImageTextPair(img_path, parts[1]))
        return pairs

    def _load_directory(self, root: Path) -> List[ImageTextPair]:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        pairs = []
        for img_path in sorted(root.rglob("*")):
            if img_path.suffix.lower() in exts:
                txt_path = img_path.with_suffix(".txt")
                caption = txt_path.read_text().strip() if txt_path.exists() else img_path.stem.replace("_", " ")
                pairs.append(ImageTextPair(str(img_path), caption))
        return pairs

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        pair = self.pairs[idx]
        caption = pair.random_caption()

        image = Image.open(pair.image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        else:
            import torchvision.transforms.functional as TF
            image = TF.to_tensor(image)

        tokens, attention_mask = self.tokenizer(caption)

        return {
            "image": image,
            "tokens": tokens,
            "attention_mask": attention_mask,
            "caption": caption,
        }


def make_dummy_pairs(n: int = 64, img_size: int = 224) -> List[ImageTextPair]:
    """
    Create synthetic in-memory pairs for unit testing / quick experiments
    without real data. Images are saved to /tmp.
    """
    import tempfile
    import numpy as np
    from PIL import Image as PILImage

    captions = [
        "a dog running on the beach",
        "a cat sitting on a windowsill",
        "a red car parked on the street",
        "mountains covered in snow",
        "a bowl of fresh salad",
        "children playing in a park",
        "a sunset over the ocean",
        "a cup of coffee on a wooden table",
    ]

    tmp = tempfile.mkdtemp(prefix="vljepa_dummy_")
    pairs = []
    for i in range(n):
        arr = (np.random.rand(img_size, img_size, 3) * 255).astype("uint8")
        img_path = os.path.join(tmp, f"img_{i:04d}.jpg")
        PILImage.fromarray(arr).save(img_path)
        pairs.append(ImageTextPair(img_path, captions[i % len(captions)]))
    return pairs
