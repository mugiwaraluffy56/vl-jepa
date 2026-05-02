#!/usr/bin/env python3
"""
Generate a small synthetic image-text dataset for VL-JEPA testing.

Creates:
    dataset/train/  — 64 images + metadata.json
    dataset/val/    — 16 images + metadata.json

Run from repo root:
    python dataset/generate_sample_data.py
"""
import json
import os
import random
import sys

import numpy as np

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is required: pip install Pillow")


CAPTIONS = [
    "a dog running on the beach",
    "a cat sitting on a windowsill",
    "mountains covered in snow",
    "a cup of coffee on a wooden table",
    "children playing in a park",
    "a red car parked on the street",
    "a sunset over the ocean",
    "a bowl of fresh salad",
    "a bicycle leaning against a wall",
    "a bird perched on a branch",
    "people walking through a city",
    "a boat sailing on calm water",
    "a flower garden in full bloom",
    "a busy market street",
    "a laptop on a desk",
    "a snowy forest trail",
]


def make_split(split_dir: str, n: int, img_size: int = 224, seed: int = 42):
    os.makedirs(split_dir, exist_ok=True)
    rng = random.Random(seed)
    np.random.seed(seed)

    records = []
    for i in range(n):
        fname = f"image_{i:04d}.jpg"
        path  = os.path.join(split_dir, fname)

        # Synthetic coloured image
        colour = tuple(rng.randint(30, 225) for _ in range(3))
        arr = np.full((img_size, img_size, 3), colour, dtype=np.uint8)
        # Add some random noise
        noise = np.random.randint(0, 30, (img_size, img_size, 3), dtype=np.uint8)
        arr = np.clip(arr.astype(int) + noise - 15, 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(path, quality=85)

        caption = rng.choice(CAPTIONS)
        records.append({"image": fname, "caption": caption})

    meta_path = os.path.join(split_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"  Created {n} images + metadata.json in {split_dir}")


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
    print("Generating sample dataset…")
    make_split(os.path.join(base, "train"), n=64, seed=0)
    make_split(os.path.join(base, "val"),   n=16, seed=1)
    print("Done.")
    print("\nTo train on this data:")
    print("  python train.py --data_root dataset/")
