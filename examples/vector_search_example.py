#!/usr/bin/env python3
"""
VL-JEPA vector database search example.

Demonstrates:
  1. Building and populating an EmbeddingStore with image embeddings
  2. Saving the store to disk and reloading it
  3. Querying by text embedding (cross-modal search)
  4. Querying by image embedding (image-to-image retrieval)

Run from repo root:
    python examples/vector_search_example.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
import torch
import torch.nn.functional as F
import yaml

from vl_jepa import build_vl_jepa
from language_encoder import build_tokenizer
from dataset import make_dummy_pairs
from vector_db import EmbeddingStore

try:
    from PIL import Image
    import torchvision.transforms as T
    def _load(path, sz):
        tf = T.Compose([T.Resize(sz, interpolation=T.InterpolationMode.BICUBIC),
                        T.CenterCrop(sz), T.ToTensor(),
                        T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
        return tf(Image.open(path).convert("RGB")).unsqueeze(0)
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    # Use tiny model for fast demo
    cfg["model"].update({
        "vision_embed_dim": 192, "vision_depth": 3, "vision_num_heads": 3,
        "lang_embed_dim": 128,   "lang_depth": 2,   "lang_num_heads": 2,
        "pred_depth": 2, "pred_num_heads": 3,
        "vision_proj_dim": 64,   "lang_proj_dim": 64, "latent_dim": 64,
    })

    device = torch.device("cpu")
    model = build_vl_jepa(cfg).to(device).eval()
    tokenizer = build_tokenizer(cfg["model"]["vocab_size"], cfg["model"]["max_seq_len"])

    img_size = cfg["data"]["image_size"]
    latent_dim = cfg["model"]["latent_dim"]

    # ── Build a corpus of image embeddings ─────────────────────────────────
    pairs = make_dummy_pairs(n=32, img_size=img_size)
    captions = [p.random_caption() for p in pairs]

    print(f"Encoding {len(pairs)} images…")
    image_embs_list = []
    with torch.no_grad():
        for pair in pairs:
            if HAS_PIL:
                img = _load(pair.image_path, img_size).to(device)
            else:
                img = torch.randn(1, 3, img_size, img_size)
            emb = model.encode_image(img)
            image_embs_list.append(F.normalize(emb, dim=-1))

    image_embs = torch.cat(image_embs_list)   # (32, latent_dim)

    # ── Populate the vector store ───────────────────────────────────────────
    store = EmbeddingStore(dim=latent_dim, index_type="FlatL2")
    metadata = [{"image_path": p.image_path, "caption": c}
                for p, c in zip(pairs, captions)]
    store.add(image_embs, metadata)
    print(f"Store populated: {store.stats()}")

    # ── Save & reload ───────────────────────────────────────────────────────
    with tempfile.TemporaryDirectory() as tmp:
        save_path = os.path.join(tmp, "demo_store")
        store.save(save_path)
        store2 = EmbeddingStore.load(save_path)
        print(f"Reloaded store: {store2.stats()}")

        # ── Cross-modal text → image search ────────────────────────────────
        query_texts = [
            "a dog running on the beach",
            "mountains covered in snow",
        ]
        print("\n── Text → Image Search ──")
        token_ids, attn_mask = tokenizer.batch_encode(query_texts)
        with torch.no_grad():
            text_embs = model.encode_text(token_ids.to(device), attn_mask.to(device))
            text_embs = F.normalize(text_embs, dim=-1)

        results = store2.search(text_embs, k=3)
        for q_text, hits in zip(query_texts, results):
            print(f'\n  Query: "{q_text}"')
            for hit in hits:
                print(f"    rank={hit['rank']}  dist={hit['distance']:.4f}  "
                      f"caption=\"{hit['metadata']['caption']}\"")

        # ── Image → Image search ────────────────────────────────────────────
        print("\n── Image → Image Search ──")
        query_img = image_embs[:1]   # use first image as query
        img_results = store2.search(query_img, k=4)
        print(f'  Query image: "{captions[0]}"')
        for hit in img_results[0]:
            print(f"    rank={hit['rank']}  dist={hit['distance']:.4f}  "
                  f"caption=\"{hit['metadata']['caption']}\"")


if __name__ == "__main__":
    main()
