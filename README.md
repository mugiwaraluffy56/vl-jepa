# VL-JEPA

**Vision-Language Joint Embedding Predictive Architecture**

Self-supervised pre-training that learns rich visual representations by predicting masked image patch representations conditioned on language context — without pixel reconstruction.

---

## Architecture

```
Image  ──► Context Vision Encoder ──────────────────────────┐
            (ViT, unmasked patches)                          │
                                                             ▼
Text   ──► Language Transformer ──────────────► VL Predictor ──► predicted reps
            (bidirectional, full tokens)         (cross-modal)       │
                                                                      │ smooth-L1
Image  ──► Target Vision Encoder ─────────────────────────────────► target reps
            (EMA copy, full image, stop-grad)
```

**Key ideas:**
- Predict in **latent space** (not pixels) — avoids low-level reconstruction bias
- Block masking in the image patch grid (15–75% masked)
- Language conditions the predictor via cross-attention (enables grounded prediction)
- EMA momentum encoder provides stable, improving targets throughout training

---

## File Layout

```
vl-jepa/
├── vision_encoder.py      # ViT backbone + context encoder
├── language_encoder.py    # Bidirectional transformer + tokenizer
├── predictor.py           # Cross-modal JEPA predictor
├── vl_jepa.py             # Full model + EMA + encode helpers
├── masking.py             # Block masking collator
├── dataset.py             # VLJEPADataset + dummy data generator
├── losses.py              # JEPA loss + contrastive + VICReg terms
├── trainer.py             # Full training loop with AMP + EMA + LR schedule
├── vector_db.py           # FAISS / NumPy embedding store
├── utils.py               # Seeds, meters, visualisation
├── train.py               # Training entry-point (CLI)
├── evaluate.py            # Evaluation: linear probe / retrieval / embedding export
├── config.yaml            # All hyperparameters
├── requirements.txt
├── setup.py
├── examples/
│   ├── train_example.py         # 3-epoch demo with tiny model
│   ├── inference_example.py     # Encode images & text, compute similarity
│   └── vector_search_example.py # Build & query a FAISS embedding store
├── tests/
│   ├── test_models.py           # Unit tests for all model components
│   └── test_vector_db.py        # Unit tests for the vector database
└── dataset/
    ├── generate_sample_data.py  # Create synthetic train/val splits
    └── README.md                # Dataset format documentation
```

---

## Quick Start

### Install

```bash
pip install -r requirements.txt
# or
pip install -e .
```

### Generate sample data

```bash
python dataset/generate_sample_data.py
```

### Run end-to-end demo (tiny model, synthetic data, 3 epochs)

```bash
python examples/train_example.py
```

### Full training

```bash
# With real data
python train.py --data_root /path/to/data

# With synthetic data (for debugging)
python train.py --dummy_data --epochs 10 --batch_size 32

# Resume from checkpoint
python train.py --resume checkpoints/checkpoint_epoch0010.pt
```

### Evaluation

```bash
# Export embeddings to a FAISS vector store
python evaluate.py --checkpoint checkpoints/checkpoint_epoch0100.pt --task embed

# Image↔Text retrieval (recall@5)
python evaluate.py --checkpoint checkpoints/checkpoint_epoch0100.pt --task retrieval --k 5

# Linear probe (frozen features)
python evaluate.py --checkpoint checkpoints/checkpoint_epoch0100.pt --task linear_probe
```

### Vector search

```bash
python examples/vector_search_example.py
```

### Run tests

```bash
python -m pytest tests/ -v
# or without pytest
python tests/test_models.py
python tests/test_vector_db.py
```

---

## Configuration

All hyperparameters live in `config.yaml`. Key sections:

| Section | Key parameters |
|---------|---------------|
| `model` | ViT depth/heads/dim, language depth/heads/dim, predictor depth, EMA momentum |
| `masking` | `mask_ratio_min/max`, `aspect_ratio_min/max`, `num_blocks` |
| `training` | `lr`, `epochs`, `warmup_epochs`, `batch_size`, `use_amp` |
| `vector_db` | `index_type` (FlatL2/IVFFlat/HNSW), `embedding_dim` |

---

## Vector Database

`EmbeddingStore` wraps FAISS with a JSON metadata sidecar:

```python
from vector_db import EmbeddingStore

store = EmbeddingStore(dim=256, index_type="FlatL2")
store.add(image_embeddings, [{"caption": cap, "path": p} for cap, p in pairs])

results = store.search(query_embedding, k=10)
for hit in results[0]:
    print(hit["distance"], hit["metadata"]["caption"])

store.save("my_store")
store = EmbeddingStore.load("my_store")
```

Falls back to a NumPy brute-force cosine index when FAISS is not installed.

---

## Inference API

```python
from vl_jepa import build_vl_jepa
import yaml, torch

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

model = build_vl_jepa(cfg)
# load checkpoint ...

# Global image embedding  → (B, latent_dim)
image_emb = model.encode_image(images)

# Global text embedding   → (B, latent_dim)
text_emb  = model.encode_text(token_ids, attention_mask)

# Fused multimodal embedding
mm_emb    = model.encode_multimodal(images, token_ids, attention_mask)
```

---

## References

- [I-JEPA: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) — Assran et al., 2023
- [VICReg: Variance-Invariance-Covariance Regularization](https://arxiv.org/abs/2105.04906) — Bardes et al., 2022
- [CLIP: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) — Radford et al., 2021
