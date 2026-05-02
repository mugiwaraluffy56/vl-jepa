"""
Unit tests for VL-JEPA model components.

Run:
    python -m pytest tests/ -v
    python tests/test_models.py          # standalone
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
try:
    import pytest
except ImportError:
    pytest = None  # allow standalone run without pytest installed

from vision_encoder import VisionTransformer, ContextVisionEncoder, PatchEmbedding
from language_encoder import LanguageTransformer, SimpleTokenizer
from predictor import VLPredictor
from vl_jepa import VLJEPA, build_vl_jepa
from masking import sample_block_mask, BlockMaskCollator
from losses import jepa_loss, contrastive_loss, VLJEPALoss
from vector_db import EmbeddingStore


# ── Tiny model dimensions for fast tests ───────────────────────────────────
IMG_SIZE   = 64
PATCH_SIZE = 16
B          = 2
T          = 16
D_VIS      = 96
D_LANG     = 64
D_PROJ     = 32
D_LATENT   = 32
VOCAB      = 1000


def tiny_vit():
    return VisionTransformer(
        img_size=IMG_SIZE, patch_size=PATCH_SIZE, embed_dim=D_VIS,
        depth=2, num_heads=3, use_cls_token=True,
    )


def tiny_model():
    return VLJEPA(
        img_size=IMG_SIZE, patch_size=PATCH_SIZE,
        vision_embed_dim=D_VIS, vision_depth=2, vision_num_heads=3,
        lang_embed_dim=D_LANG, lang_depth=2, lang_num_heads=2,
        vocab_size=VOCAB, max_seq_len=T,
        vision_proj_dim=D_PROJ, lang_proj_dim=D_PROJ, latent_dim=D_LATENT,
        pred_depth=2, pred_num_heads=3,
    )


# ── PatchEmbedding ──────────────────────────────────────────────────────────
def test_patch_embedding_shape():
    pe = PatchEmbedding(IMG_SIZE, PATCH_SIZE, 3, D_VIS)
    x = torch.randn(B, 3, IMG_SIZE, IMG_SIZE)
    out = pe(x)
    N = (IMG_SIZE // PATCH_SIZE) ** 2
    assert out.shape == (B, N, D_VIS), f"Expected ({B},{N},{D_VIS}), got {out.shape}"


# ── VisionTransformer ───────────────────────────────────────────────────────
def test_vit_full_image():
    vit = tiny_vit()
    x = torch.randn(B, 3, IMG_SIZE, IMG_SIZE)
    out = vit(x)
    N = (IMG_SIZE // PATCH_SIZE) ** 2
    # +1 for CLS token
    assert out.shape == (B, N + 1, D_VIS)


def test_vit_masked_input():
    vit = tiny_vit()
    x = torch.randn(B, 3, IMG_SIZE, IMG_SIZE)
    N = (IMG_SIZE // PATCH_SIZE) ** 2
    keep = torch.stack([torch.randperm(N)[:N // 2] for _ in range(B)])
    out = vit(x, keep_ids=keep)
    assert out.shape == (B, N // 2 + 1, D_VIS)


# ── LanguageTransformer ─────────────────────────────────────────────────────
def test_language_encoder_tokens():
    lang = LanguageTransformer(vocab_size=VOCAB, max_seq_len=T, embed_dim=D_LANG,
                               depth=2, num_heads=2, proj_dim=D_PROJ)
    tokens = torch.randint(0, VOCAB, (B, T))
    mask   = torch.ones(B, T, dtype=torch.long)
    out = lang(tokens, mask)
    assert out.shape == (B, T, D_LANG)


def test_language_encoder_global():
    lang = LanguageTransformer(vocab_size=VOCAB, max_seq_len=T, embed_dim=D_LANG,
                               depth=2, num_heads=2, proj_dim=D_PROJ)
    tokens = torch.randint(0, VOCAB, (B, T))
    mask   = torch.ones(B, T, dtype=torch.long)
    vec = lang.encode_text(tokens, mask)
    assert vec.shape == (B, D_PROJ)


# ── SimpleTokenizer ─────────────────────────────────────────────────────────
def test_tokenizer():
    tok = SimpleTokenizer(vocab_size=VOCAB, max_seq_len=T)
    ids, mask = tok("hello world")
    assert ids.shape == (T,)
    assert mask.shape == (T,)
    assert ids[0] == SimpleTokenizer.BOS_ID


def test_tokenizer_batch():
    tok = SimpleTokenizer(vocab_size=VOCAB, max_seq_len=T)
    ids, mask = tok.batch_encode(["hello", "world test"])
    assert ids.shape == (2, T)


# ── VLPredictor ─────────────────────────────────────────────────────────────
def test_predictor_output_shape():
    N = (IMG_SIZE // PATCH_SIZE) ** 2
    pred = VLPredictor(
        vision_proj_dim=D_PROJ, lang_embed_dim=D_LANG,
        pred_dim=D_VIS, out_dim=D_LATENT,
        num_patches=N, depth=2, num_heads=3,
    )
    ctx_v = torch.randn(B, N // 2, D_PROJ)
    ctx_l = torch.randn(B, T, D_LANG)
    tgt_ids = torch.randint(0, N, (B, N // 4))
    out = pred(ctx_v, ctx_l, tgt_ids)
    assert out.shape == (B, N // 4, D_LATENT)


# ── VLJEPA full forward pass ────────────────────────────────────────────────
def test_vljepa_forward():
    model = tiny_model()
    N = (IMG_SIZE // PATCH_SIZE) ** 2
    images  = torch.randn(B, 3, IMG_SIZE, IMG_SIZE)
    tokens  = torch.randint(0, VOCAB, (B, T))
    amask   = torch.ones(B, T, dtype=torch.long)
    ctx_ids = torch.stack([torch.arange(N // 2)] * B)
    tgt_ids = torch.stack([torch.arange(N // 2, N)] * B)

    out = model(images, tokens, amask, ctx_ids, tgt_ids)
    assert "loss" in out
    assert out["loss"].ndim == 0  # scalar
    assert not torch.isnan(out["loss"])


def test_vljepa_encode_image():
    model = tiny_model()
    images = torch.randn(B, 3, IMG_SIZE, IMG_SIZE)
    emb = model.encode_image(images)
    assert emb.shape == (B, D_PROJ)


def test_vljepa_encode_text():
    model = tiny_model()
    tokens = torch.randint(0, VOCAB, (B, T))
    amask  = torch.ones(B, T, dtype=torch.long)
    emb = model.encode_text(tokens, amask)
    assert emb.shape == (B, D_PROJ)


def test_vljepa_encode_multimodal():
    model = tiny_model()
    images = torch.randn(B, 3, IMG_SIZE, IMG_SIZE)
    tokens = torch.randint(0, VOCAB, (B, T))
    amask  = torch.ones(B, T, dtype=torch.long)
    emb = model.encode_multimodal(images, tokens, amask)
    assert emb.shape == (B, D_PROJ)


# ── EMA update ──────────────────────────────────────────────────────────────
def test_ema_update():
    model = tiny_model()
    tgt_before = {k: v.clone() for k, v in model.tgt_encoder.state_dict().items()}
    # Perturb context encoder
    for p in model.ctx_encoder.parameters():
        p.data.fill_(99.0)
    model.update_target_encoder(momentum=0.99)
    for k, v in model.tgt_encoder.state_dict().items():
        assert not torch.allclose(v, tgt_before[k]), "Target encoder should have changed"


# ── Masking ─────────────────────────────────────────────────────────────────
def test_sample_block_mask():
    ctx, tgt = sample_block_mask(14, 14)
    assert len(ctx) + len(tgt) == 14 * 14
    assert len(set(ctx.tolist()) & set(tgt.tolist())) == 0  # no overlap


def test_block_mask_collator():
    collator = BlockMaskCollator(img_size=IMG_SIZE, patch_size=PATCH_SIZE)
    fake_img = torch.randn(3, IMG_SIZE, IMG_SIZE)
    fake_tok = torch.randint(0, VOCAB, (T,))
    fake_msk = torch.ones(T, dtype=torch.long)
    batch = [{"image": fake_img, "tokens": fake_tok,
               "attention_mask": fake_msk, "caption": "test"} for _ in range(B)]
    out = collator(batch)
    assert "images" in out
    assert "context_ids" in out
    assert "target_ids" in out
    assert out["images"].shape == (B, 3, IMG_SIZE, IMG_SIZE)


# ── Losses ───────────────────────────────────────────────────────────────────
def test_jepa_loss():
    N = 10
    pred = torch.randn(B, N, D_LATENT)
    tgt  = torch.randn(B, N, D_LATENT)
    loss = jepa_loss(pred, tgt)
    assert loss.ndim == 0
    assert loss.item() >= 0


def test_contrastive_loss():
    img_emb = torch.randn(B, D_LATENT)
    txt_emb = torch.randn(B, D_LATENT)
    loss = contrastive_loss(img_emb, txt_emb)
    assert loss.ndim == 0
    assert loss.item() >= 0


def test_combined_loss():
    loss_fn = VLJEPALoss(lambda_align=0.1, lambda_var=0.01, lambda_cov=0.01)
    pred = torch.randn(B, 10, D_LATENT)
    tgt  = torch.randn(B, 10, D_LATENT)
    img  = torch.randn(B, D_LATENT)
    txt  = torch.randn(B, D_LATENT)
    out = loss_fn(pred, tgt, img, txt)
    assert "loss" in out
    assert out["loss"].item() >= 0


# ── Vector DB ────────────────────────────────────────────────────────────────
def test_embedding_store_add_search():
    store = EmbeddingStore(dim=D_LATENT)
    vecs = torch.randn(20, D_LATENT)
    meta = [{"id": i} for i in range(20)]
    store.add(vecs, meta)
    assert len(store) == 20

    query = torch.randn(1, D_LATENT)
    results = store.search(query, k=5)
    assert len(results) == 1
    assert len(results[0]) == 5


def test_embedding_store_save_load(tmp_path):
    store = EmbeddingStore(dim=D_LATENT)
    vecs = torch.randn(10, D_LATENT)
    store.add(vecs, [{"i": i} for i in range(10)])
    path = str(tmp_path / "test_store")
    store.save(path)

    store2 = EmbeddingStore.load(path)
    assert len(store2) == 10
    results = store2.search(torch.randn(1, D_LATENT), k=3)
    assert len(results[0]) == 3


# ── build_vl_jepa from config ─────────────────────────────────────────────
def test_build_from_config():
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["model"].update({
        "vision_embed_dim": D_VIS, "vision_depth": 2, "vision_num_heads": 3,
        "lang_embed_dim": D_LANG,  "lang_depth": 2,   "lang_num_heads": 2,
        "pred_depth": 2, "pred_num_heads": 3,
        "vision_proj_dim": D_PROJ, "lang_proj_dim": D_PROJ, "latent_dim": D_LATENT,
        "img_size": IMG_SIZE, "vocab_size": VOCAB, "max_seq_len": T,
    })
    model = build_vl_jepa(cfg)
    assert isinstance(model, VLJEPA)


if __name__ == "__main__":
    import traceback

    tests = [
        test_patch_embedding_shape,
        test_vit_full_image,
        test_vit_masked_input,
        test_language_encoder_tokens,
        test_language_encoder_global,
        test_tokenizer,
        test_tokenizer_batch,
        test_predictor_output_shape,
        test_vljepa_forward,
        test_vljepa_encode_image,
        test_vljepa_encode_text,
        test_vljepa_encode_multimodal,
        test_ema_update,
        test_sample_block_mask,
        test_block_mask_collator,
        test_jepa_loss,
        test_contrastive_loss,
        test_combined_loss,
        test_embedding_store_add_search,
        test_build_from_config,
    ]

    passed, failed = 0, 0
    for fn in tests:
        try:
            if fn.__code__.co_varnames and "tmp_path" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                import tempfile, pathlib
                with tempfile.TemporaryDirectory() as d:
                    fn(pathlib.Path(d))
            else:
                fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {fn.__name__}: {e}")
            traceback.print_exc()
            failed += 1

    print(f"\n{passed}/{passed+failed} tests passed")
