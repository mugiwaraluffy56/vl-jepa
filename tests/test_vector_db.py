"""
Additional vector database tests.

Run:
    python -m pytest tests/test_vector_db.py -v
    python tests/test_vector_db.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
import numpy as np
import torch
try:
    import pytest
except ImportError:
    pytest = None

from vector_db import EmbeddingStore, NumpyIndex

DIM = 64
N   = 100


def make_store(n=N, dim=DIM) -> EmbeddingStore:
    store = EmbeddingStore(dim=dim, index_type="FlatL2")
    vecs = torch.randn(n, dim)
    meta = [{"id": i, "label": f"item_{i}"} for i in range(n)]
    store.add(vecs, meta)
    return store


# ── Add & search ─────────────────────────────────────────────────────────────
def test_add_and_length():
    store = make_store()
    assert len(store) == N


def test_search_returns_k_results():
    store = make_store()
    q = torch.randn(1, DIM)
    results = store.search(q, k=10)
    assert len(results) == 1
    assert len(results[0]) == 10


def test_search_batch():
    store = make_store()
    q = torch.randn(5, DIM)
    results = store.search(q, k=3)
    assert len(results) == 5
    for row in results:
        assert len(row) == 3


def test_search_metadata_keys():
    store = make_store()
    q = torch.randn(1, DIM)
    hit = store.search(q, k=1)[0][0]
    assert "rank" in hit
    assert "distance" in hit
    assert "metadata" in hit
    assert "id" in hit["metadata"]


def test_search_ranks_sorted():
    store = make_store()
    q = torch.randn(1, DIM)
    hits = store.search(q, k=5)[0]
    dists = [h["distance"] for h in hits]
    assert dists == sorted(dists), "Results should be sorted by distance"


def test_exact_match_is_rank_0():
    """If a query is identical to an indexed vector, it should be the top result."""
    store = EmbeddingStore(dim=DIM)
    known = torch.randn(1, DIM)
    store.add(known, [{"label": "exact_match"}])
    # Add more random vectors
    store.add(torch.randn(20, DIM), [{"label": f"noise_{i}"} for i in range(20)])

    results = store.search(known, k=1)
    assert results[0][0]["metadata"]["label"] == "exact_match"


# ── Persistence ──────────────────────────────────────────────────────────────
def test_save_and_reload():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "store")
        store = make_store()
        store.save(path)
        store2 = EmbeddingStore.load(path)

        assert len(store2) == N
        assert store2.dim == DIM


def test_reload_search_consistency():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "store")
        store = make_store()
        q = torch.randn(1, DIM)
        results_before = store.search(q, k=5)
        store.save(path)
        store2 = EmbeddingStore.load(path)
        results_after = store2.search(q, k=5)

        ids_before = [r["metadata"]["id"] for r in results_before[0]]
        ids_after  = [r["metadata"]["id"] for r in results_after[0]]
        assert ids_before == ids_after, "Search results should be identical after reload"


# ── Numpy fallback ────────────────────────────────────────────────────────────
def test_numpy_index_add_search():
    idx = NumpyIndex(dim=DIM)
    vecs = np.random.randn(50, DIM).astype("float32")
    idx.add(vecs)
    q = np.random.randn(1, DIM).astype("float32")
    dists, indices = idx.search(q, k=5)
    assert dists.shape == (1, 5)
    assert indices.shape == (1, 5)
    assert all(0 <= i < 50 for i in indices[0])


def test_numpy_exact_cosine():
    idx = NumpyIndex(dim=DIM)
    vec = np.random.randn(1, DIM).astype("float32")
    idx.add(vec)
    idx.add(np.random.randn(10, DIM).astype("float32"))
    dists, indices = idx.search(vec, k=1)
    assert indices[0][0] == 0  # exact match at index 0
    assert dists[0][0] < 1e-5  # cosine distance ≈ 0


# ── Edge cases ───────────────────────────────────────────────────────────────
def test_search_empty_store():
    store = EmbeddingStore(dim=DIM)
    q = torch.randn(1, DIM)
    results = store.search(q, k=5)
    assert results == [[]]


def test_k_larger_than_store():
    store = make_store(n=3)
    q = torch.randn(1, DIM)
    results = store.search(q, k=100)
    assert len(results[0]) == 3  # capped at store size


def test_stats():
    store = make_store()
    s = store.stats()
    assert s["num_embeddings"] == N
    assert s["dim"] == DIM


if __name__ == "__main__":
    import traceback

    tests = [
        test_add_and_length,
        test_search_returns_k_results,
        test_search_batch,
        test_search_metadata_keys,
        test_search_ranks_sorted,
        test_exact_match_is_rank_0,
        test_save_and_reload,
        test_reload_search_consistency,
        test_numpy_index_add_search,
        test_numpy_exact_cosine,
        test_search_empty_store,
        test_k_larger_than_store,
        test_stats,
    ]

    passed = failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {fn.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed}/{passed+failed} tests passed")
