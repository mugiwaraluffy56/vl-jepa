"""
EmbeddingStore: persistent vector database for VL-JEPA embeddings.

Backends:
  - FAISS (FlatL2 / IVFFlat / HNSWFlat) when `faiss` is installed
  - NumPy brute-force cosine similarity as fallback

API:
    store = EmbeddingStore(dim=256)
    store.add(embeddings, metadata_list)
    results = store.search(query_vector, k=10)
    store.save("my_index")
    store2 = EmbeddingStore.load("my_index")
"""
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# FAISS wrapper
# ---------------------------------------------------------------------------
class FAISSIndex:
    def __init__(self, dim: int, index_type: str = "FlatL2", nlist: int = 100):
        import faiss  # type: ignore
        self.dim = dim
        self.index_type = index_type
        if index_type == "FlatL2":
            self.index = faiss.IndexFlatL2(dim)
        elif index_type == "FlatIP":
            self.index = faiss.IndexFlatIP(dim)
        elif index_type == "IVFFlat":
            quantiser = faiss.IndexFlatL2(dim)
            self.index = faiss.IndexIVFFlat(quantiser, dim, nlist)
            self._needs_train = True
        elif index_type == "HNSW":
            self.index = faiss.IndexHNSWFlat(dim, 32)
        else:
            raise ValueError(f"Unknown index_type: {index_type}")
        self._needs_train = getattr(self, "_needs_train", False)

    def train(self, vectors: np.ndarray):
        if self._needs_train and not self.index.is_trained:
            self.index.train(vectors)

    def add(self, vectors: np.ndarray):
        self.index.add(vectors)

    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        distances, indices = self.index.search(query, k)
        return distances, indices

    def save(self, path: str):
        import faiss
        faiss.write_index(self.index, path)

    @classmethod
    def load(cls, path: str, dim: int, index_type: str = "FlatL2") -> "FAISSIndex":
        import faiss
        obj = cls.__new__(cls)
        obj.dim = dim
        obj.index_type = index_type
        obj.index = faiss.read_index(path)
        obj._needs_train = False
        return obj


# ---------------------------------------------------------------------------
# NumPy fallback index
# ---------------------------------------------------------------------------
class NumpyIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._vectors: Optional[np.ndarray] = None

    def train(self, vectors: np.ndarray):
        pass

    def add(self, vectors: np.ndarray):
        if self._vectors is None:
            self._vectors = vectors.copy()
        else:
            self._vectors = np.concatenate([self._vectors, vectors], axis=0)

    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        if self._vectors is None or len(self._vectors) == 0:
            return np.empty((len(query), 0), dtype="float32"), np.empty((len(query), 0), dtype="int64")
        # Cosine similarity
        q_norm = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-8)
        v_norm = self._vectors / (np.linalg.norm(self._vectors, axis=1, keepdims=True) + 1e-8)
        sims = q_norm @ v_norm.T     # (Q, N)
        k = min(k, sims.shape[1])
        idx = np.argsort(-sims, axis=1)[:, :k]
        dists = 1.0 - np.take_along_axis(sims, idx, axis=1)
        return dists.astype("float32"), idx.astype("int64")

    def save(self, path: str):
        np.save(path + ".npy", self._vectors if self._vectors is not None else np.empty((0, self.dim), dtype="float32"))

    @classmethod
    def load(cls, path: str, dim: int) -> "NumpyIndex":
        obj = cls(dim)
        arr_path = path + ".npy"
        if os.path.exists(arr_path):
            obj._vectors = np.load(arr_path)
        return obj


# ---------------------------------------------------------------------------
# EmbeddingStore
# ---------------------------------------------------------------------------
class EmbeddingStore:
    """
    Persistent embedding store backed by FAISS (or NumPy fallback).

    Usage:
        store = EmbeddingStore(dim=256)
        store.add(embeddings_tensor, [{"id": 0, "caption": "..."}, ...])
        results = store.search(query_tensor, k=5)
        store.save("my_store")
        store = EmbeddingStore.load("my_store")
    """

    def __init__(
        self,
        dim: int = 256,
        index_type: str = "FlatL2",
        nlist: int = 100,
        nprobe: int = 10,
    ):
        self.dim = dim
        self.index_type = index_type
        self._metadata: List[Dict[str, Any]] = []

        try:
            self._index = FAISSIndex(dim, index_type, nlist)
            if index_type == "IVFFlat":
                import faiss
                self._index.index.nprobe = nprobe
            self._backend = "faiss"
        except ImportError:
            self._index = NumpyIndex(dim)
            self._backend = "numpy"

    # ------------------------------------------------------------------
    def _to_numpy(self, x: Any) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().float().numpy()
        x = np.asarray(x, dtype="float32")
        if x.ndim == 1:
            x = x[np.newaxis, :]
        return np.ascontiguousarray(x)

    # ------------------------------------------------------------------
    def add(self, embeddings: Any, metadata: Optional[List[Dict[str, Any]]] = None):
        """
        Add embeddings to the store.

        Args:
            embeddings: (N, dim) torch.Tensor or np.ndarray
            metadata:   list of N dicts (e.g. image paths, captions)
        """
        vecs = self._to_numpy(embeddings)
        N = len(vecs)
        self._index.train(vecs)
        self._index.add(vecs)
        if metadata is None:
            metadata = [{"idx": len(self._metadata) + i} for i in range(N)]
        assert len(metadata) == N, "metadata length must match number of embeddings"
        self._metadata.extend(metadata)

    def search(
        self, query: Any, k: int = 10
    ) -> List[List[Dict[str, Any]]]:
        """
        Search for the k nearest neighbours.

        Args:
            query: (Q, dim) or (dim,) tensor/array
            k:     number of results per query

        Returns:
            List of Q result lists; each result list contains k dicts:
              {"rank": int, "distance": float, "metadata": dict}
        """
        q = self._to_numpy(query)
        distances, indices = self._index.search(q, k)
        results = []
        for dists_row, idx_row in zip(distances, indices):
            row = []
            for rank, (dist, idx) in enumerate(zip(dists_row, idx_row)):
                if 0 <= idx < len(self._metadata):
                    row.append({"rank": rank, "distance": float(dist), "metadata": self._metadata[idx]})
            results.append(row)
        return results

    def __len__(self) -> int:
        return len(self._metadata)

    # ------------------------------------------------------------------
    def save(self, path: str):
        """
        Save index and metadata to disk.
          <path>.faiss (or <path>.npy) — vector index
          <path>.meta.json             — metadata
        """
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if self._backend == "faiss":
            self._index.save(path + ".faiss")
        else:
            self._index.save(path)
        with open(path + ".meta.json", "w") as f:
            json.dump({"dim": self.dim, "index_type": self.index_type,
                       "metadata": self._metadata}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "EmbeddingStore":
        meta_path = path + ".meta.json"
        with open(meta_path) as f:
            info = json.load(f)
        store = cls.__new__(cls)
        store.dim = info["dim"]
        store.index_type = info.get("index_type", "FlatL2")
        store._metadata = info["metadata"]
        try:
            faiss_path = path + ".faiss"
            if os.path.exists(faiss_path):
                store._index = FAISSIndex.load(faiss_path, store.dim, store.index_type)
                store._backend = "faiss"
            else:
                raise FileNotFoundError
        except Exception:
            store._index = NumpyIndex.load(path, store.dim)
            store._backend = "numpy"
        return store

    def stats(self) -> Dict[str, Any]:
        return {
            "backend": self._backend,
            "index_type": self.index_type,
            "num_embeddings": len(self._metadata),
            "dim": self.dim,
        }
