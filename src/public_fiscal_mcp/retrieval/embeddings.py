"""Dense embedding backends and vector similarity index with FAISS/NumPy + pure-Python fallback."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from public_fiscal_mcp.retrieval.bm25 import tokenize_regulatory

try:
    import numpy as _np
except ImportError:  # pragma: no cover - exercised when .[retrieval] is absent
    _np = None  # type: ignore[assignment]

try:
    import faiss as _faiss
except ImportError:  # pragma: no cover - exercised when .[retrieval] is absent
    _faiss = None  # type: ignore[assignment]


class Embedder(Protocol):
    """Protocol for text embedding providers used by ``DenseIndex``."""

    @property
    def dimension(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def _signed_hash(feature: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest[:4], "little") % dimension
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return bucket, sign


class HashingEmbedder:
    """Deterministic zero-dependency L2-normalized feature-hashing embedder.

    Combines regulatory tokens (higher weight) with 3-character word n-grams so
    both exact codes and near-match conceptual queries produce useful cosine scores
    in offline and CI environments.
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return f"hashing-{self._dimension}"

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = tokenize_regulatory(text)
        for token in tokens:
            bucket, sign = _signed_hash(f"t:{token}", self._dimension)
            vec[bucket] += sign * 2.0
            if len(token) >= 4 and not token.startswith("200."):
                for i in range(len(token) - 2):
                    ngram = token[i : i + 3]
                    ng_bucket, ng_sign = _signed_hash(f"g:{ngram}", self._dimension)
                    vec[ng_bucket] += ng_sign * 0.5
        return _l2_normalize(vec)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_one(query)


class SentenceTransformerEmbedder:
    """Lazy-loading SentenceTransformers embedder (defaults to ``BAAI/bge-small-en-v1.5``)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self._model_name = model_name
        self._model: Any | None = None
        self._dimension: int | None = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
            dim = self._model.get_sentence_embedding_dimension()
            self._dimension = int(dim) if dim is not None else 384
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._load()
        return self._dimension or 384

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        matrix = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return [[float(x) for x in row] for row in matrix]

    def embed_query(self, query: str) -> list[float]:
        model = self._load()
        vec = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        return [float(x) for x in vec]


class DenseIndex:
    """Inner-product dense index over L2-normalized vectors (FAISS if available, else pure Python)."""

    def __init__(self, vectors: Sequence[Sequence[float]], *, model_name: str = "unknown") -> None:
        self.model_name = model_name
        self._vectors: list[list[float]] = [_l2_normalize([float(x) for x in row]) for row in vectors]
        self._size = len(self._vectors)
        self._dimension = len(self._vectors[0]) if self._size > 0 else 0
        self._faiss_index: Any | None = None

        if self._size > 0 and self._dimension > 0 and _faiss is not None and _np is not None:
            matrix = _np.asarray(self._vectors, dtype="float32")
            index = _faiss.IndexFlatIP(self._dimension)
            index.add(matrix)
            self._faiss_index = index

    @property
    def backend(self) -> str:
        """Return the active dense search backend name."""
        return "faiss" if self._faiss_index is not None else "pure-python"

    @property
    def dimension(self) -> int:
        return self._dimension

    def __len__(self) -> int:
        return self._size

    def search(
        self,
        query_vector: Sequence[float],
        *,
        allowed_indices: set[int] | None = None,
        top_k: int = 10,
    ) -> list[tuple[int, float]]:
        """Return top ``(doc_index, cosine_score)`` pairs clipped to ``>= 0.0``."""
        if self._size == 0 or top_k <= 0 or not query_vector:
            return []

        q_norm = _l2_normalize([float(x) for x in query_vector])
        if self._faiss_index is not None and _np is not None:
            q_mat = _np.asarray([q_norm], dtype="float32")
            search_k = self._size if allowed_indices is not None else min(top_k, self._size)
            scores_arr, idxs_arr = self._faiss_index.search(q_mat, search_k)
            candidates: list[tuple[int, float]] = []
            for raw_idx, raw_score in zip(idxs_arr[0], scores_arr[0], strict=True):
                idx = int(raw_idx)
                if idx < 0:
                    continue
                if allowed_indices is not None and idx not in allowed_indices:
                    continue
                clipped = max(0.0, float(raw_score))
                if clipped > 0.0:
                    candidates.append((idx, clipped))
            candidates.sort(key=lambda item: (-item[1], item[0]))
            return candidates[:top_k]

        py_candidates: list[tuple[int, float]] = []
        for idx, doc_vec in enumerate(self._vectors):
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            dot = sum(a * b for a, b in zip(q_norm, doc_vec, strict=True))
            clipped = max(0.0, dot)
            if clipped > 0.0:
                py_candidates.append((idx, clipped))
        py_candidates.sort(key=lambda item: (-item[1], item[0]))
        return py_candidates[:top_k]

    def save(self, index_dir: Path) -> None:
        """Persist the dense index metadata and vectors to ``index_dir``."""
        index_dir.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "model_name": self.model_name,
            "dimension": self._dimension,
            "size": self._size,
            "vectors_file": "vectors.json",
        }
        if _np is not None and self._size > 0:
            _np.save(index_dir / "vectors.npy", _np.asarray(self._vectors, dtype="float32"))
            meta["vectors_npy"] = "vectors.npy"
        if _faiss is not None and self._faiss_index is not None:
            _faiss.write_index(self._faiss_index, str(index_dir / "index.faiss"))
            meta["faiss_file"] = "index.faiss"

        (index_dir / "vectors.json").write_text(json.dumps(self._vectors), encoding="utf-8")
        (index_dir / "dense_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, index_dir: Path) -> DenseIndex:
        """Load a previously saved ``DenseIndex`` from ``index_dir``."""
        meta_path = index_dir / "dense_meta.json"
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        model_name = str(meta.get("model_name", "unknown"))

        npy_name = meta.get("vectors_npy")
        if _np is not None and isinstance(npy_name, str) and (index_dir / npy_name).exists():
            arr = _np.load(index_dir / npy_name)
            vectors: list[list[float]] = [[float(x) for x in row] for row in arr]
        else:
            vectors = json.loads((index_dir / str(meta["vectors_file"])).read_text(encoding="utf-8"))

        return cls(vectors, model_name=model_name)
