"""Regulatory-aware tokenization and Okapi BM25 lexical index."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from public_fiscal_mcp.schemas import RegulatoryChunk

try:
    from rank_bm25 import BM25Okapi as _RankBM25Okapi
except ImportError:  # pragma: no cover - exercised when .[retrieval] is absent
    _RankBM25Okapi = None

_TOKEN_RE = re.compile(
    r"200\.\d+[a-z]?(?:\([a-z0-9]+\))*"  # CFR section/subsection e.g. 200.414(f)
    r"|f&a"  # Facilities & Administration acronym
    r"|[a-z0-9]+(?:-[a-z0-9]+)*",  # IPEDS codes (f1a01), hyphenated terms, words, numbers
    re.IGNORECASE,
)


_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "in",
        "for",
        "to",
        "on",
        "at",
        "by",
        "from",
        "with",
        "as",
        "and",
        "or",
        "but",
        "if",
        "not",
        "no",
        "it",
        "its",
        "that",
        "this",
        "these",
        "those",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "why",
        "how",
        "do",
        "does",
        "did",
        "can",
        "could",
        "may",
        "might",
        "shall",
        "should",
        "will",
        "would",
        "under",
        "about",
        "into",
        "over",
        "after",
        "before",
        "between",
        "during",
        "through",
    }
)


def tokenize_regulatory(text: str) -> list[str]:
    """Tokenize regulatory text while preserving CFR citations, F&A, and IPEDS codes.

    For subsection references like ``200.414(f)``, both ``200.414(f)`` and the
    base section ``200.414`` are emitted so both exact and section-level queries match.
    """
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        tokens.append(tok)
        if tok.startswith("200.") and "(" in tok:
            base = tok.split("(", 1)[0]
            tokens.append(base)
    return tokens


def content_tokens(text: str) -> set[str]:
    """Return unique non-stopword regulatory tokens for lexical coverage checks."""
    return {tok for tok in tokenize_regulatory(text) if tok not in _STOPWORDS}


def chunk_index_text(chunk: RegulatoryChunk) -> str:
    """Build the searchable text representation for a regulatory chunk."""
    return f"{chunk.metadata.citation_label} {chunk.metadata.breadcrumb} {chunk.text}"


class _PurePythonBM25:
    """Zero-dependency Okapi BM25 fallback matching CI environments without .[retrieval]."""

    def __init__(
        self,
        corpus_tokens: Sequence[list[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        self.doc_lens: list[int] = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / self.corpus_size if self.corpus_size else 0.0

        df: Counter[str] = Counter()
        for freqs in self.doc_freqs:
            for term in freqs:
                df[term] += 1

        self.idf: dict[str, float] = {}
        for term, freq in df.items():
            # Standard Okapi BM25 smoothed IDF (always positive for small corpora)
            self.idf[term] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def get_scores(self, query_tokens: Sequence[str]) -> list[float]:
        scores = [0.0] * self.corpus_size
        if self.corpus_size == 0 or not query_tokens:
            return scores
        avgdl = self.avgdl or 1.0
        for q_term in query_tokens:
            idf = self.idf.get(q_term)
            if idf is None:
                continue
            for idx, freqs in enumerate(self.doc_freqs):
                tf = freqs.get(q_term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * (self.doc_lens[idx] / avgdl))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


class BM25Index:
    """BM25 lexical index backed by ``rank-bm25`` when installed or pure Python otherwise."""

    def __init__(self, chunks: Sequence[RegulatoryChunk]) -> None:
        self._corpus_tokens: list[list[str]] = [
            tokenize_regulatory(chunk_index_text(chunk)) for chunk in chunks
        ]
        self._size = len(chunks)
        self._use_rank_bm25 = _RankBM25Okapi is not None and self._size > 0
        self._rank_model = _RankBM25Okapi(self._corpus_tokens) if self._use_rank_bm25 else None
        self._py_model = _PurePythonBM25(self._corpus_tokens) if not self._use_rank_bm25 else None

    @property
    def backend(self) -> str:
        """Return the active BM25 implementation name."""
        return "rank-bm25" if self._use_rank_bm25 else "pure-python"

    def search(
        self,
        query: str,
        *,
        allowed_indices: set[int] | None = None,
        top_k: int = 10,
    ) -> list[tuple[int, float]]:
        """Return top ``(doc_index, score)`` pairs with ``score > 0`` sorted by ``(-score, idx)``."""
        if self._size == 0 or top_k <= 0:
            return []
        query_tokens = tokenize_regulatory(query)
        if not query_tokens:
            return []

        if self._rank_model is not None:
            raw_scores = [float(s) for s in self._rank_model.get_scores(query_tokens)]
        elif self._py_model is not None:
            raw_scores = self._py_model.get_scores(query_tokens)
        else:  # pragma: no cover
            return []

        candidates: list[tuple[int, float]] = []
        for idx, score in enumerate(raw_scores):
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            if score > 0.0:
                candidates.append((idx, score))

        candidates.sort(key=lambda item: (-item[1], item[0]))
        return candidates[:top_k]
