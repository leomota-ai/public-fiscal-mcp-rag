"""Transport-agnostic, LLM-free MCP tool service layer for Public Fiscal MCP-RAG.

Both the official ``mcp`` SDK server (Phase 3) and the Gradio ZeroGPU demo/MCP
interface (Phase 4) call :class:`FiscalMCPService` directly so retrieval,
exact citation construction, cross-reference resolution, and explicit
abstention behave identically across every channel.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from public_fiscal_mcp.corpus.manifest import load_manifest
from public_fiscal_mcp.engine.answer_engine import AbstentionConfig, check_retrieval_sufficiency
from public_fiscal_mcp.engine.citations import build_citation_ref
from public_fiscal_mcp.retrieval.embeddings import (
    Embedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
)
from public_fiscal_mcp.retrieval.filters import MetadataFilter, filter_to_dict
from public_fiscal_mcp.retrieval.hybrid import HybridRetriever, RetrievedChunk, load_corpus_chunks
from public_fiscal_mcp.schemas import (
    DEFAULT_SCOPE_DISCLAIMER,
    AnswerStatus,
    CitationRef,
    CorpusManifest,
    CorpusModule,
    RegulatoryChunk,
    SourceDocumentId,
)

logger = logging.getLogger(__name__)


class PassageEvidence(BaseModel):
    """Single retrieved or cross-referenced federal passage with verifiable citation."""

    model_config = ConfigDict(frozen=True)

    citation: CitationRef
    breadcrumb: str
    text: str
    rrf_score: float | None = None
    bm25_score: float | None = None
    dense_score: float | None = None


class SearchGuidanceResult(BaseModel):
    """Structured output for ``search_fiscal_guidance``."""

    model_config = ConfigDict(frozen=True)

    query: str
    status: AnswerStatus
    passages: list[PassageEvidence] = Field(default_factory=list)
    citations: list[CitationRef] = Field(default_factory=list)
    cross_references_resolved: list[PassageEvidence] = Field(default_factory=list)
    abstention_reason: str | None = None
    applied_filters: dict[str, str | int | bool] = Field(default_factory=dict)
    corpus_versions_used: dict[str, str] = Field(default_factory=dict)
    scope_disclaimer: str = DEFAULT_SCOPE_DISCLAIMER


class CFRSectionResult(BaseModel):
    """Structured output for ``lookup_cfr_section``."""

    model_config = ConfigDict(frozen=True)

    section_id: str
    status: AnswerStatus
    passages: list[PassageEvidence] = Field(default_factory=list)
    citations: list[CitationRef] = Field(default_factory=list)
    cross_references_resolved: list[PassageEvidence] = Field(default_factory=list)
    abstention_reason: str | None = None
    corpus_versions_used: dict[str, str] = Field(default_factory=dict)
    scope_disclaimer: str = DEFAULT_SCOPE_DISCLAIMER


class IPEDSDefinitionResult(BaseModel):
    """Structured output for ``lookup_ipeds_definition``."""

    model_config = ConfigDict(frozen=True)

    variable_or_term: str
    fiscal_year: int | None = None
    match_type: Literal["exact_variable", "semantic_search", "none"]
    status: AnswerStatus
    passages: list[PassageEvidence] = Field(default_factory=list)
    citations: list[CitationRef] = Field(default_factory=list)
    abstention_reason: str | None = None
    corpus_versions_used: dict[str, str] = Field(default_factory=dict)
    scope_disclaimer: str = DEFAULT_SCOPE_DISCLAIMER


class RuleComparisonSide(BaseModel):
    """One side of a side-by-side regulatory comparison."""

    model_config = ConfigDict(frozen=True)

    source_doc: str
    fiscal_year: int | None = None
    status: AnswerStatus
    passages: list[PassageEvidence] = Field(default_factory=list)
    citations: list[CitationRef] = Field(default_factory=list)
    cross_references_resolved: list[PassageEvidence] = Field(default_factory=list)
    abstention_reason: str | None = None


class CompareRulesResult(BaseModel):
    """Structured output for ``compare_rules``."""

    model_config = ConfigDict(frozen=True)

    topic: str
    status: AnswerStatus
    side_a: RuleComparisonSide
    side_b: RuleComparisonSide
    corpus_versions_used: dict[str, str] = Field(default_factory=dict)
    scope_disclaimer: str = DEFAULT_SCOPE_DISCLAIMER


class CorpusSourceSummary(BaseModel):
    """Provenance summary for a single indexed federal source."""

    model_config = ConfigDict(frozen=True)

    source_doc: str
    title: str
    issuing_agency: str
    module: str
    version_label: str
    effective_date: str | None = None
    retrieved_at: str | None = None
    chunk_count: int
    sha256: str | None = None
    source_url: str | None = None
    public_domain_basis: str = "17 U.S.C. § 105"


class CorpusSourcesResult(BaseModel):
    """Structured output for ``list_corpus_sources``."""

    model_config = ConfigDict(frozen=True)

    total_chunks: int
    sources: list[CorpusSourceSummary] = Field(default_factory=list)
    bm25_backend: str
    dense_backend: str
    scope_disclaimer: str = DEFAULT_SCOPE_DISCLAIMER


def _parse_module(raw: str | None) -> CorpusModule | None:
    if raw is None or not raw.strip():
        return None
    normalized = raw.strip().lower()
    try:
        return CorpusModule(normalized)
    except ValueError as exc:
        valid = ", ".join(m.value for m in CorpusModule)
        raise ValueError(f"Invalid module '{raw}'. Valid values: {valid}.") from exc


def _parse_source_doc(raw: str | None) -> SourceDocumentId | None:
    if raw is None or not raw.strip():
        return None
    normalized = raw.strip().lower()
    try:
        return SourceDocumentId(normalized)
    except ValueError as exc:
        valid = ", ".join(s.value for s in SourceDocumentId)
        raise ValueError(f"Invalid source_doc '{raw}'. Valid values: {valid}.") from exc


def _clamp_int(value: int, *, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def _to_passage(item: RetrievedChunk) -> PassageEvidence:
    citation = build_citation_ref(item.chunk, retrieval_score=item.rrf_score)
    return PassageEvidence(
        citation=citation,
        breadcrumb=item.chunk.metadata.breadcrumb,
        text=item.chunk.text,
        rrf_score=item.rrf_score,
        bm25_score=item.bm25_score,
        dense_score=item.dense_score,
    )


def _chunk_to_passage(chunk: RegulatoryChunk) -> PassageEvidence:
    citation = build_citation_ref(chunk, retrieval_score=None)
    return PassageEvidence(
        citation=citation,
        breadcrumb=chunk.metadata.breadcrumb,
        text=chunk.text,
    )


def _collect_versions(
    chunks: Sequence[RegulatoryChunk],
    fallback: dict[str, str],
) -> dict[str, str]:
    versions: dict[str, str] = {}
    for chunk in chunks:
        key = chunk.metadata.source_doc.value
        if key not in versions:
            versions[key] = chunk.metadata.version_label
    return versions or dict(fallback)


class FiscalMCPService:
    """LLM-free, citation-grounded tool service backing MCP and web demo channels."""

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        manifest: CorpusManifest | None = None,
        abstention_config: AbstentionConfig | None = None,
    ) -> None:
        self._retriever = retriever
        self._manifest = manifest
        self._abstention_config = abstention_config or AbstentionConfig()

    @property
    def retriever(self) -> HybridRetriever:
        """Underlying :class:`HybridRetriever` instance."""
        return self._retriever

    @property
    def total_chunks(self) -> int:
        """Total number of indexed federal chunks."""
        return len(self._retriever.chunks)

    def search_fiscal_guidance(
        self,
        query: str,
        *,
        module: str | None = None,
        source_doc: str | None = None,
        gasb_only: bool | None = None,
        fiscal_year: int | None = None,
        top_k: int = 5,
    ) -> SearchGuidanceResult:
        """Run strictly filtered hybrid search with citation metadata and abstention checks."""
        parsed_module = _parse_module(module)
        parsed_source = _parse_source_doc(source_doc)
        safe_top_k = _clamp_int(top_k, minimum=1, maximum=20)
        flt = MetadataFilter(
            module=parsed_module,
            source_doc=parsed_source,
            gasb_applicable=True if gasb_only else None,
            fiscal_year=fiscal_year,
        )
        has_filter = any(
            v is not None for v in (parsed_module, parsed_source, flt.gasb_applicable, fiscal_year)
        )
        active_filter = flt if has_filter else None
        applied = filter_to_dict(active_filter)

        retrieved = self._retriever.search(query, filters=active_filter, top_k=safe_top_k)
        versions = _collect_versions(
            [item.chunk for item in retrieved],
            self._retriever.corpus_versions(),
        )
        insufficient = check_retrieval_sufficiency(query, retrieved, self._abstention_config)
        if insufficient is not None:
            return SearchGuidanceResult(
                query=query,
                status=AnswerStatus.ABSTAINED,
                abstention_reason=insufficient,
                applied_filters=applied,
                corpus_versions_used=versions,
            )

        passages = [_to_passage(item) for item in retrieved]
        cross_refs = self._retriever.resolve_cross_references(
            [item.chunk for item in retrieved],
            max_refs=3,
        )
        cross_passages = [_chunk_to_passage(ref_chunk) for _, ref_chunk in cross_refs]
        for _, ref_chunk in cross_refs:
            key = ref_chunk.metadata.source_doc.value
            if key not in versions:
                versions[key] = ref_chunk.metadata.version_label

        citations = [p.citation for p in passages]
        seen_chunk_ids = {c.chunk_id for c in citations}
        for cp in cross_passages:
            if cp.citation.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(cp.citation.chunk_id)
                citations.append(cp.citation)

        return SearchGuidanceResult(
            query=query,
            status=AnswerStatus.GROUNDED,
            passages=passages,
            citations=citations,
            cross_references_resolved=cross_passages,
            applied_filters=applied,
            corpus_versions_used=versions,
        )

    def lookup_cfr_section(
        self,
        section_id: str,
        *,
        include_cross_references: bool = True,
    ) -> CFRSectionResult:
        """Exact lookup for a 2 CFR Part 200 section or subsection."""
        matches = self._retriever.lookup_cfr_section(section_id)
        if not matches:
            return CFRSectionResult(
                section_id=section_id,
                status=AnswerStatus.ABSTAINED,
                abstention_reason=f"No indexed 2 CFR Part 200 section matched '{section_id}'.",
                corpus_versions_used=self._retriever.corpus_versions(),
            )

        passages = [_chunk_to_passage(chunk) for chunk in matches]
        versions = _collect_versions(matches, self._retriever.corpus_versions())
        cross_passages: list[PassageEvidence] = []
        if include_cross_references:
            resolved = self._retriever.resolve_cross_references(matches, max_refs=4)
            cross_passages = [_chunk_to_passage(ref_chunk) for _, ref_chunk in resolved]
            for _, ref_chunk in resolved:
                key = ref_chunk.metadata.source_doc.value
                if key not in versions:
                    versions[key] = ref_chunk.metadata.version_label

        citations = [p.citation for p in passages]
        seen_chunk_ids = {c.chunk_id for c in citations}
        for cp in cross_passages:
            if cp.citation.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(cp.citation.chunk_id)
                citations.append(cp.citation)

        return CFRSectionResult(
            section_id=section_id,
            status=AnswerStatus.GROUNDED,
            passages=passages,
            citations=citations,
            cross_references_resolved=cross_passages,
            corpus_versions_used=versions,
        )

    def lookup_ipeds_definition(
        self,
        variable_or_term: str,
        *,
        fiscal_year: int | None = None,
        top_k: int = 5,
    ) -> IPEDSDefinitionResult:
        """Look up an IPEDS variable code exactly first, then fall back to higher-ed search."""
        safe_top_k = _clamp_int(top_k, minimum=1, maximum=20)
        retrieved = self._retriever.lookup_ipeds_definition(
            variable_or_term,
            fiscal_year=fiscal_year,
            top_k=safe_top_k,
        )
        versions = _collect_versions(
            [item.chunk for item in retrieved],
            self._retriever.corpus_versions(),
        )
        if not retrieved:
            return IPEDSDefinitionResult(
                variable_or_term=variable_or_term,
                fiscal_year=fiscal_year,
                match_type="none",
                status=AnswerStatus.ABSTAINED,
                abstention_reason=(
                    f"No indexed IPEDS/GASB definition matched '{variable_or_term}'"
                    + (f" for FY{fiscal_year}." if fiscal_year is not None else ".")
                ),
                corpus_versions_used=versions,
            )

        cleaned_lower = variable_or_term.strip().lower()
        top = retrieved[0]
        is_exact = (
            top.rrf_score == 1.0
            and top.bm25_score is None
            and top.dense_score is None
            and (top.chunk.metadata.hierarchy.variable_code or "").lower() == cleaned_lower
        )
        if is_exact:
            passages = [_to_passage(item) for item in retrieved]
            return IPEDSDefinitionResult(
                variable_or_term=variable_or_term,
                fiscal_year=fiscal_year,
                match_type="exact_variable",
                status=AnswerStatus.GROUNDED,
                passages=passages,
                citations=[p.citation for p in passages],
                corpus_versions_used=versions,
            )

        insufficient = check_retrieval_sufficiency(
            variable_or_term,
            retrieved,
            self._abstention_config,
        )
        if insufficient is not None:
            return IPEDSDefinitionResult(
                variable_or_term=variable_or_term,
                fiscal_year=fiscal_year,
                match_type="none",
                status=AnswerStatus.ABSTAINED,
                abstention_reason=insufficient,
                corpus_versions_used=versions,
            )

        passages = [_to_passage(item) for item in retrieved]
        return IPEDSDefinitionResult(
            variable_or_term=variable_or_term,
            fiscal_year=fiscal_year,
            match_type="semantic_search",
            status=AnswerStatus.GROUNDED,
            passages=passages,
            citations=[p.citation for p in passages],
            corpus_versions_used=versions,
        )

    def _retrieve_comparison_side(
        self,
        topic: str,
        source_doc: SourceDocumentId,
        *,
        fiscal_year: int | None,
        top_k_per_side: int,
    ) -> tuple[RuleComparisonSide, dict[str, str]]:
        flt = MetadataFilter(source_doc=source_doc, fiscal_year=fiscal_year)
        retrieved = self._retriever.search(topic, filters=flt, top_k=top_k_per_side)
        versions = _collect_versions([item.chunk for item in retrieved], {})
        insufficient = check_retrieval_sufficiency(topic, retrieved, self._abstention_config)
        if insufficient is not None:
            return (
                RuleComparisonSide(
                    source_doc=source_doc.value,
                    fiscal_year=fiscal_year,
                    status=AnswerStatus.ABSTAINED,
                    abstention_reason=insufficient,
                ),
                versions,
            )

        passages = [_to_passage(item) for item in retrieved]
        cross_refs = self._retriever.resolve_cross_references(
            [item.chunk for item in retrieved],
            max_refs=2,
        )
        cross_passages = [_chunk_to_passage(ref_chunk) for _, ref_chunk in cross_refs]
        for _, ref_chunk in cross_refs:
            key = ref_chunk.metadata.source_doc.value
            if key not in versions:
                versions[key] = ref_chunk.metadata.version_label

        citations = [p.citation for p in passages]
        seen_ids = {c.chunk_id for c in citations}
        for cp in cross_passages:
            if cp.citation.chunk_id not in seen_ids:
                seen_ids.add(cp.citation.chunk_id)
                citations.append(cp.citation)

        return (
            RuleComparisonSide(
                source_doc=source_doc.value,
                fiscal_year=fiscal_year,
                status=AnswerStatus.GROUNDED,
                passages=passages,
                citations=citations,
                cross_references_resolved=cross_passages,
            ),
            versions,
        )

    def compare_rules(
        self,
        topic: str,
        source_a: str,
        source_b: str,
        *,
        fiscal_year_a: int | None = None,
        fiscal_year_b: int | None = None,
        top_k_per_side: int = 3,
    ) -> CompareRulesResult:
        """Retrieve side-by-side regulatory evidence from two federal sources or fiscal years."""
        parsed_a = _parse_source_doc(source_a)
        parsed_b = _parse_source_doc(source_b)
        if parsed_a is None:
            raise ValueError("source_a must be a non-empty valid source_doc identifier.")
        if parsed_b is None:
            raise ValueError("source_b must be a non-empty valid source_doc identifier.")
        safe_top_k = _clamp_int(top_k_per_side, minimum=1, maximum=10)

        side_a, versions_a = self._retrieve_comparison_side(
            topic,
            parsed_a,
            fiscal_year=fiscal_year_a,
            top_k_per_side=safe_top_k,
        )
        side_b, versions_b = self._retrieve_comparison_side(
            topic,
            parsed_b,
            fiscal_year=fiscal_year_b,
            top_k_per_side=safe_top_k,
        )

        grounded_count = int(side_a.status == AnswerStatus.GROUNDED) + int(
            side_b.status == AnswerStatus.GROUNDED
        )
        if grounded_count == 2:
            overall = AnswerStatus.GROUNDED
        elif grounded_count == 1:
            overall = AnswerStatus.PARTIAL
        else:
            overall = AnswerStatus.ABSTAINED

        merged_versions = {**versions_a, **versions_b}
        if not merged_versions:
            merged_versions = self._retriever.corpus_versions()

        return CompareRulesResult(
            topic=topic,
            status=overall,
            side_a=side_a,
            side_b=side_b,
            corpus_versions_used=merged_versions,
        )

    def list_corpus_sources(self) -> CorpusSourcesResult:
        """Return full provenance metadata for every indexed federal source."""
        if self._manifest is not None:
            summaries = [
                CorpusSourceSummary(
                    source_doc=record.source_doc.value,
                    title=record.title,
                    issuing_agency=record.issuing_agency,
                    module=record.module.value,
                    version_label=record.version_label,
                    effective_date=record.effective_date.isoformat()
                    if record.effective_date
                    else None,
                    retrieved_at=record.retrieved_at.isoformat(),
                    chunk_count=record.chunk_count,
                    sha256=record.sha256,
                    source_url=str(record.official_url),
                    public_domain_basis=record.public_domain_basis,
                )
                for record in sorted(
                    self._manifest.sources,
                    key=lambda r: (r.module.value, r.source_doc.value),
                )
            ]
        else:
            grouped: dict[SourceDocumentId, list[RegulatoryChunk]] = defaultdict(list)
            for chunk in self._retriever.chunks:
                grouped[chunk.metadata.source_doc].append(chunk)
            summaries = []
            for source_id in sorted(grouped, key=lambda s: s.value):
                sample_chunks = grouped[source_id]
                meta = sample_chunks[0].metadata
                summaries.append(
                    CorpusSourceSummary(
                        source_doc=source_id.value,
                        title=source_id.value.replace("_", " ").title(),
                        issuing_agency="U.S. Federal Government",
                        module=meta.module.value,
                        version_label=meta.version_label,
                        effective_date=meta.effective_date.isoformat()
                        if meta.effective_date
                        else None,
                        retrieved_at=None,
                        chunk_count=len(sample_chunks),
                        sha256=None,
                        source_url=str(meta.source_url),
                        public_domain_basis="17 U.S.C. § 105",
                    )
                )

        return CorpusSourcesResult(
            total_chunks=self.total_chunks,
            sources=summaries,
            bm25_backend=self._retriever.bm25_backend,
            dense_backend=self._retriever.dense_backend,
        )


def load_service_from_data_dir(
    data_dir: Path,
    *,
    embedder_kind: Literal["hashing", "sentence-transformers"] = "sentence-transformers",
    embedding_model: str = "BAAI/bge-small-en-v1.5",
) -> FiscalMCPService:
    """Build a :class:`FiscalMCPService` from ``data/processed`` and ``data/corpus/manifest.json``."""
    processed_dir = data_dir / "processed"
    chunks = load_corpus_chunks(processed_dir)
    manifest_path = data_dir / "corpus" / "manifest.json"
    manifest = load_manifest(manifest_path) if manifest_path.exists() else None

    embedder: Embedder
    if embedder_kind == "sentence-transformers":
        try:
            embedder = SentenceTransformerEmbedder(model_name=embedding_model)
        except Exception as exc:
            logger.warning(
                "Could not initialize SentenceTransformerEmbedder (%s); falling back to HashingEmbedder.",
                exc,
            )
            embedder = HashingEmbedder()
    else:
        embedder = HashingEmbedder()

    retriever = HybridRetriever(chunks, embedder=embedder)
    return FiscalMCPService(retriever, manifest=manifest)
