"""Citation-grounded answer engine with cross-reference resolution and explicit abstention."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from public_fiscal_mcp.engine.citations import (
    build_citation_ref,
    format_evidence_context,
    validate_inline_citations,
)
from public_fiscal_mcp.engine.providers import (
    ExtractiveFallbackProvider,
    LLMMessage,
    LLMProvider,
)
from public_fiscal_mcp.retrieval.bm25 import chunk_index_text, content_tokens
from public_fiscal_mcp.retrieval.filters import MetadataFilter, filter_to_dict
from public_fiscal_mcp.retrieval.hybrid import HybridRetriever, RetrievedChunk
from public_fiscal_mcp.schemas import (
    DEFAULT_ABSTENTION_MESSAGE,
    AnswerStatus,
    CitationRef,
    GroundedAnswer,
    RegulatoryChunk,
)

SYSTEM_PROMPT = (
    "You are a U.S. federal fiscal governance and public higher-education compliance assistant. "
    "Answer the user's question strictly using ONLY the provided official federal excerpts "
    "(17 U.S.C. § 105). For every factual claim, include the exact inline bracketed citation label "
    "provided with that excerpt (for example, [2 CFR § 200.414(f)] or "
    "[IPEDS Finance Dictionary, GASB F1A, FY2023, F1A01]). Never invent, alter, or guess a "
    "citation. If the provided excerpts do not contain sufficient evidence to answer the question "
    f"reliably, respond verbatim with: {DEFAULT_ABSTENTION_MESSAGE}"
)


class AbstentionConfig(BaseModel):
    """Thresholds controlling explicit abstention before invoking synthesis."""

    model_config = ConfigDict(frozen=True)

    min_rrf_score: float = Field(default=0.012, ge=0.0)
    min_bm25_score: float = Field(default=0.5, ge=0.0)
    min_dense_score: float = Field(default=0.25, ge=0.0)
    min_query_term_coverage: float = Field(default=0.4, ge=0.0, le=1.0)


def check_retrieval_sufficiency(
    query: str,
    retrieved: Sequence[RetrievedChunk],
    config: AbstentionConfig,
) -> str | None:
    """Return an abstention reason if retrieved passages do not meet ``config`` thresholds."""
    if not retrieved:
        return "No matching passages found in the indexed federal corpus for the query and filters."

    top = retrieved[0]
    if top.rrf_score < config.min_rrf_score:
        return (
            f"Top RRF score ({top.rrf_score:.4f}) is below minimum threshold "
            f"({config.min_rrf_score:.4f})."
        )

    bm25_ok = top.bm25_score is not None and top.bm25_score >= config.min_bm25_score
    dense_ok = top.dense_score is not None and top.dense_score >= config.min_dense_score
    if not bm25_ok and not dense_ok:
        return (
            f"Both BM25 score ({top.bm25_score}) and dense score ({top.dense_score}) "
            "are below minimum evidence thresholds."
        )

    q_terms = content_tokens(query)
    if q_terms and config.min_query_term_coverage > 0.0:
        doc_terms = content_tokens(chunk_index_text(top.chunk))
        coverage = len(q_terms & doc_terms) / len(q_terms)
        if coverage < config.min_query_term_coverage:
            return (
                f"Query content-term coverage ({coverage:.2f}) in top passage is below "
                f"minimum threshold ({config.min_query_term_coverage:.2f})."
            )
    return None


def _summarize_extractive(
    retrieved: Sequence[RetrievedChunk],
    cross_refs: Sequence[tuple[str, RegulatoryChunk]],
    *,
    max_passages: int = 3,
) -> str:
    lines: list[str] = ["Based on the indexed U.S. federal sources:"]
    for item in retrieved[:max_passages]:
        snippet = " ".join(item.chunk.text.split())
        if len(snippet) > 420:
            cutoff = snippet.rfind(" ", 0, 419)
            snippet = snippet[: cutoff if cutoff > 200 else 419].rstrip(" ,;:") + "…"
        lines.append(f"- {snippet} {item.chunk.metadata.citation_label}")

    if cross_refs:
        ref_labels = ", ".join(chunk.metadata.citation_label for _, chunk in cross_refs)
        lines.append(f"\nResolved cross-references: {ref_labels}.")

    return "\n".join(lines)


class AnswerEngine:
    """Grounded RAG answer engine enforcing inline citations and explicit abstention."""

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        provider: LLMProvider | None = None,
        abstention_config: AbstentionConfig | None = None,
    ) -> None:
        self._retriever = retriever
        self._provider = provider
        self._config = abstention_config or AbstentionConfig()

    def _abstain(
        self,
        query: str,
        reason: str,
        *,
        filters: MetadataFilter | None,
        versions: dict[str, str],
    ) -> GroundedAnswer:
        return GroundedAnswer(
            query=query,
            status=AnswerStatus.ABSTAINED,
            answer=DEFAULT_ABSTENTION_MESSAGE,
            citations=[],
            cross_references_resolved=[],
            abstention_reason=reason,
            applied_filters=filter_to_dict(filters),
            corpus_versions_used=versions,
        )

    def check_retrieval_sufficiency(
        self,
        query: str,
        retrieved: Sequence[RetrievedChunk],
    ) -> str | None:
        """Return an abstention reason if retrieved evidence is insufficient, else None."""
        return check_retrieval_sufficiency(query, retrieved, self._config)

    def answer(
        self,
        query: str,
        *,
        filters: MetadataFilter | None = None,
        top_k: int = 5,
        resolve_cross_refs: bool = True,
        max_cross_refs: int = 3,
    ) -> GroundedAnswer:
        """Answer a fiscal governance query with verified inline citations or explicit abstention."""
        applied_filters = filter_to_dict(filters)
        retrieved = self._retriever.search(query, filters=filters, top_k=top_k)

        versions: dict[str, str] = {}
        for item in retrieved:
            key = item.chunk.metadata.source_doc.value
            versions[key] = item.chunk.metadata.version_label
        if not versions:
            versions = self._retriever.corpus_versions()

        insufficient_reason = self.check_retrieval_sufficiency(query, retrieved)
        if insufficient_reason is not None:
            return self._abstain(
                query,
                insufficient_reason,
                filters=filters,
                versions=versions,
            )

        cross_refs: list[tuple[str, RegulatoryChunk]] = []
        if resolve_cross_refs:
            cross_refs = self._retriever.resolve_cross_references(
                [item.chunk for item in retrieved],
                max_refs=max_cross_refs,
            )

        citations: list[CitationRef] = [
            build_citation_ref(item.chunk, retrieval_score=item.rrf_score) for item in retrieved
        ]
        existing_ids = {ref.chunk_id for ref in citations}
        resolved_labels: list[str] = []
        for ref_label, ref_chunk in cross_refs:
            resolved_labels.append(ref_label)
            key = ref_chunk.metadata.source_doc.value
            versions[key] = ref_chunk.metadata.version_label
            if ref_chunk.metadata.chunk_id not in existing_ids:
                existing_ids.add(ref_chunk.metadata.chunk_id)
                citations.append(build_citation_ref(ref_chunk, retrieval_score=None))

        if self._provider is None or isinstance(self._provider, ExtractiveFallbackProvider):
            answer_text = _summarize_extractive(retrieved, cross_refs)
            matched_refs, _ = validate_inline_citations(answer_text, citations)
            return GroundedAnswer(
                query=query,
                status=AnswerStatus.GROUNDED,
                answer=answer_text,
                citations=matched_refs or citations[:1],
                cross_references_resolved=resolved_labels,
                applied_filters=applied_filters,
                corpus_versions_used=versions,
            )

        context = format_evidence_context(retrieved, cross_refs)
        user_prompt = f"Question: {query}\n\nOfficial Federal Excerpts:\n\n{context}"
        llm_response = self._provider.generate(
            [
                LLMMessage(role="system", content=SYSTEM_PROMPT),
                LLMMessage(role="user", content=user_prompt),
            ]
        )
        raw_text = llm_response.text.strip()

        if not raw_text or DEFAULT_ABSTENTION_MESSAGE.lower() in raw_text.lower():
            return self._abstain(
                query,
                "Model determined that indexed federal excerpts provide insufficient evidence.",
                filters=filters,
                versions=versions,
            )

        matched_refs, unverified_tags = validate_inline_citations(raw_text, citations)
        if not matched_refs:
            return self._abstain(
                query,
                "Model output did not include any verifiable inline citation from retrieved sources.",
                filters=filters,
                versions=versions,
            )

        if unverified_tags:
            reason = (
                "Response includes unverified citation tag(s) not present in retrieved sources: "
                + ", ".join(unverified_tags)
            )
            return GroundedAnswer(
                query=query,
                status=AnswerStatus.PARTIAL,
                answer=raw_text,
                citations=matched_refs,
                cross_references_resolved=resolved_labels,
                abstention_reason=reason,
                applied_filters=applied_filters,
                corpus_versions_used=versions,
            )

        return GroundedAnswer(
            query=query,
            status=AnswerStatus.GROUNDED,
            answer=raw_text,
            citations=matched_refs,
            cross_references_resolved=resolved_labels,
            applied_filters=applied_filters,
            corpus_versions_used=versions,
        )
