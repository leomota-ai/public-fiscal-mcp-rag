"""Citation construction, inline citation validation, and evidence context formatting."""

from __future__ import annotations

import re
from collections.abc import Sequence

from public_fiscal_mcp.retrieval.hybrid import RetrievedChunk
from public_fiscal_mcp.schemas import CitationRef, RegulatoryChunk

_INLINE_CITATION_RE = re.compile(r"\[([^\[\]]+)\]")


def _truncate_excerpt(text: str, max_chars: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = cleaned.rfind(" ", 0, max_chars - 1)
    if cutoff < max_chars // 2:
        cutoff = max_chars - 1
    return cleaned[:cutoff].rstrip(" ,;:") + "…"


def _section_or_variable(chunk: RegulatoryChunk) -> str:
    h = chunk.metadata.hierarchy
    if h.section and h.subsection:
        return f"{h.section}{h.subsection}"
    if h.variable_code:
        return h.variable_code
    if h.section:
        return h.section
    if h.principle_or_topic:
        return h.principle_or_topic
    return h.chapter_or_component or chunk.metadata.source_doc.value


def build_citation_ref(
    chunk: RegulatoryChunk,
    *,
    retrieval_score: float | None = None,
    max_excerpt_chars: int = 600,
) -> CitationRef:
    """Create a validated ``CitationRef`` pointing to an exact indexed federal chunk."""
    meta = chunk.metadata
    score = max(0.0, retrieval_score) if retrieval_score is not None else None
    return CitationRef(
        citation_id=meta.citation_label,
        chunk_id=meta.chunk_id,
        source_doc=meta.source_doc,
        module=meta.module,
        section_or_variable=_section_or_variable(chunk),
        page=meta.hierarchy.page_start,
        fiscal_year=meta.fiscal_year,
        version_label=meta.version_label,
        effective_date=meta.effective_date,
        source_url=meta.source_url,
        excerpt=_truncate_excerpt(chunk.text, max_excerpt_chars),
        retrieval_score=score,
    )


def extract_inline_citations(text: str) -> list[str]:
    """Extract unique bracketed citation tags (e.g. ``[2 CFR § 200.414(f)]``) in order."""
    seen: set[str] = set()
    citations: list[str] = []
    for match in _INLINE_CITATION_RE.finditer(text):
        inner = match.group(1).strip()
        if not inner:
            continue
        tag = f"[{inner}]"
        if tag not in seen:
            seen.add(tag)
            citations.append(tag)
    return citations


def _looks_like_citation_tag(tag: str) -> bool:
    lower = tag.lower()
    keywords = ("cfr", "§", "gao", "green book", "ipeds", "omb", "nist", "scorecard", "fy", "p.")
    return any(keyword in lower for keyword in keywords)


def validate_inline_citations(
    answer_text: str,
    valid_citations: Sequence[CitationRef],
) -> tuple[list[CitationRef], list[str]]:
    """Validate bracketed inline citations against the retrieved ``CitationRef`` list.

    Returns ``(matched_refs, unverified_tags)``.
    """
    valid_by_id: dict[str, CitationRef] = {}
    for ref in valid_citations:
        key = ref.citation_id.strip().lower()
        if key not in valid_by_id:
            valid_by_id[key] = ref

    matched: list[CitationRef] = []
    matched_ids: set[str] = set()
    unverified: list[str] = []

    for tag in extract_inline_citations(answer_text):
        key = tag.strip().lower()
        if key in valid_by_id:
            if key not in matched_ids:
                matched_ids.add(key)
                matched.append(valid_by_id[key])
        elif _looks_like_citation_tag(tag):
            unverified.append(tag)

    return matched, unverified


def format_evidence_context(
    retrieved: Sequence[RetrievedChunk],
    cross_refs: Sequence[tuple[str, RegulatoryChunk]] = (),
) -> str:
    """Format retrieved passages and resolved cross-references for LLM prompting."""
    blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        meta = item.chunk.metadata
        blocks.append(
            f"Source {idx}: {meta.citation_label}\n"
            f"Breadcrumb: {meta.breadcrumb}\n"
            f"Version: {meta.version_label}\n"
            f"Text:\n{item.chunk.text}"
        )

    for ref_idx, (ref_label, chunk) in enumerate(cross_refs, start=1):
        meta = chunk.metadata
        blocks.append(
            f"Cross-Reference {ref_idx} ({ref_label}): {meta.citation_label}\n"
            f"Breadcrumb: {meta.breadcrumb}\n"
            f"Version: {meta.version_label}\n"
            f"Text:\n{chunk.text}"
        )

    return "\n\n---\n\n".join(blocks)
