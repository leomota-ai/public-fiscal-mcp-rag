"""Pure Markdown formatters for the Gradio demo (no Gradio dependency)."""

from __future__ import annotations

from collections.abc import Sequence

from public_fiscal_mcp.mcp_server.tools import (
    CFRSectionResult,
    CompareRulesResult,
    CorpusSourcesResult,
    IPEDSDefinitionResult,
    PassageEvidence,
    RuleComparisonSide,
    SearchGuidanceResult,
)
from public_fiscal_mcp.schemas import AnswerStatus, CitationRef, GroundedAnswer


def _status_badge(status: AnswerStatus) -> str:
    if status == AnswerStatus.GROUNDED:
        return "**Status:** `GROUNDED`"
    if status == AnswerStatus.PARTIAL:
        return "**Status:** `PARTIAL` (review warnings below)"
    return "**Status:** `ABSTAINED`"


def _format_citation_list(citations: Sequence[CitationRef]) -> list[str]:
    if not citations:
        return []
    lines = ["### Verified Citations"]
    for ref in citations:
        url = str(ref.source_url)
        lines.append(
            f"- **{ref.citation_id}** — `{ref.section_or_variable}` "
            f"(`{ref.version_label}`) — [Official Source]({url})"
        )
    return lines


def _format_passages(passages: Sequence[PassageEvidence], heading: str) -> list[str]:
    if not passages:
        return []
    lines = [f"### {heading}"]
    for idx, passage in enumerate(passages, start=1):
        score_parts: list[str] = []
        if passage.rrf_score is not None:
            score_parts.append(f"RRF: `{passage.rrf_score:.4f}`")
        if passage.bm25_score is not None:
            score_parts.append(f"BM25: `{passage.bm25_score:.2f}`")
        if passage.dense_score is not None:
            score_parts.append(f"Dense: `{passage.dense_score:.3f}`")
        score_suffix = f" ({', '.join(score_parts)})" if score_parts else ""
        lines.append(
            f"**{idx}. {passage.citation.citation_id}** — {passage.breadcrumb}{score_suffix}"
        )
        lines.append("")
        lines.append(passage.text)
        lines.append("")
    return lines


def _format_versions(versions: dict[str, str]) -> str:
    if not versions:
        return ""
    pairs = ", ".join(f"`{k}: {v}`" for k, v in sorted(versions.items()))
    return f"**Corpus Versions Used:** {pairs}"


def format_grounded_answer(answer: GroundedAnswer) -> str:
    """Format a :class:`GroundedAnswer` as clean Markdown with verified citations."""
    sections: list[str] = [
        _status_badge(answer.status),
        "",
        answer.answer,
    ]
    if answer.abstention_reason:
        sections.extend(["", f"> **Note:** {answer.abstention_reason}"])

    citation_lines = _format_citation_list(answer.citations)
    if citation_lines:
        sections.extend(["", *citation_lines])

    if answer.cross_references_resolved:
        refs = ", ".join(f"`{r}`" for r in answer.cross_references_resolved)
        sections.extend(["", f"**Resolved Cross-References:** {refs}"])

    if answer.applied_filters:
        flt = ", ".join(f"`{k}={v}`" for k, v in sorted(answer.applied_filters.items()))
        sections.extend(["", f"**Applied Filters:** {flt}"])

    versions_line = _format_versions(answer.corpus_versions_used)
    if versions_line:
        sections.extend(["", versions_line])

    sections.extend(["", f"*{answer.scope_disclaimer}*"])
    return "\n".join(sections)


def format_search_result(result: SearchGuidanceResult) -> str:
    """Format a :class:`SearchGuidanceResult` as Markdown."""
    sections: list[str] = [
        f"## Search Guidance: {result.query}",
        "",
        _status_badge(result.status),
    ]
    if result.abstention_reason:
        sections.extend(["", f"> **Abstention Reason:** {result.abstention_reason}"])
    if result.applied_filters:
        flt = ", ".join(f"`{k}={v}`" for k, v in sorted(result.applied_filters.items()))
        sections.extend(["", f"**Applied Filters:** {flt}"])

    passage_lines = _format_passages(result.passages, "Retrieved Passages")
    if passage_lines:
        sections.extend(["", *passage_lines])

    cross_lines = _format_passages(result.cross_references_resolved, "Resolved Cross-References")
    if cross_lines:
        sections.extend(["", *cross_lines])

    citation_lines = _format_citation_list(result.citations)
    if citation_lines:
        sections.extend(["", *citation_lines])

    versions_line = _format_versions(result.corpus_versions_used)
    if versions_line:
        sections.extend(["", versions_line])

    sections.extend(["", f"*{result.scope_disclaimer}*"])
    return "\n".join(sections)


def format_cfr_result(result: CFRSectionResult) -> str:
    """Format a :class:`CFRSectionResult` as Markdown."""
    sections: list[str] = [
        f"## 2 CFR Part 200 Lookup: `{result.section_id}`",
        "",
        _status_badge(result.status),
    ]
    if result.abstention_reason:
        sections.extend(["", f"> **Abstention Reason:** {result.abstention_reason}"])

    passage_lines = _format_passages(result.passages, "Matching Sections / Subsections")
    if passage_lines:
        sections.extend(["", *passage_lines])

    cross_lines = _format_passages(result.cross_references_resolved, "Resolved Cross-References")
    if cross_lines:
        sections.extend(["", *cross_lines])

    citation_lines = _format_citation_list(result.citations)
    if citation_lines:
        sections.extend(["", *citation_lines])

    versions_line = _format_versions(result.corpus_versions_used)
    if versions_line:
        sections.extend(["", versions_line])

    sections.extend(["", f"*{result.scope_disclaimer}*"])
    return "\n".join(sections)


def format_ipeds_result(result: IPEDSDefinitionResult) -> str:
    """Format an :class:`IPEDSDefinitionResult` as Markdown."""
    fy_label = f" (FY{result.fiscal_year})" if result.fiscal_year is not None else ""
    sections: list[str] = [
        f"## IPEDS / GASB Lookup: `{result.variable_or_term}`{fy_label}",
        "",
        f"{_status_badge(result.status)} | **Match Type:** `{result.match_type}`",
    ]
    if result.abstention_reason:
        sections.extend(["", f"> **Abstention Reason:** {result.abstention_reason}"])

    passage_lines = _format_passages(result.passages, "Matching Definitions")
    if passage_lines:
        sections.extend(["", *passage_lines])

    citation_lines = _format_citation_list(result.citations)
    if citation_lines:
        sections.extend(["", *citation_lines])

    versions_line = _format_versions(result.corpus_versions_used)
    if versions_line:
        sections.extend(["", versions_line])

    sections.extend(["", f"*{result.scope_disclaimer}*"])
    return "\n".join(sections)


def _format_comparison_side(side: RuleComparisonSide, label: str) -> list[str]:
    fy_label = f" (FY{side.fiscal_year})" if side.fiscal_year is not None else ""
    lines = [
        f"### {label}: `{side.source_doc}`{fy_label}",
        _status_badge(side.status),
        "",
    ]
    if side.abstention_reason:
        lines.append(f"> **Abstention Reason:** {side.abstention_reason}")
        lines.append("")
    for idx, passage in enumerate(side.passages, start=1):
        lines.append(f"**{idx}. {passage.citation.citation_id}** — {passage.breadcrumb}")
        lines.append("")
        lines.append(passage.text)
        lines.append("")
    if side.cross_references_resolved:
        refs = ", ".join(
            f"`{cp.citation.citation_id}`" for cp in side.cross_references_resolved
        )
        lines.append(f"**Resolved Cross-References:** {refs}")
        lines.append("")
    return lines


def format_compare_result(result: CompareRulesResult) -> str:
    """Format a :class:`CompareRulesResult` as side-by-side Markdown sections."""
    sections: list[str] = [
        f"## Rule Comparison: {result.topic}",
        "",
        _status_badge(result.status),
        "",
        *_format_comparison_side(result.side_a, "Source A"),
        "---",
        "",
        *_format_comparison_side(result.side_b, "Source B"),
    ]
    versions_line = _format_versions(result.corpus_versions_used)
    if versions_line:
        sections.extend(["", versions_line])
    sections.extend(["", f"*{result.scope_disclaimer}*"])
    return "\n".join(sections)


def format_sources_markdown(result: CorpusSourcesResult) -> str:
    """Format a :class:`CorpusSourcesResult` provenance manifest as a Markdown table."""
    lines = [
        "## Indexed U.S. Federal Public-Domain Corpus (`17 U.S.C. § 105`)",
        "",
        f"- **Total indexed chunks:** `{result.total_chunks}`",
        f"- **Retrieval backends:** BM25=`{result.bm25_backend}`, Dense=`{result.dense_backend}`",
        "",
        "| Source ID | Module | Agency | Version | Effective Date | Chunks | SHA-256 | Official URL |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |",
    ]
    for src in result.sources:
        eff = src.effective_date or "—"
        sha = f"`{src.sha256[:12]}...`" if src.sha256 else "—"
        url = f"[Link]({src.source_url})" if src.source_url else "—"
        lines.append(
            f"| `{src.source_doc}` | `{src.module}` | {src.issuing_agency} | "
            f"{src.version_label} | {eff} | {src.chunk_count} | {sha} | {url} |"
        )
    lines.extend(["", f"*{result.scope_disclaimer}*"])
    return "\n".join(lines)
