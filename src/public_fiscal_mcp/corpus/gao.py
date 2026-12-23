"""Collector and hierarchical PDF parser for the U.S. GAO Green Book."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import httpx
import pymupdf
from pydantic import HttpUrl

from public_fiscal_mcp.corpus.manifest import compute_sha256, estimate_tokens
from public_fiscal_mcp.schemas import (
    CorpusModule,
    CorpusSourceRecord,
    HierarchyPath,
    RegulatoryChunk,
    RegulatoryChunkMetadata,
    SourceDocumentId,
)

GAO_EDITIONS: dict[Literal["2025", "2014"], dict[str, str]] = {
    "2025": {
        "version_label": "GAO-25-107721",
        "effective_date": "2025-05-01",
        "url": "https://www.gao.gov/assets/gao-25-107721.pdf",
        "filename": "gao_green_book_2025_gao-25-107721.pdf",
        "title": "Standards for Internal Control in the Federal Government (Green Book, 2025 Revision)",
    },
    "2014": {
        "version_label": "GAO-14-704G",
        "effective_date": "2014-09-10",
        "url": "https://www.gao.gov/assets/gao-14-704g.pdf",
        "filename": "gao_green_book_2014_gao-14-704g.pdf",
        "title": "Standards for Internal Control in the Federal Government (Green Book, 2014 Edition)",
    },
}

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": "public-fiscal-mcp-rag/0.1.0",
}

_COMPONENT_NAMES = (
    "Control Environment",
    "Risk Assessment",
    "Control Activities",
    "Information and Communication",
    "Monitoring",
)
_COMPONENT_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+\.\s*)?(Control Environment|Risk Assessment|Control Activities|Information and Communication|Monitoring)\s*(?:$|\n)",
    re.IGNORECASE,
)
_PRINCIPLE_RE = re.compile(r"\bPrinciple\s+(1[0-7]|[1-9])\b", re.IGNORECASE)
_PARA_CODE_RE = re.compile(r"(?:^|\n)\s*((?:OV\d+|[1-9]|1[0-7])\.\d{2})\b")
_PRINTED_PAGE_RE = re.compile(r"^\s*Page\s+(\d+)\s*$", re.MULTILINE)


def _extract_printed_page(page_text: str, fallback_page: int) -> int:
    """Return the document's printed page number from the page header when present."""
    match = _PRINTED_PAGE_RE.search(page_text[:500])
    if match:
        printed = int(match.group(1))
        if printed >= 1:
            return printed
    return fallback_page


def fetch_gao_green_book(
    raw_dir: Path,
    edition: Literal["2025", "2014"] = "2025",
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download the official GAO Green Book PDF from gao.gov."""
    meta = GAO_EDITIONS[edition]
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = raw_dir / meta["filename"]

    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=90.0)
    try:
        response = http.get(meta["url"], headers=DEFAULT_HEADERS, timeout=90.0)
        response.raise_for_status()
        output_path.write_bytes(response.content)
    finally:
        if owns_client:
            http.close()

    eff = date.fromisoformat(meta["effective_date"])
    record = CorpusSourceRecord(
        source_doc=SourceDocumentId.GAO_GREEN_BOOK,
        module=CorpusModule.COMPLIANCE,
        title=meta["title"],
        issuing_agency="U.S. Government Accountability Office (GAO)",
        official_url=HttpUrl(meta["url"]),
        version_label=meta["version_label"],
        effective_date=eff,
        fiscal_year=eff.year,
        retrieved_at=datetime.now(UTC).date(),
        local_filename=meta["filename"],
        sha256=compute_sha256(output_path),
        byte_size=output_path.stat().st_size,
        notes=f"Official GAO Green Book PDF ({meta['version_label']}), parsed with page-level hierarchy.",
    )
    return output_path, record


def _format_page_citation(page_start: int, page_end: int) -> str:
    if page_start == page_end:
        return f"p. {page_start}"
    return f"pp. {page_start}-{page_end}"


def _normalize_component(name: str) -> str:
    lowered = name.lower()
    for canonical in _COMPONENT_NAMES:
        if canonical.lower() == lowered:
            return canonical
    return name


def _split_text_blocks(text: str, max_chars: int) -> list[str]:
    """Split a page's text on paragraph boundaries without cutting sentences abruptly."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        return []
    blocks: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in paragraphs:
        sep = 2 if current else 0
        if current and current_len + sep + len(para) > max_chars:
            blocks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += sep + len(para)
    if current:
        blocks.append("\n\n".join(current))
    return blocks


def parse_gao_green_book_pages(
    pages: Sequence[tuple[int, str]],
    source_record: CorpusSourceRecord,
    max_chars_per_chunk: int = 2200,
) -> list[RegulatoryChunk]:
    """Parse extracted (page_number, text) pairs into hierarchical RegulatoryChunk objects."""
    chunks: list[RegulatoryChunk] = []
    current_component = "Overview"
    current_principle: str | None = None
    seq_by_key: dict[str, int] = {}

    for page_num, raw_text in pages:
        cleaned_page = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not cleaned_page:
            continue

        comp_match = _COMPONENT_RE.search(cleaned_page)
        if comp_match:
            current_component = _normalize_component(comp_match.group(1))

        principle_match = _PRINCIPLE_RE.search(cleaned_page)
        if principle_match:
            current_principle = f"Principle {principle_match.group(1)}"

        cited_page = _extract_printed_page(cleaned_page, page_num)

        blocks = _split_text_blocks(cleaned_page, max_chars_per_chunk)
        for block in blocks:
            para_match = _PARA_CODE_RE.search(block)
            para_code = para_match.group(1) if para_match else None

            topic = current_principle or current_component
            page_cite = _format_page_citation(cited_page, cited_page)
            citation_label = f"[GAO Green Book, {topic}, {page_cite}]"

            breadcrumb_parts = ["GAO Green Book", current_component]
            if current_principle:
                breadcrumb_parts.append(current_principle)
            if para_code:
                breadcrumb_parts.append(para_code)
            breadcrumb = " > ".join(breadcrumb_parts)

            key_part = (current_principle or current_component).lower().replace(" ", "_")
            chunk_key = f"{source_record.source_doc.value}::{key_part}::p{cited_page}"
            seq_by_key[chunk_key] = seq_by_key.get(chunk_key, 0) + 1
            chunk_id = f"{chunk_key}::{seq_by_key[chunk_key]:02d}"

            hierarchy = HierarchyPath(
                chapter_or_component=current_component,
                principle_or_topic=current_principle,
                section=para_code or current_principle,
                page_start=cited_page,
                page_end=cited_page,
            )
            metadata = RegulatoryChunkMetadata(
                chunk_id=chunk_id,
                module=CorpusModule.COMPLIANCE,
                source_doc=SourceDocumentId.GAO_GREEN_BOOK,
                source_title=source_record.title,
                issuing_agency=source_record.issuing_agency,
                source_url=source_record.official_url,
                source_sha256=source_record.sha256,
                version_label=source_record.version_label,
                effective_date=source_record.effective_date,
                fiscal_year=source_record.fiscal_year,
                gasb_applicable=None,
                hierarchy=hierarchy,
                breadcrumb=breadcrumb,
                citation_label=citation_label,
                cross_references=(),
                is_methodology_change=False,
                token_estimate=estimate_tokens(block),
            )
            chunks.append(RegulatoryChunk(text=block, metadata=metadata))

    return chunks


def parse_gao_green_book_pdf(
    pdf_path: Path,
    source_record: CorpusSourceRecord,
    max_chars_per_chunk: int = 2200,
) -> list[RegulatoryChunk]:
    """Extract text page-by-page from a GAO Green Book PDF and parse into chunks."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(str(pdf_path)) as doc:  # type: ignore[no-untyped-call]
        for index, page in enumerate(doc, start=1):
            text = str(page.get_text("text"))
            pages.append((index, text))
    return parse_gao_green_book_pages(pages, source_record, max_chars_per_chunk=max_chars_per_chunk)
