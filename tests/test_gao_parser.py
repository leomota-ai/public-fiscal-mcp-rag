"""Offline unit tests for the GAO Green Book hierarchical page parser."""

from __future__ import annotations

from datetime import date

from pydantic import HttpUrl

from public_fiscal_mcp.corpus.gao import parse_gao_green_book_pages
from public_fiscal_mcp.schemas import CorpusModule, CorpusSourceRecord, SourceDocumentId


def _source_record() -> CorpusSourceRecord:
    return CorpusSourceRecord(
        source_doc=SourceDocumentId.GAO_GREEN_BOOK,
        module=CorpusModule.COMPLIANCE,
        title="Standards for Internal Control in the Federal Government (Green Book, 2025 Revision)",
        issuing_agency="U.S. Government Accountability Office (GAO)",
        official_url=HttpUrl("https://www.gao.gov/assets/gao-25-107721.pdf"),
        version_label="GAO-25-107721",
        effective_date=date(2025, 5, 1),
        fiscal_year=2025,
        retrieved_at=date(2026, 12, 21),
        local_filename="gao_green_book.pdf",
        sha256="c" * 64,
        byte_size=1024,
    )


def test_parse_gao_green_book_pages_tracks_component_principle_and_page() -> None:
    pages = [
        (
            5,
            "Overview\n\nOV1.01 Internal control helps an entity run its operations efficiently.",
        ),
        (
            48,
            "Control Activities\n\nPrinciple 10 - Design Control Activities\n\n"
            "10.01 Management should design control activities to achieve objectives and respond to risks.",
        ),
    ]
    chunks = parse_gao_green_book_pages(pages, _source_record())
    assert len(chunks) == 2

    overview_chunk, p10_chunk = chunks
    assert overview_chunk.metadata.citation_label == "[GAO Green Book, Overview, p. 5]"
    assert overview_chunk.metadata.hierarchy.page_start == 5

    assert p10_chunk.metadata.citation_label == "[GAO Green Book, Principle 10, p. 48]"
    assert p10_chunk.metadata.hierarchy.chapter_or_component == "Control Activities"
    assert p10_chunk.metadata.hierarchy.principle_or_topic == "Principle 10"
    assert p10_chunk.metadata.hierarchy.section == "10.01"
    assert p10_chunk.metadata.breadcrumb == "GAO Green Book > Control Activities > Principle 10 > 10.01"


def test_parse_gao_green_book_prefers_printed_page_number() -> None:
    pages = [
        (
            69,
            "Control Activities\nPage 62\nGAO-25-107721 Federal Internal Control Standards\n\n"
            "Principle 10 - Design Control Activities\n\n"
            "10.01 Management should design control activities to mitigate risks.",
        ),
    ]
    chunks = parse_gao_green_book_pages(pages, _source_record())
    assert len(chunks) == 1
    assert chunks[0].metadata.citation_label == "[GAO Green Book, Principle 10, p. 62]"
    assert chunks[0].metadata.hierarchy.page_start == 62
    assert chunks[0].metadata.hierarchy.page_end == 62
