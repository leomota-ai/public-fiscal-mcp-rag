"""Offline unit tests for NCES IPEDS Finance (GASB) and Glossary parsers."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from pydantic import HttpUrl

from public_fiscal_mcp.corpus.ipeds import (
    parse_ipeds_finance_html,
    parse_ipeds_glossary_entries,
)
from public_fiscal_mcp.schemas import CorpusModule, CorpusSourceRecord, SourceDocumentId

FINANCE_FIXTURE = Path(__file__).parent / "fixtures" / "ipeds_finance_gasb_sample.html"
GLOSSARY_FIXTURE = Path(__file__).parent / "fixtures" / "ipeds_glossary_sample.json"


def _finance_record() -> CorpusSourceRecord:
    return CorpusSourceRecord(
        source_doc=SourceDocumentId.IPEDS_FINANCE_GASB,
        module=CorpusModule.HIGHER_ED,
        title="NCES IPEDS Finance Survey Instructions — Public GASB (FY2025)",
        issuing_agency="National Center for Education Statistics (NCES)",
        official_url=HttpUrl("https://surveys.nces.ed.gov/ipeds/public/survey-materials/results?surveyid=9"),
        version_label="FY2025",
        fiscal_year=2025,
        retrieved_at=date(2026, 12, 21),
        local_filename="ipeds_finance_gasb_sample.html",
        sha256="d" * 64,
        byte_size=FINANCE_FIXTURE.stat().st_size,
    )


def _glossary_record() -> CorpusSourceRecord:
    return CorpusSourceRecord(
        source_doc=SourceDocumentId.IPEDS_GLOSSARY,
        module=CorpusModule.HIGHER_ED,
        title="NCES IPEDS Official Glossary (FY2025)",
        issuing_agency="National Center for Education Statistics (NCES)",
        official_url=HttpUrl("https://surveys.nces.ed.gov/ipeds/public/glossary"),
        version_label="FY2025",
        fiscal_year=2025,
        retrieved_at=date(2026, 12, 21),
        local_filename="ipeds_glossary_sample.json",
        sha256="e" * 64,
        byte_size=GLOSSARY_FIXTURE.stat().st_size,
    )


def test_parse_ipeds_finance_html_extracts_parts_variables_and_changes() -> None:
    html_text = FINANCE_FIXTURE.read_text(encoding="utf-8")
    chunks = parse_ipeds_finance_html(html_text, _finance_record())
    assert len(chunks) == 3

    change_chunk, part_a, part_b = chunks
    assert change_chunk.metadata.is_methodology_change is True
    assert change_chunk.metadata.gasb_applicable is True

    assert part_a.metadata.hierarchy.variable_code == "F1A01"
    assert part_a.metadata.citation_label == "[IPEDS Finance Manual, GASB, FY2025, Part A]"

    assert part_b.metadata.hierarchy.variable_code == "F1B01"
    assert part_b.metadata.breadcrumb == "IPEDS Finance (FY2025) > Public GASB > Part B > F1B01"


def test_parse_ipeds_glossary_discriminates_gasb_vs_fasb() -> None:
    entries = json.loads(GLOSSARY_FIXTURE.read_text(encoding="utf-8"))
    chunks = parse_ipeds_glossary_entries(entries, _glossary_record())
    assert len(chunks) == 3

    by_term = {c.metadata.hierarchy.principle_or_topic: c for c in chunks}
    assert by_term["Operating revenues (GASB)"].metadata.gasb_applicable is True
    assert by_term["Operating revenues (GASB)"].metadata.citation_label == (
        '[IPEDS Glossary, "Operating revenues (GASB)", FY2025]'
    )
    assert by_term["Unrestricted net assets (FASB)"].metadata.gasb_applicable is False
    assert by_term["Academic year"].metadata.gasb_applicable is None
