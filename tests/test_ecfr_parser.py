"""Offline unit tests for the 2 CFR Part 200 eCFR XML hierarchical parser."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from pydantic import HttpUrl

from public_fiscal_mcp.corpus.ecfr import extract_cfr_cross_references, parse_ecfr_xml
from public_fiscal_mcp.schemas import CorpusModule, CorpusSourceRecord, SourceDocumentId

FIXTURE_XML = Path(__file__).parent / "fixtures" / "ecfr_part200_sample.xml"


def _source_record() -> CorpusSourceRecord:
    return CorpusSourceRecord(
        source_doc=SourceDocumentId.CFR_2_PART_200,
        module=CorpusModule.COMPLIANCE,
        title="2 CFR Part 200 — Uniform Guidance",
        issuing_agency="OMB / eCFR",
        official_url=HttpUrl("https://www.ecfr.gov/api/versioner/v1/full/2025-10-01/title-2.xml?part=200"),
        version_label="2025-10-01",
        effective_date=date(2025, 10, 1),
        fiscal_year=2025,
        retrieved_at=date(2026, 12, 21),
        local_filename="ecfr_part200_sample.xml",
        sha256="b" * 64,
        byte_size=FIXTURE_XML.stat().st_size,
    )


def test_parse_ecfr_xml_preserves_hierarchy_and_citation_label() -> None:
    chunks = parse_ecfr_xml(FIXTURE_XML, _source_record())
    assert len(chunks) >= 5

    by_citation = {chunk.metadata.citation_label: chunk for chunk in chunks}
    assert "[2 CFR § 200.414(f)]" in by_citation

    deminimis = by_citation["[2 CFR § 200.414(f)]"]
    assert deminimis.metadata.chunk_id == "2_cfr_part_200::200.414(f)::001"
    assert deminimis.metadata.hierarchy.subpart == "Subpart E"
    assert deminimis.metadata.hierarchy.section == "200.414"
    assert deminimis.metadata.hierarchy.subsection == "(f)"
    assert deminimis.metadata.breadcrumb == "2 CFR Part 200 > Subpart E > § 200.414 > (f)"
    assert "15 percent" in deminimis.text
    assert "2 CFR § 200.403" in deminimis.metadata.cross_references


def test_cross_reference_extraction_omits_self_section() -> None:
    text = "See 2 CFR § 200.414(a), § 200.413, and 2 CFR § 200.303."
    refs = extract_cfr_cross_references(text, self_section="200.414")
    assert refs == ("2 CFR § 200.413", "2 CFR § 200.303")
