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


def test_parse_multipart_cfr_and_cross_part_refs(tmp_path: Path) -> None:
    xml_180 = tmp_path / "part180.xml"
    xml_180.write_text(
        """<ECFR><DIV6 N="Subpart C" TYPE="SUBPART">
        <DIV8 N="180.300" TYPE="SECTION">
        <HEAD>§ 180.300 What must I do before I enter into a covered transaction?</HEAD>
        <P>(a) Verify that the person is not excluded under 2 CFR § 200.332 or § 180.300.</P>
        </DIV8></DIV6></ECFR>""",
        encoding="utf-8",
    )
    rec_180 = CorpusSourceRecord(
        source_doc=SourceDocumentId.CFR_2_PART_180,
        module=CorpusModule.COMPLIANCE,
        title="2 CFR Part 180 — Debarment and Suspension",
        issuing_agency="OMB / eCFR",
        official_url=HttpUrl("https://www.ecfr.gov/api/versioner/v1/full/2025-10-01/title-2.xml?part=180"),
        version_label="2025-10-01",
        effective_date=date(2025, 10, 1),
        fiscal_year=2025,
        retrieved_at=date(2026, 12, 26),
        local_filename="part180.xml",
        sha256="c" * 64,
        byte_size=xml_180.stat().st_size,
    )
    chunks_180 = parse_ecfr_xml(xml_180, rec_180)
    assert len(chunks_180) == 1
    ch = chunks_180[0]
    assert ch.metadata.source_doc == SourceDocumentId.CFR_2_PART_180
    assert ch.metadata.citation_label == "[2 CFR § 180.300(a)]"
    assert ch.metadata.chunk_id == "2_cfr_part_180::180.300(a)::001"
    assert ch.metadata.hierarchy.title == "2"
    assert ch.metadata.hierarchy.part == "180"
    assert ch.metadata.cross_references == ("2 CFR § 200.332",)

    xml_668 = tmp_path / "part668.xml"
    xml_668.write_text(
        """<ECFR><DIV6 N="Subpart B" TYPE="SUBPART">
        <DIV8 N="668.22" TYPE="SECTION">
        <HEAD>§ 668.22 Treatment of title IV funds when a student withdraws.</HEAD>
        <P>(a) General requirements for return of title IV funds.</P>
        </DIV8></DIV6></ECFR>""",
        encoding="utf-8",
    )
    rec_668 = CorpusSourceRecord(
        source_doc=SourceDocumentId.CFR_34_PART_668,
        module=CorpusModule.HIGHER_ED,
        title="34 CFR Part 668 — Student Assistance General Provisions",
        issuing_agency="U.S. Department of Education / eCFR",
        official_url=HttpUrl("https://www.ecfr.gov/api/versioner/v1/full/2025-10-01/title-34.xml?part=668"),
        version_label="2025-10-01",
        effective_date=date(2025, 10, 1),
        fiscal_year=2025,
        retrieved_at=date(2026, 12, 26),
        local_filename="part668.xml",
        sha256="d" * 64,
        byte_size=xml_668.stat().st_size,
    )
    chunks_668 = parse_ecfr_xml(xml_668, rec_668)
    assert len(chunks_668) == 1
    assert chunks_668[0].metadata.module == CorpusModule.HIGHER_ED
    assert chunks_668[0].metadata.citation_label == "[34 CFR § 668.22(a)]"
    assert chunks_668[0].metadata.hierarchy.title == "34"
    assert chunks_668[0].metadata.hierarchy.part == "668"
