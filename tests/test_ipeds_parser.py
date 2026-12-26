"""Offline unit tests for NCES IPEDS Finance (GASB) and Glossary parsers."""

from __future__ import annotations

import json
import zipfile
from datetime import date
from pathlib import Path

from pydantic import HttpUrl

from public_fiscal_mcp.corpus.ipeds import (
    parse_ipeds_effy_dict_zip,
    parse_ipeds_f1a_dict_zip,
    parse_ipeds_finance_html,
    parse_ipeds_glossary_entries,
    parse_ipeds_sfa_dict_zip,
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


def _write_synthetic_ipeds_dict_zip(
    zip_path: Path,
    rows: list[tuple[str, str, str]],
) -> None:
    """Create a minimal XLSX-in-ZIP mimicking NCES IPEDS Data Center dictionaries."""
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets>'
        '<sheet name="varlist" sheetId="1" r:id="rId1"/>'
        '<sheet name="Description" sheetId="2" r:id="rId2"/>'
        '</sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Target="worksheets/sheet2.xml"/>'
        '</Relationships>'
    )

    def _sheet_xml(header: tuple[str, str], data: list[tuple[str, str]]) -> str:
        def _row(c1: str, c2: str) -> str:
            return (
                '<row>'
                f'<c t="inlineStr"><is><t>{c1}</t></is></c>'
                f'<c t="inlineStr"><is><t>{c2}</t></is></c>'
                '</row>'
            )

        body = "".join([_row(*header), *[_row(a, b) for a, b in data]])
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{body}</sheetData></worksheet>'
        )

    varlist_xml = _sheet_xml(("varname", "varTitle"), [(v, t) for v, t, _ in rows])
    desc_xml = _sheet_xml(("varname", "longDescription"), [(v, d) for v, _, d in rows])

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("dict.xlsx", b"placeholder")
    # Build real nested XLSX bytes in memory
    import io

    xlsx_buf = io.BytesIO()
    with zipfile.ZipFile(xlsx_buf, "w") as xzf:
        xzf.writestr("xl/workbook.xml", workbook_xml)
        xzf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        xzf.writestr("xl/worksheets/sheet1.xml", varlist_xml)
        xzf.writestr("xl/worksheets/sheet2.xml", desc_xml)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("dictionary.xlsx", xlsx_buf.getvalue())


def test_parse_ipeds_multi_year_f1a_and_complementary_surveys(tmp_path: Path) -> None:
    f1a_zip = tmp_path / "F2223_F1A_Dict.zip"
    _write_synthetic_ipeds_dict_zip(
        f1a_zip,
        [("F1A01", "Total current assets", "Cash, investments, and receivables under GASB.")],
    )
    rec_2022 = _finance_record().model_copy(update={"fiscal_year": 2022, "version_label": "FY2022-F1A"})
    rec_2023 = _finance_record().model_copy(update={"fiscal_year": 2023, "version_label": "FY2023-F1A"})
    c22 = parse_ipeds_f1a_dict_zip(f1a_zip, rec_2022)
    c23 = parse_ipeds_f1a_dict_zip(f1a_zip, rec_2023)
    assert c22[0].metadata.chunk_id == "ipeds_finance_gasb::f1a::fy2022::f1a01"
    assert c23[0].metadata.chunk_id == "ipeds_finance_gasb::f1a::fy2023::f1a01"
    assert c22[0].metadata.chunk_id != c23[0].metadata.chunk_id

    sfa_zip = tmp_path / "SFA2223_Dict.zip"
    _write_synthetic_ipeds_dict_zip(
        sfa_zip,
        [("PGRNT_N", "Pell grant recipients", "Number of undergraduate students awarded Pell grants.")],
    )
    sfa_rec = CorpusSourceRecord(
        source_doc=SourceDocumentId.IPEDS_SFA,
        module=CorpusModule.HIGHER_ED,
        title="NCES IPEDS SFA Data Dictionary (FY2023)",
        issuing_agency="NCES",
        official_url=HttpUrl("https://nces.ed.gov/ipeds/datacenter/data/SFA2223_Dict.zip"),
        version_label="FY2023-SFA",
        fiscal_year=2023,
        retrieved_at=date(2026, 12, 26),
        local_filename="SFA2223_Dict.zip",
        sha256="f" * 64,
        byte_size=sfa_zip.stat().st_size,
    )
    sfa_chunks = parse_ipeds_sfa_dict_zip(sfa_zip, sfa_rec)
    assert len(sfa_chunks) == 1
    assert sfa_chunks[0].metadata.source_doc == SourceDocumentId.IPEDS_SFA
    assert sfa_chunks[0].metadata.gasb_applicable is None
    assert sfa_chunks[0].metadata.chunk_id == "ipeds_sfa::sfa::fy2023::pgrnt_n"

    effy_zip = tmp_path / "EFFY2023_Dict.zip"
    _write_synthetic_ipeds_dict_zip(
        effy_zip,
        [("EFYTOTLT", "12-month unduplicated headcount", "Total 12-month unduplicated students.")],
    )
    effy_rec = CorpusSourceRecord(
        source_doc=SourceDocumentId.IPEDS_EFFY,
        module=CorpusModule.HIGHER_ED,
        title="NCES IPEDS EFFY Data Dictionary (FY2023)",
        issuing_agency="NCES",
        official_url=HttpUrl("https://nces.ed.gov/ipeds/datacenter/data/EFFY2023_Dict.zip"),
        version_label="FY2023-EFFY",
        fiscal_year=2023,
        retrieved_at=date(2026, 12, 26),
        local_filename="EFFY2023_Dict.zip",
        sha256="1" * 64,
        byte_size=effy_zip.stat().st_size,
    )
    effy_chunks = parse_ipeds_effy_dict_zip(effy_zip, effy_rec)
    assert len(effy_chunks) == 1
    assert effy_chunks[0].metadata.source_doc == SourceDocumentId.IPEDS_EFFY
    assert effy_chunks[0].metadata.chunk_id == "ipeds_effy::effy::fy2023::efytotlt"
