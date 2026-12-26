"""Tests for v0.4 features: structured data dictionaries, v0.4 profile, and sharded releases."""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import HttpUrl

from public_fiscal_mcp.corpus.dictionaries import (
    parse_college_scorecard_xlsx,
    parse_fac_dictionary_html,
    parse_usaspending_dictionary_json,
)
from public_fiscal_mcp.corpus.federal_docs import FEDERAL_PDF_SPECS
from public_fiscal_mcp.corpus.hf_dataset import verify_hf_dataset_export
from public_fiscal_mcp.corpus.manifest import compute_sha256, write_chunks_jsonl, write_manifest
from public_fiscal_mcp.corpus.profiles import get_profile
from public_fiscal_mcp.corpus.static_bundle import build_versioned_release
from public_fiscal_mcp.schemas import (
    CorpusManifest,
    CorpusModule,
    CorpusSourceRecord,
    SourceDocumentId,
)


def _sample_record(
    source_doc: SourceDocumentId,
    module: CorpusModule,
    version_label: str,
    filename: str,
) -> CorpusSourceRecord:
    return CorpusSourceRecord(
        source_doc=source_doc,
        module=module,
        title=f"Sample {source_doc.value}",
        issuing_agency="U.S. Federal Government",
        official_url=HttpUrl("https://collegescorecard.ed.gov/assets/CollegeScorecardDataDictionary.xlsx"),
        version_label=version_label,
        effective_date=date(2025, 8, 1),
        fiscal_year=2025,
        retrieved_at=date(2026, 12, 26),
        local_filename=filename,
        sha256="b" * 64,
        byte_size=512,
        chunk_count=0,
    )


def _write_synthetic_scorecard_xlsx(path: Path) -> None:
    """Create a minimal XLSX with sparse cell references and continuation value-label rows."""
    shared_strings = [
        "NAME OF DATA ELEMENT",
        "dev-category",
        "developer-friendly name",
        "API data type",
        "VARIABLE NAME",
        "VALUE",
        "LABEL",
        "SOURCE",
        "Institution control",
        "school",
        "ownership",
        "integer",
        "CONTROL",
        "1",
        "Public",
        "IPEDS",
        "2",
        "Private nonprofit",
    ]
    ss_items = "".join(f"<si><t>{s}</t></si>" for s in shared_strings)
    shared_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{ss_items}</sst>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Institution_Data_Dictionary" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1">'
        '<c r="A1" t="s"><v>0</v></c>'
        '<c r="B1" t="s"><v>1</v></c>'
        '<c r="C1" t="s"><v>2</v></c>'
        '<c r="D1" t="s"><v>3</v></c>'
        '<c r="E1" t="s"><v>4</v></c>'
        '<c r="F1" t="s"><v>5</v></c>'
        '<c r="G1" t="s"><v>6</v></c>'
        '<c r="H1" t="s"><v>7</v></c>'
        "</row>"
        '<row r="2">'
        '<c r="A2" t="s"><v>8</v></c>'
        '<c r="B2" t="s"><v>9</v></c>'
        '<c r="C2" t="s"><v>10</v></c>'
        '<c r="D2" t="s"><v>11</v></c>'
        '<c r="E2" t="s"><v>12</v></c>'
        '<c r="F2" t="s"><v>13</v></c>'
        '<c r="G2" t="s"><v>14</v></c>'
        '<c r="H2" t="s"><v>15</v></c>'
        "</row>"
        # Sparse continuation row: only F and G present
        '<row r="3">'
        '<c r="F3" t="s"><v>16</v></c>'
        '<c r="G3" t="s"><v>17</v></c>'
        "</row>"
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/sharedStrings.xml", shared_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)


def test_v04_profile_superset_and_specs_registered() -> None:
    v03 = get_profile("v0.3")
    v04 = get_profile("v0.4")
    assert v03.sources.issubset(v04.sources)
    for expected in (
        SourceDocumentId.NIST_AI_RMF,
        SourceDocumentId.OMB_CIRCULAR_A11,
        SourceDocumentId.OMB_CIRCULAR_A123,
        SourceDocumentId.GAO_COST_GUIDE,
        SourceDocumentId.GAO_FRAUD_RISK_FRAMEWORK,
        SourceDocumentId.COLLEGE_SCORECARD_TECH,
        SourceDocumentId.FAC_DATA_DICTIONARY,
        SourceDocumentId.USASPENDING_DAIMS,
    ):
        assert expected in v04.sources

    for spec_id in (
        "nist_ai_rmf_1_0",
        "nist_ai_600_1",
        "omb_a11_2025_s10",
        "omb_a11_2025_s20",
        "omb_a11_2025_s120",
        "omb_a11_2025_s200",
        "omb_a123_m16_17",
        "gao_cost_guide_2020",
        "gao_fraud_risk_2015",
        "college_scorecard_tech_pdf",
    ):
        assert spec_id in FEDERAL_PDF_SPECS


def test_parse_college_scorecard_xlsx_handles_sparse_value_rows(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "scorecard.xlsx"
    _write_synthetic_scorecard_xlsx(xlsx_path)
    rec = _sample_record(
        SourceDocumentId.COLLEGE_SCORECARD_TECH,
        CorpusModule.HIGHER_ED,
        "Scorecard-Dict-XLSX",
        "scorecard.xlsx",
    )
    chunks = parse_college_scorecard_xlsx(xlsx_path, rec)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.metadata.hierarchy.variable_code == "CONTROL"
    assert chunk.metadata.hierarchy.chapter_or_component == "school"
    assert chunk.metadata.citation_label == "[College Scorecard Dict, CONTROL]"
    assert "1: Public" in chunk.text
    assert "2: Private nonprofit" in chunk.text


def test_parse_fac_dictionary_html_extracts_tables() -> None:
    html = """
    <html><body>
      <h2>general dictionary</h2>
      <table>
        <thead><tr><th>Column</th><th>Type</th><th>Description</th></tr></thead>
        <tbody>
          <tr><td>report_id</td><td>text</td><td>Unique identifier for the Single Audit report.</td></tr>
          <tr><td>auditee_uei</td><td>text</td><td>Unique Entity Identifier of the auditee.</td></tr>
        </tbody>
      </table>
      <h3>findings dictionary</h3>
      <table>
        <thead><tr><th>Column</th><th>Type</th><th>Description</th></tr></thead>
        <tbody>
          <tr><td>reference_number</td><td>text</td><td>Finding reference identifier.</td></tr>
        </tbody>
      </table>
    </body></html>
    """
    rec = _sample_record(
        SourceDocumentId.FAC_DATA_DICTIONARY,
        CorpusModule.COMPLIANCE,
        "FAC-Current-SF-SAC",
        "fac.html",
    )
    chunks = parse_fac_dictionary_html(html, rec)
    assert len(chunks) == 3
    assert chunks[0].metadata.hierarchy.form_or_survey == "general"
    assert chunks[0].metadata.hierarchy.variable_code == "report_id"
    assert chunks[0].metadata.citation_label == "[FAC Data Dict, general.report_id]"
    assert chunks[2].metadata.hierarchy.form_or_survey == "findings"
    assert chunks[2].metadata.hierarchy.variable_code == "reference_number"


def test_parse_usaspending_dictionary_json_deduplicates_chunk_ids() -> None:
    payload = {
        "document": {
            "headers": [
                {"raw": "A:element", "display": "Element"},
                {"raw": "B:definition", "display": "Definition"},
                {"raw": "D:grouping", "display": "Grouping"},
            ],
            "rows": [
                ["AwardID", "Unique award identifier.", "Award"],
                ["AwardID", "Secondary award identifier context.", "Contract"],
                ["", "Row without element name.", "Ignore"],
            ],
        }
    }
    rec = _sample_record(
        SourceDocumentId.USASPENDING_DAIMS,
        CorpusModule.COMPLIANCE,
        "USAspending-DAIMS-v2",
        "usa.json",
    )
    chunks = parse_usaspending_dictionary_json(json.dumps(payload), rec)
    assert len(chunks) == 2
    assert chunks[0].metadata.chunk_id != chunks[1].metadata.chunk_id
    assert chunks[0].metadata.hierarchy.variable_code == "AwardID"
    assert chunks[0].metadata.citation_label == "[USAspending DAIMS, AwardID]"
    assert chunks[1].metadata.hierarchy.chapter_or_component == "Contract"


def test_v04_isolated_release_sharded_and_green(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    corpus_dir = data_dir / "corpus"
    raw_dir = corpus_dir / "raw"
    processed_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    usa_raw = raw_dir / "usa.json"
    usa_payload = json.dumps(
        {
            "document": {
                "headers": [
                    {"raw": "A:element", "display": "Element"},
                    {"raw": "B:definition", "display": "Definition"},
                    {"raw": "D:grouping", "display": "Grouping"},
                ],
                "rows": [["CFDA_Number", "Assistance listing number.", "Grant"]],
            }
        }
    )
    usa_raw.write_text(usa_payload, encoding="utf-8")
    usa_sha = compute_sha256(usa_raw)
    usa_rec = _sample_record(
        SourceDocumentId.USASPENDING_DAIMS,
        CorpusModule.COMPLIANCE,
        "USAspending-DAIMS-v2",
        "usa.json",
    ).model_copy(update={"sha256": usa_sha, "byte_size": usa_raw.stat().st_size})
    usa_chunks = parse_usaspending_dictionary_json(usa_payload, usa_rec)
    write_chunks_jsonl(usa_chunks, processed_dir / "usaspending_daims.jsonl")

    manifest_rec = usa_rec.model_copy(update={"chunk_count": len(usa_chunks)})
    write_manifest(CorpusManifest(generated_at=datetime.now(UTC), sources=[manifest_rec]), corpus_dir)

    rel = build_versioned_release(data_dir, "v0.4", tmp_path / "releases", repo_id="u/r")
    assert rel.static_bundle_summary.sharded is True
    assert rel.capacity_report.browser_ux_status == "GREEN"
    assert rel.dataset_summary.source_count == 1
    assert verify_hf_dataset_export(rel.dataset_summary.output_dir) == []
