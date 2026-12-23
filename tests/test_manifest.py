"""Unit tests for SHA-256 hashing, manifest rendering, and JSONL chunk storage."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import HttpUrl

from public_fiscal_mcp.corpus.ecfr import parse_ecfr_xml
from public_fiscal_mcp.corpus.manifest import (
    compute_sha256,
    load_manifest,
    read_chunks_jsonl,
    write_chunks_jsonl,
    write_manifest,
)
from public_fiscal_mcp.schemas import (
    CorpusManifest,
    CorpusModule,
    CorpusSourceRecord,
    SourceDocumentId,
)

FIXTURE_XML = Path(__file__).parent / "fixtures" / "ecfr_part200_sample.xml"


def test_manifest_markdown_and_json_roundtrip(tmp_path: Path) -> None:
    sha = compute_sha256(FIXTURE_XML)
    record = CorpusSourceRecord(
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
        sha256=sha,
        byte_size=FIXTURE_XML.stat().st_size,
        chunk_count=5,
        notes="Test manifest entry.",
    )
    manifest = CorpusManifest(generated_at=datetime(2026, 12, 21, tzinfo=UTC), sources=[record])
    md_path, json_path = write_manifest(manifest, tmp_path / "corpus")

    markdown = md_path.read_text(encoding="utf-8")
    assert "17 U.S.C. § 105" in markdown
    assert sha in markdown
    assert "`2_cfr_part_200`" in markdown

    reloaded = load_manifest(json_path)
    assert reloaded.sources == [record]


def test_manifest_markdown_avoids_duplicate_effective_date(tmp_path: Path) -> None:
    sha = compute_sha256(FIXTURE_XML)
    record = CorpusSourceRecord(
        source_doc=SourceDocumentId.CFR_2_PART_200,
        module=CorpusModule.COMPLIANCE,
        title="2 CFR Part 200 — Uniform Guidance",
        issuing_agency="OMB / GPO GovInfo",
        official_url=HttpUrl("https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xml/CFR-2025-title2-vol1-part200.xml"),
        version_label="CFR-2025 (2025-01-01)",
        effective_date=date(2025, 1, 1),
        fiscal_year=2025,
        retrieved_at=date(2026, 12, 22),
        local_filename="2_cfr_part_200_2025-01-01.xml",
        sha256=sha,
        byte_size=FIXTURE_XML.stat().st_size,
        chunk_count=5,
    )
    manifest = CorpusManifest(generated_at=datetime(2026, 12, 22, tzinfo=UTC), sources=[record])
    md_path, _ = write_manifest(manifest, tmp_path / "corpus_dup")
    markdown = md_path.read_text(encoding="utf-8")
    assert "CFR-2025 (2025-01-01) (2025-01-01)" not in markdown
    assert "| CFR-2025 (2025-01-01) |" in markdown


def test_chunks_jsonl_roundtrip(tmp_path: Path) -> None:
    sha = compute_sha256(FIXTURE_XML)
    record = CorpusSourceRecord(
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
        sha256=sha,
        byte_size=FIXTURE_XML.stat().st_size,
    )
    chunks = parse_ecfr_xml(FIXTURE_XML, record)
    jsonl_path = tmp_path / "processed" / "2_cfr_part_200.jsonl"
    written = write_chunks_jsonl(chunks, jsonl_path)
    assert written == len(chunks)

    loaded = read_chunks_jsonl(jsonl_path)
    assert loaded == chunks
