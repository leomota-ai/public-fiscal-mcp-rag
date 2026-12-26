"""Tests for v0.3 features: federal PDF parser, v0.3 profile, and sharded static bundles."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import HttpUrl

from public_fiscal_mcp.corpus.federal_docs import (
    FEDERAL_PDF_SPECS,
    parse_structured_pdf_pages,
)
from public_fiscal_mcp.corpus.hf_dataset import verify_hf_dataset_export
from public_fiscal_mcp.corpus.manifest import (
    compute_sha256,
    write_chunks_jsonl,
    write_manifest,
)
from public_fiscal_mcp.corpus.profiles import get_profile
from public_fiscal_mcp.corpus.static_bundle import (
    build_versioned_release,
    compute_cloudflare_capacity_report,
    export_static_bundle,
)
from public_fiscal_mcp.schemas import (
    CorpusManifest,
    CorpusModule,
    CorpusSourceRecord,
    SourceDocumentId,
)


def _sample_record(source_doc: SourceDocumentId, version_label: str, filename: str) -> CorpusSourceRecord:
    return CorpusSourceRecord(
        source_doc=source_doc,
        module=CorpusModule.COMPLIANCE,
        title=f"Sample {source_doc.value}",
        issuing_agency="U.S. Federal Government",
        official_url=HttpUrl("https://www.gao.gov/assets/gao-24-106786.pdf"),
        version_label=version_label,
        effective_date=date(2025, 12, 15),
        fiscal_year=2024,
        retrieved_at=date(2026, 12, 26),
        local_filename=filename,
        sha256="a" * 64,
        byte_size=1234,
        chunk_count=0,
    )


def test_parse_structured_pdf_pages_extracts_hierarchy_and_cfr_xrefs() -> None:
    record = _sample_record(SourceDocumentId.GAO_YELLOW_BOOK, "GAO-24-106786", "yb.pdf")
    pages = [
        (
            1,
            "Page 12\n\nChapter 5: Quality Management, Engagement Quality Reviews, and Peer Review\n\n"
            "5.01 Audit organizations must design a system of quality management aligned with "
            "2 CFR 200.303 and 2 CFR § 200.501(a) for single audits.",
        ),
        (
            2,
            "Page 13\n\n5.02 Leadership responsibilities include monitoring deficiencies and "
            "remediating quality risks in accordance with Government Auditing Standards.",
        ),
    ]
    chunks = parse_structured_pdf_pages(pages, record)
    assert len(chunks) == 2
    first = chunks[0]
    assert first.metadata.source_doc == SourceDocumentId.GAO_YELLOW_BOOK
    assert first.metadata.hierarchy.page_start == 12
    assert first.metadata.hierarchy.chapter_or_component is not None
    assert "Chapter 5" in first.metadata.hierarchy.chapter_or_component
    assert first.metadata.hierarchy.section == "5.01"
    assert "2 CFR 200.303" in first.metadata.cross_references
    assert first.metadata.citation_label.startswith("[GAO Yellow Book (GAO-24-106786),")


def test_v03_profile_includes_new_sources_and_specs_registered() -> None:
    profile_v03 = get_profile("v0.3")
    profile_v02 = get_profile("v0.2")
    assert profile_v02.sources.issubset(profile_v03.sources)
    for expected in (
        SourceDocumentId.GAO_YELLOW_BOOK,
        SourceDocumentId.OMB_COMPLIANCE_SUPPLEMENT,
        SourceDocumentId.NSF_PAPPG,
        SourceDocumentId.NIH_GPS,
        SourceDocumentId.ED_FSA_HANDBOOK,
    ):
        assert expected in profile_v03.sources
    assert "gao_yellow_book_2024" in FEDERAL_PDF_SPECS
    assert "omb_cs_2026_part3" in FEDERAL_PDF_SPECS
    assert "nsf_pappg_24_1" in FEDERAL_PDF_SPECS


def test_sharded_static_bundle_and_v03_isolated_release(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    corpus_dir = data_dir / "corpus"
    raw_dir = corpus_dir / "raw"
    processed_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)

    yb_rec = _sample_record(SourceDocumentId.GAO_YELLOW_BOOK, "GAO-24-106786", "yb.pdf")
    nsf_rec = _sample_record(SourceDocumentId.NSF_PAPPG, "NSF-24-1", "nsf.pdf")
    yb_raw = raw_dir / "yb.pdf"
    nsf_raw = raw_dir / "nsf.pdf"
    yb_raw.write_text("yb content", encoding="utf-8")
    nsf_raw.write_text("nsf content", encoding="utf-8")

    yb_chunks = parse_structured_pdf_pages(
        [(1, "Page 1\n\nChapter 1: Foundation\n\n1.01 Auditing standards apply to federal awards.")],
        yb_rec.model_copy(update={"sha256": compute_sha256(yb_raw)}),
    )
    nsf_chunks = parse_structured_pdf_pages(
        [(1, "Page 1\n\nChapter I: Pre-Submission Information\n\n1.02 NSF proposal rules.")],
        nsf_rec.model_copy(update={"sha256": compute_sha256(nsf_raw)}),
    )

    write_chunks_jsonl(yb_chunks, processed_dir / "gao_yellow_book.jsonl")
    write_chunks_jsonl(nsf_chunks, processed_dir / "nsf_pappg.jsonl")

    manifest_records = [
        yb_rec.model_copy(
            update={
                "sha256": compute_sha256(yb_raw),
                "byte_size": yb_raw.stat().st_size,
                "chunk_count": len(yb_chunks),
            }
        ),
        nsf_rec.model_copy(
            update={
                "sha256": compute_sha256(nsf_raw),
                "byte_size": nsf_raw.stat().st_size,
                "chunk_count": len(nsf_chunks),
            }
        ),
    ]
    write_manifest(CorpusManifest(generated_at=datetime.now(UTC), sources=manifest_records), corpus_dir)

    out_dir = tmp_path / "sharded-site"
    summary = export_static_bundle(data_dir, out_dir, shard_by_source=True)
    assert summary.sharded is True
    assert summary.shard_count == 2
    assert (out_dir / "shards" / "index.json").exists()
    assert (out_dir / "shards" / "gao_yellow_book.json").exists()
    assert (out_dir / "shards" / "nsf_pappg.json").exists()
    assert not (out_dir / "corpus_bundle.json").exists()

    idx = json.loads((out_dir / "shards" / "index.json").read_text(encoding="utf-8"))
    assert idx["sharded"] is True
    assert idx["total_chunks"] == 2
    assert len(idx["shards"]) == 2

    cap = compute_cloudflare_capacity_report(data_dir, bundle_dir=out_dir)
    assert cap.sharded is True
    assert cap.shard_count == 2
    assert cap.fits_cf_pages_single_file is True
    assert cap.browser_ux_status == "GREEN"
    assert "sharded" in cap.render_markdown()

    rel = build_versioned_release(data_dir, "v0.3", tmp_path / "releases", repo_id="u/r")
    assert rel.static_bundle_summary.sharded is True
    assert rel.dataset_summary.source_count == 2
    assert verify_hf_dataset_export(rel.dataset_summary.output_dir) == []
