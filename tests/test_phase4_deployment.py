"""Tests for Phase 4 deployment: HF Dataset packager, Gradio demo, formatting, and metadata."""

from __future__ import annotations

import json
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

import gradio as gr
import httpx
import pytest
from pydantic import HttpUrl

from public_fiscal_mcp.corpus.hf_dataset import (
    export_hf_dataset,
    verify_hf_dataset_export,
)
from public_fiscal_mcp.corpus.manifest import (
    compute_sha256,
    write_chunks_jsonl,
    write_manifest,
)
from public_fiscal_mcp.demo.app import build_demo, run_grounded_query
from public_fiscal_mcp.demo.formatting import (
    format_cfr_result,
    format_compare_result,
    format_grounded_answer,
    format_ipeds_result,
    format_search_result,
    format_sources_markdown,
)
from public_fiscal_mcp.engine.providers import (
    HuggingFaceInferenceProvider,
    OpenAICompatibleProvider,
)
from public_fiscal_mcp.mcp_server.tools import FiscalMCPService
from public_fiscal_mcp.retrieval.embeddings import HashingEmbedder
from public_fiscal_mcp.retrieval.hybrid import HybridRetriever
from public_fiscal_mcp.schemas import (
    AnswerStatus,
    CorpusManifest,
    CorpusModule,
    CorpusSourceRecord,
    HierarchyPath,
    RegulatoryChunk,
    RegulatoryChunkMetadata,
    SourceDocumentId,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_sample_chunks() -> list[RegulatoryChunk]:
    fake_sha = "0" * 64
    return [
        RegulatoryChunk(
            text=(
                "Any non-Federal entity that does not have a current negotiated indirect cost rate "
                "may elect to charge a de minimis rate of 15 percent of modified total direct costs "
                "(MTDC). See also 2 CFR 200.303 regarding internal controls."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="cfr_200_414_f",
                source_doc=SourceDocumentId.CFR_2_PART_200,
                source_title="2 CFR Part 200 — Uniform Guidance",
                issuing_agency="OMB / eCFR",
                source_sha256=fake_sha,
                module=CorpusModule.COMPLIANCE,
                version_label="2026-12-18",
                effective_date=date(2026, 12, 18),
                source_url=HttpUrl("https://www.ecfr.gov/current/title-2/part-200/section-200.414"),
                hierarchy=HierarchyPath(title="2", part="200", subpart="Subpart E", section="200.414", subsection="(f)"),
                breadcrumb="2 CFR Part 200 > Subpart E > § 200.414 > (f)",
                citation_label="[2 CFR § 200.414(f)]",
                cross_references=("2 CFR § 200.303",),
                token_estimate=42,
            ),
        ),
        RegulatoryChunk(
            text=(
                "The non-Federal entity must establish and maintain effective internal control over "
                "the Federal award that provides reasonable assurance of compliance with Federal statutes."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="cfr_200_303",
                source_doc=SourceDocumentId.CFR_2_PART_200,
                source_title="2 CFR Part 200 — Uniform Guidance",
                issuing_agency="OMB / eCFR",
                source_sha256=fake_sha,
                module=CorpusModule.COMPLIANCE,
                version_label="2026-12-18",
                effective_date=date(2026, 12, 18),
                source_url=HttpUrl("https://www.ecfr.gov/current/title-2/part-200/section-200.303"),
                hierarchy=HierarchyPath(title="2", part="200", subpart="Subpart D", section="200.303"),
                breadcrumb="2 CFR Part 200 > Subpart D > § 200.303",
                citation_label="[2 CFR § 200.303]",
                cross_references=(),
                token_estimate=30,
            ),
        ),
        RegulatoryChunk(
            text=(
                "Management should design control activities to achieve objectives and respond to risks. "
                "Control activities include internal control policies and segregation of duties."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="gao_p10_45",
                source_doc=SourceDocumentId.GAO_GREEN_BOOK,
                source_title="GAO Green Book (2025)",
                issuing_agency="GAO",
                source_sha256=fake_sha,
                module=CorpusModule.COMPLIANCE,
                version_label="GAO-25-107721",
                effective_date=date(2025, 5, 1),
                source_url=HttpUrl("https://www.gao.gov/assets/gao-25-107721.pdf"),
                hierarchy=HierarchyPath(principle_or_topic="Principle 10", page_start=45, page_end=45),
                breadcrumb="GAO Green Book > Principle 10 > p. 45",
                citation_label="[GAO Green Book, Principle 10, p. 45]",
                cross_references=(),
                token_estimate=26,
            ),
        ),
        RegulatoryChunk(
            text="F1A01: Current assets for public institutions reporting under GASB standards.",
            metadata=RegulatoryChunkMetadata(
                chunk_id="ipeds_f1a01",
                source_doc=SourceDocumentId.IPEDS_FINANCE_GASB,
                source_title="NCES IPEDS Finance Data Dictionary (F1A GASB)",
                issuing_agency="NCES",
                source_sha256=fake_sha,
                module=CorpusModule.HIGHER_ED,
                version_label="FY2023-F1A",
                fiscal_year=2023,
                source_url=HttpUrl("https://nces.ed.gov/ipeds/datacenter/data/F2223_F1A_Dict.zip"),
                hierarchy=HierarchyPath(form_or_survey="Finance (F1A - GASB)", variable_code="F1A01"),
                breadcrumb="IPEDS Finance (GASB F1A) > FY2023 > F1A01",
                citation_label="[IPEDS Finance Dictionary, GASB F1A, FY2023, F1A01]",
                gasb_applicable=True,
                cross_references=(),
                token_estimate=16,
            ),
        ),
    ]


def _make_sample_service() -> FiscalMCPService:
    chunks = _make_sample_chunks()
    retriever = HybridRetriever(chunks, embedder=HashingEmbedder())
    return FiscalMCPService(retriever)


def _write_synthetic_data_dir(base: Path) -> Path:
    chunks = _make_sample_chunks()
    corpus_dir = base / "corpus"
    raw_dir = corpus_dir / "raw"
    processed_dir = base / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[SourceDocumentId, list[RegulatoryChunk]] = {}
    for ch in chunks:
        grouped.setdefault(ch.metadata.source_doc, []).append(ch)

    records: list[CorpusSourceRecord] = []
    for source_id, src_chunks in sorted(grouped.items(), key=lambda pair: pair[0].value):
        raw_file = raw_dir / f"{source_id.value}.txt"
        raw_file.write_text(f"synthetic raw {source_id.value}", encoding="utf-8")
        write_chunks_jsonl(src_chunks, processed_dir / f"{source_id.value}.jsonl")
        first = src_chunks[0].metadata
        records.append(
            CorpusSourceRecord(
                source_doc=source_id,
                module=first.module,
                title=f"Synthetic {source_id.value}",
                issuing_agency="U.S. Federal Government",
                official_url=first.source_url,
                version_label=first.version_label,
                effective_date=first.effective_date,
                fiscal_year=first.fiscal_year,
                retrieved_at=date(2026, 12, 22),
                local_filename=raw_file.name,
                sha256=compute_sha256(raw_file),
                byte_size=raw_file.stat().st_size,
                chunk_count=len(src_chunks),
            )
        )

    manifest = CorpusManifest(generated_at=datetime.now(UTC), sources=records)
    write_manifest(manifest, corpus_dir)
    return base


def test_hf_dataset_export_and_tamper_detection(tmp_path: Path) -> None:
    data_dir = _write_synthetic_data_dir(tmp_path / "data")
    export_dir = tmp_path / "export"

    summary = export_hf_dataset(data_dir, export_dir, repo_id="demo-user/public-fiscal-corpus")

    assert summary.source_count == 3
    assert summary.total_chunks == 4
    assert summary.dataset_card_path.exists()
    assert summary.checksums_path.exists()
    assert (export_dir / "processed" / "2_cfr_part_200.jsonl").exists()
    assert (export_dir / "manifest.json").exists()
    assert (export_dir / "MANIFEST.md").exists()

    card_text = summary.dataset_card_path.read_text(encoding="utf-8")
    assert card_text.startswith("---\n")
    assert "license: cc0-1.0" in card_text
    assert "17 U.S.C. § 105" in card_text
    assert "demo-user/public-fiscal-corpus" in card_text

    assert verify_hf_dataset_export(export_dir) == []

    # Tamper with an exported JSONL file and confirm SHA-256 verification catches it
    tampered = export_dir / "processed" / "gao_green_book.jsonl"
    tampered.write_text(tampered.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    errors = verify_hf_dataset_export(export_dir)
    assert any("SHA-256 mismatch" in err for err in errors)


def test_demo_formatting_outputs() -> None:
    service = _make_sample_service()

    grounded = run_grounded_query(
        service,
        "What is the de minimis indirect cost rate under 2 CFR 200.414(f)?",
        synthesis_mode="extractive",
    )
    grounded_md = format_grounded_answer(grounded)
    assert "`GROUNDED`" in grounded_md
    assert "[2 CFR § 200.414(f)]" in grounded_md

    abstained = run_grounded_query(
        service,
        "What is the current cryptocurrency capital gains tax rate in Brazil?",
        synthesis_mode="extractive",
    )
    abstained_md = format_grounded_answer(abstained)
    assert "`ABSTAINED`" in abstained_md

    search_md = format_search_result(
        service.search_fiscal_guidance("de minimis indirect cost rate", source_doc="2_cfr_part_200")
    )
    assert "Search Guidance:" in search_md
    assert "[2 CFR § 200.414(f)]" in search_md

    cfr_md = format_cfr_result(service.lookup_cfr_section("2 CFR 200.414(f)"))
    assert "2 CFR Part 200 Lookup:" in cfr_md
    assert "[2 CFR § 200.303]" in cfr_md

    ipeds_md = format_ipeds_result(service.lookup_ipeds_definition("F1A01", fiscal_year=2023))
    assert "exact_variable" in ipeds_md
    assert "F1A01" in ipeds_md

    cmp_md = format_compare_result(
        service.compare_rules(
            "internal control",
            "2_cfr_part_200",
            "gao_green_book",
        )
    )
    assert "Source A" in cmp_md
    assert "Source B" in cmp_md

    sources_md = format_sources_markdown(service.list_corpus_sources())
    assert "17 U.S.C. § 105" in sources_md
    assert "`2_cfr_part_200`" in sources_md


def test_run_grounded_query_byok_and_no_secret_leak() -> None:
    service = _make_sample_service()
    secret_token = "hf_super_secret_test_token_12345"

    with pytest.raises(ValueError, match="HF API token"):
        run_grounded_query(
            service,
            "de minimis indirect cost rate",
            synthesis_mode="huggingface",
            api_token=None,
            oauth_token=None,
        )

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {secret_token}"
        payload = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "Eligible entities may charge a 15 percent de minimis rate "
                            "of MTDC [2 CFR § 200.414(f)]."
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=payload)

    client = httpx.Client(transport=httpx.MockTransport(_mock_handler))
    hf_provider = HuggingFaceInferenceProvider(
        model="meta-llama/Llama-3.1-8B-Instruct",
        api_key=secret_token,
        client=client,
    )
    hf_answer = run_grounded_query(
        service,
        "What is the de minimis indirect cost rate?",
        provider_override=hf_provider,
    )
    assert hf_answer.status == AnswerStatus.GROUNDED
    assert secret_token not in hf_answer.model_dump_json()

    openai_provider = OpenAICompatibleProvider(
        base_url="http://mock.local/v1",
        model="mock-model",
        api_key=secret_token,
        client=client,
    )
    openai_answer = run_grounded_query(
        service,
        "What is the de minimis indirect cost rate?",
        provider_override=openai_provider,
    )
    assert openai_answer.status == AnswerStatus.GROUNDED
    assert secret_token not in openai_answer.model_dump_json()


def test_build_demo_creates_gradio_blocks() -> None:
    service = _make_sample_service()
    demo = build_demo(service)
    assert isinstance(demo, gr.Blocks)
    assert demo.title == "Public Fiscal MCP-RAG"


def test_release_and_space_metadata_consistency() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    citation_cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    space_readme = (REPO_ROOT / "deploy" / "hf_space" / "README.md").read_text(encoding="utf-8")

    expected_version = pyproject["project"]["version"]
    assert zenodo["version"] == expected_version
    assert zenodo["license"] == "Apache-2.0"
    assert zenodo["upload_type"] == "software"

    assert f"version: {expected_version}" in citation_cff
    assert "license: Apache-2.0" in citation_cff
    assert "cff-version: 1.2.0" in citation_cff

    assert space_readme.startswith("---\n")
    assert "sdk: gradio" in space_readme
    assert "app_file: app.py" in space_readme
    assert "license: apache-2.0" in space_readme
