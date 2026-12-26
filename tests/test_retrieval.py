"""Unit tests for Phase 2 hybrid retrieval (BM25, dense, RRF, filters, lookups)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from pydantic import HttpUrl

from public_fiscal_mcp.retrieval import (
    BM25Index,
    DenseIndex,
    HashingEmbedder,
    HybridRetriever,
    MetadataFilter,
    filter_to_dict,
    matches_filter,
    normalize_cfr_section,
    reciprocal_rank_fusion,
    tokenize_regulatory,
)
from public_fiscal_mcp.schemas import (
    CorpusModule,
    HierarchyPath,
    RegulatoryChunk,
    RegulatoryChunkMetadata,
    SourceDocumentId,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _sample_chunks() -> list[RegulatoryChunk]:
    return [
        RegulatoryChunk(
            text=(
                "Any non-Federal entity that does not have a current negotiated indirect (F&A) cost "
                "rate may elect to charge a de minimis rate of 15 percent of modified total direct "
                "costs (MTDC). See 2 CFR § 200.413 for direct cost principles."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="2_cfr_part_200::200.414(f)::001",
                module=CorpusModule.COMPLIANCE,
                source_doc=SourceDocumentId.CFR_2_PART_200,
                source_title="2 CFR Part 200",
                issuing_agency="OMB / eCFR",
                source_url=HttpUrl("https://www.ecfr.gov/current/title-2/part-200/section-200.414"),
                source_sha256=SHA_A,
                version_label="2026-12-18",
                effective_date=date(2026, 12, 18),
                fiscal_year=2026,
                gasb_applicable=None,
                hierarchy=HierarchyPath(
                    title="2",
                    part="200",
                    subpart="Subpart E",
                    section="200.414",
                    subsection="(f)",
                ),
                breadcrumb="2 CFR Part 200 > Subpart E > § 200.414 > (f)",
                citation_label="[2 CFR § 200.414(f)]",
                cross_references=("2 CFR § 200.413",),
            ),
        ),
        RegulatoryChunk(
            text=(
                "Direct costs are those costs that can be identified specifically with a particular "
                "final cost objective, such as a Federal award, or other internally or externally "
                "funded activity."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="2_cfr_part_200::200.413(a)::001",
                module=CorpusModule.COMPLIANCE,
                source_doc=SourceDocumentId.CFR_2_PART_200,
                source_title="2 CFR Part 200",
                issuing_agency="OMB / eCFR",
                source_url=HttpUrl("https://www.ecfr.gov/current/title-2/part-200/section-200.413"),
                source_sha256=SHA_A,
                version_label="2026-12-18",
                effective_date=date(2026, 12, 18),
                fiscal_year=2026,
                gasb_applicable=None,
                hierarchy=HierarchyPath(
                    title="2",
                    part="200",
                    subpart="Subpart E",
                    section="200.413",
                    subsection="(a)",
                ),
                breadcrumb="2 CFR Part 200 > Subpart E > § 200.413 > (a)",
                citation_label="[2 CFR § 200.413(a)]",
                cross_references=(),
            ),
        ),
        RegulatoryChunk(
            text=(
                "Principle 10: Design Control Activities. Management should design control "
                "activities to achieve objectives and respond to risks, including segregation of duties."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="gao_green_book::principle_10::p62::01",
                module=CorpusModule.COMPLIANCE,
                source_doc=SourceDocumentId.GAO_GREEN_BOOK,
                source_title="GAO Green Book",
                issuing_agency="GAO",
                source_url=HttpUrl("https://www.gao.gov/assets/gao-25-107721.pdf"),
                source_sha256=SHA_B,
                version_label="GAO-25-107721",
                effective_date=date(2025, 5, 1),
                fiscal_year=2025,
                gasb_applicable=None,
                hierarchy=HierarchyPath(
                    chapter_or_component="Control Activities",
                    principle_or_topic="Principle 10",
                    page_start=62,
                    page_end=62,
                ),
                breadcrumb="GAO Green Book > Control Activities > Principle 10",
                citation_label="[GAO Green Book, Principle 10, p. 62]",
                cross_references=(),
            ),
        ),
        RegulatoryChunk(
            text=(
                "F1A01 — Total current assets includes cash and equivalents, investments, and "
                "accounts receivable reported under GASB Statement 63 and 65."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="ipeds_finance_gasb::f1a::f1a01",
                module=CorpusModule.HIGHER_ED,
                source_doc=SourceDocumentId.IPEDS_FINANCE_GASB,
                source_title="IPEDS Finance Data Dictionary (F1A)",
                issuing_agency="NCES",
                source_url=HttpUrl("https://nces.ed.gov/ipeds/datacenter/data/F2223_F1A_Dict.zip"),
                source_sha256=SHA_C,
                version_label="FY2023-F1A",
                effective_date=None,
                fiscal_year=2023,
                gasb_applicable=True,
                hierarchy=HierarchyPath(
                    section="F1A01",
                    form_or_survey="Finance (F1A - Public GASB, FY2023)",
                    variable_code="F1A01",
                ),
                breadcrumb="IPEDS Finance (FY2023) > Public GASB (F1A) > F1A01",
                citation_label="[IPEDS Finance Dictionary, GASB F1A, FY2023, F1A01]",
                cross_references=(),
                is_methodology_change=True,
            ),
        ),
    ]


def test_tokenize_regulatory_preserves_codes() -> None:
    tokens = tokenize_regulatory("Under 2 CFR § 200.414(f), F&A indirect costs and F1A01 apply.")
    assert "200.414(f)" in tokens
    assert "200.414" in tokens
    assert "f&a" in tokens
    assert "f1a01" in tokens


def test_normalize_cfr_section() -> None:
    assert normalize_cfr_section("2 CFR § 200.414(f)") == ("200.414", "(f)")
    assert normalize_cfr_section("2 CFR § 180.300") == ("180.300", None)
    assert normalize_cfr_section("34 CFR § 668.22(a)") == ("668.22", "(a)")
    assert normalize_cfr_section("45 CFR § 75.414(f)") == ("75.414", "(f)")
    assert normalize_cfr_section("§ 200.414") == ("200.414", None)
    assert normalize_cfr_section("200.414(c)(1)") == ("200.414", "(c)(1)")
    assert normalize_cfr_section("F1A01") is None


def test_bm25_ranks_exact_cfr_and_ipeds_first() -> None:
    chunks = _sample_chunks()
    index = BM25Index(chunks)

    cfr_hits = index.search("200.414(f) de minimis F&A", top_k=3)
    assert cfr_hits
    assert chunks[cfr_hits[0][0]].metadata.chunk_id == "2_cfr_part_200::200.414(f)::001"

    ipeds_hits = index.search("F1A01 total current assets", top_k=3)
    assert ipeds_hits
    assert chunks[ipeds_hits[0][0]].metadata.chunk_id == "ipeds_finance_gasb::f1a::f1a01"


def test_dense_index_round_trip(tmp_path: Path) -> None:
    embedder = HashingEmbedder(dimension=128)
    docs = [
        "indirect F&A de minimis cost rate federal awards",
        "control activities segregation of duties internal control",
        "GASB current assets cash and equivalents IPEDS F1A01",
    ]
    index = DenseIndex(embedder.embed_documents(docs), model_name=embedder.model_name)
    q_vec = embedder.embed_query("de minimis indirect cost rate")

    hits_before = index.search(q_vec, top_k=3)
    assert hits_before[0][0] == 0
    assert hits_before[0][1] > 0.0

    index_dir = tmp_path / "dense_idx"
    index.save(index_dir)
    loaded = DenseIndex.load(index_dir)
    hits_after = loaded.search(q_vec, top_k=3)
    assert [h[0] for h in hits_after] == [h[0] for h in hits_before]
    assert hits_after[0][1] == pytest.approx(hits_before[0][1], rel=1e-5)


def test_reciprocal_rank_fusion_exact_scores_and_tie_break() -> None:
    fused = reciprocal_rank_fusion(
        [(2, 5.0), (1, 4.0)],
        [(1, 0.9), (0, 0.8)],
        k=60,
        bm25_weight=1.0,
        dense_weight=1.0,
    )
    # idx 1: 1/62 + 1/61; idx 2: 1/61; idx 0: 1/62
    assert [idx for idx, _ in fused] == [1, 2, 0]
    assert fused[0][1] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0)
    assert fused[1][1] == pytest.approx(1.0 / 61.0)
    assert fused[2][1] == pytest.approx(1.0 / 62.0)

    # Exact tie breaks deterministically by lower doc index
    tied = reciprocal_rank_fusion([(5, 1.0)], [(2, 1.0)], k=60)
    assert [idx for idx, _ in tied] == [2, 5]


def test_metadata_filters_strict() -> None:
    cfr_chunk, _direct_chunk, gao_chunk, ipeds_chunk = _sample_chunks()

    assert matches_filter(cfr_chunk, MetadataFilter(module=CorpusModule.COMPLIANCE))
    assert not matches_filter(ipeds_chunk, MetadataFilter(module=CorpusModule.COMPLIANCE))

    assert matches_filter(cfr_chunk, MetadataFilter(section="2 CFR § 200.414(f)"))
    assert not matches_filter(cfr_chunk, MetadataFilter(section="2 CFR § 200.414(a)"))
    assert matches_filter(cfr_chunk, MetadataFilter(section="200.414"))

    assert matches_filter(ipeds_chunk, MetadataFilter(gasb_applicable=True, fiscal_year=2023))
    assert not matches_filter(cfr_chunk, MetadataFilter(gasb_applicable=True))
    assert matches_filter(ipeds_chunk, MetadataFilter(is_methodology_change=True))

    assert matches_filter(gao_chunk, MetadataFilter(effective_date=date(2025, 5, 1)))
    assert not matches_filter(ipeds_chunk, MetadataFilter(effective_date_from=date(2020, 1, 1)))
    assert matches_filter(
        cfr_chunk,
        MetadataFilter(effective_date_from=date(2026, 1, 1), effective_date_to=date(2026, 12, 31)),
    )

    as_dict = filter_to_dict(
        MetadataFilter(
            module=CorpusModule.HIGHER_ED,
            gasb_applicable=True,
            effective_date_from=date(2024, 1, 1),
        )
    )
    assert as_dict == {
        "module": "higher_ed",
        "gasb_applicable": True,
        "effective_date_from": "2024-01-01",
    }


def test_hybrid_retriever_lookups_and_cross_refs() -> None:
    retriever = HybridRetriever(_sample_chunks())

    exact_cfr = retriever.lookup_cfr_section("2 CFR § 200.414(f)")
    assert len(exact_cfr) == 1
    assert exact_cfr[0].metadata.citation_label == "[2 CFR § 200.414(f)]"

    exact_ipeds = retriever.lookup_ipeds_definition("F1A01", fiscal_year=2023)
    assert len(exact_ipeds) == 1
    assert exact_ipeds[0].chunk.metadata.hierarchy.variable_code == "F1A01"

    fallback_ipeds = retriever.lookup_ipeds_definition("cash and equivalents GASB", fiscal_year=2023)
    assert fallback_ipeds
    assert fallback_ipeds[0].chunk.metadata.source_doc == SourceDocumentId.IPEDS_FINANCE_GASB

    resolved = retriever.resolve_cross_references(exact_cfr, max_refs=3)
    assert len(resolved) == 1
    assert resolved[0][0] == "2 CFR § 200.413"
    assert resolved[0][1].metadata.chunk_id == "2_cfr_part_200::200.413(a)::001"
