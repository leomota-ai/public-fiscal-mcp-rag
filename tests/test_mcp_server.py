"""Unit and integration tests for Phase 3 MCP server, tools, and rate limiting."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime

import httpx
import pytest
from pydantic import HttpUrl

from public_fiscal_mcp.mcp_server import (
    FiscalMCPService,
    SlidingWindowRateLimiter,
    create_http_app,
    create_mcp_server,
)
from public_fiscal_mcp.retrieval import HashingEmbedder, HybridRetriever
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
                "Internal control requirements: The non-Federal entity must establish and maintain "
                "effective internal control over the Federal award that provides reasonable assurance "
                "of compliance with Federal statutes and regulations."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="2_cfr_part_200::200.303(a)::001",
                module=CorpusModule.COMPLIANCE,
                source_doc=SourceDocumentId.CFR_2_PART_200,
                source_title="2 CFR Part 200",
                issuing_agency="OMB / eCFR",
                source_url=HttpUrl("https://www.ecfr.gov/current/title-2/part-200/section-200.303"),
                source_sha256=SHA_A,
                version_label="2026-12-18",
                effective_date=date(2026, 12, 18),
                fiscal_year=2026,
                gasb_applicable=None,
                hierarchy=HierarchyPath(
                    title="2",
                    part="200",
                    subpart="Subpart D",
                    section="200.303",
                    subsection="(a)",
                ),
                breadcrumb="2 CFR Part 200 > Subpart D > § 200.303 > (a)",
                citation_label="[2 CFR § 200.303(a)]",
                cross_references=(),
            ),
        ),
        RegulatoryChunk(
            text=(
                "Principle 10: Design Control Activities. Management should design internal control "
                "activities to achieve objectives and respond to risks, including segregation of duties."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="gao_green_book::principle_10::001",
                module=CorpusModule.COMPLIANCE,
                source_doc=SourceDocumentId.GAO_GREEN_BOOK,
                source_title="GAO Green Book",
                issuing_agency="U.S. GAO",
                source_url=HttpUrl("https://www.gao.gov/greenbook"),
                source_sha256=SHA_B,
                version_label="GAO-25-107721",
                effective_date=date(2025, 1, 1),
                fiscal_year=2025,
                gasb_applicable=None,
                hierarchy=HierarchyPath(
                    chapter_or_component="Control Activities",
                    principle_or_topic="Principle 10",
                    page_start=45,
                    page_end=46,
                ),
                breadcrumb="GAO Green Book > Control Activities > Principle 10",
                citation_label="[GAO Green Book, Principle 10, p. 45]",
                cross_references=(),
            ),
        ),
        RegulatoryChunk(
            text=(
                "F1A01: Total current assets reported by public degree-granting institutions "
                "under GASB Statement 34/35 standards for fiscal year 2022."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="ipeds_finance_gasb::F1A01::2022",
                module=CorpusModule.HIGHER_ED,
                source_doc=SourceDocumentId.IPEDS_FINANCE_GASB,
                source_title="IPEDS Finance (GASB)",
                issuing_agency="NCES",
                source_url=HttpUrl("https://nces.ed.gov/ipeds/use-the-data"),
                source_sha256=SHA_C,
                version_label="FY2022",
                effective_date=date(2022, 7, 1),
                fiscal_year=2022,
                gasb_applicable=True,
                hierarchy=HierarchyPath(
                    form_or_survey="Finance (F1A - GASB)",
                    variable_code="F1A01",
                ),
                breadcrumb="IPEDS Finance (GASB) > F1A > FY2022 > F1A01",
                citation_label="[IPEDS Finance Dictionary, GASB F1A, FY2022, F1A01]",
                cross_references=(),
            ),
        ),
        RegulatoryChunk(
            text=(
                "F1A01: Total current assets reported by public degree-granting institutions "
                "under GASB Statement 34/35 standards for fiscal year 2023, updated for lease guidance."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="ipeds_finance_gasb::F1A01::2023",
                module=CorpusModule.HIGHER_ED,
                source_doc=SourceDocumentId.IPEDS_FINANCE_GASB,
                source_title="IPEDS Finance (GASB)",
                issuing_agency="NCES",
                source_url=HttpUrl("https://nces.ed.gov/ipeds/use-the-data"),
                source_sha256=SHA_C,
                version_label="FY2023",
                effective_date=date(2023, 7, 1),
                fiscal_year=2023,
                gasb_applicable=True,
                hierarchy=HierarchyPath(
                    form_or_survey="Finance (F1A - GASB)",
                    variable_code="F1A01",
                ),
                breadcrumb="IPEDS Finance (GASB) > F1A > FY2023 > F1A01",
                citation_label="[IPEDS Finance Dictionary, GASB F1A, FY2023, F1A01]",
                cross_references=(),
                is_methodology_change=True,
            ),
        ),
    ]


def _sample_manifest() -> CorpusManifest:
    return CorpusManifest(
        generated_at=datetime(2026, 12, 22, 12, 0, tzinfo=UTC),
        sources=[
            CorpusSourceRecord(
                source_doc=SourceDocumentId.CFR_2_PART_200,
                module=CorpusModule.COMPLIANCE,
                title="2 CFR Part 200 (OMB Uniform Guidance)",
                issuing_agency="OMB / eCFR",
                official_url=HttpUrl("https://www.ecfr.gov/current/title-2/part-200"),
                version_label="2026-12-18",
                effective_date=date(2026, 12, 18),
                retrieved_at=date(2026, 12, 22),
                local_filename="2_cfr_part_200.xml",
                sha256=SHA_A,
                byte_size=12345,
                chunk_count=3,
            ),
            CorpusSourceRecord(
                source_doc=SourceDocumentId.GAO_GREEN_BOOK,
                module=CorpusModule.COMPLIANCE,
                title="GAO Green Book",
                issuing_agency="U.S. GAO",
                official_url=HttpUrl("https://www.gao.gov/greenbook"),
                version_label="GAO-25-107721",
                effective_date=date(2025, 1, 1),
                retrieved_at=date(2026, 12, 22),
                local_filename="gao_green_book.pdf",
                sha256=SHA_B,
                byte_size=54321,
                chunk_count=1,
            ),
        ],
    )


def _make_service(*, with_manifest: bool = True) -> FiscalMCPService:
    retriever = HybridRetriever(_sample_chunks(), embedder=HashingEmbedder())
    manifest = _sample_manifest() if with_manifest else None
    return FiscalMCPService(retriever, manifest=manifest)


def test_search_fiscal_guidance_grounded_and_cross_ref() -> None:
    service = _make_service()
    result = service.search_fiscal_guidance("de minimis indirect cost rate 15 percent MTDC", top_k=1)

    assert result.status == AnswerStatus.GROUNDED
    assert len(result.passages) == 1
    assert result.passages[0].citation.citation_id == "[2 CFR § 200.414(f)]"
    cross_ids = {p.citation.citation_id for p in result.cross_references_resolved}
    assert "[2 CFR § 200.413(a)]" in cross_ids


def test_search_fiscal_guidance_filters_and_invalid_values() -> None:
    service = _make_service()
    gasb_result = service.search_fiscal_guidance(
        "total current assets GASB",
        module="higher_ed",
        gasb_only=True,
        fiscal_year=2023,
    )
    assert gasb_result.status == AnswerStatus.GROUNDED
    assert all(p.citation.fiscal_year == 2023 for p in gasb_result.passages)
    assert gasb_result.applied_filters["gasb_applicable"] is True

    with pytest.raises(ValueError, match="Invalid module"):
        service.search_fiscal_guidance("assets", module="invalid_module")

    with pytest.raises(ValueError, match="Invalid source_doc"):
        service.search_fiscal_guidance("assets", source_doc="not_a_source")


def test_search_fiscal_guidance_abstains_out_of_corpus() -> None:
    service = _make_service()
    result = service.search_fiscal_guidance("Brazilian ICMS state tax substitution rate")
    assert result.status == AnswerStatus.ABSTAINED
    assert result.passages == []
    assert result.citations == []
    assert result.abstention_reason


def test_lookup_cfr_section_exact_and_missing() -> None:
    service = _make_service()
    found = service.lookup_cfr_section("2 CFR 200.414(f)")
    assert found.status == AnswerStatus.GROUNDED
    assert found.passages[0].citation.citation_id == "[2 CFR § 200.414(f)]"
    assert any(
        p.citation.citation_id == "[2 CFR § 200.413(a)]" for p in found.cross_references_resolved
    )

    no_xref = service.lookup_cfr_section("200.414(f)", include_cross_references=False)
    assert no_xref.status == AnswerStatus.GROUNDED
    assert no_xref.cross_references_resolved == []

    missing = service.lookup_cfr_section("200.999")
    assert missing.status == AnswerStatus.ABSTAINED
    assert missing.abstention_reason is not None


def test_lookup_ipeds_definition_exact_semantic_and_abstain() -> None:
    service = _make_service()
    exact = service.lookup_ipeds_definition("F1A01", fiscal_year=2023)
    assert exact.status == AnswerStatus.GROUNDED
    assert exact.match_type == "exact_variable"
    assert len(exact.passages) == 1
    assert exact.passages[0].citation.fiscal_year == 2023

    semantic = service.lookup_ipeds_definition("total current assets public institutions")
    assert semantic.status == AnswerStatus.GROUNDED
    assert semantic.match_type == "semantic_search"

    abstained = service.lookup_ipeds_definition("ZZZ999 nonexistent crypto metric")
    assert abstained.status == AnswerStatus.ABSTAINED
    assert abstained.match_type == "none"


def test_compare_rules_two_sources_cross_year_partial_and_abstained() -> None:
    service = _make_service()
    two_source = service.compare_rules(
        "internal control",
        "2_cfr_part_200",
        "gao_green_book",
    )
    assert two_source.status == AnswerStatus.GROUNDED
    assert two_source.side_a.status == AnswerStatus.GROUNDED
    assert two_source.side_b.status == AnswerStatus.GROUNDED

    cross_year = service.compare_rules(
        "current assets GASB",
        "ipeds_finance_gasb",
        "ipeds_finance_gasb",
        fiscal_year_a=2022,
        fiscal_year_b=2023,
    )
    assert cross_year.status == AnswerStatus.GROUNDED
    assert cross_year.side_a.passages[0].citation.fiscal_year == 2022
    assert cross_year.side_b.passages[0].citation.fiscal_year == 2023

    partial = service.compare_rules(
        "de minimis indirect cost rate MTDC",
        "2_cfr_part_200",
        "ipeds_finance_gasb",
    )
    assert partial.status == AnswerStatus.PARTIAL
    assert partial.side_a.status == AnswerStatus.GROUNDED
    assert partial.side_b.status == AnswerStatus.ABSTAINED

    abstained = service.compare_rules(
        "Brazilian ICMS value added tax",
        "2_cfr_part_200",
        "gao_green_book",
    )
    assert abstained.status == AnswerStatus.ABSTAINED


def test_list_corpus_sources_with_and_without_manifest() -> None:
    with_manifest = _make_service(with_manifest=True).list_corpus_sources()
    assert with_manifest.total_chunks == 6
    assert len(with_manifest.sources) == 2
    assert with_manifest.sources[0].sha256 == SHA_A

    without_manifest = _make_service(with_manifest=False).list_corpus_sources()
    assert without_manifest.total_chunks == 6
    assert len(without_manifest.sources) == 3
    assert {s.source_doc for s in without_manifest.sources} == {
        "2_cfr_part_200",
        "gao_green_book",
        "ipeds_finance_gasb",
    }


def test_fastmcp_registers_and_invokes_five_tools() -> None:
    service = _make_service()
    mcp = create_mcp_server(service)

    async def _run() -> None:
        tools = await mcp.list_tools()
        names = {tool.name for tool in tools}
        assert names == {
            "search_fiscal_guidance",
            "lookup_cfr_section",
            "lookup_ipeds_definition",
            "compare_rules",
            "list_corpus_sources",
        }

        result = await mcp.call_tool("lookup_cfr_section", {"section_id": "2 CFR 200.414(f)"})
        # FastMCP may return (content_blocks, structured_dict) or a list of content blocks.
        blocks = result[0] if isinstance(result, tuple) else result
        payload = json.loads(blocks[0].text)
        assert payload["status"] == "grounded"
        assert payload["passages"][0]["citation"]["citation_id"] == "[2 CFR § 200.414(f)]"

        sources_res = await mcp.call_tool("list_corpus_sources", {})
        sources_blocks = sources_res[0] if isinstance(sources_res, tuple) else sources_res
        sources_payload = json.loads(sources_blocks[0].text)
        assert sources_payload["total_chunks"] == 6

    asyncio.run(_run())


def test_sliding_window_rate_limiter_expiry() -> None:
    now = 100.0
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0, clock=lambda: now)

    allowed, remaining, retry = limiter.check("1.2.3.4")
    assert (allowed, remaining, retry) == (True, 1, 0.0)

    allowed, remaining, retry = limiter.check("1.2.3.4")
    assert (allowed, remaining, retry) == (True, 0, 0.0)

    allowed, remaining, retry = limiter.check("1.2.3.4")
    assert allowed is False
    assert remaining == 0
    assert retry == pytest.approx(10.0)

    # Another IP is isolated.
    allowed_other, remaining_other, _ = limiter.check("5.6.7.8")
    assert (allowed_other, remaining_other) == (True, 1)

    now = 110.5
    allowed_after, remaining_after, _ = limiter.check("1.2.3.4")
    assert (allowed_after, remaining_after) == (True, 1)


def test_http_health_exempt_and_rate_limit_middleware() -> None:
    app = create_http_app(_make_service(), rate_limit_requests=2, rate_limit_window_seconds=60.0)

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # /health is exempt even when called more than rate_limit_requests times.
            for _ in range(4):
                health = await client.get("/health", headers={"X-Forwarded-For": "10.0.0.1"})
                assert health.status_code == 200
                body = health.json()
                assert body["status"] == "ok"
                assert body["total_chunks"] == 6

            # Non-exempt route gets rate-limited per IP via X-Forwarded-For.
            r1 = await client.get("/unknown", headers={"X-Forwarded-For": "10.0.0.2"})
            r2 = await client.get("/unknown", headers={"X-Forwarded-For": "10.0.0.2"})
            r3 = await client.get("/unknown", headers={"X-Forwarded-For": "10.0.0.2"})
            r_other = await client.get("/unknown", headers={"X-Forwarded-For": "10.0.0.3"})

            assert r1.headers.get("X-RateLimit-Limit") == "2"
            assert r1.headers.get("X-RateLimit-Remaining") == "1"
            assert r2.headers.get("X-RateLimit-Remaining") == "0"
            assert r3.status_code == 429
            assert "Retry-After" in r3.headers
            assert r3.json()["error"] == "rate_limit_exceeded"
            assert r_other.status_code != 429

    asyncio.run(_run())
