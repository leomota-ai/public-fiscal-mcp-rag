"""Unit tests for Phase 2 citation-grounded answer engine and LLM provider adapters."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date

import httpx
from pydantic import HttpUrl

from public_fiscal_mcp.engine import (
    AnswerEngine,
    HuggingFaceInferenceProvider,
    LLMMessage,
    LLMResponse,
    OpenAICompatibleProvider,
)
from public_fiscal_mcp.retrieval import HybridRetriever, MetadataFilter
from public_fiscal_mcp.schemas import (
    DEFAULT_ABSTENTION_MESSAGE,
    AnswerStatus,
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
                "costs (MTDC). See 2 CFR § 200.413 for direct costs."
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
                "final cost objective, such as a Federal award."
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
                hierarchy=HierarchyPath(
                    title="2",
                    part="200",
                    subpart="Subpart E",
                    section="200.413",
                    subsection="(a)",
                ),
                breadcrumb="2 CFR Part 200 > Subpart E > § 200.413 > (a)",
                citation_label="[2 CFR § 200.413(a)]",
            ),
        ),
        RegulatoryChunk(
            text=(
                "Principle 10: Design Control Activities. Management should design control "
                "activities to achieve objectives and respond to risks."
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
                hierarchy=HierarchyPath(
                    chapter_or_component="Control Activities",
                    principle_or_topic="Principle 10",
                    page_start=62,
                    page_end=62,
                ),
                breadcrumb="GAO Green Book > Control Activities > Principle 10",
                citation_label="[GAO Green Book, Principle 10, p. 62]",
            ),
        ),
        RegulatoryChunk(
            text=(
                "F1A01 — Total current assets includes cash and equivalents, investments, and "
                "accounts receivable under GASB Statement 63 and 65."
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
                fiscal_year=2023,
                gasb_applicable=True,
                hierarchy=HierarchyPath(
                    section="F1A01",
                    form_or_survey="Finance (F1A - Public GASB, FY2023)",
                    variable_code="F1A01",
                ),
                breadcrumb="IPEDS Finance (FY2023) > Public GASB (F1A) > F1A01",
                citation_label="[IPEDS Finance Dictionary, GASB F1A, FY2023, F1A01]",
            ),
        ),
    ]


class _FakeProvider:
    def __init__(self, reply: str) -> None:
        self._reply = reply

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return "fake-model"

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        del messages, temperature, max_tokens
        return LLMResponse(text=self._reply, model=self.model_name, provider=self.provider_name)


def test_extractive_grounded_answer_and_cross_refs() -> None:
    retriever = HybridRetriever(_sample_chunks())
    engine = AnswerEngine(retriever)

    result = engine.answer(
        "What is the de minimis indirect cost rate under 2 CFR 200.414(f)?",
        top_k=1,
    )
    assert result.status == AnswerStatus.GROUNDED
    assert "[2 CFR § 200.414(f)]" in result.answer
    assert any(c.citation_id == "[2 CFR § 200.414(f)]" for c in result.citations)
    assert "2 CFR § 200.413" in result.cross_references_resolved


def test_abstention_on_out_of_corpus_and_empty_filter() -> None:
    retriever = HybridRetriever(_sample_chunks())
    engine = AnswerEngine(retriever)

    ooc = engine.answer("What is the corporate income tax rate in Brazil for 2025?")
    assert ooc.status == AnswerStatus.ABSTAINED
    assert ooc.answer == DEFAULT_ABSTENTION_MESSAGE
    assert ooc.abstention_reason is not None

    empty_filter = engine.answer(
        "de minimis indirect cost rate",
        filters=MetadataFilter(fiscal_year=1999),
    )
    assert empty_filter.status == AnswerStatus.ABSTAINED
    assert empty_filter.applied_filters == {"fiscal_year": 1999}


def test_llm_provider_citation_validation() -> None:
    retriever = HybridRetriever(_sample_chunks())

    good_engine = AnswerEngine(
        retriever,
        provider=_FakeProvider(
            "Entities without a negotiated rate may charge 15% of MTDC [2 CFR § 200.414(f)]."
        ),
    )
    good = good_engine.answer("de minimis rate 200.414(f)")
    assert good.status == AnswerStatus.GROUNDED
    assert len(good.citations) == 1

    abstain_engine = AnswerEngine(
        retriever,
        provider=_FakeProvider(DEFAULT_ABSTENTION_MESSAGE),
    )
    abstained = abstain_engine.answer("de minimis rate 200.414(f)")
    assert abstained.status == AnswerStatus.ABSTAINED

    partial_engine = AnswerEngine(
        retriever,
        provider=_FakeProvider(
            "Rate is 15% [2 CFR § 200.414(f)] and also see [2 CFR § 200.999(z)]."
        ),
    )
    partial = partial_engine.answer("de minimis rate 200.414(f)")
    assert partial.status == AnswerStatus.PARTIAL
    assert partial.abstention_reason is not None
    assert "[2 CFR § 200.999(z)]" in partial.abstention_reason

    uncited_engine = AnswerEngine(
        retriever,
        provider=_FakeProvider("The rate is 15 percent without any citation."),
    )
    uncited = uncited_engine.answer("de minimis rate 200.414(f)")
    assert uncited.status == AnswerStatus.ABSTAINED


def test_http_providers_offline_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["messages"][0]["role"] == "user"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Mocked answer [2 CFR § 200.414(f)]."}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    openai_provider = OpenAICompatibleProvider(
        base_url="http://localhost:11434/v1",
        model="llama3.1:8b",
        api_key="test-key",
        client=client,
    )
    resp_oai = openai_provider.generate([LLMMessage(role="user", content="test")])
    assert resp_oai.provider == "openai-compatible"
    assert "200.414(f)" in resp_oai.text

    hf_provider = HuggingFaceInferenceProvider(
        model="meta-llama/Llama-3.1-8B-Instruct",
        api_key="hf-test",
        client=client,
    )
    resp_hf = hf_provider.generate([LLMMessage(role="user", content="test")])
    assert resp_hf.provider == "huggingface"
    assert "200.414(f)" in resp_hf.text
    client.close()
