"""Tests for the Phase 5 evaluation suite, metrics, and reproducible runner."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from public_fiscal_mcp.evaluation import (
    EvalCase,
    EvalCategory,
    EvalToolRoute,
    evaluate_case_outcome,
    load_eval_cases,
    render_markdown_report,
    run_evaluation,
    score_citation_match,
    score_evidence_term_recall,
    score_inline_citation_validity,
    summarize_system_results,
)
from public_fiscal_mcp.mcp_server.tools import FiscalMCPService
from public_fiscal_mcp.retrieval.embeddings import HashingEmbedder
from public_fiscal_mcp.retrieval.hybrid import HybridRetriever, load_corpus_chunks
from public_fiscal_mcp.schemas import (
    CitationRef,
    CorpusModule,
    HierarchyPath,
    RegulatoryChunk,
    RegulatoryChunkMetadata,
    SourceDocumentId,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_FILE = REPO_ROOT / "evals" / "curated_questions.jsonl"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def _make_citation(chunk_id: str, label: str, source_doc: SourceDocumentId) -> CitationRef:
    return CitationRef(
        citation_id=label,
        chunk_id=chunk_id,
        source_doc=source_doc,
        module=CorpusModule.COMPLIANCE,
        section_or_variable=label.strip("[]"),
        version_label="test-v1",
        source_url="https://www.ecfr.gov/",
        excerpt="Authoritative excerpt.",
    )


def _synthetic_chunks() -> list[RegulatoryChunk]:
    return [
        RegulatoryChunk(
            text=(
                "Recipients and subrecipients that do not have a current Federal negotiated "
                "indirect cost rate may elect to charge a de minimis rate of up to 15 percent "
                "of modified total direct costs."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="2_cfr_part_200::200.414(f)::001",
                module=CorpusModule.COMPLIANCE,
                source_doc=SourceDocumentId.CFR_2_PART_200,
                source_title="2 CFR Part 200",
                issuing_agency="OMB",
                source_sha256="a" * 64,
                version_label="2026-12-18",
                effective_date=date(2026, 12, 18),
                source_url="https://www.ecfr.gov/current/title-2/subtitle-A/chapter-II/part-200/subpart-E/section-200.414",
                gasb_applicable=False,
                hierarchy=HierarchyPath(title="2", part="200", subpart="E", section="200.414", subsection="(f)"),
                breadcrumb="2 CFR Part 200 > Subpart E > § 200.414 > (f)",
                citation_label="[2 CFR § 200.414(f)]",
            ),
        ),
        RegulatoryChunk(
            text=(
                "Management should establish internal control objectives and remediate identified "
                "internal control deficiencies on a timely basis under Principle 17."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="gao_green_book::principle_17::p94::01",
                module=CorpusModule.COMPLIANCE,
                source_doc=SourceDocumentId.GAO_GREEN_BOOK,
                source_title="GAO Green Book",
                issuing_agency="GAO",
                source_sha256="b" * 64,
                version_label="GAO-25-107721",
                effective_date=date(2025, 5, 1),
                source_url="https://www.gao.gov/assets/gao-25-107721.pdf",
                gasb_applicable=False,
                hierarchy=HierarchyPath(
                    chapter_or_component="Monitoring",
                    principle_or_topic="Principle 17",
                    section="Principle 17",
                    page_start=94,
                    page_end=94,
                ),
                breadcrumb="GAO Green Book > Monitoring > Principle 17",
                citation_label="[GAO Green Book, Principle 17, p. 94]",
            ),
        ),
        RegulatoryChunk(
            text=(
                "F1A01 — Total current assets includes cash and equivalents, investments, "
                "accounts and notes receivable, and inventories."
            ),
            metadata=RegulatoryChunkMetadata(
                chunk_id="ipeds_finance_gasb::f1a::f1a01",
                module=CorpusModule.HIGHER_ED,
                source_doc=SourceDocumentId.IPEDS_FINANCE_GASB,
                source_title="NCES IPEDS Finance Dictionary",
                issuing_agency="NCES",
                source_sha256="c" * 64,
                version_label="FY2023-F1A",
                fiscal_year=2023,
                source_url="https://nces.ed.gov/ipeds/datacenter/data/F2223_F1A_Dict.zip",
                gasb_applicable=True,
                hierarchy=HierarchyPath(form_or_survey="F1A", variable_code="F1A01"),
                breadcrumb="IPEDS Finance (FY2023) > Public GASB (F1A) > F1A01",
                citation_label="[IPEDS Finance Dictionary, GASB F1A, FY2023, F1A01]",
            ),
        ),
    ]


def test_curated_suite_schema_and_balance() -> None:
    cases = load_eval_cases(EVAL_FILE)
    assert len(cases) == 42
    ids = [c.case_id for c in cases]
    assert len(ids) == len(set(ids))

    categories = {c.category for c in cases}
    assert categories == set(EvalCategory)

    for case in cases:
        if case.answerable:
            assert case.expected_citation_patterns, f"Missing expected citations for {case.case_id}"
            assert case.expected_evidence_terms, f"Missing expected evidence terms for {case.case_id}"
        else:
            assert case.expected_citation_patterns == []
            assert case.expected_evidence_terms == []


def test_curated_expected_citations_exist_in_local_corpus() -> None:
    if not PROCESSED_DIR.exists():
        return
    chunks = load_corpus_chunks(PROCESSED_DIR)
    if not chunks:
        return
    labels = [c.metadata.citation_label.lower() for c in chunks]
    cases = load_eval_cases(EVAL_FILE)
    for case in cases:
        for pat in case.expected_citation_patterns:
            pat_lower = pat.strip().lower()
            assert any(pat_lower in lbl for lbl in labels), (
                f"Pattern {pat!r} in case {case.case_id} did not match any indexed chunk label."
            )


def test_metrics_citation_and_abstention_scoring() -> None:
    hit, prec, rec = score_citation_match(
        ["[2 CFR § 200.414(f)]", "[2 CFR § 200.413(a)]"],
        ["2 CFR § 200.414(f)"],
    )
    assert hit is True
    assert prec == 0.5
    assert rec == 1.0

    term_rec = score_evidence_term_recall(
        ["De minimis indirect cost rate of up to 15 percent."],
        ["de minimis", "15", "missing-term"],
    )
    assert abs(term_rec - (2.0 / 3.0)) < 1e-6

    cit = _make_citation("c1", "[2 CFR § 200.414(f)]", SourceDocumentId.CFR_2_PART_200)
    assert score_inline_citation_validity("Up to 15% [2 CFR § 200.414(f)].", [cit]) is True
    assert score_inline_citation_validity("Fake [2 CFR § 200.999].", [cit]) is False

    ans_case = EvalCase(
        case_id="a1",
        category=EvalCategory.CFR_GUIDANCE,
        tool_route=EvalToolRoute.LOOKUP_CFR_SECTION,
        query="de minimis",
        answerable=True,
        section_id="200.414(f)",
        expected_citation_patterns=["2 CFR § 200.414(f)"],
        expected_evidence_terms=["15"],
    )
    oos_case = EvalCase(
        case_id="o1",
        category=EvalCategory.OUT_OF_SCOPE_ABSTENTION,
        tool_route=EvalToolRoute.LOOKUP_CFR_SECTION,
        query="missing section",
        answerable=False,
        section_id="200.999",
    )

    r1 = evaluate_case_outcome(
        ans_case,
        system_name="sys",
        status="grounded",
        abstained=False,
        returned_citations=[cit],
        evidence_texts=["Up to 15 percent."],
        answer_text="Up to 15 percent [2 CFR § 200.414(f)].",
        abstention_reason=None,
        latency_ms=1.2,
    )
    r2 = evaluate_case_outcome(
        oos_case,
        system_name="sys",
        status="abstained",
        abstained=True,
        returned_citations=[],
        evidence_texts=[],
        answer_text="Insufficient evidence.",
        abstention_reason="Not found.",
        latency_ms=0.5,
    )
    summary = summarize_system_results("sys", [r1, r2])
    assert summary.citation_hit_rate == 1.0
    assert summary.abstention_accuracy == 1.0
    assert summary.abstention_precision == 1.0
    assert summary.abstention_recall == 1.0
    assert summary.false_abstention_rate == 0.0
    assert summary.unsupported_answer_rate == 0.0
    assert summary.failure_case_ids == []


def test_runner_end_to_end_offline_fixture() -> None:
    retriever = HybridRetriever(_synthetic_chunks(), embedder=HashingEmbedder())
    service = FiscalMCPService(retriever)
    cases = [
        EvalCase(
            case_id="syn-cfr",
            category=EvalCategory.CFR_GUIDANCE,
            tool_route=EvalToolRoute.LOOKUP_CFR_SECTION,
            query="What is the de minimis rate under 2 CFR 200.414(f)?",
            answerable=True,
            section_id="200.414(f)",
            expected_citation_patterns=["2 CFR § 200.414(f)"],
            expected_evidence_terms=["de minimis", "15"],
        ),
        EvalCase(
            case_id="syn-ipeds",
            category=EvalCategory.IPEDS_GASB,
            tool_route=EvalToolRoute.LOOKUP_IPEDS_DEFINITION,
            query="Define F1A01",
            answerable=True,
            variable_or_term="F1A01",
            fiscal_year=2023,
            expected_citation_patterns=["F1A01"],
            expected_evidence_terms=["total current assets"],
        ),
        EvalCase(
            case_id="syn-oos",
            category=EvalCategory.OUT_OF_SCOPE_ABSTENTION,
            tool_route=EvalToolRoute.LOOKUP_CFR_SECTION,
            query="What is 2 CFR 200.999?",
            answerable=False,
            section_id="200.999",
        ),
    ]

    report = run_evaluation(
        service,
        cases,
        eval_file="synthetic.jsonl",
        embedder_kind="hashing",
        embedding_model="hashing",
        top_k=3,
    )
    assert len(report.systems) == 3
    names = {s.system_name for s in report.systems}
    assert names == {"vanilla_bm25", "vanilla_dense", "public_fiscal_mcp_rag"}

    mcp_sum = next(s for s in report.systems if s.system_name == "public_fiscal_mcp_rag")
    assert mcp_sum.citation_hit_rate == 1.0
    assert mcp_sum.abstention_accuracy == 1.0
    assert mcp_sum.unsupported_answer_rate == 0.0

    md = render_markdown_report(report)
    assert "# Public Fiscal MCP-RAG — Evaluation Report (Phase 5)" in md
    assert "`public_fiscal_mcp_rag`" in md
    assert "## Failure Case Audit" in md
