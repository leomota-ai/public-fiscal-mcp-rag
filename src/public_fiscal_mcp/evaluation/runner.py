"""Reproducible offline evaluation runner comparing baselines vs. Public Fiscal MCP-RAG."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path

from public_fiscal_mcp.engine.answer_engine import SYSTEM_PROMPT
from public_fiscal_mcp.engine.citations import build_citation_ref
from public_fiscal_mcp.engine.providers import LLMMessage, LLMProvider
from public_fiscal_mcp.evaluation.metrics import evaluate_case_outcome, summarize_system_results
from public_fiscal_mcp.evaluation.schemas import (
    CaseRunResult,
    EvalCase,
    EvalToolRoute,
    EvaluationReport,
    SystemEvalSummary,
)
from public_fiscal_mcp.mcp_server.tools import FiscalMCPService, PassageEvidence
from public_fiscal_mcp.retrieval.hybrid import HybridRetriever
from public_fiscal_mcp.schemas import DEFAULT_ABSTENTION_MESSAGE, AnswerStatus, CitationRef


def load_eval_cases(path: Path) -> list[EvalCase]:
    """Load and validate curated evaluation cases from a JSONL file."""
    cases: list[EvalCase] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cases.append(EvalCase.model_validate(json.loads(line)))
    return cases


def _format_extractive_answer(passages: Sequence[PassageEvidence], *, max_passages: int = 5) -> str:
    lines: list[str] = ["Based on the indexed U.S. federal sources:"]
    for item in passages[:max_passages]:
        snippet = " ".join(item.text.split())
        if len(snippet) > 320:
            snippet = snippet[:317].rstrip() + "..."
        lines.append(f"- {snippet} {item.citation.citation_id}")
    return "\n".join(lines)


def _format_extractive_citations(citations: Sequence[CitationRef], texts: Sequence[str]) -> str:
    lines: list[str] = ["Based on the indexed U.S. federal sources:"]
    for cit, text in zip(citations, texts, strict=False):
        snippet = " ".join(text.split())
        if len(snippet) > 320:
            snippet = snippet[:317].rstrip() + "..."
        lines.append(f"- {snippet} {cit.citation_id}")
    return "\n".join(lines)


def _run_vanilla_bm25(
    retriever: HybridRetriever,
    case: EvalCase,
    *,
    top_k: int,
) -> CaseRunResult:
    start = time.perf_counter()
    # Vanilla baseline: BM25 only, no metadata filters, no exact lookup routing, no abstention gate.
    hits = retriever.search(
        case.query,
        filters=None,
        top_k=top_k,
        bm25_weight=1.0,
        dense_weight=0.0,
    )
    bm25_only = [h for h in hits if h.bm25_score is not None]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    citations = [build_citation_ref(h.chunk, retrieval_score=h.bm25_score) for h in bm25_only]
    texts = [h.chunk.text for h in bm25_only]
    abstained = not bm25_only
    answer_text = (
        DEFAULT_ABSTENTION_MESSAGE
        if abstained
        else _format_extractive_citations(citations, texts)
    )
    return evaluate_case_outcome(
        case,
        system_name="vanilla_bm25",
        status=AnswerStatus.ABSTAINED.value if abstained else AnswerStatus.GROUNDED.value,
        abstained=abstained,
        returned_citations=citations,
        evidence_texts=texts,
        answer_text=answer_text,
        abstention_reason="No BM25 term matches." if abstained else None,
        latency_ms=elapsed_ms,
    )


def _run_vanilla_dense(
    retriever: HybridRetriever,
    case: EvalCase,
    *,
    top_k: int,
) -> CaseRunResult:
    start = time.perf_counter()
    # Vanilla baseline: Dense only, no metadata filters, no exact lookup routing, no abstention gate.
    hits = retriever.search(
        case.query,
        filters=None,
        top_k=top_k,
        bm25_weight=0.0,
        dense_weight=1.0,
    )
    dense_only = [h for h in hits if h.dense_score is not None]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    citations = [build_citation_ref(h.chunk, retrieval_score=h.dense_score) for h in dense_only]
    texts = [h.chunk.text for h in dense_only]
    abstained = not dense_only
    answer_text = (
        DEFAULT_ABSTENTION_MESSAGE
        if abstained
        else _format_extractive_citations(citations, texts)
    )
    return evaluate_case_outcome(
        case,
        system_name="vanilla_dense",
        status=AnswerStatus.ABSTAINED.value if abstained else AnswerStatus.GROUNDED.value,
        abstained=abstained,
        returned_citations=citations,
        evidence_texts=texts,
        answer_text=answer_text,
        abstention_reason="No dense vector matches." if abstained else None,
        latency_ms=elapsed_ms,
    )


def _dispatch_mcp_service(
    service: FiscalMCPService,
    case: EvalCase,
    *,
    top_k: int,
) -> tuple[str, bool, list[PassageEvidence], list[CitationRef], str | None]:
    if case.tool_route == EvalToolRoute.LOOKUP_CFR_SECTION:
        sec_res = service.lookup_cfr_section(case.section_id or case.query)
        abstained = sec_res.status == AnswerStatus.ABSTAINED
        return (
            sec_res.status.value,
            abstained,
            sec_res.passages,
            sec_res.citations,
            sec_res.abstention_reason,
        )

    if case.tool_route == EvalToolRoute.LOOKUP_IPEDS_DEFINITION:
        ipeds_res = service.lookup_ipeds_definition(
            case.variable_or_term or case.query,
            fiscal_year=case.fiscal_year,
            top_k=top_k,
        )
        abstained = ipeds_res.status == AnswerStatus.ABSTAINED
        return (
            ipeds_res.status.value,
            abstained,
            ipeds_res.passages,
            ipeds_res.citations,
            ipeds_res.abstention_reason,
        )

    if case.tool_route == EvalToolRoute.COMPARE_RULES:
        cmp_res = service.compare_rules(
            case.query,
            case.source_doc or "2_cfr_part_200",
            case.source_doc_b or "gao_green_book",
            top_k_per_side=max(2, top_k // 2 + 1),
        )
        passages = list(cmp_res.side_a.passages) + list(cmp_res.side_b.passages)
        seen_ids: set[str] = set()
        citations: list[CitationRef] = []
        for cit in list(cmp_res.side_a.citations) + list(cmp_res.side_b.citations):
            if cit.chunk_id not in seen_ids:
                seen_ids.add(cit.chunk_id)
                citations.append(cit)
        abstained = cmp_res.status == AnswerStatus.ABSTAINED
        reason = cmp_res.side_a.abstention_reason or cmp_res.side_b.abstention_reason
        return (cmp_res.status.value, abstained, passages, citations, reason)

    search_res = service.search_fiscal_guidance(
        case.query,
        module=case.module,
        source_doc=case.source_doc,
        gasb_only=case.gasb_only,
        fiscal_year=case.fiscal_year,
        top_k=top_k,
    )
    abstained = search_res.status == AnswerStatus.ABSTAINED
    return (
        search_res.status.value,
        abstained,
        search_res.passages,
        search_res.citations,
        search_res.abstention_reason,
    )


def _run_mcp_rag(
    service: FiscalMCPService,
    case: EvalCase,
    *,
    top_k: int,
    llm_provider: LLMProvider | None = None,
    system_name: str = "public_fiscal_mcp_rag",
) -> CaseRunResult:
    start = time.perf_counter()
    status, abstained, passages, citations, reason = _dispatch_mcp_service(
        service,
        case,
        top_k=top_k,
    )
    texts = [p.text for p in passages]

    if abstained:
        answer_text = DEFAULT_ABSTENTION_MESSAGE
    elif llm_provider is not None:
        context_blocks = [
            f"{p.citation.citation_id}\n{p.text}" for p in passages[: max(top_k, 6)]
        ]
        user_prompt = (
            f"Question: {case.query}\n\nOfficial Federal Excerpts:\n\n"
            + "\n\n---\n\n".join(context_blocks)
        )
        llm_resp = llm_provider.generate(
            [
                LLMMessage(role="system", content=SYSTEM_PROMPT),
                LLMMessage(role="user", content=user_prompt),
            ]
        )
        answer_text = llm_resp.text.strip()
        if DEFAULT_ABSTENTION_MESSAGE.lower() in answer_text.lower():
            abstained = True
            status = AnswerStatus.ABSTAINED.value
            reason = "LLM determined that indexed federal excerpts provide insufficient evidence."
    else:
        answer_text = _format_extractive_answer(passages, max_passages=max(top_k, 6))

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return evaluate_case_outcome(
        case,
        system_name=system_name,
        status=status,
        abstained=abstained,
        returned_citations=citations,
        evidence_texts=texts,
        answer_text=answer_text,
        abstention_reason=reason,
        latency_ms=elapsed_ms,
    )


def run_evaluation(
    service: FiscalMCPService,
    cases: Sequence[EvalCase],
    *,
    eval_file: str,
    embedder_kind: str,
    embedding_model: str,
    top_k: int = 5,
    llm_provider: LLMProvider | None = None,
) -> EvaluationReport:
    """Run all baselines and Public Fiscal MCP-RAG over ``cases``."""
    retriever = service.retriever
    all_results: list[CaseRunResult] = []
    summaries: list[SystemEvalSummary] = []

    bm25_results = [_run_vanilla_bm25(retriever, c, top_k=top_k) for c in cases]
    all_results.extend(bm25_results)
    summaries.append(summarize_system_results("vanilla_bm25", bm25_results))

    dense_results = [_run_vanilla_dense(retriever, c, top_k=top_k) for c in cases]
    all_results.extend(dense_results)
    summaries.append(summarize_system_results("vanilla_dense", dense_results))

    mcp_results = [_run_mcp_rag(service, c, top_k=top_k) for c in cases]
    all_results.extend(mcp_results)
    summaries.append(summarize_system_results("public_fiscal_mcp_rag", mcp_results))

    if llm_provider is not None:
        llm_results = [
            _run_mcp_rag(
                service,
                c,
                top_k=top_k,
                llm_provider=llm_provider,
                system_name="public_fiscal_mcp_rag_llm",
            )
            for c in cases
        ]
        all_results.extend(llm_results)
        summaries.append(summarize_system_results("public_fiscal_mcp_rag_llm", llm_results))

    return EvaluationReport(
        eval_file=eval_file,
        total_cases=len(cases),
        total_corpus_chunks=service.total_chunks,
        corpus_versions=retriever.corpus_versions(),
        embedder_kind=embedder_kind,
        embedding_model=embedding_model,
        bm25_backend=retriever.bm25_backend,
        dense_backend=retriever.dense_backend,
        top_k=top_k,
        systems=summaries,
        results=all_results,
    )


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def render_markdown_report(report: EvaluationReport) -> str:
    """Render an English Markdown evaluation report suitable for publication and audit."""
    lines: list[str] = [
        "# Public Fiscal MCP-RAG — Evaluation Report (Phase 5)",
        "",
        "## Experimental Configuration",
        "",
        f"- **Generated at (UTC):** `{report.generated_at.isoformat()}`",
        f"- **Evaluation suite:** `{report.eval_file}` (`{report.total_cases}` curated cases)",
        f"- **Total indexed corpus chunks:** `{report.total_corpus_chunks}`",
        f"- **Embedder:** `{report.embedder_kind}` (`{report.embedding_model}`)",
        f"- **Backends:** BM25 `{report.bm25_backend}` | Dense `{report.dense_backend}`",
        f"- **Top-k:** `{report.top_k}`",
        "- **Corpus versions:** "
        + ", ".join(f"`{k}` = `{v}`" for k, v in sorted(report.corpus_versions.items())),
        "",
        "## Overall System Comparison",
        "",
        "| System | Citation Hit@k | Citation Precision | Citation Recall | Groundedness | Term Recall | Inline Cit. Valid | Abstention Acc. | Abstention Prec. | Abstention Rec. | False Abst. | Unsupported Ans. | Mean Latency (ms) | p95 Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for sys_sum in report.systems:
        lines.append(
            f"| `{sys_sum.system_name}` "
            f"| {_fmt_pct(sys_sum.citation_hit_rate)} "
            f"| {_fmt_pct(sys_sum.mean_citation_precision)} "
            f"| {_fmt_pct(sys_sum.mean_citation_recall)} "
            f"| {_fmt_pct(sys_sum.mean_groundedness)} "
            f"| {_fmt_pct(sys_sum.mean_evidence_term_recall)} "
            f"| {_fmt_pct(sys_sum.inline_citation_validity_rate)} "
            f"| {_fmt_pct(sys_sum.abstention_accuracy)} "
            f"| {_fmt_pct(sys_sum.abstention_precision)} "
            f"| {_fmt_pct(sys_sum.abstention_recall)} "
            f"| {_fmt_pct(sys_sum.false_abstention_rate)} "
            f"| {_fmt_pct(sys_sum.unsupported_answer_rate)} "
            f"| {sys_sum.mean_latency_ms:.2f} "
            f"| {sys_sum.p95_latency_ms:.2f} |"
        )

    lines.extend(["", "## Per-Category Breakdown", ""])
    for sys_sum in report.systems:
        lines.extend(
            [
                f"### `{sys_sum.system_name}`",
                "",
                "| Category | Cases | Citation Hit@k | Citation Recall | Groundedness | Term Recall | Abstention Acc. | Mean Latency (ms) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cat in sys_sum.by_category:
            lines.append(
                f"| `{cat.category.value}` "
                f"| {cat.total_cases} "
                f"| {_fmt_pct(cat.citation_hit_rate)} "
                f"| {_fmt_pct(cat.mean_citation_recall)} "
                f"| {_fmt_pct(cat.mean_groundedness)} "
                f"| {_fmt_pct(cat.mean_evidence_term_recall)} "
                f"| {_fmt_pct(cat.abstention_accuracy)} "
                f"| {cat.mean_latency_ms:.2f} |"
            )
        lines.append("")

    lines.extend(["## Failure Case Audit", ""])
    result_index: dict[tuple[str, str], CaseRunResult] = {
        (r.system_name, r.case_id): r for r in report.results
    }
    for sys_sum in report.systems:
        lines.append(
            f"### `{sys_sum.system_name}` ({len(sys_sum.failure_case_ids)} failure(s))"
        )
        if not sys_sum.failure_case_ids:
            lines.append("")
            lines.append("No failures recorded.")
            lines.append("")
            continue
        lines.extend(
            [
                "",
                "| Case ID | Category | Answerable | Abstained | Returned Citations | Reason |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for cid in sys_sum.failure_case_ids:
            row = result_index[(sys_sum.system_name, cid)]
            cits = ", ".join(row.returned_citations[:3]) if row.returned_citations else "—"
            reason = row.abstention_reason or (
                "Returned answer for unanswerable query."
                if not row.answerable and not row.abstained
                else "Expected citation pattern not found in top-k."
            )
            lines.append(
                f"| `{row.case_id}` | `{row.category.value}` | `{row.answerable}` "
                f"| `{row.abstained}` | {cits} | {reason} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
