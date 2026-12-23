"""Lean, reproducible Phase 5 evaluation harness for Public Fiscal MCP-RAG."""

from public_fiscal_mcp.evaluation.metrics import (
    evaluate_case_outcome,
    score_citation_match,
    score_evidence_term_recall,
    score_inline_citation_validity,
    summarize_system_results,
)
from public_fiscal_mcp.evaluation.runner import (
    load_eval_cases,
    render_markdown_report,
    run_evaluation,
)
from public_fiscal_mcp.evaluation.schemas import (
    CaseRunResult,
    CategoryMetrics,
    EvalCase,
    EvalCategory,
    EvalToolRoute,
    EvaluationReport,
    SystemEvalSummary,
)

__all__ = [
    "CaseRunResult",
    "CategoryMetrics",
    "EvalCase",
    "EvalCategory",
    "EvalToolRoute",
    "EvaluationReport",
    "SystemEvalSummary",
    "evaluate_case_outcome",
    "load_eval_cases",
    "render_markdown_report",
    "run_evaluation",
    "score_citation_match",
    "score_evidence_term_recall",
    "score_inline_citation_validity",
    "summarize_system_results",
]
