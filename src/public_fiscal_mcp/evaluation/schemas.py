"""Pydantic v2 schemas for the lean Phase 5 evaluation harness."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class EvalCategory(StrEnum):
    """Curated evaluation task category."""

    CFR_GUIDANCE = "cfr_guidance"
    GAO_INTERNAL_CONTROL = "gao_internal_control"
    IPEDS_GASB = "ipeds_gasb"
    CROSS_SOURCE_COMPARISON = "cross_source_comparison"
    OUT_OF_SCOPE_ABSTENTION = "out_of_scope_abstention"


class EvalToolRoute(StrEnum):
    """MCP tool route invoked by Public Fiscal MCP-RAG for a case."""

    SEARCH_FISCAL_GUIDANCE = "search_fiscal_guidance"
    LOOKUP_CFR_SECTION = "lookup_cfr_section"
    LOOKUP_IPEDS_DEFINITION = "lookup_ipeds_definition"
    COMPARE_RULES = "compare_rules"


class EvalCase(BaseModel):
    """Single curated U.S. federal fiscal governance evaluation case."""

    model_config = ConfigDict(frozen=True)

    case_id: str = Field(min_length=1)
    category: EvalCategory
    tool_route: EvalToolRoute
    query: str = Field(min_length=1)
    answerable: bool
    module: str | None = None
    source_doc: str | None = None
    source_doc_b: str | None = None
    section_id: str | None = None
    variable_or_term: str | None = None
    fiscal_year: int | None = None
    gasb_only: bool | None = None
    expected_citation_patterns: list[str] = Field(default_factory=list)
    expected_evidence_terms: list[str] = Field(default_factory=list)
    notes: str = ""


class CaseRunResult(BaseModel):
    """Evaluation outcome for one case under one retrieval/answering system."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    category: EvalCategory
    answerable: bool
    system_name: str
    status: str
    abstained: bool
    citation_hit: bool | None = None
    citation_precision: float | None = None
    citation_recall: float | None = None
    groundedness_score: float | None = None
    inline_citation_valid: bool | None = None
    evidence_term_recall: float | None = None
    returned_citations: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None
    latency_ms: float = Field(ge=0.0)


class CategoryMetrics(BaseModel):
    """Aggregated evaluation metrics for a single category."""

    model_config = ConfigDict(frozen=True)

    category: EvalCategory
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    citation_hit_rate: float | None = None
    mean_citation_precision: float | None = None
    mean_citation_recall: float | None = None
    mean_groundedness: float | None = None
    mean_evidence_term_recall: float | None = None
    inline_citation_validity_rate: float | None = None
    abstention_accuracy: float
    mean_latency_ms: float


class SystemEvalSummary(BaseModel):
    """Overall macro/micro metrics for a single evaluated system."""

    model_config = ConfigDict(frozen=True)

    system_name: str
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    citation_hit_rate: float
    mean_citation_precision: float
    mean_citation_recall: float
    mean_groundedness: float
    mean_evidence_term_recall: float
    inline_citation_validity_rate: float
    abstention_accuracy: float
    abstention_precision: float
    abstention_recall: float
    false_abstention_rate: float
    unsupported_answer_rate: float
    mean_latency_ms: float
    p95_latency_ms: float
    by_category: list[CategoryMetrics] = Field(default_factory=list)
    failure_case_ids: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    """Complete reproducible Phase 5 evaluation report artifact."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    eval_file: str
    total_cases: int
    total_corpus_chunks: int
    corpus_versions: dict[str, str] = Field(default_factory=dict)
    embedder_kind: str
    embedding_model: str
    bm25_backend: str
    dense_backend: str
    top_k: int
    systems: list[SystemEvalSummary] = Field(default_factory=list)
    results: list[CaseRunResult] = Field(default_factory=list)
