"""Deterministic, auditable scoring functions for the Phase 5 evaluation harness."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from public_fiscal_mcp.engine.citations import validate_inline_citations
from public_fiscal_mcp.evaluation.schemas import (
    CaseRunResult,
    CategoryMetrics,
    EvalCase,
    EvalCategory,
    SystemEvalSummary,
)
from public_fiscal_mcp.schemas import CitationRef


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[rank]


def _pattern_matches(pattern: str, citation_label: str) -> bool:
    return pattern.strip().lower() in citation_label.lower()


def score_citation_match(
    returned_labels: Sequence[str],
    expected_patterns: Sequence[str],
) -> tuple[bool, float, float]:
    """Compute ``(citation_hit, citation_precision, citation_recall)`` against patterns."""
    if not expected_patterns:
        return (False, 0.0, 0.0)

    matched_patterns = [
        pat
        for pat in expected_patterns
        if any(_pattern_matches(pat, label) for label in returned_labels)
    ]
    recall = len(matched_patterns) / len(expected_patterns)
    hit = len(matched_patterns) > 0

    if not returned_labels:
        return (hit, 0.0, recall)

    relevant_returned = [
        label
        for label in returned_labels
        if any(_pattern_matches(pat, label) for pat in expected_patterns)
    ]
    precision = len(relevant_returned) / len(returned_labels)
    return (hit, precision, recall)


def score_evidence_term_recall(
    evidence_texts: Sequence[str],
    expected_terms: Sequence[str],
) -> float:
    """Fraction of expected authoritative evidence terms present across returned passages."""
    if not expected_terms:
        return 1.0
    combined = " ".join(evidence_texts).lower()
    matched = sum(1 for term in expected_terms if term.strip().lower() in combined)
    return matched / len(expected_terms)


def score_inline_citation_validity(
    answer_text: str,
    available_citations: Sequence[CitationRef],
) -> bool:
    """Return True iff every inline bracketed citation in ``answer_text`` resolves cleanly."""
    if not available_citations:
        return False
    matched, unverified = validate_inline_citations(answer_text, available_citations)
    return bool(matched) and not unverified


def evaluate_case_outcome(
    case: EvalCase,
    *,
    system_name: str,
    status: str,
    abstained: bool,
    returned_citations: Sequence[CitationRef],
    evidence_texts: Sequence[str],
    answer_text: str,
    abstention_reason: str | None,
    latency_ms: float,
) -> CaseRunResult:
    """Score one system's output on one ``EvalCase``."""
    returned_labels = [c.citation_id for c in returned_citations]

    if not case.answerable:
        return CaseRunResult(
            case_id=case.case_id,
            category=case.category,
            answerable=False,
            system_name=system_name,
            status=status,
            abstained=abstained,
            returned_citations=returned_labels,
            abstention_reason=abstention_reason,
            latency_ms=round(latency_ms, 3),
        )

    if abstained:
        return CaseRunResult(
            case_id=case.case_id,
            category=case.category,
            answerable=True,
            system_name=system_name,
            status=status,
            abstained=True,
            citation_hit=False,
            citation_precision=0.0,
            citation_recall=0.0,
            groundedness_score=0.0,
            inline_citation_valid=False,
            evidence_term_recall=0.0,
            returned_citations=returned_labels,
            abstention_reason=abstention_reason,
            latency_ms=round(latency_ms, 3),
        )

    hit, precision, recall = score_citation_match(returned_labels, case.expected_citation_patterns)
    term_recall = score_evidence_term_recall(evidence_texts, case.expected_evidence_terms)
    inline_valid = score_inline_citation_validity(answer_text, returned_citations)
    groundedness = (term_recall + (1.0 if inline_valid else 0.0)) / 2.0

    return CaseRunResult(
        case_id=case.case_id,
        category=case.category,
        answerable=True,
        system_name=system_name,
        status=status,
        abstained=False,
        citation_hit=hit,
        citation_precision=round(precision, 4),
        citation_recall=round(recall, 4),
        groundedness_score=round(groundedness, 4),
        inline_citation_valid=inline_valid,
        evidence_term_recall=round(term_recall, 4),
        returned_citations=returned_labels,
        abstention_reason=abstention_reason,
        latency_ms=round(latency_ms, 3),
    )


def summarize_system_results(
    system_name: str,
    results: Sequence[CaseRunResult],
) -> SystemEvalSummary:
    """Aggregate case-level results into overall and per-category metrics."""
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    latencies = [r.latency_ms for r in results]

    correct_abstentions = sum(1 for r in unanswerable if r.abstained)
    false_abstentions = sum(1 for r in answerable if r.abstained)
    unsupported_answers = sum(1 for r in unanswerable if not r.abstained)
    total_abstentions = correct_abstentions + false_abstentions

    abstention_accuracy = (
        (correct_abstentions + (len(answerable) - false_abstentions)) / len(results)
        if results
        else 0.0
    )
    abstention_precision = (
        correct_abstentions / total_abstentions if total_abstentions > 0 else 0.0
    )
    abstention_recall = correct_abstentions / len(unanswerable) if unanswerable else 0.0
    false_abstention_rate = false_abstentions / len(answerable) if answerable else 0.0
    unsupported_answer_rate = unsupported_answers / len(unanswerable) if unanswerable else 0.0

    grouped: dict[EvalCategory, list[CaseRunResult]] = defaultdict(list)
    for item in results:
        grouped[item.category].append(item)

    by_category: list[CategoryMetrics] = []
    for category in EvalCategory:
        cat_rows = grouped.get(category, [])
        if not cat_rows:
            continue
        cat_ans = [r for r in cat_rows if r.answerable]
        cat_unans = [r for r in cat_rows if not r.answerable]
        cat_correct_abs = sum(
            1 for r in cat_rows if (r.abstained and not r.answerable) or (not r.abstained and r.answerable)
        )
        by_category.append(
            CategoryMetrics(
                category=category,
                total_cases=len(cat_rows),
                answerable_cases=len(cat_ans),
                unanswerable_cases=len(cat_unans),
                citation_hit_rate=round(
                    _mean([1.0 if r.citation_hit else 0.0 for r in cat_ans]), 4
                )
                if cat_ans
                else None,
                mean_citation_precision=round(
                    _mean([r.citation_precision or 0.0 for r in cat_ans]), 4
                )
                if cat_ans
                else None,
                mean_citation_recall=round(
                    _mean([r.citation_recall or 0.0 for r in cat_ans]), 4
                )
                if cat_ans
                else None,
                mean_groundedness=round(
                    _mean([r.groundedness_score or 0.0 for r in cat_ans]), 4
                )
                if cat_ans
                else None,
                mean_evidence_term_recall=round(
                    _mean([r.evidence_term_recall or 0.0 for r in cat_ans]), 4
                )
                if cat_ans
                else None,
                inline_citation_validity_rate=round(
                    _mean([1.0 if r.inline_citation_valid else 0.0 for r in cat_ans]), 4
                )
                if cat_ans
                else None,
                abstention_accuracy=round(cat_correct_abs / len(cat_rows), 4),
                mean_latency_ms=round(_mean([r.latency_ms for r in cat_rows]), 3),
            )
        )

    failure_ids = [
        r.case_id
        for r in results
        if (r.answerable and (r.abstained or not r.citation_hit))
        or (not r.answerable and not r.abstained)
    ]

    return SystemEvalSummary(
        system_name=system_name,
        total_cases=len(results),
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        citation_hit_rate=round(
            _mean([1.0 if r.citation_hit else 0.0 for r in answerable]), 4
        ),
        mean_citation_precision=round(
            _mean([r.citation_precision or 0.0 for r in answerable]), 4
        ),
        mean_citation_recall=round(
            _mean([r.citation_recall or 0.0 for r in answerable]), 4
        ),
        mean_groundedness=round(
            _mean([r.groundedness_score or 0.0 for r in answerable]), 4
        ),
        mean_evidence_term_recall=round(
            _mean([r.evidence_term_recall or 0.0 for r in answerable]), 4
        ),
        inline_citation_validity_rate=round(
            _mean([1.0 if r.inline_citation_valid else 0.0 for r in answerable]), 4
        ),
        abstention_accuracy=round(abstention_accuracy, 4),
        abstention_precision=round(abstention_precision, 4),
        abstention_recall=round(abstention_recall, 4),
        false_abstention_rate=round(false_abstention_rate, 4),
        unsupported_answer_rate=round(unsupported_answer_rate, 4),
        mean_latency_ms=round(_mean(latencies), 3),
        p95_latency_ms=round(_percentile(latencies, 95.0), 3),
        by_category=by_category,
        failure_case_ids=failure_ids,
    )
