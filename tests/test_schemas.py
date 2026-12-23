"""Unit tests for Pydantic v2 hierarchical metadata, citation, and grounded answer schemas."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import HttpUrl, ValidationError

from public_fiscal_mcp.schemas import (
    DEFAULT_ABSTENTION_MESSAGE,
    AnswerStatus,
    CitationRef,
    CorpusModule,
    GroundedAnswer,
    HierarchyPath,
    RegulatoryChunk,
    RegulatoryChunkMetadata,
    SourceDocumentId,
)

SAMPLE_SHA = "a" * 64


def _sample_citation() -> CitationRef:
    return CitationRef(
        citation_id="[2 CFR § 200.414(f)]",
        chunk_id="2_cfr_part_200::200.414(f)::001",
        source_doc=SourceDocumentId.CFR_2_PART_200,
        module=CorpusModule.COMPLIANCE,
        section_or_variable="200.414(f)",
        fiscal_year=2025,
        version_label="2025-10-01",
        effective_date=date(2025, 10, 1),
        source_url=HttpUrl("https://www.ecfr.gov/api/versioner/v1/full/2025-10-01/title-2.xml?part=200"),
        excerpt="May elect to charge a de minimis rate of up to 15 percent of modified total direct costs.",
        retrieval_score=0.92,
    )


def test_hierarchy_path_rejects_inverted_page_range() -> None:
    with pytest.raises(ValidationError, match="page_end must be greater than or equal to page_start"):
        HierarchyPath(page_start=50, page_end=48)


def test_regulatory_chunk_roundtrip_json() -> None:
    metadata = RegulatoryChunkMetadata(
        chunk_id="2_cfr_part_200::200.414(f)::001",
        module=CorpusModule.COMPLIANCE,
        source_doc=SourceDocumentId.CFR_2_PART_200,
        source_title="2 CFR Part 200",
        issuing_agency="OMB",
        source_url=HttpUrl("https://www.ecfr.gov/api/versioner/v1/full/2025-10-01/title-2.xml?part=200"),
        source_sha256=SAMPLE_SHA,
        version_label="2025-10-01",
        effective_date=date(2025, 10, 1),
        fiscal_year=2025,
        hierarchy=HierarchyPath(title="2", part="200", subpart="Subpart E", section="200.414", subsection="(f)"),
        breadcrumb="2 CFR Part 200 > Subpart E > § 200.414 > (f)",
        citation_label="[2 CFR § 200.414(f)]",
        cross_references=("2 CFR § 200.403",),
        token_estimate=28,
    )
    chunk = RegulatoryChunk(text="De minimis rate of up to 15 percent of MTDC.", metadata=metadata)
    raw = chunk.model_dump_json()
    restored = RegulatoryChunk.model_validate_json(raw)
    assert restored == chunk
    assert restored.metadata.public_domain_basis == "17 U.S.C. § 105"


def test_grounded_answer_requires_citations() -> None:
    with pytest.raises(ValidationError, match="at least one CitationRef"):
        GroundedAnswer(
            query="What is the de minimis indirect cost rate?",
            status=AnswerStatus.GROUNDED,
            answer="Up to 15 percent of MTDC.",
            citations=[],
        )


def test_abstained_answer_requires_reason() -> None:
    with pytest.raises(ValidationError, match="must provide an abstention_reason"):
        GroundedAnswer(
            query="What is the private vendor license fee?",
            status=AnswerStatus.ABSTAINED,
            answer=DEFAULT_ABSTENTION_MESSAGE,
        )


def test_partial_answer_requires_citation_and_reason() -> None:
    with pytest.raises(ValidationError, match="must provide an abstention_reason"):
        GroundedAnswer(
            query="Compare GASB and FASB lease disclosures across FY2020-FY2025",
            status=AnswerStatus.PARTIAL,
            answer="Only GASB FY2025 evidence was indexed [2 CFR § 200.414(f)].",
            citations=[_sample_citation()],
        )


def test_valid_grounded_and_abstained_answers() -> None:
    grounded = GroundedAnswer(
        query="What is the de minimis indirect cost rate?",
        status=AnswerStatus.GROUNDED,
        answer="Eligible recipients may elect up to 15% of MTDC [2 CFR § 200.414(f)].",
        citations=[_sample_citation()],
        corpus_versions_used={"2_cfr_part_200": "2025-10-01"},
    )
    assert grounded.status == AnswerStatus.GROUNDED
    assert "human-in-the-loop" in grounded.scope_disclaimer.lower()

    abstained = GroundedAnswer(
        query="What is Anaplan's Hyperblock compression ratio?",
        status=AnswerStatus.ABSTAINED,
        answer=DEFAULT_ABSTENTION_MESSAGE,
        abstention_reason="Proprietary vendor documentation is excluded from the public-domain corpus.",
    )
    assert abstained.status == AnswerStatus.ABSTAINED
