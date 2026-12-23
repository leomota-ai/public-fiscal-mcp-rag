"""Citation reference and grounded answer contracts with explicit abstention invariants."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from public_fiscal_mcp.schemas.metadata import CorpusModule, SourceDocumentId

DEFAULT_ABSTENTION_MESSAGE = (
    "Insufficient evidence in the indexed federal sources to answer this question reliably."
)

DEFAULT_SCOPE_DISCLAIMER = (
    "Research and fiscal governance decision-support tool (human-in-the-loop). "
    "Not legal, accounting, or official OMB/GAO/NCES guidance."
)


class AnswerStatus(StrEnum):
    """Explicit grounding status aligned with NIST AI RMF risk controls."""

    GROUNDED = "grounded"
    PARTIAL = "partial"
    ABSTAINED = "abstained"


class CitationRef(BaseModel):
    """Verifiable pointer to an exact federal regulatory or methodological source."""

    model_config = ConfigDict(frozen=True)

    citation_id: str = Field(..., description="Short inline citation key, e.g. '[2 CFR § 200.414(f)]'.")
    chunk_id: str = Field(..., description="Exact indexed chunk ID backing this citation.")
    source_doc: SourceDocumentId
    module: CorpusModule
    section_or_variable: str = Field(
        ...,
        description="Section, principle, or IPEDS variable code, e.g. '200.414(f)', 'Principle 10', 'F1B01'.",
    )
    page: int | None = Field(default=None, ge=1)
    fiscal_year: int | None = Field(default=None, ge=1990, le=2100)
    version_label: str
    effective_date: date | None = None
    source_url: HttpUrl
    excerpt: str = Field(
        ...,
        min_length=1,
        max_length=1200,
        description="Verbatim supporting excerpt from the indexed federal text.",
    )
    retrieval_score: float | None = Field(default=None, ge=0.0)


class GroundedAnswer(BaseModel):
    """Structured answer contract returned by the answer engine, MCP tools, and web demo."""

    model_config = ConfigDict(frozen=True)

    query: str = Field(..., min_length=1)
    status: AnswerStatus
    answer: str = Field(
        ...,
        min_length=1,
        description="Grounded response with inline citations, or explicit abstention message.",
    )
    citations: list[CitationRef] = Field(default_factory=list)
    cross_references_resolved: list[str] = Field(
        default_factory=list,
        description="Additional cited sections fetched to resolve cross-references.",
    )
    abstention_reason: str | None = Field(
        default=None,
        description="Populated when status is 'abstained' or 'partial'.",
    )
    applied_filters: dict[str, str | int | bool] = Field(default_factory=dict)
    corpus_versions_used: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of source_doc -> version_label consulted for this answer.",
    )
    scope_disclaimer: str = Field(default=DEFAULT_SCOPE_DISCLAIMER)

    @model_validator(mode="after")
    def enforce_grounding_invariants(self) -> GroundedAnswer:
        """Enforce citation and abstention requirements by answer status."""
        if self.status == AnswerStatus.GROUNDED and not self.citations:
            raise ValueError("A 'grounded' answer must include at least one CitationRef.")
        if self.status == AnswerStatus.ABSTAINED and not (self.abstention_reason or "").strip():
            raise ValueError("An 'abstained' answer must provide an abstention_reason.")
        if self.status == AnswerStatus.PARTIAL:
            if not self.citations:
                raise ValueError("A 'partial' answer must include at least one CitationRef.")
            if not (self.abstention_reason or "").strip():
                raise ValueError("A 'partial' answer must provide an abstention_reason.")
        return self
