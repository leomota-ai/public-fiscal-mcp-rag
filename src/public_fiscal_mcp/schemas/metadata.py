"""Hierarchical metadata schemas for U.S. federal public-domain fiscal sources."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


class CorpusModule(StrEnum):
    """Top-level corpus domain partition."""

    COMPLIANCE = "compliance"  # 2 CFR Part 200, GAO, OMB A-11, NIST AI RMF
    HIGHER_ED = "higher_ed"  # NCES IPEDS (GASB), College Scorecard


class SourceDocumentId(StrEnum):
    """Canonical identifiers for public-domain federal sources (17 U.S.C. § 105)."""

    CFR_2_PART_25 = "2_cfr_part_25"
    CFR_2_PART_170 = "2_cfr_part_170"
    CFR_2_PART_180 = "2_cfr_part_180"
    CFR_2_PART_200 = "2_cfr_part_200"
    CFR_34_PART_668 = "34_cfr_part_668"
    CFR_45_PART_75 = "45_cfr_part_75"
    GAO_GREEN_BOOK = "gao_green_book"
    GAO_YELLOW_BOOK = "gao_yellow_book"
    GAO_COST_GUIDE = "gao_cost_estimating_guide"
    GAO_FRAUD_RISK_FRAMEWORK = "gao_fraud_risk_framework"
    OMB_CIRCULAR_A11 = "omb_circular_a11"
    OMB_CIRCULAR_A123 = "omb_circular_a123"
    OMB_COMPLIANCE_SUPPLEMENT = "omb_compliance_supplement"
    NSF_PAPPG = "nsf_pappg"
    NIH_GPS = "nih_gps"
    ED_FSA_HANDBOOK = "ed_fsa_handbook"
    NIST_AI_RMF = "nist_ai_rmf"
    FAC_DATA_DICTIONARY = "fac_data_dictionary"
    USASPENDING_DAIMS = "usaspending_daims"
    IPEDS_FINANCE_GASB = "ipeds_finance_gasb"
    IPEDS_SFA = "ipeds_sfa"
    IPEDS_EFFY = "ipeds_effy"
    IPEDS_GLOSSARY = "ipeds_glossary"
    COLLEGE_SCORECARD_TECH = "college_scorecard_tech_doc"


class HierarchyPath(BaseModel):
    """Structured regulatory/document hierarchy preserved during chunking.

    Supports:
    - eCFR: Title -> Part -> Subpart -> Section -> Subsection -> Paragraph
    - GAO/OMB/NIST: Document -> Component/Chapter -> Principle/Section -> Page/Table
    - IPEDS/Scorecard: Manual/Survey Year -> Form/GASB Part -> Variable Code -> Definition
    """

    model_config = ConfigDict(frozen=True)

    # eCFR hierarchy
    title: str | None = Field(default=None, description="CFR Title number, e.g. '2'.")
    part: str | None = Field(default=None, description="CFR Part number, e.g. '200'.")
    subpart: str | None = Field(default=None, description="CFR Subpart, e.g. 'Subpart E'.")
    section: str | None = Field(
        default=None,
        description="Canonical section or rule identifier, e.g. '200.414' or 'Principle 10'.",
    )
    subsection: str | None = Field(
        default=None,
        description="Subsection/paragraph marker, e.g. '(f)' or '(c)(1)'.",
    )

    # GAO / OMB / NIST hierarchy
    chapter_or_component: str | None = Field(
        default=None,
        description="Chapter, component, or function name, e.g. 'Control Activities'.",
    )
    principle_or_topic: str | None = Field(
        default=None,
        description="Principle number/title or topical heading, e.g. 'Principle 10'.",
    )

    # IPEDS / College Scorecard hierarchy
    form_or_survey: str | None = Field(
        default=None,
        description="IPEDS survey/form identifier, e.g. 'Finance (F1A - GASB)'.",
    )
    variable_code: str | None = Field(
        default=None,
        description="Official variable or glossary code, e.g. 'F1B01' or 'CORE_REV'.",
    )

    # Physical location
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    table_id: str | None = Field(default=None, description="Table identifier if chunk is tabular.")

    @model_validator(mode="after")
    def validate_page_range(self) -> HierarchyPath:
        """Ensure page_end is never less than page_start."""
        if self.page_start is not None and self.page_end is not None and self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start.")
        return self


class RegulatoryChunkMetadata(BaseModel):
    """Authoritative metadata attached to every indexed chunk."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(
        ...,
        min_length=4,
        description="Deterministic stable ID, e.g. '2_cfr_part_200::200.414(f)::001'.",
    )
    module: CorpusModule
    source_doc: SourceDocumentId
    source_title: str = Field(..., description="Human-readable official document title.")
    issuing_agency: str = Field(..., description="Issuing U.S. federal agency (OMB, GAO, NCES, NIST).")
    public_domain_basis: Literal["17 U.S.C. § 105"] = "17 U.S.C. § 105"
    source_url: HttpUrl
    source_sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")

    # Temporal & regulatory filtering fields
    version_label: str = Field(
        ...,
        description="Document version or revision, e.g. '2024-10-01' or 'GAO-25-107721'.",
    )
    effective_date: date | None = Field(default=None, description="Official effective or publication date.")
    fiscal_year: int | None = Field(default=None, ge=1990, le=2100, description="Applicable fiscal/survey year.")
    gasb_applicable: bool | None = Field(
        default=None,
        description="True for public-institution GASB rules, False for FASB-only, None if N/A.",
    )

    # Hierarchical & relational context
    hierarchy: HierarchyPath
    breadcrumb: str = Field(
        ...,
        description="Full human-readable hierarchy path, e.g. '2 CFR Part 200 > Subpart E > § 200.414 > (f)'.",
    )
    citation_label: str = Field(
        ...,
        description="Pre-formatted canonical citation, e.g. '[2 CFR § 200.414(f)]'.",
    )
    cross_references: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Referenced sections/rules detected in text, e.g. ('2 CFR § 200.413', '2 CFR § 200.303').",
    )
    is_methodology_change: bool = Field(
        default=False,
        description="Marks IPEDS/Scorecard notes describing cross-year methodological changes.",
    )
    token_estimate: int | None = Field(default=None, ge=1)


class RegulatoryChunk(BaseModel):
    """Normalized text unit stored in JSONL and indexed for hybrid retrieval."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(..., min_length=1)
    metadata: RegulatoryChunkMetadata
