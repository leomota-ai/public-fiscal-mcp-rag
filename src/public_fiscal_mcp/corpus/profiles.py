"""Versioned corpus release profiles for isolated HF and Cloudflare deployments."""

from __future__ import annotations

from dataclasses import dataclass, field

from public_fiscal_mcp.schemas import (
    CorpusManifest,
    CorpusSourceRecord,
    RegulatoryChunk,
    SourceDocumentId,
)


@dataclass(frozen=True)
class CorpusProfile:
    """Declarative filter defining a reproducible corpus release version."""

    version: str
    description: str
    sources: frozenset[SourceDocumentId]
    fiscal_year_filters: dict[SourceDocumentId, frozenset[int]] = field(default_factory=dict)

    def matches_source_and_fy(
        self,
        source_doc: SourceDocumentId,
        fiscal_year: int | None,
    ) -> bool:
        """Return True if a record or chunk belongs to this release profile."""
        if source_doc not in self.sources:
            return False
        allowed_years = self.fiscal_year_filters.get(source_doc)
        return not (allowed_years is not None and fiscal_year not in allowed_years)

    def matches_record(self, record: CorpusSourceRecord) -> bool:
        """Return True if ``record`` is included in this release profile."""
        return self.matches_source_and_fy(record.source_doc, record.fiscal_year)

    def matches_chunk(self, chunk: RegulatoryChunk) -> bool:
        """Return True if ``chunk`` is included in this release profile."""
        return self.matches_source_and_fy(chunk.metadata.source_doc, chunk.metadata.fiscal_year)

    def filter_manifest(self, manifest: CorpusManifest) -> CorpusManifest:
        """Return a new ``CorpusManifest`` containing only records in this profile."""
        filtered = [rec for rec in manifest.sources if self.matches_record(rec)]
        return CorpusManifest(
            schema_version=manifest.schema_version,
            generated_at=manifest.generated_at,
            sources=filtered,
        )


CORPUS_PROFILES: dict[str, CorpusProfile] = {
    "v0.1": CorpusProfile(
        version="v0.1",
        description=(
            "Baseline public-domain federal corpus: 2 CFR Part 200, GAO Green Book, "
            "and NCES IPEDS Finance F1A (GASB, FY2023)."
        ),
        sources=frozenset(
            {
                SourceDocumentId.CFR_2_PART_200,
                SourceDocumentId.GAO_GREEN_BOOK,
                SourceDocumentId.IPEDS_FINANCE_GASB,
            }
        ),
        fiscal_year_filters={
            SourceDocumentId.IPEDS_FINANCE_GASB: frozenset({2023}),
        },
    ),
    "v0.2": CorpusProfile(
        version="v0.2",
        description=(
            "Multi-part eCFR (2 CFR Parts 25, 170, 180, 200; 34 CFR Part 668; "
            "45 CFR Part 75), GAO Green Book, multi-year IPEDS F1A, SFA, and EFFY."
        ),
        sources=frozenset(
            {
                SourceDocumentId.CFR_2_PART_200,
                SourceDocumentId.CFR_2_PART_25,
                SourceDocumentId.CFR_2_PART_170,
                SourceDocumentId.CFR_2_PART_180,
                SourceDocumentId.CFR_34_PART_668,
                SourceDocumentId.CFR_45_PART_75,
                SourceDocumentId.GAO_GREEN_BOOK,
                SourceDocumentId.IPEDS_FINANCE_GASB,
                SourceDocumentId.IPEDS_SFA,
                SourceDocumentId.IPEDS_EFFY,
                SourceDocumentId.IPEDS_GLOSSARY,
            }
        ),
    ),
    "v0.3": CorpusProfile(
        version="v0.3",
        description=(
            "All v0.2 sources plus GAO Yellow Book (GAGAS 2024), OMB Compliance Supplement "
            "(2 CFR Part 200 App. XI, Parts 1/3/6), NSF PAPPG (24-1), and optional local-file "
            "ingest for NIH GPS and ED FSA Handbook."
        ),
        sources=frozenset(
            {
                SourceDocumentId.CFR_2_PART_200,
                SourceDocumentId.CFR_2_PART_25,
                SourceDocumentId.CFR_2_PART_170,
                SourceDocumentId.CFR_2_PART_180,
                SourceDocumentId.CFR_34_PART_668,
                SourceDocumentId.CFR_45_PART_75,
                SourceDocumentId.GAO_GREEN_BOOK,
                SourceDocumentId.GAO_YELLOW_BOOK,
                SourceDocumentId.OMB_COMPLIANCE_SUPPLEMENT,
                SourceDocumentId.NSF_PAPPG,
                SourceDocumentId.NIH_GPS,
                SourceDocumentId.ED_FSA_HANDBOOK,
                SourceDocumentId.IPEDS_FINANCE_GASB,
                SourceDocumentId.IPEDS_SFA,
                SourceDocumentId.IPEDS_EFFY,
                SourceDocumentId.IPEDS_GLOSSARY,
            }
        ),
    ),
    "v0.4": CorpusProfile(
        version="v0.4",
        description=(
            "All v0.3 sources plus NIST AI RMF 1.0 & AI 600-1, OMB Circular A-11 (selected) "
            "& A-123 / M-16-17, GAO Cost Estimating Guide & Fraud Risk Framework, College Scorecard "
            "Technical Documentation & Dictionary, FAC Current SF-SAC Data Dictionary, and "
            "USAspending DAIMS / GSDM Data Dictionary."
        ),
        sources=frozenset(
            {
                SourceDocumentId.CFR_2_PART_200,
                SourceDocumentId.CFR_2_PART_25,
                SourceDocumentId.CFR_2_PART_170,
                SourceDocumentId.CFR_2_PART_180,
                SourceDocumentId.CFR_34_PART_668,
                SourceDocumentId.CFR_45_PART_75,
                SourceDocumentId.GAO_GREEN_BOOK,
                SourceDocumentId.GAO_YELLOW_BOOK,
                SourceDocumentId.GAO_COST_GUIDE,
                SourceDocumentId.GAO_FRAUD_RISK_FRAMEWORK,
                SourceDocumentId.OMB_CIRCULAR_A11,
                SourceDocumentId.OMB_CIRCULAR_A123,
                SourceDocumentId.OMB_COMPLIANCE_SUPPLEMENT,
                SourceDocumentId.NSF_PAPPG,
                SourceDocumentId.NIH_GPS,
                SourceDocumentId.ED_FSA_HANDBOOK,
                SourceDocumentId.NIST_AI_RMF,
                SourceDocumentId.FAC_DATA_DICTIONARY,
                SourceDocumentId.USASPENDING_DAIMS,
                SourceDocumentId.IPEDS_FINANCE_GASB,
                SourceDocumentId.IPEDS_SFA,
                SourceDocumentId.IPEDS_EFFY,
                SourceDocumentId.IPEDS_GLOSSARY,
                SourceDocumentId.COLLEGE_SCORECARD_TECH,
            }
        ),
    ),
}

PROFILE_NAMES: tuple[str, ...] = tuple(CORPUS_PROFILES.keys())


def get_profile(name: str) -> CorpusProfile:
    """Look up a ``CorpusProfile`` by canonical version name (e.g. 'v0.1', 'v0.2')."""
    normalized = name.strip().lower()
    if normalized not in CORPUS_PROFILES:
        valid = ", ".join(PROFILE_NAMES)
        raise ValueError(f"Unknown corpus profile '{name}'. Valid profiles: {valid}.")
    return CORPUS_PROFILES[normalized]
