"""Strict metadata filtering and CFR section normalization for hybrid retrieval."""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from public_fiscal_mcp.schemas import CorpusModule, RegulatoryChunk, SourceDocumentId

_CFR_SECTION_INPUT_RE = re.compile(
    r"(?:\d+\s*CFR\s*)?(?:§+\s*)?(\d+\.\d+[A-Za-z]?)((?:\([a-z0-9]+\))*)",
    re.IGNORECASE,
)


def normalize_cfr_section(raw: str) -> tuple[str, str | None] | None:
    """Parse a CFR section reference into ``(base_section, subsection_or_none)``.

    Examples:
        - ``"2 CFR § 200.414(f)"`` -> ``("200.414", "(f)")``
        - ``"2 CFR § 180.300"`` -> ``("180.300", None)``
        - ``"34 CFR § 668.22(a)"`` -> ``("668.22", "(a)")``
        - ``"45 CFR § 75.414(f)"`` -> ``("75.414", "(f)")``
        - ``"§ 200.414"`` -> ``("200.414", None)``
        - ``"200.414(c)(1)"`` -> ``("200.414", "(c)(1)")``
        - ``"F1A01"`` -> ``None``
    """
    cleaned = raw.strip()
    if not cleaned:
        return None
    match = _CFR_SECTION_INPUT_RE.fullmatch(cleaned)
    if match is None:
        return None
    base = match.group(1)
    subsection = match.group(2).lower() or None
    return base, subsection


class MetadataFilter(BaseModel):
    """Strict metadata filters applied before ranking."""

    model_config = ConfigDict(frozen=True)

    module: CorpusModule | None = Field(default=None)
    source_doc: SourceDocumentId | None = Field(default=None)
    section: str | None = Field(default=None)
    fiscal_year: int | None = Field(default=None, ge=1990, le=2100)
    gasb_applicable: bool | None = Field(default=None)
    effective_date: date | None = Field(default=None)
    effective_date_from: date | None = Field(default=None)
    effective_date_to: date | None = Field(default=None)
    is_methodology_change: bool | None = Field(default=None)


def _matches_section(chunk: RegulatoryChunk, raw_section: str) -> bool:
    hierarchy = chunk.metadata.hierarchy
    parsed_cfr = normalize_cfr_section(raw_section)
    if parsed_cfr is not None:
        target_base, target_sub = parsed_cfr
        if (hierarchy.section or "").lower() != target_base.lower():
            return False
        if target_sub is not None:
            chunk_sub = (hierarchy.subsection or "").lower()
            if chunk_sub != target_sub and not chunk_sub.startswith(target_sub):
                return False
        return True

    target = raw_section.strip().lower()
    candidates = (
        hierarchy.section,
        hierarchy.variable_code,
        hierarchy.principle_or_topic,
    )
    for candidate in candidates:
        if candidate is None:
            continue
        cand_lower = candidate.strip().lower()
        if cand_lower == target:
            return True
    return False


def matches_filter(chunk: RegulatoryChunk, flt: MetadataFilter | None) -> bool:
    """Return True if ``chunk`` satisfies every non-None constraint in ``flt``."""
    if flt is None:
        return True

    meta = chunk.metadata
    if flt.module is not None and meta.module != flt.module:
        return False
    if flt.source_doc is not None and meta.source_doc != flt.source_doc:
        return False
    if flt.section is not None and not _matches_section(chunk, flt.section):
        return False
    if flt.fiscal_year is not None and meta.fiscal_year != flt.fiscal_year:
        return False
    if flt.gasb_applicable is not None and meta.gasb_applicable is not flt.gasb_applicable:
        return False

    if (
        flt.effective_date is not None
        or flt.effective_date_from is not None
        or flt.effective_date_to is not None
    ):
        if meta.effective_date is None:
            return False
        if flt.effective_date is not None and meta.effective_date != flt.effective_date:
            return False
        if flt.effective_date_from is not None and meta.effective_date < flt.effective_date_from:
            return False
        if flt.effective_date_to is not None and meta.effective_date > flt.effective_date_to:
            return False

    return not (
        flt.is_methodology_change is not None
        and meta.is_methodology_change is not flt.is_methodology_change
    )


def filter_to_dict(flt: MetadataFilter | None) -> dict[str, str | int | bool]:
    """Convert a ``MetadataFilter`` into a JSON-safe dictionary for ``GroundedAnswer``."""
    if flt is None:
        return {}
    result: dict[str, str | int | bool] = {}
    for field_name in (
        "module",
        "source_doc",
        "section",
        "fiscal_year",
        "gasb_applicable",
        "effective_date",
        "effective_date_from",
        "effective_date_to",
        "is_methodology_change",
    ):
        value = getattr(flt, field_name)
        if value is None:
            continue
        if isinstance(value, date):
            result[field_name] = value.isoformat()
        elif isinstance(value, (CorpusModule, SourceDocumentId)):
            result[field_name] = value.value
        else:
            result[field_name] = value
    return result
