"""Collector and hierarchical XML parser for multi-part eCFR federal regulations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
from lxml import etree
from pydantic import HttpUrl

from public_fiscal_mcp.corpus.manifest import compute_sha256, estimate_tokens
from public_fiscal_mcp.schemas import (
    CorpusModule,
    CorpusSourceRecord,
    HierarchyPath,
    RegulatoryChunk,
    RegulatoryChunkMetadata,
    SourceDocumentId,
)

ECFR_TITLES_URL = "https://www.ecfr.gov/api/versioner/v1/titles.json"
ECFR_PART_URL_TEMPLATE = (
    "https://www.ecfr.gov/api/versioner/v1/full/{date}/title-{title_num}.xml?part={part_num}"
)
ECFR_PART_200_URL_TEMPLATE = "https://www.ecfr.gov/api/versioner/v1/full/{date}/title-2.xml?part=200"
GOVINFO_PART_200_URL = (
    "https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xml/CFR-2025-title2-vol1-part200.xml"
)
GOVINFO_PART_200_DATE = "2025-01-01"

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": "public-fiscal-mcp-rag/0.2.0",
    "Accept-Encoding": "gzip",
}

_KNOWN_CFR_PARTS: frozenset[str] = frozenset({"25", "75", "170", "180", "200", "668"})


@dataclass(frozen=True)
class CFRPartSpec:
    """Declarative specification for an eCFR regulation part."""

    source_doc: SourceDocumentId
    module: CorpusModule
    title_num: int
    part_num: str
    title_text: str
    issuing_agency: str
    govinfo_fallback_url: str | None = None
    govinfo_fallback_date: str = "2025-01-01"


ECFR_PART_SPECS: dict[SourceDocumentId, CFRPartSpec] = {
    SourceDocumentId.CFR_2_PART_200: CFRPartSpec(
        source_doc=SourceDocumentId.CFR_2_PART_200,
        module=CorpusModule.COMPLIANCE,
        title_num=2,
        part_num="200",
        title_text=(
            "2 CFR Part 200 — Uniform Administrative Requirements, Cost Principles, "
            "and Audit Requirements for Federal Awards"
        ),
        issuing_agency="Office of Management and Budget (OMB) / eCFR",
        govinfo_fallback_url=GOVINFO_PART_200_URL,
        govinfo_fallback_date=GOVINFO_PART_200_DATE,
    ),
    SourceDocumentId.CFR_2_PART_25: CFRPartSpec(
        source_doc=SourceDocumentId.CFR_2_PART_25,
        module=CorpusModule.COMPLIANCE,
        title_num=2,
        part_num="25",
        title_text="2 CFR Part 25 — Universal Identifier and System for Award Management",
        issuing_agency="Office of Management and Budget (OMB) / eCFR",
        govinfo_fallback_url=(
            "https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xml/"
            "CFR-2025-title2-vol1-part25.xml"
        ),
    ),
    SourceDocumentId.CFR_2_PART_170: CFRPartSpec(
        source_doc=SourceDocumentId.CFR_2_PART_170,
        module=CorpusModule.COMPLIANCE,
        title_num=2,
        part_num="170",
        title_text="2 CFR Part 170 — Reporting Subaward and Executive Compensation Information",
        issuing_agency="Office of Management and Budget (OMB) / eCFR",
        govinfo_fallback_url=(
            "https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xml/"
            "CFR-2025-title2-vol1-part170.xml"
        ),
    ),
    SourceDocumentId.CFR_2_PART_180: CFRPartSpec(
        source_doc=SourceDocumentId.CFR_2_PART_180,
        module=CorpusModule.COMPLIANCE,
        title_num=2,
        part_num="180",
        title_text=(
            "2 CFR Part 180 — OMB Guidelines to Agencies on Governmentwide Debarment "
            "and Suspension (Nonprocurement)"
        ),
        issuing_agency="Office of Management and Budget (OMB) / eCFR",
        govinfo_fallback_url=(
            "https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xml/"
            "CFR-2025-title2-vol1-part180.xml"
        ),
    ),
    SourceDocumentId.CFR_34_PART_668: CFRPartSpec(
        source_doc=SourceDocumentId.CFR_34_PART_668,
        module=CorpusModule.HIGHER_ED,
        title_num=34,
        part_num="668",
        title_text="34 CFR Part 668 — Student Assistance General Provisions (Title IV)",
        issuing_agency="U.S. Department of Education / eCFR",
        govinfo_fallback_url=(
            "https://www.govinfo.gov/content/pkg/CFR-2025-title34-vol3/xml/"
            "CFR-2025-title34-vol3-part668.xml"
        ),
    ),
    SourceDocumentId.CFR_45_PART_75: CFRPartSpec(
        source_doc=SourceDocumentId.CFR_45_PART_75,
        module=CorpusModule.COMPLIANCE,
        title_num=45,
        part_num="75",
        title_text=(
            "45 CFR Part 75 — Uniform Administrative Requirements, Cost Principles, "
            "and Audit Requirements for HHS Awards (CFR-2024 Historical Edition)"
        ),
        issuing_agency="U.S. Department of Health and Human Services (HHS) / GPO GovInfo",
        govinfo_fallback_url=(
            "https://www.govinfo.gov/content/pkg/CFR-2024-title45-vol1/xml/"
            "CFR-2024-title45-vol1-part75.xml"
        ),
        govinfo_fallback_date="2024-10-01",
    ),
}

_SUBSECTION_LEAD_RE = re.compile(r"^\(([a-z])\)(?:\s|$)")
_EXPLICIT_CFR_REF_RE = re.compile(
    r"(\d+)\s+CFR\s+(?:part\s+)?§*\s*(\d+\.\d+[A-Za-z]?(?:\([a-z0-9]+\))*)",
    re.IGNORECASE,
)
_IMPLICIT_CFR_REF_RE = re.compile(
    r"§§?\s*(\d+\.\d+[A-Za-z]?(?:\([a-z0-9]+\))*)",
    re.IGNORECASE,
)


def resolve_latest_title_date(client: httpx.Client, title_num: int) -> str:
    """Query the eCFR Versioner titles endpoint for a CFR Title's latest up_to_date_as_of date."""
    response = client.get(ECFR_TITLES_URL, headers=DEFAULT_HEADERS, timeout=30.0)
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    for title in payload.get("titles", []):
        if title.get("number") == title_num:
            as_of = title.get("up_to_date_as_of") or title.get("latest_issue_date")
            if isinstance(as_of, str) and as_of:
                return as_of
    raise ValueError(f"Could not resolve up_to_date_as_of date for CFR Title {title_num} from eCFR API.")


def resolve_latest_title2_date(client: httpx.Client) -> str:
    """Query the eCFR Versioner titles endpoint for Title 2's latest up_to_date_as_of date."""
    return resolve_latest_title_date(client, 2)


def fetch_ecfr_part(
    spec: CFRPartSpec,
    raw_dir: Path,
    version_date: str | None = None,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download a CFR part XML from eCFR Versioner API, falling back to GPO GovInfo CFR XML."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=60.0)
    used_fallback = False
    try:
        try:
            resolved_date = version_date or resolve_latest_title_date(http, spec.title_num)
            url = ECFR_PART_URL_TEMPLATE.format(
                date=resolved_date,
                title_num=spec.title_num,
                part_num=spec.part_num,
            )
            response = http.get(url, headers=DEFAULT_HEADERS, timeout=90.0)
            response.raise_for_status()
            content = response.content
            agency = spec.issuing_agency
            notes = "Fetched via eCFR Versioner API XML preserving Subpart -> Section -> Subsection hierarchy."
        except httpx.HTTPError:
            if version_date is not None or not spec.govinfo_fallback_url:
                raise
            used_fallback = True
            resolved_date = spec.govinfo_fallback_date
            url = spec.govinfo_fallback_url
            fallback_resp = http.get(url, headers=DEFAULT_HEADERS, timeout=120.0)
            fallback_resp.raise_for_status()
            content = fallback_resp.content
            if content.lstrip()[:15].lower().startswith(b"<!doctype html"):
                raise RuntimeError(f"GovInfo fallback returned HTML error page for {url}") from None
            agency = spec.issuing_agency.replace("/ eCFR", "/ GPO GovInfo")
            edition_tag = spec.govinfo_fallback_date[:4]
            notes = (
                f"Fetched via official GPO GovInfo annual CFR XML edition ({url.rsplit('/', 1)[-1]}) "
                "because the eCFR Versioner API did not serve this part on the latest date."
            )
        local_name = f"{spec.source_doc.value}_{resolved_date}.xml"
        output_path = raw_dir / local_name
        output_path.write_bytes(content)
    finally:
        if owns_client:
            http.close()

    effective = date.fromisoformat(resolved_date)
    record = CorpusSourceRecord(
        source_doc=spec.source_doc,
        module=spec.module,
        title=spec.title_text,
        issuing_agency=agency,
        official_url=HttpUrl(url),
        version_label=resolved_date if not used_fallback else f"CFR-{edition_tag} ({resolved_date})",
        effective_date=effective,
        fiscal_year=effective.year,
        retrieved_at=datetime.now(UTC).date(),
        local_filename=local_name,
        sha256=compute_sha256(output_path),
        byte_size=output_path.stat().st_size,
        notes=notes,
    )
    return output_path, record


def fetch_ecfr_part_200(
    raw_dir: Path,
    version_date: str | None = None,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download 2 CFR Part 200 XML from eCFR Versioner API, falling back to GPO GovInfo CFR XML."""
    return fetch_ecfr_part(
        ECFR_PART_SPECS[SourceDocumentId.CFR_2_PART_200],
        raw_dir=raw_dir,
        version_date=version_date,
        client=client,
    )


def extract_cfr_cross_references(
    text: str,
    self_section: str | None = None,
    default_title: int = 2,
) -> tuple[str, ...]:
    """Extract and normalize cross-references to CFR sections across known federal parts."""
    seen: set[str] = set()
    ordered_hits: list[tuple[int, str]] = []
    explicit_spans: list[tuple[int, int]] = []

    for match in _EXPLICIT_CFR_REF_RE.finditer(text):
        explicit_spans.append(match.span())
        title_str = match.group(1)
        raw_target = match.group(2)
        base_section = raw_target.split("(", 1)[0]
        if self_section and base_section == self_section:
            continue
        part_prefix = base_section.split(".", 1)[0]
        if part_prefix not in _KNOWN_CFR_PARTS:
            continue
        normalized = f"{title_str} CFR § {raw_target}"
        ordered_hits.append((match.start(), normalized))

    for match in _IMPLICIT_CFR_REF_RE.finditer(text):
        start, end = match.span()
        if any(es <= start and end <= ee for es, ee in explicit_spans):
            continue
        raw_target = match.group(1)
        base_section = raw_target.split("(", 1)[0]
        if self_section and base_section == self_section:
            continue
        part_prefix = base_section.split(".", 1)[0]
        if part_prefix not in _KNOWN_CFR_PARTS:
            continue
        normalized = f"{default_title} CFR § {raw_target}"
        ordered_hits.append((start, normalized))

    ordered_hits.sort(key=lambda item: item[0])
    refs: list[str] = []
    for _pos, normalized in ordered_hits:
        if normalized not in seen:
            seen.add(normalized)
            refs.append(normalized)
    return tuple(refs)


def _clean_text(element: etree._Element) -> str:
    text = "".join(str(part) for part in element.itertext())
    return " ".join(text.split())


def _xpath_elements(node: etree._Element, expr: str) -> list[etree._Element]:
    result = node.xpath(expr)
    if not isinstance(result, list):
        return []
    return [item for item in result if isinstance(item, etree._Element)]


def _normalize_subpart(div6: etree._Element) -> str | None:
    attr_n = (div6.get("N") or "").strip()
    if attr_n:
        return attr_n if attr_n.lower().startswith("subpart") else f"Subpart {attr_n}"
    head = div6.find("HEAD")
    if head is not None:
        head_text = _clean_text(head)
        if head_text:
            return head_text.split("—", 1)[0].split(" - ", 1)[0].strip()
    return None


def _split_paragraphs_by_size(paragraphs: list[str], max_chars: int) -> list[str]:
    """Pack paragraphs into chunks up to max_chars without splitting mid-paragraph."""
    groups: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in paragraphs:
        sep = 2 if current else 0
        if current and current_len + sep + len(para) > max_chars:
            groups.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += sep + len(para)
    if current:
        groups.append("\n\n".join(current))
    return groups


def _find_parent_subpart(section_el: etree._Element) -> str | None:
    for ancestor in section_el.iterancestors():
        tag_upper = str(ancestor.tag).upper()
        if tag_upper == "DIV6" and (ancestor.get("TYPE") or "").upper() == "SUBPART":
            return _normalize_subpart(ancestor)
        if tag_upper == "SUBPART":
            hd = ancestor.find("HD")
            if hd is not None:
                hd_text = _clean_text(hd)
                if hd_text:
                    return hd_text.split("—", 1)[0].split(" - ", 1)[0].strip()
    return None


def _group_section_paragraphs(paragraphs: list[str]) -> list[tuple[str | None, list[str]]]:
    """Group section paragraphs under top-level lettered subsections (a), (b), ..."""
    groups: list[tuple[str | None, list[str]]] = []
    current_sub: str | None = None
    current_paras: list[str] = []

    for para in paragraphs:
        lead = _SUBSECTION_LEAD_RE.match(para)
        if lead:
            if current_paras:
                groups.append((current_sub, current_paras))
            current_sub = f"({lead.group(1)})"
            current_paras = [para]
        else:
            current_paras.append(para)

    if current_paras:
        groups.append((current_sub, current_paras))
    return groups


def _extract_section_header(section_el: etree._Element, part_num: str = "200") -> tuple[str, str]:
    """Return (section_id, heading_text) for both eCFR DIV8 and GPO GovInfo SECTION elements."""
    section_num_re = re.compile(rf"({re.escape(part_num)}\.\d+[A-Za-z]?)")
    head_el = section_el.find("HEAD")
    if head_el is not None:
        head_text = _clean_text(head_el)
        attr_n = (section_el.get("N") or "").strip()
        num_match = section_num_re.search(attr_n) or section_num_re.search(head_text)
        section_id = num_match.group(1) if num_match else attr_n.lstrip("§").strip()
        return section_id, head_text

    sectno_el = section_el.find("SECTNO")
    subj_el = section_el.find("SUBJECT")
    sectno_text = _clean_text(sectno_el) if sectno_el is not None else ""
    subj_text = _clean_text(subj_el) if subj_el is not None else ""
    head_text = f"{sectno_text} {subj_text}".strip()
    num_match = section_num_re.search(sectno_text) or section_num_re.search(head_text)
    section_id = num_match.group(1) if num_match else sectno_text.lstrip("§").strip()
    return section_id, head_text


def parse_ecfr_xml(
    xml_path: Path,
    source_record: CorpusSourceRecord,
    max_chars_per_chunk: int = 2400,
) -> list[RegulatoryChunk]:
    """Parse eCFR or GPO GovInfo CFR part XML into hierarchically annotated RegulatoryChunk objects."""
    spec = ECFR_PART_SPECS.get(
        source_record.source_doc,
        ECFR_PART_SPECS[SourceDocumentId.CFR_2_PART_200],
    )
    parser = etree.XMLParser(resolve_entities=False, recover=True, no_network=True)
    tree = etree.parse(str(xml_path), parser=parser)
    root = tree.getroot()

    chunks: list[RegulatoryChunk] = []
    section_elements = _xpath_elements(root, "//DIV8[@TYPE='SECTION']")
    if not section_elements:
        section_elements = _xpath_elements(root, "//SECTION")

    for section_el in section_elements:
        section_id, head_text = _extract_section_header(section_el, part_num=spec.part_num)
        if not section_id:
            continue

        subpart = _find_parent_subpart(section_el)
        raw_paragraphs: list[str] = []
        for p_el in _xpath_elements(section_el, ".//P"):
            cleaned = _clean_text(p_el)
            if cleaned:
                raw_paragraphs.append(cleaned)

        if not raw_paragraphs:
            continue

        subsection_groups = _group_section_paragraphs(raw_paragraphs)
        for subsection, paras in subsection_groups:
            packed = _split_paragraphs_by_size(paras, max_chars_per_chunk)
            for idx, body in enumerate(packed, start=1):
                header_prefix = f"{head_text}\n\n" if head_text else ""
                chunk_text = f"{header_prefix}{body}".strip()
                sub_suffix = subsection or ""
                citation_label = f"[{spec.title_num} CFR § {section_id}{sub_suffix}]"
                breadcrumb_parts = [f"{spec.title_num} CFR Part {spec.part_num}"]
                if subpart:
                    breadcrumb_parts.append(subpart)
                breadcrumb_parts.append(f"§ {section_id}")
                if subsection:
                    breadcrumb_parts.append(subsection)
                breadcrumb = " > ".join(breadcrumb_parts)
                chunk_id = f"{spec.source_doc.value}::{section_id}{sub_suffix}::{idx:03d}"

                hierarchy = HierarchyPath(
                    title=str(spec.title_num),
                    part=spec.part_num,
                    subpart=subpart,
                    section=section_id,
                    subsection=subsection,
                )
                metadata = RegulatoryChunkMetadata(
                    chunk_id=chunk_id,
                    module=spec.module,
                    source_doc=spec.source_doc,
                    source_title=source_record.title,
                    issuing_agency=source_record.issuing_agency,
                    source_url=source_record.official_url,
                    source_sha256=source_record.sha256,
                    version_label=source_record.version_label,
                    effective_date=source_record.effective_date,
                    fiscal_year=source_record.fiscal_year,
                    gasb_applicable=None,
                    hierarchy=hierarchy,
                    breadcrumb=breadcrumb,
                    citation_label=citation_label,
                    cross_references=extract_cfr_cross_references(
                        body,
                        self_section=section_id,
                        default_title=spec.title_num,
                    ),
                    is_methodology_change=False,
                    token_estimate=estimate_tokens(chunk_text),
                )
                chunks.append(RegulatoryChunk(text=chunk_text, metadata=metadata))

    return chunks
