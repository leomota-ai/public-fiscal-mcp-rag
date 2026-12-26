"""Collectors and hierarchical PDF parsers for v0.3/v0.4 federal fiscal governance documents.

Covers:
- GAO Yellow Book (GAGAS 2024 Revision, GAO-24-106786)
- OMB Compliance Supplement (2 CFR Part 200 Appendix XI, 2026: Parts 1, 3, and 6)
- NSF Proposal & Award Policies & Procedures Guide (PAPPG, NSF 24-1)
- NIST AI RMF 1.0 (NIST AI 100-1) & Generative AI Profile (NIST AI 600-1)
- OMB Circular A-11 (2025, selected sections: 10, 20, 120, 200) & A-123 / M-16-17
- GAO Cost Estimating Guide (GAO-20-195G) & Fraud Risk Framework (GAO-15-593SP)
- College Scorecard Institution Data Documentation (PDF)
- Optional local-file ingest for NIH Grants Policy Statement (NIH GPS) and
  ED Federal Student Aid (FSA) Handbook when automated download is unavailable.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pymupdf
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

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": "public-fiscal-mcp-rag/0.4.0",
}


@dataclass(frozen=True)
class FederalPdfSpec:
    """Declarative metadata for a downloadable public-domain federal PDF."""

    spec_id: str
    source_doc: SourceDocumentId
    module: CorpusModule
    title: str
    short_label: str
    issuing_agency: str
    url: str
    filename: str
    version_label: str
    effective_date: date | None
    fiscal_year: int | None
    notes: str = ""


FEDERAL_PDF_SPECS: dict[str, FederalPdfSpec] = {
    "gao_yellow_book_2024": FederalPdfSpec(
        spec_id="gao_yellow_book_2024",
        source_doc=SourceDocumentId.GAO_YELLOW_BOOK,
        module=CorpusModule.COMPLIANCE,
        title="Government Auditing Standards (Yellow Book, 2024 Revision)",
        short_label="GAO Yellow Book",
        issuing_agency="U.S. Government Accountability Office (GAO)",
        url="https://www.gao.gov/assets/gao-24-106786.pdf",
        filename="gao_yellow_book_2024_gao-24-106786.pdf",
        version_label="GAO-24-106786",
        effective_date=date(2025, 12, 15),
        fiscal_year=2024,
        notes=(
            "Official GAO Yellow Book (GAGAS 2024 Revision, GAO-24-106786). "
            "Replaces quality control with a risk-based system of quality management."
        ),
    ),
    "omb_cs_2026_part1": FederalPdfSpec(
        spec_id="omb_cs_2026_part1",
        source_doc=SourceDocumentId.OMB_COMPLIANCE_SUPPLEMENT,
        module=CorpusModule.COMPLIANCE,
        title="OMB 2 CFR Part 200 Appendix XI Compliance Supplement (2026, Part 1: Background & Purpose)",
        short_label="OMB Compliance Supp. Part 1",
        issuing_agency="Office of Management and Budget (OMB)",
        url="https://www.whitehouse.gov/wp-content/uploads/2026/11/Part-1-Background-Purpose-and-Applicability-Final-11.24.26.pdf",
        filename="omb_compliance_supplement_2026_part1.pdf",
        version_label="2026-Part-1",
        effective_date=date(2026, 11, 24),
        fiscal_year=2026,
        notes="Official OMB 2026 Compliance Supplement, Part 1 (Background, Purpose, and Applicability).",
    ),
    "omb_cs_2026_part3": FederalPdfSpec(
        spec_id="omb_cs_2026_part3",
        source_doc=SourceDocumentId.OMB_COMPLIANCE_SUPPLEMENT,
        module=CorpusModule.COMPLIANCE,
        title="OMB 2 CFR Part 200 Appendix XI Compliance Supplement (2026, Part 3: Compliance Requirements)",
        short_label="OMB Compliance Supp. Part 3",
        issuing_agency="Office of Management and Budget (OMB)",
        url="https://www.whitehouse.gov/wp-content/uploads/2026/11/Part-3-Compliance-Requirements-Final-11.24.26.pdf",
        filename="omb_compliance_supplement_2026_part3.pdf",
        version_label="2026-Part-3",
        effective_date=date(2026, 11, 24),
        fiscal_year=2026,
        notes="Official OMB 2026 Compliance Supplement, Part 3 (Cross-Cutting Compliance Requirements).",
    ),
    "omb_cs_2026_part6": FederalPdfSpec(
        spec_id="omb_cs_2026_part6",
        source_doc=SourceDocumentId.OMB_COMPLIANCE_SUPPLEMENT,
        module=CorpusModule.COMPLIANCE,
        title="OMB 2 CFR Part 200 Appendix XI Compliance Supplement (2026, Part 6: Internal Controls)",
        short_label="OMB Compliance Supp. Part 6",
        issuing_agency="Office of Management and Budget (OMB)",
        url="https://www.whitehouse.gov/wp-content/uploads/2026/11/Part-6-Internal-Controls-Final-DRAFT-9.28.26.pdf",
        filename="omb_compliance_supplement_2026_part6.pdf",
        version_label="2026-Part-6",
        effective_date=date(2026, 9, 28),
        fiscal_year=2026,
        notes="Official OMB 2026 Compliance Supplement, Part 6 (Internal Control, mapped to GAO Green Book).",
    ),
    "nsf_pappg_24_1": FederalPdfSpec(
        spec_id="nsf_pappg_24_1",
        source_doc=SourceDocumentId.NSF_PAPPG,
        module=CorpusModule.COMPLIANCE,
        title="NSF Proposal & Award Policies & Procedures Guide (PAPPG, NSF 24-1)",
        short_label="NSF PAPPG 24-1",
        issuing_agency="National Science Foundation (NSF)",
        url="https://nsf-gov-resources.nsf.gov/files/nsf24_1.pdf",
        filename="nsf_pappg_24_1.pdf",
        version_label="NSF-24-1",
        effective_date=date(2024, 5, 20),
        fiscal_year=2024,
        notes="Official NSF Proposal & Award Policies & Procedures Guide (NSF 24-1).",
    ),
    "nist_ai_rmf_1_0": FederalPdfSpec(
        spec_id="nist_ai_rmf_1_0",
        source_doc=SourceDocumentId.NIST_AI_RMF,
        module=CorpusModule.COMPLIANCE,
        title="NIST Artificial Intelligence Risk Management Framework (AI RMF 1.0, NIST AI 100-1)",
        short_label="NIST AI RMF 1.0",
        issuing_agency="National Institute of Standards and Technology (NIST)",
        url="https://nvlpubs.nist.gov/nistpubs/AI/NIST.AI.100-1.pdf",
        filename="nist_ai_rmf_1_0.pdf",
        version_label="NIST-AI-100-1",
        effective_date=date(2023, 1, 26),
        fiscal_year=2023,
        notes="Official NIST AI Risk Management Framework 1.0 (Govern, Map, Measure, Manage).",
    ),
    "nist_ai_600_1": FederalPdfSpec(
        spec_id="nist_ai_600_1",
        source_doc=SourceDocumentId.NIST_AI_RMF,
        module=CorpusModule.COMPLIANCE,
        title="NIST AI RMF Generative Artificial Intelligence Profile (NIST AI 600-1)",
        short_label="NIST AI 600-1",
        issuing_agency="National Institute of Standards and Technology (NIST)",
        url="https://nvlpubs.nist.gov/nistpubs/AI/NIST.AI.600-1.pdf",
        filename="nist_ai_600_1.pdf",
        version_label="NIST-AI-600-1",
        effective_date=date(2024, 7, 26),
        fiscal_year=2024,
        notes="Official NIST AI RMF companion profile for Generative AI risks and actions.",
    ),
    "omb_a11_2025_s10": FederalPdfSpec(
        spec_id="omb_a11_2025_s10",
        source_doc=SourceDocumentId.OMB_CIRCULAR_A11,
        module=CorpusModule.COMPLIANCE,
        title="OMB Circular No. A-11 (2025, Section 10: Overview of the Budget Process)",
        short_label="OMB A-11 Sec. 10",
        issuing_agency="Office of Management and Budget (OMB)",
        url="https://www.whitehouse.gov/wp-content/uploads/2025/08/s10.pdf",
        filename="omb_a11_2025_s10.pdf",
        version_label="2025-Sec-10",
        effective_date=date(2025, 8, 1),
        fiscal_year=2025,
        notes="Official OMB Circular No. A-11 (2025), Section 10 (Overview of the Budget Process).",
    ),
    "omb_a11_2025_s20": FederalPdfSpec(
        spec_id="omb_a11_2025_s20",
        source_doc=SourceDocumentId.OMB_CIRCULAR_A11,
        module=CorpusModule.COMPLIANCE,
        title="OMB Circular No. A-11 (2025, Section 20: Terms and Concepts)",
        short_label="OMB A-11 Sec. 20",
        issuing_agency="Office of Management and Budget (OMB)",
        url="https://www.whitehouse.gov/wp-content/uploads/2025/08/s20.pdf",
        filename="omb_a11_2025_s20.pdf",
        version_label="2025-Sec-20",
        effective_date=date(2025, 8, 1),
        fiscal_year=2025,
        notes="Official OMB Circular No. A-11 (2025), Section 20 (Terms and Concepts).",
    ),
    "omb_a11_2025_s120": FederalPdfSpec(
        spec_id="omb_a11_2025_s120",
        source_doc=SourceDocumentId.OMB_CIRCULAR_A11,
        module=CorpusModule.COMPLIANCE,
        title="OMB Circular No. A-11 (2025, Section 120: Apportionment Process)",
        short_label="OMB A-11 Sec. 120",
        issuing_agency="Office of Management and Budget (OMB)",
        url="https://www.whitehouse.gov/wp-content/uploads/2025/08/s120.pdf",
        filename="omb_a11_2025_s120.pdf",
        version_label="2025-Sec-120",
        effective_date=date(2025, 8, 1),
        fiscal_year=2025,
        notes="Official OMB Circular No. A-11 (2025), Section 120 (Apportionment Process).",
    ),
    "omb_a11_2025_s200": FederalPdfSpec(
        spec_id="omb_a11_2025_s200",
        source_doc=SourceDocumentId.OMB_CIRCULAR_A11,
        module=CorpusModule.COMPLIANCE,
        title="OMB Circular No. A-11 (2025, Section 200: Overview of the Federal Performance Framework)",
        short_label="OMB A-11 Sec. 200",
        issuing_agency="Office of Management and Budget (OMB)",
        url="https://www.whitehouse.gov/wp-content/uploads/2025/08/s200.pdf",
        filename="omb_a11_2025_s200.pdf",
        version_label="2025-Sec-200",
        effective_date=date(2025, 8, 1),
        fiscal_year=2025,
        notes="Official OMB Circular No. A-11 (2025), Section 200 (Federal Performance Framework).",
    ),
    "omb_a123_m16_17": FederalPdfSpec(
        spec_id="omb_a123_m16_17",
        source_doc=SourceDocumentId.OMB_CIRCULAR_A123,
        module=CorpusModule.COMPLIANCE,
        title="OMB Circular No. A-123 / M-16-17: Management's Responsibility for Enterprise Risk Management and Internal Control",
        short_label="OMB A-123 / M-16-17",
        issuing_agency="Office of Management and Budget (OMB)",
        url="https://www.whitehouse.gov/wp-content/uploads/legacy_drupal_files/omb/memoranda/2016/m-16-17.pdf",
        filename="omb_a123_m16_17.pdf",
        version_label="OMB-M-16-17",
        effective_date=date(2016, 7, 15),
        fiscal_year=2016,
        notes="Official OMB Memorandum M-16-17 revising Circular No. A-123 (ERM and Internal Control).",
    ),
    "gao_cost_guide_2020": FederalPdfSpec(
        spec_id="gao_cost_guide_2020",
        source_doc=SourceDocumentId.GAO_COST_GUIDE,
        module=CorpusModule.COMPLIANCE,
        title="GAO Cost Estimating and Assessment Guide (GAO-20-195G)",
        short_label="GAO Cost Guide",
        issuing_agency="U.S. Government Accountability Office (GAO)",
        url="https://www.gao.gov/assets/gao-20-195g.pdf",
        filename="gao_cost_guide_2020_gao-20-195g.pdf",
        version_label="GAO-20-195G",
        effective_date=date(2020, 3, 11),
        fiscal_year=2020,
        notes="Official GAO Cost Estimating and Assessment Guide (Best Practices, 2020).",
    ),
    "gao_fraud_risk_2015": FederalPdfSpec(
        spec_id="gao_fraud_risk_2015",
        source_doc=SourceDocumentId.GAO_FRAUD_RISK_FRAMEWORK,
        module=CorpusModule.COMPLIANCE,
        title="A Framework for Managing Fraud Risks in Federal Programs (GAO-15-593SP)",
        short_label="GAO Fraud Risk",
        issuing_agency="U.S. Government Accountability Office (GAO)",
        url="https://www.gao.gov/assets/gao-15-593sp.pdf",
        filename="gao_fraud_risk_2015_gao-15-593sp.pdf",
        version_label="GAO-15-593SP",
        effective_date=date(2015, 7, 28),
        fiscal_year=2015,
        notes="Official GAO Fraud Risk Framework (Commit, Assess, Design & Implement, Evaluate & Adapt).",
    ),
    "college_scorecard_tech_pdf": FederalPdfSpec(
        spec_id="college_scorecard_tech_pdf",
        source_doc=SourceDocumentId.COLLEGE_SCORECARD_TECH,
        module=CorpusModule.HIGHER_ED,
        title="U.S. Department of Education College Scorecard Institution Data Documentation",
        short_label="College Scorecard Doc",
        issuing_agency="U.S. Department of Education",
        url="https://collegescorecard.ed.gov/assets/InstitutionDataDocumentation.pdf",
        filename="college_scorecard_institution_doc.pdf",
        version_label="Scorecard-Inst-Doc",
        effective_date=None,
        fiscal_year=2025,
        notes="Official College Scorecard technical documentation for institution-level data files.",
    ),
}

SOURCE_SHORT_LABELS: dict[SourceDocumentId, str] = {
    SourceDocumentId.GAO_YELLOW_BOOK: "GAO Yellow Book",
    SourceDocumentId.OMB_COMPLIANCE_SUPPLEMENT: "OMB Compliance Supp.",
    SourceDocumentId.NSF_PAPPG: "NSF PAPPG",
    SourceDocumentId.NIH_GPS: "NIH GPS",
    SourceDocumentId.ED_FSA_HANDBOOK: "ED FSA Handbook",
    SourceDocumentId.NIST_AI_RMF: "NIST AI RMF",
    SourceDocumentId.OMB_CIRCULAR_A11: "OMB Circular A-11",
    SourceDocumentId.OMB_CIRCULAR_A123: "OMB Circular A-123",
    SourceDocumentId.GAO_COST_GUIDE: "GAO Cost Guide",
    SourceDocumentId.GAO_FRAUD_RISK_FRAMEWORK: "GAO Fraud Risk",
    SourceDocumentId.COLLEGE_SCORECARD_TECH: "College Scorecard Doc",
}

_CHAPTER_RE = re.compile(
    r"(?:^|\n)\s*((?:Chapter|Part)\s+(?:[IVX]+|\d{1,2})(?:\s*[:\-\u2013\u2014]\s*[^\n]{3,80})?)\s*(?:$|\n)",
    re.IGNORECASE,
)
_SECTION_CODE_RE = re.compile(
    r"(?:^|\n)\s*((?:\d{1,2}\.\d{1,3}(?:\.\d{1,3})?|[A-N]\.\s+[A-Z][^\n]{3,60}))\b"
)
_CFR_XREF_RE = re.compile(
    r"\b((?:2|34|45)\s+CFR\s+(?:part\s+)?(?:§\s*)?\d+(?:\.\d+)?(?:\([a-z0-9]+\))*)",
    re.IGNORECASE,
)
_PRINTED_PAGE_RE = re.compile(r"^\s*Page\s+(\d+)\s*$", re.MULTILINE)


def _extract_cfr_cross_references(text: str, max_refs: int = 8) -> tuple[str, ...]:
    """Detect canonical CFR citations mentioned inside federal guidance PDFs."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CFR_XREF_RE.finditer(text):
        normalized = re.sub(r"\s+", " ", match.group(1)).strip()
        lowered = normalized.lower()
        if lowered not in seen:
            seen.add(lowered)
            ordered.append(normalized)
        if len(ordered) >= max_refs:
            break
    return tuple(ordered)


def _extract_printed_page(page_text: str, fallback_page: int) -> int:
    match = _PRINTED_PAGE_RE.search(page_text[:500])
    if match:
        printed = int(match.group(1))
        if printed >= 1:
            return printed
    return fallback_page


def _split_text_blocks(text: str, max_chars: int) -> list[str]:
    """Split page text along paragraph boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if not paragraphs:
        return []
    blocks: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in paragraphs:
        sep = 2 if current else 0
        if current and current_len + sep + len(para) > max_chars:
            blocks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += sep + len(para)
    if current:
        blocks.append("\n\n".join(current))
    return blocks


def fetch_federal_pdf(
    spec: FederalPdfSpec,
    raw_dir: Path,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download an official public-domain federal PDF and return its manifest record."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = raw_dir / spec.filename

    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=120.0)
    try:
        response = http.get(spec.url, headers=DEFAULT_HEADERS, timeout=120.0)
        response.raise_for_status()
        output_path.write_bytes(response.content)
    finally:
        if owns_client:
            http.close()

    record = CorpusSourceRecord(
        source_doc=spec.source_doc,
        module=spec.module,
        title=spec.title,
        issuing_agency=spec.issuing_agency,
        official_url=HttpUrl(spec.url),
        version_label=spec.version_label,
        effective_date=spec.effective_date,
        fiscal_year=spec.fiscal_year,
        retrieved_at=datetime.now(UTC).date(),
        local_filename=spec.filename,
        sha256=compute_sha256(output_path),
        byte_size=output_path.stat().st_size,
        notes=spec.notes,
    )
    return output_path, record


def build_local_pdf_record(
    *,
    source_doc: SourceDocumentId,
    module: CorpusModule,
    title: str,
    issuing_agency: str,
    official_url: str,
    version_label: str,
    local_filename: str,
    local_path: Path,
    fiscal_year: int | None = None,
    effective_date: date | None = None,
    notes: str = "",
) -> CorpusSourceRecord:
    """Create a CorpusSourceRecord for a manually provided official federal PDF."""
    return CorpusSourceRecord(
        source_doc=source_doc,
        module=module,
        title=title,
        issuing_agency=issuing_agency,
        official_url=HttpUrl(official_url),
        version_label=version_label,
        effective_date=effective_date,
        fiscal_year=fiscal_year,
        retrieved_at=datetime.now(UTC).date(),
        local_filename=local_filename,
        sha256=compute_sha256(local_path),
        byte_size=local_path.stat().st_size,
        notes=notes,
    )


def parse_structured_pdf_pages(
    pages: Sequence[tuple[int, str]],
    source_record: CorpusSourceRecord,
    *,
    max_chars_per_chunk: int = 2200,
    min_chars_per_page: int = 40,
) -> list[RegulatoryChunk]:
    """Parse extracted (page_num, text) pairs into citation-grounded RegulatoryChunk objects."""
    short_label = SOURCE_SHORT_LABELS.get(source_record.source_doc, source_record.source_doc.value)
    version_slug = re.sub(r"[^a-z0-9]+", "_", source_record.version_label.lower()).strip("_")

    chunks: list[RegulatoryChunk] = []
    current_chapter: str | None = None
    seq_by_key: dict[str, int] = {}

    for page_num, raw_text in pages:
        cleaned_page = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if len(cleaned_page) < min_chars_per_page:
            continue

        chap_match = _CHAPTER_RE.search(cleaned_page[:1200])
        if chap_match:
            candidate = re.sub(r"\s+", " ", chap_match.group(1)).strip()
            if len(candidate) <= 90:
                current_chapter = candidate

        cited_page = _extract_printed_page(cleaned_page, page_num)
        blocks = _split_text_blocks(cleaned_page, max_chars_per_chunk)

        for block in blocks:
            sec_match = _SECTION_CODE_RE.search(block)
            sec_code = re.sub(r"\s+", " ", sec_match.group(1)).strip() if sec_match else None

            topic = sec_code or current_chapter or source_record.version_label
            if len(topic) > 48:
                topic = topic[:45].rstrip() + "..."
            citation_label = f"[{short_label} ({source_record.version_label}), {topic}, p. {cited_page}]"

            breadcrumb_parts = [short_label, source_record.version_label]
            if current_chapter:
                breadcrumb_parts.append(current_chapter)
            if sec_code:
                breadcrumb_parts.append(sec_code)
            breadcrumb_parts.append(f"p. {cited_page}")
            breadcrumb = " > ".join(breadcrumb_parts)

            chunk_key = f"{source_record.source_doc.value}::{version_slug}::p{cited_page}"
            seq_by_key[chunk_key] = seq_by_key.get(chunk_key, 0) + 1
            chunk_id = f"{chunk_key}::{seq_by_key[chunk_key]:02d}"

            hierarchy = HierarchyPath(
                chapter_or_component=current_chapter,
                section=sec_code,
                page_start=cited_page,
                page_end=cited_page,
            )
            metadata = RegulatoryChunkMetadata(
                chunk_id=chunk_id,
                module=source_record.module,
                source_doc=source_record.source_doc,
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
                cross_references=_extract_cfr_cross_references(block),
                is_methodology_change=False,
                token_estimate=estimate_tokens(block),
            )
            chunks.append(RegulatoryChunk(text=block, metadata=metadata))

    return chunks


def parse_structured_pdf(
    pdf_path: Path,
    source_record: CorpusSourceRecord,
    *,
    max_chars_per_chunk: int = 2200,
    min_chars_per_page: int = 40,
) -> list[RegulatoryChunk]:
    """Extract text page-by-page with PyMuPDF and parse into hierarchical chunks."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(str(pdf_path)) as doc:  # type: ignore[no-untyped-call]
        for index, page in enumerate(doc, start=1):
            text = str(page.get_text("text"))
            pages.append((index, text))
    return parse_structured_pdf_pages(
        pages,
        source_record,
        max_chars_per_chunk=max_chars_per_chunk,
        min_chars_per_page=min_chars_per_page,
    )
