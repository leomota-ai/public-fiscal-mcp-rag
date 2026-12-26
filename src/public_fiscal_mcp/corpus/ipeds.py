"""Collector and parsers for NCES IPEDS Finance (GASB) manuals and Official Glossary."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pymupdf
from lxml import etree
from lxml import html as lxml_html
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
    "User-Agent": "public-fiscal-mcp-rag/0.1.0",
}

IPEDS_SURVEY_MATERIALS_URL = "https://surveys.nces.ed.gov/ipeds/public/survey-materials/results?surveyid=9"
IPEDS_F1A_DICT_CANDIDATES: tuple[tuple[int, str], ...] = (
    (2024, "https://nces.ed.gov/ipeds/datacenter/data/F2324_F1A_Dict.zip"),
    (2023, "https://nces.ed.gov/ipeds/datacenter/data/F2223_F1A_Dict.zip"),
    (2022, "https://nces.ed.gov/ipeds/datacenter/data/F2122_F1A_Dict.zip"),
    (2021, "https://nces.ed.gov/ipeds/datacenter/data/F2021_F1A_Dict.zip"),
)
IPEDS_SFA_DICT_CANDIDATES: tuple[tuple[int, str], ...] = (
    (2024, "https://nces.ed.gov/ipeds/datacenter/data/SFA2324_Dict.zip"),
    (2023, "https://nces.ed.gov/ipeds/datacenter/data/SFA2223_Dict.zip"),
    (2022, "https://nces.ed.gov/ipeds/datacenter/data/SFA2122_Dict.zip"),
)
IPEDS_EFFY_DICT_CANDIDATES: tuple[tuple[int, str], ...] = (
    (2024, "https://nces.ed.gov/ipeds/datacenter/data/EFFY2024_Dict.zip"),
    (2023, "https://nces.ed.gov/ipeds/datacenter/data/EFFY2023_Dict.zip"),
    (2022, "https://nces.ed.gov/ipeds/datacenter/data/EFFY2022_Dict.zip"),
)
IPEDS_GLOSSARY_PAGE_URL = "https://surveys.nces.ed.gov/ipeds/public/glossary"
IPEDS_GLOSSARY_API_CANDIDATES = (
    "https://surveys.nces.ed.gov/ipeds/api/glossary/export?format=json",
    "https://surveys.nces.ed.gov/ipeds/public/glossary?export=json",
)

_PART_HEADING_RE = re.compile(
    r"\b(Part\s+[A-Z](?:-[0-9]+)?)\b(?:\s*[:\-\u2013\u2014]\s*([^\n]{2,120}))?",
    re.IGNORECASE,
)
_VARIABLE_CODE_RE = re.compile(r"\b(F[123][A-Z][0-9]{2}[A-Z]?)\b")
_METHODOLOGY_CHANGE_RE = re.compile(
    r"\b(changes?\s+in\s+reporting|revised\s+for|new\s+in\s+FY|updated\s+methodology|methodology\s+change|effective\s+FY)\b",
    re.IGNORECASE,
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class IPEDSFinanceSection:
    """Normalized section extracted from an IPEDS Finance (GASB) HTML or PDF manual."""

    part_label: str
    heading: str
    text: str
    page_start: int | None = None
    page_end: int | None = None
    variable_code: str | None = None
    is_methodology_change: bool = False


def _slugify(value: str) -> str:
    slug = _SLUG_RE.sub("_", value.lower()).strip("_")
    return slug[:48] or "entry"


def _is_methodology_note(text: str) -> bool:
    return bool(_METHODOLOGY_CHANGE_RE.search(text))


def _infer_gasb_flag(term: str, definition: str) -> bool | None:
    """Distinguish GASB public-institution rules from FASB-only rules."""
    combined = f"{term} {definition}".upper()
    has_gasb = "GASB" in combined or "PUBLIC INSTITUTION" in combined
    has_fasb = "FASB" in combined or "PRIVATE NONPROFIT" in combined
    if has_gasb:
        return True
    if has_fasb and not has_gasb:
        return False
    return None


def _split_blocks(text: str, max_chars: int) -> list[str]:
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


def parse_ipeds_finance_sections(
    sections: Sequence[IPEDSFinanceSection],
    source_record: CorpusSourceRecord,
    max_chars_per_chunk: int = 2200,
) -> list[RegulatoryChunk]:
    """Convert normalized IPEDS Finance (GASB) sections into RegulatoryChunk objects."""
    chunks: list[RegulatoryChunk] = []
    fy_label = f"FY{source_record.fiscal_year}" if source_record.fiscal_year else source_record.version_label
    seq_by_key: dict[str, int] = {}

    for sec in sections:
        cleaned = sec.text.strip()
        if not cleaned:
            continue
        blocks = _split_blocks(cleaned, max_chars_per_chunk)
        for block in blocks:
            var_code = sec.variable_code
            if var_code is None:
                var_match = _VARIABLE_CODE_RE.search(block)
                var_code = var_match.group(1) if var_match else None

            if sec.page_start is not None:
                if sec.page_end is not None and sec.page_end > sec.page_start:
                    loc = f"pp. {sec.page_start}-{sec.page_end}"
                else:
                    loc = f"p. {sec.page_start}"
                citation_label = f"[IPEDS Finance Manual, GASB, {fy_label}, {loc}]"
            else:
                citation_label = f"[IPEDS Finance Manual, GASB, {fy_label}, {sec.part_label}]"

            breadcrumb_parts = [f"IPEDS Finance ({fy_label})", "Public GASB", sec.part_label]
            if var_code:
                breadcrumb_parts.append(var_code)
            breadcrumb = " > ".join(breadcrumb_parts)

            key = f"{source_record.source_doc.value}::{_slugify(sec.part_label)}"
            seq_by_key[key] = seq_by_key.get(key, 0) + 1
            chunk_id = f"{key}::{seq_by_key[key]:03d}"

            body_with_heading = f"{sec.heading}\n\n{block}" if sec.heading and sec.heading not in block else block
            is_change = sec.is_methodology_change or _is_methodology_note(body_with_heading)

            hierarchy = HierarchyPath(
                form_or_survey=f"Finance (GASB - {fy_label})",
                chapter_or_component=sec.part_label,
                section=sec.part_label,
                variable_code=var_code,
                page_start=sec.page_start,
                page_end=sec.page_end or sec.page_start,
            )
            metadata = RegulatoryChunkMetadata(
                chunk_id=chunk_id,
                module=CorpusModule.HIGHER_ED,
                source_doc=SourceDocumentId.IPEDS_FINANCE_GASB,
                source_title=source_record.title,
                issuing_agency=source_record.issuing_agency,
                source_url=source_record.official_url,
                source_sha256=source_record.sha256,
                version_label=source_record.version_label,
                effective_date=source_record.effective_date,
                fiscal_year=source_record.fiscal_year,
                gasb_applicable=True,
                hierarchy=hierarchy,
                breadcrumb=breadcrumb,
                citation_label=citation_label,
                cross_references=(),
                is_methodology_change=is_change,
                token_estimate=estimate_tokens(body_with_heading),
            )
            chunks.append(RegulatoryChunk(text=body_with_heading, metadata=metadata))

    return chunks


def _clean_text(element: etree._Element) -> str:
    return " ".join("".join(str(part) for part in element.itertext()).split())


def _xpath_elements(node: etree._Element, expr: str) -> list[etree._Element]:
    result = node.xpath(expr)
    if not isinstance(result, list):
        return []
    return [item for item in result if isinstance(item, etree._Element)]


def parse_ipeds_finance_html(
    html_text: str,
    source_record: CorpusSourceRecord,
    max_chars_per_chunk: int = 2200,
) -> list[RegulatoryChunk]:
    """Parse an IPEDS Finance (GASB) HTML instructions page into RegulatoryChunk objects."""
    tree = lxml_html.fromstring(html_text)
    for noise in _xpath_elements(tree, "//script | //style | //nav | //header | //footer"):
        parent = noise.getparent()
        if parent is not None:
            parent.remove(noise)

    elements = _xpath_elements(tree, "//h1 | //h2 | //h3 | //h4 | //p | //li | //tr")
    sections: list[IPEDSFinanceSection] = []
    current_part = "General Instructions"
    current_heading = "General Instructions"
    current_lines: list[str] = []

    def flush() -> None:
        if current_lines:
            joined = "\n\n".join(current_lines)
            sections.append(
                IPEDSFinanceSection(
                    part_label=current_part,
                    heading=current_heading,
                    text=joined,
                    is_methodology_change=_is_methodology_note(current_heading) or _is_methodology_note(joined),
                )
            )
            current_lines.clear()

    for el in elements:
        tag = str(el.tag).lower()
        text = _clean_text(el)
        if not text:
            continue
        if tag in {"h1", "h2", "h3", "h4"}:
            part_match = _PART_HEADING_RE.search(text)
            if part_match or "change" in text.lower() or "reporting" in text.lower():
                flush()
                current_part = part_match.group(1).title() if part_match else text[:60]
                current_heading = text
                continue
        if tag == "tr":
            cells = [_clean_text(cell) for cell in _xpath_elements(el, "./th | ./td")]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                current_lines.append(row_text)
        else:
            current_lines.append(text)

    flush()
    return parse_ipeds_finance_sections(sections, source_record, max_chars_per_chunk=max_chars_per_chunk)


def parse_ipeds_finance_pdf(
    pdf_path: Path,
    source_record: CorpusSourceRecord,
    max_chars_per_chunk: int = 2200,
) -> list[RegulatoryChunk]:
    """Parse an IPEDS Finance (GASB) PDF manual into RegulatoryChunk objects."""
    sections: list[IPEDSFinanceSection] = []
    current_part = "General Instructions"
    current_heading = "General Instructions"

    with pymupdf.open(str(pdf_path)) as doc:  # type: ignore[no-untyped-call]
        for page_num, page in enumerate(doc, start=1):
            text = str(page.get_text("text")).replace("\r\n", "\n").replace("\r", "\n").strip()
            if not text:
                continue
            part_match = _PART_HEADING_RE.search(text)
            if part_match:
                current_part = part_match.group(1).title()
                subtitle = (part_match.group(2) or "").strip()
                current_heading = f"{current_part} — {subtitle}" if subtitle else current_part
            sections.append(
                IPEDSFinanceSection(
                    part_label=current_part,
                    heading=current_heading,
                    text=text,
                    page_start=page_num,
                    page_end=page_num,
                    is_methodology_change=_is_methodology_note(text),
                )
            )

    return parse_ipeds_finance_sections(sections, source_record, max_chars_per_chunk=max_chars_per_chunk)


def parse_ipeds_glossary_entries(
    entries: Sequence[dict[str, str]],
    source_record: CorpusSourceRecord,
) -> list[RegulatoryChunk]:
    """Parse normalized IPEDS glossary entries ({term, definition, component?, variable_code?})."""
    chunks: list[RegulatoryChunk] = []
    fy_label = f"FY{source_record.fiscal_year}" if source_record.fiscal_year else source_record.version_label
    seq_by_slug: dict[str, int] = {}

    for entry in entries:
        term = (entry.get("term") or entry.get("Term") or entry.get("name") or "").strip()
        definition = (entry.get("definition") or entry.get("Definition") or entry.get("description") or "").strip()
        if not term or not definition:
            continue

        component = (entry.get("component") or entry.get("survey") or "IPEDS Glossary").strip()
        var_code = (entry.get("variable_code") or entry.get("var_name") or "").strip() or None
        gasb_flag = _infer_gasb_flag(term, definition)
        is_change = _is_methodology_note(definition)

        slug = _slugify(term)
        seq_by_slug[slug] = seq_by_slug.get(slug, 0) + 1
        chunk_id = f"{source_record.source_doc.value}::{slug}::{seq_by_slug[slug]:02d}"

        citation_label = f'[IPEDS Glossary, "{term}", {fy_label}]'
        breadcrumb = f"IPEDS Glossary ({fy_label}) > {component} > {term}"
        body = f"{term}: {definition}"

        hierarchy = HierarchyPath(
            form_or_survey=component,
            principle_or_topic=term,
            variable_code=var_code,
        )
        metadata = RegulatoryChunkMetadata(
            chunk_id=chunk_id,
            module=CorpusModule.HIGHER_ED,
            source_doc=SourceDocumentId.IPEDS_GLOSSARY,
            source_title=source_record.title,
            issuing_agency=source_record.issuing_agency,
            source_url=source_record.official_url,
            source_sha256=source_record.sha256,
            version_label=source_record.version_label,
            effective_date=source_record.effective_date,
            fiscal_year=source_record.fiscal_year,
            gasb_applicable=gasb_flag,
            hierarchy=hierarchy,
            breadcrumb=breadcrumb,
            citation_label=citation_label,
            cross_references=(),
            is_methodology_change=is_change,
            token_estimate=estimate_tokens(body),
        )
        chunks.append(RegulatoryChunk(text=body, metadata=metadata))

    return chunks


def _extract_glossary_entries_from_html(html_text: str) -> list[dict[str, str]]:
    """Best-effort extraction of term/definition pairs from the IPEDS glossary HTML page."""
    tree = lxml_html.fromstring(html_text)
    entries: list[dict[str, str]] = []

    for dt_el in _xpath_elements(tree, "//dt"):
        term = _clean_text(dt_el)
        dd_siblings = _xpath_elements(dt_el, "following-sibling::dd[1]")
        if dd_siblings:
            definition = _clean_text(dd_siblings[0])
            if term and definition:
                entries.append({"term": term, "definition": definition})

    if entries:
        return entries

    for row in _xpath_elements(tree, "//tr"):
        cells = [_clean_text(c) for c in _xpath_elements(row, "./td")]
        if len(cells) >= 2 and cells[0] and cells[1]:
            entries.append({"term": cells[0], "definition": cells[1]})

    return entries


def _discover_gasb_instructions_url(html_text: str) -> str | None:
    """Discover the latest Public GASB Finance instructions URL from NCES survey materials HTML."""
    tree = lxml_html.fromstring(html_text)
    for anchor in _xpath_elements(tree, "//a[@href]"):
        href = str(anchor.get("href") or "")
        label = _clean_text(anchor).lower()
        href_lower = href.lower()
        if "gasb" in label and ("instruction" in label or "finance" in label or href_lower.endswith(".pdf")):
            if href.startswith("http"):
                return href
            return f"https://surveys.nces.ed.gov{href if href.startswith('/') else '/' + href}"
    return None


def _read_xlsx_sheet_rows(xlsx_bytes: bytes, preferred_sheets: tuple[str, ...]) -> list[list[str]]:
    """Read rows from a named sheet inside an XLSX workbook using stdlib zipfile + lxml."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as archive:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            sst_root = etree.fromstring(archive.read("xl/sharedStrings.xml"))
            si_nodes = sst_root.xpath("//s:si", namespaces=ns)
            if isinstance(si_nodes, list):
                for si in si_nodes:
                    if isinstance(si, etree._Element):
                        parts = si.xpath(".//s:t/text()", namespaces=ns)
                        if isinstance(parts, list):
                            shared_strings.append("".join(str(p) for p in parts))

        wb_root = etree.fromstring(archive.read("xl/workbook.xml"))
        rels_root = etree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_map: dict[str, str] = {}
        for rel in rels_root:
            rid = rel.get("Id")
            target = rel.get("Target")
            if rid and target:
                rel_map[rid] = target.lstrip("/") if target.startswith("/") else f"xl/{target}"

        target_path: str | None = None
        sheets = wb_root.xpath("//s:sheet", namespaces=ns)
        if isinstance(sheets, list):
            by_name: dict[str, str] = {}
            for sh in sheets:
                if isinstance(sh, etree._Element):
                    name = (sh.get("name") or "").strip().lower()
                    rid = sh.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id") or ""
                    if name and rid in rel_map:
                        by_name[name] = rel_map[rid]
            for pref in preferred_sheets:
                if pref.lower() in by_name:
                    target_path = by_name[pref.lower()]
                    break

        if not target_path or target_path not in archive.namelist():
            return []

        sheet_root = etree.fromstring(archive.read(target_path))
        rows: list[list[str]] = []
        sheet_rows = sheet_root.xpath("//s:sheetData/s:row", namespaces=ns)
        if not isinstance(sheet_rows, list):
            return []

        for row_el in sheet_rows:
            if not isinstance(row_el, etree._Element):
                continue
            cells: list[str] = []
            cell_nodes = row_el.xpath("s:c", namespaces=ns)
            if not isinstance(cell_nodes, list):
                continue
            for cell_el in cell_nodes:
                if not isinstance(cell_el, etree._Element):
                    continue
                cell_type = cell_el.get("t") or ""
                v_nodes = cell_el.xpath("s:v/text()", namespaces=ns)
                if cell_type == "s" and isinstance(v_nodes, list) and v_nodes:
                    idx = int(str(v_nodes[0]))
                    val = shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
                elif cell_type == "inlineStr":
                    t_nodes = cell_el.xpath(".//s:t/text()", namespaces=ns)
                    val = "".join(str(t) for t in t_nodes) if isinstance(t_nodes, list) else ""
                elif isinstance(v_nodes, list) and v_nodes:
                    val = str(v_nodes[0])
                else:
                    val = ""
                cells.append(" ".join(val.split()))
            if any(cells):
                rows.append(cells)
        return rows


def parse_ipeds_dict_zip(
    zip_path: Path,
    source_record: CorpusSourceRecord,
    *,
    survey_slug: str,
    form_label: str,
    component_label: str,
    citation_prefix: str,
    breadcrumb_root: str,
    gasb_applicable: bool | None,
) -> list[RegulatoryChunk]:
    """Parse an official NCES IPEDS XLSX-in-ZIP data dictionary into RegulatoryChunk objects."""
    with zipfile.ZipFile(zip_path) as zf:
        xlsx_names = [n for n in zf.namelist() if n.lower().endswith(".xlsx")]
        if not xlsx_names:
            return []
        xlsx_bytes = zf.read(xlsx_names[0])

    desc_rows = _read_xlsx_sheet_rows(xlsx_bytes, ("Description",))
    varlist_rows = _read_xlsx_sheet_rows(xlsx_bytes, ("varlist",))

    var_titles: dict[str, str] = {}
    if varlist_rows:
        header = [h.lower() for h in varlist_rows[0]]
        name_idx = next((i for i, h in enumerate(header) if "varname" in h), -1)
        title_idx = next((i for i, h in enumerate(header) if "vartitle" in h), -1)
        if name_idx >= 0 and title_idx >= 0:
            for row in varlist_rows[1:]:
                if len(row) > max(name_idx, title_idx):
                    var_titles[row[name_idx].strip().upper()] = row[title_idx].strip()

    fy_label = f"FY{source_record.fiscal_year}" if source_record.fiscal_year else source_record.version_label
    fy_part = f"fy{source_record.fiscal_year}" if source_record.fiscal_year else "undated"
    chunks: list[RegulatoryChunk] = []

    if desc_rows:
        header = [h.lower() for h in desc_rows[0]]
        name_idx = next((i for i, h in enumerate(header) if "varname" in h), 0)
        desc_idx = next((i for i, h in enumerate(header) if "description" in h or "long" in h), -1)
        if desc_idx < 0:
            desc_idx = 1 if len(header) > 1 else 0
        for row in desc_rows[1:]:
            if len(row) <= max(name_idx, desc_idx):
                continue
            var_name = row[name_idx].strip().upper()
            description = row[desc_idx].strip()
            if not var_name or not description:
                continue
            if var_name == "UNITID":
                continue
            title = var_titles.get(var_name, var_name)
            body = f"{var_name} — {title}\n\n{description}" if title and title != var_name else f"{var_name}\n\n{description}"
            citation_label = f"[{citation_prefix}, {fy_label}, {var_name}]"
            breadcrumb = f"{breadcrumb_root} ({fy_label}) > {component_label} > {var_name}"
            chunk_id = f"{source_record.source_doc.value}::{survey_slug}::{fy_part}::{var_name.lower()}"
            hierarchy = HierarchyPath(
                form_or_survey=f"{form_label} ({fy_label})",
                chapter_or_component=component_label,
                section=var_name,
                variable_code=var_name,
            )
            metadata = RegulatoryChunkMetadata(
                chunk_id=chunk_id,
                module=CorpusModule.HIGHER_ED,
                source_doc=source_record.source_doc,
                source_title=source_record.title,
                issuing_agency=source_record.issuing_agency,
                source_url=source_record.official_url,
                source_sha256=source_record.sha256,
                version_label=source_record.version_label,
                effective_date=source_record.effective_date,
                fiscal_year=source_record.fiscal_year,
                gasb_applicable=gasb_applicable,
                hierarchy=hierarchy,
                breadcrumb=breadcrumb,
                citation_label=citation_label,
                cross_references=(),
                is_methodology_change=_is_methodology_note(description),
                token_estimate=estimate_tokens(body),
            )
            chunks.append(RegulatoryChunk(text=body, metadata=metadata))

    return chunks


def parse_ipeds_f1a_dict_zip(
    zip_path: Path,
    source_record: CorpusSourceRecord,
) -> list[RegulatoryChunk]:
    """Parse an official NCES IPEDS F1A (Public GASB) data dictionary ZIP into chunks."""
    return parse_ipeds_dict_zip(
        zip_path,
        source_record,
        survey_slug="f1a",
        form_label="Finance (F1A - Public GASB)",
        component_label="Public GASB (F1A)",
        citation_prefix="IPEDS Finance Dictionary, GASB F1A",
        breadcrumb_root="IPEDS Finance",
        gasb_applicable=True,
    )


def parse_ipeds_sfa_dict_zip(
    zip_path: Path,
    source_record: CorpusSourceRecord,
) -> list[RegulatoryChunk]:
    """Parse an official NCES IPEDS Student Financial Aid (SFA) data dictionary ZIP into chunks."""
    return parse_ipeds_dict_zip(
        zip_path,
        source_record,
        survey_slug="sfa",
        form_label="Student Financial Aid (SFA)",
        component_label="SFA Data Dictionary",
        citation_prefix="IPEDS SFA Dictionary",
        breadcrumb_root="IPEDS SFA",
        gasb_applicable=None,
    )


def parse_ipeds_effy_dict_zip(
    zip_path: Path,
    source_record: CorpusSourceRecord,
) -> list[RegulatoryChunk]:
    """Parse an official NCES IPEDS 12-Month Enrollment (EFFY) data dictionary ZIP into chunks."""
    return parse_ipeds_dict_zip(
        zip_path,
        source_record,
        survey_slug="effy",
        form_label="12-Month Enrollment (EFFY)",
        component_label="EFFY Data Dictionary",
        citation_prefix="IPEDS EFFY Dictionary",
        breadcrumb_root="IPEDS EFFY",
        gasb_applicable=None,
    )


def _fetch_ipeds_dict_single(
    raw_dir: Path,
    *,
    candidates: Sequence[tuple[int, str]],
    source_doc: SourceDocumentId,
    filename_template: str,
    title_template: str,
    version_template: str,
    notes: str,
    fiscal_year: int | None = None,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=60.0)
    chosen_url = ""
    chosen_fy = fiscal_year or candidates[0][0]
    content = b""
    try:
        for fy, candidate_url in candidates:
            if fiscal_year is not None and fy != fiscal_year:
                continue
            resp = http.get(candidate_url, headers=DEFAULT_HEADERS, timeout=60.0)
            if resp.status_code == 200 and resp.content[:2] == b"PK":
                chosen_url = candidate_url
                chosen_fy = fy
                content = resp.content
                break
        if not content:
            raise RuntimeError(
                f"Could not locate an accessible NCES IPEDS dictionary ZIP for {source_doc.value}."
            )
    finally:
        if owns_client:
            http.close()

    local_name = filename_template.format(fy=chosen_fy)
    output_path = raw_dir / local_name
    output_path.write_bytes(content)

    record = CorpusSourceRecord(
        source_doc=source_doc,
        module=CorpusModule.HIGHER_ED,
        title=title_template.format(fy=chosen_fy),
        issuing_agency="National Center for Education Statistics (NCES)",
        official_url=HttpUrl(chosen_url),
        version_label=version_template.format(fy=chosen_fy),
        effective_date=None,
        fiscal_year=chosen_fy,
        retrieved_at=datetime.now(UTC).date(),
        local_filename=local_name,
        sha256=compute_sha256(output_path),
        byte_size=output_path.stat().st_size,
        notes=notes,
    )
    return output_path, record


def fetch_ipeds_finance_gasb(
    raw_dir: Path,
    fiscal_year: int | None = None,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download the latest official NCES IPEDS F1A (Public Institutions — GASB) data dictionary ZIP."""
    return _fetch_ipeds_dict_single(
        raw_dir,
        candidates=IPEDS_F1A_DICT_CANDIDATES,
        source_doc=SourceDocumentId.IPEDS_FINANCE_GASB,
        filename_template="ipeds_finance_gasb_f1a_fy{fy}_dict.zip",
        title_template="NCES IPEDS Finance Data Dictionary — F1A Public Institutions Using GASB (FY{fy})",
        version_template="FY{fy}-F1A",
        notes=(
            "Official NCES IPEDS F1A data dictionary workbook (XLSX in ZIP) containing variable codes "
            "and GASB reporting definitions for public degree-granting institutions."
        ),
        fiscal_year=fiscal_year,
        client=client,
    )


def fetch_ipeds_finance_gasb_multi_year(
    raw_dir: Path,
    fiscal_years: Sequence[int] = (2024, 2023, 2022, 2021),
    client: httpx.Client | None = None,
) -> list[tuple[Path, CorpusSourceRecord]]:
    """Download all available NCES IPEDS F1A (Public GASB) data dictionary ZIPs across fiscal years."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=60.0)
    results: list[tuple[Path, CorpusSourceRecord]] = []
    try:
        for fy, candidate_url in IPEDS_F1A_DICT_CANDIDATES:
            if fy not in fiscal_years:
                continue
            try:
                resp = http.get(candidate_url, headers=DEFAULT_HEADERS, timeout=60.0)
            except httpx.HTTPError:
                continue
            if resp.status_code != 200 or resp.content[:2] != b"PK":
                continue
            local_name = f"ipeds_finance_gasb_f1a_fy{fy}_dict.zip"
            output_path = raw_dir / local_name
            output_path.write_bytes(resp.content)
            record = CorpusSourceRecord(
                source_doc=SourceDocumentId.IPEDS_FINANCE_GASB,
                module=CorpusModule.HIGHER_ED,
                title=f"NCES IPEDS Finance Data Dictionary — F1A Public Institutions Using GASB (FY{fy})",
                issuing_agency="National Center for Education Statistics (NCES)",
                official_url=HttpUrl(candidate_url),
                version_label=f"FY{fy}-F1A",
                effective_date=None,
                fiscal_year=fy,
                retrieved_at=datetime.now(UTC).date(),
                local_filename=local_name,
                sha256=compute_sha256(output_path),
                byte_size=output_path.stat().st_size,
                notes=(
                    "Official NCES IPEDS F1A data dictionary workbook (XLSX in ZIP) containing "
                    "variable codes and GASB reporting definitions for public degree-granting institutions."
                ),
            )
            results.append((output_path, record))
        if not results:
            raise RuntimeError(
                "Could not locate any accessible NCES IPEDS F1A (GASB) data dictionary ZIP."
            )
    finally:
        if owns_client:
            http.close()
    return results


def fetch_ipeds_sfa(
    raw_dir: Path,
    fiscal_year: int | None = None,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download the latest official NCES IPEDS Student Financial Aid (SFA) data dictionary ZIP."""
    return _fetch_ipeds_dict_single(
        raw_dir,
        candidates=IPEDS_SFA_DICT_CANDIDATES,
        source_doc=SourceDocumentId.IPEDS_SFA,
        filename_template="ipeds_sfa_fy{fy}_dict.zip",
        title_template="NCES IPEDS Student Financial Aid Data Dictionary — SFA (FY{fy})",
        version_template="FY{fy}-SFA",
        notes=(
            "Official NCES IPEDS SFA data dictionary workbook (XLSX in ZIP) covering Pell grants, "
            "loans, and institutional student financial aid definitions."
        ),
        fiscal_year=fiscal_year,
        client=client,
    )


def fetch_ipeds_effy(
    raw_dir: Path,
    fiscal_year: int | None = None,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download the latest official NCES IPEDS 12-Month Enrollment (EFFY) data dictionary ZIP."""
    return _fetch_ipeds_dict_single(
        raw_dir,
        candidates=IPEDS_EFFY_DICT_CANDIDATES,
        source_doc=SourceDocumentId.IPEDS_EFFY,
        filename_template="ipeds_effy_fy{fy}_dict.zip",
        title_template="NCES IPEDS 12-Month Enrollment Data Dictionary — EFFY (FY{fy})",
        version_template="FY{fy}-EFFY",
        notes=(
            "Official NCES IPEDS EFFY data dictionary workbook (XLSX in ZIP) covering 12-month "
            "unduplicated headcount and enrollment definitions for per-student fiscal metrics."
        ),
        fiscal_year=fiscal_year,
        client=client,
    )


def fetch_ipeds_glossary(
    raw_dir: Path,
    fiscal_year: int | None = None,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download the official NCES IPEDS Glossary (JSON/CSV export if available, else HTML)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=60.0)
    chosen_url = IPEDS_GLOSSARY_PAGE_URL
    entries: list[dict[str, str]] = []
    raw_bytes = b""
    ext = ".html"

    try:
        for candidate in IPEDS_GLOSSARY_API_CANDIDATES:
            try:
                resp = http.get(candidate, headers=DEFAULT_HEADERS, timeout=45.0)
                if resp.status_code == 200 and resp.content.strip():
                    content_type = resp.headers.get("content-type", "").lower()
                    if "json" in content_type or resp.text.lstrip().startswith(("[", "{")):
                        parsed = json.loads(resp.text)
                        if isinstance(parsed, list):
                            entries = [item for item in parsed if isinstance(item, dict)]
                        elif isinstance(parsed, dict):
                            for key in ("items", "glossary", "data", "results"):
                                val = parsed.get(key)
                                if isinstance(val, list):
                                    entries = [item for item in val if isinstance(item, dict)]
                                    break
                        if entries:
                            chosen_url = candidate
                            raw_bytes = json.dumps(entries, indent=2).encode("utf-8")
                            ext = ".json"
                            break
                    elif "csv" in content_type:
                        reader = csv.DictReader(io.StringIO(resp.text))
                        entries = [dict(row) for row in reader]
                        if entries:
                            chosen_url = candidate
                            raw_bytes = json.dumps(entries, indent=2).encode("utf-8")
                            ext = ".json"
                            break
            except (httpx.HTTPError, ValueError):
                continue

        if not raw_bytes:
            page_resp = http.get(IPEDS_GLOSSARY_PAGE_URL, headers=DEFAULT_HEADERS, timeout=60.0)
            page_resp.raise_for_status()
            extracted = _extract_glossary_entries_from_html(page_resp.text)
            if extracted:
                raw_bytes = json.dumps(extracted, indent=2).encode("utf-8")
                ext = ".json"
            else:
                raw_bytes = page_resp.content
                ext = ".html"
    finally:
        if owns_client:
            http.close()

    fy = fiscal_year or datetime.now(UTC).year
    local_name = f"ipeds_glossary_fy{fy}{ext}"
    output_path = raw_dir / local_name
    output_path.write_bytes(raw_bytes)

    record = CorpusSourceRecord(
        source_doc=SourceDocumentId.IPEDS_GLOSSARY,
        module=CorpusModule.HIGHER_ED,
        title=f"NCES IPEDS Official Glossary (FY{fy})",
        issuing_agency="National Center for Education Statistics (NCES)",
        official_url=HttpUrl(chosen_url),
        version_label=f"FY{fy}",
        effective_date=None,
        fiscal_year=fy,
        retrieved_at=datetime.now(UTC).date(),
        local_filename=local_name,
        sha256=compute_sha256(output_path),
        byte_size=output_path.stat().st_size,
        notes="Official NCES IPEDS definitions tagged with GASB/FASB applicability where determinable.",
    )
    return output_path, record


def load_ipeds_glossary_file(path: Path, source_record: CorpusSourceRecord) -> list[RegulatoryChunk]:
    """Load and parse a downloaded IPEDS glossary file (.json, .csv, or .html)."""
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".json":
        payload = json.loads(text)
        entries = payload if isinstance(payload, list) else payload.get("items", [])
        return parse_ipeds_glossary_entries(entries, source_record)
    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        return parse_ipeds_glossary_entries([dict(row) for row in reader], source_record)
    return parse_ipeds_glossary_entries(_extract_glossary_entries_from_html(text), source_record)
