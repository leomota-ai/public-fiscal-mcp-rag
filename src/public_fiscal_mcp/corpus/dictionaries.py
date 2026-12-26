"""Collectors and parsers for v0.4 structured federal data dictionaries.

Covers:
- U.S. Department of Education College Scorecard Data Dictionary (XLSX)
- Federal Audit Clearinghouse (FAC) Current SF-SAC Data Dictionary (HTML)
- USAspending.gov DAIMS / GSDM Data Dictionary (JSON API)
"""

from __future__ import annotations

import json
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import httpx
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
    "User-Agent": "public-fiscal-mcp-rag/0.4.0",
}

COLLEGE_SCORECARD_DICT_URL = (
    "https://collegescorecard.ed.gov/assets/CollegeScorecardDataDictionary.xlsx"
)
FAC_CURRENT_DICT_URL = "https://www.fac.gov/data/download/current-dictionary/"
USASPENDING_DAIMS_DICT_URL = "https://api.usaspending.gov/api/v2/references/data_dictionary/"

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_CELL_COL_RE = re.compile(r"^([A-Za-z]+)")
_SS_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL_NS = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
_DOC_REL_ATTR = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def _slugify(value: str, max_len: int = 60) -> str:
    slug = _SLUG_RE.sub("_", value.lower()).strip("_")
    return slug[:max_len] or "item"


def _col_ref_to_index(cell_ref: str) -> int:
    """Convert an Excel cell reference prefix (e.g. 'C12') to a 0-based column index."""
    match = _CELL_COL_RE.match(cell_ref.strip())
    if not match:
        return 0
    letters = match.group(1).upper()
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(idx - 1, 0)


def _download_bytes(url: str, client: httpx.Client | None = None, timeout: float = 120.0) -> bytes:
    owns_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=timeout)
    try:
        response = http.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
        response.raise_for_status()
        return response.content
    finally:
        if owns_client:
            http.close()


def _make_unique_chunk_id(base_id: str, seen: dict[str, int]) -> str:
    count = seen.get(base_id, 0) + 1
    seen[base_id] = count
    if count == 1:
        return base_id
    return f"{base_id}::{count:02d}"


def _read_xlsx_sheet_sparse(xlsx_path: Path, preferred_sheets: tuple[str, ...]) -> tuple[str, list[list[str]]]:
    """Read an XLSX sheet into dense rows, honoring sparse cell references (e.g. r='C12')."""
    with zipfile.ZipFile(xlsx_path) as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = etree.fromstring(zf.read("xl/sharedStrings.xml"))
            si_nodes = ss_root.xpath("s:si", namespaces=_SS_NS)
            if isinstance(si_nodes, list):
                for si in si_nodes:
                    if not isinstance(si, etree._Element):
                        continue
                    t_nodes = si.xpath(".//s:t/text()", namespaces=_SS_NS)
                    text = "".join(str(t) for t in t_nodes) if isinstance(t_nodes, list) else ""
                    shared_strings.append(text)

        sheet_targets: list[tuple[str, str]] = []
        if "xl/workbook.xml" in names and "xl/_rels/workbook.xml.rels" in names:
            wb_root = etree.fromstring(zf.read("xl/workbook.xml"))
            rels_root = etree.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rel_map: dict[str, str] = {}
            rel_nodes = rels_root.xpath("r:Relationship", namespaces=_REL_NS)
            if isinstance(rel_nodes, list):
                for rel in rel_nodes:
                    if not isinstance(rel, etree._Element):
                        continue
                    rid = rel.get("Id")
                    target = rel.get("Target")
                    if rid and target:
                        clean = target.lstrip("/")
                        rel_map[rid] = clean if clean.startswith("xl/") else f"xl/{clean}"
            sheet_nodes = wb_root.xpath("s:sheets/s:sheet", namespaces=_SS_NS)
            if isinstance(sheet_nodes, list):
                for sh in sheet_nodes:
                    if not isinstance(sh, etree._Element):
                        continue
                    s_name = sh.get("name") or ""
                    rid = sh.get(_DOC_REL_ATTR) or ""
                    target = rel_map.get(rid, "")
                    if target in names:
                        sheet_targets.append((s_name, target))

        chosen_name = ""
        chosen_target = ""
        pref_lower = {p.lower() for p in preferred_sheets}
        for s_name, target in sheet_targets:
            if s_name.lower() in pref_lower:
                chosen_name, chosen_target = s_name, target
                break

        if not chosen_target:
            for s_name, target in sheet_targets:
                if "variable" in s_name.lower() or "dictionary" in s_name.lower():
                    chosen_name, chosen_target = s_name, target
                    break

        if not chosen_target and sheet_targets:
            chosen_name, chosen_target = sheet_targets[0]

        if not chosen_target:
            fallback = sorted(n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
            if not fallback:
                return "", []
            chosen_name = "sheet1"
            chosen_target = fallback[0]

        sheet_root = etree.fromstring(zf.read(chosen_target))
        rows: list[list[str]] = []
        row_nodes = sheet_root.xpath(".//s:sheetData/s:row", namespaces=_SS_NS)
        if not isinstance(row_nodes, list):
            return chosen_name, rows

        for row_el in row_nodes:
            if not isinstance(row_el, etree._Element):
                continue
            cell_map: dict[int, str] = {}
            max_col = -1
            next_col = 0
            cell_nodes = row_el.xpath("s:c", namespaces=_SS_NS)
            if not isinstance(cell_nodes, list):
                continue
            for cell_el in cell_nodes:
                if not isinstance(cell_el, etree._Element):
                    continue
                ref = cell_el.get("r")
                col_idx = _col_ref_to_index(ref) if ref else next_col
                next_col = col_idx + 1
                max_col = max(max_col, col_idx)

                cell_type = cell_el.get("t") or ""
                v_nodes = cell_el.xpath("s:v/text()", namespaces=_SS_NS)
                if cell_type == "s" and isinstance(v_nodes, list) and v_nodes:
                    s_idx = int(str(v_nodes[0]))
                    val = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
                elif cell_type == "inlineStr":
                    t_nodes = cell_el.xpath(".//s:t/text()", namespaces=_SS_NS)
                    val = "".join(str(t) for t in t_nodes) if isinstance(t_nodes, list) else ""
                elif isinstance(v_nodes, list) and v_nodes:
                    val = str(v_nodes[0])
                else:
                    val = ""
                cell_map[col_idx] = " ".join(val.split())
            if max_col >= 0 and any(cell_map.values()):
                dense = [cell_map.get(i, "") for i in range(max_col + 1)]
                rows.append(dense)
        return chosen_name, rows


def _get_cell(row: list[str], idx: int) -> str:
    if idx < 0 or idx >= len(row):
        return ""
    return row[idx].strip()


def fetch_college_scorecard_dictionary(
    raw_dir: Path,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download the official College Scorecard Data Dictionary XLSX."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    filename = "college_scorecard_data_dictionary.xlsx"
    output_path = raw_dir / filename
    output_path.write_bytes(_download_bytes(COLLEGE_SCORECARD_DICT_URL, client=client))
    record = CorpusSourceRecord(
        source_doc=SourceDocumentId.COLLEGE_SCORECARD_TECH,
        module=CorpusModule.HIGHER_ED,
        title="U.S. Department of Education College Scorecard Data Dictionary (XLSX)",
        issuing_agency="U.S. Department of Education",
        official_url=HttpUrl(COLLEGE_SCORECARD_DICT_URL),
        version_label="Scorecard-Dict-XLSX",
        effective_date=None,
        fiscal_year=2025,
        retrieved_at=datetime.now(UTC).date(),
        local_filename=filename,
        sha256=compute_sha256(output_path),
        byte_size=output_path.stat().st_size,
        notes="Official College Scorecard institution-level data dictionary workbook.",
    )
    return output_path, record


def parse_college_scorecard_xlsx(
    xlsx_path: Path,
    source_record: CorpusSourceRecord,
    *,
    max_value_labels: int = 20,
) -> list[RegulatoryChunk]:
    """Parse College Scorecard XLSX dictionary into one chunk per variable name."""
    _sheet_name, rows = _read_xlsx_sheet_sparse(xlsx_path, ("Institution_Data_Dictionary",))
    if not rows:
        return []

    header = [h.strip().lower() for h in rows[0]]

    def _find_col(*needles: str) -> int:
        for idx, h in enumerate(header):
            if any(n in h for n in needles):
                return idx
        return -1

    var_idx = _find_col("variable name", "varname")
    if var_idx < 0:
        return []
    desc_idx = _find_col("name of data element", "description")
    dev_cat_idx = _find_col("dev-category", "category")
    friendly_idx = _find_col("developer-friendly name", "friendly")
    type_idx = _find_col("api data type", "data type")
    source_idx = _find_col("source")
    val_idx = _find_col("value")
    label_idx = _find_col("label")
    notes_idx = _find_col("notes")

    entries: list[dict[str, object]] = []
    current: dict[str, object] | None = None

    for row in rows[1:]:
        var_name = _get_cell(row, var_idx)
        val = _get_cell(row, val_idx)
        label = _get_cell(row, label_idx)
        if var_name:
            if current is not None:
                entries.append(current)
            val_labels: list[str] = []
            if val or label:
                val_labels.append(f"{val}: {label}" if val and label else val or label)
            current = {
                "var_name": var_name,
                "desc": _get_cell(row, desc_idx),
                "dev_cat": _get_cell(row, dev_cat_idx),
                "friendly": _get_cell(row, friendly_idx),
                "data_type": _get_cell(row, type_idx),
                "source": _get_cell(row, source_idx),
                "notes": _get_cell(row, notes_idx),
                "val_labels": val_labels,
            }
        elif current is not None and (val or label):
            existing_labels = current["val_labels"]
            if isinstance(existing_labels, list) and len(existing_labels) < max_value_labels:
                existing_labels.append(f"{val}: {label}" if val and label else val or label)

    if current is not None:
        entries.append(current)

    chunks: list[RegulatoryChunk] = []
    seen_ids: dict[str, int] = {}
    for entry in entries:
        var_name = str(entry["var_name"]).strip()
        desc = str(entry["desc"]).strip()
        dev_cat = str(entry["dev_cat"]).strip() or None
        friendly = str(entry["friendly"]).strip()
        data_type = str(entry["data_type"]).strip()
        data_source = str(entry["source"]).strip()
        notes = str(entry["notes"]).strip()
        val_labels_obj = entry["val_labels"]
        val_labels = val_labels_obj if isinstance(val_labels_obj, list) else []

        lines = [f"{var_name}"]
        if friendly:
            lines[0] = f"{var_name} ({friendly})"
        if desc:
            lines.append(desc)
        meta_bits: list[str] = []
        if dev_cat:
            meta_bits.append(f"Category: {dev_cat}")
        if data_type:
            meta_bits.append(f"Type: {data_type}")
        if data_source:
            meta_bits.append(f"Source: {data_source}")
        if meta_bits:
            lines.append(" | ".join(meta_bits))
        if val_labels:
            lines.append("Values: " + "; ".join(str(v) for v in val_labels))
        if notes:
            lines.append(f"Notes: {notes}")
        body = "\n".join(lines).strip()
        if not body:
            continue

        var_slug = _slugify(var_name)
        base_id = f"{source_record.source_doc.value}::dict::{var_slug}"
        chunk_id = _make_unique_chunk_id(base_id, seen_ids)
        citation_label = f"[College Scorecard Dict, {var_name}]"
        breadcrumb_parts = ["College Scorecard Dict", dev_cat or "Institution", var_name]
        breadcrumb = " > ".join(breadcrumb_parts)

        hierarchy = HierarchyPath(
            form_or_survey="College Scorecard Institution Data Dictionary",
            chapter_or_component=dev_cat,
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
            gasb_applicable=None,
            hierarchy=hierarchy,
            breadcrumb=breadcrumb,
            citation_label=citation_label,
            cross_references=(),
            is_methodology_change=False,
            token_estimate=estimate_tokens(body),
        )
        chunks.append(RegulatoryChunk(text=body, metadata=metadata))
    return chunks


def fetch_fac_data_dictionary(
    raw_dir: Path,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download the official FAC Current Single Audit Data Dictionary HTML page."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    filename = "fac_current_data_dictionary.html"
    output_path = raw_dir / filename
    output_path.write_bytes(_download_bytes(FAC_CURRENT_DICT_URL, client=client))
    record = CorpusSourceRecord(
        source_doc=SourceDocumentId.FAC_DATA_DICTIONARY,
        module=CorpusModule.COMPLIANCE,
        title="Federal Audit Clearinghouse (FAC) Current SF-SAC Data Dictionary",
        issuing_agency="U.S. General Services Administration (GSA / FAC)",
        official_url=HttpUrl(FAC_CURRENT_DICT_URL),
        version_label="FAC-Current-SF-SAC",
        effective_date=None,
        fiscal_year=2025,
        retrieved_at=datetime.now(UTC).date(),
        local_filename=filename,
        sha256=compute_sha256(output_path),
        byte_size=output_path.stat().st_size,
        notes="Official Federal Audit Clearinghouse current data dictionary for Single Audit tables.",
    )
    return output_path, record


def _element_text(el: etree._Element) -> str:
    return " ".join("".join(str(t) for t in el.itertext()).split())


def parse_fac_dictionary_html(
    html_text: str,
    source_record: CorpusSourceRecord,
) -> list[RegulatoryChunk]:
    """Parse FAC current data dictionary HTML tables into per-field chunks."""
    doc = lxml_html.fromstring(html_text)
    headings = doc.xpath("//h2 | //h3")
    if not isinstance(headings, list):
        return []

    chunks: list[RegulatoryChunk] = []
    seen_ids: dict[str, int] = {}

    for heading_el in headings:
        if not isinstance(heading_el, etree._Element):
            continue
        heading_text = _element_text(heading_el)
        if "dictionary" not in heading_text.lower():
            continue
        table_slug = _slugify(re.sub(r"\s+dictionary\s*$", "", heading_text, flags=re.IGNORECASE))

        table_el: etree._Element | None = None
        sibling = heading_el.getnext()
        while sibling is not None:
            if isinstance(sibling, etree._Element):
                tag = str(sibling.tag).lower()
                if tag in {"h2", "h3"}:
                    break
                if tag == "table":
                    table_el = sibling
                    break
                nested = sibling.xpath(".//table")
                if isinstance(nested, list) and nested and isinstance(nested[0], etree._Element):
                    table_el = nested[0]
                    break
            sibling = sibling.getnext()

        if table_el is None:
            continue

        header_cells: list[str] = []
        thead_rows = table_el.xpath(".//thead/tr")
        if isinstance(thead_rows, list) and thead_rows and isinstance(thead_rows[0], etree._Element):
            th_nodes = thead_rows[0].xpath("./th | ./td")
            if isinstance(th_nodes, list):
                header_cells = [
                    _element_text(th) for th in th_nodes if isinstance(th, etree._Element)
                ]

        body_rows = table_el.xpath(".//tbody/tr")
        if not isinstance(body_rows, list) or not body_rows:
            all_rows = table_el.xpath(".//tr")
            body_rows = all_rows[1:] if isinstance(all_rows, list) and len(all_rows) > 1 else []

        for row_el in body_rows:
            if not isinstance(row_el, etree._Element):
                continue
            cell_nodes = row_el.xpath("./td | ./th")
            if not isinstance(cell_nodes, list) or not cell_nodes:
                continue
            values = [_element_text(c) for c in cell_nodes if isinstance(c, etree._Element)]
            if not values or not values[0]:
                continue
            field_name = values[0]

            lines = [f"{table_slug}.{field_name}"]
            for idx, val in enumerate(values[1:], start=1):
                if not val:
                    continue
                label = header_cells[idx] if idx < len(header_cells) and header_cells[idx] else f"Column {idx + 1}"
                lines.append(f"{label}: {val}")
            body = "\n".join(lines)

            base_id = f"{source_record.source_doc.value}::{table_slug}::{_slugify(field_name)}"
            chunk_id = _make_unique_chunk_id(base_id, seen_ids)
            citation_label = f"[FAC Data Dict, {table_slug}.{field_name}]"
            breadcrumb = f"FAC Data Dict > {table_slug} > {field_name}"

            hierarchy = HierarchyPath(
                form_or_survey=table_slug,
                chapter_or_component=table_slug,
                section=field_name,
                variable_code=field_name,
            )
            metadata = RegulatoryChunkMetadata(
                chunk_id=chunk_id,
                module=CorpusModule.COMPLIANCE,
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
                cross_references=(),
                is_methodology_change=False,
                token_estimate=estimate_tokens(body),
            )
            chunks.append(RegulatoryChunk(text=body, metadata=metadata))
    return chunks


def fetch_usaspending_data_dictionary(
    raw_dir: Path,
    client: httpx.Client | None = None,
) -> tuple[Path, CorpusSourceRecord]:
    """Download the official USAspending DAIMS / GSDM data dictionary JSON."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    filename = "usaspending_daims_data_dictionary.json"
    output_path = raw_dir / filename
    output_path.write_bytes(_download_bytes(USASPENDING_DAIMS_DICT_URL, client=client))
    record = CorpusSourceRecord(
        source_doc=SourceDocumentId.USASPENDING_DAIMS,
        module=CorpusModule.COMPLIANCE,
        title="USAspending.gov DAIMS / GSDM Federal Spending Data Dictionary",
        issuing_agency="U.S. Department of the Treasury (Bureau of the Fiscal Service)",
        official_url=HttpUrl(USASPENDING_DAIMS_DICT_URL),
        version_label="USAspending-DAIMS-v2",
        effective_date=None,
        fiscal_year=2025,
        retrieved_at=datetime.now(UTC).date(),
        local_filename=filename,
        sha256=compute_sha256(output_path),
        byte_size=output_path.stat().st_size,
        notes="Official USAspending.gov API v2 reference data dictionary (DAIMS / GSDM elements).",
    )
    return output_path, record


def parse_usaspending_dictionary_json(
    raw_json_text: str,
    source_record: CorpusSourceRecord,
) -> list[RegulatoryChunk]:
    """Parse USAspending API v2 data_dictionary JSON into one chunk per element."""
    payload = json.loads(raw_json_text)
    if not isinstance(payload, dict):
        return []
    document = payload.get("document")
    if not isinstance(document, dict):
        return []

    raw_headers = document.get("headers")
    raw_rows = document.get("rows")
    if not isinstance(raw_headers, list) or not isinstance(raw_rows, list):
        return []

    headers: list[tuple[str, str]] = []
    for h in raw_headers:
        if isinstance(h, dict):
            raw_key = str(h.get("raw") or "")
            display = str(h.get("display") or raw_key).strip()
            headers.append((raw_key, display))

    chunks: list[RegulatoryChunk] = []
    seen_ids: dict[str, int] = {}

    for row in raw_rows:
        if not isinstance(row, list):
            continue
        fields: dict[str, str] = {}
        ordered_pairs: list[tuple[str, str]] = []
        for idx, (_raw_key, display) in enumerate(headers):
            if idx >= len(row):
                continue
            val = row[idx]
            val_str = " ".join(str(val).split()) if val is not None else ""
            if val_str:
                fields[display.lower()] = val_str
                ordered_pairs.append((display, val_str))

        element = fields.get("element", "")
        if not element:
            continue
        grouping = fields.get("grouping") or None

        lines = [element]
        for display, val_str in ordered_pairs:
            if display.lower() == "element":
                continue
            lines.append(f"{display}: {val_str}")
        body = "\n".join(lines)

        base_id = f"{source_record.source_doc.value}::{_slugify(element)}"
        chunk_id = _make_unique_chunk_id(base_id, seen_ids)
        citation_label = f"[USAspending DAIMS, {element}]"
        breadcrumb_parts = ["USAspending DAIMS"]
        if grouping:
            breadcrumb_parts.append(grouping)
        breadcrumb_parts.append(element)
        breadcrumb = " > ".join(breadcrumb_parts)

        hierarchy = HierarchyPath(
            form_or_survey="USAspending DAIMS / GSDM",
            chapter_or_component=grouping,
            section=element,
            variable_code=element,
        )
        metadata = RegulatoryChunkMetadata(
            chunk_id=chunk_id,
            module=CorpusModule.COMPLIANCE,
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
            cross_references=(),
            is_methodology_change=False,
            token_estimate=estimate_tokens(body),
        )
        chunks.append(RegulatoryChunk(text=body, metadata=metadata))
    return chunks
