"""Reproducible Phase 1 corpus collection, hierarchical parsing, and manifest pipeline."""

from public_fiscal_mcp.corpus.ecfr import (
    extract_cfr_cross_references,
    fetch_ecfr_part_200,
    parse_ecfr_xml,
    resolve_latest_title2_date,
)
from public_fiscal_mcp.corpus.gao import (
    fetch_gao_green_book,
    parse_gao_green_book_pages,
    parse_gao_green_book_pdf,
)
from public_fiscal_mcp.corpus.hf_dataset import (
    DatasetExportSummary,
    build_dataset_card,
    export_hf_dataset,
    push_hf_dataset,
    verify_hf_dataset_export,
)
from public_fiscal_mcp.corpus.ipeds import (
    IPEDSFinanceSection,
    fetch_ipeds_finance_gasb,
    fetch_ipeds_glossary,
    parse_ipeds_finance_html,
    parse_ipeds_finance_pdf,
    parse_ipeds_finance_sections,
    parse_ipeds_glossary_entries,
)
from public_fiscal_mcp.corpus.manifest import (
    compute_sha256,
    estimate_tokens,
    load_manifest,
    read_chunks_jsonl,
    write_chunks_jsonl,
    write_manifest,
)

__all__ = [
    "DatasetExportSummary",
    "IPEDSFinanceSection",
    "build_dataset_card",
    "compute_sha256",
    "estimate_tokens",
    "export_hf_dataset",
    "extract_cfr_cross_references",
    "fetch_ecfr_part_200",
    "fetch_gao_green_book",
    "fetch_ipeds_finance_gasb",
    "fetch_ipeds_glossary",
    "load_manifest",
    "parse_ecfr_xml",
    "parse_gao_green_book_pages",
    "parse_gao_green_book_pdf",
    "parse_ipeds_finance_html",
    "parse_ipeds_finance_pdf",
    "parse_ipeds_finance_sections",
    "parse_ipeds_glossary_entries",
    "push_hf_dataset",
    "read_chunks_jsonl",
    "resolve_latest_title2_date",
    "verify_hf_dataset_export",
    "write_chunks_jsonl",
    "write_manifest",
]
