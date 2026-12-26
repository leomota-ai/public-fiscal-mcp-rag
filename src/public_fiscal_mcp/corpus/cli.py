"""Command-line interface for Phase 1 corpus collection, parsing, and manifest verification."""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import HttpUrl

from public_fiscal_mcp.corpus.dictionaries import (
    fetch_college_scorecard_dictionary,
    fetch_fac_data_dictionary,
    fetch_usaspending_data_dictionary,
    parse_college_scorecard_xlsx,
    parse_fac_dictionary_html,
    parse_usaspending_dictionary_json,
)
from public_fiscal_mcp.corpus.ecfr import (
    ECFR_PART_SPECS,
    fetch_ecfr_part,
    fetch_ecfr_part_200,
    parse_ecfr_xml,
)
from public_fiscal_mcp.corpus.federal_docs import (
    FEDERAL_PDF_SPECS,
    build_local_pdf_record,
    fetch_federal_pdf,
    parse_structured_pdf,
)
from public_fiscal_mcp.corpus.gao import fetch_gao_green_book, parse_gao_green_book_pdf
from public_fiscal_mcp.corpus.hf_dataset import (
    export_hf_dataset,
    push_hf_dataset,
    verify_hf_dataset_export,
)
from public_fiscal_mcp.corpus.ipeds import (
    IPEDS_GLOSSARY_PAGE_URL,
    fetch_ipeds_effy,
    fetch_ipeds_finance_gasb_multi_year,
    fetch_ipeds_glossary,
    fetch_ipeds_sfa,
    load_ipeds_glossary_file,
    parse_ipeds_effy_dict_zip,
    parse_ipeds_f1a_dict_zip,
    parse_ipeds_finance_html,
    parse_ipeds_finance_pdf,
    parse_ipeds_sfa_dict_zip,
)
from public_fiscal_mcp.corpus.manifest import (
    compute_sha256,
    load_manifest,
    read_chunks_jsonl,
    write_chunks_jsonl,
    write_manifest,
)
from public_fiscal_mcp.corpus.profiles import PROFILE_NAMES, get_profile
from public_fiscal_mcp.corpus.static_bundle import (
    build_versioned_release,
    compute_cloudflare_capacity_report,
    export_static_bundle,
)
from public_fiscal_mcp.schemas import (
    CorpusManifest,
    CorpusModule,
    CorpusSourceRecord,
    RegulatoryChunk,
    SourceDocumentId,
)


def _parse_record_chunks(record: CorpusSourceRecord, raw_dir: Path) -> list[RegulatoryChunk]:
    raw_path = raw_dir / record.local_filename
    if record.source_doc in ECFR_PART_SPECS:
        return parse_ecfr_xml(raw_path, record)
    if record.source_doc == SourceDocumentId.GAO_GREEN_BOOK:
        return parse_gao_green_book_pdf(raw_path, record)
    if record.source_doc == SourceDocumentId.IPEDS_FINANCE_GASB:
        suffix = raw_path.suffix.lower()
        if suffix == ".zip":
            return parse_ipeds_f1a_dict_zip(raw_path, record)
        if suffix == ".pdf":
            return parse_ipeds_finance_pdf(raw_path, record)
        return parse_ipeds_finance_html(
            raw_path.read_text(encoding="utf-8", errors="replace"),
            record,
        )
    if record.source_doc == SourceDocumentId.IPEDS_SFA:
        return parse_ipeds_sfa_dict_zip(raw_path, record)
    if record.source_doc == SourceDocumentId.IPEDS_EFFY:
        return parse_ipeds_effy_dict_zip(raw_path, record)
    if record.source_doc == SourceDocumentId.IPEDS_GLOSSARY:
        return load_ipeds_glossary_file(raw_path, record)
    if record.source_doc in {
        SourceDocumentId.GAO_YELLOW_BOOK,
        SourceDocumentId.OMB_COMPLIANCE_SUPPLEMENT,
        SourceDocumentId.NSF_PAPPG,
        SourceDocumentId.NIH_GPS,
        SourceDocumentId.ED_FSA_HANDBOOK,
        SourceDocumentId.NIST_AI_RMF,
        SourceDocumentId.OMB_CIRCULAR_A11,
        SourceDocumentId.OMB_CIRCULAR_A123,
        SourceDocumentId.GAO_COST_GUIDE,
        SourceDocumentId.GAO_FRAUD_RISK_FRAMEWORK,
    }:
        return parse_structured_pdf(raw_path, record)
    if record.source_doc == SourceDocumentId.COLLEGE_SCORECARD_TECH:
        if raw_path.suffix.lower() == ".xlsx":
            return parse_college_scorecard_xlsx(raw_path, record)
        return parse_structured_pdf(raw_path, record)
    if record.source_doc == SourceDocumentId.FAC_DATA_DICTIONARY:
        return parse_fac_dictionary_html(
            raw_path.read_text(encoding="utf-8", errors="replace"),
            record,
        )
    if record.source_doc == SourceDocumentId.USASPENDING_DAIMS:
        return parse_usaspending_dictionary_json(
            raw_path.read_text(encoding="utf-8", errors="replace"),
            record,
        )
    raise ValueError(f"Unsupported source document: {record.source_doc.value}")


def _write_grouped_chunks(
    records: list[CorpusSourceRecord],
    raw_dir: Path,
    processed_dir: Path,
) -> list[CorpusSourceRecord]:
    """Parse every record and concatenate multi-year records sharing a source_doc."""
    grouped_records: dict[SourceDocumentId, list[CorpusSourceRecord]] = defaultdict(list)
    for rec in records:
        grouped_records[rec.source_doc].append(rec)

    updated: list[CorpusSourceRecord] = []
    for source_doc in sorted(grouped_records, key=lambda s: s.value):
        group = sorted(
            grouped_records[source_doc],
            key=lambda r: (r.fiscal_year or 0, r.local_filename),
        )
        all_chunks: list[RegulatoryChunk] = []
        for rec in group:
            chunks = _parse_record_chunks(rec, raw_dir)
            all_chunks.extend(chunks)
            updated.append(rec.model_copy(update={"chunk_count": len(chunks)}))
            print(f"[parsed] {rec.source_doc.value} ({rec.version_label}): {len(chunks)} chunks")

        out_path = processed_dir / f"{source_doc.value}.jsonl"
        total = write_chunks_jsonl(all_chunks, out_path)
        print(f"[wrote]  {source_doc.value}: {total} total chunks -> {out_path}")

    return updated


def _cmd_fetch(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    corpus_dir = data_dir / "corpus"
    raw_dir = corpus_dir / "raw"
    processed_dir = data_dir / "processed"
    selected: set[str] = set(args.sources)
    records: list[CorpusSourceRecord] = []

    if "ecfr" in selected:
        for spec in ECFR_PART_SPECS.values():
            print(f"[fetch] Fetching {spec.title_num} CFR Part {spec.part_num} ({spec.source_doc.value})...")
            _, ecfr_rec = fetch_ecfr_part(spec, raw_dir=raw_dir, version_date=args.ecfr_date)
            records.append(ecfr_rec)
    elif "ecfr-core" in selected:
        print("[fetch] Fetching 2 CFR Part 200 via eCFR Versioner API...")
        _, ecfr_rec = fetch_ecfr_part_200(raw_dir=raw_dir, version_date=args.ecfr_date)
        records.append(ecfr_rec)

    if "gao" in selected:
        edition: Literal["2025", "2014"] = args.gao_edition
        print(f"[fetch] Fetching GAO Green Book ({edition})...")
        _, gao_rec = fetch_gao_green_book(raw_dir=raw_dir, edition=edition)
        records.append(gao_rec)

    if "ipeds" in selected:
        print("[fetch] Fetching NCES IPEDS Finance (GASB F1A) data dictionaries (multi-year)...")
        f1a_years = (args.ipeds_fy,) if args.ipeds_fy else (2024, 2023, 2022, 2021)
        for _zip_path, fin_rec in fetch_ipeds_finance_gasb_multi_year(
            raw_dir=raw_dir,
            fiscal_years=f1a_years,
        ):
            records.append(fin_rec)

        print("[fetch] Fetching NCES IPEDS Student Financial Aid (SFA) data dictionary...")
        try:
            _, sfa_rec = fetch_ipeds_sfa(raw_dir=raw_dir, fiscal_year=args.ipeds_fy)
            records.append(sfa_rec)
        except Exception as exc:
            print(f"[skip] ipeds_sfa: {exc}")

        print("[fetch] Fetching NCES IPEDS 12-Month Enrollment (EFFY) data dictionary...")
        try:
            _, effy_rec = fetch_ipeds_effy(raw_dir=raw_dir, fiscal_year=args.ipeds_fy)
            records.append(effy_rec)
        except Exception as exc:
            print(f"[skip] ipeds_effy: {exc}")

        print("[fetch] Fetching NCES IPEDS Official Glossary...")
        if args.ipeds_glossary_file:
            src_file = Path(args.ipeds_glossary_file)
            if not src_file.exists():
                print(f"[error] IPEDS glossary file not found: {src_file}", file=sys.stderr)
                return 1
            fy = args.ipeds_fy or datetime.now(UTC).year
            raw_dir.mkdir(parents=True, exist_ok=True)
            local_name = f"ipeds_glossary_fy{fy}{src_file.suffix.lower()}"
            dest_path = raw_dir / local_name
            shutil.copy2(src_file, dest_path)
            glos_rec = CorpusSourceRecord(
                source_doc=SourceDocumentId.IPEDS_GLOSSARY,
                module=CorpusModule.HIGHER_ED,
                title=f"NCES IPEDS Official Glossary (FY{fy})",
                issuing_agency="National Center for Education Statistics (NCES)",
                official_url=HttpUrl(IPEDS_GLOSSARY_PAGE_URL),
                version_label=f"FY{fy}",
                effective_date=None,
                fiscal_year=fy,
                retrieved_at=datetime.now(UTC).date(),
                local_filename=local_name,
                sha256=compute_sha256(dest_path),
                byte_size=dest_path.stat().st_size,
                notes="Imported from official NCES IPEDS Glossary CSV/JSON export.",
            )
            records.append(glos_rec)
        else:
            try:
                glos_raw, glos_rec = fetch_ipeds_glossary(raw_dir=raw_dir, fiscal_year=args.ipeds_fy)
                parsed_chunks = _parse_record_chunks(glos_rec, raw_dir)
                if parsed_chunks:
                    records.append(glos_rec)
                else:
                    if glos_raw.exists():
                        glos_raw.unlink()
                    print(
                        "[skip] ipeds_glossary: remote portal is an Angular SPA (0 static entries); "
                        "pass --ipeds-glossary-file <csv_or_json> to include it."
                    )
            except Exception as exc:
                print(f"[skip] ipeds_glossary: {exc}")

    if "gao-yellow-book" in selected:
        yb_spec = FEDERAL_PDF_SPECS["gao_yellow_book_2024"]
        print(f"[fetch] Fetching {yb_spec.title}...")
        _, yb_rec = fetch_federal_pdf(yb_spec, raw_dir=raw_dir)
        records.append(yb_rec)

    if "omb-compliance" in selected:
        for spec_id in ("omb_cs_2026_part1", "omb_cs_2026_part3", "omb_cs_2026_part6"):
            omb_spec = FEDERAL_PDF_SPECS[spec_id]
            print(f"[fetch] Fetching {omb_spec.title}...")
            _, omb_rec = fetch_federal_pdf(omb_spec, raw_dir=raw_dir)
            records.append(omb_rec)

    if "nsf-pappg" in selected:
        nsf_spec = FEDERAL_PDF_SPECS["nsf_pappg_24_1"]
        print(f"[fetch] Fetching {nsf_spec.title}...")
        _, nsf_rec = fetch_federal_pdf(nsf_spec, raw_dir=raw_dir)
        records.append(nsf_rec)

    if "nist-ai" in selected:
        for spec_id in ("nist_ai_rmf_1_0", "nist_ai_600_1"):
            nist_spec = FEDERAL_PDF_SPECS[spec_id]
            print(f"[fetch] Fetching {nist_spec.title}...")
            _, nist_rec = fetch_federal_pdf(nist_spec, raw_dir=raw_dir)
            records.append(nist_rec)

    if "omb-a11" in selected:
        for spec_id in ("omb_a11_2025_s10", "omb_a11_2025_s20", "omb_a11_2025_s120", "omb_a11_2025_s200"):
            a11_spec = FEDERAL_PDF_SPECS[spec_id]
            print(f"[fetch] Fetching {a11_spec.title}...")
            _, a11_rec = fetch_federal_pdf(a11_spec, raw_dir=raw_dir)
            records.append(a11_rec)

    if "omb-a123" in selected:
        a123_spec = FEDERAL_PDF_SPECS["omb_a123_m16_17"]
        print(f"[fetch] Fetching {a123_spec.title}...")
        _, a123_rec = fetch_federal_pdf(a123_spec, raw_dir=raw_dir)
        records.append(a123_rec)

    if "gao-cost" in selected:
        cost_spec = FEDERAL_PDF_SPECS["gao_cost_guide_2020"]
        print(f"[fetch] Fetching {cost_spec.title}...")
        _, cost_rec = fetch_federal_pdf(cost_spec, raw_dir=raw_dir)
        records.append(cost_rec)

    if "gao-fraud" in selected:
        fraud_spec = FEDERAL_PDF_SPECS["gao_fraud_risk_2015"]
        print(f"[fetch] Fetching {fraud_spec.title}...")
        _, fraud_rec = fetch_federal_pdf(fraud_spec, raw_dir=raw_dir)
        records.append(fraud_rec)

    if "college-scorecard" in selected:
        sc_pdf_spec = FEDERAL_PDF_SPECS["college_scorecard_tech_pdf"]
        print(f"[fetch] Fetching {sc_pdf_spec.title}...")
        _, sc_pdf_rec = fetch_federal_pdf(sc_pdf_spec, raw_dir=raw_dir)
        records.append(sc_pdf_rec)
        print("[fetch] Fetching College Scorecard Data Dictionary (XLSX)...")
        _, sc_dict_rec = fetch_college_scorecard_dictionary(raw_dir=raw_dir)
        records.append(sc_dict_rec)

    if "fac-dict" in selected:
        print("[fetch] Fetching Federal Audit Clearinghouse (FAC) Current Data Dictionary...")
        _, fac_rec = fetch_fac_data_dictionary(raw_dir=raw_dir)
        records.append(fac_rec)

    if "usaspending-daims" in selected:
        print("[fetch] Fetching USAspending.gov DAIMS / GSDM Data Dictionary...")
        _, usa_rec = fetch_usaspending_data_dictionary(raw_dir=raw_dir)
        records.append(usa_rec)

    if args.nih_gps_file:
        src_file = Path(args.nih_gps_file)
        if not src_file.exists():
            print(f"[error] NIH GPS PDF not found: {src_file}", file=sys.stderr)
            return 1
        raw_dir.mkdir(parents=True, exist_ok=True)
        local_name = f"nih_gps_{src_file.stem}.pdf"
        dest_path = raw_dir / local_name
        shutil.copy2(src_file, dest_path)
        records.append(
            build_local_pdf_record(
                source_doc=SourceDocumentId.NIH_GPS,
                module=CorpusModule.COMPLIANCE,
                title="NIH Grants Policy Statement (NIHGPS)",
                issuing_agency="National Institutes of Health (NIH)",
                official_url="https://grants.nih.gov/grants/policy/nihgps.htm",
                version_label="NIHGPS-local",
                local_filename=local_name,
                local_path=dest_path,
                notes="Imported from locally downloaded official NIH Grants Policy Statement PDF.",
            )
        )

    if args.ed_fsa_file:
        src_file = Path(args.ed_fsa_file)
        if not src_file.exists():
            print(f"[error] ED FSA Handbook PDF not found: {src_file}", file=sys.stderr)
            return 1
        raw_dir.mkdir(parents=True, exist_ok=True)
        local_name = f"ed_fsa_handbook_{src_file.stem}.pdf"
        dest_path = raw_dir / local_name
        shutil.copy2(src_file, dest_path)
        records.append(
            build_local_pdf_record(
                source_doc=SourceDocumentId.ED_FSA_HANDBOOK,
                module=CorpusModule.HIGHER_ED,
                title="U.S. Department of Education Federal Student Aid (FSA) Handbook",
                issuing_agency="U.S. Department of Education (Federal Student Aid)",
                official_url="https://fsapartners.ed.gov/knowledge-center/library/handbook/2024-2025",
                version_label="FSA-Handbook-local",
                local_filename=local_name,
                local_path=dest_path,
                notes="Imported from locally downloaded official ED FSA Handbook PDF.",
            )
        )

    updated = _write_grouped_chunks(records, raw_dir, processed_dir)
    if args.merge and (corpus_dir / "manifest.json").exists():
        existing_manifest = load_manifest(corpus_dir / "manifest.json")
        replaced_docs = {rec.source_doc for rec in updated}
        kept = [rec for rec in existing_manifest.sources if rec.source_doc not in replaced_docs]
        all_sources = sorted(
            [*kept, *updated],
            key=lambda r: (r.source_doc.value, r.fiscal_year or 0, r.local_filename),
        )
    else:
        all_sources = updated
    manifest = CorpusManifest(generated_at=datetime.now(UTC), sources=all_sources)
    md_path, json_path = write_manifest(manifest, corpus_dir)
    print(f"[manifest] Wrote {md_path} and {json_path} ({len(all_sources)} records)")
    return 0


def _cmd_parse(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    corpus_dir = data_dir / "corpus"
    raw_dir = corpus_dir / "raw"
    processed_dir = data_dir / "processed"
    manifest_json = corpus_dir / "manifest.json"
    if not manifest_json.exists():
        print(f"[error] Missing manifest: {manifest_json}", file=sys.stderr)
        return 1

    manifest = load_manifest(manifest_json)
    updated = _write_grouped_chunks(manifest.sources, raw_dir, processed_dir)
    new_manifest = CorpusManifest(generated_at=datetime.now(UTC), sources=updated)
    md_path, json_path = write_manifest(new_manifest, corpus_dir)
    print(f"[manifest] Updated {md_path} and {json_path}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    corpus_dir = data_dir / "corpus"
    raw_dir = corpus_dir / "raw"
    processed_dir = data_dir / "processed"
    manifest_json = corpus_dir / "manifest.json"

    if not manifest_json.exists():
        print(f"[error] Missing manifest: {manifest_json}", file=sys.stderr)
        return 1

    manifest = load_manifest(manifest_json)
    errors: list[str] = []
    expected_by_doc: dict[str, int] = {}

    for rec in manifest.sources:
        doc_key = rec.source_doc.value
        expected_by_doc[doc_key] = expected_by_doc.get(doc_key, 0) + rec.chunk_count
        raw_path = raw_dir / rec.local_filename
        if not raw_path.exists():
            errors.append(f"Missing raw file for {doc_key} ({rec.version_label}): {raw_path}")
            continue
        actual_sha = compute_sha256(raw_path)
        if actual_sha != rec.sha256:
            errors.append(
                f"SHA-256 mismatch for {doc_key} ({rec.version_label}): "
                f"expected {rec.sha256}, got {actual_sha}"
            )

    for doc_key, expected_count in sorted(expected_by_doc.items()):
        jsonl_path = processed_dir / f"{doc_key}.jsonl"
        if not jsonl_path.exists():
            errors.append(f"Missing processed JSONL for {doc_key}: {jsonl_path}")
            continue
        chunks = read_chunks_jsonl(jsonl_path)
        if len(chunks) != expected_count:
            errors.append(
                f"Chunk count mismatch for {doc_key}: manifest={expected_count}, jsonl={len(chunks)}"
            )
            continue
        print(f"[ok] {doc_key}: sha256 verified, {len(chunks)} chunks valid")

    if errors:
        for err in errors:
            print(f"[error] {err}", file=sys.stderr)
        return 1

    print(
        f"[verify] All {len(manifest.sources)} source records "
        f"({len(expected_by_doc)} JSONL files) passed integrity verification."
    )
    return 0


def _cmd_export_static_bundle(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    template_dir = Path(args.template_dir) if args.template_dir else None
    profile = get_profile(args.profile) if args.profile else None
    try:
        summary = export_static_bundle(
            data_dir,
            output_dir,
            static_template_dir=template_dir,
            profile=profile,
            shard_by_source=bool(args.sharded),
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    print(
        f"[bundle] Exported {summary.total_chunks} chunks ({summary.source_record_count} records) "
        f"-> {summary.bundle_path} "
        f"({summary.bundle_uncompressed_bytes:,} bytes raw / {summary.bundle_gzip_bytes:,} bytes gzip-9)"
    )
    return 0


def _cmd_capacity_report(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    bundle_dir = Path(args.bundle_dir) if args.bundle_dir else None
    profile = get_profile(args.profile) if args.profile else None
    try:
        report = compute_cloudflare_capacity_report(
            data_dir,
            bundle_dir=bundle_dir,
            profile=profile,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    print(report.render_markdown())
    return 0


def _cmd_build_release(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    releases_dir = Path(args.releases_dir)
    template_dir = Path(args.template_dir) if args.template_dir else None
    try:
        summary = build_versioned_release(
            data_dir,
            args.profile,
            releases_dir,
            repo_id=args.repo_id,
            static_template_dir=template_dir,
            shard_by_source=True if args.sharded else None,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    print(f"[release] Built isolated version '{summary.version}' -> {summary.release_dir}")
    print(
        f"[release]   HF Dataset:  {summary.dataset_summary.output_dir} "
        f"({summary.dataset_summary.source_count} records, {summary.dataset_summary.total_chunks} chunks, SHA-256 verified)"
    )
    print(
        f"[release]   Static Site: {summary.static_bundle_summary.output_dir} "
        f"({summary.static_bundle_summary.bundle_uncompressed_bytes:,} bytes raw / "
        f"{summary.static_bundle_summary.bundle_gzip_bytes:,} bytes gzip-9)"
    )
    print(f"[release]   Capacity:    {summary.capacity_report_path}")
    print()
    print(summary.capacity_report.render_markdown())
    return 0


def _cmd_export_hf_dataset(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    repo_id: str | None = args.repo_id
    profile = get_profile(args.profile) if args.profile else None

    if args.push and not repo_id:
        print("[error] --push requires --repo-id <user>/<dataset-name>.", file=sys.stderr)
        return 1

    try:
        summary = export_hf_dataset(data_dir, output_dir, repo_id=repo_id, profile=profile)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    errors = verify_hf_dataset_export(output_dir)
    if errors:
        for err in errors:
            print(f"[error] {err}", file=sys.stderr)
        return 1

    print(
        f"[export] Packaged {summary.source_count} sources ({summary.total_chunks} chunks) "
        f"-> {summary.output_dir}"
    )
    print(f"[export] Dataset card: {summary.dataset_card_path}")
    print(f"[export] Checksums:    {summary.checksums_path}")

    if args.push and repo_id:
        url = push_hf_dataset(output_dir, repo_id, private=bool(args.private))
        print(f"[push] Uploaded Hugging Face Dataset -> {url}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse CLI parser for public-fiscal-corpus."""
    parser = argparse.ArgumentParser(
        prog="public-fiscal-corpus",
        description="Collect, parse, and verify U.S. federal public-domain fiscal sources (17 U.S.C. § 105).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch_p = sub.add_parser("fetch", help="Download official sources, parse chunks, and write MANIFEST.md.")
    fetch_p.add_argument(
        "--sources",
        nargs="+",
        choices=[
            "ecfr",
            "ecfr-core",
            "gao",
            "ipeds",
            "gao-yellow-book",
            "omb-compliance",
            "nsf-pappg",
            "nist-ai",
            "omb-a11",
            "omb-a123",
            "gao-cost",
            "gao-fraud",
            "college-scorecard",
            "fac-dict",
            "usaspending-daims",
        ],
        default=["ecfr", "gao", "ipeds"],
        help="Subset of sources to collect ('ecfr' fetches all v0.2 CFR parts; 'ecfr-core' fetches Part 200 only).",
    )
    fetch_p.add_argument(
        "--merge",
        action="store_true",
        help="Merge fetched source records into existing manifest.json instead of replacing it.",
    )
    fetch_p.add_argument(
        "--nih-gps-file",
        default=None,
        help="Optional path to a locally downloaded official NIH Grants Policy Statement PDF.",
    )
    fetch_p.add_argument(
        "--ed-fsa-file",
        default=None,
        help="Optional path to a locally downloaded official ED FSA Handbook PDF.",
    )
    fetch_p.add_argument("--data-dir", default="data", help="Base data directory (default: data).")
    fetch_p.add_argument("--ecfr-date", default=None, help="Optional YYYY-MM-DD snapshot date for 2 CFR Part 200.")
    fetch_p.add_argument(
        "--gao-edition",
        choices=["2025", "2014"],
        default="2025",
        help="GAO Green Book edition to fetch (default: 2025).",
    )
    fetch_p.add_argument(
        "--ipeds-fy",
        type=int,
        default=None,
        help="Fiscal/collection year label for IPEDS Finance & Glossary.",
    )
    fetch_p.add_argument(
        "--ipeds-glossary-file",
        default=None,
        help="Optional path to an official NCES IPEDS Glossary CSV or JSON export.",
    )
    fetch_p.set_defaults(func=_cmd_fetch)

    parse_p = sub.add_parser("parse", help="Re-parse already downloaded raw files using manifest.json.")
    parse_p.add_argument("--data-dir", default="data", help="Base data directory (default: data).")
    parse_p.set_defaults(func=_cmd_parse)

    verify_p = sub.add_parser("verify", help="Verify SHA-256 checksums and processed JSONL schemas.")
    verify_p.add_argument("--data-dir", default="data", help="Base data directory (default: data).")
    verify_p.set_defaults(func=_cmd_verify)

    export_p = sub.add_parser(
        "export-hf-dataset",
        help="Package processed JSONL chunks and manifest into a Hugging Face Dataset folder.",
    )
    export_p.add_argument("--data-dir", default="data", help="Base data directory (default: data).")
    export_p.add_argument(
        "--output-dir",
        default="dist/hf-dataset",
        help="Destination directory for the Hugging Face Dataset bundle (default: dist/hf-dataset).",
    )
    export_p.add_argument(
        "--repo-id",
        default=None,
        help="Optional Hugging Face dataset repo ID (e.g. <user>/public-fiscal-corpus).",
    )
    export_p.add_argument(
        "--push",
        action="store_true",
        help="Upload the verified export folder to Hugging Face Hub (requires --repo-id).",
    )
    export_p.add_argument(
        "--profile",
        choices=list(PROFILE_NAMES),
        default=None,
        help="Optional release version profile to export (e.g. v0.1, v0.2).",
    )
    export_p.add_argument(
        "--private",
        action="store_true",
        help="Create the Hugging Face dataset repository as private when using --push.",
    )
    export_p.set_defaults(func=_cmd_export_hf_dataset)

    static_p = sub.add_parser(
        "export-static-bundle",
        help="Build compact corpus_bundle.json for the static web demo / Cloudflare Pages.",
    )
    static_p.add_argument("--data-dir", default="data", help="Base data directory (default: data).")
    static_p.add_argument(
        "--output-dir",
        default="dist/hf-static-space",
        help="Destination directory for corpus_bundle.json (default: dist/hf-static-space).",
    )
    static_p.add_argument(
        "--template-dir",
        default="deploy/hf_static_space",
        help="Optional static web template directory to copy alongside corpus_bundle.json.",
    )
    static_p.add_argument(
        "--profile",
        choices=list(PROFILE_NAMES),
        default=None,
        help="Optional release version profile to export (e.g. v0.1, v0.2, v0.3).",
    )
    static_p.add_argument(
        "--sharded",
        action="store_true",
        help="Emit per-source lazy-loaded JSON shards (shards/index.json + shards/<source_doc>.json).",
    )
    static_p.set_defaults(func=_cmd_export_static_bundle)

    cap_p = sub.add_parser(
        "capacity-report",
        help="Analyze corpus and static bundle sizes against Cloudflare Free Tier limits.",
    )
    cap_p.add_argument("--data-dir", default="data", help="Base data directory (default: data).")
    cap_p.add_argument(
        "--bundle-dir",
        default=None,
        help="Optional directory containing exported corpus_bundle.json.",
    )
    cap_p.add_argument(
        "--profile",
        choices=list(PROFILE_NAMES),
        default=None,
        help="Optional release version profile to analyze (e.g. v0.1, v0.2).",
    )
    cap_p.set_defaults(func=_cmd_capacity_report)

    rel_p = sub.add_parser(
        "build-release",
        help="Build an isolated versioned release (hf-dataset + static-site + capacity_report.md).",
    )
    rel_p.add_argument(
        "--profile",
        required=True,
        choices=list(PROFILE_NAMES),
        help="Release version profile to build (e.g. v0.1, v0.2).",
    )
    rel_p.add_argument("--data-dir", default="data", help="Base data directory (default: data).")
    rel_p.add_argument(
        "--releases-dir",
        default="dist/releases",
        help="Root directory for isolated versioned releases (default: dist/releases).",
    )
    rel_p.add_argument(
        "--repo-id",
        default="leomota-ai/public-fiscal-corpus",
        help="Hugging Face dataset repo ID metadata for the Dataset Card.",
    )
    rel_p.add_argument(
        "--template-dir",
        default="deploy/hf_static_space",
        help="Static web template directory to copy into static-site/.",
    )
    rel_p.add_argument(
        "--sharded",
        action="store_true",
        help="Force per-source JSON sharding (enabled automatically for v0.3+).",
    )
    rel_p.set_defaults(func=_cmd_build_release)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the public-fiscal-corpus CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
