"""Command-line interface for Phase 1 corpus collection, parsing, and manifest verification."""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import HttpUrl

from public_fiscal_mcp.corpus.ecfr import fetch_ecfr_part_200, parse_ecfr_xml
from public_fiscal_mcp.corpus.gao import fetch_gao_green_book, parse_gao_green_book_pdf
from public_fiscal_mcp.corpus.hf_dataset import (
    export_hf_dataset,
    push_hf_dataset,
    verify_hf_dataset_export,
)
from public_fiscal_mcp.corpus.ipeds import (
    IPEDS_GLOSSARY_PAGE_URL,
    fetch_ipeds_finance_gasb,
    fetch_ipeds_glossary,
    load_ipeds_glossary_file,
    parse_ipeds_f1a_dict_zip,
    parse_ipeds_finance_html,
    parse_ipeds_finance_pdf,
)
from public_fiscal_mcp.corpus.manifest import (
    compute_sha256,
    load_manifest,
    read_chunks_jsonl,
    write_chunks_jsonl,
    write_manifest,
)
from public_fiscal_mcp.schemas import (
    CorpusManifest,
    CorpusModule,
    CorpusSourceRecord,
    SourceDocumentId,
)


def _parse_source(record: CorpusSourceRecord, raw_dir: Path, processed_dir: Path) -> CorpusSourceRecord:
    raw_path = raw_dir / record.local_filename
    if record.source_doc == SourceDocumentId.CFR_2_PART_200:
        chunks = parse_ecfr_xml(raw_path, record)
    elif record.source_doc == SourceDocumentId.GAO_GREEN_BOOK:
        chunks = parse_gao_green_book_pdf(raw_path, record)
    elif record.source_doc == SourceDocumentId.IPEDS_FINANCE_GASB:
        suffix = raw_path.suffix.lower()
        if suffix == ".zip":
            chunks = parse_ipeds_f1a_dict_zip(raw_path, record)
        elif suffix == ".pdf":
            chunks = parse_ipeds_finance_pdf(raw_path, record)
        else:
            chunks = parse_ipeds_finance_html(
                raw_path.read_text(encoding="utf-8", errors="replace"),
                record,
            )
    elif record.source_doc == SourceDocumentId.IPEDS_GLOSSARY:
        chunks = load_ipeds_glossary_file(raw_path, record)
    else:
        raise ValueError(f"Unsupported Phase 1 source document: {record.source_doc.value}")

    out_path = processed_dir / f"{record.source_doc.value}.jsonl"
    count = write_chunks_jsonl(chunks, out_path)
    print(f"[parsed] {record.source_doc.value}: {count} chunks -> {out_path}")
    return record.model_copy(update={"chunk_count": count})


def _cmd_fetch(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    corpus_dir = data_dir / "corpus"
    raw_dir = corpus_dir / "raw"
    processed_dir = data_dir / "processed"
    selected: set[str] = set(args.sources)
    records: list[CorpusSourceRecord] = []

    if "ecfr" in selected:
        print("[fetch] Fetching 2 CFR Part 200 via eCFR Versioner API...")
        _, ecfr_rec = fetch_ecfr_part_200(raw_dir=raw_dir, version_date=args.ecfr_date)
        records.append(_parse_source(ecfr_rec, raw_dir, processed_dir))

    if "gao" in selected:
        edition: Literal["2025", "2014"] = args.gao_edition
        print(f"[fetch] Fetching GAO Green Book ({edition})...")
        _, gao_rec = fetch_gao_green_book(raw_dir=raw_dir, edition=edition)
        records.append(_parse_source(gao_rec, raw_dir, processed_dir))

    if "ipeds" in selected:
        print("[fetch] Fetching NCES IPEDS Finance (GASB) instructions...")
        _, fin_rec = fetch_ipeds_finance_gasb(raw_dir=raw_dir, fiscal_year=args.ipeds_fy)
        records.append(_parse_source(fin_rec, raw_dir, processed_dir))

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
            records.append(_parse_source(glos_rec, raw_dir, processed_dir))
        else:
            glos_raw, glos_rec = fetch_ipeds_glossary(raw_dir=raw_dir, fiscal_year=args.ipeds_fy)
            parsed_glos = _parse_source(glos_rec, raw_dir, processed_dir)
            if parsed_glos.chunk_count > 0:
                records.append(parsed_glos)
            else:
                glos_jsonl = processed_dir / f"{SourceDocumentId.IPEDS_GLOSSARY.value}.jsonl"
                if glos_jsonl.exists():
                    glos_jsonl.unlink()
                if glos_raw.exists():
                    glos_raw.unlink()
                print(
                    "[skip] ipeds_glossary: remote portal is an Angular SPA (0 static entries); "
                    "pass --ipeds-glossary-file <csv_or_json> to include it."
                )

    manifest = CorpusManifest(generated_at=datetime.now(UTC), sources=records)
    md_path, json_path = write_manifest(manifest, corpus_dir)
    print(f"[manifest] Wrote {md_path} and {json_path}")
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
    updated = [_parse_source(rec, raw_dir, processed_dir) for rec in manifest.sources]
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

    for rec in manifest.sources:
        raw_path = raw_dir / rec.local_filename
        if not raw_path.exists():
            errors.append(f"Missing raw file for {rec.source_doc.value}: {raw_path}")
            continue
        actual_sha = compute_sha256(raw_path)
        if actual_sha != rec.sha256:
            errors.append(
                f"SHA-256 mismatch for {rec.source_doc.value}: expected {rec.sha256}, got {actual_sha}"
            )
        jsonl_path = processed_dir / f"{rec.source_doc.value}.jsonl"
        if not jsonl_path.exists():
            errors.append(f"Missing processed JSONL for {rec.source_doc.value}: {jsonl_path}")
            continue
        chunks = read_chunks_jsonl(jsonl_path)
        if len(chunks) != rec.chunk_count:
            errors.append(
                f"Chunk count mismatch for {rec.source_doc.value}: manifest={rec.chunk_count}, jsonl={len(chunks)}"
            )
        print(f"[ok] {rec.source_doc.value}: sha256 verified, {len(chunks)} chunks valid")

    if errors:
        for err in errors:
            print(f"[error] {err}", file=sys.stderr)
        return 1

    print(f"[verify] All {len(manifest.sources)} sources passed integrity verification.")
    return 0


def _cmd_export_hf_dataset(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    repo_id: str | None = args.repo_id

    if args.push and not repo_id:
        print("[error] --push requires --repo-id <user>/<dataset-name>.", file=sys.stderr)
        return 1

    try:
        summary = export_hf_dataset(data_dir, output_dir, repo_id=repo_id)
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
        choices=["ecfr", "gao", "ipeds"],
        default=["ecfr", "gao", "ipeds"],
        help="Subset of Phase 1 sources to collect.",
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
        "--private",
        action="store_true",
        help="Create the Hugging Face dataset repository as private when using --push.",
    )
    export_p.set_defaults(func=_cmd_export_hf_dataset)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the public-fiscal-corpus CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
