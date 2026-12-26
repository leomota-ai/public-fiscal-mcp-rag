"""Static browser bundle packager and Cloudflare Free Tier capacity analyzer."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from public_fiscal_mcp.corpus.hf_dataset import (
    DatasetExportSummary,
    export_hf_dataset,
    verify_hf_dataset_export,
)
from public_fiscal_mcp.corpus.manifest import load_manifest, read_chunks_jsonl
from public_fiscal_mcp.corpus.profiles import CorpusProfile, get_profile
from public_fiscal_mcp.schemas import RegulatoryChunk

# Cloudflare Free Tier documented platform limits
CF_PAGES_MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB per static asset
CF_PAGES_MAX_FILES = 20_000
CF_WORKERS_MAX_GZIP_BYTES = 3 * 1024 * 1024  # 3 MiB compressed Worker script
CF_WORKERS_MAX_RAM_BYTES = 128 * 1024 * 1024  # 128 MiB isolate RAM
CF_WORKERS_MAX_CPU_MS = 10.0  # 10 ms CPU time per request

# Browser static UX thresholds for single-file client-side BM25 search
UX_GREEN_MAX_BYTES = 5 * 1024 * 1024
UX_GREEN_MAX_CHUNKS = 4_000
UX_YELLOW_MAX_BYTES = 15 * 1024 * 1024
UX_YELLOW_MAX_CHUNKS = 12_000

_WORKERS_RAM_MULTIPLIER = 6.0
_WORKERS_MS_PER_CHUNK = 0.002


class StaticBundleSummary(BaseModel):
    """Summary of an exported static browser bundle directory."""

    model_config = ConfigDict(frozen=True)

    output_dir: Path
    bundle_path: Path
    total_chunks: int
    source_record_count: int
    bundle_uncompressed_bytes: int
    bundle_gzip_bytes: int
    sharded: bool = False
    shard_count: int = 0
    largest_shard_bytes: int = 0


class CloudflareCapacityReport(BaseModel):
    """Capacity evaluation against Cloudflare Pages / Workers Free Tier limits."""

    model_config = ConfigDict(frozen=True)

    total_chunks: int
    source_record_count: int
    chunks_by_source: dict[str, int]
    processed_jsonl_bytes: int
    bundle_uncompressed_bytes: int
    bundle_gzip_bytes: int
    largest_file_bytes: int
    total_static_files: int

    cf_pages_single_file_pct: float
    fits_cf_pages_single_file: bool
    fits_cf_pages_file_count: bool
    sharded: bool = False
    shard_count: int = 0

    cf_workers_bundle_pct: float
    fits_cf_workers_bundle: bool
    estimated_workers_ram_bytes: int
    fits_cf_workers_ram: bool
    estimated_workers_cpu_ms: float
    fits_cf_workers_cpu: bool

    browser_ux_status: Literal["GREEN", "YELLOW", "RED"]
    recommendation: str

    def render_markdown(self) -> str:
        """Render the capacity report as a concise Markdown summary."""
        mib = 1024 * 1024
        lines = [
            "## Cloudflare Free Tier Capacity Report",
            "",
            f"- **Total chunks:** `{self.total_chunks:,}` across `{self.source_record_count}` source records",
            f"- **Delivery mode:** `{'sharded (' + str(self.shard_count) + ' per-source JSON shards)' if self.sharded else 'single-file corpus_bundle.json'}`",
            f"- **Processed JSONL size:** `{self.processed_jsonl_bytes / mib:.2f} MiB` ({self.processed_jsonl_bytes:,} bytes)",
            f"- **Total static JSON payload (uncompressed):** `{self.bundle_uncompressed_bytes / mib:.2f} MiB` ({self.bundle_uncompressed_bytes:,} bytes)",
            f"- **Total static JSON payload (gzip-9):** `{self.bundle_gzip_bytes / mib:.2f} MiB` ({self.bundle_gzip_bytes:,} bytes)",
            f"- **Browser Static UX Status:** **`{self.browser_ux_status}`**",
            "",
            "### Chunks by Source",
            "",
            "| Source ID | Chunks |",
            "| :--- | ---: |",
        ]
        for source_id, count in sorted(self.chunks_by_source.items()):
            lines.append(f"| `{source_id}` | {count:,} |")

        lines.extend(
            [
                "",
                "### Platform Limit Checks",
                "",
                "| Check | Current / Est. | Free Tier Limit | Usage | Fits? |",
                "| :--- | ---: | ---: | ---: | :---: |",
                (
                    f"| CF Pages — Single file | `{self.largest_file_bytes / mib:.2f} MiB` | `25.00 MiB` "
                    f"| {self.cf_pages_single_file_pct:.1f}% | {'YES' if self.fits_cf_pages_single_file else 'NO'} |"
                ),
                (
                    f"| CF Pages — File count | `{self.total_static_files}` | `20,000` "
                    f"| {(self.total_static_files / CF_PAGES_MAX_FILES) * 100:.2f}% | {'YES' if self.fits_cf_pages_file_count else 'NO'} |"
                ),
                (
                    f"| CF Workers — Embedded gzip | `{self.bundle_gzip_bytes / mib:.2f} MiB` | `3.00 MiB` "
                    f"| {self.cf_workers_bundle_pct:.1f}% | {'YES' if self.fits_cf_workers_bundle else 'NO'} |"
                ),
                (
                    f"| CF Workers — Est. isolate RAM | `{self.estimated_workers_ram_bytes / mib:.1f} MiB` | `128.0 MiB` "
                    f"| {(self.estimated_workers_ram_bytes / CF_WORKERS_MAX_RAM_BYTES) * 100:.1f}% | {'YES' if self.fits_cf_workers_ram else 'NO'} |"
                ),
                (
                    f"| CF Workers — Est. BM25 CPU | `{self.estimated_workers_cpu_ms:.2f} ms` | `10.00 ms` "
                    f"| {(self.estimated_workers_cpu_ms / CF_WORKERS_MAX_CPU_MS) * 100:.1f}% | {'YES' if self.fits_cf_workers_cpu else 'NO'} |"
                ),
                "",
                f"**Recommendation:** {self.recommendation}",
            ]
        )
        return "\n".join(lines)


def _chunk_to_bundle_entry(chunk: RegulatoryChunk) -> dict[str, object]:
    meta = chunk.metadata
    return {
        "chunk_id": meta.chunk_id,
        "source_doc": meta.source_doc.value,
        "module": meta.module.value,
        "version_label": meta.version_label,
        "fiscal_year": meta.fiscal_year,
        "source_url": str(meta.source_url),
        "breadcrumb": meta.breadcrumb,
        "citation_label": meta.citation_label,
        "section": meta.hierarchy.section,
        "subsection": meta.hierarchy.subsection,
        "variable_code": meta.hierarchy.variable_code,
        "cross_references": list(meta.cross_references),
        "text": chunk.text,
    }


def _gzip_size(payload: bytes) -> int:
    return len(gzip.compress(payload, compresslevel=9, mtime=0))


def export_static_bundle(
    data_dir: Path,
    output_dir: Path,
    *,
    static_template_dir: Path | None = None,
    profile: CorpusProfile | None = None,
    shard_by_source: bool = False,
) -> StaticBundleSummary:
    """Build compact ``corpus_bundle.json`` or per-source lazy-loaded ``shards/*.json``."""
    manifest_json = data_dir / "corpus" / "manifest.json"
    processed_dir = data_dir / "processed"
    if not manifest_json.exists():
        raise FileNotFoundError(f"Missing manifest.json at {manifest_json}")

    raw_manifest = load_manifest(manifest_json)
    manifest = profile.filter_manifest(raw_manifest) if profile is not None else raw_manifest
    output_dir.mkdir(parents=True, exist_ok=True)

    chunks_by_doc: dict[str, list[dict[str, object]]] = {}
    seen_docs: set[str] = set()
    for rec in sorted(
        manifest.sources,
        key=lambda r: (r.source_doc.value, r.fiscal_year or 0, r.local_filename),
    ):
        doc_key = rec.source_doc.value
        if doc_key in seen_docs:
            continue
        seen_docs.add(doc_key)
        jsonl_path = processed_dir / f"{doc_key}.jsonl"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"Missing processed JSONL for '{doc_key}': {jsonl_path}")
        doc_entries: list[dict[str, object]] = []
        for chunk in read_chunks_jsonl(jsonl_path):
            if profile is not None and not profile.matches_chunk(chunk):
                continue
            doc_entries.append(_chunk_to_bundle_entry(chunk))
        chunks_by_doc[doc_key] = doc_entries

    total_chunks = sum(len(v) for v in chunks_by_doc.values())
    manifest_dict = json.loads(manifest.model_dump_json())

    if shard_by_source:
        shards_dir = output_dir / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        total_raw = 0
        total_gzip = 0
        largest_shard = 0
        shard_meta: list[dict[str, object]] = []

        for doc_key in sorted(chunks_by_doc):
            doc_entries = chunks_by_doc[doc_key]
            shard_obj = {"source_doc": doc_key, "chunks": doc_entries}
            shard_bytes = json.dumps(shard_obj, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
            shard_gz = _gzip_size(shard_bytes)
            shard_path = shards_dir / f"{doc_key}.json"
            shard_path.write_bytes(shard_bytes)
            total_raw += len(shard_bytes)
            total_gzip += shard_gz
            largest_shard = max(largest_shard, len(shard_bytes))
            shard_meta.append(
                {
                    "source_doc": doc_key,
                    "path": f"shards/{doc_key}.json",
                    "chunk_count": len(doc_entries),
                    "uncompressed_bytes": len(shard_bytes),
                    "gzip_bytes": shard_gz,
                }
            )

        index_obj = {
            "sharded": True,
            "total_chunks": total_chunks,
            "manifest": manifest_dict,
            "shards": shard_meta,
        }
        index_bytes = json.dumps(index_obj, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        index_path = shards_dir / "index.json"
        index_path.write_bytes(index_bytes)
        total_raw += len(index_bytes)
        total_gzip += _gzip_size(index_bytes)
        largest_shard = max(largest_shard, len(index_bytes))

        if static_template_dir is not None and static_template_dir.exists():
            for filename in ("index.html", "app.js", "styles.css", "README.md"):
                src = static_template_dir / filename
                if src.exists():
                    shutil.copy2(src, output_dir / filename)

        return StaticBundleSummary(
            output_dir=output_dir,
            bundle_path=index_path,
            total_chunks=total_chunks,
            source_record_count=len(manifest.sources),
            bundle_uncompressed_bytes=total_raw,
            bundle_gzip_bytes=total_gzip,
            sharded=True,
            shard_count=len(shard_meta),
            largest_shard_bytes=largest_shard,
        )

    chunks_payload: list[dict[str, object]] = []
    for doc_key in sorted(chunks_by_doc):
        chunks_payload.extend(chunks_by_doc[doc_key])

    bundle_obj = {
        "manifest": manifest_dict,
        "chunks": chunks_payload,
    }
    raw_bytes = json.dumps(bundle_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    bundle_path = output_dir / "corpus_bundle.json"
    bundle_path.write_bytes(raw_bytes)

    if static_template_dir is not None and static_template_dir.exists():
        for filename in ("index.html", "app.js", "styles.css", "README.md"):
            src = static_template_dir / filename
            if src.exists():
                shutil.copy2(src, output_dir / filename)

    return StaticBundleSummary(
        output_dir=output_dir,
        bundle_path=bundle_path,
        total_chunks=len(chunks_payload),
        source_record_count=len(manifest.sources),
        bundle_uncompressed_bytes=len(raw_bytes),
        bundle_gzip_bytes=_gzip_size(raw_bytes),
        sharded=False,
        shard_count=0,
        largest_shard_bytes=len(raw_bytes),
    )


def compute_cloudflare_capacity_report(
    data_dir: Path,
    bundle_dir: Path | None = None,
    *,
    profile: CorpusProfile | None = None,
    processed_override_dir: Path | None = None,
) -> CloudflareCapacityReport:
    """Measure current corpus & static bundle against Cloudflare Free Tier limits."""
    manifest_json = data_dir / "corpus" / "manifest.json"
    processed_dir = processed_override_dir or (data_dir / "processed")
    if not manifest_json.exists():
        raise FileNotFoundError(f"Missing manifest.json at {manifest_json}")

    raw_manifest = load_manifest(manifest_json)
    manifest = profile.filter_manifest(raw_manifest) if profile is not None else raw_manifest
    chunks_by_source: dict[str, int] = {}
    for rec in manifest.sources:
        key = rec.source_doc.value
        chunks_by_source[key] = chunks_by_source.get(key, 0) + rec.chunk_count

    total_chunks = sum(chunks_by_source.values())
    processed_jsonl_bytes = sum(
        (processed_dir / f"{doc_key}.jsonl").stat().st_size
        for doc_key in sorted(chunks_by_source)
        if (processed_dir / f"{doc_key}.jsonl").is_file()
    )

    bundle_bytes = b""
    uncompressed_bytes = 0
    gzip_bytes = 0
    total_static_files = 1
    largest_file_bytes = 0
    is_sharded = False
    shard_count = 0

    if bundle_dir is not None and (bundle_dir / "shards" / "index.json").exists():
        is_sharded = True
        shards_dir = bundle_dir / "shards"
        shard_files = sorted(p for p in shards_dir.glob("*.json") if p.is_file())
        shard_count = sum(1 for p in shard_files if p.name != "index.json")
        for sf in shard_files:
            raw = sf.read_bytes()
            uncompressed_bytes += len(raw)
            gzip_bytes += _gzip_size(raw)
            largest_file_bytes = max(largest_file_bytes, len(raw))
        static_files = [p for p in bundle_dir.rglob("*") if p.is_file()]
        total_static_files = len(static_files)
    elif bundle_dir is not None and (bundle_dir / "corpus_bundle.json").exists():
        bundle_path = bundle_dir / "corpus_bundle.json"
        bundle_bytes = bundle_path.read_bytes()
        uncompressed_bytes = len(bundle_bytes)
        gzip_bytes = _gzip_size(bundle_bytes)
        static_files = [p for p in bundle_dir.rglob("*") if p.is_file()]
        total_static_files = len(static_files)
        largest_file_bytes = max((p.stat().st_size for p in static_files), default=0)
    else:
        chunks_payload: list[dict[str, object]] = []
        for doc_key in sorted(chunks_by_source):
            jsonl_path = processed_dir / f"{doc_key}.jsonl"
            if jsonl_path.exists():
                for chunk in read_chunks_jsonl(jsonl_path):
                    if profile is not None and not profile.matches_chunk(chunk):
                        continue
                    chunks_payload.append(_chunk_to_bundle_entry(chunk))
        bundle_obj = {
            "manifest": json.loads(manifest.model_dump_json()),
            "chunks": chunks_payload,
        }
        bundle_bytes = json.dumps(bundle_obj, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        uncompressed_bytes = len(bundle_bytes)
        gzip_bytes = _gzip_size(bundle_bytes)
        largest_file_bytes = uncompressed_bytes
        total_static_files = 5  # index.html, app.js, styles.css, README.md, corpus_bundle.json

    est_ram = int(largest_file_bytes * _WORKERS_RAM_MULTIPLIER) if is_sharded else int(uncompressed_bytes * _WORKERS_RAM_MULTIPLIER)
    est_cpu = total_chunks * _WORKERS_MS_PER_CHUNK

    fits_pages_file = largest_file_bytes <= CF_PAGES_MAX_FILE_BYTES
    fits_pages_count = total_static_files <= CF_PAGES_MAX_FILES
    fits_workers_bundle = gzip_bytes <= CF_WORKERS_MAX_GZIP_BYTES
    fits_workers_ram = est_ram <= CF_WORKERS_MAX_RAM_BYTES
    fits_workers_cpu = est_cpu <= CF_WORKERS_MAX_CPU_MS

    if is_sharded and fits_pages_file:
        ux_status: Literal["GREEN", "YELLOW", "RED"] = (
            "GREEN" if largest_file_bytes <= UX_GREEN_MAX_BYTES else "YELLOW"
        )
        recommendation = (
            f"Per-source JSON sharding active ({shard_count} shards, largest single file "
            f"{largest_file_bytes / (1024 * 1024):.2f} MiB). Lazy-loaded static delivery fits "
            "comfortably inside Cloudflare Pages Free Tier."
        )
    elif uncompressed_bytes <= UX_GREEN_MAX_BYTES and total_chunks <= UX_GREEN_MAX_CHUNKS:
        ux_status = "GREEN"
        recommendation = (
            "Single-file static bundle fits comfortably inside Cloudflare Pages Free Tier "
            "and loads quickly in the browser. No sharding required yet."
        )
    elif (
        uncompressed_bytes <= UX_YELLOW_MAX_BYTES
        and total_chunks <= UX_YELLOW_MAX_CHUNKS
        and fits_pages_file
    ):
        ux_status = "YELLOW"
        recommendation = (
            "Still fits Cloudflare Pages Free Tier (25 MiB/file), but plan per-source JSON "
            "sharding or lazy loading before expanding further in v0.3/v0.4."
        )
    else:
        ux_status = "RED"
        recommendation = (
            "Approaches or exceeds comfortable browser/Cloudflare single-bundle thresholds. "
            "Shard corpus JSON by source_doc (and/or move search index to prebuilt shards or R2/D1)."
        )

    return CloudflareCapacityReport(
        total_chunks=total_chunks,
        source_record_count=len(manifest.sources),
        chunks_by_source=chunks_by_source,
        processed_jsonl_bytes=processed_jsonl_bytes,
        bundle_uncompressed_bytes=uncompressed_bytes,
        bundle_gzip_bytes=gzip_bytes,
        largest_file_bytes=largest_file_bytes,
        total_static_files=total_static_files,
        cf_pages_single_file_pct=(largest_file_bytes / CF_PAGES_MAX_FILE_BYTES) * 100.0,
        fits_cf_pages_single_file=fits_pages_file,
        fits_cf_pages_file_count=fits_pages_count,
        sharded=is_sharded,
        shard_count=shard_count,
        cf_workers_bundle_pct=(gzip_bytes / CF_WORKERS_MAX_GZIP_BYTES) * 100.0,
        fits_cf_workers_bundle=fits_workers_bundle,
        estimated_workers_ram_bytes=est_ram,
        fits_cf_workers_ram=fits_workers_ram,
        estimated_workers_cpu_ms=est_cpu,
        fits_cf_workers_cpu=fits_workers_cpu,
        browser_ux_status=ux_status,
        recommendation=recommendation,
    )


class VersionedReleaseSummary(BaseModel):
    """Combined summary for an isolated, deployable corpus version release."""

    model_config = ConfigDict(frozen=True)

    version: str
    release_dir: Path
    dataset_summary: DatasetExportSummary
    static_bundle_summary: StaticBundleSummary
    capacity_report_path: Path
    capacity_report: CloudflareCapacityReport


def build_versioned_release(
    data_dir: Path,
    profile_name: str,
    releases_dir: Path,
    *,
    repo_id: str | None = None,
    static_template_dir: Path | None = None,
    shard_by_source: bool | None = None,
) -> VersionedReleaseSummary:
    """Build isolated HF Dataset + static site + capacity report for one version profile."""
    profile = get_profile(profile_name)
    use_sharding = (
        shard_by_source if shard_by_source is not None else profile.version not in {"v0.1", "v0.2"}
    )
    release_dir = releases_dir / profile.version
    hf_dir = release_dir / "hf-dataset"
    static_dir = release_dir / "static-site"

    dataset_summary = export_hf_dataset(
        data_dir,
        hf_dir,
        repo_id=repo_id,
        profile=profile,
    )
    verify_errors = verify_hf_dataset_export(hf_dir)
    if verify_errors:
        joined = "; ".join(verify_errors)
        raise ValueError(f"Release '{profile.version}' HF dataset verification failed: {joined}")

    static_summary = export_static_bundle(
        data_dir,
        static_dir,
        static_template_dir=static_template_dir,
        profile=profile,
        shard_by_source=use_sharding,
    )
    capacity_report = compute_cloudflare_capacity_report(
        data_dir,
        bundle_dir=static_dir,
        profile=profile,
        processed_override_dir=hf_dir / "processed",
    )
    report_path = release_dir / "capacity_report.md"
    report_path.write_text(capacity_report.render_markdown() + "\n", encoding="utf-8", newline="\n")

    return VersionedReleaseSummary(
        version=profile.version,
        release_dir=release_dir,
        dataset_summary=dataset_summary,
        static_bundle_summary=static_summary,
        capacity_report_path=report_path,
        capacity_report=capacity_report,
    )
