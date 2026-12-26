"""Hugging Face Dataset packaging, SHA-256 verification, and Hub upload utilities."""

from __future__ import annotations

import shutil
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from public_fiscal_mcp.corpus.manifest import (
    compute_sha256,
    load_manifest,
    read_chunks_jsonl,
    write_chunks_jsonl,
)
from public_fiscal_mcp.corpus.profiles import CorpusProfile
from public_fiscal_mcp.schemas import CorpusManifest


class DatasetExportSummary(BaseModel):
    """Summary of an exported Hugging Face Dataset directory."""

    model_config = ConfigDict(frozen=True)

    output_dir: Path
    total_chunks: int
    source_count: int
    exported_files: dict[str, str]
    dataset_card_path: Path
    checksums_path: Path


def build_dataset_card(
    manifest: CorpusManifest,
    exported_checksums: dict[str, str],
    *,
    repo_id: str | None = None,
) -> str:
    """Generate a Hugging Face Dataset Card (README.md) with YAML frontmatter."""
    dataset_ref = repo_id or "<your-username>/public-fiscal-corpus"
    source_rows = "\n".join(
        (
            f"| `{rec.source_doc.value}` | `{rec.module.value}` | {rec.version_label} | "
            f"{rec.chunk_count} | `{rec.sha256[:12]}...` | "
            f"[Official Source]({rec.official_url}) |"
        )
        for rec in sorted(
            manifest.sources,
            key=lambda r: (r.module.value, r.source_doc.value, r.fiscal_year or 0, r.local_filename),
        )
    )
    checksum_rows = "\n".join(
        f"| `{rel_path}` | `{digest}` |"
        for rel_path, digest in sorted(exported_checksums.items())
    )

    frontmatter = "\n".join(
        [
            "---",
            "license: cc0-1.0",
            "language:",
            "- en",
            'pretty_name: "Public Fiscal MCP-RAG Federal Corpus"',
            "task_categories:",
            "- question-answering",
            "- text-retrieval",
            "tags:",
            "- public-finance",
            "- higher-education",
            "- 2-cfr-200",
            "- gao-green-book",
            "- ipeds",
            "- gasb",
            "- rag",
            "- mcp",
            "- us-federal-public-domain",
            "configs:",
            "- config_name: default",
            "  data_files:",
            "  - split: train",
            '    path: "processed/*.jsonl"',
            "---",
        ]
    )

    total_chunks = sum(rec.chunk_count for rec in manifest.sources)
    body = f"""
# Public Fiscal MCP-RAG Federal Corpus

Hierarchical, citation-grounded corpus of **U.S. federal government public-domain works**
supporting research and governance workflows in public higher education and federal fiscal
compliance.

- **Manifest schema version:** `{manifest.schema_version}`
- **Generated at (UTC):** `{manifest.generated_at.isoformat()}`
- **Source count:** `{len(manifest.sources)}`
- **Total chunks:** `{total_chunks}`

## Public-Domain Compliance (`17 U.S.C. § 105`)

All source records in this dataset are works of the **United States Government** under
**`17 U.S.C. § 105`** and are therefore not subject to U.S. copyright protection (`cc0-1.0`
tag used for Hugging Face Hub compatibility). No proprietary software manuals, paid standards
compendia, or copyrighted third-party materials are included. The repository code and Pydantic
schemas that produce this dataset are licensed under **Apache-2.0**.

> **Disclaimer (Human-in-the-Loop):** This dataset is provided for research and fiscal
> governance decision-support workflows with human-in-the-loop review. It does **not**
> constitute legal, accounting, audit, or official OMB, GAO, NCES, or NIST guidance.
> Always verify citations against the authoritative federal publication URL linked below.

## Indexed Sources

| Source ID | Module | Version | Chunks | Raw SHA-256 | Official URL |
| :--- | :--- | :--- | ---: | :--- | :--- |
{source_rows}

## Exported Artifact Checksums (SHA-256)

| File | SHA-256 |
| :--- | :--- |
{checksum_rows}

## Record Schema (`RegulatoryChunk`)

Each line in `processed/*.jsonl` is a UTF-8 JSON object conforming to `RegulatoryChunk`:

- `text`: Full passage text preserving original regulatory wording.
- `metadata.chunk_id`: Stable deterministic identifier.
- `metadata.source_doc`: Source identifier (`2_cfr_part_200`, `gao_green_book`, `ipeds_finance_gasb`, etc.).
- `metadata.module`: Domain module (`compliance` or `higher_ed`).
- `metadata.version_label`: Version or effective-date label.
- `metadata.source_url`: Authoritative U.S. federal publication URL.
- `metadata.citation_label`: Canonical inline bracketed citation label (e.g., `[2 CFR § 200.414(f)]`).
- `metadata.breadcrumb`: Hierarchical structural breadcrumb (Subpart -> Section -> Subsection, Principle, or Variable).
- `metadata.hierarchy`: Structured hierarchy fields (`subpart`, `section`, `subsection`, `page_start`, `page_end`, `variable_code`, etc.).
- `metadata.cross_references`: Extracted regulatory cross-references.
- `metadata.gasb_applicable`: Boolean flag indicating GASB applicability for public institutions.

## Usage

### Load with Hugging Face `datasets`

```python
from datasets import load_dataset

ds = load_dataset("{dataset_ref}")
print(ds["train"][0]["metadata"]["citation_label"])
```

### Run the Public Fiscal MCP-RAG Demo or Server

```powershell
public-fiscal-demo --hf-dataset-repo {dataset_ref}
```

## Citation

If you use this corpus in your research or institutional governance workflows, please cite:

```bibtex
@software{{mota2026publicfiscal,
  author = {{Mota, Lucas}},
  title = {{Public Fiscal MCP-RAG: Domain-Authoritative U.S. Public Higher-Education and Fiscal Governance Knowledge Hub}},
  year = {{2026}},
  version = {{0.1.0}},
  license = {{Apache-2.0}}
}}
```
"""
    return frontmatter + "\n" + body.lstrip("\n")


def _write_checksums_file(checksums: dict[str, str], checksums_path: Path) -> None:
    lines = [f"{digest}  {rel_path}" for rel_path, digest in sorted(checksums.items())]
    checksums_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def export_hf_dataset(
    data_dir: Path,
    output_dir: Path,
    *,
    repo_id: str | None = None,
    profile: CorpusProfile | None = None,
) -> DatasetExportSummary:
    """Package processed JSONL chunks and manifest metadata into a Hugging Face Dataset folder."""
    corpus_dir = data_dir / "corpus"
    processed_dir = data_dir / "processed"
    manifest_json = corpus_dir / "manifest.json"
    manifest_md = corpus_dir / "MANIFEST.md"

    if not manifest_json.exists():
        raise FileNotFoundError(f"Missing manifest.json at {manifest_json}")

    raw_manifest = load_manifest(manifest_json)
    manifest = profile.filter_manifest(raw_manifest) if profile is not None else raw_manifest
    out_processed = output_dir / "processed"
    out_processed.mkdir(parents=True, exist_ok=True)

    exported_checksums: dict[str, str] = {}
    total_chunks = 0

    expected_by_doc: dict[str, int] = {}
    for rec in manifest.sources:
        doc_key = rec.source_doc.value
        expected_by_doc[doc_key] = expected_by_doc.get(doc_key, 0) + rec.chunk_count

    for doc_key in sorted(expected_by_doc):
        src_jsonl = processed_dir / f"{doc_key}.jsonl"
        if not src_jsonl.exists():
            raise FileNotFoundError(
                f"Missing processed JSONL for '{doc_key}': {src_jsonl}"
            )
        chunks = read_chunks_jsonl(src_jsonl)
        if profile is not None:
            chunks = [c for c in chunks if profile.matches_chunk(c)]
        expected_count = expected_by_doc[doc_key]
        if len(chunks) != expected_count:
            raise ValueError(
                f"Chunk count mismatch for '{doc_key}': "
                f"manifest={expected_count}, jsonl={len(chunks)}"
            )
        dest_jsonl = out_processed / src_jsonl.name
        if profile is not None:
            write_chunks_jsonl(chunks, dest_jsonl)
        else:
            shutil.copy2(src_jsonl, dest_jsonl)
        rel_path = f"processed/{src_jsonl.name}"
        exported_checksums[rel_path] = compute_sha256(dest_jsonl)
        total_chunks += len(chunks)

    dest_manifest_json = output_dir / "manifest.json"
    if profile is not None:
        dest_manifest_json.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    else:
        shutil.copy2(manifest_json, dest_manifest_json)
    exported_checksums["manifest.json"] = compute_sha256(dest_manifest_json)

    dest_manifest_md = output_dir / "MANIFEST.md"
    if profile is None and manifest_md.exists():
        shutil.copy2(manifest_md, dest_manifest_md)
    else:
        dest_manifest_md.write_text(manifest.to_markdown(), encoding="utf-8", newline="\n")
    exported_checksums["MANIFEST.md"] = compute_sha256(dest_manifest_md)

    dataset_card_path = output_dir / "README.md"
    dataset_card_content = build_dataset_card(
        manifest,
        exported_checksums,
        repo_id=repo_id,
    )
    dataset_card_path.write_text(dataset_card_content, encoding="utf-8", newline="\n")
    exported_checksums["README.md"] = compute_sha256(dataset_card_path)

    checksums_path = output_dir / "SHA256SUMS.txt"
    _write_checksums_file(exported_checksums, checksums_path)

    return DatasetExportSummary(
        output_dir=output_dir,
        total_chunks=total_chunks,
        source_count=len(manifest.sources),
        exported_files=exported_checksums,
        dataset_card_path=dataset_card_path,
        checksums_path=checksums_path,
    )


def verify_hf_dataset_export(export_dir: Path) -> list[str]:
    """Verify SHA-256 checksums, dataset card presence, and JSONL schema validity."""
    errors: list[str] = []
    checksums_path = export_dir / "SHA256SUMS.txt"
    readme_path = export_dir / "README.md"
    manifest_path = export_dir / "manifest.json"

    for required in (checksums_path, readme_path, manifest_path):
        if not required.exists():
            errors.append(f"Missing required export file: {required}")

    if errors:
        return errors

    expected_files: dict[str, str] = {}
    for line in checksums_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed SHA256SUMS.txt line: {line!r}")
            continue
        digest, rel_path = parts
        expected_files[rel_path.strip()] = digest.strip().lower()

    for rel_path, expected_digest in sorted(expected_files.items()):
        target = export_dir / rel_path
        if not target.exists():
            errors.append(f"Listed file missing from export: {rel_path}")
            continue
        actual_digest = compute_sha256(target)
        if actual_digest != expected_digest:
            errors.append(
                f"SHA-256 mismatch for {rel_path}: expected {expected_digest}, got {actual_digest}"
            )

    try:
        manifest = load_manifest(manifest_path)
    except Exception as exc:
        errors.append(f"Invalid manifest.json: {exc}")
        return errors

    expected_by_doc: dict[str, int] = {}
    for rec in manifest.sources:
        doc_key = rec.source_doc.value
        expected_by_doc[doc_key] = expected_by_doc.get(doc_key, 0) + rec.chunk_count

    for doc_key, expected_count in sorted(expected_by_doc.items()):
        rel_jsonl = f"processed/{doc_key}.jsonl"
        jsonl_path = export_dir / rel_jsonl
        if not jsonl_path.exists():
            errors.append(f"Missing processed JSONL listed in manifest: {rel_jsonl}")
            continue
        if rel_jsonl not in expected_files:
            errors.append(f"Processed JSONL missing from SHA256SUMS.txt: {rel_jsonl}")
        try:
            chunks = read_chunks_jsonl(jsonl_path)
        except Exception as exc:
            errors.append(f"Invalid JSONL schema in {rel_jsonl}: {exc}")
            continue
        if len(chunks) != expected_count:
            errors.append(
                f"Chunk count mismatch for {doc_key}: "
                f"manifest={expected_count}, jsonl={len(chunks)}"
            )

    return errors


def push_hf_dataset(
    export_dir: Path,
    repo_id: str,
    *,
    token: str | None = None,
    private: bool = False,
) -> str:
    """Upload a verified dataset export directory to the Hugging Face Hub."""
    errors = verify_hf_dataset_export(export_dir)
    if errors:
        joined = "; ".join(errors)
        raise ValueError(f"Dataset export failed verification before upload: {joined}")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(export_dir),
        repo_id=repo_id,
        repo_type="dataset",
    )
    return f"https://huggingface.co/datasets/{repo_id}"
