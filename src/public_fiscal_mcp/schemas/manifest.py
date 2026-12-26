"""Corpus manifest schemas for public-domain provenance and SHA-256 verification."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from public_fiscal_mcp.schemas.metadata import CorpusModule, SourceDocumentId


class CorpusSourceRecord(BaseModel):
    """Provenance record for a single downloaded U.S. federal public-domain artifact."""

    model_config = ConfigDict(frozen=True)

    source_doc: SourceDocumentId
    module: CorpusModule
    title: str
    issuing_agency: str
    public_domain_basis: Literal["17 U.S.C. § 105"] = "17 U.S.C. § 105"
    official_url: HttpUrl
    version_label: str
    effective_date: date | None = None
    fiscal_year: int | None = Field(default=None, ge=1990, le=2100)
    retrieved_at: date
    local_filename: str
    sha256: str = Field(..., pattern=r"^[a-f0-9]{64}$")
    byte_size: int = Field(..., ge=0)
    chunk_count: int = Field(default=0, ge=0)
    notes: str | None = None


class CorpusManifest(BaseModel):
    """Machine- and human-readable manifest of all indexed federal corpus sources."""

    schema_version: str = "1.0.0"
    generated_at: datetime
    sources: list[CorpusSourceRecord] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render the manifest as a deterministic Markdown table for MANIFEST.md."""
        lines = [
            "# Official Federal Corpus Manifest",
            "",
            "This manifest records every U.S. federal public-domain document collected by the",
            "`public-fiscal-mcp-rag` corpus pipeline. All sources qualify as works of the United States",
            "Government under **`17 U.S.C. § 105`** (no proprietary or copyrighted third-party materials).",
            "",
            f"- **Manifest schema version:** `{self.schema_version}`",
            f"- **Generated at (UTC):** `{self.generated_at.isoformat()}`",
            f"- **Source count:** `{len(self.sources)}`",
            f"- **Total indexed chunks:** `{sum(source.chunk_count for source in self.sources)}`",
            "",
            "| Source ID | Module | Title | Issuing Agency | Legal Basis | Version / Effective Date | Retrieved | Chunks | SHA-256 | Official URL |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- |",
        ]

        for source in sorted(
            self.sources,
            key=lambda s: (s.module.value, s.source_doc.value, s.fiscal_year or 0, s.local_filename),
        ):
            eff = source.effective_date.isoformat() if source.effective_date else "N/A"
            version_cell = (
                source.version_label
                if (eff == "N/A" or eff in source.version_label)
                else f"{source.version_label} ({eff})"
            )
            sha_short = f"`{source.sha256[:12]}...`"
            lines.append(
                f"| `{source.source_doc.value}` "
                f"| `{source.module.value}` "
                f"| {source.title} "
                f"| {source.issuing_agency} "
                f"| {source.public_domain_basis} "
                f"| {version_cell} "
                f"| {source.retrieved_at.isoformat()} "
                f"| {source.chunk_count} "
                f"| {sha_short} "
                f"| [Link]({source.official_url}) |"
            )

        notes_entries = [
            s
            for s in sorted(
                self.sources,
                key=lambda s: (s.source_doc.value, s.fiscal_year or 0, s.local_filename),
            )
            if s.notes
        ]
        if notes_entries:
            lines.extend(["", "## Notes & Methodology Scope", ""])
            for entry in notes_entries:
                label = (
                    f"{entry.source_doc.value} ({entry.version_label})"
                    if entry.fiscal_year
                    else entry.source_doc.value
                )
                lines.append(f"- **`{label}`:** {entry.notes}")

        lines.extend(
            [
                "",
                "## Full SHA-256 Checksums",
                "",
                "| Source ID | Local Filename | Byte Size | SHA-256 |",
                "| :--- | :--- | ---: | :--- |",
            ]
        )
        for source in sorted(
            self.sources,
            key=lambda s: (s.module.value, s.source_doc.value, s.fiscal_year or 0, s.local_filename),
        ):
            lines.append(
                f"| `{source.source_doc.value}` | `{source.local_filename}` | {source.byte_size} | `{source.sha256}` |"
            )

        lines.extend(
            [
                "",
                "## Reproduction & Verification",
                "",
                "Raw federal artifacts are stored locally under `data/corpus/raw/` (git-ignored).",
                "Re-fetch and verify integrity at any time with:",
                "",
                "```powershell",
                "public-fiscal-corpus fetch --data-dir data",
                "public-fiscal-corpus verify --data-dir data",
                "```",
                "",
            ]
        )
        return "\n".join(lines)
