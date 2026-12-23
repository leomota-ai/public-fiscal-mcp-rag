"""SHA-256 checksum utilities, manifest serialization, and JSONL chunk storage."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from public_fiscal_mcp.schemas import CorpusManifest, RegulatoryChunk


def compute_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def estimate_tokens(text: str) -> int:
    """Return a deterministic whitespace-based token estimate."""
    words = len(text.split())
    return max(1, (words * 4) // 3)


def write_manifest(manifest: CorpusManifest, corpus_dir: Path) -> tuple[Path, Path]:
    """Write both human-readable MANIFEST.md and machine-readable manifest.json."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    md_path = corpus_dir / "MANIFEST.md"
    json_path = corpus_dir / "manifest.json"
    md_path.write_text(manifest.to_markdown(), encoding="utf-8")
    json_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return md_path, json_path


def load_manifest(manifest_json_path: Path) -> CorpusManifest:
    """Load and validate a CorpusManifest from manifest.json."""
    return CorpusManifest.model_validate_json(manifest_json_path.read_text(encoding="utf-8"))


def write_chunks_jsonl(chunks: Sequence[RegulatoryChunk], output_path: Path) -> int:
    """Serialize validated RegulatoryChunk records to a UTF-8 JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")
    return len(chunks)


def read_chunks_jsonl(jsonl_path: Path) -> list[RegulatoryChunk]:
    """Load and validate RegulatoryChunk records from a UTF-8 JSONL file."""
    chunks: list[RegulatoryChunk] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                chunks.append(RegulatoryChunk.model_validate_json(stripped))
    return chunks
