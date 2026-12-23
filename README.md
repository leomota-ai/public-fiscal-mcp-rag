# Public Fiscal MCP-RAG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25580567.svg)](https://doi.org/10.5281/zenodo.25580567)

Domain-authoritative **U.S. Public Higher-Education and Federal Fiscal Governance Knowledge Hub** delivered through a **Model Context Protocol (MCP) server** and a **free Hugging Face Spaces web demo**, backed by hierarchical, citation-grounded Retrieval-Augmented Generation (RAG).

> **Disclaimer (Human-in-the-Loop):** This project is a research and fiscal governance decision-support tool intended for human-in-the-loop review. It does **not** constitute legal, accounting, audit, or official OMB, GAO, NCES, or NIST guidance. Always verify citations against the authoritative federal publication linked in each result.

## Live Public Endpoints

- **Free Web Demo (Hugging Face Static Space):** https://huggingface.co/spaces/leomota-ai/public-fiscal-mcp-rag *(instant client-side search, exact CFR/IPEDS lookup, rule comparison, and explicit abstention — \$0 server cost)*
- **Public Federal Corpus Dataset (Hugging Face Hub):** https://huggingface.co/datasets/leomota-ai/public-fiscal-corpus *(1,055 verified U.S. federal chunks + manifest + SHA-256 checksums)*
- **Permanent Archival DOI (Zenodo):** https://doi.org/10.5281/zenodo.25580567
- **Local & Self-Hosted MCP Server:** see [`docs/mcp-connection-guide.md`](docs/mcp-connection-guide.md) for Claude Desktop, Cursor, and Antigravity (`stdio` and Streamable HTTP)

## Why Public Fiscal MCP-RAG?

Public universities, state agencies, institutional research teams, and grant managers operate under thousands of pages of cross-referenced federal regulations and reporting standards. Generic LLMs frequently hallucinate section numbers, conflate GASB and FASB reporting rules, or cite outdated guidance.

Instead of shipping yet another generic Python RAG library, this repository delivers:

1. **A pluggable MCP Server** (`stdio` and Streamable HTTP) that connects directly to Claude Desktop, Cursor, Antigravity, or custom agents with exact section/page/variable citations.
2. **A free Gradio Web Demo** hosted on Hugging Face Spaces so researchers, CFOs, and independent evaluators can query federal rules in seconds without installing code.
3. **Explicit abstention** aligned with NIST AI RMF risk controls when the indexed federal corpus does not contain sufficient evidence.

## Public-Domain Corpus Compliance (`17 U.S.C. § 105`)

All indexed sources are exclusively **U.S. federal government public-domain works** under `17 U.S.C. § 105` (no proprietary software manuals, paid GASB standards, or private consulting materials).

Every downloaded artifact is tracked in [`data/corpus/MANIFEST.md`](data/corpus/MANIFEST.md) and [`data/corpus/manifest.json`](data/corpus/manifest.json) with official URL, issuing agency, version/effective date, retrieval date, byte size, chunk count, and SHA-256 checksum.

### Core Sources (Phase 1)
- **2 CFR Part 200** (*OMB Uniform Guidance*) via the official eCFR Versioner API XML.
- **GAO Green Book** (*Standards for Internal Control in the Federal Government*) PDF.
- **NCES IPEDS Finance (Public Institutions — GASB)** instructions and **IPEDS Official Glossary**.

Additional federal public-domain sources planned for subsequent expansions: GAO Cost Estimating and Assessment Guide, OMB Circular A-11 (selected sections), NIST AI RMF, and College Scorecard Technical Data Documentation.

## Quickstart

Requires Python 3.11+.

### 1. Corpus Pipeline (Phase 1)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[retrieval,demo,dev]"

# Fetch official federal sources, parse hierarchical chunks, and rebuild MANIFEST.md
.\.venv\Scripts\public-fiscal-corpus.exe fetch --data-dir data

# Optional: include an official NCES IPEDS Glossary CSV/JSON export downloaded from the portal
.\.venv\Scripts\public-fiscal-corpus.exe fetch --data-dir data --ipeds-glossary-file path\to\ipeds_glossary.csv

# Verify SHA-256 checksums, manifest integrity, and processed JSONL schemas
.\.venv\Scripts\public-fiscal-corpus.exe verify --data-dir data
```

### 2. Run the MCP Server (Phase 3)

```powershell
# Streamable HTTP (default: http://127.0.0.1:8000/mcp, health: GET /health)
.\.venv\Scripts\public-fiscal-mcp.exe --transport streamable-http --data-dir data --port 8000

# stdio transport for local MCP clients
.\.venv\Scripts\public-fiscal-mcp.exe --transport stdio --data-dir data
```

See [`docs/mcp-connection-guide.md`](docs/mcp-connection-guide.md) for Claude Desktop, Cursor, and Antigravity configurations.

### 3. Export HF Dataset & Run the Gradio Demo (Phase 4)

```powershell
# Package and SHA-256 verify the Hugging Face Dataset bundle
.\.venv\Scripts\public-fiscal-corpus.exe export-hf-dataset --data-dir data --output-dir dist/hf-dataset

# Launch the local Gradio web demo + remote MCP SSE endpoint (/gradio_api/mcp/sse)
.\.venv\Scripts\public-fiscal-demo.exe --data-dir data --port 7860
```

See [`docs/deployment-guide.md`](docs/deployment-guide.md) for the full $0-cost Hugging Face Dataset, Space, GitHub release, and Zenodo DOI workflow.

### 4. Reproducible Evaluation Suite (Phase 5)

```powershell
# Run the 42-case curated evaluation (offline baselines vs. Public Fiscal MCP-RAG)
.\.venv\Scripts\python.exe -m public_fiscal_mcp.evaluation.cli `
  --data-dir data `
  --eval-file evals/curated_questions.jsonl `
  --output-dir evals/results `
  --embedder sentence-transformers `
  --embedding-model BAAI/bge-small-en-v1.5
```

Latest verified results on **1,055 indexed federal chunks** ([full report](evals/results/EVALUATION_REPORT.md)):

| System | Citation Hit@k | Citation Precision | Groundedness | Abstention Acc. | Unsupported Ans. | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vanilla_bm25` | 100.0% | 48.8% | 99.5% | 81.0% | 100.0% | 8.88 ms |
| `vanilla_dense` | 91.2% | 49.4% | 96.6% | 81.0% | 100.0% | 8.47 ms |
| `public_fiscal_mcp_rag` | **97.1%** | **62.9%** | **96.6%** | **97.6%** | **0.0%** | **7.70 ms** |

### Quality Checks

```powershell
.\.venv\Scripts\ruff.exe check src tests
.\.venv\Scripts\mypy.exe src
.\.venv\Scripts\pytest.exe -v
```

Raw federal downloads (`data/corpus/raw/`) and processed JSONL/index artifacts (`data/processed/`) are git-ignored; only the reproducible scripts, schemas, offline test fixtures, `MANIFEST.md`, and `manifest.json` are versioned.

## Roadmap

| Phase | Deliverable | Status |
| :--- | :--- | :--- |
| **Phase 1** | Repository bootstrap, Pydantic v2 hierarchical schemas, `2 CFR Part 200` / `GAO Green Book` / `IPEDS GASB` parsers, `MANIFEST.md`, offline tests | Completed |
| **Phase 2** | Hybrid retrieval (BM25 + dense embeddings + RRF), strict metadata filters, citation-grounded answer engine with explicit abstention | Completed |
| **Phase 3** | Decoupled LLM-free MCP tool layer + official Python MCP SDK server (`Streamable HTTP` + `stdio`) with per-IP rate limiting + [connection guide](docs/mcp-connection-guide.md) | Completed |
| **Phase 4** | Public Hugging Face Dataset packager + free Gradio ZeroGPU Space (`mcp_server=True`) + GitHub release / Zenodo DOI metadata + [deployment guide](docs/deployment-guide.md) | Completed |
| **Phase 5** | Lean 42-case evaluation suite (`evals/`), reproducible CLI runner, empirical report ([results](evals/results/EVALUATION_REPORT.md)), and scientific manuscript draft | Completed (draft in WIP) |

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
