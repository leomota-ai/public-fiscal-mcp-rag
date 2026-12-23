# MCP Server Connection Guide

This guide explains how to connect **Claude Desktop**, **Cursor**, **Antigravity**, or any Model Context Protocol (MCP) client to **Public Fiscal MCP-RAG**.

> **Disclaimer (Human-in-the-Loop):** Public Fiscal MCP-RAG is a research and fiscal governance decision-support tool. It does **not** constitute legal, accounting, audit, or official OMB, GAO, NCES, or NIST guidance. Always verify citations against the authoritative U.S. federal publication URL returned in each tool output (`17 U.S.C. § 105`).

## Zero-Server-LLM-Cost Architecture

The MCP server is **LLM-free**: it executes only hierarchical hybrid retrieval (BM25 + dense embeddings + Reciprocal Rank Fusion), strict metadata filtering, exact citation building, cross-reference resolution, and explicit abstention checks.

- **Your MCP client synthesizes answers** using your own LLM plan or API key.
- **No LLM tokens are consumed server-side**, enabling free public hosting on Hugging Face Spaces (**Gradio SDK + ZeroGPU**) while letting heavy users scale on their own side.

## Option 1 — Connect to a Remote Hosted Endpoint (Recommended)

Once the Hugging Face Space (Phase 4) or a self-hosted Streamable HTTP deployment is running, point your MCP client to the remote URL.

- **Streamable HTTP server (`public-fiscal-mcp`):** `https://<your-host>/mcp` (health check: `GET /health`)
- **Gradio ZeroGPU Space (`mcp_server=True`):** `https://<your-space>.hf.space/gradio_api/mcp/sse`

### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "public-fiscal-mcp-rag": {
      "url": "https://<your-host>/mcp"
    }
  }
}
```

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "public-fiscal-mcp-rag": {
      "url": "https://<your-host>/mcp"
    }
  }
}
```

### Antigravity (`mcp_config.json`)

```json
{
  "mcpServers": {
    "public-fiscal-mcp-rag": {
      "serverUrl": "https://<your-host>/mcp"
    }
  }
}
```

## Option 2 — Run Locally (Offline Reproducibility)

For paper replication, CI checks, or fully offline use after building the Phase 1 corpus (`data/processed/`):

### Streamable HTTP (default)

```powershell
.\.venv\Scripts\public-fiscal-mcp.exe --transport streamable-http --data-dir data --host 127.0.0.1 --port 8000 --rate-limit 60
```

Set `--rate-limit 0` to disable per-IP rate limiting in trusted local environments.

### `stdio` Transport

```json
{
  "mcpServers": {
    "public-fiscal-mcp-rag": {
      "command": "path/to/.venv/Scripts/public-fiscal-mcp.exe",
      "args": ["--transport", "stdio", "--data-dir", "path/to/data"]
    }
  }
}
```

Pass `--embedder hashing` for ultra-fast deterministic startup without loading `sentence-transformers` weights.

## Exposed Tools

| Tool | Parameters | Purpose |
| :--- | :--- | :--- |
| `search_fiscal_guidance` | `query`, `module?`, `source_doc?`, `gasb_only?`, `fiscal_year?`, `top_k?` | Hybrid BM25 + dense search with strict metadata filters, exact citations, cross-reference resolution, and explicit abstention. |
| `lookup_cfr_section` | `section_id`, `include_cross_references?` | Exact lookup for a `2 CFR Part 200` section or subsection (e.g. `2 CFR 200.414(f)`). |
| `lookup_ipeds_definition` | `variable_or_term`, `fiscal_year?`, `top_k?` | Exact lookup for an IPEDS variable code (e.g. `F1A01`) with fallback to higher-education hybrid search. |
| `compare_rules` | `topic`, `source_a`, `source_b`, `fiscal_year_a?`, `fiscal_year_b?`, `top_k_per_side?` | Side-by-side federal evidence across two sources or two fiscal years of the same source. |
| `list_corpus_sources` | *(none)* | Full provenance manifest (version, issuing agency, effective date, chunk count, SHA-256, official URL). |

## Grounding & Abstention Policy

- Every passage includes a canonical citation label (for example `[2 CFR § 200.414(f)]`, `[GAO Green Book, Principle 10, p. 45]`, or `[IPEDS Finance Dictionary, GASB F1A, FY2023, F1A01]`).
- When retrieval scores or query content-term coverage fall below `AbstentionConfig` thresholds, tools return `status: "abstained"` with an explicit `abstention_reason` and empty `passages`/`citations`.
- Remote HTTP deployments apply a lightweight sliding-window per-IP rate limit (default: 60 requests/minute; `/health` is exempt). Exceeding the limit returns HTTP `429 Too Many Requests` with a `Retry-After` header.
