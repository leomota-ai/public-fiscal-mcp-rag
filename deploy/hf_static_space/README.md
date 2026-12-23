---
title: Public Fiscal MCP-RAG
emoji: "\U0001F3DB"
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: U.S. federal fiscal governance RAG & MCP knowledge hub
---

# Public Fiscal MCP-RAG (Static Web Demo)

Free, zero-cost, citation-grounded browser search over **1,055 indexed U.S. federal public-domain
chunks (`17 U.S.C. § 105`)** for public higher-education and federal fiscal governance:

- **2 CFR Part 200** — OMB Uniform Guidance (`2026-12-18`, 779 chunks)
- **GAO Green Book** — Standards for Internal Control (`GAO-25-107721`, 131 chunks)
- **NCES IPEDS Finance (GASB F1A)** — Public Institutions Data Dictionary (`FY2023-F1A`, 145 chunks)

## Related Resources

- **Hugging Face Dataset:** https://huggingface.co/datasets/leomota-ai/public-fiscal-corpus
- **Source Code & MCP Server (`stdio` / Streamable HTTP):** https://github.com/leomota-ai/public-fiscal-mcp-rag

This static demo runs client-side BM25 search, exact CFR section and IPEDS variable lookups,
cross-reference resolution, side-by-side rule comparison, and explicit abstention directly in the
browser with zero server cost. For hybrid BM25 + FAISS (`BAAI/bge-small-en-v1.5`) retrieval and
pluggable MCP tool integration, run `public-fiscal-mcp` from the GitHub repository.

> **Disclaimer:** Research and human-in-the-loop fiscal governance decision-support tool. Does not
> constitute legal, accounting, audit, or official OMB, GAO, NCES, or NIST guidance.
