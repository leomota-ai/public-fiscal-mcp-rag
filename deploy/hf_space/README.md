---
title: Public Fiscal MCP-RAG
emoji: "\U0001F3DB"
colorFrom: blue
colorTo: slate
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
suggested_hardware: cpu-basic
license: apache-2.0
short_description: U.S. federal fiscal governance RAG & remote MCP server
---

# Public Fiscal MCP-RAG

Free, citation-grounded knowledge hub for **U.S. public higher-education and federal fiscal
governance**, backed exclusively by **U.S. federal public-domain works (`17 U.S.C. § 105`)**:

- **2 CFR Part 200** (OMB Uniform Guidance)
- **GAO Green Book** (*Standards for Internal Control in the Federal Government*)
- **NCES IPEDS Finance (GASB)** data dictionary

## Zero Server LLM Cost

- **Extractive mode** (default) returns verbatim federal excerpts with verified citations at zero API cost.
- **Optional BYOK / HF Token mode** lets users bring their own token for prose synthesis; tokens are never logged or stored.
- **Remote MCP Server (`mcp_server=True`)** is available at:
  `https://leomota-ai-public-fiscal-mcp-rag.hf.space/gradio_api/mcp/sse`

## Space Configuration

Set the following Space environment variable (not a secret) to load the published dataset:

```text
FISCAL_HF_DATASET_REPO=leomota-ai/public-fiscal-corpus
```

Optionally switch to ZeroGPU hardware on Hugging Face Spaces; `app.py` automatically wraps query execution with `@spaces.GPU` when `SPACE_ID` is present and `spaces` is installed.

> **Disclaimer:** Research and human-in-the-loop governance support tool. Does not constitute legal, accounting, audit, or official agency guidance.
