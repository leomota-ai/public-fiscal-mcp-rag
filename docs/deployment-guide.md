# Zero-Cost Public Deployment Guide (Phase 4)

This guide walks through publishing **Public Fiscal MCP-RAG** at **$0 server cost** using:

1. **Hugging Face Dataset** (public-domain federal corpus JSONL + manifest + SHA-256 checksums)
2. **Hugging Face Space** (free Gradio UI + remote MCP server endpoint at `/gradio_api/mcp/sse`)
3. **GitHub Release + Zenodo DOI** (citable archival snapshot for `CITATION.cff`)

> **Disclaimer (Human-in-the-Loop):** All indexed corpus records are U.S. federal government
> public-domain works under `17 U.S.C. § 105`. No proprietary or copyrighted third-party
> manuals are published. The hosted demo and MCP endpoints do **not** provide legal,
> accounting, audit, or official OMB, GAO, NCES, or NIST guidance.

---

## 1. Export, Verify, and Publish the Hugging Face Dataset

Build and verify the reproducible export bundle locally from your Phase 1 `data/` directory:

```powershell
.\.venv\Scripts\public-fiscal-corpus.exe export-hf-dataset `
  --data-dir data `
  --output-dir dist/hf-dataset `
  --repo-id <your-username>/public-fiscal-corpus
```

The command produces and SHA-256 verifies:

- `dist/hf-dataset/processed/*.jsonl` (validated `RegulatoryChunk` records)
- `dist/hf-dataset/manifest.json` & `dist/hf-dataset/MANIFEST.md`
- `dist/hf-dataset/README.md` (Hugging Face Dataset Card YAML + provenance tables)
- `dist/hf-dataset/SHA256SUMS.txt`

To upload to Hugging Face Hub (after `huggingface-cli login` or setting `HF_TOKEN`):

```powershell
.\.venv\Scripts\public-fiscal-corpus.exe export-hf-dataset `
  --data-dir data `
  --output-dir dist/hf-dataset `
  --repo-id <your-username>/public-fiscal-corpus `
  --push
```

---

## 2. Deploy the Gradio ZeroGPU / CPU-Basic Space

The deployment bundle lives in `deploy/hf_space/`:

- `deploy/hf_space/README.md` — Hugging Face Space YAML frontmatter (`sdk: gradio`, `app_file: app.py`)
- `deploy/hf_space/app.py` — Thin entrypoint calling `load_demo_service()` and `build_demo(service).launch(mcp_server=True)`
- `deploy/hf_space/requirements.txt` — Space Python dependencies

### Steps

1. Create a new **Gradio** Space on Hugging Face (select **CPU basic** free tier, or **ZeroGPU** if available on your account).
2. Copy the files from `deploy/hf_space/` (plus the `public-fiscal-mcp-rag` package install line in `requirements.txt` pointing to your GitHub release tag or wheel) into the Space repository.
3. Configure the Space **Environment Variable** (not a secret):
   - `FISCAL_HF_DATASET_REPO=<your-username>/public-fiscal-corpus`
   - Optional: `FISCAL_EMBEDDER=sentence-transformers` (default) or `hashing` for ultra-low memory.
4. Once the Space builds, verify:
   - Web UI loads cleanly with all 4 tabs (`Ask & Search Guidance`, `Exact CFR & IPEDS Lookup`, `Compare Rules`, `Corpus Provenance & MCP Connection`).
   - Remote MCP SSE endpoint is reachable at:
     ```text
     https://<your-space-subdomain>.hf.space/gradio_api/mcp/sse
     ```
5. Users run **Extractive mode** for free with zero server LLM cost, or supply their own **HF Token / OpenAI-compatible API key (BYOK)** in the browser accordion (never logged or persisted).

### Local Preview of the Gradio Demo

```powershell
.\.venv\Scripts\public-fiscal-demo.exe --data-dir data --host 127.0.0.1 --port 7860
```

---

## 3. Publish GitHub Release & Mint Zenodo DOI

1. Ensure the repository passes all checks locally:
   ```powershell
   .\.venv\Scripts\ruff.exe check src tests
   .\.venv\Scripts\mypy.exe src
   .\.venv\Scripts\pytest.exe -v
   ```
2. Push your repository to GitHub (confirm `private/`, `.env`, `data/corpus/raw/`, and `data/processed/` remain git-ignored).
3. In [Zenodo](https://zenodo.org/), link your GitHub account under **Settings → GitHub** and toggle the repository **ON**.
4. On GitHub, create a release tagged **`v0.1.0`** matching `pyproject.toml`, `CITATION.cff`, and `.zenodo.json`.
5. Zenodo automatically archives the release using `.zenodo.json` and mints a permanent DOI.
6. Record the minted DOI and public GitHub repository URL in `CITATION.cff`, `README.md`, and the Hugging Face Dataset card.
