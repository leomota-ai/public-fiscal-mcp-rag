"""Gradio web demo and remote MCP server interface for Public Fiscal MCP-RAG.

Runs at $0 server LLM cost:
- Default **extractive** mode returns verbatim federal excerpts with verified citations.
- Optional **BYOK / Hugging Face Token** mode synthesizes grounded prose through
  :class:`AnswerEngine` without storing or logging any user credentials.
- Launching with ``mcp_server=True`` exposes the 5 typed MCP tools at
  ``/gradio_api/mcp/sse`` reusing :class:`FiscalMCPService`.
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import gradio as gr

from public_fiscal_mcp.corpus.manifest import load_manifest
from public_fiscal_mcp.demo.formatting import (
    format_cfr_result,
    format_compare_result,
    format_grounded_answer,
    format_ipeds_result,
    format_search_result,
    format_sources_markdown,
)
from public_fiscal_mcp.engine.answer_engine import AnswerEngine
from public_fiscal_mcp.engine.providers import (
    ExtractiveFallbackProvider,
    HuggingFaceInferenceProvider,
    LLMProvider,
    OpenAICompatibleProvider,
)
from public_fiscal_mcp.mcp_server.tools import FiscalMCPService, load_service_from_data_dir
from public_fiscal_mcp.retrieval.embeddings import (
    Embedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
)
from public_fiscal_mcp.retrieval.filters import MetadataFilter
from public_fiscal_mcp.retrieval.hybrid import HybridRetriever, load_corpus_chunks
from public_fiscal_mcp.schemas import CorpusModule, GroundedAnswer, SourceDocumentId

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

SynthesisMode = Literal["extractive", "huggingface", "openai-compatible"]
EmbedderKind = Literal["hashing", "sentence-transformers"]

DEFAULT_HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_OPENAI_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OPENAI_MODEL = "llama3.1:8b"

HEADER_MARKDOWN = """
# Public Fiscal MCP-RAG

**Domain-Authoritative U.S. Public Higher-Education & Federal Fiscal Governance Knowledge Hub**

`17 U.S.C. § 105 Public Domain` &nbsp;·&nbsp; `Zero Server LLM Cost` &nbsp;·&nbsp; `Citation-Grounded + Explicit Abstention`

> **Disclaimer (Human-in-the-Loop):** Research and fiscal governance decision-support tool.
> It does **not** constitute legal, accounting, audit, or official OMB, GAO, NCES, or NIST guidance.
> Always verify citations against the authoritative federal publication URL linked in each result.
"""

MCP_SNIPPETS_MARKDOWN = """
### Connect an MCP Client to This Space

When hosted on Hugging Face Spaces with `mcp_server=True`, the 5 typed tools are exposed at:

```text
https://<your-space-subdomain>.hf.space/gradio_api/mcp/sse
```

#### Claude Desktop (`claude_desktop_config.json`) / Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "public-fiscal-mcp-rag": {
      "url": "https://<your-space-subdomain>.hf.space/gradio_api/mcp/sse"
    }
  }
}
```

#### Antigravity (`mcp_config.json`)

```json
{
  "mcpServers": {
    "public-fiscal-mcp-rag": {
      "serverUrl": "https://<your-space-subdomain>.hf.space/gradio_api/mcp/sse"
    }
  }
}
```

Exposed MCP tools: `search_fiscal_guidance`, `lookup_cfr_section`, `lookup_ipeds_definition`, `compare_rules`, `list_corpus_sources`.
"""


def _maybe_gpu(func: F) -> F:
    """Apply ``spaces.GPU`` when running inside a Hugging Face ZeroGPU Space."""
    if not os.getenv("SPACE_ID"):
        return func
    try:
        import spaces

        decorated: F = spaces.GPU(func)
        return decorated
    except Exception:
        return func


def _build_embedder(
    embedder_kind: EmbedderKind,
    embedding_model: str,
) -> Embedder:
    if embedder_kind == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(model_name=embedding_model)
        except Exception as exc:
            logger.warning(
                "Could not initialize SentenceTransformerEmbedder (%s); falling back to HashingEmbedder.",
                exc,
            )
            return HashingEmbedder()
    return HashingEmbedder()


def _load_service_from_snapshot(
    snapshot_dir: Path,
    *,
    embedder_kind: EmbedderKind,
    embedding_model: str,
) -> FiscalMCPService:
    processed_dir = snapshot_dir / "processed"
    chunks = load_corpus_chunks(processed_dir)
    manifest_candidates = (
        snapshot_dir / "corpus" / "manifest.json",
        snapshot_dir / "manifest.json",
    )
    manifest = None
    for candidate in manifest_candidates:
        if candidate.exists():
            manifest = load_manifest(candidate)
            break
    embedder = _build_embedder(embedder_kind, embedding_model)
    retriever = HybridRetriever(chunks, embedder=embedder)
    return FiscalMCPService(retriever, manifest=manifest)


def load_demo_service(
    *,
    data_dir: Path | None = None,
    hf_dataset_repo: str | None = None,
    embedder_kind: EmbedderKind | None = None,
    embedding_model: str | None = None,
) -> FiscalMCPService:
    """Load :class:`FiscalMCPService` from a local ``data/`` dir or a Hugging Face Dataset repo."""
    resolved_data_dir = data_dir or Path(os.getenv("FISCAL_DATA_DIR", "data"))
    resolved_hf_repo = hf_dataset_repo or os.getenv("FISCAL_HF_DATASET_REPO") or None
    env_embedder = os.getenv("FISCAL_EMBEDDER", "sentence-transformers").strip().lower()
    resolved_embedder: EmbedderKind = embedder_kind or (
        "hashing" if env_embedder == "hashing" else "sentence-transformers"
    )
    resolved_model = embedding_model or os.getenv("FISCAL_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    processed_dir = resolved_data_dir / "processed"
    if processed_dir.is_dir() and any(processed_dir.glob("*.jsonl")):
        return load_service_from_data_dir(
            resolved_data_dir,
            embedder_kind=resolved_embedder,
            embedding_model=resolved_model,
        )

    if resolved_hf_repo:
        from huggingface_hub import snapshot_download

        logger.info("Downloading dataset snapshot from Hugging Face Hub: %s", resolved_hf_repo)
        snapshot_path = Path(
            snapshot_download(repo_id=resolved_hf_repo, repo_type="dataset")
        )
        return _load_service_from_snapshot(
            snapshot_path,
            embedder_kind=resolved_embedder,
            embedding_model=resolved_model,
        )

    raise FileNotFoundError(
        f"No processed JSONL files found under '{processed_dir}' and no "
        "FISCAL_HF_DATASET_REPO was configured. Run Phase 1 fetch or set --hf-dataset-repo."
    )


def _parse_optional_module(raw: str | None) -> CorpusModule | None:
    if raw is None or not raw.strip() or raw.strip().lower() == "all":
        return None
    return CorpusModule(raw.strip().lower())


def _parse_optional_source(raw: str | None) -> SourceDocumentId | None:
    if raw is None or not raw.strip() or raw.strip().lower() == "all":
        return None
    return SourceDocumentId(raw.strip().lower())


def _parse_optional_int(raw: int | float | str | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        return int(cleaned)
    return int(raw)


def _resolve_provider(
    synthesis_mode: SynthesisMode,
    *,
    api_token: str | None,
    model_name: str | None,
    base_url: str | None,
    oauth_token: str | None,
) -> LLMProvider:
    if synthesis_mode == "extractive":
        return ExtractiveFallbackProvider()

    if synthesis_mode == "huggingface":
        effective_token = (api_token or "").strip() or (oauth_token or "").strip()
        if not effective_token:
            raise ValueError(
                "Hugging Face synthesis mode requires your own HF API token (BYOK) "
                "or a Hugging Face OAuth session. Switch to 'extractive' for free zero-token use."
            )
        chosen_model = (model_name or "").strip() or DEFAULT_HF_MODEL
        return HuggingFaceInferenceProvider(model=chosen_model, api_key=effective_token)

    if synthesis_mode == "openai-compatible":
        chosen_base_url = (base_url or "").strip() or DEFAULT_OPENAI_BASE_URL
        chosen_model = (model_name or "").strip() or DEFAULT_OPENAI_MODEL
        cleaned_key = (api_token or "").strip() or None
        return OpenAICompatibleProvider(
            base_url=chosen_base_url,
            model=chosen_model,
            api_key=cleaned_key,
        )

    raise ValueError(f"Unsupported synthesis mode: {synthesis_mode!r}")


def run_grounded_query(
    service: FiscalMCPService,
    query: str,
    *,
    module: str | None = None,
    source_doc: str | None = None,
    gasb_only: bool = False,
    fiscal_year: int | None = None,
    top_k: int = 5,
    synthesis_mode: SynthesisMode = "extractive",
    api_token: str | None = None,
    model_name: str | None = None,
    base_url: str | None = None,
    oauth_token: str | None = None,
    provider_override: LLMProvider | None = None,
) -> GroundedAnswer:
    """Execute a citation-grounded query through :class:`AnswerEngine`."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Please enter a fiscal governance question before running a search.")

    parsed_module = _parse_optional_module(module)
    parsed_source = _parse_optional_source(source_doc)
    has_filter = any(
        val is not None
        for val in (parsed_module, parsed_source, True if gasb_only else None, fiscal_year)
    )
    active_filter = (
        MetadataFilter(
            module=parsed_module,
            source_doc=parsed_source,
            gasb_applicable=True if gasb_only else None,
            fiscal_year=fiscal_year,
        )
        if has_filter
        else None
    )

    provider = provider_override or _resolve_provider(
        synthesis_mode,
        api_token=api_token,
        model_name=model_name,
        base_url=base_url,
        oauth_token=oauth_token,
    )
    engine = AnswerEngine(service.retriever, provider=provider)
    safe_top_k = max(1, min(20, top_k))
    return engine.answer(cleaned_query, filters=active_filter, top_k=safe_top_k)


def _register_mcp_api(service: FiscalMCPService) -> None:
    """Expose the 5 typed MCP tools via ``gr.api`` so ``mcp_server=True`` mirrors FastMCP."""

    def mcp_search_fiscal_guidance(
        query: str,
        module: str = "",
        source_doc: str = "",
        gasb_only: bool = False,
        fiscal_year: int = 0,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search U.S. federal public-domain fiscal governance sources with strict metadata filters.

        Args:
            query: Natural-language compliance or higher-education finance question.
            module: Optional domain module filter ('compliance' or 'higher_ed').
            source_doc: Optional source filter ('2_cfr_part_200', 'gao_green_book', 'ipeds_finance_gasb', 'ipeds_glossary').
            gasb_only: Restrict results to GASB-applicable passages for public institutions.
            fiscal_year: Optional fiscal year filter (0 means any year).
            top_k: Maximum passages to retrieve (1-20).
        """
        result = service.search_fiscal_guidance(
            query,
            module=module or None,
            source_doc=source_doc or None,
            gasb_only=True if gasb_only else None,
            fiscal_year=fiscal_year if fiscal_year > 0 else None,
            top_k=top_k,
        )
        return result.model_dump(mode="json")

    def mcp_lookup_cfr_section(
        section_id: str,
        include_cross_references: bool = True,
    ) -> dict[str, Any]:
        """Exact lookup for a 2 CFR Part 200 (OMB Uniform Guidance) section or subsection.

        Args:
            section_id: Section identifier such as '2 CFR 200.414(f)' or '200.303'.
            include_cross_references: Whether to resolve referenced CFR sections.
        """
        result = service.lookup_cfr_section(
            section_id,
            include_cross_references=include_cross_references,
        )
        return result.model_dump(mode="json")

    def mcp_lookup_ipeds_definition(
        variable_or_term: str,
        fiscal_year: int = 0,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Look up an NCES IPEDS Finance (GASB) variable code or higher-education term.

        Args:
            variable_or_term: IPEDS variable code (e.g. 'F1A01') or definition search term.
            fiscal_year: Optional fiscal year filter (0 means any year).
            top_k: Maximum matching definitions to return (1-20).
        """
        result = service.lookup_ipeds_definition(
            variable_or_term,
            fiscal_year=fiscal_year if fiscal_year > 0 else None,
            top_k=top_k,
        )
        return result.model_dump(mode="json")

    def mcp_compare_rules(
        topic: str,
        source_a: str,
        source_b: str,
        fiscal_year_a: int = 0,
        fiscal_year_b: int = 0,
        top_k_per_side: int = 3,
    ) -> dict[str, Any]:
        """Compare official federal evidence side-by-side across two sources or fiscal years.

        Args:
            topic: Regulatory or accounting topic to compare.
            source_a: First source document identifier (e.g. '2_cfr_part_200').
            source_b: Second source document identifier (e.g. 'gao_green_book').
            fiscal_year_a: Optional fiscal year filter for source A (0 means any year).
            fiscal_year_b: Optional fiscal year filter for source B (0 means any year).
            top_k_per_side: Maximum passages retrieved per side (1-10).
        """
        result = service.compare_rules(
            topic,
            source_a,
            source_b,
            fiscal_year_a=fiscal_year_a if fiscal_year_a > 0 else None,
            fiscal_year_b=fiscal_year_b if fiscal_year_b > 0 else None,
            top_k_per_side=top_k_per_side,
        )
        return result.model_dump(mode="json")

    def mcp_list_corpus_sources() -> dict[str, Any]:
        """List every indexed U.S. federal public-domain source (17 U.S.C. § 105) with provenance metadata."""
        return service.list_corpus_sources().model_dump(mode="json")

    gr.api(mcp_search_fiscal_guidance, api_name="search_fiscal_guidance")  # type: ignore[attr-defined]
    gr.api(mcp_lookup_cfr_section, api_name="lookup_cfr_section")  # type: ignore[attr-defined]
    gr.api(mcp_lookup_ipeds_definition, api_name="lookup_ipeds_definition")  # type: ignore[attr-defined]
    gr.api(mcp_compare_rules, api_name="compare_rules")  # type: ignore[attr-defined]
    gr.api(mcp_list_corpus_sources, api_name="list_corpus_sources")  # type: ignore[attr-defined]


def build_demo(service: FiscalMCPService) -> gr.Blocks:
    """Build the Gradio Blocks application wired to ``service`` and exposing MCP tools."""
    module_choices = ["all", *[m.value for m in CorpusModule]]
    source_choices = ["all", *[s.value for s in SourceDocumentId]]
    compare_source_choices = [s.value for s in SourceDocumentId]

    @_maybe_gpu
    def _handle_ask(
        query: str,
        module: str,
        source_doc: str,
        gasb_only: bool,
        fiscal_year_raw: str,
        top_k: float,
        synthesis_mode: str,
        api_token: str,
        model_name: str,
        base_url: str,
    ) -> tuple[str, dict[str, Any]]:
        try:
            fy = _parse_optional_int(fiscal_year_raw)
            mode: SynthesisMode = (
                "huggingface"
                if synthesis_mode == "huggingface"
                else "openai-compatible"
                if synthesis_mode == "openai-compatible"
                else "extractive"
            )
            answer = run_grounded_query(
                service,
                query,
                module=None if module == "all" else module,
                source_doc=None if source_doc == "all" else source_doc,
                gasb_only=gasb_only,
                fiscal_year=fy,
                top_k=int(top_k),
                synthesis_mode=mode,
                api_token=api_token or None,
                model_name=model_name or None,
                base_url=base_url or None,
            )
            return format_grounded_answer(answer), answer.model_dump(mode="json")
        except Exception as exc:
            return f"**Error:** {exc}", {"error": str(exc)}

    def _handle_search_raw(
        query: str,
        module: str,
        source_doc: str,
        gasb_only: bool,
        fiscal_year_raw: str,
        top_k: float,
    ) -> tuple[str, dict[str, Any]]:
        try:
            fy = _parse_optional_int(fiscal_year_raw)
            result = service.search_fiscal_guidance(
                query,
                module=None if module == "all" else module,
                source_doc=None if source_doc == "all" else source_doc,
                gasb_only=True if gasb_only else None,
                fiscal_year=fy,
                top_k=int(top_k),
            )
            return format_search_result(result), result.model_dump(mode="json")
        except Exception as exc:
            return f"**Error:** {exc}", {"error": str(exc)}

    def _handle_cfr(section_id: str, include_refs: bool) -> tuple[str, dict[str, Any]]:
        try:
            result = service.lookup_cfr_section(
                section_id,
                include_cross_references=include_refs,
            )
            return format_cfr_result(result), result.model_dump(mode="json")
        except Exception as exc:
            return f"**Error:** {exc}", {"error": str(exc)}

    def _handle_ipeds(
        term: str,
        fiscal_year_raw: str,
        top_k: float,
    ) -> tuple[str, dict[str, Any]]:
        try:
            fy = _parse_optional_int(fiscal_year_raw)
            result = service.lookup_ipeds_definition(
                term,
                fiscal_year=fy,
                top_k=int(top_k),
            )
            return format_ipeds_result(result), result.model_dump(mode="json")
        except Exception as exc:
            return f"**Error:** {exc}", {"error": str(exc)}

    def _handle_compare(
        topic: str,
        source_a: str,
        source_b: str,
        fy_a_raw: str,
        fy_b_raw: str,
        top_k_per_side: float,
    ) -> tuple[str, dict[str, Any]]:
        try:
            result = service.compare_rules(
                topic,
                source_a,
                source_b,
                fiscal_year_a=_parse_optional_int(fy_a_raw),
                fiscal_year_b=_parse_optional_int(fy_b_raw),
                top_k_per_side=int(top_k_per_side),
            )
            return format_compare_result(result), result.model_dump(mode="json")
        except Exception as exc:
            return f"**Error:** {exc}", {"error": str(exc)}

    def _handle_sources() -> tuple[str, dict[str, Any]]:
        sources = service.list_corpus_sources()
        return format_sources_markdown(sources), sources.model_dump(mode="json")

    initial_sources_md = format_sources_markdown(service.list_corpus_sources())

    with gr.Blocks(title="Public Fiscal MCP-RAG") as demo:
        gr.Markdown(HEADER_MARKDOWN)

        with gr.Tabs():
            with gr.Tab("Ask & Search Guidance"):
                query_box = gr.Textbox(
                    label="Fiscal Governance Question",
                    placeholder="e.g., What is the de minimis indirect cost rate under 2 CFR 200.414(f)?",
                    lines=2,
                )
                with gr.Row():
                    module_dd = gr.Dropdown(
                        choices=module_choices,
                        value="all",
                        label="Module Filter",
                    )
                    source_dd = gr.Dropdown(
                        choices=source_choices,
                        value="all",
                        label="Source Filter",
                    )
                    fy_box = gr.Textbox(
                        label="Fiscal Year (optional)",
                        placeholder="e.g., 2023",
                    )
                    gasb_chk = gr.Checkbox(label="GASB Only", value=False)
                    topk_slider = gr.Slider(
                        minimum=1,
                        maximum=15,
                        step=1,
                        value=5,
                        label="Top-K Passages",
                    )

                with gr.Accordion(
                    "Optional LLM Synthesis (Zero Server Cost — BYOK / HF Token)",
                    open=False,
                ):
                    synthesis_radio = gr.Radio(
                        choices=["extractive", "huggingface", "openai-compatible"],
                        value="extractive",
                        label="Synthesis Mode",
                    )
                    with gr.Row():
                        token_box = gr.Textbox(
                            label="API Token / HF Token (never logged or stored)",
                            type="password",
                            placeholder="Optional — leave blank for free extractive mode",
                        )
                        model_box = gr.Textbox(
                            label="Model Name (optional)",
                            placeholder=f"{DEFAULT_HF_MODEL} or {DEFAULT_OPENAI_MODEL}",
                        )
                        base_url_box = gr.Textbox(
                            label="OpenAI-Compatible Base URL (optional)",
                            placeholder=DEFAULT_OPENAI_BASE_URL,
                        )

                with gr.Row():
                    ask_btn = gr.Button("Ask (Grounded Answer)", variant="primary")
                    search_btn = gr.Button("Retrieve Passages Only")

                ask_md = gr.Markdown(label="Grounded Output")
                with gr.Accordion("Structured JSON Output", open=False):
                    ask_json = gr.JSON(label="JSON Payload")

                gr.Examples(
                    examples=[
                        [
                            "What is the de minimis indirect cost rate under 2 CFR 200.414(f)?",
                            "compliance",
                            "2_cfr_part_200",
                            False,
                            "",
                            5,
                        ],
                        [
                            "What are control activities in the GAO Green Book?",
                            "compliance",
                            "gao_green_book",
                            False,
                            "",
                            5,
                        ],
                        [
                            "What does IPEDS Finance GASB variable F1A01 measure?",
                            "higher_ed",
                            "ipeds_finance_gasb",
                            True,
                            "2023",
                            5,
                        ],
                        [
                            "What is the current cryptocurrency capital gains tax rate in Brazil?",
                            "all",
                            "all",
                            False,
                            "",
                            5,
                        ],
                    ],
                    inputs=[query_box, module_dd, source_dd, gasb_chk, fy_box, topk_slider],
                )

                ask_btn.click(
                    fn=_handle_ask,
                    inputs=[
                        query_box,
                        module_dd,
                        source_dd,
                        gasb_chk,
                        fy_box,
                        topk_slider,
                        synthesis_radio,
                        token_box,
                        model_box,
                        base_url_box,
                    ],
                    outputs=[ask_md, ask_json],
                )
                search_btn.click(
                    fn=_handle_search_raw,
                    inputs=[query_box, module_dd, source_dd, gasb_chk, fy_box, topk_slider],
                    outputs=[ask_md, ask_json],
                )

            with gr.Tab("Exact CFR & IPEDS Lookup"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 2 CFR Part 200 Exact Lookup")
                        cfr_box = gr.Textbox(
                            label="CFR Section ID",
                            value="2 CFR 200.414(f)",
                        )
                        cfr_refs_chk = gr.Checkbox(
                            label="Include resolved cross-references",
                            value=True,
                        )
                        cfr_btn = gr.Button("Lookup CFR Section", variant="primary")
                        cfr_md = gr.Markdown()
                        with gr.Accordion("CFR JSON", open=False):
                            cfr_json = gr.JSON()

                    with gr.Column():
                        gr.Markdown("### IPEDS Finance (GASB) Lookup")
                        ipeds_box = gr.Textbox(
                            label="Variable Code or Term",
                            value="F1A01",
                        )
                        ipeds_fy_box = gr.Textbox(
                            label="Fiscal Year (optional)",
                            placeholder="e.g., 2023",
                        )
                        ipeds_topk = gr.Slider(
                            minimum=1,
                            maximum=15,
                            step=1,
                            value=5,
                            label="Top-K Definitions",
                        )
                        ipeds_btn = gr.Button("Lookup IPEDS Definition", variant="primary")
                        ipeds_md = gr.Markdown()
                        with gr.Accordion("IPEDS JSON", open=False):
                            ipeds_json = gr.JSON()

                cfr_btn.click(
                    fn=_handle_cfr,
                    inputs=[cfr_box, cfr_refs_chk],
                    outputs=[cfr_md, cfr_json],
                )
                ipeds_btn.click(
                    fn=_handle_ipeds,
                    inputs=[ipeds_box, ipeds_fy_box, ipeds_topk],
                    outputs=[ipeds_md, ipeds_json],
                )

            with gr.Tab("Compare Rules"):
                topic_box = gr.Textbox(
                    label="Comparison Topic",
                    value="internal control and monitoring",
                )
                with gr.Row():
                    src_a_dd = gr.Dropdown(
                        choices=compare_source_choices,
                        value=SourceDocumentId.CFR_2_PART_200.value,
                        label="Source A",
                    )
                    fy_a_box = gr.Textbox(label="Fiscal Year A (optional)")
                    src_b_dd = gr.Dropdown(
                        choices=compare_source_choices,
                        value=SourceDocumentId.GAO_GREEN_BOOK.value,
                        label="Source B",
                    )
                    fy_b_box = gr.Textbox(label="Fiscal Year B (optional)")
                    cmp_topk = gr.Slider(
                        minimum=1,
                        maximum=10,
                        step=1,
                        value=3,
                        label="Top-K per Side",
                    )
                cmp_btn = gr.Button("Compare Side-by-Side", variant="primary")
                cmp_md = gr.Markdown()
                with gr.Accordion("Comparison JSON", open=False):
                    cmp_json = gr.JSON()

                cmp_btn.click(
                    fn=_handle_compare,
                    inputs=[topic_box, src_a_dd, src_b_dd, fy_a_box, fy_b_box, cmp_topk],
                    outputs=[cmp_md, cmp_json],
                )

            with gr.Tab("Corpus Provenance & MCP Connection"):
                sources_md = gr.Markdown(value=initial_sources_md)
                refresh_btn = gr.Button("Refresh Manifest Summary")
                with gr.Accordion("Manifest JSON", open=False):
                    sources_json = gr.JSON()
                gr.Markdown(MCP_SNIPPETS_MARKDOWN)

                refresh_btn.click(
                    fn=_handle_sources,
                    inputs=[],
                    outputs=[sources_md, sources_json],
                )

        _register_mcp_api(service)

    return cast(gr.Blocks, demo)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="public-fiscal-demo",
        description="Launch the Public Fiscal MCP-RAG Gradio web demo and remote MCP server.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Local directory with processed/ JSONL files and corpus/manifest.json.",
    )
    parser.add_argument(
        "--hf-dataset-repo",
        default=None,
        help="Optional Hugging Face dataset repo ID to download if local data/ is absent.",
    )
    parser.add_argument(
        "--embedder",
        choices=("hashing", "sentence-transformers"),
        default=None,
        help="Dense embedding backend (default: sentence-transformers with hashing fallback).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for the Gradio server (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for the Gradio server (default: 7860).",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Disable Gradio's built-in MCP server endpoint (/gradio_api/mcp/sse).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a temporary public Gradio share link.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``public-fiscal-demo``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    embedder_arg: EmbedderKind | None = args.embedder
    service = load_demo_service(
        data_dir=args.data_dir,
        hf_dataset_repo=args.hf_dataset_repo,
        embedder_kind=embedder_arg,
    )
    demo = build_demo(service)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        mcp_server=not args.no_mcp,
        share=args.share,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
