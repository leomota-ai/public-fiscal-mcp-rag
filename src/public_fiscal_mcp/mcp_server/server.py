"""Official Python MCP SDK server exposing Public Fiscal MCP-RAG tools.

Supports ``streamable-http`` (default, for remote/community hosting without
server-side LLM costs) and ``stdio`` (for local/offline reproducibility).
"""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import uvicorn
from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp

from public_fiscal_mcp.mcp_server.rate_limit import RateLimitMiddleware
from public_fiscal_mcp.mcp_server.tools import FiscalMCPService, load_service_from_data_dir

SERVER_NAME = "public-fiscal-mcp-rag"

SERVER_INSTRUCTIONS = (
    "Domain-authoritative U.S. public higher-education and federal fiscal governance "
    "knowledge server backed strictly by U.S. federal public-domain sources (17 U.S.C. § 105): "
    "2 CFR Part 200 (OMB Uniform Guidance), GAO Green Book, and NCES IPEDS Finance (GASB). "
    "Always preserve the exact bracketed citation labels returned by tools (e.g. "
    "[2 CFR § 200.414(f)]), never invent section numbers or variable codes, and respect "
    "status='abstained' responses when evidence is insufficient. Results are for research "
    "and human-in-the-loop governance support, not legal, accounting, or official agency guidance."
)

logger = logging.getLogger(__name__)


def create_mcp_server(
    service: FiscalMCPService,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    stateless_http: bool = True,
) -> FastMCP:
    """Create a :class:`FastMCP` server wired to ``service`` with all 5 typed tools."""
    mcp = FastMCP(
        SERVER_NAME,
        instructions=SERVER_INSTRUCTIONS,
        host=host,
        port=port,
        stateless_http=stateless_http,
    )

    @mcp.tool(
        name="search_fiscal_guidance",
        description=(
            "Search U.S. federal public-domain fiscal governance sources (2 CFR Part 200, "
            "GAO Green Book, IPEDS Finance GASB) using hybrid BM25 + dense retrieval with "
            "strict metadata filters, cross-reference resolution, and explicit abstention."
        ),
    )
    def search_fiscal_guidance(
        query: str,
        module: str | None = None,
        source_doc: str | None = None,
        gasb_only: bool | None = None,
        fiscal_year: int | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        result = service.search_fiscal_guidance(
            query,
            module=module,
            source_doc=source_doc,
            gasb_only=gasb_only,
            fiscal_year=fiscal_year,
            top_k=top_k,
        )
        return result.model_dump(mode="json")

    @mcp.tool(
        name="lookup_cfr_section",
        description=(
            "Exact lookup for a 2 CFR Part 200 (OMB Uniform Guidance) section or subsection "
            "(e.g. '2 CFR 200.414(f)', '200.303') with optional cross-reference resolution."
        ),
    )
    def lookup_cfr_section(
        section_id: str,
        include_cross_references: bool = True,
    ) -> dict[str, Any]:
        result = service.lookup_cfr_section(
            section_id,
            include_cross_references=include_cross_references,
        )
        return result.model_dump(mode="json")

    @mcp.tool(
        name="lookup_ipeds_definition",
        description=(
            "Look up an NCES IPEDS Finance (GASB) variable code exactly (e.g. 'F1A01') "
            "or search higher-education definitions and methodological notes."
        ),
    )
    def lookup_ipeds_definition(
        variable_or_term: str,
        fiscal_year: int | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        result = service.lookup_ipeds_definition(
            variable_or_term,
            fiscal_year=fiscal_year,
            top_k=top_k,
        )
        return result.model_dump(mode="json")

    @mcp.tool(
        name="compare_rules",
        description=(
            "Retrieve side-by-side official federal evidence for a topic across two sources "
            "(e.g. '2_cfr_part_200' vs 'gao_green_book') or across two fiscal years of the same source."
        ),
    )
    def compare_rules(
        topic: str,
        source_a: str,
        source_b: str,
        fiscal_year_a: int | None = None,
        fiscal_year_b: int | None = None,
        top_k_per_side: int = 3,
    ) -> dict[str, Any]:
        result = service.compare_rules(
            topic,
            source_a,
            source_b,
            fiscal_year_a=fiscal_year_a,
            fiscal_year_b=fiscal_year_b,
            top_k_per_side=top_k_per_side,
        )
        return result.model_dump(mode="json")

    @mcp.tool(
        name="list_corpus_sources",
        description=(
            "List every indexed U.S. federal public-domain source (17 U.S.C. § 105) with "
            "version, issuing agency, effective date, chunk count, SHA-256, and official URL."
        ),
    )
    def list_corpus_sources() -> dict[str, Any]:
        return service.list_corpus_sources().model_dump(mode="json")

    @mcp.custom_route("/health", methods=["GET"])  # type: ignore[untyped-decorator]
    async def health_check(_request: Request) -> JSONResponse:
        sources = service.list_corpus_sources()
        return JSONResponse(
            {
                "status": "ok",
                "server": SERVER_NAME,
                "total_chunks": sources.total_chunks,
                "sources": [s.source_doc for s in sources.sources],
                "bm25_backend": sources.bm25_backend,
                "dense_backend": sources.dense_backend,
            }
        )

    return mcp


def create_http_app(
    service: FiscalMCPService,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    rate_limit_requests: int = 60,
    rate_limit_window_seconds: float = 60.0,
    stateless_http: bool = True,
) -> ASGIApp:
    """Create a Streamable HTTP ASGI application with optional per-IP rate limiting."""
    mcp = create_mcp_server(
        service,
        host=host,
        port=port,
        stateless_http=stateless_http,
    )
    app: ASGIApp = mcp.streamable_http_app()
    if rate_limit_requests > 0:
        app = RateLimitMiddleware(
            app,
            max_requests=rate_limit_requests,
            window_seconds=rate_limit_window_seconds,
        )
    return app


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="public-fiscal-mcp",
        description="Run the Public Fiscal MCP-RAG server (Streamable HTTP or stdio).",
    )
    parser.add_argument(
        "--transport",
        choices=("streamable-http", "stdio"),
        default="streamable-http",
        help="MCP transport mode (default: streamable-http).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing processed/ JSONL chunks and corpus/manifest.json.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface for streamable-http transport (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for streamable-http transport (default: 8000).",
    )
    parser.add_argument(
        "--rate-limit",
        type=int,
        default=60,
        help="Max HTTP requests per minute per IP (0 disables rate limiting; default: 60).",
    )
    parser.add_argument(
        "--embedder",
        choices=("hashing", "sentence-transformers"),
        default="sentence-transformers",
        help="Dense embedding backend (default: sentence-transformers with hashing fallback).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``public-fiscal-mcp``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    embedder_kind: Literal["hashing", "sentence-transformers"] = args.embedder

    service = load_service_from_data_dir(args.data_dir, embedder_kind=embedder_kind)
    logger.info(
        "Loaded %d chunks (bm25=%s, dense=%s).",
        service.total_chunks,
        service.retriever.bm25_backend,
        service.retriever.dense_backend,
    )

    if args.transport == "stdio":
        mcp = create_mcp_server(service, host=args.host, port=args.port)
        mcp.run(transport="stdio")
        return 0

    app = create_http_app(
        service,
        host=args.host,
        port=args.port,
        rate_limit_requests=args.rate_limit,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
