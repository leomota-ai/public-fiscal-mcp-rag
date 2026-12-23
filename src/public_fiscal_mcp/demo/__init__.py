"""Gradio ZeroGPU web demo and remote MCP server interface (Phase 4)."""

from public_fiscal_mcp.demo.app import build_demo, load_demo_service, run_grounded_query

__all__ = [
    "build_demo",
    "load_demo_service",
    "run_grounded_query",
]
