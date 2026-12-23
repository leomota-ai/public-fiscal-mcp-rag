"""Hugging Face Spaces entrypoint for Public Fiscal MCP-RAG (Gradio + remote MCP)."""

from __future__ import annotations

from public_fiscal_mcp.demo.app import build_demo, load_demo_service

service = load_demo_service()
demo = build_demo(service)

if __name__ == "__main__":
    demo.launch(mcp_server=True)
