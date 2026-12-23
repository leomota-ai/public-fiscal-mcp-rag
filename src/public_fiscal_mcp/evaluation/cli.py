"""CLI entrypoint ``public-fiscal-eval`` for reproducible Phase 5 evaluation runs."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from public_fiscal_mcp.engine.providers import (
    HuggingFaceInferenceProvider,
    LLMProvider,
    OpenAICompatibleProvider,
)
from public_fiscal_mcp.evaluation.runner import (
    load_eval_cases,
    render_markdown_report,
    run_evaluation,
)
from public_fiscal_mcp.mcp_server.tools import load_service_from_data_dir


def _build_llm_provider(args: argparse.Namespace) -> LLMProvider | None:
    if not args.llm_provider:
        return None
    if args.llm_provider == "openai-compatible":
        api_key = os.getenv("OPENAI_API_KEY")
        return OpenAICompatibleProvider(
            base_url=args.llm_base_url or "http://localhost:11434/v1",
            model=args.llm_model or "llama3.1:8b",
            api_key=api_key,
        )
    if args.llm_provider == "huggingface":
        api_key = os.getenv("HF_TOKEN")
        if not api_key:
            raise ValueError("HF_TOKEN environment variable is required for --llm-provider huggingface.")
        return HuggingFaceInferenceProvider(
            model=args.llm_model or "meta-llama/Llama-3.1-8B-Instruct",
            api_key=api_key,
        )
    raise ValueError(f"Unsupported --llm-provider: {args.llm_provider}")


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for ``public-fiscal-eval``."""
    parser = argparse.ArgumentParser(
        prog="public-fiscal-eval",
        description="Run the lean curated evaluation suite against Public Fiscal MCP-RAG and baselines.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--eval-file", type=Path, default=Path("evals/curated_questions.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("evals/results"))
    parser.add_argument(
        "--embedder",
        choices=("sentence-transformers", "hashing"),
        default="sentence-transformers",
    )
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--llm-provider",
        choices=("openai-compatible", "huggingface"),
        default=None,
    )
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-base-url", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute evaluation and write JSON and Markdown report artifacts."""
    args = build_parser().parse_args(argv)
    embedder_kind: Literal["hashing", "sentence-transformers"] = args.embedder
    service = load_service_from_data_dir(
        args.data_dir,
        embedder_kind=embedder_kind,
        embedding_model=args.embedding_model,
    )
    cases = load_eval_cases(args.eval_file)
    llm_provider = _build_llm_provider(args)

    report = run_evaluation(
        service,
        cases,
        eval_file=str(args.eval_file).replace("\\", "/"),
        embedder_kind=embedder_kind,
        embedding_model=args.embedding_model if embedder_kind == "sentence-transformers" else "hashing",
        top_k=args.top_k,
        llm_provider=llm_provider,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "eval_report.json"
    md_path = args.output_dir / "EVALUATION_REPORT.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"Evaluated {report.total_cases} cases across {len(report.systems)} systems.")
    for sys_sum in report.systems:
        print(
            f"  - {sys_sum.system_name}: "
            f"Hit@k={sys_sum.citation_hit_rate * 100:.1f}%, "
            f"Grounded={sys_sum.mean_groundedness * 100:.1f}%, "
            f"AbstAcc={sys_sum.abstention_accuracy * 100:.1f}%, "
            f"Unsupp={sys_sum.unsupported_answer_rate * 100:.1f}%"
        )
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
