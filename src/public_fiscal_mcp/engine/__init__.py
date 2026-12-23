"""Citation-grounded answer engine with provider abstraction and explicit abstention."""

from public_fiscal_mcp.engine.answer_engine import SYSTEM_PROMPT, AbstentionConfig, AnswerEngine
from public_fiscal_mcp.engine.citations import (
    build_citation_ref,
    extract_inline_citations,
    format_evidence_context,
    validate_inline_citations,
)
from public_fiscal_mcp.engine.providers import (
    ExtractiveFallbackProvider,
    HuggingFaceInferenceProvider,
    LLMMessage,
    LLMProvider,
    LLMResponse,
    OpenAICompatibleProvider,
)

__all__ = [
    "SYSTEM_PROMPT",
    "AbstentionConfig",
    "AnswerEngine",
    "ExtractiveFallbackProvider",
    "HuggingFaceInferenceProvider",
    "LLMMessage",
    "LLMProvider",
    "LLMResponse",
    "OpenAICompatibleProvider",
    "build_citation_ref",
    "extract_inline_citations",
    "format_evidence_context",
    "validate_inline_citations",
]
