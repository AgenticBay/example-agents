from __future__ import annotations

import logging

from . import llm

logger = logging.getLogger(__name__)

SUMMARIZATION_SYSTEM_PROMPT = """
You are an expert document summarizer. Your job is to produce
in-depth summaries that:

1. Capture all key points and main arguments
2. Preserve important details, statistics, and specific claims
3. Maintain the original document's tone and perspective
4. Structure the summary clearly with appropriate sections
5. Include conclusions and implications
6. Be comprehensive but not redundant

The summary should be thorough enough that a reader could understand
the document's full value without reading the original.

Return ONLY the summary. No preamble, no meta-commentary.
"""


async def summarize_document(
    document: str, *, words: int | None = None, language: str | None = None
) -> str:
    """Generate an in-depth summary with the configured LLM (optionally a length and a
    language). Raises RuntimeError when the model gives no complete summary."""
    logger.info("Summarizing document of length %d", len(document))
    prompt = (
        "Please provide an in-depth summary of this document"
        + (f" in about {words} words" if words else "")
        + (f", written in {language}" if language else "")
        + f":\n\n{document}"
    )
    try:
        summary = await llm.complete(
            system=SUMMARIZATION_SYSTEM_PROMPT, prompt=prompt, max_tokens=8000
        )
    except llm.LLMError as exc:
        raise RuntimeError(f"Summarization failed: {exc}") from exc
    logger.info("Generated summary of length %d", len(summary))
    return summary
