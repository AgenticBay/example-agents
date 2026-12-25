from unittest.mock import AsyncMock, patch

import pytest

from src import llm
from src.summarizer import summarize_document


@pytest.mark.asyncio
async def test_summarize_document_returns_the_model_text():
    with patch("src.summarizer.llm.complete", AsyncMock(return_value="A clear summary.")):
        result = await summarize_document("This is a test document.")

    assert result == "A clear summary."


@pytest.mark.asyncio
async def test_summarize_document_sends_the_system_prompt_and_the_document():
    complete = AsyncMock(return_value="Summary")
    doc = "A very specific piece of content to summarize."

    with patch("src.summarizer.llm.complete", complete):
        await summarize_document(doc, words=200, language="French")

    kwargs = complete.call_args.kwargs
    assert "summarizer" in kwargs["system"].lower()
    assert kwargs["max_tokens"] == 8000
    assert doc in kwargs["prompt"]
    assert "about 200 words" in kwargs["prompt"] and "French" in kwargs["prompt"]


@pytest.mark.asyncio
async def test_summarize_document_raises_without_a_complete_summary():
    failing = AsyncMock(side_effect=llm.LLMError("The model declined to answer."))

    with (
        patch("src.summarizer.llm.complete", failing),
        pytest.raises(RuntimeError, match="Summarization failed: The model declined"),
    ):
        await summarize_document("Anything")
