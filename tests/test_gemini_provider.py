import pytest

from rag_mini_app.services.answer_generation import (
    _empty_answer_message,
    _extract_output_text,
)
from rag_mini_app.services.embeddings import (
    EmbeddingServiceError,
    _extract_embedding_values,
)


def test_extract_embedding_values_from_single_embedding_response() -> None:
    values = _extract_embedding_values({"embedding": {"values": [1, "2.5", 3]}})

    assert values == [1.0, 2.5, 3.0]


def test_extract_embedding_values_rejects_bad_response() -> None:
    with pytest.raises(
        EmbeddingServiceError,
        match="Gemini embedding response returned no values.",
    ):
        _extract_embedding_values({})


def test_extract_output_text_from_generate_content_response() -> None:
    text = _extract_output_text(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "first "},
                            {"text": "second"},
                        ]
                    }
                }
            ]
        }
    )

    assert text == "first second"


def test_empty_answer_message_reports_block_reason() -> None:
    message = _empty_answer_message({"promptFeedback": {"blockReason": "SAFETY"}})

    assert message == "Gemini answer generation was blocked: SAFETY."


def test_empty_answer_message_reports_finish_reason() -> None:
    message = _empty_answer_message({"candidates": [{"finishReason": "MAX_TOKENS"}]})

    assert message == (
        "Gemini answer generation returned no text (finish reason: MAX_TOKENS)."
    )
