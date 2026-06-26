from typing import Any

import httpx

from rag_mini_app.services.embeddings import MissingGeminiAPIKeyError


class AnswerGenerationError(RuntimeError):
    pass


class GeminiAnswerService:
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, api_key: str | None, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def generate_answer(self, question: str, context: str) -> str:
        if not self.api_key:
            raise MissingGeminiAPIKeyError("GEMINI_API_KEY is not configured.")

        system_instruction = (
            "You are the answer generation layer for a retrieval-augmented app. "
            "Answer only from the provided context. Cite factual claims using the "
            "provided source numbers, like [1] or [2]. Do not cite source numbers that "
            "were not provided in the context. If the context does not contain enough "
            "information to answer, say: 'The provided documents do not contain enough "
            "information to answer that question.' Do not use outside knowledge. Keep "
            "the answer concise."
        )
        user_input = (
            "Context:\n"
            f"{context}\n\n"
            "Question:\n"
            f"{question}"
        )

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    f"{self.base_url}/models/{self.model}:generateContent",
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": self.api_key or "",
                    },
                    json={
                        "systemInstruction": {
                            "parts": [
                                {
                                    "text": system_instruction,
                                }
                            ]
                        },
                        "contents": [
                            {
                                "role": "user",
                                "parts": [
                                    {
                                        "text": user_input,
                                    }
                                ],
                            }
                        ],
                        "generationConfig": {
                            "temperature": 0.1,
                        },
                    },
                )
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise AnswerGenerationError(_gemini_http_error_message("answer generation", exc)) from exc
        except httpx.HTTPError as exc:
            raise AnswerGenerationError("Gemini answer generation request failed.") from exc

        response_data = response.json()
        answer = _extract_output_text(response_data).strip()
        if not answer:
            raise AnswerGenerationError(_empty_answer_message(response_data))

        return answer


def _extract_output_text(response_data: dict[str, Any]) -> str:
    output_text = response_data.get("output_text")
    if isinstance(output_text, str):
        return output_text

    candidates = response_data.get("candidates", [])
    if candidates:
        text_parts: list[str] = []
        for candidate in candidates:
            parts = candidate.get("content", {}).get("parts", [])
            text_parts.extend(part.get("text", "") for part in parts)
        return "".join(text_parts)

    return ""


def _empty_answer_message(response_data: dict[str, Any]) -> str:
    prompt_feedback = response_data.get("promptFeedback", {})
    block_reason = prompt_feedback.get("blockReason")
    if block_reason:
        return f"Gemini answer generation was blocked: {block_reason}."

    candidates = response_data.get("candidates", [])
    finish_reasons = [
        candidate.get("finishReason")
        for candidate in candidates
        if candidate.get("finishReason")
    ]
    if finish_reasons:
        return (
            "Gemini answer generation returned no text "
            f"(finish reason: {', '.join(finish_reasons)})."
        )

    return "Gemini answer generation returned no text."


def _gemini_http_error_message(action: str, exc: httpx.HTTPStatusError) -> str:
    status_code = exc.response.status_code
    if status_code in {401, 403}:
        return f"Gemini {action} request was rejected. Check GEMINI_API_KEY permissions."
    if status_code == 429:
        return f"Gemini {action} request was rate limited or quota was exceeded."
    if 500 <= status_code < 600:
        return f"Gemini {action} service is temporarily unavailable."

    return f"Gemini {action} request failed."
