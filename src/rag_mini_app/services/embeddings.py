from typing import Any

import httpx


class MissingGeminiAPIKeyError(RuntimeError):
    pass


class EmbeddingServiceError(RuntimeError):
    pass


class GeminiEmbeddingService:
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, api_key: str | None, model: str) -> None:
        self.api_key = api_key
        self.model = model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise MissingGeminiAPIKeyError("GEMINI_API_KEY is not configured.")
        if not texts:
            return []

        return [
            self._embed_text(text=text, task_type="RETRIEVAL_DOCUMENT")
            for text in texts
        ]

    def embed_query(
        self,
        query: str,
        task_type: str = "RETRIEVAL_QUERY",
    ) -> list[float]:
        if not self.api_key:
            raise MissingGeminiAPIKeyError("GEMINI_API_KEY is not configured.")

        return self._embed_text(text=query, task_type=task_type)

    def _embed_text(self, text: str, task_type: str) -> list[float]:
        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.base_url}/models/{self.model}:embedContent",
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": self.api_key or "",
                    },
                    json={
                        "taskType": task_type,
                        "content": {
                            "parts": [
                                {
                                    "text": text,
                                }
                            ]
                        },
                    },
                )
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise EmbeddingServiceError(_gemini_http_error_message("embedding", exc)) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingServiceError("Gemini embedding request failed.") from exc

        return _extract_embedding_values(response.json())


def _extract_embedding_values(response_data: dict[str, Any]) -> list[float]:
    if "embedding" in response_data:
        values = response_data["embedding"].get("values", [])
    elif "embeddings" in response_data and response_data["embeddings"]:
        values = response_data["embeddings"][0].get("values", [])
    else:
        values = []

    if not values:
        raise EmbeddingServiceError("Gemini embedding response returned no values.")

    return [float(value) for value in values]


def _gemini_http_error_message(action: str, exc: httpx.HTTPStatusError) -> str:
    status_code = exc.response.status_code
    if status_code in {401, 403}:
        return f"Gemini {action} request was rejected. Check GEMINI_API_KEY permissions."
    if status_code == 429:
        return f"Gemini {action} request was rate limited or quota was exceeded."
    if 500 <= status_code < 600:
        return f"Gemini {action} service is temporarily unavailable."

    return f"Gemini {action} request failed."
