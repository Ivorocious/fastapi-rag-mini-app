from rag_mini_app.config import get_settings


def test_settings_read_gemini_configuration(
    monkeypatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("RAG_APP_EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("RAG_APP_CHAT_MODEL", "gemini-2.5-flash-lite")
    get_settings.cache_clear()

    settings = get_settings()

    assert settings.gemini_api_key == "test-key"
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.chat_model == "gemini-2.5-flash-lite"

    get_settings.cache_clear()
