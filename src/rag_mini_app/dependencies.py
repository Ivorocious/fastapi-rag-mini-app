from rag_mini_app.config import get_settings
from rag_mini_app.services.answer_generation import GeminiAnswerService
from rag_mini_app.services.embeddings import GeminiEmbeddingService
from rag_mini_app.services.vector_store import ChromaVectorStore


def get_embedding_service() -> GeminiEmbeddingService:
    settings = get_settings()
    return GeminiEmbeddingService(
        api_key=settings.gemini_api_key,
        model=settings.embedding_model,
    )


def get_vector_store() -> ChromaVectorStore:
    settings = get_settings()
    return ChromaVectorStore(
        persist_dir=settings.chroma_dir,
        collection_name=settings.chroma_collection,
    )


def get_answer_service() -> GeminiAnswerService:
    settings = get_settings()
    return GeminiAnswerService(
        api_key=settings.gemini_api_key,
        model=settings.chat_model,
    )
