from rag_mini_app.services.embeddings import GeminiEmbeddingService
from rag_mini_app.services.vector_store import ChromaVectorStore, SearchResult


class NoIndexedDocumentsError(RuntimeError):
    pass


def retrieve_chunks(
    query: str,
    top_k: int,
    embedding_service: GeminiEmbeddingService,
    vector_store: ChromaVectorStore,
    query_task_type: str = "RETRIEVAL_QUERY",
) -> list[SearchResult]:
    if not vector_store.has_indexed_documents():
        raise NoIndexedDocumentsError("No indexed documents found. Upload a document first.")

    query_embedding = embedding_service.embed_query(query, task_type=query_task_type)
    return vector_store.search(query_embedding=query_embedding, top_k=top_k)
