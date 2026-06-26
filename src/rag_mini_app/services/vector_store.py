from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb


class VectorStoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float | None
    relevance_score: float | None


class ChromaVectorStore:
    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name

    def add_chunks(
        self,
        chunk_records: list[dict[str, Any]],
        embeddings: list[list[float]],
        metadata: dict[str, str],
    ) -> None:
        if len(chunk_records) != len(embeddings):
            raise VectorStoreError("Chunk and embedding counts do not match.")

        try:
            collection = self._get_collection()
            collection.upsert(
                ids=[str(chunk["chunk_id"]) for chunk in chunk_records],
                embeddings=embeddings,
                documents=[str(chunk["text"]) for chunk in chunk_records],
                metadatas=[
                    {
                        "document_id": metadata["document_id"],
                        "filename": metadata["filename"],
                        "chunk_id": str(chunk["chunk_id"]),
                        "chunk_index": int(chunk["index"]),
                        "uploaded_at": metadata["uploaded_at"],
                    }
                    for chunk in chunk_records
                ],
            )
        except Exception as exc:
            raise VectorStoreError("Failed to store chunk embeddings in Chroma.") from exc

    def search(self, query_embedding: list[float], top_k: int) -> list[SearchResult]:
        try:
            collection = self._get_collection()
            if collection.count() == 0:
                return []

            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError("Failed to search Chroma.") from exc

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        search_results: list[SearchResult] = []
        for index, chunk_id in enumerate(ids):
            distance = distances[index] if index < len(distances) else None
            search_results.append(
                SearchResult(
                    chunk_id=str(chunk_id),
                    text=documents[index] if index < len(documents) else "",
                    metadata=metadatas[index] if index < len(metadatas) else {},
                    distance=distance,
                    relevance_score=_distance_to_relevance(distance),
                )
            )

        return search_results

    def has_indexed_documents(self) -> bool:
        try:
            return self._get_collection().count() > 0
        except Exception as exc:
            raise VectorStoreError("Failed to inspect Chroma collection.") from exc

    def delete_document_chunks(self, document_id: str) -> None:
        try:
            collection = self._get_collection()
            collection.delete(where={"document_id": document_id})
        except Exception as exc:
            raise VectorStoreError("Failed to delete document chunks from Chroma.") from exc

    def _get_collection(self) -> Any:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_dir))
        return client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )


def _distance_to_relevance(distance: float | None) -> float | None:
    if distance is None:
        return None

    return max(0.0, min(1.0, 1.0 - distance))
