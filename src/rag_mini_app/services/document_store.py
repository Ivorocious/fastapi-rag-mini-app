import json
from pathlib import Path
from typing import Any


class DocumentStore:
    def __init__(self, data_dir: Path) -> None:
        self.documents_dir = data_dir / "documents"

    def save_document(self, document: dict[str, Any]) -> None:
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        document_path = self.documents_dir / f"{document['document_id']}.json"
        document_path.write_text(
            json.dumps(document, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        document_path = self.documents_dir / f"{document_id}.json"
        if not document_path.exists():
            return None

        return json.loads(document_path.read_text(encoding="utf-8"))

    def delete_document(self, document_id: str) -> None:
        document_path = self.documents_dir / f"{document_id}.json"
        document_path.unlink()

    def list_documents(self) -> list[dict[str, Any]]:
        if not self.documents_dir.exists():
            return []

        documents: list[dict[str, Any]] = []
        for document_path in sorted(self.documents_dir.glob("*.json")):
            document = json.loads(document_path.read_text(encoding="utf-8"))
            documents.append(_metadata_from_document(document))

        return documents


def _metadata_from_document(document: dict[str, Any]) -> dict[str, Any]:
    return {
        "document_id": document["document_id"],
        "filename": document["filename"],
        "content_type": document["content_type"],
        "uploaded_at": document["uploaded_at"],
        "chunk_count": document["chunk_count"],
        "chunk_ids": document["chunk_ids"],
    }
