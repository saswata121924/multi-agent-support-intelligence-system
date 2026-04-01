"""
Vector Store — ChromaDB wrapper with embedding management.
Handles document ingestion, metadata storage, and dense retrieval.
"""
from __future__ import annotations
import hashlib
from typing import Any
from loguru import logger
from config.settings import get_settings

class VectorStore:
    def __init__(self):
        self.settings = get_settings()
        self._client = None
        self._collection = None

    def _get_client(self):
        if self._client is None:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            self._client = chromadb.Client(ChromaSettings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=self.settings.chroma_persist_dir,
                anonymized_telemetry=False,
            ))
        return self._client

    def _get_collection(self):
        if self._collection is None:
            client = self._get_client()
            from chromadb.utils.embedding_functions import GoogleGenerativeAiEmbeddingFunction
            embedding_function = None
            if self.settings.gemini_api_key:
                embedding_function = GoogleGenerativeAiEmbeddingFunction(
                    api_key=self.settings.gemini_api_key,
                    model_name=self.settings.embedding_model
                )

            self._collection = client.get_or_create_collection(
                name=self.settings.chroma_collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=embedding_function
            )
        return self._collection

    def add_documents(self, documents: list[dict[str, Any]]) -> int:
        """Add documents to the vector store. Each doc: {text, metadata}."""
        collection = self._get_collection()
        ids, texts, metadatas = [], [], []
        for doc in documents:
            doc_id = hashlib.md5(doc["text"][:200].encode()).hexdigest()[:12]
            ids.append(doc_id)
            texts.append(doc["text"])
            metadatas.append(doc.get("metadata", {}))
        collection.add(documents=texts, ids=ids, metadatas=metadatas)
        logger.info(f"[VectorStore] Added {len(ids)} documents")
        return len(ids)

    def query(self, query_text: str, n_results: int = 20) -> list[dict[str, Any]]:
        """Dense retrieval: cosine similarity search."""
        collection = self._get_collection()
        results = collection.query(query_texts=[query_text], n_results=n_results)
        docs = []
        for i in range(len(results["ids"][0])):
            docs.append({
                "doc_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "score": 1.0 - (results["distances"][0][i] if results["distances"] else 0),
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
            })
        return docs

    def count(self) -> int:
        return self._get_collection().count()

    def reset(self):
        client = self._get_client()
        try:
            client.delete_collection(self.settings.chroma_collection_name)
        except Exception:
            pass
        self._collection = None
        logger.info("[VectorStore] Collection reset")


_store: VectorStore | None = None

def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
