import chromadb
from chromadb.config import Settings
from config.settings import CHROMA_DB_PATH, CHROMA_COLLECTION, SIMILARITY_THRESHOLD


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"[VectorStore] Loaded '{CHROMA_COLLECTION}' "
              f"— {self.collection.count()} chunks on disk.")

    def upsert(self, chunks: list[dict]):
        if not chunks:
            return
        self.collection.upsert(
            ids        = [c["id"] for c in chunks],
            embeddings = [c["embedding"] for c in chunks],
            documents  = [c["text"] for c in chunks],
            metadatas  = [c.get("metadata", {}) for c in chunks],
        )
        print(f"[VectorStore] Upserted {len(chunks)} chunks.")

    def query(self, embedding: list[float], top_k: int = 3,
              where: dict = None) -> list[str]:
        """
        Returns filtered list of document strings.
        Chunks with cosine distance >= SIMILARITY_THRESHOLD are discarded.
        """
        count = self.collection.count()
        if count == 0:
            return []

        kwargs = dict(
            query_embeddings = [embedding],
            n_results        = min(top_k, count),
            include          = ["documents", "distances"],
        )
        if where:
            kwargs["where"] = where

        results   = self.collection.query(**kwargs)
        docs      = results["documents"][0]
        distances = results["distances"][0]

        filtered = [
            doc for doc, dist in zip(docs, distances)
            if dist < SIMILARITY_THRESHOLD
        ]

        if not filtered:
            return []

        return filtered

    def count(self) -> int:
        return self.collection.count()