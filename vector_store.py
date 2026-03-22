import chromadb
from chromadb.config import Settings
from config.settings import CHROMA_DB_PATH, CHROMA_COLLECTION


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
        print(f"[VectorStore] Loaded collection '{CHROMA_COLLECTION}' "
              f"— {self.collection.count()} chunks on disk.")

    def upsert(self, chunks: list[dict]):
        """
        chunks: list of {id, text, embedding, metadata}
        metadata can include: source, date, type
        """
        if not chunks:
            return
        self.collection.upsert(
            ids        = [c["id"] for c in chunks],
            embeddings = [c["embedding"] for c in chunks],
            documents  = [c["text"] for c in chunks],
            metadatas  = [c.get("metadata", {}) for c in chunks],
        )
        print(f"[VectorStore] Upserted {len(chunks)} chunks.")

    def query(self, embedding: list[float], top_k: int = 5,
              where: dict = None) -> list[str]:
        """
        Returns list of document strings, most similar first.
        Pass `where` dict to filter by metadata (e.g. {"source": "local_file"})
        """
        kwargs = dict(
            query_embeddings=[embedding],
            n_results=min(top_k, self.collection.count() or 1),
            include=["documents"]
        )
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)
        docs = results.get("documents", [[]])[0]
        return docs

    def count(self) -> int:
        return self.collection.count()
