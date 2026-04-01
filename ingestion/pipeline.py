import hashlib
from ingestion.chunker import chunk_text
from ingestion.embedder import embed_text
from memory.vector_store import VectorStore


def _chunk_id(text: str, source: str, index: int) -> str:
    """Deterministic ID so re-ingesting the same text upserts, not duplicates."""
    raw = f"{source}_{index}_{text}"
    return hashlib.md5(raw.encode()).hexdigest()


def ingest(raw_text: str, metadata: dict, store: VectorStore):
    """
    Full pipeline: raw text → chunks → embeddings → ChromaDB upsert.
    metadata should include at minimum: source (str), date (str)
    """
    chunks = chunk_text(raw_text, metadata)
    if not chunks:
        print("[Pipeline] No chunks produced — empty input?")
        return

    records = []
    for c in chunks:
        embedding = embed_text(c["text"])
        records.append({
            "id":        _chunk_id(c["text"], metadata.get("source", "unknown"), len(records)),
            "text":      c["text"],
            "embedding": embedding,
            "metadata":  c["metadata"],
        })

    store.upsert(records)
    print(f"[Pipeline] Ingested {len(records)} chunks from '{metadata.get('source', 'unknown')}'.")


def ingest_many(items: list[dict], store: VectorStore):
    """
    items: list of {text, metadata}
    Batches multiple sources in one call.
    """
    for item in items:
        ingest(item["text"], item["metadata"], store)
