import hashlib
from datetime import datetime
import chromadb
from chromadb.config import Settings
from config.settings import CHROMA_DB_PATH, SIMILARITY_THRESHOLD


CONVERSATION_COLLECTION = "conversation_memory"


class ConversationStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=CHROMA_DB_PATH,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=CONVERSATION_COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"[ConversationStore] Loaded — {self.collection.count()} turns on disk.")

    def store_turn(self, role: str, content: str,
                   embedding: list[float], chat_id: int):
        now       = datetime.now()
        unique_id = hashlib.md5(
            f"{chat_id}:{role}:{content}:{now.isoformat()}".encode()
        ).hexdigest()

        self.collection.upsert(
            ids        = [unique_id],
            embeddings = [embedding],
            documents  = [content],
            metadatas  = [{
                "role":      role,
                "chat_id":   str(chat_id),
                "date":      now.strftime("%Y-%m-%d"),
                "timestamp": now.isoformat(),
            }]
        )

    def retrieve_relevant(self, query_embedding: list[float],
                          top_k: int = 3, chat_id: int = None) -> list[dict]:
        """
        Retrieve semantically relevant past turns.
        Filters out turns with cosine distance >= SIMILARITY_THRESHOLD.
        """
        count = self.collection.count()
        if count == 0:
            return []

        kwargs = dict(
            query_embeddings = [query_embedding],
            n_results        = min(top_k, count),
            include          = ["documents", "metadatas", "distances"],
        )
        if chat_id:
            kwargs["where"] = {"chat_id": str(chat_id)}

        results   = self.collection.query(**kwargs)
        docs      = results["documents"][0]
        metas     = results["metadatas"][0]
        distances = results["distances"][0]

        turns = [
            {
                "role":      meta.get("role", "unknown"),
                "content":   doc,
                "timestamp": meta.get("timestamp", ""),
            }
            for doc, meta, dist in zip(docs, metas, distances)
            if dist < SIMILARITY_THRESHOLD
        ]

        # Sort oldest → newest
        turns.sort(key=lambda x: x["timestamp"])
        return turns

    def format_for_prompt(self, turns: list[dict]) -> str:
        if not turns:
            return "No relevant past conversations found."
        lines = []
        for t in turns:
            prefix = "User" if t["role"] == "user" else "Div"
            ts     = t["timestamp"][:16].replace("T", " ")
            lines.append(f"[{ts}] {prefix}: {t['content']}")
        return "\n".join(lines)

    def count(self) -> int:
        return self.collection.count()