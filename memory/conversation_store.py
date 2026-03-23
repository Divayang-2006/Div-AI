import hashlib
from datetime import datetime
import chromadb
from chromadb.config import Settings
from config.settings import CHROMA_DB_PATH


CONVERSATION_COLLECTION = "conversation_memory"


class ConversationStore:
    """
    Persistent long-term memory for all chat turns.
    Every user message and assistant reply is embedded and stored here.
    Survives restarts. Grows over time.
    Separate from the document vector store.
    """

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
        """
        Store a single conversation turn.
        role: 'user' or 'assistant'
        """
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
                          top_k: int = 5, chat_id: int = None) -> list[dict]:
        """
        Retrieve the most relevant past conversation turns.
        Returns list of {role, content, timestamp} dicts, oldest first.
        Optionally filter by chat_id.
        """
        if self.collection.count() == 0:
            return []

        kwargs = dict(
            query_embeddings = [query_embedding],
            n_results        = min(top_k, self.collection.count()),
            include          = ["documents", "metadatas"],
        )
        if chat_id:
            kwargs["where"] = {"chat_id": str(chat_id)}

        results  = self.collection.query(**kwargs)
        docs     = results.get("documents", [[]])[0]
        metas    = results.get("metadatas", [[]])[0]

        turns = []
        for doc, meta in zip(docs, metas):
            turns.append({
                "role":      meta.get("role", "unknown"),
                "content":   doc,
                "timestamp": meta.get("timestamp", ""),
            })

        # Sort oldest → newest so the context reads chronologically
        turns.sort(key=lambda x: x["timestamp"])
        return turns

    def format_for_prompt(self, turns: list[dict]) -> str:
        """Format retrieved turns into a readable prompt block."""
        if not turns:
            return "No relevant past conversations found."
        lines = []
        for t in turns:
            prefix = "User" if t["role"] == "user" else "Assistant"
            ts     = t["timestamp"][:16].replace("T", " ")  # "2026-03-22 23:45"
            lines.append(f"[{ts}] {prefix}: {t['content']}")
        return "\n".join(lines)

    def count(self) -> int:
        return self.collection.count()