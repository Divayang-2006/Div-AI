import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent.parent
CHROMA_DB_PATH = str(BASE_DIR / "data" / "chroma_db")
INBOX_PATH     = str(BASE_DIR / "data" / "inbox")
LOGS_PATH      = str(BASE_DIR / "data" / "logs")
OBSIDIAN_VAULT_EMBEDDINGS_PATH = str(BASE_DIR / "data" / "obsidian_vault")
OBSIDIAN_VAULT_PATH = str("D:/Obsidian-Docs/Divayang")

# ── Ollama ───────────────────────────────────────────────────────────────────
LLM_MODEL       = "qwen3:8b"          # swap to qwen3:14b if RAM allows
EMBED_MODEL     = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_KEEP_ALIVE  = "5m"

# ── ChromaDB ─────────────────────────────────────────────────────────────────
CHROMA_COLLECTION = "assistant_memory"

# ── RAG ──────────────────────────────────────────────────────────────────────
CHUNK_SIZE           = 500
CHUNK_OVERLAP        = 50
TOP_K_RETRIEVAL      = 3      # max chunks to retrieve per source
SIMILARITY_THRESHOLD = 0.6    # cosine distance cutoff — chunks above this are discarded

# ── Conversation Buffer ───────────────────────────────────────────────────────
MAX_BUFFER_TURNS = 10

# ── Telegram ──────────────────────────────────────────────────────────────────
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")