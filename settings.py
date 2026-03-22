import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).resolve().parent.parent
CHROMA_DB_PATH = str(BASE_DIR / "data" / "chroma_db")
INBOX_PATH     = str(BASE_DIR / "data" / "inbox")
LOGS_PATH      = str(BASE_DIR / "data" / "logs")

# ── Ollama ───────────────────────────────────────────────────────────────────
LLM_MODEL       = "qwen3:8b"          # swap to qwen3:14b if RAM allows
EMBED_MODEL     = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_KEEP_ALIVE  = "5m"               # unload model after 5min idle

# ── ChromaDB ─────────────────────────────────────────────────────────────────
CHROMA_COLLECTION = "assistant_memory"

# ── RAG ──────────────────────────────────────────────────────────────────────
CHUNK_SIZE        = 500
CHUNK_OVERLAP     = 50
TOP_K_RETRIEVAL   = 5                # how many chunks to inject per query

# ── Conversation Buffer ──────────────────────────────────────────────────────
MAX_BUFFER_TURNS  = 10               # keep last N user/assistant turns in prompt

# ── Telegram ─────────────────────────────────────────────────────────────────
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
