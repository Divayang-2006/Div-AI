import ollama
from telegram import Update
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler,
    ContextTypes, filters
)

from config.settings import (
    TELEGRAM_TOKEN, LLM_MODEL, LLM_KEEP_ALIVE, TOP_K_RETRIEVAL
)
from config.prompts import SYSTEM_PROMPT, RAG_PROMPT_TEMPLATE
from memory.vector_store import VectorStore
from memory.buffer import ConversationBuffer
from ingestion.embedder import embed_text
from bot.formatter import format_for_telegram


# ── Shared state (initialized once in main.py, injected here) ────────────────
store:  VectorStore       = None
buffer: ConversationBuffer = None


def init(vector_store: VectorStore, conv_buffer: ConversationBuffer):
    global store, buffer
    store  = vector_store
    buffer = conv_buffer


# ── Handlers ─────────────────────────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Local AI Assistant online.\n"
        "Drop a message to start. Use /clear to reset conversation history.\n"
        "Use /ingest to re-index your inbox files."
    )


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    buffer.clear(chat_id)
    await update.message.reply_text("Conversation history cleared.")


async def cmd_ingest(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Manually trigger ingestion of inbox files on demand."""
    await update.message.reply_text("Ingesting inbox files...")
    from ingestion.sources.local_files import collect_local_files
    from ingestion.pipeline import ingest_many
    items = collect_local_files()
    if not items:
        await update.message.reply_text("Inbox is empty. Drop .txt or .md files into data/inbox/")
        return
    ingest_many(items, store)
    await update.message.reply_text(f"Done. Ingested {len(items)} file(s). "
                                    f"Total chunks in store: {store.count()}")


async def cmd_memory(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Show how many chunks are stored."""
    count = store.count()
    await update.message.reply_text(f"Vector store has {count} chunks.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    user_msg = update.message.text.strip()

    if not user_msg:
        return

    # Show typing indicator
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    # 1. Embed user query
    query_embedding = embed_text(user_msg)

    # 2. RAG retrieval
    retrieved_chunks = store.query(query_embedding, top_k=TOP_K_RETRIEVAL)
    context_str = "\n\n---\n\n".join(retrieved_chunks) if retrieved_chunks else "No relevant context found."

    # 3. Conversation history
    history_str = buffer.get_history_str(chat_id)

    # 4. Build prompt
    prompt = RAG_PROMPT_TEMPLATE.format(
        system_prompt = SYSTEM_PROMPT,
        context       = context_str,
        history       = history_str,
        query         = user_msg,
    )

    # 5. LLM inference via Ollama
    response = ollama.chat(
        model      = LLM_MODEL,
        keep_alive = LLM_KEEP_ALIVE,
        messages   = [{"role": "user", "content": prompt}],
    )
    raw_reply = response["message"]["content"]

    # 6. Format and send
    reply = format_for_telegram(raw_reply)
    await update.message.reply_text(reply)

    # 7. Update conversation buffer
    buffer.add(chat_id, "user",      user_msg)
    buffer.add(chat_id, "assistant", reply)


# ── App builder ──────────────────────────────────────────────────────────────

def build_app():
    if not TELEGRAM_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN not set in .env")

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start",  cmd_start))
    app.add_handler(CommandHandler("clear",  cmd_clear))
    app.add_handler(CommandHandler("ingest", cmd_ingest))
    app.add_handler(CommandHandler("memory", cmd_memory))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    return app
