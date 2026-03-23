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
from memory.conversation_store import ConversationStore
from memory.buffer import ConversationBuffer
from ingestion.embedder import embed_text
from bot.formatter import format_for_telegram


# ── Shared state ──────────────────────────────────────────────────────────────
store:    VectorStore        = None
convo:    ConversationStore  = None
buffer:   ConversationBuffer = None


def init(vector_store: VectorStore,
         conversation_store: ConversationStore,
         conv_buffer: ConversationBuffer):
    global store, convo, buffer
    store  = vector_store
    convo  = conversation_store
    buffer = conv_buffer


# ── Handlers ──────────────────────────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hey! Div here 👋 Your local AI assistant — online and remembering everything.\n\n"
        "/clear  — reset short-term conversation buffer\n"
        "/ingest — re-index inbox files\n"
        "/memory — show memory stats"
    )


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    buffer.clear(chat_id)
    await update.message.reply_text(
        "Short-term buffer cleared 🧹 Long-term memory is still intact though!"
    )


async def cmd_ingest(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Ingesting inbox files... 📂")
    from ingestion.sources.local_files import collect_local_files
    from ingestion.pipeline import ingest_many
    items = collect_local_files()
    if not items:
        await update.message.reply_text(
            "Inbox is empty. Drop .txt or .md files into data/inbox/ 📁"
        )
        return
    ingest_many(items, store)
    await update.message.reply_text(
        f"Done! ✅ Ingested {len(items)} file(s).\n"
        f"Document chunks in store: {store.count()}"
    )


async def cmd_memory(update: Update, context: ContextTypes.DEFAULT_TYPE):
    doc_count   = store.count()
    convo_count = convo.count()
    await update.message.reply_text(
        f"🧠 Memory Stats\n\n"
        f"📄 Document chunks: {doc_count}\n"
        f"💬 Conversation turns: {convo_count}"
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    user_msg = update.message.text.strip()

    if not user_msg:
        return

    # Typing indicator
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    # 1. Embed user query (single embedding reused for both retrievals)
    query_embedding = embed_text(user_msg)

    # 2. Retrieve relevant PAST CONVERSATIONS from long-term store
    past_turns    = convo.retrieve_relevant(
        query_embedding, top_k=TOP_K_RETRIEVAL, chat_id=chat_id
    )
    long_term_mem = convo.format_for_prompt(past_turns)

    # 3. Retrieve relevant DOCUMENT chunks
    doc_chunks  = store.query(query_embedding, top_k=TOP_K_RETRIEVAL)
    doc_context = (
        "\n\n---\n\n".join(doc_chunks)
        if doc_chunks
        else "No relevant documents found."
    )

    # 4. Short-term buffer (last N turns)
    history_str = buffer.get_history_str(chat_id)

    # 5. Build prompt
    prompt = RAG_PROMPT_TEMPLATE.format(
        system_prompt    = SYSTEM_PROMPT,
        long_term_memory = long_term_mem,
        doc_context      = doc_context,
        history          = history_str,
        query            = user_msg,
    )
    
    print("\n" + "="*50)
    print("=== RETRIEVED CONTEXT CHUNKS ===")
    print("="*50)
    print(doc_context)
    print("\n" + "="*50)
    print("=== FINAL PROMPT ===")
    print("="*50)
    print(prompt)
    print("="*50 + "\n")

    # 6. Send placeholder
    sent_message = await update.message.reply_text("▍")

    # 7. Stream from Ollama
    accumulated  = ""
    last_edited  = ""
    EDIT_EVERY_N = 25

    try:
        stream = ollama.chat(
            model      = LLM_MODEL,
            keep_alive = LLM_KEEP_ALIVE,
            messages   = [{"role": "user", "content": prompt}],
            stream     = True,
        )

        for chunk in stream:
            token        = chunk["message"]["content"]
            accumulated += token

            if len(accumulated) - len(last_edited) >= EDIT_EVERY_N:
                cleaned = format_for_telegram(accumulated)
                if cleaned and cleaned != last_edited:
                    try:
                        await sent_message.edit_text(cleaned + " ▍")
                        last_edited = cleaned
                    except Exception:
                        pass

    except Exception as e:
        await sent_message.edit_text(f"LLM error: {e}")
        return

    # 8. Final edit
    full_reply = format_for_telegram(accumulated)
    if not full_reply:
        full_reply = "(no response)"

    try:
        await sent_message.edit_text(full_reply)
    except Exception:
        pass

    # 9. Store BOTH sides of this exchange in long-term conversation memory
    user_embedding      = query_embedding               # already computed
    assistant_embedding = embed_text(full_reply)        # embed the reply too

    convo.store_turn("user",      user_msg,   user_embedding,      chat_id)
    convo.store_turn("assistant", full_reply, assistant_embedding,  chat_id)

    # 10. Update short-term buffer
    buffer.add(chat_id, "user",      user_msg)
    buffer.add(chat_id, "assistant", full_reply)


# ── App builder ───────────────────────────────────────────────────────────────

def build_app():
    if not TELEGRAM_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN not set in .env")

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start",  cmd_start))
    app.add_handler(CommandHandler("clear",  cmd_clear))
    app.add_handler(CommandHandler("ingest", cmd_ingest))
    app.add_handler(CommandHandler("memory", cmd_memory))
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)
    )

    return app