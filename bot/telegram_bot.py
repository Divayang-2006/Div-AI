import ollama
import os
import datetime
import hashlib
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
store:  VectorStore        = None
convo:  ConversationStore  = None
buffer: ConversationBuffer = None

SAVED_CHATS_DIR = "data/saved_chats"

SUMMARIZE_PROMPT = """\
You are a memory consolidation assistant.
Below is a raw conversation transcript between a user and their AI assistant.

Your job: produce a dense, factual memory document capturing —
- Key topics and subjects discussed
- Specific facts, numbers, names, or decisions mentioned
- Any action items or open questions
- Context that would be useful to recall in future conversations

Rules:
- Output ONLY the memory document. No preamble, no labels, no meta-commentary.
- Write in third-person declarative sentences.
- Be specific. Avoid vague summaries like "they talked about work".

TRANSCRIPT:
{history}
"""


def init(vector_store: VectorStore,
         conversation_store: ConversationStore,
         conv_buffer: ConversationBuffer):
    global store, convo, buffer
    store  = vector_store
    convo  = conversation_store
    buffer = conv_buffer


# ── Query expansion ───────────────────────────────────────────────────────────

def expand_query(user_msg: str, history_str: str) -> str:
    if len(user_msg.split()) > 8:
        return user_msg
    last_lines = [l for l in history_str.split("\n") if l.strip()][-2:]
    context    = " ".join(last_lines)
    expanded   = f"{user_msg} {context}".strip()
    return expanded


# ── Save helpers ──────────────────────────────────────────────────────────────

def _save_chat_to_txt(chat_id: int, history_str: str, timestamp: str) -> str:
    """
    Writes the raw conversation buffer to a timestamped TXT file.
    Returns the file path.
    """
    os.makedirs(SAVED_CHATS_DIR, exist_ok=True)
    path = os.path.join(SAVED_CHATS_DIR, f"chat_{chat_id}_{timestamp}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Chat ID  : {chat_id}\n")
        f.write(f"Saved at : {timestamp}\n")
        f.write("=" * 60 + "\n\n")
        f.write(history_str)
    return path


def _summarize_with_llm(history_str: str) -> str:
    """
    Passes the raw transcript to the LLM and returns a condensed memory document.
    Raises on Ollama failure so the caller can handle gracefully.
    """
    prompt   = SUMMARIZE_PROMPT.format(history=history_str)
    response = ollama.chat(
        model      = LLM_MODEL,
        keep_alive = LLM_KEEP_ALIVE,
        messages   = [{"role": "user", "content": prompt}],
        stream     = False,
    )
    return response["message"]["content"].strip()


# ── Handlers ──────────────────────────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hey! Div here Your local AI assistant — online and remembering everything.\n\n"
        "/clear  — reset short-term conversation buffer\n"
        "/ingest — re-index inbox files\n"
        "/memory — show memory stats\n"
        "/save   — save chat to TXT and index into long-term memory"
    )


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    buffer.clear(chat_id)
    await update.message.reply_text(
        "Short-term buffer cleared. Long-term memory is still intact though!"
    )


async def cmd_ingest(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Ingesting inbox files and obsidian vault files")
    from ingestion.sources.local_files import collect_local_files , collect_obsidian_files
    from ingestion.pipeline import ingest_many
    items = collect_local_files()
    obsidian_items = collect_obsidian_files()
    items.extend(obsidian_items)
    if not items:
        await update.message.reply_text(
            "Inbox is empty. Drop .txt or .md files into data/inbox/ "
        )
        return
    ingest_many(items, store)
    await update.message.reply_text(
        f"Done! Ingested {len(items)} file(s).\n"
        f"Document chunks in store: {store.count()}"
    )


async def cmd_memory(update: Update, context: ContextTypes.DEFAULT_TYPE):
    doc_count   = store.count()
    convo_count = convo.count()
    await update.message.reply_text(
        f"Memory Stats\n\n"
        f"Document chunks: {doc_count}\n"
        f"Conversation turns: {convo_count}"
    )


async def cmd_save(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id     = update.effective_chat.id
    history_str = buffer.get_history_str(chat_id)

    if not history_str.strip():
        await update.message.reply_text(
            "Nothing in the current buffer to save. Have a conversation first."
        )
        return

    status_msg = await update.message.reply_text(
        "Saving chat...\n"
        "① Writing TXT\n"
        "② Summarizing with LLM\n"
        "③ Embedding & indexing into ChromaDB"
    )

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── Step 1: Save raw TXT ─────────────────────────────────────────────────
    try:
        txt_path = _save_chat_to_txt(chat_id, history_str, timestamp)
    except Exception as e:
        await status_msg.edit_text(f"TXT save failed: {e}")
        return

    await status_msg.edit_text(
        f"① TXT saved → `{txt_path}`\n"
        f"② Summarizing with LLM...",
        parse_mode="Markdown"
    )

    # ── Step 2: LLM summarization ────────────────────────────────────────────
    try:
        summary = _summarize_with_llm(history_str)
    except Exception as e:
        await status_msg.edit_text(
            f"① TXT saved → `{txt_path}`\n"
            f"② LLM summarization failed: {e}",
            parse_mode="Markdown"
        )
        return

    await status_msg.edit_text(
        f"1. TXT saved → `{txt_path}`\n"
        f"2. Summary generated ✓\n"
        f"3. Embedding & indexing...",
        parse_mode="Markdown"
    )

   # ── Step 3: Embed summary + store in ChromaDB ────────────────────────────
    try:
        summary_embedding = embed_text(summary)
        chunk_id = hashlib.md5(
            f"saved_chat:{chat_id}:{timestamp}".encode()
        ).hexdigest()

        store.upsert([{
            "id"       : chunk_id,
            "embedding": summary_embedding,
            "text"     : summary,
            "metadata" : {
                "source"   : "saved_chat",
                "chat_id"  : str(chat_id),
                "timestamp": timestamp,
                "txt_path" : txt_path,
            },
        }])
    except Exception as e:
        await status_msg.edit_text(
            f"1. TXT saved → `{txt_path}`\n"
            f"2. Summary generated ✓\n"
            f"3. ChromaDB indexing failed: {e}",
            parse_mode="Markdown"
        )
        return

    # ── Done ─────────────────────────────────────────────────────────────────
    preview = summary[:280] + ("..." if len(summary) > 280 else "")
    await status_msg.edit_text(
        f"✓ Chat saved and indexed\n\n"
        f"*File:* `{txt_path}`\n"
        f"*Chunks in store:* {store.count()}\n\n"
        f"*Memory document preview:*\n{preview}",
        parse_mode="Markdown"
    )

    print(f"[cmd_save] TXT: {txt_path}")
    print(f"[cmd_save] Summary ({len(summary)} chars):\n{summary}\n")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id  = update.effective_chat.id
    user_msg = update.message.text.strip()

    if not user_msg:
        return

    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    history_str     = buffer.get_history_str(chat_id)
    enriched_query  = expand_query(user_msg, history_str)
    query_embedding = embed_text(enriched_query)

    past_turns    = convo.retrieve_relevant(
        query_embedding, top_k=TOP_K_RETRIEVAL, chat_id=chat_id
    )
    long_term_mem = convo.format_for_prompt(past_turns)

    doc_chunks  = store.query(query_embedding, top_k=TOP_K_RETRIEVAL)
    doc_context = (
        "\n\n---\n\n".join(doc_chunks)
        if doc_chunks
        else "No relevant documents found."
    )

    prompt = RAG_PROMPT_TEMPLATE.format(
        system_prompt    = SYSTEM_PROMPT,
        long_term_memory = long_term_mem,
        doc_context      = doc_context,
        history          = history_str,
        query            = user_msg,
    )

    sent_message = await update.message.reply_text("▍")

    print("\n" + "=" * 60)
    print(" RETRIEVED DOCUMENT CHUNKS:")
    print("=" * 60)
    print(doc_context)
    print("\n" + "=" * 60)
    print(" FINAL ASSEMBLED PROMPT:")
    print("=" * 60)
    print(prompt)
    print("=" * 60 + "\n")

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

    full_reply = format_for_telegram(accumulated)
    if not full_reply:
        full_reply = "(no response)"

    try:
        await sent_message.edit_text(full_reply)
    except Exception:
        pass

    assistant_embedding = embed_text(full_reply)
    convo.store_turn("user",      user_msg,   query_embedding,     chat_id)
    convo.store_turn("assistant", full_reply, assistant_embedding, chat_id)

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
    app.add_handler(CommandHandler("save",   cmd_save))
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)
    )

    return app