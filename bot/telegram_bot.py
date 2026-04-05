import ollama
import os
import datetime
import hashlib
import re
import importlib
from typing import Any
from telegram import Update
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler,
    ContextTypes, filters
)

from config.settings import (
    TELEGRAM_TOKEN, LLM_MODEL_2, LLM_KEEP_ALIVE, TOP_K_RETRIEVAL, TAVILY_API_KEY
)
from config.prompts import SYSTEM_PROMPT, RAG_PROMPT_TEMPLATE, WEB_SEARCH_RESPONSE_PROMPT, CALENDAR_RESPONSE_PROMPT, TASK_RESPONSE_PROMPT, INTENT_PROMPT, SUMMARIZE_PROMPT
from memory.vector_store import VectorStore
from memory.conversation_store import ConversationStore
from memory.buffer import ConversationBuffer
from ingestion.embedder import embed_text
from bot.formatter import format_for_telegram
from GoogleCalender.connect import (
    get_upcoming_events,
    format_events_for_prompt,
    get_tasks,
    update_task,
    format_tasks_for_prompt,
)


# ── Shared state ──────────────────────────────────────────────────────────────
store:  VectorStore        = None
convo:  ConversationStore  = None
buffer: ConversationBuffer = None

SAVED_CHATS_DIR = "data/saved_chats"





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
        model      = LLM_MODEL_2,
        keep_alive = LLM_KEEP_ALIVE,
        messages   = [{"role": "user", "content": prompt}],
        stream     = False,
    )
    return response["message"]["content"].strip()


def _extract_max_results(user_msg: str) -> int:
    nums = re.findall(r"\b(\d{1,2})\b", user_msg)
    if not nums:
        return 10
    return min(max(int(nums[0]), 1), 20)


def _extract_tavily_context(query: str, max_results: int = 5) -> str:
    if not TAVILY_API_KEY:
        return "Tavily API key is missing. Set TAVILY_API_KEY in .env"

    try:
        tavily_module = importlib.import_module("tavily")
        TavilyClient = getattr(tavily_module, "TavilyClient")
    except Exception as e:
        return f"Tavily client import failed: {e}"

    try:
        client = TavilyClient(api_key=TAVILY_API_KEY)
        result = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
            include_answer=True,
        )
    except Exception as e:
        return f"Tavily search failed: {e}"

    answer = result.get("answer") or ""
    results = result.get("results", [])
    if not answer and not results:
        return "No relevant web results found."

    lines = []
    if answer:
        lines.append(f"Tavily answer: {answer}")

    lines.append("Top web results:")
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "(No title)")
        url = item.get("url", "")
        content = (item.get("content") or "").strip().replace("\n", " ")
        if len(content) > 300:
            content = content[:300] + "..."
        lines.append(f"{idx}. {title}")
        if url:
            lines.append(f"   URL: {url}")
        if content:
            lines.append(f"   Snippet: {content}")

    return "\n".join(lines)


def _extract_task_id(user_msg: str) -> str | None:
    msg = user_msg.strip()
    patterns = [
        r"(?:task\s*id|id)\s*[:=]\s*([A-Za-z0-9_-]+)",
        r"mark\s+task\s+([A-Za-z0-9_-]+)\s+(?:done|complete|completed)",
        r"update\s+task\s+([A-Za-z0-9_-]+)",
    ]
    for pattern in patterns:
        m = re.search(pattern, msg, flags=re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def _extract_task_update_payload(user_msg: str) -> dict[str, Any]:
    msg = user_msg.strip()
    payload: dict[str, Any] = {
        "task_id": _extract_task_id(msg),
        "title": None,
        "notes": None,
        "due": None,
        "status": None,
    }

    if re.search(r"\b(done|complete|completed|finish|finished)\b", msg, flags=re.IGNORECASE):
        payload["status"] = "completed"
    elif re.search(r"\b(reopen|re-open|todo|not done|pending)\b", msg, flags=re.IGNORECASE):
        payload["status"] = "needsAction"

    # key=value format support, e.g. title=Buy milk
    for key in ("title", "notes", "due", "status"):
        m = re.search(rf"\b{key}\s*=\s*(.+?)(?=\s+\w+\s*=|$)", msg, flags=re.IGNORECASE)
        if m:
            payload[key] = m.group(1).strip().strip('"')

    if isinstance(payload.get("status"), str):
        s = payload["status"].lower()
        if s in ("done", "complete", "completed"):
            payload["status"] = "completed"
        elif s in ("todo", "pending", "open", "needsaction"):
            payload["status"] = "needsAction"

    return payload


def _wants_task_update(user_msg: str) -> bool:
    return bool(
        re.search(
            r"\b(update|edit|change|rename|mark|complete|completed|done|reopen)\b",
            user_msg,
            flags=re.IGNORECASE,
        )
    )


def _execute_task_update_from_message(user_msg: str) -> str:
    payload = _extract_task_update_payload(user_msg)
    task_id = payload.get("task_id")

    if not task_id:
        return (
            "Task update requested but task ID is missing. "
            "Use format like: update task id=<TASK_ID> status=completed"
        )

    try:
        updated = update_task(
            task_id=task_id,
            title=payload.get("title"),
            notes=payload.get("notes"),
            due=payload.get("due"),
            status=payload.get("status"),
        )
    except Exception as e:
        return f"Task update failed: {e}"

    return (
        "Task updated successfully.\n"
        f"ID: {updated['id']}\n"
        f"Title: {updated['title']}\n"
        f"Status: {updated['status']}\n"
        f"Due: {updated.get('due') or '(none)'}"
    )


def classify_intent(user_msg: str, history_str: str) -> str:
    lower_msg = user_msg.lower()

    quick_keywords = [
        "calendar", "schedule", "meeting", "meetings", "event", "events",
        "availability", "available", "free", "busy", "appointment", "appointments"
    ]
    if any(k in lower_msg for k in quick_keywords):
        return "CALENDAR_TOOL"

    task_keywords = [
        "task", "tasks", "todo", "to-do", "checklist", "pending", "complete task",
        "mark done", "mark complete", "reopen task",
    ]
    if any(k in lower_msg for k in task_keywords):
        return "TASK_TOOL"

    web_keywords = [
        "latest", "news", "current", "today", "breaking", "recent", "update",
        "price", "stock", "weather", "trend", "trending", "release", "announced"
    ]
    if any(k in lower_msg for k in web_keywords):
        return "WEB_SEARCH_TOOL"

    prompt = INTENT_PROMPT.format(history=history_str[-2000:], query=user_msg)
    response = ollama.chat(
        model=LLM_MODEL_2,
        keep_alive=LLM_KEEP_ALIVE,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
    )
    label = response["message"]["content"].strip().upper()
    if "CALENDAR_TOOL" in label:
        return "CALENDAR_TOOL"
    if "TASK_TOOL" in label:
        return "TASK_TOOL"
    if "WEB_SEARCH_TOOL" in label:
        return "WEB_SEARCH_TOOL"
    return "DIRECT_ANSWER"


# ── Handlers ──────────────────────────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hey! Div here Your local AI assistant — online and remembering everything.\n\n"
        "/clear  — reset short-term conversation buffer\n"
        "/ingest — re-index inbox files\n"
        "/memory — show memory stats\n"
        "/save   — save chat to TXT and index into long-term memory\n"
        "/div <message> — get a reply from Div"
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
        "1 Writing TXT\n"
        "2 Summarizing with LLM\n"
        "3 Embedding & indexing into ChromaDB"
    )

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── Step 1: Save raw TXT ─────────────────────────────────────────────────
    try:
        txt_path = _save_chat_to_txt(chat_id, history_str, timestamp)
    except Exception as e:
        await status_msg.edit_text(f"TXT save failed: {e}")
        return

    await status_msg.edit_text(
        f"1. TXT saved → `{txt_path}`\n"
        f"2. Summarizing with LLM...",
        parse_mode="Markdown"
    )

    # ── Step 2: LLM summarization ────────────────────────────────────────────
    try:
        summary = _summarize_with_llm(history_str)
    except Exception as e:
        await status_msg.edit_text(
            f"1. TXT saved → `{txt_path}`\n"
            f"2. LLM summarization failed: {e}",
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
    input_text = update.message.text.strip()
    if "/div" in input_text.lower():
        await handle_response(update, context)
    else:
        await handle_remember(update, context)


async def cmd_div(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.message is None:
        return

    user_msg = " ".join(context.args).strip()
    if not user_msg:
        await update.message.reply_text("Use /div <message> to chat with Div.")
        return

    await handle_response(update, context, user_msg=user_msg)


async def handle_remember(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id     = update.effective_chat.id
    history_str = buffer.get_history_str(chat_id)

    if not history_str.strip():
        await update.message.reply_text(
            "Nothing in the current buffer to remember. Have a conversation first."
        )
        return

    status_msg = await update.message.reply_text(
        "Remembering conversation...\n"
        "1 Summarizing with LLM\n"
        "2 Embedding & indexing into ChromaDB"
    )

    # ── Step 1: LLM summarization ────────────────────────────────────────────
    try:
        summary = _summarize_with_llm(history_str)
    except Exception as e:
        await status_msg.edit_text(f"LLM summarization failed: {e}")
        return

    await status_msg.edit_text(
        f"1. Summary generated ✓\n"
        f"2. Embedding & indexing...",
    )

   # ── Step 2: Embed summary + store in ChromaDB ────────────────────────────
    try:
        summary_embedding = embed_text(summary)
        chunk_id = hashlib.md5(
            f"remembered_chat:{chat_id}:{datetime.datetime.now().isoformat()}".encode()
        ).hexdigest()

        store.upsert([{
            "id"       : chunk_id,
            "embedding": summary_embedding,
            "text"     : summary,
            "metadata" : {
                "source"   : "remembered_chat",
                "chat_id"  : str(chat_id),
                "timestamp": datetime.datetime.now().isoformat(),
            },
        }])
    except Exception as e:
        await status_msg.edit_text(f"ChromaDB indexing failed: {e}")
        return

    preview = summary[:280] + ("..." if len(summary) > 280 else "")
    await status_msg.edit_text(
        f"✓ Conversation remembered and indexed\n\n"
        f"*Chunks in store:* {store.count()}\n\n"
        f"*Memory document preview:*\n{preview}",
        parse_mode="Markdown"
    )

async def handle_response(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    user_msg: str | None = None,
):
    chat_id  = update.effective_chat.id
    user_msg = (user_msg if user_msg is not None else update.message.text.strip())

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

    intent = "DIRECT_ANSWER"
    try:
        print("Intent Classification Input:")
        print(f"User message: {user_msg}")
        print(f"History: {history_str}")
        intent = classify_intent(user_msg, history_str)
    except Exception as e:
        print(f"[intent] classifier failed, fallback to direct answer: {e}")

    if intent == "CALENDAR_TOOL":
        try:
            max_results = _extract_max_results(user_msg)
            events = get_upcoming_events(max_results=max_results)
            calendar_context = format_events_for_prompt(events)
        except Exception as e:
            calendar_context = f"Google Calendar fetch failed: {e}"

        prompt = CALENDAR_RESPONSE_PROMPT.format(
            system_prompt=SYSTEM_PROMPT,
            calendar_context=calendar_context,
            long_term_memory=long_term_mem,
            doc_context=doc_context,
            history=history_str,
            query=user_msg,
        )
    elif intent == "TASK_TOOL":
        task_action_result = "No task update requested."

        if _wants_task_update(user_msg):
            task_action_result = _execute_task_update_from_message(user_msg)

        try:
            tasks = get_tasks(max_results=20)
            task_context = format_tasks_for_prompt(tasks)
        except Exception as e:
            task_context = f"Google Tasks fetch failed: {e}"

        prompt = TASK_RESPONSE_PROMPT.format(
            system_prompt=SYSTEM_PROMPT,
            task_action_result=task_action_result,
            task_context=task_context,
            long_term_memory=long_term_mem,
            doc_context=doc_context,
            history=history_str,
            query=user_msg,
        )
    elif intent == "WEB_SEARCH_TOOL":
        web_context = _extract_tavily_context(user_msg, max_results=5)
        prompt = WEB_SEARCH_RESPONSE_PROMPT.format(
            system_prompt=SYSTEM_PROMPT,
            web_context=web_context,
            long_term_memory=long_term_mem,
            doc_context=doc_context,
            history=history_str,
            query=user_msg,
        )
    else:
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
    print(f"Intent route: {intent}")
    print(prompt)
    print("=" * 60 + "\n")

    accumulated  = ""
    last_edited  = ""
    EDIT_EVERY_N = 25

    try:
        stream = ollama.chat(
            model      = LLM_MODEL_2,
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
    app.add_handler(CommandHandler("div",    cmd_div))
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)
    )

    return app