import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging
from memory.vector_store import VectorStore
from memory.conversation_store import ConversationStore
from memory.buffer import ConversationBuffer
from ingestion.sources.local_files import collect_local_files, collect_obsidian_files
from ingestion.pipeline import ingest_many
import bot.telegram_bot as telegram_bot

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO
)
log = logging.getLogger(__name__)


def main():
    log.info("Starting Local AI Assistant...")

    # Init all memory layers
    store  = VectorStore()         # document store
    convo  = ConversationStore()   # long-term conversation memory
    buffer = ConversationBuffer()  # short-term in-memory buffer
    obsidian_vault = None          

    # Inject into bot
    telegram_bot.init(store, convo, buffer)

    # Ingest inbox files on startup
    log.info("Checking inbox for new files...")
    items = collect_local_files()
    obsidian_items = collect_obsidian_files()
    items.extend(obsidian_items)
    if items:
        ingest_many(items, store)
        log.info(f"Startup ingestion complete. Document store: {store.count()} chunks.")
    else:
        log.info(f"Inbox empty. Document store: {store.count()} chunks. "
                 f"Conversation memory: {convo.count()} turns.")

    # Start bot
    log.info("Bot running. Waiting for messages...")
    app = telegram_bot.build_app()
    app.run_polling()


if __name__ == "__main__":
    main()