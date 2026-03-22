import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging
from memory.vector_store import VectorStore
from memory.buffer import ConversationBuffer
from ingestion.sources.local_files import collect_local_files
from ingestion.pipeline import ingest_many
import bot.telegram_bot as telegram_bot

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO
)
log = logging.getLogger(__name__)


def main():
    log.info("Starting Local AI Assistant...")

    # Init shared state
    store  = VectorStore()
    buffer = ConversationBuffer()

    # Inject into bot module
    telegram_bot.init(store, buffer)

    # Ingest inbox files on startup (idempotent — upsert by content hash)
    log.info("Checking inbox for new files...")
    items = collect_local_files()
    if items:
        ingest_many(items, store)
        log.info(f"Startup ingestion complete. Store has {store.count()} chunks.")
    else:
        log.info(f"Inbox empty. Store has {store.count()} existing chunks.")

    # Start Telegram bot (blocking)
    log.info("Bot running. Waiting for messages...")
    app = telegram_bot.build_app()
    app.run_polling()


if __name__ == "__main__":
    main()