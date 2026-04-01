from pathlib import Path
from datetime import datetime
from config.settings import INBOX_PATH, OBSIDIAN_VAULT_PATH



def collect_local_files() -> list[dict]:
    """
    Reads all .txt and .md files from the inbox folder.
    Returns list of {text, metadata} ready for the ingestion pipeline.
    """
    inbox = Path(INBOX_PATH)
    inbox.mkdir(parents=True, exist_ok=True)

    items = []
    for filepath in inbox.glob("**/*"):
        if filepath.suffix not in (".txt", ".md"):
            continue
        try:
            text = filepath.read_text(encoding="utf-8").strip()
            if not text:
                continue
            items.append({
                "text": text,
                "metadata": {
                    "source": str(filepath.resolve()),
                    "type":   "local_file",
                    "date":   datetime.now().strftime("%Y-%m-%d"),
                }
            })
            print(f"[LocalFiles] Read: {filepath.name}")
        except Exception as e:
            print(f"[LocalFiles] Failed to read {filepath.name}: {e}")

    return items

def collect_obsidian_files() -> list[dict]:
    """
    Reads all .txt and .md files from the obsidian vault.
    Returns list of {text, metadata} ready for the ingestion pipeline.
    """
    inbox = Path(OBSIDIAN_VAULT_PATH)
    inbox.mkdir(parents=True, exist_ok=True)

    items = []
    for filepath in inbox.glob("**/*"):
        if filepath.suffix not in (".txt", ".md"):
            continue
        try:
            text = filepath.read_text(encoding="utf-8").strip()
            if not text:
                continue
            items.append({
                "text": text,
                "metadata": {
                    "source": str(filepath.resolve()),
                    "type":   "obsidian_file",
                    "date":   datetime.now().strftime("%Y-%m-%d"),
                }
            })
            print(f"[ObsidianFiles] Read: {filepath.name}")
        except Exception as e:
            print(f"[ObsidianFiles] Failed to read {filepath.name}: {e}")

    return items