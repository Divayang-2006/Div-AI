import re


def format_for_telegram(text: str) -> str:
    """
    Telegram supports a limited subset of Markdown (MarkdownV2).
    This cleans LLM output to avoid parse errors while keeping readability.
    Strategy: send as plain text, escape special chars.
    """
    # Strip think tags some models (qwen3) output
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()