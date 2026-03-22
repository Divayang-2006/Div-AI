from collections import deque
from config.settings import MAX_BUFFER_TURNS


class ConversationBuffer:
    """
    Keeps the last N turns (user + assistant pairs) in memory.
    Resets when the bot restarts — ephemeral by design.
    For multi-user Telegram support, keyed by chat_id.
    """

    def __init__(self):
        self._buffers: dict[int, deque] = {}

    def _get(self, chat_id: int) -> deque:
        if chat_id not in self._buffers:
            self._buffers[chat_id] = deque(maxlen=MAX_BUFFER_TURNS * 2)
        return self._buffers[chat_id]

    def add(self, chat_id: int, role: str, content: str):
        """role: 'user' or 'assistant'"""
        self._get(chat_id).append({"role": role, "content": content})

    def get_history_str(self, chat_id: int) -> str:
        """Returns formatted string for prompt injection."""
        buf = self._get(chat_id)
        if not buf:
            return "No prior conversation."
        lines = []
        for turn in buf:
            prefix = "User" if turn["role"] == "user" else "Assistant"
            lines.append(f"{prefix}: {turn['content']}")
        return "\n".join(lines)

    def get_history_messages(self, chat_id: int) -> list[dict]:
        """Returns raw list of {role, content} dicts."""
        return list(self._get(chat_id))

    def clear(self, chat_id: int):
        self._buffers.pop(chat_id, None)
