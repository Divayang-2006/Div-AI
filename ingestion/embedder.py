import ollama
from config.settings import EMBED_MODEL


def embed_text(text: str) -> list[float]:
    """Embed a single string. Returns float vector."""
    response = ollama.embeddings(model=EMBED_MODEL, prompt=text)
    return response["embedding"]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings. Returns list of float vectors."""
    return [embed_text(t) for t in texts]