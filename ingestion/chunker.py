from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ".", " ", ""]
)


def chunk_text(text: str, metadata: dict = None) -> list[dict]:
    """
    Splits text into chunks.
    Returns list of {text, metadata}.
    """
    metadata = metadata or {}
    raw_chunks = _splitter.split_text(text)
    return [{"text": c, "metadata": metadata} for c in raw_chunks]