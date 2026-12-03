"""Recursive character splitter.

Same idea as LangChain's RecursiveCharacterTextSplitter: try to split on paragraph
breaks first, then lines, then sentences, then words, so chunks end at natural
boundaries where possible. Written out here to keep the dependency list short.
"""

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]

    sep = separators[0]
    rest = separators[1:]
    if sep == "":
        return [text[i : i + size] for i in range(0, len(text), size)]

    pieces = text.split(sep)
    out: list[str] = []
    for i, piece in enumerate(pieces):
        if i < len(pieces) - 1:
            piece += sep  # keep the separator so sentences don't lose their full stop
        if len(piece) <= size:
            out.append(piece)
        else:
            out.extend(_split(piece, size, rest or [""]))
    return out


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    """Split text into chunks of at most `size` characters with roughly `overlap` characters shared."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be between 0 and size - 1")

    text = text.strip()
    if not text:
        return []

    pieces = _split(text, size, SEPARATORS)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) <= size:
            current += piece
            continue
        if current.strip():
            chunks.append(current.strip())
        # carry the tail of the previous chunk forward so context isn't cut mid-thought
        tail = current[-overlap:] if overlap else ""
        if " " in tail:
            tail = tail[tail.index(" ") + 1 :]  # don't start on half a word
        current = tail + piece if len(tail) + len(piece) <= size else piece
    if current.strip():
        chunks.append(current.strip())
    return chunks
