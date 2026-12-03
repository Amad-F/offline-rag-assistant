"""Turn supported files into plain text."""

from pathlib import Path


def read_docx(path: Path) -> str:
    import docx

    doc = docx.Document(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    # policy documents often keep the important numbers in tables
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def read_pdf(path: Path) -> str:
    import pypdf

    reader = pypdf.PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_pptx(path: Path) -> str:
    import pptx

    deck = pptx.Presentation(str(path))
    parts = []
    for slide in deck.slides:
        for shape in slide.shapes:
            text = getattr(shape, "text", "")
            if text and text.strip():
                parts.append(text.strip())
    return "\n".join(parts)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


READERS = {
    ".docx": read_docx,
    ".pdf": read_pdf,
    ".pptx": read_pptx,
    ".txt": read_text,
    ".md": read_text,
}


def extract_text(path: Path) -> str:
    """Return the text of a file, or an empty string if it can't be read."""
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        return ""
    try:
        return reader(path)
    except Exception as exc:  # a single corrupt file shouldn't stop the whole index
        print(f"Could not read {path.name}: {exc}")
        return ""
