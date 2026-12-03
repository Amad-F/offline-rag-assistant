"""Build or update the vector index from the files in DATA_DIR.

Only new or modified files are re-embedded; chunks from unchanged files are kept and
chunks from deleted files are dropped. On an 8 GB laptop re-embedding everything
after every upload was the slowest part of the original version.

Run:  python -m app.indexer
"""

from collections.abc import Callable
from pathlib import Path

from . import config
from .chunking import chunk_text
from .loaders import extract_text

ProgressFn = Callable[[int], None]

_embedder = None


def get_embedder():
    """Load the sentence-transformers model once and reuse it."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    return _embedder


def embed(texts: list[str]) -> list[list[float]]:
    # Normalised vectors make L2 distance rank results the same way cosine similarity would.
    vectors = get_embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    return [v.tolist() for v in vectors]


def list_files(data_dir: Path) -> list[Path]:
    if not data_dir.exists():
        return []
    return sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS)


def open_table(db_dir: Path | None = None):
    """Return the LanceDB table, or None if nothing has been indexed yet."""
    import lancedb

    db = lancedb.connect(str(db_dir or config.DB_DIR))
    try:
        return db.open_table(config.TABLE_NAME)
    except Exception:  # LanceDB raises different errors across versions when the table is missing
        return None


def read_rows(table) -> list[dict]:
    if table is None:
        return []
    return table.to_arrow().to_pylist()


def build_index(
    data_dir: Path | None = None,
    db_dir: Path | None = None,
    progress: ProgressFn | None = None,
) -> dict:
    """Sync the index with the data folder. Returns a small summary dict."""
    import lancedb

    data_dir = Path(data_dir or config.DATA_DIR)
    db_dir = Path(db_dir or config.DB_DIR)
    report = progress or (lambda pct: None)
    report(0)

    files = list_files(data_dir)
    existing = read_rows(open_table(db_dir))
    indexed_mtime = {row["source"]: row["mtime"] for row in existing}

    current = {f.name: f.stat().st_mtime for f in files}
    unchanged = {name for name, mtime in current.items() if indexed_mtime.get(name) == mtime}
    to_embed = [f for f in files if f.name not in unchanged]

    rows = [row for row in existing if row["source"] in unchanged]
    for i, path in enumerate(to_embed, start=1):
        print(f"Indexing {path.name}")
        chunks = chunk_text(extract_text(path), config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        if chunks:
            for chunk_id, (text, vector) in enumerate(zip(chunks, embed(chunks))):
                rows.append(
                    {
                        "vector": vector,
                        "text": text,
                        "source": path.name,
                        "chunk_id": chunk_id,
                        "mtime": current[path.name],
                    }
                )
        else:
            print(f"  no text found in {path.name}, skipping")
        report(int(100 * i / (len(to_embed) + 1)))

    removed = sorted(set(indexed_mtime) - set(current))
    db = lancedb.connect(str(db_dir))
    if not to_embed and not removed and existing:
        pass  # nothing changed, leave the table alone
    elif rows:
        db.create_table(config.TABLE_NAME, data=rows, mode="overwrite")
    else:
        try:
            db.drop_table(config.TABLE_NAME)
        except Exception:
            pass

    report(100)
    summary = {
        "files": len(files),
        "embedded": [f.name for f in to_embed],
        "unchanged": sorted(unchanged),
        "removed": removed,
        "chunks": len(rows),
    }
    print(
        f"Done: {summary['chunks']} chunks from {summary['files']} files "
        f"({len(to_embed)} embedded, {len(unchanged)} unchanged, {len(removed)} removed)"
    )
    return summary


if __name__ == "__main__":
    build_index()
