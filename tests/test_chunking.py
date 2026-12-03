import pytest

from app.chunking import chunk_text


def test_empty_text_gives_no_chunks():
    assert chunk_text("   \n  ") == []


def test_short_text_is_one_chunk():
    assert chunk_text("Annual leave is 27 days.", size=100, overlap=10) == ["Annual leave is 27 days."]


def test_chunks_respect_size_limit():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    chunks = chunk_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_consecutive_chunks_overlap():
    sentences = " ".join(f"Sentence number {i} is here." for i in range(80))
    chunks = chunk_text(sentences, size=200, overlap=60)
    for first, second in zip(chunks, chunks[1:]):
        tail_words = first.split()[-3:]
        assert any(w in second for w in tail_words)


def test_nothing_is_lost():
    words = [f"w{i}" for i in range(500)]
    chunks = chunk_text(" ".join(words), size=120, overlap=0)
    joined = " ".join(chunks).split()
    assert joined == words


def test_very_long_word_is_hard_split():
    chunks = chunk_text("x" * 1000, size=300, overlap=0)
    assert all(len(c) <= 300 for c in chunks)
    assert "".join(chunks) == "x" * 1000


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_arguments(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("some text", size=size, overlap=overlap)
