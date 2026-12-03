import pytest

from app.utils import safe_filename

ALLOWED = (".docx", ".pdf", ".pptx", ".txt", ".md")


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Budget 2026.docx", "Budget 2026.docx"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("..\\..\\Windows\\evil.pdf", "evil.pdf"),
        ("C:\\Users\\me\\report.PDF", "report.PDF"),
        ("weird<>name?.md", "weird_name_.md"),
    ],
)
def test_safe_names(name, expected):
    assert safe_filename(name, ALLOWED) == expected


@pytest.mark.parametrize("name", [None, "", "script.py", "archive.zip", ".docx", "...", "/"])
def test_rejected_names(name):
    assert safe_filename(name, ALLOWED) is None


def test_long_names_keep_their_extension():
    result = safe_filename("a" * 400 + ".docx", ALLOWED)
    assert result.endswith(".docx")
    assert len(result) <= 125
