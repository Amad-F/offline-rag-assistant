import docx

from app.loaders import extract_text


def test_reads_markdown_and_text(tmp_path):
    md = tmp_path / "notes.md"
    md.write_text("# Title\nSome text", encoding="utf-8")
    txt = tmp_path / "notes.txt"
    txt.write_text("plain", encoding="utf-8")
    assert "Some text" in extract_text(md)
    assert extract_text(txt) == "plain"


def test_reads_docx_paragraphs_and_tables(tmp_path):
    path = tmp_path / "policy.docx"
    doc = docx.Document()
    doc.add_paragraph("Purchasing thresholds")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Up to 100,000"
    table.cell(0, 1).text = "Department head"
    table.cell(1, 0).text = "Above 3,000,000"
    table.cell(1, 1).text = "Board of Governors"
    doc.save(path)

    text = extract_text(path)
    assert "Purchasing thresholds" in text
    assert "Above 3,000,000 | Board of Governors" in text


def test_unsupported_or_broken_files_return_empty(tmp_path):
    exe = tmp_path / "tool.exe"
    exe.write_bytes(b"MZ")
    broken = tmp_path / "broken.docx"
    broken.write_bytes(b"not really a docx")
    assert extract_text(exe) == ""
    assert extract_text(broken) == ""
