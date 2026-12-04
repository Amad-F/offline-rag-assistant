from app.indexer import list_files, source_name


def test_list_files_walks_subfolders_and_skips_hidden(tmp_path):
    (tmp_path / "HR").mkdir()
    (tmp_path / ".git").mkdir()
    (tmp_path / "policy.md").write_text("a")
    (tmp_path / "HR" / "leave.docx").write_bytes(b"")
    (tmp_path / "HR" / "~$leave.docx").write_bytes(b"")  # Word lock file
    (tmp_path / ".git" / "notes.txt").write_text("a")
    (tmp_path / "photo.jpg").write_bytes(b"")

    names = [source_name(p, tmp_path) for p in list_files(tmp_path)]
    assert names == ["HR/leave.docx", "policy.md"]


def test_list_files_on_missing_folder(tmp_path):
    assert list_files(tmp_path / "nope") == []
