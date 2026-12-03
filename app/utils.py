"""Small helpers that don't need any third-party packages."""

import re
from pathlib import PurePosixPath, PureWindowsPath

_UNSAFE = re.compile(r"[^\w.\- ()]+")


def safe_filename(name: str | None, allowed: tuple[str, ...]) -> str | None:
    """Return a filename that is safe to write into the data folder, or None if it should be rejected.

    Strips any directory part (both / and \\ separators), so "../../etc/passwd" or
    "C:\\Windows\\x.docx" can't escape the upload folder.
    """
    if not name:
        return None
    base = PureWindowsPath(PurePosixPath(name).name).name
    base = _UNSAFE.sub("_", base).strip(" .")
    if not base:
        return None
    ext = next((e for e in allowed if base.lower().endswith(e.lower())), None)
    if ext is None or len(base) == len(ext):
        return None
    stem = base[: -len(ext)][:120]
    return stem + base[-len(ext) :]
