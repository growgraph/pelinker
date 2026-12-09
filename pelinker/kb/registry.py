"""Which KB file a run read.

A run names its KB by an explicit path; nothing resolves a KB by version. A curated edit
keeps the path and changes the content, so every report that reads a KB records both.
"""

import pathlib

from pelinker.kb.classes import file_sha256


def kb_provenance(path: str | pathlib.Path) -> dict[str, str]:
    """The KB a report was made against: its path and the sha256 of its bytes."""
    return {"kb_csv_path": str(path), "kb_sha256": file_sha256(path)}
