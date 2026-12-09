"""A report's record of the KB it read."""

from __future__ import annotations

from pathlib import Path

from pelinker.kb.registry import kb_provenance


def test_a_curated_edit_keeps_the_path_and_changes_the_hash(tmp_path: Path) -> None:
    kb = tmp_path / "kb.csv"
    kb.write_text("entity_id,label\nRO.1,regulates\n", encoding="utf-8")
    before = kb_provenance(kb)
    kb.write_text("entity_id,label\nRO.1,regulates\nRO.2,binds\n", encoding="utf-8")
    after = kb_provenance(kb)

    assert before["kb_csv_path"] == after["kb_csv_path"] == str(kb)
    assert before["kb_sha256"] != after["kb_sha256"]
    assert len(after["kb_sha256"]) == 64
