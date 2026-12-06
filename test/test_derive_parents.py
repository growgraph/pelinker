"""The parents side table is written beside the pairs KB, which stays untouched."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "run" / "preprocessing" / "derive_parents.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("derive_parents", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dp = _load_module()


def _write_inputs(tmp_path: Path, *, with_parents: bool = True) -> tuple[Path, Path]:
    kb = tmp_path / "kb.pairs.csv"
    pd.DataFrame(
        {
            "entity_id": ["RO.12", "PEL.2"],
            "label": ["positively regulates", "binds"],
            "is_canonical": [True, True],
        }
    ).to_csv(kb, index=False)
    ro_frame = pd.DataFrame(
        {"entity_id": ["RO.12", "RO.10"], "parent_entity_id": ["RO.10", None]}
    )
    if not with_parents:
        ro_frame = ro_frame.drop(columns="parent_entity_id")
    ro = tmp_path / "ro.csv"
    ro_frame.to_csv(ro, index=False)
    return kb, ro


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_side_table_is_written_and_the_kb_is_only_read(tmp_path: Path) -> None:
    kb, ro = _write_inputs(tmp_path)
    out = tmp_path / "kb.parents.csv"
    before = _digest(kb)

    result = CliRunner().invoke(
        dp.main,
        ["--kb-csv-path", str(kb), "--ro-csv-path", str(ro), "--output-path", str(out)],
    )

    assert result.exit_code == 0, result.output
    assert _digest(kb) == before
    table = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert table.to_dict(orient="records") == [
        {"entity_id": "RO.12", "parent_entity_id": "RO.10", "in_kb": "True"},
        {"entity_id": "PEL.2", "parent_entity_id": "", "in_kb": "True"},
        {"entity_id": "RO.10", "parent_entity_id": "", "in_kb": "False"},
    ]


def test_an_ro_table_without_parents_is_refused(tmp_path: Path) -> None:
    kb, ro = _write_inputs(tmp_path, with_parents=False)
    out = tmp_path / "kb.parents.csv"

    result = CliRunner().invoke(
        dp.main,
        ["--kb-csv-path", str(kb), "--ro-csv-path", str(ro), "--output-path", str(out)],
    )

    assert result.exit_code != 0
    assert "parent_entity_id" in result.output
    assert not out.exists()
