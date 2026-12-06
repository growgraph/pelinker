"""The property hierarchy side table: building it, reading it, and subsumption."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pelinker.kb.parents import (
    PARENTS_COLUMNS,
    ancestors,
    in_subsumption,
    load_parents,
    parents_table,
    split_parents,
)

# RO.12 < RO.10 < RO.5 (outside the KB) < BFO.1; RO.12 < BFO.9; PEL.2 is not in RO.
_RO = pd.DataFrame(
    {
        "entity_id": ["RO.12", "RO.12", "RO.10", "RO.5", "BFO.1", "BFO.9", "RO.7"],
        "parent_entity_id": [
            "BFO.9|RO.10",
            "BFO.9|RO.10",
            "RO.5",
            "BFO.1",
            None,
            None,
            "RO.5",
        ],
    }
)
_KB = ["RO.12", "PEL.2", "RO.10", "BFO.1", "BFO.9"]


@pytest.fixture
def table() -> pd.DataFrame:
    return parents_table(_KB, _RO)


def test_split_parents_reads_the_separator_and_missing_cells() -> None:
    assert split_parents("BFO.9|RO.10") == ("BFO.9", "RO.10")
    assert split_parents("") == ()
    assert split_parents(None) == ()
    assert split_parents(float("nan")) == ()


def test_the_table_covers_the_kb_in_order_then_outside_ancestors(table) -> None:
    assert list(table.columns) == list(PARENTS_COLUMNS)
    assert list(table["entity_id"]) == [*_KB, "RO.5"]
    assert list(table["in_kb"]) == [True] * len(_KB) + [False]


def test_an_entry_without_a_parent_keeps_an_empty_row(table) -> None:
    rows = table.set_index("entity_id")["parent_entity_id"]

    assert rows["RO.12"] == "BFO.9|RO.10"
    assert rows["PEL.2"] == ""
    assert rows["BFO.9"] == ""
    assert rows["RO.5"] == "BFO.1"


def test_a_property_no_kb_entry_descends_from_is_left_out(table) -> None:
    assert "RO.7" not in set(table["entity_id"])


def test_an_ro_table_without_parents_is_refused() -> None:
    with pytest.raises(ValueError, match="parent_entity_id"):
        parents_table(_KB, _RO.drop(columns="parent_entity_id"))


def test_the_table_round_trips_through_the_loader(table, tmp_path: Path) -> None:
    path = tmp_path / "kb.parents.csv"
    table.to_csv(path, index=False)

    parents = load_parents(path)

    assert parents["RO.12"] == ("BFO.9", "RO.10")
    assert parents["PEL.2"] == ()
    assert parents["RO.5"] == ("BFO.1",)
    assert set(parents) == {*_KB, "RO.5"}


def test_the_loader_refuses_a_repeated_id(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("entity_id,parent_entity_id\nRO.1,RO.2\nRO.1,RO.3\n")

    with pytest.raises(ValueError, match="repeated"):
        load_parents(path)


def test_the_loader_refuses_a_table_without_parents(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("entity_id,label\nRO.1,x\n")

    with pytest.raises(ValueError, match="parent_entity_id"):
        load_parents(path)


def test_ancestors_follow_the_closure_through_outside_properties() -> None:
    parents = {"RO.12": ("BFO.9", "RO.10"), "RO.10": ("RO.5",), "RO.5": ("BFO.1",)}

    assert ancestors("RO.12", parents) == {"BFO.9", "RO.10", "RO.5", "BFO.1"}
    assert ancestors("BFO.1", parents) == frozenset()
    assert ancestors("unknown", parents) == frozenset()


def test_a_cycle_terminates_and_never_makes_an_entry_its_own_ancestor() -> None:
    parents = {"A": ("B",), "B": ("A",)}

    assert ancestors("A", parents) == {"B"}


def test_subsumption_holds_either_way_and_transitively() -> None:
    parents = {"RO.12": ("RO.10",), "RO.10": ("RO.5",), "RO.5": ("BFO.1",)}

    assert in_subsumption("RO.12", "BFO.1", parents)
    assert in_subsumption("BFO.1", "RO.12", parents)


def test_siblings_and_identical_ids_are_not_in_subsumption() -> None:
    parents = {"RO.12": ("RO.10",), "RO.13": ("RO.10",)}

    assert not in_subsumption("RO.12", "RO.13", parents)
    assert not in_subsumption("RO.12", "RO.12", parents)
