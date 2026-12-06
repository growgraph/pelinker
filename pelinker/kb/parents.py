"""Property hierarchy of the KB: direct ``rdfs:subPropertyOf`` parents, kept beside the KB.

The parents live in their own table, ``<kb>.parents.csv``, written by
``run/preprocessing/derive_parents.py`` from the pairs KB and the RO extraction. The pairs
KB itself never carries them, so adding or correcting a parent leaves it byte-identical.
Scoring reads the table to corroborate a merge of two relations as subsumption; the
derivation, the class views and the fit never read it.

Columns:

- ``entity_id``: one row per KB entry, in KB order, then one row per RO ancestor of a KB
  entry that is not itself in the KB, sorted by id. The ancestors keep the closure
  intact: a KB relation can reach a KB ancestor only through a property the KB omits.
- ``parent_entity_id``: the direct named parents, sorted and joined with
  :data:`PARENT_SEPARATOR`; empty for an entry without one.
- ``in_kb``: whether the row is a KB entry.

Ids are KB entity ids as the pairs KB writes them, not mapped to the canonical member of
a converse pair.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

PARENT_SEPARATOR = "|"
"""Joins several direct parents in ``parent_entity_id``; entity ids never contain it."""

PARENTS_COLUMNS = ("entity_id", "parent_entity_id", "in_kb")

ParentMap = Mapping[str, tuple[str, ...]]
"""``entity_id`` → its direct parents (an empty tuple when it has none)."""


def split_parents(value: object) -> tuple[str, ...]:
    """Parse one ``parent_entity_id`` cell; a missing or empty cell has no parents."""
    if not isinstance(value, str):
        return ()
    return tuple(p.strip() for p in value.split(PARENT_SEPARATOR) if p.strip())


def ancestors(entity_id: str, parents: ParentMap) -> frozenset[str]:
    """Every ancestor of ``entity_id`` through the transitive closure of ``parents``.

    An id absent from ``parents`` has none. A cycle terminates, and an entry is never its
    own ancestor.
    """
    seen: set[str] = set()
    stack = list(parents.get(entity_id, ()))
    while stack:
        parent = stack.pop()
        if parent in seen or parent == entity_id:
            continue
        seen.add(parent)
        stack.extend(parents.get(parent, ()))
    return frozenset(seen)


def in_subsumption(a: str, b: str, parents: ParentMap) -> bool:
    """Whether one of two distinct relations is an ancestor of the other.

    Symmetric in ``a`` and ``b``; the same id twice is not a subsumption.
    """
    if a == b:
        return False
    return a in ancestors(b, parents) or b in ancestors(a, parents)


def parents_table(kb_ids: Iterable[str], ro: pd.DataFrame) -> pd.DataFrame:
    """Build the parents table for ``kb_ids`` from an RO extraction.

    Args:
        kb_ids: KB entity ids in KB order (repeats are kept once).
        ro: The RO extraction, with ``entity_id`` and ``parent_entity_id``. RO repeats a
            property once per label; the first row of each id is used.

    Returns:
        A frame with :data:`PARENTS_COLUMNS`, as the module docstring describes.

    Raises:
        ValueError: ``ro`` has no ``parent_entity_id`` column.
    """
    if "parent_entity_id" not in ro.columns:
        raise ValueError("RO extraction has no parent_entity_id column")
    first = ro.drop_duplicates("entity_id")
    direct: dict[str, tuple[str, ...]] = {
        str(eid): split_parents(value)
        for eid, value in zip(first["entity_id"], first["parent_entity_id"])
    }
    kb_order = list(dict.fromkeys(str(e) for e in kb_ids))
    in_kb = set(kb_order)
    outside = sorted({a for eid in kb_order for a in ancestors(eid, direct)} - in_kb)
    rows = [
        {
            "entity_id": eid,
            "parent_entity_id": PARENT_SEPARATOR.join(direct.get(eid, ())),
            "in_kb": eid in in_kb,
        }
        for eid in [*kb_order, *outside]
    ]
    return pd.DataFrame(rows, columns=list(PARENTS_COLUMNS))


def load_parents(path: str | Path) -> dict[str, tuple[str, ...]]:
    """Read a parents table into ``entity_id`` → direct parents.

    Every row is kept, KB entries and their out-of-KB ancestors alike, so
    :func:`ancestors` over the result follows the full closure.

    Raises:
        ValueError: The table lacks ``entity_id`` or ``parent_entity_id``, or repeats an id.
    """
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"entity_id", "parent_entity_id"} - set(table.columns)
    if missing:
        raise ValueError(f"{path}: parents table needs columns {sorted(missing)}")
    ids = table["entity_id"].str.strip()
    repeated = sorted(set(ids[ids.duplicated()]))
    if repeated:
        raise ValueError(f"{path}: repeated entity ids: {', '.join(repeated)}")
    return {
        eid: split_parents(value)
        for eid, value in zip(ids, table["parent_entity_id"])
        if eid
    }
