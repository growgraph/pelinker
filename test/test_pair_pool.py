"""Pooled candidate pairs: partitions to pairs, dedup across sources, halves, blind export."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from pelinker.kb.pair_pool import (
    adjudication_sheet,
    assign_half,
    build_pool,
    canonical_pair,
    export_pool,
    key_table,
    pairs_from_assignments,
    pairs_from_grouping,
    random_pairs,
)

RELATIONS = [f"RO.{i}" for i in range(1, 13)]


@pytest.fixture
def sources() -> dict[str, set[tuple[str, str]]]:
    """Toy proposals; ("RO.1", "RO.2") is proposed by three sources in both orders."""
    return {
        "pelinker@mcs=10": pairs_from_grouping(
            {"RO.1": 0, "RO.2": 0, "RO.3": 1, "RO.4": 1, "RO.5": -1, "RO.6": -1}
        ),
        "kb_label_merge": pairs_from_grouping(
            pd.Series({"RO.2": "g", "RO.1": "g", "RO.7": "h"})
        ),
        "shared_lemma": {("RO.2", "RO.1"), ("RO.8", "RO.9")},
        "annotator_confusion": {("RO.10", "RO.3")},
        "random": random_pairs(RELATIONS, 3, seed=7),
    }


# ------------------------------------------------------------------ partitions


def test_a_grouping_pairs_every_two_members_and_skips_noise() -> None:
    pairs = pairs_from_grouping(
        {"b": 0, "a": 0, "c": 0, "d": 1, "e": -1, "f": -1, "g": None}
    )

    assert pairs == {("a", "b"), ("a", "c"), ("b", "c")}


def test_assignments_pair_relations_above_the_share_threshold() -> None:
    """r1 and r2 put most of their mentions in g; r3 only one of four."""
    relations = ["r1", "r1", "r1", "r2", "r2", "r3", "r3", "r3", "r3"]
    groups = ["g", "g", "h", "g", "g", "g", "h", "h", -1]

    assert pairs_from_assignments(relations, groups, min_share=0.5) == {("r1", "r2")}
    assert pairs_from_assignments(relations, groups, min_share=0.25) == {
        ("r1", "r2"),
        ("r1", "r3"),
        ("r2", "r3"),
    }


def test_noise_mentions_leave_the_share_denominator() -> None:
    relations = ["r1", "r1", "r1", "r1", "r2"]
    groups = ["g", -1, -1, None, "g"]

    assert pairs_from_assignments(relations, groups, min_share=1.0) == {("r1", "r2")}


def test_within_and_mention_floors_drop_a_minor_component() -> None:
    """r2 is all in g but holds one mention of five there."""
    relations = ["r1", "r1", "r1", "r1", "r2", "r3", "r3"]
    groups = ["g", "g", "g", "g", "g", "g", "g"]

    assert ("r1", "r2") in pairs_from_assignments(relations, groups, min_share=0.5)
    assert pairs_from_assignments(relations, groups, min_share=0.5, min_within=0.2) == {
        ("r1", "r3")
    }
    assert pairs_from_assignments(relations, groups, min_share=0.5, min_mentions=2) == {
        ("r1", "r3")
    }


def test_assignments_must_be_aligned() -> None:
    with pytest.raises(ValueError):
        pairs_from_assignments(["r1", "r2"], ["g"], min_share=0.5)


def test_a_relation_never_pairs_with_itself() -> None:
    with pytest.raises(ValueError):
        canonical_pair("RO.1", "RO.1")


# ------------------------------------------------------------------ pool


def test_a_pair_from_several_sources_appears_once_with_every_tag(sources) -> None:
    pool = build_pool(sources, seed=3)
    by_pair = {p.pair: p for p in pool}

    assert len(pool) == len(by_pair)
    assert by_pair[("RO.1", "RO.2")].sources >= {
        "pelinker@mcs=10",
        "kb_label_merge",
        "shared_lemma",
    }
    assert by_pair[("RO.10", "RO.3")].sources >= {"annotator_confusion"}
    assert all(p.a < p.b for p in pool)
    assert all(p.inclusion_probability == 1.0 for p in pool)


def test_halves_are_fixed_by_seed_and_pair(sources) -> None:
    halves = {p.pair: p.half for p in build_pool(sources, seed=3)}
    again = {p.pair: p.half for p in build_pool(sources, seed=3)}
    alone = {p.pair: p.half for p in build_pool({"x": list(halves)}, seed=3)}

    assert halves == again == alone
    assert set(halves.values()) <= {"dev", "report"}


def test_halves_do_not_depend_on_input_order(sources) -> None:
    reordered = {
        tag: [(b, a) for a, b in sorted(pairs, reverse=True)]
        for tag, pairs in reversed(list(sources.items()))
    }

    assert build_pool(sources, seed=3) == build_pool(reordered, seed=3)


def test_a_different_seed_reassigns_halves() -> None:
    pairs = random_pairs(RELATIONS, 40, seed=1)
    first = [assign_half(p, seed=1) for p in sorted(pairs)]
    second = [assign_half(p, seed=2) for p in sorted(pairs)]

    assert first != second
    assert 0 < first.count("dev") < len(first)


def test_random_pairs_ignore_the_order_of_relations() -> None:
    drawn = random_pairs(RELATIONS, 5, seed=11)

    assert len(drawn) == 5
    assert drawn == random_pairs(list(reversed(RELATIONS)), 5, seed=11)
    assert random_pairs(["a", "b"], 5, seed=11) == {("a", "b")}


def test_a_capped_source_still_credits_every_proposer() -> None:
    big = random_pairs(RELATIONS, 20, seed=5)
    shared = sorted(big)[0]
    pool = build_pool({"big": big, "small": {shared}}, seed=9, max_per_source=4)
    by_pair = {p.pair: p for p in pool}

    assert sum("big" in p.drawn_by for p in pool) == 4
    assert by_pair[shared].sources == {"big", "small"}
    assert "small" in by_pair[shared].drawn_by
    assert by_pair[shared].inclusion_probability == 1.0
    only_big = [p for p in pool if p.sources == {"big"}]
    assert all(math.isclose(p.inclusion_probability, 4 / 20) for p in only_big)


# ------------------------------------------------------------------ export


def test_the_sheet_carries_no_source_or_half(sources, tmp_path: Path) -> None:
    pool = build_pool(sources, seed=3)
    sheet_path, key_path = tmp_path / "sheet.csv", tmp_path / "key.csv"
    labels = {r: f"label {r}" for r in RELATIONS}

    export_pool(pool, sheet_path, key_path, seed=3, labels=labels)
    sheet = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)

    assert list(sheet.columns) == [
        "pair_id",
        "relation_a",
        "relation_b",
        "label_a",
        "label_b",
        "verdict",
        "note",
    ]
    cells = set(sheet.to_numpy().ravel())
    assert not cells & set(sources)
    assert not cells & {"dev", "report"}
    key = pd.read_csv(key_path, dtype=str)
    assert set(key["pair_id"]) == set(sheet["pair_id"])
    assert {"half", "sources", "drawn_by"} <= set(key.columns)


def test_the_sheet_is_identical_whatever_proposed_the_pairs(sources) -> None:
    """Same pairs, different attribution: a reader of the sheet cannot tell them apart."""
    pool = build_pool(sources, seed=3)
    relabelled = build_pool({"anything": [p.pair for p in pool]}, seed=3)

    pd.testing.assert_frame_equal(
        adjudication_sheet(pool, seed=3), adjudication_sheet(relabelled, seed=3)
    )
    assert not key_table(pool).equals(key_table(relabelled))


def test_the_key_cannot_overwrite_the_sheet(sources, tmp_path: Path) -> None:
    path = tmp_path / "pool.csv"
    with pytest.raises(ValueError):
        export_pool(build_pool(sources, seed=3), path, path, seed=3)
