"""Merges, splits, direction mixing and polarity violations on hand-built partitions."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from pelinker.clustering.revision import (
    RevisionThresholds,
    analyze_revision,
    find_direction_mixing,
    find_merges,
    find_splits,
    key_shares,
    normalize_directions,
    polarity_pairs_from_frame,
    relations_and_directions,
)
from pelinker.kb.classes import RELATION_COLUMN, RELATION_DIRECTION_COLUMN

LOOSE = RevisionThresholds(min_within=0.1, min_capture=0.1, min_mentions=1)


def _rows(*groups: tuple[int, str, int]) -> tuple[list[int], list[str]]:
    """``(cluster, key, count)`` groups → aligned per-mention lists."""
    clusters: list[int] = []
    keys: list[str] = []
    for cluster, key, count in groups:
        clusters += [cluster] * count
        keys += [key] * count
    return clusters, keys


def test_key_shares_exclude_noise_from_both_denominators() -> None:
    clusters, keys = _rows((0, "a", 3), (0, "b", 1), (-1, "a", 10))

    shares = {(s.cluster_id, s.key): s for s in key_shares(clusters, keys)}

    assert set(shares) == {(0, "a"), (0, "b")}
    assert shares[(0, "a")].within == pytest.approx(0.75)
    assert shares[(0, "a")].capture == pytest.approx(1.0)  # noise does not dilute it


def test_merge_needs_two_relations_above_every_floor() -> None:
    clusters, relations = _rows(
        (0, "activates", 10),
        (0, "stimulates", 8),  # a merge with activates
        (1, "binds", 10),
        (1, "contacts", 1),  # below the mention floor below
    )
    thresholds = RevisionThresholds(min_within=0.1, min_capture=0.1, min_mentions=2)

    merges = find_merges(clusters, relations, thresholds)

    assert [(m.cluster_id, m.relations) for m in merges] == [
        (0, ("activates", "stimulates"))
    ]


def test_a_minority_below_the_within_floor_is_not_merged() -> None:
    clusters, relations = _rows((0, "a", 95), (0, "b", 5))

    strict = RevisionThresholds(min_within=0.10, min_capture=0.1, min_mentions=1)
    assert find_merges(clusters, relations, strict) == ()
    loose = RevisionThresholds(min_within=0.05, min_capture=0.1, min_mentions=1)
    assert len(find_merges(clusters, relations, loose)) == 1


def test_split_needs_capture_in_two_clusters_but_not_within() -> None:
    clusters, keys = _rows(
        (0, "regulates|forward", 10),
        (1, "regulates|forward", 10),  # split: half of the class each
        (1, "other", 200),  # makes regulates a small minority of cluster 1
        (2, "binds", 19),
        (3, "binds", 1),  # 5 % capture: below the floor, not a split
    )

    splits = find_splits(clusters, keys, LOOSE)

    assert [(s.key, s.cluster_ids) for s in splits] == [("regulates|forward", (0, 1))]


def test_direction_mixing_is_both_directions_of_one_relation_in_one_cluster() -> None:
    clusters = [0] * 6 + [1] * 6
    relations = ["regulates"] * 6 + ["binds"] * 6
    directions = (
        ["forward"] * 3
        + ["inverse"] * 3  # cluster 0 mixes regulates
        + ["symmetric"] * 3
        + ["forward"] * 3  # symmetric never mixes
    )

    mixing = find_direction_mixing(clusters, relations, directions, LOOSE)

    assert [(m.cluster_id, m.relation) for m in mixing] == [(0, "regulates")]
    assert [s.key for s in mixing[0].shares] == [
        "regulates|forward",
        "regulates|inverse",
    ]


def test_voice_split_is_not_a_split_when_directions_are_known() -> None:
    """Forward and inverse mentions in two clusters is the separation a clustering should make."""
    clusters = [0] * 5 + [1] * 5
    relations = ["regulates"] * 10
    directions = ["forward"] * 5 + ["inverse"] * 5

    with_direction = analyze_revision(
        clusters, relations, directions=directions, thresholds=LOOSE
    )
    without_direction = analyze_revision(clusters, relations, thresholds=LOOSE)

    assert with_direction.splits == ()
    assert with_direction.direction_mixing == ()
    assert [s.key for s in without_direction.splits] == ["regulates"]
    assert without_direction.direction_mixing is None


def test_polarity_violation_is_a_merge_of_opposite_relations() -> None:
    clusters, relations = _rows(
        (0, "activates", 5),
        (0, "inhibits", 5),  # opposite polarity, merged
        (1, "activates", 5),
        (1, "stimulates", 5),  # same polarity, merged
    )
    pairs = polarity_pairs_from_frame(
        pd.DataFrame({"label": ["activates"], "opposite_label": ["inhibits"]})
    )

    report = analyze_revision(
        clusters, relations, thresholds=LOOSE, polarity_pairs=pairs
    )

    assert [(v.cluster_id, v.relations) for v in report.polarity_violations or ()] == [
        (0, ("activates", "inhibits"))
    ]
    counts = report.counts()
    assert counts["n_merges"] == 2
    assert counts["n_polarity_violations"] == 1


def test_polarity_is_unavailable_not_zero_without_pairs() -> None:
    clusters, relations = _rows((0, "a", 5), (0, "b", 5))

    counts = analyze_revision(clusters, relations, thresholds=LOOSE).counts()

    assert counts["n_polarity_violations"] is None
    assert counts["n_direction_mixing"] is None


def test_polarity_pairs_fold_converse_labels_onto_canonical_relations() -> None:
    table = pd.DataFrame(
        {
            "label": ["activates", "upregulated by"],
            "opposite_label": ["inhibited by", "upregulates"],
        }
    )
    fold = {
        "inhibited by": "inhibits",
        "upregulated by": "upregulates",
        "upregulates": "upregulates",
    }

    pairs = polarity_pairs_from_frame(table, canonical_label=fold)

    # The second row folds onto one relation and is dropped.
    assert pairs == frozenset({frozenset({"activates", "inhibits"})})


def test_polarity_table_without_its_columns_is_refused() -> None:
    with pytest.raises(ValueError, match="opposite_label"):
        polarity_pairs_from_frame(pd.DataFrame({"label": ["a"]}))


def test_missing_direction_reads_as_forward() -> None:
    assert normalize_directions([None, "inverse", "symmetric", "odd"]) == [
        "forward",
        "inverse",
        "symmetric",
        "forward",
    ]


def test_relations_prefer_class_view_columns() -> None:
    frame = pd.DataFrame(
        {
            "entity": ["regulated by", "regulates"],
            "direction": [None, "inverse"],
            RELATION_COLUMN: ["regulates", "regulates"],
            RELATION_DIRECTION_COLUMN: ["inverse", "inverse"],
        }
    )

    assert relations_and_directions(frame) == (
        ["regulates", "regulates"],
        ["inverse", "inverse"],
    )
    raw = frame.drop(columns=[RELATION_COLUMN, RELATION_DIRECTION_COLUMN])
    assert relations_and_directions(raw) == (
        ["regulated by", "regulates"],
        ["forward", "inverse"],
    )
    assert relations_and_directions(raw.drop(columns=["direction"]))[1] is None


def test_events_flatten_every_kind() -> None:
    clusters = [0] * 4 + [1] * 4
    relations = ["a", "a", "b", "b", "a", "a", "a", "a"]
    directions = ["forward"] * 2 + ["forward"] * 2 + ["forward"] * 2 + ["inverse"] * 2
    pairs = frozenset({frozenset({"a", "b"})})

    report = analyze_revision(
        clusters,
        relations,
        directions=directions,
        thresholds=LOOSE,
        polarity_pairs=pairs,
    )

    kinds = sorted(e["kind"] for e in report.events())
    assert kinds == ["direction_mixing", "merge", "polarity_violation", "split"]


@pytest.mark.parametrize(
    "kwargs", [{"min_within": 1.5}, {"min_capture": -0.1}, {"min_mentions": 0}]
)
def test_thresholds_are_validated(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        RevisionThresholds(**kwargs)
