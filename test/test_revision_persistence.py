"""Persistence of merges and splits across stability draws, and exemplar sampling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pelinker.clustering.revision import (
    EXEMPLAR_RANK_COLUMN,
    EXEMPLAR_SAMPLING_COLUMN,
    ProposalPersistence,
    RevisionReport,
    RevisionThresholds,
    analyze_revision,
    persistent_proposals,
    sample_exemplars,
)
from pelinker.clustering.stability import reference_matchings

LOOSE = RevisionThresholds(min_within=0.1, min_capture=0.1, min_mentions=1)

# Mention rows: 10 of each relation. Keys are stable across draws.
RELATIONS = ["A"] * 10 + ["B"] * 10 + ["C"] * 20 + ["D"] * 10 + ["E"] * 10
KEYS = [f"m{i}" for i in range(len(RELATIONS))]


def _labels(clusters: list[int], *, offset: int = 0) -> list[int]:
    """Renumber clusters, as another draw would, keeping noise."""
    return [c if c < 0 else c + offset for c in clusters]


# Reference: A+B merged (0); C split over 1 and 2; D+E merged (3).
STABLE = [0] * 20 + [1] * 10 + [2] * 10 + [3] * 20
# A and B apart, C in one cluster, D+E still merged.
UNSTABLE = [0] * 10 + [4] * 10 + [1] * 20 + [3] * 20
# D and E apart: the D+E merge occurs in the reference draw only.
ONLY_AB = [0] * 20 + [1] * 10 + [2] * 10 + [3] * 10 + [5] * 10


def _draws(
    layouts: list[list[int]],
) -> tuple[list[dict[str, int]], list[RevisionReport]]:
    draws = [
        dict(zip(KEYS, _labels(layout, offset=10 * i), strict=True))
        for i, layout in enumerate(layouts)
    ]
    reports = [
        analyze_revision([d[k] for k in KEYS], RELATIONS, thresholds=LOOSE)
        for d in draws
    ]
    return draws, reports


def _by_keys(
    proposals: tuple[ProposalPersistence, ...],
) -> dict[tuple[str, tuple[str, ...]], ProposalPersistence]:
    return {(p.kind, p.keys): p for p in proposals}


def test_a_proposal_persists_where_matched_clusters_repeat_it() -> None:
    layouts = [STABLE, STABLE, STABLE, ONLY_AB, ONLY_AB, UNSTABLE]
    draws, reports = _draws(layouts)

    found = _by_keys(
        persistent_proposals(reports, reference_matchings(draws), min_draws=4)
    )

    ab = found[("merge", ("A", "B"))]
    assert ab.draws == (0, 1, 2, 3, 4)  # the unstable draw keeps A and B apart
    assert ab.persistent
    split = found[("split", ("C",))]
    assert split.draws == (0, 1, 2, 3, 4)
    assert split.persistent
    de = found[("merge", ("D", "E"))]
    assert de.draws == (0, 1, 2, 5)  # matched to the merged cluster in three others
    assert de.n_occurrences == 4 and de.persistent


def test_min_draws_is_an_inclusive_boundary() -> None:
    draws, reports = _draws([STABLE, STABLE, STABLE, ONLY_AB, ONLY_AB, UNSTABLE])
    matchings = reference_matchings(draws)

    at_four = _by_keys(persistent_proposals(reports, matchings, min_draws=4))
    at_five = _by_keys(persistent_proposals(reports, matchings, min_draws=5))

    assert at_four[("merge", ("D", "E"))].persistent
    assert not at_five[("merge", ("D", "E"))].persistent
    assert at_five[("merge", ("A", "B"))].persistent
    assert at_five[("merge", ("A", "B"))].to_jsonable()["n_occurrences"] == 5


def test_a_match_below_the_jaccard_floor_does_not_count() -> None:
    # Draw 1 holds A+B together with D, so its cluster overlaps the reference's A+B
    # cluster at Jaccard 20/30 — and with E split off, D+E is gone too.
    diluted = [0] * 20 + [1] * 10 + [2] * 10 + [0] * 10 + [3] * 10
    draws, reports = _draws([STABLE, diluted])
    matchings = reference_matchings(draws)

    loose = _by_keys(persistent_proposals(reports, matchings, min_draws=1))
    strict = _by_keys(
        persistent_proposals(reports, matchings, min_draws=1, jaccard_floor=0.7)
    )

    assert loose[("merge", ("A", "B"))].draws == (0, 1)
    assert strict[("merge", ("A", "B"))].draws == (0,)


def test_a_split_needs_two_matched_clusters_in_the_other_draw() -> None:
    # C split over two clusters of draw 1, but only one of them matches a reference
    # piece: the other is new, so the split does not recur there.
    shifted = [0] * 20 + [1] * 10 + [6] * 5 + [7] * 5 + [3] * 20
    draws, reports = _draws([STABLE, shifted])

    found = _by_keys(
        persistent_proposals(
            reports, reference_matchings(draws), min_draws=1, jaccard_floor=0.6
        )
    )

    assert found[("split", ("C",))].draws == (0,)


def test_matchings_must_cover_every_other_draw() -> None:
    draws, reports = _draws([STABLE, STABLE, STABLE])
    matchings = reference_matchings(draws)
    del matchings[2]

    with pytest.raises(ValueError, match="every draw but the reference"):
        persistent_proposals(reports, matchings, min_draws=1)
    with pytest.raises(ValueError, match="min_draws"):
        persistent_proposals(reports, reference_matchings(draws), min_draws=4)


def _mentions(n: int, *, scores: bool = True) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "mention_id": [f"x{i}" for i in range(n)],
            "entity": ["activates"] * n,
            "cluster": [3] * n,
        }
    )
    if scores:
        frame["cluster_score"] = np.linspace(0.0, 1.0, n)
    return frame


def test_exemplars_are_stratified_over_the_score() -> None:
    frame = pd.concat(
        [_mentions(100), _mentions(5).assign(cluster=4)], ignore_index=True
    )

    picked = sample_exemplars(frame, 3, "activates", k=10, seed=1)

    assert len(picked) == 10
    assert (picked["cluster"] == 3).all()
    deciles = sorted((picked["cluster_score"] * 99).round().astype(int) // 10)
    assert deciles == list(range(10))  # one per stratum, core to edge
    assert picked[EXEMPLAR_RANK_COLUMN].tolist() == list(range(10))
    assert set(picked[EXEMPLAR_SAMPLING_COLUMN]) == {"stratified:cluster_score"}


def test_exemplars_are_fixed_by_the_seed_not_the_row_order() -> None:
    frame = _mentions(100)
    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)

    first = sample_exemplars(frame, 3, "activates", seed=5)["mention_id"].tolist()
    again = sample_exemplars(shuffled, 3, "activates", seed=5)["mention_id"].tolist()
    other = sample_exemplars(frame, 3, "activates", seed=6)["mention_id"].tolist()

    assert first == again
    assert first != other


def test_without_a_score_the_draw_is_uniform_and_says_so() -> None:
    picked = sample_exemplars(_mentions(30, scores=False), 3, "activates", k=4)

    assert len(picked) == 4
    assert set(picked[EXEMPLAR_SAMPLING_COLUMN]) == {"uniform"}


def test_few_candidates_are_all_returned_and_any_cluster_reads_all_rows() -> None:
    frame = pd.concat([_mentions(3), _mentions(2).assign(cluster=4)], ignore_index=True)

    assert len(sample_exemplars(frame, 3, "activates", k=10)) == 3
    assert len(sample_exemplars(frame, None, "activates", k=10)) == 5


def test_a_candidate_without_a_score_is_refused() -> None:
    frame = _mentions(5)
    frame.loc[2, "cluster_score"] = np.nan

    with pytest.raises(ValueError, match="no 'cluster_score'"):
        sample_exemplars(frame, 3, "activates")
