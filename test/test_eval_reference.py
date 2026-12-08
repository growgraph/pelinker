"""The reference inventory's tier 0+1 fold and its equivalences file."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pelinker.eval.reference import (
    combine_equivalences,
    fold_map,
    folded_symmetric_ids,
    load_adjudicated_merges,
    load_equivalences,
    load_reference,
    load_senses,
)
from pelinker.kb.ground_truth import GtSpan

_REPO = Path(__file__).resolve().parents[1]


def _kb() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["R.1", "R.1i", "S.1", "S.1c", "X.1"],
            "label": ["regulates", "regulated by", "binds to", "bound by", "causes"],
            "is_symmetric": [False, False, True, True, False],
            "is_canonical": [True, False, True, True, True],
            "canonical_entity_id": ["R.1", "R.1", "S.1", "S.1c", "X.1"],
        }
    )


def _equivalences(tmp_path: Path, rows: list[tuple[str, str, str]]) -> Path:
    path = tmp_path / "equivalences.csv"
    pd.DataFrame(
        {
            "entity_id": [a for a, _, _ in rows],
            "equivalent_to": [b for _, b, _ in rows],
            "tier": [tier for _, _, tier in rows],
            "note": ["" for _ in rows],
        }
    ).to_csv(path, index=False)
    return path


def test_tier0_folds_a_converse_member_onto_its_canonical_member() -> None:
    fold = fold_map(_kb())

    assert fold["R.1i"] == "R.1"
    # Without tier 1, a minted converse stays its own class.
    assert fold["S.1c"] == "S.1c"


def test_tier1_folds_kb_implied_identities(tmp_path: Path) -> None:
    kb = _kb()
    eq = load_equivalences(
        _equivalences(tmp_path, [("S.1c", "S.1", "kb_implied")]), kb=kb
    )

    fold = fold_map(kb, eq)

    assert fold["S.1c"] == "S.1"
    assert folded_symmetric_ids(kb, fold) == frozenset({"S.1"})


def test_equivalence_chains_resolve_to_their_end(tmp_path: Path) -> None:
    kb = _kb()
    eq = load_equivalences(
        _equivalences(
            tmp_path, [("S.1c", "S.1", "kb_implied"), ("S.1", "X.1", "kb_implied")]
        ),
        kb=kb,
    )

    assert fold_map(kb, eq)["S.1c"] == "X.1"


def test_an_equivalence_cycle_is_refused(tmp_path: Path) -> None:
    kb = _kb()
    eq = load_equivalences(
        _equivalences(
            tmp_path, [("S.1c", "S.1", "kb_implied"), ("S.1", "S.1c", "kb_implied")]
        ),
        kb=kb,
    )

    with pytest.raises(ValueError, match="cycle"):
        fold_map(kb, eq)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("S.1c", "S.1", "adjudicated")], "unknown tier"),
        ([("S.1", "S.1", "kb_implied")], "onto themselves"),
        (
            [("S.1c", "S.1", "kb_implied"), ("S.1c", "X.1", "kb_implied")],
            "more than one",
        ),
        ([("NOPE.1", "S.1", "kb_implied")], "not in the KB"),
    ],
)
def test_malformed_equivalences_are_refused(
    tmp_path: Path, rows: list[tuple[str, str, str]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_equivalences(_equivalences(tmp_path, rows), kb=_kb())


def test_the_shipped_equivalences_load_against_the_pairs_kb() -> None:
    kb = pd.read_csv(_REPO / "data/derived/properties.synthesis.2.pairs.csv")
    eq = load_equivalences(_REPO / "data/curated/equivalences.csv", kb=kb)

    fold = fold_map(kb, eq)

    assert fold["PEL.000040"] == "PEL.000002"
    assert fold["PEL.000041"] == "PEL.000003"


def test_adjudicated_merges_take_only_verdict_tiers(tmp_path: Path) -> None:
    merges = load_adjudicated_merges(
        _equivalences(tmp_path, [("X.1", "R.1", "subsumption")]), kb=_kb()
    )
    assert list(merges["tier"]) == ["subsumption"]

    with pytest.raises(ValueError, match="not adjudicated"):
        load_adjudicated_merges(
            _equivalences(tmp_path, [("S.1c", "S.1", "kb_implied")]), kb=_kb()
        )


def test_combined_tiers_refuse_an_id_with_two_targets(tmp_path: Path) -> None:
    tier1 = load_equivalences(_equivalences(tmp_path, [("S.1c", "S.1", "kb_implied")]))
    tier2 = load_equivalences(_equivalences(tmp_path, [("S.1c", "X.1", "synonym")]))

    with pytest.raises(ValueError, match="more than one target"):
        combine_equivalences(tier1, tier2)


def _senses(tmp_path: Path, rows: list[tuple[int, int, int, str, str]]) -> Path:
    path = tmp_path / "senses.csv"
    pd.DataFrame(rows, columns=["itext", "a", "b", "entity_id", "sense"]).assign(
        note=""
    ).to_csv(path, index=False)
    return path


def test_senses_split_a_relation_by_gold_span(tmp_path: Path) -> None:
    spans = [
        GtSpan(itext=0, a=0, b=4, entity_id="R.1"),
        GtSpan(itext=1, a=5, b=9, entity_id="R.1"),
    ]
    senses = load_senses(
        _senses(tmp_path, [(0, 0, 4, "R.1", "1"), (1, 5, 9, "R.1", "2")]), spans=spans
    )
    reference = load_reference(_kb(), "adj_syn", senses=senses)

    assert senses == {(0, 0, 4): "1", (1, 5, 9): "2"}
    assert (
        reference.class_of("R.1", "forward", granularity="relation", span=(1, 5, 9))
        == "R.1#2"
    )


@pytest.mark.parametrize(
    "rows, match",
    [
        ([(0, 0, 4, "R.1", "")], "empty sense"),
        ([(0, 0, 4, "R.1", "1"), (0, 0, 4, "R.1", "2")], "twice"),
        ([(0, 0, 4, "X.1", "1")], "not a gold span"),
        ([(3, 0, 4, "R.1", "1")], "not a gold span"),
    ],
)
def test_malformed_senses_are_refused(tmp_path: Path, rows, match) -> None:
    spans = [GtSpan(itext=0, a=0, b=4, entity_id="R.1")]
    with pytest.raises(ValueError, match=match):
        load_senses(_senses(tmp_path, rows), spans=spans)
