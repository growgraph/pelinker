"""Partition metrics (R1) and the named references gold is scored in."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.metrics import homogeneity_completeness_v_measure

from pelinker.eval.partition import (
    bcubed,
    gold_classes,
    inclusion_weights,
    partition_scores,
)
from pelinker.eval.reference import load_reference
from pelinker.kb.ground_truth import GtSpan


def _kb() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["R.1", "R.1i", "S.1", "S.1c", "X.1", "Y.1"],
            "label": [
                "regulates",
                "regulated by",
                "binds to",
                "bound by",
                "causes",
                "leads to",
            ],
            "is_symmetric": [False, False, True, True, False, False],
            "is_canonical": [True, False, True, True, True, True],
            "canonical_entity_id": ["R.1", "R.1", "S.1", "S.1c", "X.1", "Y.1"],
        }
    )


def _equivalences() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["S.1c", "Y.1"],
            "equivalent_to": ["S.1", "X.1"],
            "tier": ["kb_implied", "synonym"],
            "note": ["", ""],
        }
    )


# --- B-cubed ---------------------------------------------------------------------


def test_bcubed_matches_a_hand_computed_example() -> None:
    # gold {a,a,b}, pred {1,1,1}: precisions 2/3, 2/3, 1/3; recalls all 1.
    scores = bcubed(["a", "a", "b"], [1, 1, 1])

    assert scores.precision == pytest.approx(5 / 9)
    assert scores.recall == pytest.approx(1.0)
    assert scores.f1 == pytest.approx(2 * (5 / 9) / (5 / 9 + 1))


def test_bcubed_is_one_for_identical_partitions_under_renaming() -> None:
    scores = bcubed(["a", "a", "b", "c"], [7, 7, 3, 9])

    assert (scores.precision, scores.recall, scores.f1) == pytest.approx((1, 1, 1))


def test_bcubed_is_invariant_to_item_order() -> None:
    gold = ["a", "a", "b", "b", "c"]
    pred = [1, 2, 2, 2, 3]
    order = [4, 2, 0, 3, 1]

    assert bcubed(gold, pred) == bcubed(
        [gold[i] for i in order], [pred[i] for i in order]
    )


def test_an_integer_weight_equals_duplicating_the_item() -> None:
    weighted = bcubed(["a", "a", "b"], [1, 2, 2], weights=[3, 1, 1])
    duplicated = bcubed(["a", "a", "a", "a", "b"], [1, 1, 1, 2, 2])

    assert weighted.precision == pytest.approx(duplicated.precision)
    assert weighted.recall == pytest.approx(duplicated.recall)


@pytest.mark.parametrize("weights", [[1.0, 0.0], [1.0, -2.0], [1.0]])
def test_bcubed_refuses_bad_weights(weights: list[float]) -> None:
    with pytest.raises(ValueError):
        bcubed(["a", "b"], [1, 2], weights=weights)


# --- partition_scores --------------------------------------------------------------


def test_unit_weight_homogeneity_and_completeness_match_sklearn() -> None:
    gold = ["a", "a", "b", "b", "c", "c", "c"]
    pred = [1, 1, 1, 2, 2, 3, 3]

    scores = partition_scores(gold, pred)
    expected = homogeneity_completeness_v_measure(gold, pred)

    assert (scores.homogeneity, scores.completeness, scores.v_measure) == pytest.approx(
        expected
    )


def test_an_abstention_is_a_singleton_that_costs_recall_only() -> None:
    gold = ["a", "a", "a", "b"]

    linked = partition_scores(gold, [1, 1, 1, 2])
    abstained = partition_scores(gold, [1, 1, None, 2])

    assert abstained.bcubed.precision == pytest.approx(linked.bcubed.precision)
    assert abstained.bcubed.recall < linked.bcubed.recall
    assert abstained.n_scored == 4
    assert abstained.coverage == pytest.approx(0.75)


def test_two_abstentions_are_never_one_cluster() -> None:
    scores = partition_scores(["a", "a"], [None, None])

    assert scores.bcubed.recall == pytest.approx(0.5)


def test_without_singletons_abstentions_are_left_out_and_reported() -> None:
    scores = partition_scores(
        ["a", "a", "a", "b"], [1, 1, None, 2], abstain_as_singleton=False
    )

    assert scores.n_scored == 3
    assert scores.bcubed.recall == pytest.approx(1.0)
    assert scores.coverage == pytest.approx(0.75)


def test_coverage_is_weighted() -> None:
    scores = partition_scores(["a", "b"], [1, None], weights=[3, 1])

    assert scores.coverage == pytest.approx(0.75)


def test_scores_refuse_a_system_that_abstained_everywhere_without_singletons() -> None:
    with pytest.raises(ValueError, match="abstained on every span"):
        partition_scores(["a"], [None], abstain_as_singleton=False)


# --- references and gold classes ---------------------------------------------------


def test_the_kb_reference_applies_tier_zero_only() -> None:
    reference = load_reference(_kb(), "kb", equivalences=_equivalences())

    assert reference.relation_of("R.1i") == "R.1"
    assert reference.relation_of("S.1c") == "S.1c"
    assert reference.relation_of("Y.1") == "Y.1"


def test_the_adjudicated_reference_folds_its_tiers() -> None:
    syn = load_reference(_kb(), "adj_syn", equivalences=_equivalences())

    assert syn.relation_of("S.1c") == "S.1"
    assert syn.relation_of("Y.1") == "X.1"


def test_subsumption_is_folded_only_by_its_own_reference() -> None:
    eq = pd.DataFrame(
        {
            "entity_id": ["Y.1"],
            "equivalent_to": ["X.1"],
            "tier": ["subsumption"],
            "note": [""],
        }
    )

    assert load_reference(_kb(), "adj_syn", equivalences=eq).relation_of("Y.1") == "Y.1"
    assert (
        load_reference(_kb(), "adj_syn_sub", equivalences=eq).relation_of("Y.1")
        == "X.1"
    )


def test_folding_a_converse_member_reverses_its_direction() -> None:
    reference = load_reference(_kb(), "kb")

    assert reference.class_of("R.1i", "forward", granularity="relation_direction") == (
        "R.1|inverse"
    )
    assert reference.class_of("R.1", "inverse", granularity="relation_direction") == (
        "R.1|inverse"
    )


def test_a_symmetric_relation_has_no_direction_class() -> None:
    reference = load_reference(_kb(), "adj_syn", equivalences=_equivalences())

    assert reference.class_of("S.1c", "inverse", granularity="relation_direction") == (
        "S.1"
    )


def test_an_unannotated_direction_is_its_own_class() -> None:
    reference = load_reference(_kb(), "kb")

    assert reference.class_of("X.1", None, granularity="relation_direction") == "X.1|na"


def test_senses_split_a_relation_under_the_adjudicated_reference_only() -> None:
    senses = {(0, 0, 5): "2"}
    adj = load_reference(_kb(), "adj_syn", senses=senses)
    kb = load_reference(_kb(), "kb", senses=senses)

    assert adj.class_of("X.1", "forward", granularity="relation", span=(0, 0, 5)) == (
        "X.1#2"
    )
    assert kb.class_of("X.1", "forward", granularity="relation", span=(0, 0, 5)) == (
        "X.1"
    )


def test_gold_classes_reads_each_span_under_the_reference() -> None:
    spans = [
        GtSpan(itext=0, a=0, b=5, entity_id="R.1", direction="forward"),
        GtSpan(itext=0, a=9, b=20, entity_id="R.1i", direction="forward"),
    ]
    reference = load_reference(_kb(), "kb")

    assert gold_classes(spans, reference, granularity="relation") == ["R.1", "R.1"]
    assert gold_classes(spans, reference, granularity="relation_direction") == [
        "R.1|forward",
        "R.1|inverse",
    ]


def test_gold_classes_refuses_an_unlabelled_span() -> None:
    with pytest.raises(ValueError, match="no entity_id"):
        gold_classes(
            [GtSpan(itext=0, a=0, b=3)],
            load_reference(_kb(), "kb"),
            granularity="relation",
        )


def test_inclusion_weights_invert_probabilities_and_refuse_impossible_ones() -> None:
    assert inclusion_weights([0.5, 1.0]) == pytest.approx([2.0, 1.0])
    with pytest.raises(ValueError):
        inclusion_weights([0.0])
