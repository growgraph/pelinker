"""Gold-evaluation harness: document loading, both scoring regimes, lexical baseline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from pelinker.eval.baselines import LexicalLemmaBaseline, LexicalSpanProposer
from pelinker.eval.harness import (
    ABSTAIN,
    GoldDoc,
    LinkAnswer,
    evaluate_end_to_end,
    evaluate_linking,
    evaluate_partition,
    id_answers,
    load_gold_docs,
    margin_stratum,
    with_inclusion_probabilities,
)
from pelinker.eval.reference import load_reference
from pelinker.kb.ground_truth import GtSpan

TEXT_A = "TAMs secrete IL-10 in the tumor microenvironment."
TEXT_B = "IL-6 is activated by TAMs."


@pytest.fixture
def gold_file(tmp_path: Path) -> Path:
    p = tmp_path / "gold.json"
    p.write_text(
        json.dumps(
            [
                {
                    "doc_id": 7,
                    "text": TEXT_A,
                    "ground_truth": [
                        {
                            "a": 5,
                            "b": 12,
                            "entity_id": "PEL.1",
                            "direction": "forward",
                        }
                    ],
                },
                {
                    "doc_id": 9,
                    "text": TEXT_B,
                    "ground_truth": [
                        {
                            "a": 5,
                            "b": 20,
                            "entity_id": "PEL.2",
                            "direction": "inverse",
                        }
                    ],
                },
            ]
        )
    )
    return p


def test_load_gold_docs_groups_spans_by_document(gold_file: Path) -> None:
    docs = load_gold_docs(gold_file)

    assert [d.doc_id for d in docs] == [7, 9]
    assert [d.text for d in docs] == [TEXT_A, TEXT_B]
    # itext follows position in the file, matching what predictions are indexed by.
    assert docs[0].spans[0].itext == 0
    assert docs[1].spans[0].itext == 1
    assert docs[1].spans[0].direction == "inverse"


def test_end_to_end_scores_a_perfect_predictor(gold_file: Path) -> None:
    docs = load_gold_docs(gold_file)

    def predict(texts: list[str]) -> list[dict]:
        assert texts == [TEXT_A, TEXT_B]
        return [
            {"itext": 0, "a": 5, "b": 12, "entity_id_predicted": "PEL.1"},
            {"itext": 1, "a": 5, "b": 20, "entity_id_predicted": "PEL.2"},
        ]

    run = evaluate_end_to_end(predict, docs, system="oracle")

    assert run.regime == "e2e"
    assert run.n_docs == 2
    assert run.wall_seconds >= 0.0
    assert run.score["f1"] == 1.0
    assert run.score["entity_accuracy"] == 1.0


def test_end_to_end_applies_the_kb_out_id_bridge(gold_file: Path) -> None:
    docs = load_gold_docs(gold_file)

    def predict(texts: list[str]) -> list[dict]:
        return [{"itext": 0, "a": 5, "b": 12, "entity_id_predicted": "kb::C0003"}]

    run = evaluate_end_to_end(
        predict,
        docs,
        system="linker",
        predicted_id_to_kb_in={"kb::C0003": "PEL.1"},
    )

    assert run.score["n_id_comparable"] == 1
    assert run.score["entity_accuracy"] == 1.0


# --------------------------------------------------------------- lexical baseline


@pytest.fixture
def kb_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["PEL.1", "PEL.2", "PEL.9"],
            "label": ["secretes", "is activated by", "secretes"],
            "description": ["secretion relation", "converse of activates", "dup"],
        }
    )


def test_lexical_baseline_proposes_and_links_spans(kb_frame, nlp) -> None:
    baseline = LexicalLemmaBaseline(kb_frame, nlp)

    rows = baseline.predict([TEXT_A, TEXT_B])

    by_doc = {r["itext"]: r for r in rows}
    assert by_doc[0]["entity_id_predicted"] == "PEL.1"
    assert TEXT_A[by_doc[0]["a"] : by_doc[0]["b"]] == "secrete"
    assert by_doc[1]["entity_id_predicted"] == "PEL.2"
    assert TEXT_B[by_doc[1]["a"] : by_doc[1]["b"]] == "is activated by"


def test_duplicate_labels_resolve_to_the_smallest_id(kb_frame, nlp) -> None:
    """PEL.1 and PEL.9 share the label 'secretes'; the choice must be deterministic."""
    baseline = LexicalLemmaBaseline(kb_frame, nlp)

    assert baseline.link(TEXT_A, 5, 12) == "PEL.1"


def test_longest_match_wins_over_its_own_sub_span(kb_frame, nlp) -> None:
    proposer = LexicalSpanProposer(kb_frame, nlp)

    spans = proposer.propose(TEXT_B)

    # "is activated by" (3 tokens) must not be split into a shorter competing match.
    assert [TEXT_B[a:b] for a, b, _ in spans] == ["is activated by"]


def test_unmatched_span_links_to_nothing(kb_frame, nlp) -> None:
    baseline = LexicalLemmaBaseline(kb_frame, nlp)

    assert baseline.link("the tumor microenvironment", 4, 9) is None


def test_wider_gold_span_backs_off_to_the_matching_sub_window(nlp) -> None:
    """Gold annotates the whole phrase; the KB often carries only the bare form."""
    kb = pd.DataFrame(
        {
            "entity_id": ["PEL.5"],
            "label": ["activated"],
            "description": ["activation relation"],
        }
    )
    baseline = LexicalLemmaBaseline(kb, nlp)

    # Exact-only matching would abstain here and make the baseline a strawman.
    assert baseline.link(TEXT_B, 5, 20) == "PEL.5"


# ------------------------------------------------------------- R1 and R2 regimes


def _pairs_kb() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["R.1", "R.1i", "R.2", "R.3", "R.4"],
            "label": ["regulates", "regulated by", "binds", "causes", "induces"],
            "is_canonical": [True, False, True, True, True],
            "canonical_entity_id": ["R.1", "R.1", "R.2", "R.3", "R.4"],
            "is_symmetric": [False] * 5,
        }
    )


def _synonym_reference():
    """``adj_syn`` with the adjudicated verdict R.4 ≡ R.3."""
    equivalences = pd.DataFrame(
        {
            "entity_id": ["R.4"],
            "equivalent_to": ["R.3"],
            "tier": ["synonym"],
            "note": [""],
        }
    )
    return load_reference(_pairs_kb(), "adj_syn", equivalences=equivalences)


TEXT_C = "s1xx s2xx s3xx s4xx s5xx s6xx"


def _r2_docs() -> list[GoldDoc]:
    def span(i: int, entity_id: str, direction: str) -> GtSpan:
        return GtSpan(
            itext=0, a=5 * i, b=5 * i + 4, entity_id=entity_id, direction=direction
        )

    return [
        GoldDoc(
            doc_id=0,
            text=TEXT_C,
            spans=(
                span(0, "R.1", "forward"),
                span(1, "R.1", "inverse"),
                span(2, "R.3", "forward"),
                span(3, "R.3", "forward"),
                span(4, "R.2", "forward"),
                span(5, "R.2", "na"),
                GtSpan(itext=0, a=0, b=2),  # unlabelled: not scored
            ),
        )
    ]


_R2_ANSWERS = {
    0: LinkAnswer("R.1", "forward", 0.5),
    # A converse-member answer, its direction read against that member.
    1: LinkAnswer("R.1i", "forward", 0.5),
    # A merge the adjudication accepts: wrong strictly, right in T̂ space.
    2: LinkAnswer("R.4", "forward", 0.3),
    3: LinkAnswer("R.4", "forward", 0.05),
    4: ABSTAIN,
    5: LinkAnswer("R.2", "inverse", 0.8),
}


def _r2_answer(text: str, a: int, b: int) -> LinkAnswer:
    return _R2_ANSWERS[a // 5]


def _r2(reference, *, margin_cut=None) -> dict[str, dict]:
    runs = evaluate_linking(
        _r2_answer,
        _r2_docs(),
        system="stub",
        reference=reference,
        projection="dominant",
        has_direction=True,
        margin_cut=margin_cut,
    )
    assert {r.regime for r in runs} == {"r2"}
    return {r.score["slice"]: r.score for r in runs}


def test_r2_strict_and_t_hat_bound_the_link_and_a_margin_cut_abstains() -> None:
    score = _r2(_synonym_reference(), margin_cut=0.1)["all"]

    assert score["n_spans"] == 6
    assert score["n_linked"] == 4
    assert score["n_margin_abstained"] == 1
    assert score["strict_correct"] == 3
    assert score["strict_accuracy"] == pytest.approx(3 / 6)
    assert score["strict_accuracy_on_linked"] == pytest.approx(3 / 4)
    assert score["t_hat_correct"] == 4
    assert score["t_hat_accuracy"] == pytest.approx(4 / 6)
    assert score["merge_cost"] == pytest.approx(1 / 6)
    # Directions: five gold spans carry one; the two R.1 answers get it right.
    assert score["n_direction_scored"] == 5
    assert score["reldir_correct"] == 2
    assert score["reldir_accuracy"] == pytest.approx(2 / 5)
    assert score["direction_accuracy_on_strict"] == pytest.approx(1.0)


def test_r2_without_a_cut_links_the_small_margin_answer() -> None:
    score = _r2(_synonym_reference())["all"]

    assert score["n_margin_abstained"] == 0
    assert score["t_hat_correct"] == 5
    assert score["strict_correct"] == 3


def test_r2_strict_and_t_hat_coincide_under_the_kb_reference() -> None:
    score = _r2(load_reference(_pairs_kb(), "kb"))["all"]

    assert score["t_hat_correct"] == score["strict_correct"] == 3
    assert score["merge_cost"] == 0.0


def test_r2_is_stratified_by_margin_before_the_cut() -> None:
    slices = _r2(_synonym_reference(), margin_cut=0.1)

    assert slices["margin[0.00,0.10)"]["n_spans"] == 1
    assert slices["margin[0.00,0.10)"]["n_margin_abstained"] == 1
    assert slices["margin[0.25,0.50)"]["n_spans"] == 1
    assert slices["margin[0.50,1.00]"]["n_spans"] == 3
    assert slices["margin[0.50,1.00]"]["strict_correct"] == 3


def test_r2_gives_no_direction_columns_to_a_system_without_directions() -> None:
    (all_slice, *_) = evaluate_linking(
        id_answers(lambda text, a, b: "R.1"),
        _r2_docs(),
        system="ids",
        reference=load_reference(_pairs_kb(), "kb"),
        projection="id",
        has_direction=False,
    )

    assert all_slice.score["strict_correct"] == 2
    assert all_slice.score["reldir_accuracy"] is None
    assert all_slice.score["n_direction_scored"] is None


def test_r2_modelled_and_min_class_slices() -> None:
    runs = evaluate_linking(
        _r2_answer,
        _r2_docs(),
        system="stub",
        reference=load_reference(_pairs_kb(), "kb"),
        projection="dominant",
        has_direction=True,
        modelled=frozenset({"R.1"}),
        min_class_mentions=3,
    )
    by_slice = {r.score["slice"]: r.score for r in runs}

    assert by_slice["modelled"]["n_spans"] == 2
    assert by_slice["modelled"]["strict_correct"] == 2
    assert by_slice["min3"]["n_spans"] == 0
    assert by_slice["min3"]["strict_accuracy"] is None


def test_margin_strata_close_the_last_bin_and_refuse_out_of_range() -> None:
    assert margin_stratum(1.0) == "margin[0.50,1.00]"
    assert margin_stratum(0.0) == "margin[0.00,0.10)"
    with pytest.raises(ValueError):
        margin_stratum(1.5)


def _r1_docs() -> list[GoldDoc]:
    def span(i: int, entity_id: str) -> GtSpan:
        return GtSpan(
            itext=i // 2, a=5 * (i % 2), b=5 * (i % 2) + 4, entity_id=entity_id
        )

    return [
        GoldDoc(
            doc_id=0,
            text="aaaa bbbb",
            spans=(span(0, "R.1"), span(1, "R.1i")),
            p_incl=0.5,
        ),
        GoldDoc(
            doc_id=1,
            text="cccc dddd",
            spans=(span(2, "R.1"), span(3, "R.2")),
            p_incl=0.25,
        ),
    ]


def _r1_link(text: str, a: int, b: int) -> str | None:
    # Every R.1 mention in one cluster; the R.2 mention abstained.
    return None if (text, a) == ("cccc dddd", 5) else "K.1"


def test_r1_rows_per_slice_with_singleton_and_covered_columns() -> None:
    runs = evaluate_partition(
        _r1_link,
        _r1_docs(),
        system="stub",
        reference=load_reference(_pairs_kb(), "kb"),
        modelled=frozenset({"R.1"}),
        min_class_mentions=3,
    )
    by_slice = {r.score["slice"]: r.score for r in runs}

    assert {r.regime for r in runs} == {"r1"}
    assert by_slice["all"]["n_spans"] == 4
    assert by_slice["all"]["coverage"] == pytest.approx(3 / 4)
    assert by_slice["all"]["n_scored"] == 4
    assert by_slice["all"]["covered_n_scored"] == 3
    assert by_slice["all"]["bcubed_f1"] == pytest.approx(1.0)
    # The converse member folds onto R.1, so its mention completes the class.
    assert by_slice["modelled"]["n_spans"] == 3
    assert by_slice["min3"]["n_spans"] == 3
    assert by_slice["modelled"]["completeness"] == pytest.approx(1.0)


def test_r1_weights_by_inclusion_probability_and_needs_it_everywhere() -> None:
    (all_slice, *_) = evaluate_partition(
        _r1_link,
        _r1_docs(),
        system="stub",
        reference=load_reference(_pairs_kb(), "kb"),
        weighted=True,
    )
    # Weights 2, 2, 4, 4: the abstained span carries a third of the mass.
    assert all_slice.score["coverage"] == pytest.approx(8 / 12)
    assert all_slice.score["weighted"] is True

    unweighted = [GoldDoc(d.doc_id, d.text, d.spans) for d in _r1_docs()]
    with pytest.raises(ValueError, match="p_incl"):
        evaluate_partition(
            _r1_link,
            unweighted,
            system="stub",
            reference=load_reference(_pairs_kb(), "kb"),
            weighted=True,
        )


def test_inclusion_probabilities_attach_by_doc_id_and_refuse_gaps() -> None:
    docs = [GoldDoc(d.doc_id, d.text, d.spans) for d in _r1_docs()]

    attached = with_inclusion_probabilities(docs, {0: 0.5, 1: 0.2})

    assert [d.p_incl for d in attached] == [0.5, 0.2]
    with pytest.raises(ValueError, match="no inclusion probability"):
        with_inclusion_probabilities(docs, {0: 0.5})
