"""Span-forced linking: window matching, per-gate decisions, abstentions."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pelinker.clustering.transform import TransformConfig
from pelinker.core.onto import NEGATIVE_LABEL, MentionCandidate
from pelinker.linker.direction_head import ConstantDirection, DirectionHead
from pelinker.linker.span_linking import link_spans, match_window
from pelinker.model import Linker, RowDecision
from pelinker.screener.ambient import NegativeClassScreener


def test_an_exact_window_wins_over_any_overlap() -> None:
    assert match_window(4, 9, [(0, 9), (4, 9), (4, 12)]) == (1, "exact")


def test_without_an_exact_window_the_largest_overlap_is_taken() -> None:
    # Span [4, 20): (4, 12) covers 8/16, (10, 30) covers 10/26.
    assert match_window(4, 20, [(10, 30), (4, 12)]) == (1, "overlap")


def test_a_window_hugging_the_span_beats_a_wide_one() -> None:
    assert match_window(5, 7, [(0, 20), (4, 8)]) == (1, "overlap")


def test_an_exact_overlap_tie_keeps_the_first_window() -> None:
    assert match_window(5, 7, [(4, 8), (5, 9)]) == (0, "overlap")


def test_a_span_no_window_touches_has_no_match() -> None:
    assert match_window(50, 60, [(0, 5)]) == (None, "none")


def _stub_linker(
    monkeypatch, windows: list[tuple[int, int]], decisions: list[RowDecision]
) -> Linker:
    linker = Linker()
    mentions = [
        MentionCandidate(mention="m", a=a, b=b, a_abs=a, b_abs=b, itext=0)
        for a, b in windows
    ]
    monkeypatch.setattr(
        linker,
        "encode_windows",
        lambda texts, max_length=None, *, use_gpu=False: (
            torch.zeros((len(windows), 4)),
            mentions,
        ),
    )
    monkeypatch.setattr(linker, "decide_rows", lambda _emb: decisions)
    return linker


_PASS = RowDecision(
    screener_pass=True,
    oov_pass=True,
    cluster_id=3,
    membership=0.8,
    entity_id="K.3",
    direction="inverse",
    direction_score=0.7,
)


def test_a_span_whose_window_passes_every_gate_is_linked(monkeypatch) -> None:
    linker = _stub_linker(monkeypatch, [(0, 5)], [_PASS])

    (link,) = link_spans(linker, "text", [(0, 5)], threshold=0.5)

    assert link.window_match == "exact"
    assert link.entity_id == "K.3"
    assert link.direction == "inverse"
    assert link.direction_score == pytest.approx(0.7)


def test_the_screener_never_makes_a_given_span_abstain(monkeypatch) -> None:
    """A given span is a predicate mention by assumption; detection is not re-asked."""
    screened_out = RowDecision(
        screener_pass=False,
        oov_pass=True,
        cluster_id=3,
        membership=0.8,
        entity_id="K.3",
        direction="forward",
        direction_score=0.9,
    )
    linker = _stub_linker(monkeypatch, [(0, 5)], [screened_out])

    (link,) = link_spans(linker, "text", [(0, 5)], threshold=0.5)

    assert link.entity_id == "K.3"
    assert link.direction == "forward"
    assert link.decision is not None and link.decision.screener_pass is False


@pytest.mark.parametrize(
    "decision",
    [
        RowDecision(
            screener_pass=True,
            oov_pass=False,
            cluster_id=3,
            membership=0.9,
            entity_id="K.3",
        ),
        RowDecision(
            screener_pass=True,
            oov_pass=True,
            cluster_id=3,
            membership=0.2,
            entity_id="K.3",
        ),
        RowDecision(
            screener_pass=True,
            oov_pass=True,
            cluster_id=-1,
            membership=0.9,
            entity_id=None,
        ),
    ],
    ids=["oov", "below-threshold", "noise"],
)
def test_a_failed_gate_is_an_abstention_that_keeps_its_verdicts(
    monkeypatch, decision: RowDecision
) -> None:
    linker = _stub_linker(monkeypatch, [(0, 5)], [decision])

    (link,) = link_spans(linker, "text", [(0, 5)], threshold=0.5)

    assert link.entity_id is None
    assert link.direction is None
    assert link.direction_score is None
    assert link.decision == decision


def test_a_span_without_a_window_abstains(monkeypatch) -> None:
    linker = _stub_linker(monkeypatch, [(0, 5)], [_PASS])

    (link,) = link_spans(linker, "text", [(40, 45)], threshold=0.5)

    assert link.window_match == "none"
    assert link.entity_id is None
    assert link.decision is None


def test_no_spans_encode_nothing() -> None:
    assert link_spans(Linker(), "text", [], threshold=0.5) == []


class _DummyTransformer:
    config = TransformConfig(
        pca_components=2, umap_components=2, cluster_viz_components=2
    )

    def transform(self, embeddings: np.ndarray):
        n = embeddings.shape[0]
        z = np.zeros(n, dtype=np.float32)
        return np.zeros((n, 2), dtype=np.float32), None, z, z, z

    def pca_coordinates(self, embeddings: np.ndarray) -> np.ndarray:
        return np.zeros((embeddings.shape[0], 2), dtype=np.float32)


def test_decide_rows_reports_every_row_without_a_threshold(monkeypatch) -> None:
    linker = Linker()
    linker.transformer = _DummyTransformer()
    linker.clusterer = object()
    linker.cluster_id_to_entity_id = {0: "K.0"}
    linker.direction_head = DirectionHead(
        models={}, constants={0: ConstantDirection("forward", 0.75)}
    )
    linker.screener = NegativeClassScreener(
        kind="lda", negative_label=NEGATIVE_LABEL, _estimator=None
    )
    monkeypatch.setattr(
        "pelinker.model.approximate_predict",
        lambda _c, _u: (np.array([0, -1, 0]), np.array([0.9, 0.95, 0.05])),
    )

    decisions = linker.decide_rows(torch.zeros((3, 4)))

    assert [d.entity_id for d in decisions] == ["K.0", None, "K.0"]
    assert [d.cluster_id for d in decisions] == [0, -1, 0]
    assert decisions[2].membership == pytest.approx(0.05)
    assert decisions[0].direction == "forward"
    assert decisions[0].direction_score == pytest.approx(0.75)
    assert (decisions[1].direction, decisions[1].direction_score) == (None, None)
    assert all(d.screener_pass and d.oov_pass for d in decisions)


def test_decide_rows_scores_rows_the_screener_rejects(monkeypatch) -> None:
    linker = Linker()
    linker.transformer = _DummyTransformer()
    linker.clusterer = object()
    linker.cluster_id_to_entity_id = {0: "K.0"}
    linker.screener = NegativeClassScreener(
        kind="lda", negative_label=NEGATIVE_LABEL, _estimator=None
    )
    monkeypatch.setattr(
        linker.screener,
        "predict_is_negative",
        lambda X: np.array([True, False]),
    )
    monkeypatch.setattr(
        "pelinker.model.approximate_predict",
        lambda _c, _u: (np.array([0, 0]), np.array([0.9, 0.8])),
    )

    decisions = linker.decide_rows(torch.zeros((2, 4)))

    assert [d.screener_pass for d in decisions] == [False, True]
    assert [d.entity_id for d in decisions] == ["K.0", "K.0"]
    assert decisions[0].membership == pytest.approx(0.9)
