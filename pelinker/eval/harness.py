"""One scoring path for the linker and every baseline, over gold-annotated documents.

Three regimes, deliberately separated:

- **End-to-end** — the system proposes spans *and* ids on raw text; scored with
  :func:`pelinker.kb.ground_truth.score_predictions_against_ground_truth` (span
  detection P/R/F1 + entity accuracy over matched spans).
- **Linking-only** — gold spans are given and the system only assigns an id per span.
  This isolates the discriminative comparison from span proposal, which for the linker
  (and the reference baselines) is lemma matching either way.
- **Partition** — gold spans are given and the system's answers are read as a partition
  of them, scored against the gold classes under a reference inventory
  (:func:`evaluate_partition`).

Every evaluation records wall-clock time and document count, so runtime tables come from
the same run as the quality numbers.
"""

from __future__ import annotations

import json
import pathlib
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from pelinker.eval.partition import gold_classes, partition_scores
from pelinker.eval.reference import Granularity, Reference
from pelinker.kb.ground_truth import (
    GroundTruthScore,
    GtSpan,
    load_ground_truth_spans,
    score_predictions_against_ground_truth,
)


@dataclass(frozen=True)
class GoldDoc:
    """One gold-annotated document: text plus its spans (``itext`` already set)."""

    doc_id: int
    text: str
    spans: tuple[GtSpan, ...]


def load_gold_docs(path: pathlib.Path | str) -> list[GoldDoc]:
    """Read the document-list gold JSON, keeping text and spans grouped per document.

    ``itext`` on the returned spans is the document's position in the file — the same
    convention :func:`load_ground_truth_spans` applies — so predictions indexed by
    position in the returned list line up.
    """
    p = pathlib.Path(path).expanduser()
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else [data]
    spans_by_doc: dict[int, list[GtSpan]] = {}
    for span in load_ground_truth_spans(p):
        spans_by_doc.setdefault(span.itext, []).append(span)
    docs: list[GoldDoc] = []
    for itext, item in enumerate(items):
        docs.append(
            GoldDoc(
                doc_id=int(item.get("doc_id", itext)),
                text=str(item["text"]),
                spans=tuple(spans_by_doc.get(itext, [])),
            )
        )
    return docs


PredictFn = Callable[[list[str]], Sequence[Mapping[str, Any]]]
"""Texts → prediction rows (``itext``/``a``/``b``/``entity_id_predicted``)."""

LinkFn = Callable[[str, int, int], str | None]
"""(text, a, b) → predicted entity id, or ``None`` to abstain."""


@dataclass(frozen=True)
class EvalRun:
    """A scored regime plus its runtime, ready for a results table."""

    system: str
    regime: str
    n_docs: int
    wall_seconds: float
    score: dict[str, Any]

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "regime": self.regime,
            "n_docs": self.n_docs,
            "wall_seconds": round(self.wall_seconds, 3),
            **self.score,
        }


def evaluate_end_to_end(
    predict_fn: PredictFn,
    docs: Sequence[GoldDoc],
    *,
    system: str,
    match_mode: str = "overlap",
    predicted_id_to_kb_in: Mapping[str, str] | None = None,
    canonicalize: Mapping[str, str] | None = None,
) -> EvalRun:
    """Span+link scoring of a full predictor over the gold documents.

    ``canonicalize`` folds converse pairs onto the canonical space gold is annotated in;
    see :func:`pelinker.eval.kb.canonical_id_map`.
    """
    gold = [span for doc in docs for span in doc.spans]
    t0 = time.perf_counter()
    predictions = predict_fn([doc.text for doc in docs])
    wall = time.perf_counter() - t0
    score: GroundTruthScore = score_predictions_against_ground_truth(
        list(predictions),
        gold,
        match_mode=match_mode,
        predicted_id_to_kb_in=predicted_id_to_kb_in,
        canonicalize=canonicalize,
    )
    return EvalRun(
        system=system,
        regime="end_to_end",
        n_docs=len(docs),
        wall_seconds=wall,
        score=score.to_jsonable(),
    )


@dataclass(frozen=True)
class LinkingOnlyScore:
    """Id assignment quality when spans are given."""

    n_spans: int
    n_predicted: int
    n_correct: int

    @property
    def coverage(self) -> float | None:
        """Fraction of gold spans the system committed an id to (1 − abstention)."""
        if self.n_spans == 0:
            return None
        return self.n_predicted / self.n_spans

    @property
    def accuracy_on_predicted(self) -> float | None:
        if self.n_predicted == 0:
            return None
        return self.n_correct / self.n_predicted

    @property
    def accuracy_overall(self) -> float | None:
        """Abstentions count as wrong — the honest headline number."""
        if self.n_spans == 0:
            return None
        return self.n_correct / self.n_spans

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "n_spans": self.n_spans,
            "n_predicted": self.n_predicted,
            "n_correct": self.n_correct,
            "coverage": self.coverage,
            "accuracy_on_predicted": self.accuracy_on_predicted,
            "accuracy_overall": self.accuracy_overall,
        }


def evaluate_linking_only(
    link_fn: LinkFn,
    docs: Sequence[GoldDoc],
    *,
    system: str,
    predicted_id_to_kb_in: Mapping[str, str] | None = None,
    canonicalize: Mapping[str, str] | None = None,
) -> EvalRun:
    """Score id assignment over the gold spans that carry an entity id.

    Ids are compared in the same space as the end-to-end regime: mapped onto input-KB ids
    when the system emits minted ones, then folded onto the canonical member of each
    converse pair. Direction is not scored here — the reference baselines assign an id and
    nothing else, so orientation belongs to the gold's own directionality analysis.
    """
    n_spans = n_predicted = n_correct = 0
    t0 = time.perf_counter()
    for doc in docs:
        for span in doc.spans:
            if span.entity_id is None:
                continue
            n_spans += 1
            predicted = link_fn(doc.text, span.a, span.b)
            if predicted is None:
                continue
            pred_id = str(predicted)
            if predicted_id_to_kb_in is not None:
                mapped = predicted_id_to_kb_in.get(pred_id)
                if mapped is None:
                    # Unmappable id: not comparable, so it counts as neither a hit nor a
                    # miss — the same convention the end-to-end scorer uses.
                    continue
                pred_id = str(mapped)
            n_predicted += 1
            gold_id = span.entity_id
            if canonicalize is not None:
                pred_id = str(canonicalize.get(pred_id, pred_id))
                gold_id = str(canonicalize.get(gold_id, gold_id))
            if pred_id == gold_id:
                n_correct += 1
    wall = time.perf_counter() - t0
    score = LinkingOnlyScore(
        n_spans=n_spans, n_predicted=n_predicted, n_correct=n_correct
    )
    return EvalRun(
        system=system,
        regime="linking_only",
        n_docs=len(docs),
        wall_seconds=wall,
        score=score.to_jsonable(),
    )


def evaluate_partition(
    link_fn: LinkFn,
    docs: Sequence[GoldDoc],
    *,
    system: str,
    reference: Reference,
    granularity: Granularity = "relation",
    abstain_as_singleton: bool = True,
) -> EvalRun:
    """Score the partition ``link_fn`` induces on the labelled gold spans (R1).

    ``link_fn`` returns whatever the system groups mentions by — a KB id, a minted
    cluster id or a baseline's group id — and ``None`` to abstain. Gold is folded into
    ``reference`` at ``granularity`` (:func:`~pelinker.eval.partition.gold_classes`);
    predictions are scored as emitted (:func:`~pelinker.eval.partition.partition_scores`).
    """
    spans = [
        (doc, span) for doc in docs for span in doc.spans if span.entity_id is not None
    ]
    if not spans:
        raise ValueError("no labelled gold spans to score")
    gold = gold_classes([span for _, span in spans], reference, granularity=granularity)
    t0 = time.perf_counter()
    predicted = [link_fn(doc.text, span.a, span.b) for doc, span in spans]
    wall = time.perf_counter() - t0
    scores = partition_scores(
        gold, predicted, abstain_as_singleton=abstain_as_singleton
    )
    return EvalRun(
        system=system,
        regime=f"partition:{reference.name}:{granularity}",
        n_docs=len(docs),
        wall_seconds=wall,
        score={
            "reference": reference.name,
            "granularity": granularity,
            "abstain_as_singleton": abstain_as_singleton,
            **scores.to_jsonable(),
        },
    )
