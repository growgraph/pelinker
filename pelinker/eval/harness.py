"""One scoring path for the linker and every baseline, over gold-annotated documents.

Three regimes, deliberately separated:

- **R1, partition** (:func:`evaluate_partition`) — gold spans are given and the system's
  answers are read as a partition of them, scored against the gold classes under a
  reference inventory. Predictions are scored as emitted.
- **R2, linking** (:func:`evaluate_linking`) — gold spans are given and each answer is
  read as a KB relation (for a clustering system, through its dominant map) with an
  optional direction. Two accuracies bound the projection: **strict**, in canonical
  space (converse members fold onto their canonical member), and **T̂**, where the
  answer and the gold id count as one when the reference folds them into one class.
  Their gap is the cost of the merges the reference does not accept.
- **E2E, end to end** (:func:`evaluate_end_to_end`) — the system proposes spans *and*
  ids on raw text; span detection P/R/F1 plus entity accuracy over matched spans.

R1 and R2 are reported over slices of the gold spans (:data:`SLICE_ALL`,
:data:`SLICE_MODELLED`, and classes with at least ``min_class_mentions`` mentions); R2
adds strata of the dominant margin. Every evaluation records wall-clock time and
document count, so runtime tables come from the same run as the quality numbers.
"""

from __future__ import annotations

import json
import pathlib
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from pelinker.eval.partition import (
    PartitionScores,
    gold_classes,
    inclusion_weights,
    partition_scores,
)
from pelinker.eval.reference import DIRECTION_UNANNOTATED, Granularity, Reference
from pelinker.kb.ground_truth import (
    GroundTruthScore,
    GtSpan,
    load_ground_truth_spans,
    score_predictions_against_ground_truth,
)

REGIME_R1 = "r1"
REGIME_R2 = "r2"
REGIME_E2E = "e2e"
REGIMES = (REGIME_R1, REGIME_R2, REGIME_E2E)

SLICE_ALL = "all"
SLICE_MODELLED = "modelled"
"""Gold spans whose canonical id the system can emit (its modelled relations)."""
MIN_CLASS_MENTIONS = 5
"""Default class-size floor of the min-class slice; B-cubed recall is trivially 1 on a
singleton class, so small classes flatter it."""

MARGIN_EDGES = (0.0, 0.1, 0.25, 0.5, 1.0)
"""Bin edges of the dominant-margin strata in R2 (last bin closed)."""


@dataclass(frozen=True)
class GoldDoc:
    """One gold-annotated document: text plus its spans (``itext`` already set)."""

    doc_id: int
    text: str
    spans: tuple[GtSpan, ...]
    p_incl: float | None = None
    """Probability the document was drawn into the sample, when known."""


def load_gold_docs(path: pathlib.Path | str) -> list[GoldDoc]:
    """Read the document-list gold JSON, keeping text and spans grouped per document.

    ``itext`` on the returned spans is the document's position in the file — the same
    convention :func:`load_ground_truth_spans` applies — so predictions indexed by
    position in the returned list line up. A document's ``p_incl`` is read when present.
    """
    p = pathlib.Path(path).expanduser()
    data = json.loads(p.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else [data]
    spans_by_doc: dict[int, list[GtSpan]] = {}
    for span in load_ground_truth_spans(p):
        spans_by_doc.setdefault(span.itext, []).append(span)
    docs: list[GoldDoc] = []
    for itext, item in enumerate(items):
        p_incl = item.get("p_incl")
        docs.append(
            GoldDoc(
                doc_id=int(item.get("doc_id", itext)),
                text=str(item["text"]),
                spans=tuple(spans_by_doc.get(itext, [])),
                p_incl=None if p_incl is None else float(p_incl),
            )
        )
    return docs


def with_inclusion_probabilities(
    docs: Sequence[GoldDoc], p_incl: Mapping[int, float]
) -> list[GoldDoc]:
    """``docs`` with ``p_incl`` set from a ``doc_id`` → probability map.

    Raises:
        ValueError: A document has no probability in ``p_incl``; partial weights would
            reweight some documents and not others.
    """
    missing = sorted(d.doc_id for d in docs if d.doc_id not in p_incl)
    if missing:
        raise ValueError(
            f"{len(missing)} gold documents have no inclusion probability: "
            f"{missing[:10]}"
        )
    return [replace(d, p_incl=float(p_incl[d.doc_id])) for d in docs]


PredictFn = Callable[[list[str]], Sequence[Mapping[str, Any]]]
"""Texts → prediction rows (``itext``/``a``/``b``/``entity_id_predicted``)."""

LinkFn = Callable[[str, int, int], str | None]
"""(text, a, b) → the system's label for the span (a KB id, a cluster or group id), or
``None`` to abstain."""


@dataclass(frozen=True)
class LinkAnswer:
    """A system's R2 answer on one span."""

    relation: str | None
    """KB id the answer projects onto; ``None`` is an abstention."""
    direction: str | None = None
    """Direction relative to ``relation``, for a system that emits one."""
    margin: float | None = None
    """Dominant margin of the cluster the answer was projected from, if any."""


ABSTAIN = LinkAnswer(relation=None)

AnswerFn = Callable[[str, int, int], LinkAnswer]
"""(text, a, b) → the system's R2 answer on the span."""


def id_answers(link_fn: LinkFn) -> AnswerFn:
    """R2 answers of a system that emits KB ids directly and no direction."""

    def answer(text: str, a: int, b: int) -> LinkAnswer:
        return LinkAnswer(relation=link_fn(text, a, b))

    return answer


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
        regime=REGIME_E2E,
        n_docs=len(docs),
        wall_seconds=wall,
        score={"reference": "kb", "slice": SLICE_ALL, **score.to_jsonable()},
    )


def _labelled(docs: Sequence[GoldDoc]) -> list[tuple[GoldDoc, GtSpan]]:
    return [(d, s) for d in docs for s in d.spans if s.entity_id is not None]


def min_class_slice_name(min_class_mentions: int) -> str:
    return f"min{min_class_mentions}"


def _slices(
    spans: Sequence[GtSpan],
    classes: Sequence[str],
    reference: Reference,
    *,
    modelled: frozenset[str] | None,
    min_class_mentions: int,
) -> dict[str, list[int]]:
    """Slice name → indices into ``spans``; ``modelled=None`` means every KB relation."""
    sizes = Counter(classes)
    out = {SLICE_ALL: list(range(len(spans)))}
    out[SLICE_MODELLED] = [
        i
        for i, s in enumerate(spans)
        if modelled is None
        or reference.canonical.get(str(s.entity_id), str(s.entity_id)) in modelled
    ]
    out[min_class_slice_name(min_class_mentions)] = [
        i for i, c in enumerate(classes) if sizes[c] >= min_class_mentions
    ]
    return out


def _partition_columns(scores: PartitionScores | None, prefix: str) -> dict[str, Any]:
    keys = (
        "bcubed_precision",
        "bcubed_recall",
        "bcubed_f1",
        "homogeneity",
        "completeness",
        "v_measure",
        "ami",
        "ari",
        "n_scored",
    )
    if scores is None:
        return {f"{prefix}{k}": None for k in keys}
    flat = scores.to_jsonable()
    return {f"{prefix}{k}": flat[k] for k in keys}


def evaluate_partition(
    link_fn: LinkFn,
    docs: Sequence[GoldDoc],
    *,
    system: str,
    reference: Reference,
    granularity: Granularity = "relation",
    modelled: frozenset[str] | None = None,
    min_class_mentions: int = MIN_CLASS_MENTIONS,
    weighted: bool = False,
) -> list[EvalRun]:
    """Score the partition ``link_fn`` induces on the labelled gold spans (R1).

    ``link_fn`` returns whatever the system groups mentions by — a KB id, a minted
    cluster id or a baseline's group id — and ``None`` to abstain. Gold is folded into
    ``reference`` at ``granularity`` (:func:`~pelinker.eval.partition.gold_classes`);
    predictions are scored as emitted. One run per slice: the headline columns count
    each abstention as a singleton; the ``covered_`` columns leave abstentions out, with
    ``coverage`` beside them. ``weighted`` reweights by each document's ``1 / p_incl``.

    Raises:
        ValueError: No labelled gold span, or ``weighted`` with a document lacking
            ``p_incl``.
    """
    pairs = _labelled(docs)
    if not pairs:
        raise ValueError("no labelled gold spans to score")
    spans = [span for _, span in pairs]
    gold = gold_classes(spans, reference, granularity=granularity)
    weights: list[float] | None = None
    if weighted:
        missing = sorted({d.doc_id for d, _ in pairs if d.p_incl is None})
        if missing:
            raise ValueError(f"documents without p_incl: {missing[:10]}")
        weights = inclusion_weights([float(d.p_incl or 0.0) for d, _ in pairs])
    t0 = time.perf_counter()
    predicted = [link_fn(doc.text, span.a, span.b) for doc, span in pairs]
    wall = time.perf_counter() - t0

    runs: list[EvalRun] = []
    for name, idx in _slices(
        spans,
        gold,
        reference,
        modelled=modelled,
        min_class_mentions=min_class_mentions,
    ).items():
        sub_gold = [gold[i] for i in idx]
        sub_pred = [predicted[i] for i in idx]
        sub_w = None if weights is None else [weights[i] for i in idx]
        headline: PartitionScores | None = None
        covered: PartitionScores | None = None
        coverage: float | None = None
        if idx:
            headline = partition_scores(
                sub_gold, sub_pred, abstain_as_singleton=True, weights=sub_w
            )
            coverage = headline.coverage
            if any(p is not None for p in sub_pred):
                covered = partition_scores(
                    sub_gold, sub_pred, abstain_as_singleton=False, weights=sub_w
                )
        runs.append(
            EvalRun(
                system=system,
                regime=REGIME_R1,
                n_docs=len(docs),
                wall_seconds=wall,
                score={
                    "reference": reference.name,
                    "granularity": granularity,
                    "slice": name,
                    "weighted": weighted,
                    "n_spans": len(idx),
                    "coverage": coverage,
                    **_partition_columns(headline, ""),
                    **_partition_columns(covered, "covered_"),
                },
            )
        )
    return runs


@dataclass(frozen=True)
class _Judged:
    linked: bool
    margin_abstained: bool
    strict: bool
    in_t_hat: bool
    direction_scored: bool
    """Gold carries a direction and the system emits directions."""
    reldir: bool
    margin: float | None


def _ratio(n: int, d: int) -> float | None:
    return None if d == 0 else n / d


def _linking_score(judged: Sequence[_Judged], *, has_direction: bool) -> dict[str, Any]:
    n = len(judged)
    linked = [j for j in judged if j.linked]
    strict = sum(j.strict for j in judged)
    t_hat = sum(j.in_t_hat for j in judged)
    dir_scored = [j for j in judged if j.direction_scored]
    reldir = sum(j.reldir for j in dir_scored)
    strict_dir = [j for j in dir_scored if j.strict]
    strict_accuracy = _ratio(strict, n)
    t_hat_accuracy = _ratio(t_hat, n)
    return {
        "n_spans": n,
        "n_linked": len(linked),
        "n_margin_abstained": sum(j.margin_abstained for j in judged),
        "coverage": _ratio(len(linked), n),
        "strict_correct": strict,
        "strict_accuracy": strict_accuracy,
        "strict_accuracy_on_linked": _ratio(strict, len(linked)),
        "t_hat_correct": t_hat,
        "t_hat_accuracy": t_hat_accuracy,
        "t_hat_accuracy_on_linked": _ratio(t_hat, len(linked)),
        "merge_cost": (
            None
            if strict_accuracy is None or t_hat_accuracy is None
            else t_hat_accuracy - strict_accuracy
        ),
        "n_direction_scored": len(dir_scored) if has_direction else None,
        "reldir_correct": reldir if has_direction else None,
        "reldir_accuracy": _ratio(reldir, len(dir_scored)) if has_direction else None,
        "direction_accuracy_on_strict": (
            _ratio(sum(j.reldir for j in strict_dir), len(strict_dir))
            if has_direction
            else None
        ),
    }


def margin_stratum(margin: float, edges: Sequence[float] = MARGIN_EDGES) -> str:
    """Name of the margin bin ``margin`` falls in (``margin[0.10,0.25)``)."""
    for lo, hi in zip(edges, edges[1:]):
        last = hi == edges[-1]
        if lo <= margin < hi or (last and margin == hi):
            close = "]" if last else ")"
            return f"margin[{lo:.2f},{hi:.2f}{close}"
    raise ValueError(f"margin {margin} outside the strata edges {tuple(edges)}")


def evaluate_linking(
    answer_fn: AnswerFn,
    docs: Sequence[GoldDoc],
    *,
    system: str,
    reference: Reference,
    projection: str,
    has_direction: bool,
    modelled: frozenset[str] | None = None,
    min_class_mentions: int = MIN_CLASS_MENTIONS,
    margin_cut: float | None = None,
    margin_edges: Sequence[float] = MARGIN_EDGES,
) -> list[EvalRun]:
    """Score each system answer on the labelled gold spans as a KB link (R2).

    - **strict**: the answer and the gold id have one canonical member
      (``reference.canonical``, tier 0);
    - **T̂**: the reference folds them into one class (``reference.relation_of``; senses
      are not part of a link);
    - **reldir**: strict and the directions agree, both re-read against the canonical
      member, over spans whose gold carries a direction (``has_direction`` only; a system
      without a direction output gets ``None`` here rather than free credit on
      symmetric relations).

    Abstentions count as wrong in the ``*_accuracy`` columns and are left out of the
    ``*_on_linked`` ones. An answer whose margin is below ``margin_cut`` is an
    abstention. Beyond the slices of :func:`evaluate_partition`, answers that carry a
    margin are stratified by it (pre-cut), one run per non-empty stratum.

    Args:
        projection: How answers reach the KB (``id`` for systems that emit KB ids,
            ``dominant`` for clusters read through their dominant map); recorded only.
    """
    pairs = _labelled(docs)
    if not pairs:
        raise ValueError("no labelled gold spans to score")
    t0 = time.perf_counter()
    answers = [answer_fn(doc.text, span.a, span.b) for doc, span in pairs]
    wall = time.perf_counter() - t0
    judged = [
        _judge(span, ans, reference, has_direction=has_direction, margin_cut=margin_cut)
        for (_, span), ans in zip(pairs, answers)
    ]
    spans = [span for _, span in pairs]
    classes = [reference.relation_of(str(s.entity_id)) for s in spans]
    slices = _slices(
        spans,
        classes,
        reference,
        modelled=modelled,
        min_class_mentions=min_class_mentions,
    )
    strata: dict[str, list[int]] = {}
    for i, j in enumerate(judged):
        if j.margin is not None:
            strata.setdefault(margin_stratum(j.margin, margin_edges), []).append(i)
    slices.update(sorted(strata.items()))

    return [
        EvalRun(
            system=system,
            regime=REGIME_R2,
            n_docs=len(docs),
            wall_seconds=wall,
            score={
                "reference": reference.name,
                "slice": name,
                "projection": projection,
                "margin_cut": margin_cut,
                **_linking_score([judged[i] for i in idx], has_direction=has_direction),
            },
        )
        for name, idx in slices.items()
    ]


def _judge(
    span: GtSpan,
    answer: LinkAnswer,
    reference: Reference,
    *,
    has_direction: bool,
    margin_cut: float | None,
) -> _Judged:
    gold_id = str(span.entity_id)
    gold_dir = reference.direction_of(gold_id, span.direction)
    direction_scored = has_direction and gold_dir != DIRECTION_UNANNOTATED
    cut = (
        margin_cut is not None
        and answer.relation is not None
        and answer.margin is not None
        and answer.margin < margin_cut
    )
    if answer.relation is None or cut:
        return _Judged(
            linked=False,
            margin_abstained=cut,
            strict=False,
            in_t_hat=False,
            direction_scored=direction_scored,
            reldir=False,
            margin=answer.margin,
        )
    pred = answer.relation
    strict = reference.canonical.get(pred, pred) == reference.canonical.get(
        gold_id, gold_id
    )
    in_t_hat = reference.relation_of(pred) == reference.relation_of(gold_id)
    reldir = (
        direction_scored
        and strict
        and answer.direction is not None
        and reference.direction_of(pred, answer.direction) == gold_dir
    )
    return _Judged(
        linked=True,
        margin_abstained=False,
        strict=strict,
        in_t_hat=in_t_hat,
        direction_scored=direction_scored,
        reldir=reldir,
        margin=answer.margin,
    )


def gold_class_sizes(
    docs: Sequence[GoldDoc], reference: Reference, granularity: Granularity
) -> dict[str, int]:
    """Labelled gold mentions per gold class, largest first."""
    spans = [span for _, span in _labelled(docs)]
    sizes = Counter(gold_classes(spans, reference, granularity=granularity))
    return dict(sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0])))
