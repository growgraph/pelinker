"""Partition metrics: how a system's clusters partition gold mentions (regime R1).

Gold is a partition of annotated spans into classes (:func:`gold_classes`, under a
:class:`~pelinker.eval.reference.Reference`); a system's prediction is another partition,
its cluster or KB id per span. Only gold is folded into the reference; predictions are
scored as emitted, so a system that keeps two names for one relation pays for it.

B-cubed is the headline because it is defined per mention and decomposes into precision
(merge errors) and recall (split errors). Homogeneity and completeness give the same
decomposition in entropy terms; AMI and ARI are chance-corrected summaries.

**Abstentions.** A span the system declines to link has no cluster. With
``abstain_as_singleton`` (the default) each abstention is its own cluster: it costs
recall and cannot buy precision, so raising a threshold to drop hard mentions does not
improve the score. Without it, abstentions are left out and ``coverage`` says how many
were.

**Weights.** Gold documents are drawn with unequal inclusion probabilities, so each span
may carry the weight ``1 / p_incl`` of its document (:func:`inclusion_weights`). B-cubed,
homogeneity, completeness, V-measure and coverage use the weights. AMI and ARI are
defined over integer counts and stay unweighted.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from pelinker.eval.reference import Granularity, Reference
from pelinker.kb.ground_truth import GtSpan


@dataclass(frozen=True)
class BCubed:
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class PartitionScores:
    """R1 scores of one predicted partition against one gold partition."""

    bcubed: BCubed
    homogeneity: float
    completeness: float
    v_measure: float
    ami: float
    ari: float
    n_scored: int
    """Spans scored: every span with ``abstain_as_singleton``, else the covered ones."""
    coverage: float
    """Weighted share of spans the system linked."""

    def to_jsonable(self) -> dict[str, float | int]:
        return {
            "bcubed_precision": self.bcubed.precision,
            "bcubed_recall": self.bcubed.recall,
            "bcubed_f1": self.bcubed.f1,
            "homogeneity": self.homogeneity,
            "completeness": self.completeness,
            "v_measure": self.v_measure,
            "ami": self.ami,
            "ari": self.ari,
            "n_scored": self.n_scored,
            "coverage": self.coverage,
        }


def _checked_weights(n: int, weights: Sequence[float] | None) -> list[float]:
    if weights is None:
        return [1.0] * n
    if len(weights) != n:
        raise ValueError(f"got {len(weights)} weights for {n} items")
    out = [float(w) for w in weights]
    if any(not math.isfinite(w) or w <= 0.0 for w in out):
        raise ValueError("weights must be finite and positive")
    return out


def _contingency(
    gold: Sequence[Hashable], pred: Sequence[Hashable], weights: Sequence[float]
) -> tuple[
    dict[tuple[Hashable, Hashable], float], dict[Hashable, float], dict[Hashable, float]
]:
    cells: dict[tuple[Hashable, Hashable], float] = defaultdict(float)
    gold_mass: dict[Hashable, float] = defaultdict(float)
    pred_mass: dict[Hashable, float] = defaultdict(float)
    for g, p, w in zip(gold, pred, weights):
        cells[(g, p)] += w
        gold_mass[g] += w
        pred_mass[p] += w
    return cells, gold_mass, pred_mass


def bcubed(
    gold: Sequence[Hashable],
    pred: Sequence[Hashable],
    weights: Sequence[float] | None = None,
) -> BCubed:
    """B-cubed precision, recall and F1, optionally weighted per item.

    An item's precision is the weighted share of its predicted cluster that shares its
    gold class (itself included); recall swaps the roles. Both are averaged with the
    items' own weights. With unit weights this is the standard definition.
    """
    if len(gold) != len(pred):
        raise ValueError(f"gold has {len(gold)} items, pred has {len(pred)}")
    if not gold:
        raise ValueError("cannot score an empty partition")
    w = _checked_weights(len(gold), weights)
    cells, gold_mass, pred_mass = _contingency(gold, pred, w)
    total = sum(w)
    # Every item in cell (g, p) has the same precision W_gp / W_p, so summing per cell
    # is exact and linear in the number of cells.
    precision = sum(m * m / pred_mass[p] for (_, p), m in cells.items()) / total
    recall = sum(m * m / gold_mass[g] for (g, _), m in cells.items()) / total
    f1 = (
        0.0
        if precision + recall == 0
        else 2 * precision * recall / (precision + recall)
    )
    return BCubed(precision=precision, recall=recall, f1=f1)


def _entropy(mass: dict[Hashable, float], total: float) -> float:
    return -sum((m / total) * math.log(m / total) for m in mass.values() if m > 0)


def _conditional_entropy(
    cells: dict[tuple[Hashable, Hashable], float],
    given_mass: dict[Hashable, float],
    total: float,
    *,
    given_index: int,
) -> float:
    """H(X | Y) from the joint cell masses; ``given_index`` picks Y's side of the key."""
    return -sum(
        (m / total) * math.log(m / given_mass[key[given_index]])
        for key, m in cells.items()
        if m > 0
    )


def _homogeneity_completeness(
    gold: Sequence[Hashable], pred: Sequence[Hashable], weights: Sequence[float]
) -> tuple[float, float, float]:
    """Weighted homogeneity, completeness and V-measure (sklearn's, at unit weights)."""
    cells, gold_mass, pred_mass = _contingency(gold, pred, weights)
    total = sum(weights)
    h_gold = _entropy(gold_mass, total)
    h_pred = _entropy(pred_mass, total)
    h_gold_given_pred = _conditional_entropy(cells, pred_mass, total, given_index=1)
    h_pred_given_gold = _conditional_entropy(cells, gold_mass, total, given_index=0)
    homogeneity = 1.0 if h_gold == 0 else 1.0 - h_gold_given_pred / h_gold
    completeness = 1.0 if h_pred == 0 else 1.0 - h_pred_given_gold / h_pred
    v_measure = (
        0.0
        if homogeneity + completeness == 0
        else 2 * homogeneity * completeness / (homogeneity + completeness)
    )
    return homogeneity, completeness, v_measure


_ABSTAIN_PREFIX = "__abstain__"


def partition_scores(
    gold: Sequence[Hashable],
    pred: Sequence[Hashable | None],
    *,
    abstain_as_singleton: bool = True,
    weights: Sequence[float] | None = None,
) -> PartitionScores:
    """Score ``pred`` (``None`` = abstained) against ``gold``, one entry per gold span."""
    if len(gold) != len(pred):
        raise ValueError(f"gold has {len(gold)} items, pred has {len(pred)}")
    w = _checked_weights(len(gold), weights)
    covered_mass = sum(wi for p, wi in zip(pred, w) if p is not None)
    coverage = covered_mass / sum(w) if w else 0.0

    if abstain_as_singleton:
        # A fresh label per abstention: never equal to a real cluster or to another one.
        keep = list(range(len(gold)))
        scored_pred: list[Hashable] = [
            (_ABSTAIN_PREFIX, i) if p is None else p for i, p in enumerate(pred)
        ]
    else:
        keep = [i for i, p in enumerate(pred) if p is not None]
        scored_pred = [pred[i] for i in keep]
    scored_gold = [gold[i] for i in keep]
    scored_w = [w[i] for i in keep]
    if not keep:
        raise ValueError("no spans to score: the system abstained on every span")

    homogeneity, completeness, v_measure = _homogeneity_completeness(
        scored_gold, scored_pred, scored_w
    )
    # sklearn needs hashable-comparable labels of one kind; strings are.
    gold_str = [repr(g) for g in scored_gold]
    pred_str = [repr(p) for p in scored_pred]
    return PartitionScores(
        bcubed=bcubed(scored_gold, scored_pred, scored_w),
        homogeneity=homogeneity,
        completeness=completeness,
        v_measure=v_measure,
        ami=float(adjusted_mutual_info_score(gold_str, pred_str)),
        ari=float(adjusted_rand_score(gold_str, pred_str)),
        n_scored=len(keep),
        coverage=coverage,
    )


def gold_classes(
    spans: Sequence[GtSpan], reference: Reference, *, granularity: Granularity
) -> list[str]:
    """The gold class of each span under ``reference``: G_KB or G_adj, rel or reldir.

    Raises:
        ValueError: on a span without an ``entity_id``; an unlabelled span has no class,
            and scoring it as one would invent agreement.
    """
    out: list[str] = []
    for span in spans:
        if not span.entity_id:
            raise ValueError(
                f"gold span {(span.itext, span.a, span.b)} has no entity_id"
            )
        out.append(
            reference.class_of(
                span.entity_id,
                span.direction,
                granularity=granularity,
                span=(span.itext, span.a, span.b),
            )
        )
    return out


def inclusion_weights(p_incl: Sequence[float]) -> list[float]:
    """``1 / p_incl`` per span, from its document's inclusion probability."""
    out: list[float] = []
    for p in p_incl:
        p = float(p)
        if not 0.0 < p <= 1.0:
            raise ValueError(f"inclusion probability must be in (0, 1], got {p}")
        out.append(1.0 / p)
    return out
