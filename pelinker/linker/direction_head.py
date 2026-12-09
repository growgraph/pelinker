"""Per-mention direction of a linked predicate, read from the mention's own vector.

A cluster can hold both voices of one relation, so one direction per cluster misreads
every mention of its minority voice. The head decides direction per mention instead: a
linear model per cluster on the PCA output (the coordinates UMAP is fit on, and the ones
HDBSCAN sees under ``skip_umap``).

Directions are relative to the mention's canonical relation, as
:func:`pelinker.kb.classes.add_view_columns` writes them: ``forward``, ``inverse`` or
``symmetric``. Per emergent cluster, over its training rows:

- the cluster's relation is its most frequent canonical relation (ties by name). When
  that relation is symmetric, or the cluster holds no ``forward`` or ``inverse`` row, the
  cluster emits ``symmetric`` with score ``1.0``;
- when ``forward`` and ``inverse`` each have at least ``min_class_size`` rows, a
  logistic regression on the standardized PCA output decides, and the score is the
  probability of the emitted direction. It is unweighted, so the score follows the
  cluster's own direction mix: class weights would inflate the few minority rows of a
  nearly one-voice cluster and misread its majority;
- otherwise the cluster emits the majority of its ``forward`` / ``inverse`` rows (ties by
  name), scored by that direction's share of them.

A relation is symmetric when its training mentions read ``symmetric``: the class view
gives every mention of a symmetric relation that direction.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from pelinker.kb.classes import (
    DIRECTION_FORWARD,
    DIRECTION_INVERSE,
    DIRECTION_SYMMETRIC,
    RELATION_DIRECTION_COLUMN,
)
from pelinker.kb.kb_out import cluster_direction_summary

NOISE_CLUSTER_ID = -1
ORIENTED_DIRECTIONS = (DIRECTION_FORWARD, DIRECTION_INVERSE)

_MAX_ITER = 1000


@dataclass(frozen=True)
class ConstantDirection:
    """The direction a cluster without a model emits for every mention."""

    direction: str
    score: float


@dataclass
class DirectionHead:
    """Cluster id + PCA coordinates → direction and its probability, per mention."""

    models: dict[int, Pipeline]
    """Clusters whose two oriented directions both clear the class floor."""
    constants: dict[int, ConstantDirection]
    """Every other cluster seen in training, symmetric ones included."""

    @property
    def n_clusters_with_model(self) -> int:
        return len(self.models)

    @property
    def n_clusters_constant(self) -> int:
        return len(self.constants)

    def predict(
        self, cluster_ids: np.ndarray, X_pca: np.ndarray
    ) -> tuple[list[str | None], np.ndarray]:
        """Direction and score per row.

        Returns:
            ``(directions, scores)``. Noise rows (``-1``) and clusters the head was not
            trained on get ``None`` with score ``0.0``.
        """
        clusters = np.asarray(cluster_ids, dtype=np.int64).ravel()
        if X_pca.ndim != 2 or X_pca.shape[0] != len(clusters):
            raise ValueError(
                f"X_pca must be 2D with one row per cluster id, got shape {X_pca.shape} "
                f"for {len(clusters)} cluster ids"
            )
        directions: list[str | None] = [None] * len(clusters)
        scores = np.zeros(len(clusters), dtype=np.float64)
        xf = np.asarray(X_pca, dtype=np.float64)
        for cluster in np.unique(clusters).tolist():
            idx = np.flatnonzero(clusters == cluster)
            constant = self.constants.get(cluster)
            if constant is not None:
                for i in idx.tolist():
                    directions[i] = constant.direction
                scores[idx] = constant.score
                continue
            model = self.models.get(cluster)
            if model is None:
                continue
            proba = model.predict_proba(xf[idx])
            best = np.argmax(proba, axis=1)
            classes = np.asarray(model.classes_, dtype=object)
            for i, k in zip(idx.tolist(), best.tolist()):
                directions[i] = str(classes[k])
            scores[idx] = proba[np.arange(len(idx)), best]
        return directions, scores


def fit_direction_head(
    cluster_ids: np.ndarray,
    X_pca: np.ndarray,
    relations: np.ndarray,
    directions: np.ndarray,
    *,
    min_class_size: int,
    random_state: int,
) -> DirectionHead:
    """Fit one direction rule per emergent cluster (see the module docstring).

    Args:
        cluster_ids: Cluster per training row; noise rows (``-1``) are not trained on.
        X_pca: PCA output per row.
        relations: Canonical relation per row.
        directions: Direction per row relative to its canonical relation.
        min_class_size: Rows each of ``forward`` and ``inverse`` needs for a model.
        random_state: Seed of every logistic regression.
    """
    clusters = np.asarray(cluster_ids, dtype=np.int64).ravel()
    rel = np.asarray(relations).astype(str)
    dirs = np.asarray(directions).astype(str)
    if X_pca.ndim != 2:
        raise ValueError(f"X_pca must be 2D, got shape {X_pca.shape}")
    if not len(clusters) == X_pca.shape[0] == len(rel) == len(dirs):
        raise ValueError(
            "cluster_ids, X_pca rows, relations and directions must have equal length"
        )
    if min_class_size < 1:
        raise ValueError("min_class_size must be >= 1")
    unknown = set(dirs) - {*ORIENTED_DIRECTIONS, DIRECTION_SYMMETRIC}
    if unknown:
        raise ValueError(f"unknown directions: {sorted(unknown)}")

    symmetric_relations = set(rel[dirs == DIRECTION_SYMMETRIC])
    xf = np.asarray(X_pca, dtype=np.float64)
    models: dict[int, Pipeline] = {}
    constants: dict[int, ConstantDirection] = {}
    for cluster in np.unique(clusters[clusters != NOISE_CLUSTER_ID]).tolist():
        in_cluster = clusters == cluster
        oriented = in_cluster & np.isin(dirs, ORIENTED_DIRECTIONS)
        if _dominant(rel[in_cluster]) in symmetric_relations or not oriented.any():
            constants[cluster] = ConstantDirection(DIRECTION_SYMMETRIC, 1.0)
            continue
        y = dirs[oriented]
        counts = {d: int(np.count_nonzero(y == d)) for d in ORIENTED_DIRECTIONS}
        if min(counts.values()) >= min_class_size:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=_MAX_ITER,
                    random_state=random_state,
                ),
            )
            model.fit(xf[oriented], y)
            models[cluster] = model
            continue
        majority = min(ORIENTED_DIRECTIONS, key=lambda d: (-counts[d], d))
        constants[cluster] = ConstantDirection(majority, counts[majority] / len(y))
    return DirectionHead(models=models, constants=constants)


def _dominant(values: np.ndarray) -> str:
    labels, counts = np.unique(values, return_counts=True)
    top = int(counts.max())
    return str(min(str(v) for v, c in zip(labels, counts) if int(c) == top))


@dataclass(frozen=True)
class DirectionFidelityMetrics:
    """Held-out accuracy of the direction head against the weak ``relation_direction``.

    Rows are the holdout's mentions with a ``forward`` or ``inverse`` direction in an
    emergent cluster. A row the head (or the baseline) emits nothing or ``symmetric`` for
    counts as wrong. The baseline is one direction per cluster: the majority direction
    of the cluster's training rows. Balanced accuracies average the recall of
    ``forward`` and ``inverse`` over those present.
    """

    n_oriented: int
    head_accuracy: float | None
    head_balanced_accuracy: float | None
    cluster_accuracy: float | None
    cluster_balanced_accuracy: float | None
    n_clusters_with_model: int
    """Clusters of the measured head (trained without the holdout) with a model."""
    n_clusters_constant: int
    """Clusters of the measured head emitting a constant direction."""

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "n_oriented": int(self.n_oriented),
            "head_accuracy": self.head_accuracy,
            "head_balanced_accuracy": self.head_balanced_accuracy,
            "cluster_accuracy": self.cluster_accuracy,
            "cluster_balanced_accuracy": self.cluster_balanced_accuracy,
            "n_clusters_with_model": int(self.n_clusters_with_model),
            "n_clusters_constant": int(self.n_clusters_constant),
        }


def cluster_majority_directions(
    cluster_ids: np.ndarray, directions: np.ndarray
) -> dict[int, str]:
    """Cluster → majority direction of its rows (ties by name; noise excluded)."""
    frame = pd.DataFrame(
        {
            "cluster": np.asarray(cluster_ids, dtype=np.int64).ravel(),
            RELATION_DIRECTION_COLUMN: np.asarray(directions).astype(str),
        }
    )
    return {
        cluster: str(info["dominant_direction"])
        for cluster, info in cluster_direction_summary(frame).items()
    }


def evaluate_direction_fidelity(
    *,
    head: DirectionHead,
    cluster_ids: np.ndarray,
    X_pca: np.ndarray,
    directions: np.ndarray,
    cluster_direction: Mapping[int, str],
) -> DirectionFidelityMetrics:
    """Score ``head`` and the one-direction-per-cluster baseline on held-out rows.

    Args:
        cluster_ids: Cluster per holdout row.
        X_pca: PCA output per holdout row.
        directions: Weak direction per holdout row, relative to its canonical relation.
        cluster_direction: The baseline, built from the training rows only
            (:func:`cluster_majority_directions`).
    """
    clusters = np.asarray(cluster_ids, dtype=np.int64).ravel()
    truth = np.asarray(directions).astype(str)
    scored = (clusters != NOISE_CLUSTER_ID) & np.isin(truth, ORIENTED_DIRECTIONS)
    predicted, _ = head.predict(clusters[scored], np.asarray(X_pca)[scored])
    head_pred = np.asarray(
        ["" if d is None else d for d in predicted], dtype=object
    ).astype(str)
    cluster_pred = np.asarray(
        [cluster_direction.get(int(c), "") for c in clusters[scored]], dtype=object
    ).astype(str)
    y = truth[scored]
    return DirectionFidelityMetrics(
        n_oriented=int(scored.sum()),
        head_accuracy=_accuracy(y, head_pred),
        head_balanced_accuracy=_balanced_accuracy(y, head_pred),
        cluster_accuracy=_accuracy(y, cluster_pred),
        cluster_balanced_accuracy=_balanced_accuracy(y, cluster_pred),
        n_clusters_with_model=head.n_clusters_with_model,
        n_clusters_constant=head.n_clusters_constant,
    )


def _accuracy(y: np.ndarray, pred: np.ndarray) -> float | None:
    return None if len(y) == 0 else float(np.mean(y == pred))


def _balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float | None:
    recalls = [
        float(np.mean(pred[y == d] == d)) for d in ORIENTED_DIRECTIONS if (y == d).any()
    ]
    return None if not recalls else float(np.mean(recalls))
