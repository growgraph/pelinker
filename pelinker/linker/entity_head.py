"""Entity-assignment heads distilled from HDBSCAN (compact predict path).

A head is two small models on the clustering coordinates:

- a classifier over the teacher's cluster ids, with HDBSCAN noise (``-1``) as a class of
  its own, so the head abstains where its teacher would;
- a regressor of the teacher's membership probability (``0`` for noise), whose clipped
  output is the per-row score, so ``thr_score`` reads the same as in legacy mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import LinearSVC

DEFAULT_ENTITY_HEAD_HIDDEN_LAYERS: tuple[int, ...] = (256, 128, 128)

NOISE_CLUSTER_ID = -1


@dataclass
class EntityHead:
    """Clustering coords → cluster id (``-1`` = noise) + membership score.

    Clustering coords are the manifold's output, or the PCA output under ``skip_umap``.
    """

    kind: str
    _estimator: MLPClassifier | LinearSVC
    _membership: MLPRegressor
    classes_: np.ndarray
    """Classes the classifier was trained on; holds ``-1`` when the teacher had noise."""

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict cluster ids and membership scores.

        Returns:
            ``(cluster_ids, scores)`` each shape ``(n_samples,)``. ``cluster_ids`` is
            ``-1`` where the head abstains. ``scores`` is the regressed teacher membership
            clipped to ``[0, 1]``, and ``0`` on abstained rows (as HDBSCAN gives noise).
        """
        if X.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X.shape}")
        xf = np.asarray(X, dtype=np.float64)
        labels = np.asarray(self._estimator.predict(xf), dtype=np.int64).ravel()
        scores = np.clip(
            np.asarray(self._membership.predict(xf), dtype=np.float64).ravel(),
            0.0,
            1.0,
        )
        scores[labels == NOISE_CLUSTER_ID] = 0.0
        return labels, scores


def fit_mlp_entity_head(
    X_umap: np.ndarray,
    cluster_labels: np.ndarray,
    membership: np.ndarray,
    *,
    hidden_layer_sizes: tuple[int, ...] = DEFAULT_ENTITY_HEAD_HIDDEN_LAYERS,
    random_state: int = 13,
) -> EntityHead:
    """Fit the MLP head on every teacher-labelled row, noise included.

    Args:
        X_umap: Clustering coordinates, shape ``(n, d)``.
        cluster_labels: Teacher cluster ids (``-1`` = noise).
        membership: Teacher membership probability per row, in ``[0, 1]`` and ``0`` on
            noise rows.
        hidden_layer_sizes: Hidden layers of both the classifier and the regressor.
        random_state: Seed for both networks.
    """
    X, y, m = _teacher_xym(X_umap, cluster_labels, membership)
    est = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        early_stopping=True,
        validation_fraction=0.1,
        max_iter=500,
        random_state=random_state,
    )
    est.fit(X, y)
    return EntityHead(
        kind="mlp",
        _estimator=est,
        _membership=_fit_membership_regressor(
            X, m, hidden_layer_sizes=hidden_layer_sizes, random_state=random_state
        ),
        classes_=np.asarray(est.classes_, dtype=np.int64),
    )


def fit_linear_svc_entity_head(
    X_umap: np.ndarray,
    cluster_labels: np.ndarray,
    membership: np.ndarray,
    *,
    membership_hidden_layer_sizes: tuple[int, ...] = DEFAULT_ENTITY_HEAD_HIDDEN_LAYERS,
    random_state: int = 13,
) -> EntityHead:
    """Fit a linear multi-class SVM head (underfitting control; not the shipped default).

    Only the classifier is linear; the membership regressor is the same MLP as in
    :func:`fit_mlp_entity_head`, so the control varies the decision alone.
    """
    X, y, m = _teacher_xym(X_umap, cluster_labels, membership)
    est = LinearSVC(max_iter=5000, random_state=random_state)
    est.fit(X, y)
    return EntityHead(
        kind="linear_svc",
        _estimator=est,
        _membership=_fit_membership_regressor(
            X,
            m,
            hidden_layer_sizes=membership_hidden_layer_sizes,
            random_state=random_state,
        ),
        classes_=np.asarray(est.classes_, dtype=np.int64),
    )


def _fit_membership_regressor(
    X: np.ndarray,
    membership: np.ndarray,
    *,
    hidden_layer_sizes: tuple[int, ...],
    random_state: int,
) -> MLPRegressor:
    reg = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        early_stopping=True,
        validation_fraction=0.1,
        max_iter=500,
        random_state=random_state,
    )
    reg.fit(X, membership)
    return reg


def _teacher_xym(
    X_umap: np.ndarray, cluster_labels: np.ndarray, membership: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if X_umap.ndim != 2:
        raise ValueError(f"X_umap must be 2D, got shape {X_umap.shape}")
    y = np.asarray(cluster_labels, dtype=np.int64).ravel()
    m = np.asarray(membership, dtype=np.float64).ravel()
    if len(y) != X_umap.shape[0]:
        raise ValueError(
            f"X_umap rows ({X_umap.shape[0]}) != cluster_labels length ({len(y)})"
        )
    if len(m) != len(y):
        raise ValueError(
            f"membership length ({len(m)}) != cluster_labels length ({len(y)})"
        )
    if not np.all(np.isfinite(m)) or np.any((m < 0.0) | (m > 1.0)):
        raise ValueError("membership must be finite and in [0, 1]")
    noise = y == NOISE_CLUSTER_ID
    if np.any(m[noise] != 0.0):
        raise ValueError(
            "membership must be 0 on noise rows (cluster -1), as HDBSCAN reports it"
        )
    if not np.any(~noise):
        raise ValueError("No non-noise cluster labels available to train entity head")
    if len(np.unique(y[~noise])) < 2:
        raise ValueError("Entity head requires at least two emergent clusters")
    return np.asarray(X_umap, dtype=np.float64), y, m
