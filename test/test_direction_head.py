"""The per-mention direction head: its rules, its held-out report and its persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from pelinker.core.config import (
    EmbeddingModelMetadata,
    EmbeddingSourceSpec,
    LinkerFitConfig,
    ManifoldOovScreenerConfig,
    TransformConfig,
)
from pelinker.core.onto import NEGATIVE_LABEL, MentionCandidate
from pelinker.linker.direction_head import (
    ConstantDirection,
    cluster_majority_directions,
    evaluate_direction_fidelity,
    fit_direction_head,
)
from pelinker.model import Linker
from pelinker.reports.io import clustering_report_to_jsonable_dict

_FIDELITY_KEYS = {
    "n_oriented",
    "head_accuracy",
    "head_balanced_accuracy",
    "cluster_accuracy",
    "cluster_balanced_accuracy",
    "n_clusters_with_model",
    "n_clusters_constant",
}


def _two_voice_clusters(
    n: int, *, inverse_share: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two clusters; inside each, inverse rows sit at a fixed offset from forward rows."""
    rng = np.random.default_rng(seed)
    clusters = np.repeat([0, 1], n)
    directions = np.where(
        rng.random(2 * n) < inverse_share, "inverse", "forward"
    ).astype(object)
    X = rng.normal(scale=1.0, size=(2 * n, 5))
    X[:, 0] += 10.0 * clusters
    X[:, 3] += np.where(directions == "inverse", 3.0, 0.0)
    relations = np.where(clusters == 0, "R.a", "R.b")
    return clusters, X, relations, directions


def test_the_head_recovers_each_mentions_direction_where_one_per_cluster_cannot() -> (
    None
):
    clusters, X, relations, directions = _two_voice_clusters(
        200, inverse_share=0.35, seed=0
    )
    head = fit_direction_head(
        clusters, X, relations, directions, min_class_size=10, random_state=0
    )
    assert head.n_clusters_with_model == 2

    hc, hX, _, hd = _two_voice_clusters(200, inverse_share=0.35, seed=1)
    metrics = evaluate_direction_fidelity(
        head=head,
        cluster_ids=hc,
        X_pca=hX,
        directions=hd,
        cluster_direction=cluster_majority_directions(clusters, directions),
    )

    assert metrics.n_oriented == 400
    assert metrics.head_accuracy is not None and metrics.head_accuracy > 0.9
    assert metrics.head_balanced_accuracy is not None
    assert metrics.head_balanced_accuracy > 0.9
    # One direction per cluster gets exactly the forward rows right.
    assert metrics.cluster_accuracy == pytest.approx(np.mean(hd == "forward"))
    assert metrics.cluster_balanced_accuracy == pytest.approx(0.5)


def _nearly_pure_cluster(
    n_forward: int, n_inverse: int, *, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One cluster, almost all forward, whose two voices overlap."""
    rng = np.random.default_rng(seed)
    directions = np.array(
        ["forward"] * n_forward + ["inverse"] * n_inverse, dtype=object
    )
    X = rng.normal(scale=1.0, size=(len(directions), 5))
    X[:, 3] += np.where(directions == "inverse", 1.0, 0.0)
    return (
        np.zeros(len(directions), dtype=np.int64),
        X,
        np.full(len(directions), "R.a"),
        directions,
    )


def test_a_nearly_pure_cluster_is_not_less_accurate_than_its_majority() -> None:
    clusters, X, relations, directions = _nearly_pure_cluster(1000, 25, seed=3)
    head = fit_direction_head(
        clusters, X, relations, directions, min_class_size=20, random_state=0
    )
    assert head.n_clusters_with_model == 1

    hc, hX, _, hd = _nearly_pure_cluster(1000, 25, seed=4)
    predicted, _ = head.predict(hc, hX)
    accuracy = float(np.mean(np.asarray(predicted, dtype=object) == hd))
    assert accuracy >= float(np.mean(hd == "forward"))


def test_scores_are_the_probability_of_the_emitted_direction() -> None:
    clusters, X, relations, directions = _two_voice_clusters(
        200, inverse_share=0.5, seed=2
    )
    head = fit_direction_head(
        clusters, X, relations, directions, min_class_size=10, random_state=0
    )
    _, scores = head.predict(clusters, X)
    assert np.all((scores >= 0.5) & (scores <= 1.0))


def test_a_minority_below_the_floor_gives_a_constant_head_scored_by_its_share() -> None:
    clusters = np.zeros(10, dtype=np.int64)
    directions = np.array(["forward"] * 8 + ["inverse"] * 2)
    X = np.random.default_rng(0).normal(size=(10, 3))
    head = fit_direction_head(
        clusters, X, np.full(10, "R"), directions, min_class_size=3, random_state=0
    )

    assert head.models == {}
    assert head.constants == {0: ConstantDirection("forward", 0.8)}
    predicted, scores = head.predict(np.zeros(3, dtype=np.int64), X[:3])
    assert predicted == ["forward"] * 3
    np.testing.assert_allclose(scores, 0.8)


def test_a_cluster_of_a_symmetric_relation_emits_symmetric_with_score_one() -> None:
    # Cluster 0's dominant relation is symmetric, though it also holds oriented rows of
    # another relation; cluster 1 holds only symmetric mentions.
    clusters = np.array([0] * 6 + [1] * 3)
    relations = np.array(["S"] * 4 + ["R"] * 2 + ["S"] * 3)
    directions = np.array(
        ["symmetric"] * 4 + ["forward", "inverse"] + ["symmetric"] * 3
    )
    X = np.random.default_rng(0).normal(size=(9, 2))
    head = fit_direction_head(
        clusters, X, relations, directions, min_class_size=1, random_state=0
    )

    predicted, scores = head.predict(np.array([0, 1]), X[:2])
    assert predicted == ["symmetric", "symmetric"]
    np.testing.assert_allclose(scores, 1.0)


def test_noise_and_unseen_clusters_get_no_direction() -> None:
    clusters = np.array([-1, -1, 0, 0])
    directions = np.array(["inverse", "inverse", "forward", "forward"])
    X = np.zeros((4, 2))
    head = fit_direction_head(
        clusters, X, np.full(4, "R"), directions, min_class_size=1, random_state=0
    )

    assert set(head.constants) == {0}  # noise rows are not trained on
    predicted, scores = head.predict(np.array([-1, 7, 0]), np.zeros((3, 2)))
    assert predicted == [None, None, "forward"]
    np.testing.assert_allclose(scores, [0.0, 0.0, 1.0])


def test_an_unknown_direction_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown directions"):
        fit_direction_head(
            np.zeros(2, dtype=np.int64),
            np.zeros((2, 2)),
            np.full(2, "R"),
            np.array(["forward", "sideways"]),
            min_class_size=1,
            random_state=0,
        )


# --- through Linker.fit --------------------------------------------------------------


def _pairs_kb(tmp_path: Path) -> Path:
    path = tmp_path / "kb.pairs.csv"
    pd.DataFrame(
        {
            "entity_id": ["PEL.1", "PEL.2", "RO.3"],
            "label": ["inhibits", "activates", "interacts with"],
            "is_canonical": [True, True, True],
            "canonical_entity_id": ["PEL.1", "PEL.2", "RO.3"],
            "is_symmetric": [False, False, True],
        }
    ).to_csv(path, index=False)
    return path


def _mentions(dim: int = 12, n: int = 60, n_neg: int = 40) -> pd.DataFrame:
    """Three relation blobs; the voices of ``inhibits`` share a blob, offset on one axis."""
    rng = np.random.default_rng(5)
    rows: list[dict[str, object]] = []
    for label, axis in (("inhibits", 0), ("activates", 1), ("interacts with", 2)):
        for i in range(n):
            direction = (
                "symmetric"
                if label == "interacts with"
                else ("inverse" if label == "inhibits" and i % 3 == 0 else "forward")
            )
            v = rng.normal(0.0, 0.3, dim)
            v[axis] += 6.0
            if direction == "inverse":
                v[5] += 1.0
            rows.append(
                {
                    "pmid": f"{label}-{i}",
                    "entity": label,
                    "mention": f"{label}-{i}",
                    "direction": direction,
                    "embed": v.astype(np.float32),
                }
            )
    for j in range(n_neg):
        rows.append(
            {
                "pmid": f"neg-{j}",
                "entity": NEGATIVE_LABEL,
                "mention": f"n{j}",
                "direction": None,
                "embed": (rng.normal(0, 1.0, dim) - 4.0).astype(np.float32),
            }
        )
    return pd.DataFrame(rows)


def _fit(tmp_path: Path, **fit_kwargs: Any) -> tuple[Linker, pd.DataFrame]:
    frame = _mentions()
    parquet = tmp_path / "emb.parquet"
    frame.to_parquet(parquet)
    tc = TransformConfig(
        pca_components=8,
        umap_components=3,
        cluster_viz_components=3,
        pca_seed=13,
        umap_seed=13,
    )
    linker = Linker(
        labels_map={
            "PEL.1": "inhibits",
            "PEL.2": "activates",
            "RO.3": "interacts with",
        },
        embedding_metadata=EmbeddingModelMetadata(
            sources=(EmbeddingSourceSpec(model_type="t", layers_spec="1"),)
        ),
    )
    defaults: dict[str, Any] = dict(
        base_seed=13,
        screener_seed=13,
        projection_screener=ManifoldOovScreenerConfig(enabled=False),
        predict_mode="legacy",
        class_view="reldir",
        class_kb_path=str(_pairs_kb(tmp_path)),
        min_mentions_per_entity=5,
        entity_head_hidden_layers=(16,),
    )
    defaults.update(fit_kwargs)
    linker.fit(
        embeddings=parquet,
        transform_config=tc,
        min_cluster_size=5,
        fit_config=LinkerFitConfig(**defaults),
    )
    return linker, frame


@pytest.mark.parametrize("predict_mode", ["legacy", "compact"])
def test_the_fit_report_carries_direction_fidelity(
    tmp_path: Path, predict_mode: str
) -> None:
    linker, _ = _fit(tmp_path, predict_mode=predict_mode)

    assert linker.direction_head is not None
    report = linker.take_fit_clustering_report()
    assert report is not None
    payload = clustering_report_to_jsonable_dict(report)
    block = payload["direction_fidelity"]
    assert block is not None and set(block) == _FIDELITY_KEYS
    assert block["n_oriented"] > 0
    assert block["n_clusters_with_model"] >= 1  # the two voices share a cluster
    assert block["head_accuracy"] >= block["cluster_accuracy"]
    json.dumps(payload)


def test_without_a_holdout_the_head_ships_but_nothing_is_measured(
    tmp_path: Path,
) -> None:
    linker, _ = _fit(tmp_path, entity_head_holdout_fraction=0.0)

    assert linker.direction_head is not None
    assert linker.direction_fidelity is None
    report = linker.take_fit_clustering_report()
    assert report is not None
    assert clustering_report_to_jsonable_dict(report)["direction_fidelity"] is None


@pytest.mark.parametrize("predict_mode", ["legacy", "compact"])
def test_a_dumped_linker_predicts_the_same_directions_after_loading(
    tmp_path: Path, predict_mode: str
) -> None:
    linker, frame = _fit(tmp_path, predict_mode=predict_mode)
    kb_rows = frame.loc[frame["entity"] != NEGATIVE_LABEL]
    embeddings = torch.tensor(np.stack(kb_rows["embed"].to_numpy()))
    mentions = [
        MentionCandidate(mention="m", a=0, b=1, a_abs=0, b_abs=1, itext=i)
        for i in range(len(kb_rows))
    ]

    before, _ = linker._predict_with_clustering(embeddings, mentions, threshold=0.0)
    linker.dump(tmp_path / "linker")
    after, _ = Linker.load(tmp_path / "linker")._predict_with_clustering(
        embeddings, mentions, threshold=0.0
    )

    rows = pd.DataFrame(before)
    # NaN-aware: the disabled projection screener scores every row NaN.
    pd.testing.assert_frame_equal(rows, pd.DataFrame(after))
    assert len(rows) > 0
    assert set(rows["direction_predicted"]) <= {"forward", "inverse", "symmetric"}
    assert rows["direction_score"].between(0.0, 1.0).all()
