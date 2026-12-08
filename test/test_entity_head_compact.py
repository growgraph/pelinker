"""Compact entity head on standard UMAP (default) and on ParametricUMAP (opt-in)."""

from __future__ import annotations

from pathlib import Path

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
from pelinker.linker.entity_head import fit_linear_svc_entity_head, fit_mlp_entity_head
from pelinker.model import Linker
from pelinker.clustering import transform as transform_module
from pelinker.clustering.transform import (
    EmbeddingTransformer,
    ParametricUMAPUnavailableError,
    is_parametric_umap,
    parametric_umap_available,
)

requires_parametric = pytest.mark.skipif(
    not parametric_umap_available(),
    reason="TensorFlow not installed (the 'parametric' extra)",
)


def test_mlp_entity_head_recovers_blob_labels() -> None:
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(6, 4))
    y = rng.integers(0, 6, size=400)
    X = centers[y] + rng.normal(scale=0.15, size=(400, 4))
    head = fit_mlp_entity_head(
        X, y, np.ones(400), hidden_layer_sizes=(64, 32), random_state=0
    )
    pred, scores = head.predict(X)
    assert pred.shape == (400,)
    assert scores.shape == (400,)
    assert float(np.mean(pred == y)) >= 0.95
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_linear_svc_entity_head_underfit_control() -> None:
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(4, 3))
    y = rng.integers(0, 4, size=200)
    X = centers[y] + rng.normal(scale=0.1, size=(200, 3))
    head = fit_linear_svc_entity_head(
        X, y, np.ones(200), membership_hidden_layer_sizes=(16,), random_state=1
    )
    pred, scores = head.predict(X)
    assert pred.shape == (200,)
    assert float(np.mean(pred == y)) >= 0.9
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_entity_head_rejects_noise_only() -> None:
    X = np.zeros((10, 3), dtype=np.float64)
    y = np.full(10, -1, dtype=np.int64)
    with pytest.raises(ValueError, match="No non-noise"):
        fit_mlp_entity_head(X, y, np.zeros(10))


def _blobs_with_planted_noise(
    seed: int, per: int = 80, n_noise: int = 80
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Four tight blobs plus a scatter of noise rows in a region no blob reaches.

    Membership falls off with distance from each blob's centre, as HDBSCAN's does
    towards a cluster's edge; noise rows have membership 0.
    """
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0], [6.0, 6.0]])
    labels = np.repeat(np.arange(len(centers)), per)
    offsets = rng.normal(scale=0.6, size=(len(labels), 2))
    X_c = centers[labels] + offsets
    dist = np.linalg.norm(offsets, axis=1)
    member = np.clip(1.0 - dist / 2.0, 0.0, 1.0)
    X_n = rng.uniform(low=[15.0, -3.0], high=[21.0, 9.0], size=(n_noise, 2))
    X = np.vstack([X_c, X_n])
    y = np.concatenate([labels, np.full(n_noise, -1)])
    m = np.concatenate([member, np.zeros(n_noise)])
    return X, y, m


def test_mlp_head_abstains_on_planted_noise_and_agrees_elsewhere() -> None:
    X_tr, y_tr, m_tr = _blobs_with_planted_noise(seed=0)
    X_te, y_te, _ = _blobs_with_planted_noise(seed=1)
    head = fit_mlp_entity_head(
        X_tr, y_tr, m_tr, hidden_layer_sizes=(32, 16), random_state=0
    )

    pred, scores = head.predict(X_te)

    assert -1 in head.classes_
    noise = y_te == -1
    assert float(np.mean(pred[noise] == -1)) >= 0.9
    assert float(np.mean(pred[~noise] == y_te[~noise])) >= 0.95
    # An abstained row scores 0, as HDBSCAN scores noise.
    assert np.all(scores[pred == -1] == 0.0)


def test_linear_svc_head_also_abstains_on_planted_noise() -> None:
    X_tr, y_tr, m_tr = _blobs_with_planted_noise(seed=0)
    X_te, y_te, _ = _blobs_with_planted_noise(seed=1)
    head = fit_linear_svc_entity_head(
        X_tr, y_tr, m_tr, membership_hidden_layer_sizes=(16,), random_state=0
    )

    pred, _ = head.predict(X_te)

    assert float(np.mean(pred[y_te == -1] == -1)) >= 0.9


def test_head_score_tracks_teacher_membership() -> None:
    X_tr, y_tr, m_tr = _blobs_with_planted_noise(seed=0, per=200)
    X_te, y_te, m_te = _blobs_with_planted_noise(seed=1, per=200)
    head = fit_mlp_entity_head(
        X_tr, y_tr, m_tr, hidden_layer_sizes=(32, 16), random_state=0
    )

    _, scores = head.predict(X_te)

    clustered = y_te != -1
    assert np.corrcoef(scores[clustered], m_te[clustered])[0, 1] >= 0.8
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_head_refuses_membership_that_contradicts_the_labels() -> None:
    X, y, m = _blobs_with_planted_noise(seed=0, per=10, n_noise=5)
    bad_noise = m.copy()
    bad_noise[y == -1] = 0.5
    with pytest.raises(ValueError, match="0 on noise"):
        fit_mlp_entity_head(X, y, bad_noise)
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        fit_mlp_entity_head(X, y, m + 2.0)
    with pytest.raises(ValueError, match="membership length"):
        fit_mlp_entity_head(X, y, m[:-1])


def _compact_fit_parquets(
    tmp_path: Path, n_ent: int = 24
) -> tuple[Path, dict[str, str]]:
    p = tmp_path / "mentions.parquet"
    rows = []
    for k in range(n_ent):
        for pmid in ("1", "2", "3", "4"):
            rows.append(
                {
                    "pmid": pmid,
                    "entity": f"p{k}",
                    "mention": "m",
                    "embed": [float(k), float(k) * 0.1, 1.0, 0.5],
                }
            )
    pd.DataFrame(rows).to_parquet(p)
    labels_map = {f"e{k}": f"p{k}" for k in range(n_ent)}
    return p, labels_map


@requires_parametric
def test_compact_fit_strips_clusterer_and_sets_mlp_head(tmp_path: Path) -> None:
    parquet, labels_map = _compact_fit_parquets(tmp_path)
    metadata = EmbeddingModelMetadata(
        sources=(EmbeddingSourceSpec(model_type="a", layers_spec="1"),)
    )
    linker = Linker(labels_map=labels_map, embedding_metadata=metadata)
    linker.fit(
        parquet,
        transform_config=TransformConfig(
            pca_components=4,
            umap_components=2,
            cluster_viz_components=2,
            manifold_kind="parametric",
            parametric_umap_n_training_epochs=1,
            umap_seed=13,
        ),
        min_cluster_size=2,
        fit_config=LinkerFitConfig(
            batch_size=500,
            predict_mode="compact",
            entity_head_hidden_layers=(32, 16),
            projection_screener=ManifoldOovScreenerConfig(enabled=False),
        ),
    )
    assert linker.predict_mode == "compact"
    assert linker.clusterer is None
    assert linker.entity_head is not None
    assert linker.entity_head.kind == "mlp"
    assert linker.transformer is not None
    assert is_parametric_umap(linker.transformer.umap)
    assert len(linker.vocabulary) > 0


@requires_parametric
def test_compact_dump_load_roundtrip(tmp_path: Path) -> None:
    parquet, labels_map = _compact_fit_parquets(tmp_path, n_ent=20)
    metadata = EmbeddingModelMetadata(
        sources=(EmbeddingSourceSpec(model_type="a", layers_spec="1"),)
    )
    linker = Linker(labels_map=labels_map, embedding_metadata=metadata)
    linker.fit(
        parquet,
        transform_config=TransformConfig(
            pca_components=4,
            umap_components=2,
            cluster_viz_components=2,
            manifold_kind="parametric",
            parametric_umap_n_training_epochs=1,
            umap_seed=7,
        ),
        min_cluster_size=2,
        fit_config=LinkerFitConfig(
            batch_size=500,
            predict_mode="compact",
            entity_head_hidden_layers=(32, 16),
            projection_screener=ManifoldOovScreenerConfig(enabled=False),
        ),
    )
    _ = linker.take_fit_clustering_report()
    model_path = tmp_path / "compact_linker"
    linker.dump(model_path)
    gz = Path(str(model_path) + ".gz")
    assert gz.is_file()
    sidecar = Path(str(model_path) + ".parametric_umap")
    assert sidecar.is_dir()

    loaded = Linker.load(model_path)
    assert loaded.entity_head is not None
    assert loaded.clusterer is None
    assert loaded.transformer is not None
    assert is_parametric_umap(loaded.transformer.umap)
    assert loaded.transformer.umap is not None

    # Sidecar + joblib must stay far below legacy UMAP+HDBSCAN (~tens of MB).
    gz_bytes = gz.stat().st_size
    sidecar_bytes = sum(p.stat().st_size for p in sidecar.rglob("*") if p.is_file())
    total = gz_bytes + sidecar_bytes
    assert total < 5_000_000, f"compact artifact too large: {total} bytes"

    # Transform + head must work after reload (encoder was restored from sidecar).
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 4)).astype(np.float64)
    assert loaded.transformer.umap is not None
    coords = loaded.transformer.umap.transform(X)
    pred, scores = loaded.entity_head.predict(coords)
    assert pred.shape == (8,)
    assert scores.shape == (8,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def _fit_compact_default(tmp_path: Path, n_ent: int = 20) -> Linker:
    parquet, labels_map = _compact_fit_parquets(tmp_path, n_ent=n_ent)
    linker = Linker(
        labels_map=labels_map,
        embedding_metadata=EmbeddingModelMetadata(
            sources=(EmbeddingSourceSpec(model_type="a", layers_spec="1"),)
        ),
    )
    linker.fit(
        parquet,
        transform_config=TransformConfig(
            pca_components=4,
            umap_components=2,
            cluster_viz_components=2,
            umap_seed=13,
        ),
        min_cluster_size=2,
        fit_config=LinkerFitConfig(
            batch_size=500,
            entity_head_hidden_layers=(32, 16),
            projection_screener=ManifoldOovScreenerConfig(enabled=False),
        ),
    )
    return linker


def test_compact_default_uses_standard_umap_and_the_mlp_head(tmp_path: Path) -> None:
    linker = _fit_compact_default(tmp_path)

    assert linker.predict_mode == "compact"
    assert linker.transform_config is not None
    assert linker.transform_config.manifold_kind == "umap"
    assert linker.transformer is not None
    assert linker.transformer.umap is not None
    assert not is_parametric_umap(linker.transformer.umap)
    assert linker.entity_head is not None
    assert linker.clusterer is None


def test_compact_default_round_trips_without_a_sidecar(tmp_path: Path) -> None:
    linker = _fit_compact_default(tmp_path)
    _ = linker.take_fit_clustering_report()
    model_path = tmp_path / "compact_umap_linker"
    linker.dump(model_path)

    # Standard UMAP pickles inside the joblib artifact; no Keras sidecar is written.
    assert Path(str(model_path) + ".gz").is_file()
    assert not Path(str(model_path) + ".parametric_umap").exists()

    loaded = Linker.load(model_path)
    assert loaded.transformer is not None
    assert loaded.transformer.umap is not None
    assert not is_parametric_umap(loaded.transformer.umap)
    assert loaded.entity_head is not None

    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 4)).astype(np.float32)
    decisions = loaded.decide_rows(torch.from_numpy(X))
    assert len(decisions) == 6
    original = linker.decide_rows(torch.from_numpy(X))
    assert [d.cluster_id for d in decisions] == [d.cluster_id for d in original]


def test_mlp_entity_head_recovers_non_linear_xor_like_regions() -> None:
    """HDBSCAN-like non-convex regions: LinearSVC underfits; MLP recovers."""
    rng = np.random.default_rng(42)
    n = 600
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    # Four quadrant blobs with XOR-style label pairing (non-linearly separable).
    y = np.zeros(n, dtype=np.int64)
    y[(X[:, 0] >= 0) & (X[:, 1] >= 0)] = 0
    y[(X[:, 0] < 0) & (X[:, 1] < 0)] = 0
    y[(X[:, 0] >= 0) & (X[:, 1] < 0)] = 1
    y[(X[:, 0] < 0) & (X[:, 1] >= 0)] = 1
    X = X + rng.normal(scale=0.05, size=X.shape)

    mlp = fit_mlp_entity_head(
        X, y, np.ones(n), hidden_layer_sizes=(64, 32, 32), random_state=42
    )
    lin = fit_linear_svc_entity_head(
        X, y, np.ones(n), membership_hidden_layer_sizes=(8,), random_state=42
    )
    mlp_acc = float(np.mean(mlp.predict(X)[0] == y))
    lin_acc = float(np.mean(lin.predict(X)[0] == y))
    assert mlp_acc >= 0.90
    assert mlp_acc > lin_acc + 0.15


def _parametric_config() -> TransformConfig:
    return TransformConfig(
        pca_components=4,
        umap_components=2,
        cluster_viz_components=2,
        manifold_kind="parametric",
        parametric_umap_n_training_epochs=1,
        umap_seed=13,
    )


@pytest.fixture()
def without_tensorflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transform_module, "parametric_umap_available", lambda: False)


def test_parametric_fit_without_tensorflow_fails_before_reading_input(
    tmp_path: Path, without_tensorflow: None
) -> None:
    linker = Linker(labels_map={"e0": "p0"})
    with pytest.raises(ParametricUMAPUnavailableError, match=r"pelinker\[parametric\]"):
        linker.fit(
            tmp_path / "never-read.parquet",
            transform_config=_parametric_config(),
            min_cluster_size=2,
            fit_config=LinkerFitConfig(predict_mode="compact"),
        )


def test_parametric_transformer_without_tensorflow_fails_before_pca(
    without_tensorflow: None,
) -> None:
    transformer = EmbeddingTransformer(_parametric_config())
    with pytest.raises(ParametricUMAPUnavailableError, match="parametric"):
        transformer.fit(np.zeros((10, 4)))
    assert transformer.pca is None


def test_loading_a_parametric_sidecar_without_tensorflow_names_the_extra(
    tmp_path: Path, without_tensorflow: None
) -> None:
    linker = Linker(transformer=EmbeddingTransformer(_parametric_config()))
    model_path = tmp_path / "parametric_linker"
    linker.dump(model_path)
    Path(str(model_path) + ".parametric_umap").mkdir()

    with pytest.raises(ParametricUMAPUnavailableError, match=r"pelinker\[parametric\]"):
        Linker.load(model_path)
