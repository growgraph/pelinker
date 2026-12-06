"""``skip_umap``: HDBSCAN clusters the PCA output directly, in fit and in predict."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.neural_network import MLPClassifier

from pelinker.clustering.transform import EmbeddingTransformer
from pelinker.core.config import (
    SKIPPED_UMAP_DIM,
    EmbeddingModelMetadata,
    EmbeddingSourceSpec,
    LinkerFitConfig,
    ManifoldKind,
    ManifoldOovScreenerConfig,
    PredictMode,
    TransformConfig,
)
from pelinker.model import Linker
from pelinker.search.dim_selection.grids import refine_cells

_PCA = 4


def _skip_config(
    *, cluster_viz_components: int = 2, manifold_kind: ManifoldKind = "umap"
) -> TransformConfig:
    return TransformConfig(
        pca_components=_PCA,
        umap_components=SKIPPED_UMAP_DIM,
        cluster_viz_components=cluster_viz_components,
        manifold_kind=manifold_kind,
        skip_umap=True,
    )


def _mentions_parquet(tmp_path: Path, n_ent: int = 12) -> tuple[Path, dict[str, str]]:
    rng = np.random.default_rng(0)
    p = tmp_path / "mentions.parquet"
    rows = []
    for k in range(n_ent):
        for j in range(8):
            v = np.array([float(k), float(k) * 0.1, 1.0, 0.5, float(k % 3)])
            v = v + rng.normal(scale=0.01, size=5)
            rows.append(
                {
                    "pmid": f"pm{k * 8 + j}",
                    "entity": f"p{k}",
                    "mention": "m",
                    "embed": v.tolist(),
                }
            )
    pd.DataFrame(rows).to_parquet(p)
    return p, {f"e{k}": f"p{k}" for k in range(n_ent)}


def _fit(tmp_path: Path, predict_mode: PredictMode) -> Linker:
    parquet, labels_map = _mentions_parquet(tmp_path)
    linker = Linker(
        labels_map=labels_map,
        embedding_metadata=EmbeddingModelMetadata(
            sources=(EmbeddingSourceSpec(model_type="a", layers_spec="1"),)
        ),
    )
    linker.fit(
        parquet,
        transform_config=_skip_config(),
        min_cluster_size=2,
        fit_config=LinkerFitConfig(
            batch_size=500,
            predict_mode=predict_mode,
            entity_head_hidden_layers=(32, 16),
            projection_screener=ManifoldOovScreenerConfig(enabled=False),
        ),
    )
    return linker


def test_skip_umap_rejects_a_parametric_manifold() -> None:
    with pytest.raises(ValueError, match="skip_umap"):
        _skip_config(manifold_kind="parametric")


def test_skip_umap_bounds_cluster_viz_by_pca_components() -> None:
    _skip_config(cluster_viz_components=_PCA)
    with pytest.raises(ValueError, match="pca_components"):
        _skip_config(cluster_viz_components=_PCA + 1)


def test_umap_components_still_validated_without_skip_umap() -> None:
    with pytest.raises(ValueError, match="umap_components"):
        TransformConfig(umap_components=SKIPPED_UMAP_DIM)


def test_a_config_pickled_before_skip_umap_reads_as_not_skipped() -> None:
    cfg = TransformConfig()
    del cfg.__dict__["skip_umap"]

    assert cfg.skip_umap is False
    assert cfg.reported_umap_dim == cfg.umap_components


def test_transformer_clusters_on_the_pca_output() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 10)).astype(np.float32)
    tx = EmbeddingTransformer(_skip_config()).fit(X)

    clustering, viz, *_ = tx.transform(X)

    assert tx.umap is None
    assert tx.pca is not None
    pca = tx.pca.transform(tx._l2_normalize_rows(X))
    np.testing.assert_allclose(clustering, pca)
    assert viz.shape == (60, 2)


def test_legacy_skip_umap_predicts_with_hdbscan_in_pca_space(tmp_path: Path) -> None:
    linker = _fit(tmp_path, "legacy")

    assert linker.transformer is not None
    assert linker.transformer.umap is None
    assert linker.clusterer is not None
    assert linker.entity_head is None
    X = np.random.default_rng(2).normal(size=(5, 5)).astype(np.float32)
    decisions = linker.decide_rows(torch.from_numpy(X))
    assert len(decisions) == 5


def test_compact_skip_umap_trains_the_head_on_pca_coordinates(tmp_path: Path) -> None:
    linker = _fit(tmp_path, "compact")

    assert linker.transformer is not None
    assert linker.transformer.umap is None
    assert linker.clusterer is None
    assert linker.entity_head is not None
    estimator = linker.entity_head._estimator
    assert isinstance(estimator, MLPClassifier)
    assert estimator.coefs_[0].shape[0] == _PCA  # input width = PCA components

    model_path = tmp_path / "skip_umap_linker"
    _ = linker.take_fit_clustering_report()
    linker.dump(model_path)
    assert not Path(str(model_path) + ".parametric_umap").exists()
    loaded = Linker.load(model_path)
    assert loaded.transformer is not None
    assert loaded.transformer.umap is None
    X = np.random.default_rng(3).normal(size=(5, 5)).astype(np.float32)
    assert len(loaded.decide_rows(torch.from_numpy(X))) == 5


def test_the_fit_provenance_records_that_umap_was_skipped(tmp_path: Path) -> None:
    linker = _fit(tmp_path, "compact")

    assert linker.kb_out_catalog is not None
    provenance = linker.kb_out_catalog["provenance"]
    assert isinstance(provenance, dict)
    fit = provenance["fit"]
    assert fit["skip_umap"] is True
    assert fit["umap_dim"] == SKIPPED_UMAP_DIM
    assert fit["manifold_kind"] is None
    assert fit["pca_components"] == _PCA
    assert fit["predict_mode"] == "compact"


def test_refine_around_a_skip_umap_winner_only_moves_pca() -> None:
    cells = refine_cells(80, SKIPPED_UMAP_DIM, skip_umap=True)

    assert cells
    assert {u for _, u in cells} == {SKIPPED_UMAP_DIM}
    assert len({p for p, _ in cells}) > 1
