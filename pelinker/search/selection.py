"""
Model-selection evaluation: load embeddings, draw stratified samples, evaluate screeners + clustering.

Production :meth:`~pelinker.model.Linker.fit` uses the same clustering subsample contract when
``LinkerFitConfig.clustering_sample_rows`` / ``base_seed`` / ``clustering_sample_index`` match the selection run.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import pandas as pd

from pelinker.data.frames import drop_entities_with_few_mentions
from pelinker.screener.evaluation import (
    evaluate_all_screeners_cv,
    split_by_negative_label,
)
from pelinker.search.grid_solver import pooled_min_cluster_size_from_metrics_dfs
from pelinker.clustering.fit import (
    ManifoldTransformerFitResult,
    fit_hdbscan_on_umap,
    fit_transformer_on_manifold,
)
from pelinker.clustering.grid import evaluate_cluster_size_grid
from pelinker.core.config import (
    ClusteringOptimizationConfig,
    ManifoldOovScreenerConfig,
    TransformConfig,
)
from pelinker.data.fusion import concat_mention_level_embedding_sources
from pelinker.data.frames import entity_negative_label_mask_01, mention_quality_frame
from pelinker.kb.classes import (
    ENTITY_CLASS_COLUMN,
    KbClasses,
    add_view_columns,
)
from pelinker.reports.schema import (
    AllScreenerCvResult,
    ClusteringHyperparameters,
    ModelSelectionReport,
    PerDatapointScores,
)
from pelinker.search.sampling import cap_mentions_per_entity, draw_selection_sample
from pelinker.clustering.transform import TransformArtifacts, score_transform_artifacts


def load_selection_frame(
    *,
    file_path: pathlib.Path | None = None,
    file_paths: Sequence[pathlib.Path] | None = None,
    dfr: pd.DataFrame | None = None,
    config: ClusteringOptimizationConfig,
    selected_labels: set[str] | None = None,
    embedding_read_status: Callable[[str], None] | None = None,
    show_embedding_read_progress: bool = False,
) -> pd.DataFrame | None:
    """
    Load and filter mention-level embeddings for model selection (no subsampling).

    Provide exactly one of ``file_path``, ``file_paths``, or ``dfr``.
    """
    sources = [file_path is not None, file_paths is not None, dfr is not None]
    if sum(bool(x) for x in sources) != 1:
        raise ValueError(
            "Provide exactly one of file_path=, file_paths=, or dfr= to load_selection_frame"
        )

    frame: pd.DataFrame | None
    if dfr is not None:
        frame = dfr.copy()
    else:
        if file_paths is not None:
            paths = list(file_paths)
        else:
            assert file_path is not None
            paths = [file_path]
        if len(paths) == 0:
            return None
        frame = concat_mention_level_embedding_sources(
            paths,
            batch_size=config.batch_size,
            read_status=embedding_read_status,
            show_read_progress=show_embedding_read_progress,
        )
        if frame is None or len(frame) == 0:
            return None

    if selected_labels is not None:
        frame = frame.loc[frame["entity"].isin(selected_labels)].copy()
        if len(frame) == 0:
            return None

    neg_label = config.ambient_screener.negative_label
    if config.drop_rare_entities:
        frame = drop_entities_with_few_mentions(
            frame,
            config.min_mentions_per_entity,
            negative_label=neg_label,
        )
        if len(frame) == 0:
            return None

    if config.max_mentions_per_entity is not None:
        frame = cap_mentions_per_entity(
            frame,
            max_mentions=config.max_mentions_per_entity,
            negative_label=neg_label,
            max_mentions_negative=config.max_mentions_negative,
            random_state=config.mention_cap_seed,
        )
        if len(frame) == 0:
            return None
    return apply_class_view(frame, config)


def apply_class_view(
    frame: pd.DataFrame, config: ClusteringOptimizationConfig
) -> pd.DataFrame:
    """Add the configured class view's columns (:mod:`pelinker.kb.classes`) to ``frame``.

    ``raw`` leaves the frame untouched, so agreement metrics keep scoring against the
    matched label. Any other view needs ``config.class_kb_path``.
    """
    if config.class_view == "raw":
        return frame
    if config.class_kb_path is None:
        raise ValueError(
            f"class_view={config.class_view!r} needs class_kb_path (the pairs KB the "
            "mentions were embedded with); use class_view='raw' for matched labels."
        )
    classes = KbClasses.from_csv(config.class_kb_path)
    return add_view_columns(
        frame,
        classes,
        config.class_view,
        passthrough_labels=frozenset({config.ambient_screener.negative_label}),
    )


def _prepare_screener_cv_arrays(
    dfr: pd.DataFrame,
    tx_result: ManifoldTransformerFitResult,
    projection_cfg: ManifoldOovScreenerConfig,
    neg_label: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    TransformArtifacts,
]:
    X_embed_full = np.stack(dfr["embed"].values).astype(np.float64, copy=False)
    y_full = (dfr["entity"].astype(str).values == neg_label).astype(np.int64).ravel()
    entity_full = dfr["entity"].astype(str).values
    orig_idx_full = np.arange(len(dfr), dtype=np.int64)
    full_quality_artifacts = score_transform_artifacts(
        dfr,
        tx_result.transformer,
        include_umap=False,
    )
    X_manifold_full = np.column_stack(
        [
            np.asarray(full_quality_artifacts.pca_residuals, dtype=np.float64),
            np.asarray(full_quality_artifacts.pca_mahalanobis, dtype=np.float64),
            np.asarray(full_quality_artifacts.pca_spectral_entropy, dtype=np.float64),
        ]
    )
    X_m_cv = X_manifold_full if projection_cfg.enabled else None
    return (
        X_embed_full,
        y_full,
        entity_full,
        orig_idx_full,
        X_m_cv,
        full_quality_artifacts,
    )


def _build_selection_assignments(
    dfr_manifold: pd.DataFrame,
    labels: np.ndarray,
) -> pd.DataFrame:
    assignments = dfr_manifold[["entity"]].copy()
    # ``a_abs``/``b_abs``/``itext`` carry through so a row keeps an identity across
    # bootstrap draws — ``(pmid, itext, a_abs, b_abs)`` addresses one mention, while
    # ``(pmid, mention)`` repeats whenever a document mentions a predicate twice. Cluster
    # identity across draws cannot be measured without it (see
    # :mod:`pelinker.clustering.stability`).
    for optional_col in ["pmid", "mention", "itext", "a_abs", "b_abs"]:
        if optional_col in dfr_manifold.columns:
            assignments[optional_col] = dfr_manifold[optional_col]
    assignments["cluster"] = labels.astype(int, copy=False)
    return assignments


def evaluate_selection_sample(
    frame: pd.DataFrame,
    transform_config: TransformConfig,
    optimization_config: ClusteringOptimizationConfig | None = None,
    *,
    selected_labels: set[str] | None = None,
    all_metrics_dfs: list[pd.DataFrame] | None = None,
    aggregation_level: Literal["mention", "entity"] = "mention",
    entities_pre_filtered: bool = True,
) -> ModelSelectionReport | None:
    """
    Evaluate one selection draw: screener CV, transform, clustering grid, and HDBSCAN fit.

    ``n_clusters_emergent`` in the returned report is at the grid-optimal ``best_size``,
    not an arbitrary ``min_cluster_size``. Compare with ``Linker.fit`` at a fixed MCS via
    :func:`~pelinker.reports.schema.n_clusters_at_min_cluster_size` on ``metrics_df``.

    When ``all_metrics_dfs`` is provided, appends this sample's grid ``metrics_df``. Run
    :func:`~pelinker.search.grid_solver.pooled_min_cluster_size_from_metrics_dfs` after all bootstraps
    for a pooled ``min_cluster_size``.

    ``entities_pre_filtered=True`` skips min-mention-per-entity trimming (default when the
    frame came from :func:`load_selection_frame`).
    """
    config = optimization_config or ClusteringOptimizationConfig()
    dfr = frame

    if "embed" not in dfr.columns or "entity" not in dfr.columns:
        return None

    if selected_labels is not None:
        dfr = dfr.loc[dfr["entity"].isin(selected_labels)].copy()
        if len(dfr) == 0:
            return None

    screener_cfg = config.ambient_screener
    neg_label = screener_cfg.negative_label

    if aggregation_level == "mention" and not entities_pre_filtered:
        if config.drop_rare_entities:
            dfr = drop_entities_with_few_mentions(
                dfr,
                config.min_mentions_per_entity,
                negative_label=neg_label,
            )
            if len(dfr) == 0:
                return None

    neg_mask, dfr_manifold = split_by_negative_label(dfr, neg_label)
    if len(dfr_manifold) == 0:
        return None

    number_properties = int(
        dfr_manifold["entity"].nunique()
    )  # for report metadata only

    tx_result = fit_transformer_on_manifold(dfr_manifold, transform_config)
    artifacts = score_transform_artifacts(
        dfr_manifold,
        tx_result.transformer,
        include_umap=True,
    )

    projection_cfg = config.projection_screener
    (
        X_embed_full,
        y_full,
        entity_full,
        orig_idx_full,
        X_m_cv,
        full_quality_artifacts,
    ) = _prepare_screener_cv_arrays(dfr, tx_result, projection_cfg, neg_label)

    unified = evaluate_all_screeners_cv(
        X_embed=X_embed_full,
        X_manifold=X_m_cv,
        y=y_full,
        entity=entity_full,
        orig_idx=orig_idx_full,
        screener_cfg=screener_cfg,
        oov_cfg=projection_cfg,
    )
    all_screener_cv: AllScreenerCvResult | None = None
    screener_oos_dp: PerDatapointScores | None = None
    if unified is not None:
        all_screener_cv, screener_oos_dp = unified

    reference_columns = {"entity": dfr_manifold["entity"].values}
    if ENTITY_CLASS_COLUMN in dfr_manifold.columns:
        reference_columns[ENTITY_CLASS_COLUMN] = dfr_manifold[
            ENTITY_CLASS_COLUMN
        ].values
    umap_clustering_df = artifacts.umap_clustering_df().assign(**reference_columns)

    sizes = list(
        np.arange(
            config.resolved_min_scale(),
            config.max_scale,
            config.clustering_grid_step,
        )
    )
    metrics_df = evaluate_cluster_size_grid(
        umap_clustering_df,
        [c for c in umap_clustering_df.columns if c not in reference_columns],
        sizes,
        n_jobs=config.grid_n_jobs,
    )
    if len(metrics_df) == 0:
        return None

    if all_metrics_dfs is not None:
        all_metrics_dfs.append(metrics_df)

    best_size, best_score = pooled_min_cluster_size_from_metrics_dfs(
        [metrics_df], config
    )

    cl_result = fit_hdbscan_on_umap(
        artifacts.umap_clustering,
        dfr_manifold,
        best_size,
        prediction_data=False,
    )
    labels = cl_result.cluster_labels
    fit_metrics = cl_result.fit_metrics
    assignments = _build_selection_assignments(dfr_manifold, labels)

    y_neg = entity_negative_label_mask_01(dfr_manifold["entity"], neg_label)
    mention_quality = mention_quality_frame(
        dfr,
        neg_mask=neg_mask,
        cluster_kb=labels,
        pca_residuals=full_quality_artifacts.pca_residuals,
        pca_mahalanobis=full_quality_artifacts.pca_mahalanobis,
        pca_spectral_entropy=full_quality_artifacts.pca_spectral_entropy,
        negative_label=neg_label,
    )

    return ModelSelectionReport(
        hyperparameters=ClusteringHyperparameters(min_cluster_size=best_size),
        best_score=best_score,
        number_properties=number_properties,
        n_clusters_emergent=fit_metrics.n_clusters_emergent,
        metrics_df=metrics_df,
        assignments=assignments,
        pca_residuals=artifacts.pca_residuals,
        pca_mahalanobis=artifacts.pca_mahalanobis,
        pca_spectral_entropy=artifacts.pca_spectral_entropy,
        oov_label=y_neg,
        umap_clustering=artifacts.umap_clustering,
        cluster_viz=artifacts.cluster_viz,
        cluster_viz_method=transform_config.cluster_viz_method,
        pca_reduced=artifacts.pca_reduced,
        all_screener_cv=all_screener_cv,
        screener_oos_datapoints=screener_oos_dp,
        ari=fit_metrics.ari,
        mention_quality=mention_quality,
        # Rows HDBSCAN actually saw (negatives excluded), not the sample-rows cap.
        n_rows_realized=int(len(dfr_manifold)),
    )


def evaluate_selection_from_paths(
    transform_config: TransformConfig,
    optimization_config: ClusteringOptimizationConfig | None = None,
    *,
    file_path: pathlib.Path | None = None,
    file_paths: Sequence[pathlib.Path] | None = None,
    dfr: pd.DataFrame | None = None,
    selected_labels: set[str] | None = None,
    all_metrics_dfs: list[pd.DataFrame] | None = None,
    sample_index: int = 0,
    embedding_read_status: Callable[[str], None] | None = None,
    show_embedding_read_progress: bool = False,
) -> ModelSelectionReport | None:
    """
    Load, draw one stratified sample, and evaluate (convenience for single-shot callers).
    """
    config = optimization_config or ClusteringOptimizationConfig()
    base = load_selection_frame(
        file_path=file_path,
        file_paths=file_paths,
        dfr=dfr,
        config=config,
        selected_labels=selected_labels,
        embedding_read_status=embedding_read_status,
        show_embedding_read_progress=show_embedding_read_progress,
    )
    if base is None:
        return None
    sample_frame = draw_selection_sample(base, config, sample_index=sample_index)
    return evaluate_selection_sample(
        sample_frame,
        transform_config,
        optimization_config=config,
        all_metrics_dfs=all_metrics_dfs,
    )
