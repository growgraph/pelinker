"""Revision curve: how the clustering revises the KB as ``min_cluster_size`` grows.

Fits the clustering embedding once (PCA → UMAP, or PCA alone under ``--skip-umap``) on
one selection draw, then runs HDBSCAN at every ``min_cluster_size`` (MCS) of the grid on
those fixed coordinates. For each MCS it counts, against the KB's relations
(:mod:`pelinker.clustering.revision`):

- merges — clusters holding two or more relations as components;
- splits — a ``(relation, direction)`` class spread over two or more clusters;
- direction mixing — a cluster holding both directions of one relation;
- polarity violations — merges of two relations declared opposite in
  ``--polarity-pairs`` (a CSV with ``label`` and ``opposite_label``). The KB carries no
  polarity, so without that file the count is reported as unavailable, not as zero.

The rows, sampling, transform and HDBSCAN settings are those of the selection CLIs, so a
run with the same options reproduces one of their draws. Unlike the selection's
``--persist-labels``, which keeps the chosen size only, the labels at **every** grid MCS
are written, keyed by ``(pmid, itext, a_abs, b_abs)``.

Outputs, under ``--report-dir``:

- ``revision_curve.csv`` — one row per MCS: cluster and noise counts, DBCV, ARI and the
  four event counts;
- ``revision_events.csv`` — one row per event per MCS, with the shares behind it;
- ``revision_grid_labels.parquet`` — mention key, label, relation, direction, MCS and
  cluster for every grid MCS;
- ``revision_curve.json`` — thresholds, transform settings, row counts and whether
  direction and polarity were available.

Numbers are measurement output: write them outside this repository.

Usage:

    uv run python run/analysis/revision_curve.py \
        --input-parquet <workdir>/res_pubmedbert_2.parquet \
        --class-kb-path data/derived/properties.synthesis.2.pairs.csv \
        --pca-components 22 --umap-dim 3 --umap-seed 13 \
        --report-dir <workdir>/eval-runs/revision-curve
"""

from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import asdict
from functools import partial

import click
import numpy as np
import pandas as pd

from pelinker.cli.options import grid_jobs_option
from pelinker.clustering.fit import (
    fit_transformer_on_manifold,
    hdbscan_labels_at_size,
)
from pelinker.clustering.grid import core_dist_jobs_for, map_cluster_sizes
from pelinker.clustering.revision import (
    PolarityPairs,
    RevisionThresholds,
    analyze_revision,
    load_polarity_pairs,
    relations_and_directions,
)
from pelinker.core.config import (
    ClusteringOptimizationConfig,
    TransformConfig,
)
from pelinker.core.paths import ExpandedPath
from pelinker.kb.classes import (
    ENTITY_CLASS_COLUMN,
    RELATION_COLUMN,
    RELATION_DIRECTION_COLUMN,
    KbClasses,
    check_class_view,
    file_sha256,
)
from pelinker.screener.evaluation import split_by_negative_label
from pelinker.search.dim_selection.grids import (
    MIN_UMAP_COMPONENTS,
    cluster_viz_components_for_umap,
)
from pelinker.search.sampling import draw_selection_sample
from pelinker.search.selection import load_selection_frame

logger = logging.getLogger(__name__)

MENTION_KEY_COLUMNS = ("pmid", "itext", "a_abs", "b_abs")
_CARRIED_COLUMNS = ("entity", "mention", RELATION_COLUMN, RELATION_DIRECTION_COLUMN)


def mcs_grid(
    explicit: tuple[int, ...],
    optimization: ClusteringOptimizationConfig,
) -> list[int]:
    """The explicit ``--mcs`` values, else the selection grid of ``optimization``."""
    if explicit:
        sizes = sorted({int(v) for v in explicit})
    else:
        sizes = [
            int(v)
            for v in np.arange(
                optimization.resolved_min_scale(),
                optimization.max_scale,
                optimization.clustering_grid_step,
            )
        ]
    if not sizes or sizes[0] < 2:
        raise click.ClickException(
            f"min_cluster_size grid must be non-empty and >= 2, got {sizes}"
        )
    return sizes


def label_frame(manifold: pd.DataFrame) -> pd.DataFrame:
    """Per-mention identity columns carried into the grid-labels parquet."""
    keys = [c for c in MENTION_KEY_COLUMNS if c in manifold.columns]
    if not keys:
        raise click.ClickException(
            f"input needs at least one of {list(MENTION_KEY_COLUMNS)} to identify "
            "mentions in the grid labels"
        )
    carried = [c for c in _CARRIED_COLUMNS if c in manifold.columns]
    return manifold[keys + carried].reset_index(drop=True)


def resolve_polarity(
    path: pathlib.Path | None, class_kb_path: pathlib.Path | None
) -> PolarityPairs | None:
    """Opposite-polarity pairs folded onto canonical relations, or ``None`` if not given."""
    if path is None:
        return None
    classes = KbClasses.from_csv(class_kb_path) if class_kb_path is not None else None
    return load_polarity_pairs(path, classes=classes)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--input-parquet",
    required=True,
    type=ExpandedPath(exists=True, path_type=pathlib.Path),
    help="Mention-level embedding parquet (one model/layer).",
)
@click.option("--report-dir", required=True, type=ExpandedPath(path_type=pathlib.Path))
@click.option(
    "--class-view",
    default="reldir",
    show_default=True,
    help="Classes ARI scores against (raw | rel | reldir); rel/reldir need --class-kb-path.",
)
@click.option(
    "--class-kb-path",
    type=ExpandedPath(exists=True, path_type=pathlib.Path),
    default=None,
    help=(
        "Pairs KB the mentions were embedded with. Folds converse labels onto their "
        "canonical relation; without it each matched label is its own relation."
    ),
)
@click.option(
    "--polarity-pairs",
    type=ExpandedPath(exists=True, path_type=pathlib.Path),
    default=None,
    help="CSV of opposite-polarity relations (label, opposite_label). Omit: unavailable.",
)
@click.option(
    "--mcs",
    "mcs_values",
    multiple=True,
    type=click.INT,
    help="An explicit min_cluster_size (repeatable). Omit for the selection grid.",
)
@click.option("--min-class-size", default=20, show_default=True, type=click.INT)
@click.option("--min-scale", default=None, type=click.INT)
@click.option(
    "--max-scale",
    default=60,
    show_default=True,
    type=click.INT,
    help="Exclusive upper bound of the grid.",
)
@click.option("--clustering-grid-step", default=5, show_default=True, type=click.INT)
@click.option("--pca-components", default=50, show_default=True, type=click.INT)
@click.option("--umap-dim", default=4, show_default=True, type=click.INT)
@click.option(
    "--skip-umap/--no-skip-umap",
    default=False,
    show_default=True,
    help="Cluster the PCA output directly.",
)
@click.option("--umap-n-neighbors", default=None, type=click.INT)
@click.option("--pca-seed", default=13, show_default=True, type=click.INT)
@click.option(
    "--umap-seed",
    default=None,
    type=click.INT,
    help="UMAP random seed; omit for parallel UMAP. Set for reproducible labels.",
)
@click.option("--seed", default=13, show_default=True, type=click.INT)
@click.option("--sample-index", default=0, show_default=True, type=click.INT)
@click.option("--clustering-sample-rows", default=None, type=click.INT)
@click.option("--drop-rare-entities", is_flag=True, default=False)
@click.option(
    "--min-mentions-per-entity", default=20, show_default=True, type=click.INT
)
@click.option("--max-mentions-per-entity", default=None, type=click.INT)
@click.option(
    "--min-within",
    default=0.10,
    show_default=True,
    type=click.FloatRange(0.0, 1.0),
    help="Component floor: share of the cluster's mentions a relation holds.",
)
@click.option(
    "--min-capture",
    default=0.10,
    show_default=True,
    type=click.FloatRange(0.0, 1.0),
    help="Component floor: share of the relation's clustered mentions in the cluster.",
)
@click.option(
    "--min-mentions",
    default=5,
    show_default=True,
    type=click.IntRange(min=1),
    help="Component floor: mentions of the relation in the cluster.",
)
@grid_jobs_option
def main(
    input_parquet: pathlib.Path,
    report_dir: pathlib.Path,
    class_view: str,
    class_kb_path: pathlib.Path | None,
    polarity_pairs: pathlib.Path | None,
    mcs_values: tuple[int, ...],
    min_class_size: int,
    min_scale: int | None,
    max_scale: int,
    clustering_grid_step: int,
    pca_components: int,
    umap_dim: int,
    skip_umap: bool,
    umap_n_neighbors: int | None,
    pca_seed: int,
    umap_seed: int | None,
    seed: int,
    sample_index: int,
    clustering_sample_rows: int | None,
    drop_rare_entities: bool,
    min_mentions_per_entity: int,
    max_mentions_per_entity: int | None,
    min_within: float,
    min_capture: float,
    min_mentions: int,
    grid_n_jobs: int,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        view = check_class_view(class_view, class_kb_path)
        optimization = ClusteringOptimizationConfig(
            min_class_size=min_class_size,
            min_scale=min_scale,
            max_scale=max_scale,
            clustering_grid_step=clustering_grid_step,
            base_seed=seed,
            mention_cap_seed=seed,
            clustering_sample_rows=clustering_sample_rows,
            drop_rare_entities=drop_rare_entities,
            min_mentions_per_entity=min_mentions_per_entity,
            max_mentions_per_entity=max_mentions_per_entity,
            class_view=view,
            class_kb_path=None if class_kb_path is None else str(class_kb_path),
        )
        transform = TransformConfig(
            pca_components=pca_components,
            umap_components=MIN_UMAP_COMPONENTS if skip_umap else umap_dim,
            umap_n_neighbors=umap_n_neighbors,
            skip_umap=skip_umap,
            cluster_viz_components=cluster_viz_components_for_umap(
                pca_components if skip_umap else umap_dim
            ),
            pca_seed=pca_seed,
            umap_seed=umap_seed,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if class_kb_path is None:
        logger.warning(
            "no --class-kb-path: converse labels count as distinct relations, so a "
            "relation and its converse in one cluster reads as a merge"
        )
    sizes = mcs_grid(mcs_values, optimization)
    thresholds = RevisionThresholds(
        min_within=min_within, min_capture=min_capture, min_mentions=min_mentions
    )
    polarity = resolve_polarity(polarity_pairs, class_kb_path)

    base = load_selection_frame(file_path=input_parquet, config=optimization)
    if base is None:
        raise click.ClickException(f"no usable mention rows in {input_parquet}")
    sample = draw_selection_sample(base, optimization, sample_index=sample_index)
    _, manifold = split_by_negative_label(
        sample, optimization.ambient_screener.negative_label
    )
    manifold = manifold.reset_index(drop=True)
    if len(manifold) <= max(sizes):
        raise click.ClickException(
            f"{len(manifold)} KB rows cannot hold a cluster of size {max(sizes)}"
        )
    logger.info("Fitting the clustering embedding on %d rows", len(manifold))
    coords = fit_transformer_on_manifold(manifold, transform).umap_clustering

    relations, directions = relations_and_directions(manifold)
    identity = label_frame(manifold)
    curve_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    label_parts: list[pd.DataFrame] = []
    # Workers get the label columns only: the manifold frame carries the embeddings.
    reference = manifold[
        [c for c in ("entity", ENTITY_CLASS_COLUMN) if c in manifold.columns]
    ]
    fits = map_cluster_sizes(
        partial(
            hdbscan_labels_at_size, coords, reference, core_dist_jobs_for(grid_n_jobs)
        ),
        sizes,
        grid_n_jobs,
    )
    for size, (cluster_labels, dbcv, ari) in zip(sizes, fits, strict=True):
        report = analyze_revision(
            cluster_labels.tolist(),
            relations,
            directions=directions,
            thresholds=thresholds,
            polarity_pairs=polarity,
        )
        counts = report.counts()
        logger.info("MCS %d: %s", size, counts)
        curve_rows.append(
            {
                "min_cluster_size": size,
                **counts,
                "dbcv": dbcv,
                "ari": ari,
            }
        )
        event_rows.extend({"min_cluster_size": size, **e} for e in report.events())
        label_parts.append(
            identity.assign(min_cluster_size=size, cluster=cluster_labels.astype(int))
        )

    reported_dim = 0 if skip_umap else umap_dim
    grid_labels = pd.concat(label_parts, ignore_index=True).assign(
        sample_idx=sample_index, pca_components=pca_components, umap_dim=reported_dim
    )

    report_dir.mkdir(parents=True, exist_ok=True)
    curve = pd.DataFrame(curve_rows)
    for column in ("n_direction_mixing", "n_polarity_violations"):
        curve[column] = curve[column].astype("Int64")
    curve.to_csv(report_dir / "revision_curve.csv", index=False)
    pd.DataFrame(
        event_rows,
        columns=["min_cluster_size", "kind", "cluster_ids", "keys", "shares"],
    ).to_csv(report_dir / "revision_events.csv", index=False)
    grid_labels.to_parquet(report_dir / "revision_grid_labels.parquet", index=False)
    summary = {
        "input_parquet": str(input_parquet),
        "class_view": view,
        "class_kb_path": None if class_kb_path is None else str(class_kb_path),
        "class_kb_sha256": None
        if class_kb_path is None
        else file_sha256(class_kb_path),
        "polarity_pairs": None if polarity_pairs is None else str(polarity_pairs),
        "polarity_available": polarity is not None,
        "direction_available": directions is not None,
        "thresholds": asdict(thresholds),
        "min_cluster_size_grid": sizes,
        "sample_index": sample_index,
        "n_rows": int(len(manifold)),
        "transform": {
            "pca_components": pca_components,
            "umap_dim": reported_dim,
            "skip_umap": skip_umap,
            "umap_n_neighbors": umap_n_neighbors,
            "pca_seed": pca_seed,
            "umap_seed": umap_seed,
        },
    }
    (report_dir / "revision_curve.json").write_text(json.dumps(summary, indent=1))
    logger.info("Wrote revision curve artifacts to %s", report_dir)


if __name__ == "__main__":
    main()
