"""Persistence of merge and split proposals across bootstrap draws, per ``min_cluster_size``.

Reads the ``revision_grid_labels.parquet`` of several ``revision_curve.py`` runs, one per
bootstrap draw (``--sample-index``), clustered at the same grid of ``min_cluster_size``
(MCS) values. For every MCS it:

1. finds each draw's merges and splits with :func:`analyze_revision`, under one set of
   component floors;
2. matches every draw's clusters to the reference draw's by member overlap
   (:func:`pelinker.clustering.stability.reference_matchings`);
3. counts the draws each reference-draw proposal recurs in
   (:func:`pelinker.clustering.revision.persistent_proposals`). A proposal is persistent
   when it occurs in at least ``--min-draws`` draws, the reference included.

Outputs, under ``--report-dir``:

- ``persistence_proposals.csv`` — one row per MCS and reference-draw proposal: kind,
  relations or class key, reference clusters, draws it occurs in, ``persistent``;
- ``persistence_summary.json`` — per MCS: draws, cluster counts, identity stability, and
  proposal counts (all and persistent) by kind.

Numbers are measurement output: write them outside this repository.

Usage:

    uv run python run/analysis/revision_persistence.py \
        --labels <workdir>/draw0/revision_grid_labels.parquet \
        --labels <workdir>/draw1/revision_grid_labels.parquet \
        ... \
        --report-dir <workdir>/revision-persistence
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click
import pandas as pd

from pelinker.clustering.revision import (
    RevisionThresholds,
    analyze_revision,
    persistent_proposals,
    relations_and_directions,
)
from pelinker.clustering.stability import analyze_stability, reference_matchings
from pelinker.core.paths import ExpandedPath
from pelinker.kb.classes import RELATION_COLUMN, RELATION_DIRECTION_COLUMN

logger = logging.getLogger(__name__)

MCS_COLUMN = "min_cluster_size"
DRAW_COLUMN = "sample_idx"
KEY_COLUMNS = ("pmid", "itext", "a_abs", "b_abs")
REQUIRED_COLUMNS = (
    *KEY_COLUMNS,
    RELATION_COLUMN,
    RELATION_DIRECTION_COLUMN,
    MCS_COLUMN,
    "cluster",
    DRAW_COLUMN,
)


def load_draw_labels(paths: Sequence[str | Path]) -> pd.DataFrame:
    """Concatenate one grid-labels file per draw, refusing files that do not fit together.

    Each file must hold one draw (one ``sample_idx``), the class-view columns and one
    transform cell, and every file the same MCS grid.
    """
    frames: list[pd.DataFrame] = []
    grids: dict[int, tuple[int, ...]] = {}
    for path in paths:
        frame = pd.read_parquet(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(
                f"{path}: missing columns {missing}; pass revision_curve.py's "
                "revision_grid_labels.parquet, run with a class view"
            )
        draws = frame[DRAW_COLUMN].unique()
        if len(draws) != 1:
            raise ValueError(f"{path}: holds draws {sorted(draws)}, expected one")
        draw = int(draws[0])
        if draw in grids:
            raise ValueError(f"{path}: draw {draw} is given twice")
        grids[draw] = tuple(sorted(int(m) for m in frame[MCS_COLUMN].unique()))
        frames.append(frame)
    if len(frames) < 2:
        raise ValueError(f"persistence needs at least two draws, got {len(frames)}")
    if len(set(grids.values())) != 1:
        raise ValueError(f"draws were clustered at different MCS grids: {grids}")
    out = pd.concat(frames, ignore_index=True)
    for col in ("pca_components", "umap_dim"):
        if col in out.columns and out[col].nunique() > 1:
            raise ValueError(
                f"draws span several {col} values {sorted(out[col].unique())}"
            )
    return out


def _row_keys(frame: pd.DataFrame) -> pd.Series:
    keys = frame[KEY_COLUMNS[0]].astype(str)
    for col in KEY_COLUMNS[1:]:
        keys = keys + ":" + frame[col].astype(str)
    return keys


def persistence_at_size(
    frame: pd.DataFrame,
    *,
    thresholds: RevisionThresholds,
    reference_draw: int,
    jaccard_floor: float,
    min_draws: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Proposal rows and a summary for the labels of one MCS, all draws."""
    draw_ids = sorted(int(d) for d in frame[DRAW_COLUMN].unique())
    if reference_draw not in draw_ids:
        raise ValueError(f"reference draw {reference_draw} is not among {draw_ids}")
    reference_index = draw_ids.index(reference_draw)
    reports = []
    labels = []
    for draw in draw_ids:
        part = frame.loc[frame[DRAW_COLUMN] == draw]
        relations, directions = relations_and_directions(part)
        clusters = part["cluster"].astype(int).tolist()
        reports.append(
            analyze_revision(
                clusters, relations, directions=directions, thresholds=thresholds
            )
        )
        labels.append(dict(zip(_row_keys(part), clusters, strict=True)))
    proposals = persistent_proposals(
        reports,
        reference_matchings(labels, reference_index=reference_index),
        reference_index=reference_index,
        jaccard_floor=jaccard_floor,
        min_draws=min_draws,
    )
    # persistent_proposals reports draws by position; name them by sample index.
    rows = []
    for proposal in proposals:
        row = proposal.to_jsonable()
        row["draws"] = ";".join(str(draw_ids[i]) for i in proposal.draws)
        rows.append(row)
    stability = analyze_stability(
        labels, jaccard_floor=jaccard_floor, reference_index=reference_index
    ).to_jsonable()
    counts: dict[str, int] = {}
    for kind in ("merge", "split"):
        of_kind = [p for p in proposals if p.kind == kind]
        counts[f"n_{kind}"] = len(of_kind)
        counts[f"n_{kind}_persistent"] = sum(p.persistent for p in of_kind)
    summary = {
        "draws": draw_ids,
        "reference_draw": reference_draw,
        "n_clusters_per_draw": [r.n_clusters for r in reports],
        "n_noise_per_draw": [r.n_noise for r in reports],
        "stability": stability,
        **counts,
    }
    return rows, summary


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--labels",
    "label_paths",
    multiple=True,
    required=True,
    type=ExpandedPath(exists=True),
    help="revision_grid_labels.parquet of one draw; repeat for each draw.",
)
@click.option("--report-dir", required=True, type=ExpandedPath())
@click.option(
    "--reference-draw",
    default=0,
    show_default=True,
    type=int,
    help="sample_idx whose proposals are counted.",
)
@click.option(
    "--jaccard-floor",
    default=0.5,
    show_default=True,
    type=click.FloatRange(0.0, 1.0, min_open=True),
    help="Overlap at or above which two clusters count as the same cluster.",
)
@click.option(
    "--min-draws",
    default=4,
    show_default=True,
    type=click.IntRange(min=1),
    help="Draws, the reference included, a persistent proposal occurs in.",
)
@click.option("--min-within", default=0.10, show_default=True, type=float)
@click.option("--min-capture", default=0.10, show_default=True, type=float)
@click.option("--min-mentions", default=5, show_default=True, type=int)
def main(
    label_paths: tuple[str, ...],
    report_dir: str,
    reference_draw: int,
    jaccard_floor: float,
    min_draws: int,
    min_within: float,
    min_capture: float,
    min_mentions: int,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        thresholds = RevisionThresholds(
            min_within=min_within, min_capture=min_capture, min_mentions=min_mentions
        )
        frame = load_draw_labels(label_paths)
        rows: list[dict[str, Any]] = []
        summary: dict[str, Any] = {
            "labels": [str(p) for p in label_paths],
            "jaccard_floor": jaccard_floor,
            "min_draws": min_draws,
            "thresholds": {
                "min_within": min_within,
                "min_capture": min_capture,
                "min_mentions": min_mentions,
            },
            "by_min_cluster_size": {},
        }
        for size in sorted(int(m) for m in frame[MCS_COLUMN].unique()):
            logger.info("min_cluster_size %d", size)
            size_rows, size_summary = persistence_at_size(
                frame.loc[frame[MCS_COLUMN] == size],
                thresholds=thresholds,
                reference_draw=reference_draw,
                jaccard_floor=jaccard_floor,
                min_draws=min_draws,
            )
            rows.extend({MCS_COLUMN: size, **r} for r in size_rows)
            summary["by_min_cluster_size"][str(size)] = size_summary
    except ValueError as err:
        raise click.ClickException(str(err)) from err

    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "persistence_proposals.csv", index=False)
    (out / "persistence_summary.json").write_text(json.dumps(summary, indent=1))
    logger.info("Wrote %d proposals to %s", len(rows), out)


if __name__ == "__main__":
    main()
