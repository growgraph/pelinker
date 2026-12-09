"""Revision controls for any fitted catalog: polarity violations and tier-1 merges.

Two checks that hold for every system that merges KB relations, read with the merge
definition of :mod:`pelinker.clustering.revision` (components above the mention,
within and capture floors, in the ``rel`` view):

- **polarity violations** (negative control): a merge of two relations listed as
  opposite in ``--polarity-pairs`` (``label``, ``opposite_label``; built by
  ``run/preprocessing/derive_polarity_pairs.py``). The file is required, and a missing
  file stops the run: without it the count would read as zero;
- **tier-1 merges** (positive control): each identity the KB implies but does not
  declare (``tier=kb_implied`` rows of ``--equivalences``,
  :func:`pelinker.eval.reference.load_equivalences`) is reported as ``merged`` (both
  relations components of one cluster), ``not_merged``, or ``folded`` (the class view
  already reads them as one relation).

Sources:

- ``--kb-out``: a ``linker_fit.kb_out.json``. Mention counts per cluster and relation are
  recovered from its entity membership (within-cluster fraction × cluster mention count);
  labels are folded onto their canonical relation, and the synthetic negative label is
  left out, so the floors read the same as on mention rows;
- ``--grid-labels`` (optional): a ``revision_grid_labels.parquet``, checked at every
  ``min_cluster_size`` it holds.

Outputs, under ``--report-dir``: ``revision_controls.json`` (counts per source) and
``revision_controls_events.csv`` (one row per violation and per identity per source).
Numbers are measurement output: write them outside this repository.

Usage:

    uv run python run/analysis/revision_controls.py \
        --kb-out <report>/linker_fit.kb_out.json \
        --grid-labels <workdir>/revision-curve/revision_grid_labels.parquet \
        --class-kb-path data/derived/properties.synthesis.2.pairs.csv \
        --report-dir <workdir>/revision-controls
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click
import pandas as pd

from pelinker.clustering.revision import (
    Merge,
    PolarityPairs,
    RevisionThresholds,
    analyze_revision,
    find_polarity_violations,
    load_polarity_pairs,
    merges_from_shares,
    shares_from_counts,
)
from pelinker.core.onto import NEGATIVE_LABEL
from pelinker.core.paths import ExpandedPath
from pelinker.eval.reference import TIER_KB_IMPLIED, load_equivalences
from pelinker.kb.classes import (
    RELATION_COLUMN,
    KbClasses,
    add_view_columns,
    file_sha256,
)
from pelinker.kb.kb_out import KB_OUT_SCHEMA

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_POLARITY_PAIRS = _REPO / "data" / "derived" / "polarity_pairs.csv"
DEFAULT_EQUIVALENCES = _REPO / "data" / "curated" / "equivalences.csv"
_COUNT_TOLERANCE = 1e-6

Identity = tuple[str, str]
"""A tier-1 identity as two KB labels."""


def catalog_counts(
    catalog: Mapping[str, Any], classes: KbClasses
) -> dict[tuple[int, str], int]:
    """Mentions per ``(cluster, canonical relation)`` recovered from a KB-out catalog.

    Raises:
        click.ClickException: Not a KB-out catalog, a label outside the class KB, or a
            fraction that is not a whole number of the cluster's mentions (the catalog's
            composition and counts disagree).
    """
    if catalog.get("schema") != KB_OUT_SCHEMA:
        raise click.ClickException(
            f"not a KB-out catalog: schema {catalog.get('schema')!r}, expected "
            f"{KB_OUT_SCHEMA!r}"
        )
    mention_count = {
        int(c["cluster_id"]): int(c["mention_count"]) for c in catalog["clusters"]
    }
    counts: dict[tuple[int, str], int] = {}
    for label, rows in catalog["entity_membership"].items():
        if label == NEGATIVE_LABEL:
            continue
        relation = classes.canonical_label.get(str(label))
        if relation is None:
            raise click.ClickException(
                f"catalog label {label!r} is not in the class KB; pass the KB the "
                "linker was fitted with"
            )
        for row in rows:
            cluster = int(row["cluster_id"])
            exact = float(row["within_cluster_fraction"]) * mention_count[cluster]
            n = round(exact)
            if abs(n - exact) > _COUNT_TOLERANCE:
                raise click.ClickException(
                    f"cluster {cluster}: {label!r} holds {exact:.4f} mentions; the "
                    "catalog's fractions and mention counts disagree"
                )
            counts[(cluster, relation)] = counts.get((cluster, relation), 0) + n
    return counts


def tier1_identities(
    equivalences: pd.DataFrame, kb: pd.DataFrame
) -> list[tuple[Identity, str]]:
    """``kb_implied`` rows as label pairs, each with the row's note."""
    label_of = dict(
        zip(kb["entity_id"].astype(str), kb["label"].astype(str).str.strip())
    )
    rows = equivalences.loc[equivalences["tier"] == TIER_KB_IMPLIED]
    return [
        ((label_of[a], label_of[b]), note)
        for a, b, note in zip(rows["entity_id"], rows["equivalent_to"], rows["note"])
    ]


def control_events(
    merges: Sequence[Merge],
    polarity: PolarityPairs,
    identities: Sequence[tuple[Identity, str]],
    classes: KbClasses,
) -> list[dict[str, Any]]:
    """Polarity violations among ``merges`` and the status of each tier-1 identity."""
    events: list[dict[str, Any]] = [
        {
            "kind": "polarity_violation",
            "cluster_ids": str(v.cluster_id),
            "relation_a": v.relations[0],
            "relation_b": v.relations[1],
        }
        for v in find_polarity_violations(merges, polarity)
    ]
    for (label_a, label_b), _ in identities:
        a = classes.canonical_label.get(label_a, label_a)
        b = classes.canonical_label.get(label_b, label_b)
        clusters = [m.cluster_id for m in merges if {a, b} <= set(m.relations)]
        if a == b:
            kind = "tier1_folded"
        elif clusters:
            kind = "tier1_merged"
        else:
            kind = "tier1_not_merged"
        events.append(
            {
                "kind": kind,
                "cluster_ids": ";".join(str(c) for c in clusters),
                "relation_a": a,
                "relation_b": b,
            }
        )
    return events


def _summary(
    merges: Sequence[Merge], events: Sequence[Mapping[str, Any]]
) -> dict[str, int]:
    kinds = [e["kind"] for e in events]
    return {
        "n_merges": len(merges),
        "n_polarity_violations": kinds.count("polarity_violation"),
        "n_tier1_identities": sum(k.startswith("tier1_") for k in kinds),
        "n_tier1_merged": kinds.count("tier1_merged"),
        "n_tier1_not_merged": kinds.count("tier1_not_merged"),
        "n_tier1_folded": kinds.count("tier1_folded"),
    }


def grid_merges(
    labels: pd.DataFrame,
    classes: KbClasses,
    thresholds: RevisionThresholds,
) -> dict[int, tuple[Merge, ...]]:
    """Merges at every ``min_cluster_size`` of a grid-labels table."""
    for column in ("min_cluster_size", "cluster", "entity"):
        if column not in labels.columns:
            raise click.ClickException(f"grid labels have no {column!r} column")
    rows = labels.loc[labels["entity"].astype(str) != NEGATIVE_LABEL]
    if RELATION_COLUMN not in rows.columns:
        try:
            rows = add_view_columns(rows, classes, "rel")
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    out: dict[int, tuple[Merge, ...]] = {}
    for size in sorted(int(v) for v in rows["min_cluster_size"].unique()):
        group = rows.loc[rows["min_cluster_size"] == size]
        report = analyze_revision(
            group["cluster"].astype(int).tolist(),
            group[RELATION_COLUMN].astype(str).tolist(),
            thresholds=thresholds,
        )
        out[size] = report.merges
    return out


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--kb-out", required=True, type=ExpandedPath(exists=True))
@click.option(
    "--grid-labels",
    default=None,
    type=ExpandedPath(exists=True),
    help="revision_grid_labels.parquet; checked at every min_cluster_size.",
)
@click.option("--class-kb-path", required=True, type=ExpandedPath(exists=True))
@click.option(
    "--polarity-pairs",
    default=str(DEFAULT_POLARITY_PAIRS),
    show_default=True,
    type=ExpandedPath(),
    help="Opposite-polarity relations (label, opposite_label).",
)
@click.option(
    "--equivalences",
    default=str(DEFAULT_EQUIVALENCES),
    show_default=True,
    type=ExpandedPath(exists=True),
    help="Equivalences file; its kb_implied rows are the tier-1 identities.",
)
@click.option("--report-dir", required=True, type=ExpandedPath())
@click.option(
    "--min-within", default=0.10, show_default=True, type=click.FloatRange(0.0, 1.0)
)
@click.option(
    "--min-capture", default=0.10, show_default=True, type=click.FloatRange(0.0, 1.0)
)
@click.option(
    "--min-mentions", default=5, show_default=True, type=click.IntRange(min=1)
)
def main(
    kb_out: str,
    grid_labels: str | None,
    class_kb_path: str,
    polarity_pairs: str,
    equivalences: str,
    report_dir: str,
    min_within: float,
    min_capture: float,
    min_mentions: int,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not Path(polarity_pairs).is_file():
        raise click.ClickException(
            f"polarity pairs file {polarity_pairs} does not exist. Build it with "
            "run/preprocessing/derive_polarity_pairs.py from the reviewed sheet, or "
            "pass --polarity-pairs"
        )
    kb = pd.read_csv(class_kb_path)
    try:
        classes = KbClasses.from_kb(kb, kb_csv_path=class_kb_path)
        tier1 = load_equivalences(equivalences, kb=kb)
        polarity = load_polarity_pairs(polarity_pairs, classes=classes)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    identities = tier1_identities(tier1, kb)
    thresholds = RevisionThresholds(
        min_within=min_within, min_capture=min_capture, min_mentions=min_mentions
    )

    catalog = json.loads(Path(kb_out).read_text(encoding="utf-8"))
    sources: dict[str, tuple[Merge, ...]] = {
        "kb_out": merges_from_shares(
            shares_from_counts(catalog_counts(catalog, classes)), thresholds
        )
    }
    if grid_labels is not None:
        for size, merges in grid_merges(
            pd.read_parquet(grid_labels), classes, thresholds
        ).items():
            sources[f"min_cluster_size={size}"] = merges

    event_rows: list[dict[str, Any]] = []
    per_source: dict[str, dict[str, int]] = {}
    for source, merges in sources.items():
        events = control_events(merges, polarity, identities, classes)
        per_source[source] = _summary(merges, events)
        event_rows += [{"source": source, **e} for e in events]
        logger.info("%s: %s", source, per_source[source])

    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        event_rows,
        columns=["source", "kind", "cluster_ids", "relation_a", "relation_b"],
    ).to_csv(out / "revision_controls_events.csv", index=False)
    summary = {
        "kb_out": kb_out,
        "grid_labels": grid_labels,
        "class_kb_path": class_kb_path,
        "class_kb_sha256": None
        if class_kb_path is None
        else file_sha256(class_kb_path),
        "polarity_pairs": polarity_pairs,
        "n_polarity_pairs": len(polarity),
        "equivalences": equivalences,
        "n_tier1_identities": len(identities),
        "thresholds": asdict(thresholds),
        "sources": per_source,
    }
    (out / "revision_controls.json").write_text(json.dumps(summary, indent=1))
    logger.info("Wrote revision controls to %s", out)


if __name__ == "__main__":
    main()
