"""Derive opposite-polarity relation pairs from the curated polarity review sheet.

The sheet (``data/curated/polarity.review.csv``) has two kinds of rows, each with a
``verdict`` of ``accept`` or ``reject``:

- ``family``: a relation that raises (``raise``) or lowers (``lower``) the level or
  activity of its object. Every accepted ``raise`` relation is opposite to every accepted
  ``lower`` relation.
- ``pair``: two relations opposite to each other outside those families
  (``entity_id`` / ``opposite_entity_id``).

The output has one row per unordered pair, with ``label`` and ``opposite_label`` (the
columns :func:`pelinker.clustering.revision.load_polarity_pairs` reads), the two entity
ids and the row ``source``. A row without a verdict, an unknown entity id, or a label that
disagrees with the KB is refused: an unreviewed or stale sheet must not drive a gate.

Usage:

    uv run python run/preprocessing/derive_polarity_pairs.py \
        --review-csv data/curated/polarity.review.csv \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --output-path data/derived/polarity_pairs.csv
"""

from __future__ import annotations

import itertools

import click
import pandas as pd

from pelinker.core.paths import ExpandedPath

VERDICTS = ("accept", "reject")
FAMILIES = ("raise", "lower")
KINDS = ("family", "pair")
OUTPUT_COLUMNS = [
    "label",
    "opposite_label",
    "entity_id",
    "opposite_entity_id",
    "source",
]


def check_review(review: pd.DataFrame, kb_labels: dict[str, str]) -> None:
    """Raise ``ValueError`` on a row that is unreviewed, malformed or stale against the KB."""
    problems: list[str] = []
    for i, row in review.iterrows():
        where = f"row {int(i) + 2}"  # header is line 1
        kind = row["kind"]
        if kind not in KINDS:
            problems.append(f"{where}: kind {kind!r} is not one of {KINDS}")
            continue
        if row["verdict"] not in VERDICTS:
            problems.append(
                f"{where}: verdict {row['verdict']!r} is not one of {VERDICTS}"
            )
        ids = [("entity_id", "label")]
        if kind == "family":
            if row["family"] not in FAMILIES:
                problems.append(
                    f"{where}: family {row['family']!r} is not one of {FAMILIES}"
                )
        else:
            ids.append(("opposite_entity_id", "opposite_label"))
        for id_col, label_col in ids:
            eid, label = row[id_col], row[label_col]
            if eid not in kb_labels:
                problems.append(f"{where}: {id_col} {eid!r} is not in the KB")
            elif kb_labels[eid] != label:
                problems.append(
                    f"{where}: {label_col} {label!r} != KB label {kb_labels[eid]!r} of {eid}"
                )
    if problems:
        raise ValueError("polarity review sheet refused:\n  " + "\n  ".join(problems))


def derive_pairs(review: pd.DataFrame) -> pd.DataFrame:
    """Accepted family cross product plus accepted explicit pairs, one row per pair."""
    accepted = review.loc[review["verdict"] == "accept"]
    fam = accepted.loc[accepted["kind"] == "family"]
    raise_rows = fam.loc[fam["family"] == "raise"]
    lower_rows = fam.loc[fam["family"] == "lower"]
    rows: list[dict[str, str]] = []
    for (_, up), (_, down) in itertools.product(
        raise_rows.iterrows(), lower_rows.iterrows()
    ):
        rows.append(
            {
                "label": up["label"],
                "opposite_label": down["label"],
                "entity_id": up["entity_id"],
                "opposite_entity_id": down["entity_id"],
                "source": "family",
            }
        )
    for _, pair in accepted.loc[accepted["kind"] == "pair"].iterrows():
        rows.append(
            {
                "label": pair["label"],
                "opposite_label": pair["opposite_label"],
                "entity_id": pair["entity_id"],
                "opposite_entity_id": pair["opposite_entity_id"],
                "source": "pair",
            }
        )
    out = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    key = out.apply(
        lambda r: frozenset((r["entity_id"], r["opposite_entity_id"])), axis=1
    )
    return out.loc[~key.duplicated()].reset_index(drop=True)


@click.command()
@click.option(
    "--review-csv",
    default="data/curated/polarity.review.csv",
    show_default=True,
    type=ExpandedPath(exists=True),
)
@click.option(
    "--kb-csv-path",
    default="data/derived/properties.synthesis.2.pairs.csv",
    show_default=True,
    type=ExpandedPath(exists=True),
    help="Pairs KB; entity ids and labels are checked against it.",
)
@click.option(
    "--output-path",
    default="data/derived/polarity_pairs.csv",
    show_default=True,
    type=ExpandedPath(),
)
def main(review_csv: str, kb_csv_path: str, output_path: str) -> None:
    review = pd.read_csv(review_csv, dtype=str, keep_default_na=False)
    kb = pd.read_csv(kb_csv_path, dtype=str)
    kb_labels = dict(zip(kb["entity_id"], kb["label"]))
    try:
        check_review(review, kb_labels)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    pairs = derive_pairs(review)
    pairs.to_csv(output_path, index=False)
    click.echo(
        f"Wrote {output_path}: {len(pairs)} pairs "
        f"({int((pairs['source'] == 'family').sum())} from families, "
        f"{int((pairs['source'] == 'pair').sum())} explicit)"
    )


if __name__ == "__main__":
    main()
