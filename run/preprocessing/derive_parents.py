"""Write the KB's property hierarchy to a side table next to the pairs KB.

Reads the entity ids of the pairs KB and the direct ``rdfs:subPropertyOf`` parents from an
RO extraction that carries ``parent_entity_id`` (``extract_properties_ro.py``), and writes
``entity_id,parent_entity_id,in_kb`` (see :mod:`pelinker.kb.parents`). The pairs KB is
only read, never rewritten. Scoring reads the output to corroborate a merge as
subsumption; the derivation and training do not.

Usage (the RO table goes to a scratch path, so the committed one is left as it is):

    uv run --with 'rdflib>=7.0' python run/preprocessing/extract_properties_ro.py \
        --owl-path data/raw/ro.owl --output-path <scratch>/properties.ro.csv
    uv run python run/preprocessing/derive_parents.py \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --ro-csv-path <scratch>/properties.ro.csv \
        --output-path data/derived/properties.synthesis.2.parents.csv
"""

from __future__ import annotations

import click
import pandas as pd
from pelinker.core.paths import ExpandedPath
from pelinker.kb.parents import parents_table


@click.command()
@click.option(
    "--kb-csv-path",
    default="data/derived/properties.synthesis.2.pairs.csv",
    show_default=True,
    type=ExpandedPath(exists=True),
    help="Pairs KB; only its entity_id column is read.",
)
@click.option(
    "--ro-csv-path",
    required=True,
    type=ExpandedPath(exists=True),
    help="RO extraction carrying parent_entity_id.",
)
@click.option(
    "--output-path",
    default="data/derived/properties.synthesis.2.parents.csv",
    show_default=True,
    type=ExpandedPath(),
)
def main(kb_csv_path: str, ro_csv_path: str, output_path: str) -> None:
    kb = pd.read_csv(kb_csv_path, dtype=str)
    ro = pd.read_csv(ro_csv_path, dtype=str)
    if "parent_entity_id" not in ro.columns:
        raise click.ClickException(
            f"{ro_csv_path}: no parent_entity_id column; regenerate it with "
            "extract_properties_ro.py --output-path <scratch>/properties.ro.csv"
        )
    table = parents_table(kb["entity_id"], ro)
    table.to_csv(output_path, index=False)
    kb_rows = table.loc[table["in_kb"]]
    click.echo(
        f"Wrote {output_path}: {len(kb_rows)} KB entries, "
        f"{int((kb_rows['parent_entity_id'] != '').sum())} with a parent, "
        f"{len(table) - len(kb_rows)} ancestors outside the KB"
    )


if __name__ == "__main__":
    main()
