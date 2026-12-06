"""Extract every RO object property into ``properties.ro.csv``.

Columns: ``entity_id``, ``label``, ``description``, ``inverse_entity_id`` (declared
``owl:inverseOf``), ``is_symmetric`` and ``parent_entity_id`` (direct
``rdfs:subPropertyOf`` parents, see :func:`parent_entity_ids`).

The committed ``data/derived/properties.ro.csv`` predates ``parent_entity_id``; to feed
``derive_parents.py``, write the extraction to a scratch path:

    uv run --with 'rdflib>=7.0' python run/preprocessing/extract_properties_ro.py \
        --owl-path data/raw/ro.owl --output-path <scratch>/properties.ro.csv
"""

import click
import pandas as pd
import rdflib
from rdflib import Namespace
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS

from pelinker.kb.parents import PARENT_SEPARATOR


def iri_to_entity_id(iri: str) -> str:
    """``.../RO_0002206`` → ``RO.0002206`` (the id form used across the KB)."""
    return ".".join(str(iri).split("/")[-1].split("_"))


def symmetric_property_iris(g: rdflib.Graph) -> set[rdflib.URIRef]:
    """Properties whose orientation carries no information.

    Two ways a property is symmetric in RO:

    - declared ``owl:SymmetricProperty`` ("interacts with", "overlaps");
    - defined by the chain ``inverse(P) ∘ P`` — "a connected to b iff some c connects a
      and c connects b". The chain reads the same from either end, so the property is
      symmetric by construction even where RO omits the declaration.

    Symmetry matters downstream because a symmetric relation has no converse entry: a
    passive or reversed mention is still the same relation, and pairing it with a
    look-alike label ("connected to" / "connects") would fold two relations onto one id.
    """
    found = {
        s
        for s in g.subjects(RDF.type, OWL.SymmetricProperty)
        if isinstance(s, rdflib.URIRef)
    }
    for prop, chain in g.subject_objects(OWL.propertyChainAxiom):
        if not isinstance(prop, rdflib.URIRef):
            continue
        links = list(Collection(g, chain))
        if len(links) != 2:
            continue
        first, second = links
        if g.value(first, OWL.inverseOf) == second:
            found.add(prop)
    return found


def parent_entity_ids(g: rdflib.Graph) -> dict[str, str]:
    """Direct ``rdfs:subPropertyOf`` parents of each property IRI, as one string.

    A property with several parents keeps all of them, sorted by entity id and joined with
    :data:`PARENT_SEPARATOR`: each parent is a separate subsumption, so keeping only one
    would hide merges the others corroborate. Only direct parents are listed; the closure
    is left to the reader. Anonymous parents (blank nodes) and ``owl:topObjectProperty``
    name no relation and are skipped. Properties without a named parent are absent.
    """
    parents: dict[str, set[str]] = {}
    for prop, parent in g.subject_objects(RDFS.subPropertyOf):
        if not isinstance(prop, rdflib.URIRef) or not isinstance(parent, rdflib.URIRef):
            continue
        if parent == OWL.topObjectProperty:
            continue
        parents.setdefault(str(prop), set()).add(iri_to_entity_id(parent))
    return {prop: PARENT_SEPARATOR.join(sorted(ids)) for prop, ids in parents.items()}


def extract_properties(g: rdflib.Graph) -> pd.DataFrame:
    """One row per object property and label of ``g``, with the columns listed above."""
    g.bind("rdfs", RDFS)
    g.bind("owl", OWL)
    g.bind("obo", Namespace("http://purl.obolibrary.org/obo"))

    query = """
    SELECT ?subject
    WHERE {
        ?subject rdf:type owl:ObjectProperty .
    }
    """
    r = g.query(query)
    properties = [x.subject for x in r]

    query = """
    SELECT ?subject ?label
    WHERE {
        ?subject rdfs:label ?label .
    }
    """
    r = g.query(query)
    labels = [x for x in r]

    query = """
    SELECT ?subject ?d
    WHERE {
        ?subject obo:IAO_0000115 ?d .
    }
    """
    r = g.query(query)

    descs = [x for x in r]

    # Inverse pairs are the KB's own statement of predicate orientation: "activates" /
    # "activated by" are one relation read from two ends. They were dropped here before,
    # which left the pipeline with no way to tell a predicate from its converse.
    query = """
    SELECT ?subject ?inverse
    WHERE {
        ?subject owl:inverseOf ?inverse .
    }
    """
    # Only keep blank-node-free, resolvable pairs; RO states some inverses against
    # anonymous property expressions, which have no entity id to point at. The test runs
    # on the rdflib terms: a DataFrame stores IRIs and blank nodes alike as plain strings.
    inverses = [
        (row[0], row[1])
        for row in g.query(query)
        if isinstance(row, tuple) and isinstance(row[1], rdflib.URIRef)
    ]

    ids = [iri_to_entity_id(x) for x in properties]

    props_df = pd.DataFrame(list(zip(properties, ids)), columns=["iri", "entity_id"])
    labels_df = pd.DataFrame(labels, columns=["iri", "label"])
    desc_df = pd.DataFrame(descs, columns=["iri", "description"])

    ro_df = props_df.merge(labels_df, how="left", on="iri").merge(
        desc_df, how="left", on="iri"
    )

    inverse_df = pd.DataFrame(inverses, columns=["iri", "inverse_iri"])
    if not inverse_df.empty:
        inverse_df["inverse_entity_id"] = inverse_df["inverse_iri"].map(
            iri_to_entity_id
        )
        inverse_df = inverse_df.drop("inverse_iri", axis=1).drop_duplicates("iri")
        ro_df = ro_df.merge(inverse_df, how="left", on="iri")
    else:
        ro_df["inverse_entity_id"] = pd.NA

    ro_df["is_symmetric"] = ro_df["iri"].isin(symmetric_property_iris(g))
    ro_df["parent_entity_id"] = ro_df["iri"].map(parent_entity_ids(g))

    return ro_df.drop("iri", axis=1)


@click.command()
@click.option(
    "--owl-path",
    default="./data/raw/ro.owl",
    show_default=True,
    help="RO in RDF/XML.",
)
@click.option(
    "--output-path",
    default="./data/derived/properties.ro.csv",
    show_default=True,
)
def main(owl_path: str, output_path: str) -> None:
    g = rdflib.Graph()
    g.parse(owl_path, format="xml")
    ro_df = extract_properties(g)

    n_pairs = int(ro_df["inverse_entity_id"].notna().sum())
    n_symmetric = int(ro_df["is_symmetric"].sum())
    n_parented = int(ro_df["parent_entity_id"].notna().sum())
    print(
        f"Extracted {len(ro_df)} properties, {n_pairs} with a declared inverse, "
        f"{n_symmetric} symmetric, {n_parented} with a parent"
    )

    ro_df.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()
