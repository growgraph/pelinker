"""RO extraction: which properties count as symmetric."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

rdflib = pytest.importorskip("rdflib")

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "run"
    / "preprocessing"
    / "extract_properties_ro.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("extract_properties_ro", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


epr = _load_module()

_TTL = """
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix obo: <http://purl.obolibrary.org/obo/> .

obo:RO_1 a owl:ObjectProperty, owl:SymmetricProperty .
obo:RO_2 a owl:ObjectProperty ;
    owl:propertyChainAxiom ( [ owl:inverseOf obo:RO_3 ] obo:RO_3 ) .
obo:RO_3 a owl:ObjectProperty .
obo:RO_4 a owl:ObjectProperty ;
    owl:propertyChainAxiom ( obo:RO_3 obo:RO_5 ) .
obo:RO_5 a owl:ObjectProperty .
"""


def _graph() -> "rdflib.Graph":
    g = rdflib.Graph()
    g.parse(data=_TTL, format="turtle")
    return g


def _ids(iris) -> set[str]:
    return {epr.iri_to_entity_id(i) for i in iris}


def test_declared_symmetric_properties_are_found() -> None:
    assert "RO.1" in _ids(epr.symmetric_property_iris(_graph()))


def test_an_inverse_then_forward_chain_is_symmetric_by_construction() -> None:
    """ "a connected to b iff some c connects a and c connects b" reads the same both ways."""
    assert "RO.2" in _ids(epr.symmetric_property_iris(_graph()))


def test_an_ordinary_chain_is_not_symmetric() -> None:
    found = _ids(epr.symmetric_property_iris(_graph()))

    assert "RO.4" not in found
    assert "RO.3" not in found


# ------------------------------------------------------------------ hierarchy

_HIERARCHY_TTL = """
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix obo: <http://purl.obolibrary.org/obo/> .

obo:RO_10 a owl:ObjectProperty ; rdfs:label "regulates" ;
    rdfs:subPropertyOf owl:topObjectProperty .
obo:RO_11 a owl:ObjectProperty ; rdfs:label "regulated by" ;
    owl:inverseOf obo:RO_10 .
obo:RO_12 a owl:ObjectProperty ; rdfs:label "positively regulates" ;
    rdfs:subPropertyOf obo:RO_10 , obo:BFO_9 .
obo:RO_13 a owl:ObjectProperty ; rdfs:label "occurrent part of" ;
    rdfs:subPropertyOf obo:BFO_9 , [ owl:inverseOf obo:RO_10 ] ;
    owl:inverseOf [ owl:inverseOf obo:RO_10 ] .
obo:BFO_9 a owl:ObjectProperty ; rdfs:label "part of" .
"""


def _hierarchy() -> "rdflib.Graph":
    g = rdflib.Graph()
    g.parse(data=_HIERARCHY_TTL, format="turtle")
    return g


def _extracted() -> dict[str, dict]:
    df = epr.extract_properties(_hierarchy())
    return df.set_index("entity_id").to_dict(orient="index")


def test_every_named_parent_is_kept_sorted_and_joined() -> None:
    parents = epr.parent_entity_ids(_hierarchy())

    assert parents["http://purl.obolibrary.org/obo/RO_12"] == "BFO.9|RO.10"


def test_anonymous_and_top_parents_name_no_relation() -> None:
    parents = epr.parent_entity_ids(_hierarchy())

    assert parents["http://purl.obolibrary.org/obo/RO_13"] == "BFO.9"
    assert "http://purl.obolibrary.org/obo/RO_10" not in parents


def test_extraction_carries_parents_next_to_the_other_columns() -> None:
    rows = _extracted()

    assert list(epr.extract_properties(_hierarchy()).columns) == [
        "entity_id",
        "label",
        "description",
        "inverse_entity_id",
        "is_symmetric",
        "parent_entity_id",
    ]
    assert rows["RO.12"]["parent_entity_id"] == "BFO.9|RO.10"
    assert rows["RO.12"]["label"] == "positively regulates"
    assert pd.isna(rows["RO.10"]["parent_entity_id"])
    assert pd.isna(rows["BFO.9"]["parent_entity_id"])


def test_declared_inverses_survive_and_anonymous_ones_are_dropped() -> None:
    """The blank-node filter must run on rdflib terms: a DataFrame stores both as str."""
    rows = _extracted()

    assert rows["RO.11"]["inverse_entity_id"] == "RO.10"
    assert pd.isna(rows["RO.13"]["inverse_entity_id"])
