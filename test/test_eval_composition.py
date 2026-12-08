"""Dominant map, margin and the gold-composed catalog, read in canonical space."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from pelinker.core.config import KBConfig
from pelinker.core.onto import NEGATIVE_LABEL
from pelinker.eval.composition import (
    canonical_projection,
    dominant_components,
    dominant_margin,
    gold_assignments,
    modelled_relations,
    rho_gold,
)
from pelinker.eval.harness import GoldDoc
from pelinker.kb.ground_truth import GtSpan
from pelinker.kb.kb_out import (
    KbOutFitProvenance,
    KbOutNamingConfig,
    build_kb_out_catalog,
    kb_out_to_kb_in_map,
)
from pelinker.linker.cluster_training import cluster_composition_from_training_frame
from pelinker.linker.span_linking import SpanLink
from pelinker.model import RowDecision


def _kb() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["R.1", "R.1i", "R.2", "R.3", "S.1"],
            "label": ["regulates", "regulated by", "binds to", "causes", "interacts"],
            "is_canonical": [True, False, True, True, True],
            "canonical_entity_id": ["R.1", "R.1", "R.2", "R.3", "S.1"],
            "is_symmetric": [False, False, False, False, True],
        }
    )


def _weak_catalog(top_n: int) -> dict:
    """Cluster 1: 9 'binds to', 6 'regulates', 5 'regulated by'; cluster 2: 'causes'."""
    entities = (
        ["binds to"] * 9 + ["regulates"] * 6 + ["regulated by"] * 5 + ["causes"] * 10
    )
    clusters = [1] * 20 + [2] * 10
    assignments = pd.DataFrame(
        {
            "entity": entities,
            "cluster": clusters,
            "pmid": [str(i) for i in range(30)],
            "mention": ["m"] * 30,
        }
    )
    return build_kb_out_catalog(
        cluster_composition_from_training_frame(assignments),
        assignments,
        dict(zip(_kb()["entity_id"], _kb()["label"])),
        kb_config=None,
        fit_provenance=KbOutFitProvenance(min_cluster_size=5),
        naming=KbOutNamingConfig(top_n=top_n),
    )


def test_canonical_projection_folds_a_converse_member_by_id_and_by_label() -> None:
    assert canonical_projection(_kb())["R.1i"] == "R.1"
    assert canonical_projection(_kb(), key="label")["regulated by"] == "R.1"


def test_canonical_projection_refuses_a_label_with_two_relations() -> None:
    kb = pd.concat(
        [
            _kb(),
            pd.DataFrame(
                {
                    "entity_id": ["X.9"],
                    "label": ["binds to"],
                    "is_canonical": [True],
                    "canonical_entity_id": ["X.9"],
                    "is_symmetric": [False],
                }
            ),
        ]
    )
    with pytest.raises(ValueError, match="different canonical ids"):
        canonical_projection(kb, key="label")


def test_dominant_margin_is_top_one_minus_top_two() -> None:
    assert dominant_margin({"a": 0.5, "b": 0.3, "c": 0.2}) == pytest.approx(0.2)
    assert dominant_margin({"a": 1.0}) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        dominant_margin({})


def test_dominance_is_read_in_canonical_space_from_the_full_membership() -> None:
    """Truncated components see only 'binds to'; the full membership sums both voices."""
    catalog = _weak_catalog(top_n=1)
    cluster = next(c for c in catalog["clusters"] if c["cluster_id"] == 1)
    assert [c["entity"] for c in cluster["components"]] == ["binds to"]
    # The raw-label bridge follows the truncated top component.
    assert kb_out_to_kb_in_map(catalog)[cluster["entity_id"]] == "R.2"

    dominant = dominant_components(
        catalog["entity_membership"], canonical_projection(_kb(), key="label")
    )

    top = dominant[cluster["entity_id"]]
    assert top.relation == "R.1"
    assert top.share == pytest.approx(11 / 20)
    assert top.margin == pytest.approx(2 / 20)
    assert top.direction is None  # a catalog without a view carries no direction


def test_a_near_tie_has_a_small_margin_and_a_deterministic_winner() -> None:
    membership = {
        "binds to": [{"entity_id": "K.1", "within_cluster_fraction": 0.5}],
        "causes": [{"entity_id": "K.1", "within_cluster_fraction": 0.5}],
    }
    (top,) = dominant_components(
        membership, canonical_projection(_kb(), key="label")
    ).values()
    assert (top.relation, top.margin) == ("R.2", 0.0)


def test_a_cluster_the_negative_label_dominates_projects_onto_nothing() -> None:
    membership = {
        NEGATIVE_LABEL: [{"entity_id": "K.1", "within_cluster_fraction": 0.7}],
        "causes": [{"entity_id": "K.1", "within_cluster_fraction": 0.3}],
    }
    projection = canonical_projection(_kb(), key="label")

    (top,) = dominant_components(membership, projection).values()

    assert top.relation is None
    assert modelled_relations(membership, projection) == frozenset({"R.3"})


def test_an_unknown_composition_key_is_refused() -> None:
    membership = {"teleports": [{"entity_id": "K.1", "within_cluster_fraction": 1.0}]}
    with pytest.raises(ValueError, match="not in the KB"):
        dominant_components(membership, canonical_projection(_kb(), key="label"))


def test_directions_ride_along_with_the_dominant_relation() -> None:
    membership = {"causes": [{"entity_id": "K.1", "within_cluster_fraction": 1.0}]}
    (top,) = dominant_components(
        membership,
        canonical_projection(_kb(), key="label"),
        directions={"K.1": "inverse"},
    ).values()
    assert top.direction == "inverse"


# --- gold-composed catalog -----------------------------------------------------------

_KB_CONFIG = KBConfig(name="toy", version="1.0.0", created_at=dt.date(2026, 1, 1))
_SLUG_ID = "toy_1.0.0::C{:04d}"


def _decision(cluster: int, membership: float = 0.9) -> RowDecision:
    return RowDecision(
        screener_pass=True,
        oov_pass=True,
        cluster_id=cluster,
        membership=membership,
        entity_id=_SLUG_ID.format(cluster),
    )


def _gold_and_links() -> tuple[list[GoldDoc], list[list[SpanLink]]]:
    text = "aaaa bbbb cccc dddd eeee"
    spans = (
        GtSpan(itext=0, a=0, b=4, entity_id="R.1", direction="forward"),
        GtSpan(itext=0, a=5, b=9, entity_id="R.1i", direction="forward"),
        GtSpan(itext=0, a=10, b=14, entity_id="R.2", direction="forward"),
        GtSpan(itext=0, a=15, b=19, entity_id="S.1", direction=None),
        GtSpan(itext=0, a=20, b=24, entity_id=None),
    )
    links = [
        SpanLink(0, 4, "exact", (0, 4), _decision(1), _SLUG_ID.format(1)),
        SpanLink(5, 9, "exact", (5, 9), _decision(1), _SLUG_ID.format(1)),
        # Decided on cluster 2, but below the threshold: an abstention.
        SpanLink(10, 14, "exact", (10, 14), _decision(2, 0.1), None),
        SpanLink(15, 19, "none", None, None, None),
        SpanLink(20, 24, "exact", (20, 24), _decision(2), _SLUG_ID.format(2)),
    ]
    return [GoldDoc(doc_id=7, text=text, spans=spans)], [links]


def test_gold_assignments_canonicalize_gold_and_bucket_abstentions_as_noise() -> None:
    docs, links = _gold_and_links()

    frame = gold_assignments(docs, links, _kb())

    # The unlabelled span is not a gold mention.
    assert len(frame) == 4
    by_a = frame.set_index("a_abs")
    # A converse-member annotation folds onto its canonical member and flips direction.
    assert by_a.loc[5, "entity"] == "R.1"
    assert by_a.loc[5, "direction"] == "inverse"
    assert by_a.loc[0, "direction"] == "forward"
    # Abstentions are noise, whichever gate (threshold or missing window) made them.
    assert by_a.loc[10, "cluster"] == -1
    assert by_a.loc[15, "cluster"] == -1
    assert by_a.loc[15, "direction"] == "symmetric"
    assert by_a.loc[0, "pmid"] == "7"
    assert by_a.loc[0, "mention"] == "aaaa"


def test_gold_assignments_refuse_misaligned_links() -> None:
    docs, links = _gold_and_links()
    with pytest.raises(ValueError, match="does not match"):
        gold_assignments(docs, [list(reversed(links[0]))], _kb())


def test_rho_gold_is_a_catalog_keyed_by_canonical_ids() -> None:
    docs, links = _gold_and_links()
    frame = gold_assignments(docs, links, _kb())

    catalog = rho_gold(
        frame,
        _kb(),
        kb_config=_KB_CONFIG,
        fit_provenance=KbOutFitProvenance(min_cluster_size=2),
    )

    (cluster,) = catalog["clusters"]
    assert cluster["entity_id"] == _SLUG_ID.format(1)
    assert cluster["dominant_direction"] in {"forward", "inverse"}
    assert set(catalog["entity_membership"]) == {"R.1"}
    dominant = dominant_components(
        catalog["entity_membership"], canonical_projection(_kb())
    )
    assert dominant[_SLUG_ID.format(1)].relation == "R.1"
    assert dominant[_SLUG_ID.format(1)].margin == pytest.approx(1.0)
    assert catalog["n_noise_mentions"] == 2


def test_rho_gold_refuses_a_kb_config_that_mints_other_ids() -> None:
    docs, links = _gold_and_links()
    frame = gold_assignments(docs, links, _kb())
    with pytest.raises(ValueError, match="kb_config"):
        rho_gold(
            frame,
            _kb(),
            kb_config=None,
            fit_provenance=KbOutFitProvenance(min_cluster_size=2),
        )
