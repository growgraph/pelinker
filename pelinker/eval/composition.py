"""Composition of the minted inventory over the input KB, read in canonical space.

A cluster's composition says which KB relations its mentions carry. Two readings of it
matter for scoring:

- the **dominant map** projects each cluster onto one KB relation, the top component
  after the composition is folded onto canonical relations (both members of a converse
  pair count as one relation), with the cluster's dominant direction beside it;
- the **dominant margin**, top-1 minus top-2 mention share, says how clear that
  projection is. A small margin means the cluster is a near-even merge, so a caller may
  count a projection below a cut as an abstention rather than trust a near tie.

Both are read from a catalog's ``entity_membership``, which holds every relation with
mass in a cluster. The per-cluster ``components`` list is truncated to the naming
``top_n`` and cannot give the runner-up when ``top_n`` is 1, nor the full canonical share
of a relation whose converse member fell below the cut.

The gold-composed catalog (:func:`gold_assignments`, :func:`rho_gold`) is the same
catalog built from gold spans routed through the linker, with the gold canonical id as
each mention's entity. It describes what the clusters absorb according to the gold,
while the fit's own catalog describes it according to the weak labels.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

from pelinker.clustering.composition import HDBSCAN_NOISE_CLUSTER_ID
from pelinker.core.config import KBConfig
from pelinker.core.onto import NEGATIVE_LABEL
from pelinker.eval.harness import GoldDoc
from pelinker.eval.reference import DIRECTION_UNANNOTATED, load_reference
from pelinker.kb.classes import canonical_id_map, require_canonical_kb
from pelinker.kb.kb_out import (
    KbOutFitProvenance,
    KbOutNamingConfig,
    annotate_cluster_directions,
    build_kb_out_catalog,
    format_kb_out_entity_id,
    kb_slug_from_config,
)
from pelinker.linker.cluster_training import cluster_composition_from_training_frame

if TYPE_CHECKING:
    from pelinker.linker.span_linking import SpanLink
    from pelinker.model import Linker

EntityMembership = Mapping[str, Sequence[Mapping[str, Any]]]
"""A catalog's ``entity_membership``: relation key → its rows, one per cluster."""

_SHARE_DECIMALS = 12
"""Shares are summed floats; rounding makes exact ties compare equal."""


def canonical_projection(
    pairs_df: pd.DataFrame, *, key: Literal["entity_id", "label"] = "entity_id"
) -> dict[str, str]:
    """Every KB id (or label, with ``key="label"``) → the canonical id of its pair.

    A fit's composition is keyed by KB labels, a gold-composed one and the embedding
    baselines' by KB ids; both fold onto the same canonical ids.

    Raises:
        ValueError: ``pairs_df`` is not a pairs KB, or one label names two relations
            with different canonical ids.
    """
    require_canonical_kb(pairs_df)
    by_id = canonical_id_map(pairs_df)
    if key == "entity_id":
        return by_id
    out: dict[str, str] = {}
    for entity_id, label in zip(
        pairs_df["entity_id"].astype(str), pairs_df["label"].astype(str).str.strip()
    ):
        canonical = by_id[entity_id]
        if out.setdefault(label, canonical) != canonical:
            raise ValueError(
                f"label {label!r} names relations with different canonical ids "
                f"({out[label]!r}, {canonical!r})"
            )
    return out


def dominant_margin(shares: Mapping[str, float]) -> float:
    """Top-1 minus top-2 share; the top share itself when there is one component."""
    ranked = sorted(shares.values(), reverse=True)
    if not ranked:
        raise ValueError("no shares to rank")
    second = ranked[1] if len(ranked) > 1 else 0.0
    return round(ranked[0] - second, _SHARE_DECIMALS)


@dataclass(frozen=True)
class DominantComponent:
    """One cluster projected onto the input KB."""

    relation: str | None
    """Canonical id of the top component; ``None`` when a non-KB key (the synthetic
    negative label) dominates, so the cluster has no relation to project onto."""
    share: float
    """The top component's share of the cluster's mentions."""
    margin: float
    """Top-1 minus top-2 share (:func:`dominant_margin`)."""
    direction: str | None
    """The cluster's dominant direction relative to its canonical relation; ``None``
    when the composition carries no direction."""


def cluster_shares(
    entity_membership: EntityMembership,
    projection: Mapping[str, str],
    *,
    passthrough: frozenset[str] = frozenset({NEGATIVE_LABEL}),
) -> dict[str, dict[str, float]]:
    """Cluster entity id → canonical relation → its share of the cluster's mentions.

    Raises:
        ValueError: A key is neither in ``projection`` nor passed through, or a row has
            no cluster entity id.
    """
    unknown = sorted(set(entity_membership) - set(projection) - set(passthrough))
    if unknown:
        shown = ", ".join(repr(u) for u in unknown[:10])
        raise ValueError(
            f"{len(unknown)} composition keys are not in the KB: {shown}. "
            "Pass the KB the composition was built with."
        )
    out: dict[str, dict[str, float]] = {}
    for key, rows in entity_membership.items():
        relation = key if key in passthrough else projection[key]
        for row in rows:
            cluster = row.get("entity_id")
            if cluster is None:
                raise ValueError(f"membership row of {key!r} has no cluster entity id")
            per = out.setdefault(str(cluster), {})
            per[relation] = per.get(relation, 0.0) + float(
                row["within_cluster_fraction"]
            )
    return {
        cluster: {r: round(s, _SHARE_DECIMALS) for r, s in shares.items()}
        for cluster, shares in out.items()
    }


def dominant_components(
    entity_membership: EntityMembership,
    projection: Mapping[str, str],
    *,
    directions: Mapping[str, str] | None = None,
    passthrough: frozenset[str] = frozenset({NEGATIVE_LABEL}),
) -> dict[str, DominantComponent]:
    """The dominant map: cluster entity id → its top canonical component and margin.

    Ties go to the lexicographically smallest key, with margin 0.

    Args:
        entity_membership: The complete per-relation membership of a catalog.
        projection: Composition key → canonical id (:func:`canonical_projection`).
        directions: Cluster entity id → dominant direction, where known.
        passthrough: Keys outside the KB kept as themselves; a cluster they dominate
            projects onto no relation.
    """
    out: dict[str, DominantComponent] = {}
    for cluster, shares in cluster_shares(
        entity_membership, projection, passthrough=passthrough
    ).items():
        top, share = min(shares.items(), key=lambda kv: (-kv[1], kv[0]))
        out[cluster] = DominantComponent(
            relation=None if top in passthrough else top,
            share=share,
            margin=dominant_margin(shares),
            direction=None if directions is None else directions.get(cluster),
        )
    return out


def modelled_relations(
    entity_membership: EntityMembership,
    projection: Mapping[str, str],
    *,
    passthrough: frozenset[str] = frozenset({NEGATIVE_LABEL}),
) -> frozenset[str]:
    """Canonical ids with mention mass in at least one emergent cluster."""
    return frozenset(
        projection[key]
        for key, rows in entity_membership.items()
        if key not in passthrough and rows
    )


def link_gold_spans(
    linker: Linker,
    docs: Sequence[GoldDoc],
    *,
    threshold: float,
    use_gpu: bool = False,
) -> list[list[SpanLink]]:
    """:func:`~pelinker.linker.span_linking.link_spans` on every span, per document."""
    from pelinker.linker.span_linking import link_spans

    return [
        link_spans(
            linker,
            doc.text,
            [(s.a, s.b) for s in doc.spans],
            threshold=threshold,
            use_gpu=use_gpu,
        )
        for doc in docs
    ]


ASSIGNMENT_COLUMNS = (
    "entity",
    "cluster",
    "pmid",
    "mention",
    "a_abs",
    "b_abs",
    "direction",
    "predicted_entity_id",
    "cluster_score",
    "window_match",
)


def gold_assignments(
    docs: Sequence[GoldDoc],
    links: Sequence[Sequence[SpanLink]],
    kb: pd.DataFrame,
) -> pd.DataFrame:
    """One row per labelled gold span, in the shape a KB-out catalog is built from.

    ``entity`` is the gold id folded onto its canonical member and ``direction`` the gold
    direction re-read against it (a converse-member annotation flips; a symmetric
    relation reads ``symmetric``; a missing one is ``na``). ``cluster`` is the cluster
    the linker decided on, or noise (``-1``) wherever it abstained, whatever gate made it
    abstain: abstentions are the noise bucket, which mints nothing.

    Args:
        docs: Gold documents.
        links: :func:`link_gold_spans` output, aligned with ``docs`` and their spans.
        kb: The pairs KB gold is annotated in.
    """
    if len(links) != len(docs):
        raise ValueError(f"got links for {len(links)} documents, {len(docs)} given")
    tier0 = load_reference(kb, "kb")
    rows: list[dict[str, Any]] = []
    for doc, doc_links in zip(docs, links):
        if len(doc_links) != len(doc.spans):
            raise ValueError(
                f"document {doc.doc_id}: {len(doc_links)} links for "
                f"{len(doc.spans)} spans"
            )
        for span, link in zip(doc.spans, doc_links):
            if (link.a, link.b) != (span.a, span.b):
                raise ValueError(
                    f"document {doc.doc_id}: link ({link.a}, {link.b}) does not match "
                    f"span ({span.a}, {span.b})"
                )
            if span.entity_id is None:
                continue
            decision = link.decision
            cluster_id = (
                decision.cluster_id
                if link.entity_id is not None and decision is not None
                else None
            )
            rows.append(
                {
                    "entity": tier0.canonical.get(span.entity_id, span.entity_id),
                    "cluster": (
                        int(cluster_id)
                        if cluster_id is not None
                        else HDBSCAN_NOISE_CLUSTER_ID
                    ),
                    "pmid": str(doc.doc_id),
                    "mention": doc.text[span.a : span.b],
                    "a_abs": span.a,
                    "b_abs": span.b,
                    "direction": tier0.direction_of(span.entity_id, span.direction),
                    "predicted_entity_id": link.entity_id,
                    "cluster_score": (
                        float(decision.membership)
                        if decision is not None and decision.membership is not None
                        else math.nan
                    ),
                    "window_match": link.window_match,
                }
            )
    frame = pd.DataFrame(rows, columns=list(ASSIGNMENT_COLUMNS))
    return frame.astype({"cluster": int})


def rho_gold(
    assignments: pd.DataFrame,
    kb: pd.DataFrame,
    *,
    kb_config: KBConfig | None,
    fit_provenance: KbOutFitProvenance,
    naming: KbOutNamingConfig | None = None,
) -> dict[str, Any]:
    """The gold-composed KB-out catalog of :func:`gold_assignments` rows.

    The catalog has the fit catalog's schema, except that its composition keys are
    canonical KB ids rather than labels; read its dominant map with
    :func:`dominant_components` and ``canonical_projection(kb)``. Clusters carry the
    dominant direction of their gold mentions with an annotated direction. Pass the
    linker's ``kb_config`` so the minted ids are the linker's own.

    Raises:
        ValueError: A minted id differs from the id the linker emitted for that cluster.
    """
    slug = kb_slug_from_config(kb_config)
    linked = assignments.loc[assignments["predicted_entity_id"].notna()]
    for cluster, emitted in zip(linked["cluster"], linked["predicted_entity_id"]):
        minted = format_kb_out_entity_id(slug, int(cluster))
        if minted != emitted:
            raise ValueError(
                f"cluster {cluster} mints {minted!r} but the linker emitted "
                f"{emitted!r}; pass the linker's kb_config"
            )
    labels = dict(zip(kb["entity_id"].astype(str), kb["label"].astype(str).str.strip()))
    catalog = build_kb_out_catalog(
        cluster_composition_from_training_frame(assignments),
        assignments,
        labels,
        kb_config=kb_config,
        fit_provenance=fit_provenance,
        naming=naming,
    )
    annotated = assignments.loc[assignments["direction"] != DIRECTION_UNANNOTATED]
    annotate_cluster_directions(catalog, annotated, direction_column="direction")
    return catalog
