"""The reference inventory T̂: a scoring-only fold of the property KB.

The KB is taken as given, so when two entries mean the same thing in text the KB keeps
both. Scoring needs to know about such identities; training must not. T̂ carries them, in
tiers:

- **tier 0**, the KB's own declarations: each converse-pair member folds onto the pair's
  canonical member (the same map the class views use, :func:`canonical_id_map`);
- **tier 1** (``kb_implied``): identities the KB implies but does not declare, listed in an
  equivalences file. For example, a converse minted for a verb that was later marked
  symmetric is the same relation as that verb;
- **tier 2**: verdicts from blind adjudication. A ``synonym`` or ``subsumption`` row folds
  one relation onto another; a sense assignment splits one relation's gold mentions into
  senses. Merges are read by :func:`load_adjudicated_merges` (the equivalences format),
  senses by :func:`load_senses`.

T̂ is used for scoring only. Training labels come from :mod:`pelinker.kb.classes`, which
accepts no judgement about the KB, so nothing here can reach the fit it is used to score.

:func:`load_reference` assembles one named reference from these tiers: ``kb`` is tier 0
alone (the KB as the truth, G_KB); ``adj_syn`` adds tier 1, synonym merges and senses
(G_adj); ``adj_syn_sub`` also folds subsumption.
"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, get_args

import pandas as pd

from pelinker.kb.ground_truth import GtSpan
from pelinker.kb.classes import (
    CLASS_SEPARATOR,
    DIRECTION_FORWARD,
    DIRECTION_INVERSE,
    DIRECTION_SYMMETRIC,
    canonical_id_map,
    symmetric_ids,
)

EQUIVALENCE_COLUMNS = ("entity_id", "equivalent_to", "tier", "note")
TIER_KB_IMPLIED = "kb_implied"
TIER_SYNONYM = "synonym"
TIER_SUBSUMPTION = "subsumption"
EQUIVALENCE_TIERS = (TIER_KB_IMPLIED, TIER_SYNONYM, TIER_SUBSUMPTION)

ReferenceName = Literal["kb", "adj_syn", "adj_syn_sub"]
REFERENCE_NAMES: tuple[ReferenceName, ...] = get_args(ReferenceName)
REFERENCE_TIERS: dict[ReferenceName, tuple[str, ...]] = {
    "kb": (),
    "adj_syn": (TIER_KB_IMPLIED, TIER_SYNONYM),
    "adj_syn_sub": (TIER_KB_IMPLIED, TIER_SYNONYM, TIER_SUBSUMPTION),
}
"""Equivalence tiers each reference folds, beyond tier 0 which every reference applies."""

Granularity = Literal["relation", "relation_direction"]

SpanKey = tuple[int, int, int]
"""``(itext, a, b)`` of a gold span, as in :class:`~pelinker.kb.ground_truth.GtSpan`."""

SENSE_SEPARATOR = "#"
"""Joins a relation and an adjudicated sense in a class key (``"regulates#2"``)."""

DIRECTION_UNANNOTATED = "na"

_FLIP = {DIRECTION_FORWARD: DIRECTION_INVERSE, DIRECTION_INVERSE: DIRECTION_FORWARD}


def load_equivalences(
    path: str | pathlib.Path, *, kb: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Read an equivalences file (``entity_id,equivalent_to,tier,note``).

    Each row says ``entity_id`` is the same relation as ``equivalent_to``. Rows are
    refused, not skipped, when the tier is unknown, a row maps an id onto itself, an id
    has two targets, or (given ``kb``) either id is not in the KB: a silently dropped
    identity changes a score without changing its name.
    """
    frame = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in EQUIVALENCE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(missing)}")
    frame = frame.assign(
        entity_id=frame["entity_id"].str.strip(),
        equivalent_to=frame["equivalent_to"].str.strip(),
        tier=frame["tier"].str.strip(),
    )
    unknown = sorted(set(frame["tier"]) - set(EQUIVALENCE_TIERS))
    if unknown:
        raise ValueError(
            f"{path}: unknown tier {unknown}; expected one of {EQUIVALENCE_TIERS}"
        )
    self_maps = frame.loc[frame["entity_id"] == frame["equivalent_to"], "entity_id"]
    if not self_maps.empty:
        raise ValueError(f"{path}: ids mapped onto themselves: {sorted(self_maps)}")
    repeated = frame.loc[frame["entity_id"].duplicated(), "entity_id"]
    if not repeated.empty:
        raise ValueError(f"{path}: ids with more than one target: {sorted(repeated)}")
    if kb is not None:
        known = set(kb["entity_id"].astype(str))
        unknown_ids = sorted(
            (set(frame["entity_id"]) | set(frame["equivalent_to"])) - known
        )
        if unknown_ids:
            raise ValueError(f"{path}: ids not in the KB: {unknown_ids}")
    return frame


ADJUDICATED_TIERS = (TIER_SYNONYM, TIER_SUBSUMPTION)


def load_adjudicated_merges(
    path: str | pathlib.Path, *, kb: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Read tier-2 merge verdicts: an equivalences file whose tiers are adjudicated.

    Same columns and checks as :func:`load_equivalences`; a ``kb_implied`` row is
    refused, since a KB-implied identity is not a verdict.
    """
    frame = load_equivalences(path, kb=kb)
    stray = sorted(set(frame["tier"]) - set(ADJUDICATED_TIERS))
    if stray:
        raise ValueError(
            f"{path}: tiers {stray} are not adjudicated; expected {ADJUDICATED_TIERS}"
        )
    return frame


def combine_equivalences(*frames: pd.DataFrame) -> pd.DataFrame:
    """Several equivalence frames as one; an id given two targets across them is refused."""
    combined = pd.concat(frames, ignore_index=True)
    repeated = combined.loc[combined["entity_id"].duplicated(), "entity_id"]
    if not repeated.empty:
        raise ValueError(f"ids with more than one target: {sorted(set(repeated))}")
    return combined


SENSE_COLUMNS = ("itext", "a", "b", "entity_id", "sense", "note")


def load_senses(
    path: str | pathlib.Path, *, spans: Sequence[GtSpan] | None = None
) -> dict[SpanKey, str]:
    """Read tier-2 sense assignments (``itext,a,b,entity_id,sense,note``).

    One row per gold mention of a relation adjudicated as polysemous: the span
    (``itext`` is the document's position in the gold file), the relation id the span is
    annotated with, and the sense it reads in. Given ``spans``, each row must name a gold
    span carrying that ``entity_id``. Rows are refused, not skipped, when a span repeats,
    a sense is empty, or the span or id does not match gold.
    """
    frame = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in SENSE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {', '.join(missing)}")
    annotated = (
        None
        if spans is None
        else {(s.itext, s.a, s.b): s.entity_id for s in spans if s.entity_id}
    )
    out: dict[SpanKey, str] = {}
    for itext, a, b, raw_id, raw_sense in zip(
        frame["itext"], frame["a"], frame["b"], frame["entity_id"], frame["sense"]
    ):
        key = (int(itext), int(a), int(b))
        sense = str(raw_sense).strip()
        entity_id = str(raw_id).strip()
        if not sense:
            raise ValueError(f"{path}: span {key} has an empty sense")
        if key in out:
            raise ValueError(f"{path}: span {key} is assigned twice")
        if annotated is not None and annotated.get(key) != entity_id:
            raise ValueError(
                f"{path}: span {key} with {entity_id!r} is not a gold span of that id"
            )
        out[key] = sense
    return out


def fold_map(
    kb: pd.DataFrame, equivalences: pd.DataFrame | None = None
) -> dict[str, str]:
    """Every KB id → its T̂ class representative (tiers 0 and 1).

    Tier 0 folds a converse member onto its canonical member; tier 1 then folds along the
    equivalences, following chains to their end. A cycle is refused. Ids absent from the
    map are left alone by callers, as with :func:`canonical_id_map`.
    """
    tier0 = canonical_id_map(kb)
    tier1: dict[str, str] = {}
    if equivalences is not None:
        for source, target in zip(
            equivalences["entity_id"], equivalences["equivalent_to"]
        ):
            tier1[tier0.get(source, source)] = tier0.get(target, target)

    def _resolve(entity_id: str) -> str:
        seen = {entity_id}
        current = tier0.get(entity_id, entity_id)
        while current in tier1:
            current = tier1[current]
            if current in seen:
                raise ValueError(f"equivalence cycle through {entity_id!r}")
            seen.add(current)
        return current

    return {entity_id: _resolve(entity_id) for entity_id in tier0}


def folded_symmetric_ids(kb: pd.DataFrame, fold: dict[str, str]) -> frozenset[str]:
    """Representatives of symmetric relations, where direction carries no information."""
    return frozenset(fold.get(entity_id, entity_id) for entity_id in symmetric_ids(kb))


@dataclass(frozen=True)
class Reference:
    """One named T̂: the fold, the symmetric relations and the senses gold is scored in."""

    name: ReferenceName
    canonical: dict[str, str]
    """Tier 0 only: each KB id → its converse pair's canonical member."""
    fold: dict[str, str]
    """Every tier the reference applies: each KB id → its class representative."""
    symmetric: frozenset[str]
    """Representatives of symmetric relations, whose direction carries no information."""
    senses: Mapping[SpanKey, str] = field(default_factory=dict)
    """Gold span → adjudicated sense of its relation; empty under ``kb``."""

    def relation_of(self, entity_id: str) -> str:
        """The class representative of ``entity_id``; an unknown id is left alone."""
        return self.fold.get(entity_id, entity_id)

    def direction_of(self, entity_id: str, direction: str | None) -> str:
        """``direction`` re-read against the representative of ``entity_id``.

        Gold direction is relative to the annotated entry. Folding a converse member onto
        its canonical member reverses the reading; any symmetric representative reads
        ``symmetric``. A missing direction stays ``na``, its own class at
        ``relation_direction`` granularity, rather than being guessed.
        """
        if self.relation_of(entity_id) in self.symmetric:
            return DIRECTION_SYMMETRIC
        if direction is None or direction == DIRECTION_UNANNOTATED:
            return DIRECTION_UNANNOTATED
        if direction == DIRECTION_SYMMETRIC:
            return DIRECTION_SYMMETRIC
        if direction not in _FLIP:
            raise ValueError(f"unknown direction {direction!r} on {entity_id!r}")
        is_converse_member = self.canonical.get(entity_id, entity_id) != entity_id
        return _FLIP[direction] if is_converse_member else direction

    def class_of(
        self,
        entity_id: str,
        direction: str | None,
        *,
        granularity: Granularity,
        span: SpanKey | None = None,
    ) -> str:
        """The gold class of one annotated span under this reference."""
        relation = self.relation_of(entity_id)
        sense = self.senses.get(span) if span is not None else None
        if sense:
            relation = f"{relation}{SENSE_SEPARATOR}{sense}"
        if granularity == "relation":
            return relation
        rel_dir = self.direction_of(entity_id, direction)
        if rel_dir == DIRECTION_SYMMETRIC:
            return relation
        return f"{relation}{CLASS_SEPARATOR}{rel_dir}"


def load_reference(
    kb: pd.DataFrame,
    name: ReferenceName,
    *,
    equivalences: pd.DataFrame | None = None,
    senses: Mapping[SpanKey, str] | None = None,
) -> Reference:
    """Assemble the reference ``name`` from tier 0, the equivalences and the senses.

    Each reference folds only the equivalence rows of its tiers
    (:data:`REFERENCE_TIERS`), so one set of inputs serves all three. ``kb`` applies tier
    0 alone and ignores the equivalences and the senses: G_KB is P as the truth.
    """
    if name not in REFERENCE_TIERS:
        raise ValueError(
            f"unknown reference {name!r}; expected one of {REFERENCE_NAMES}"
        )
    tiers = REFERENCE_TIERS[name]
    applied = (
        None
        if equivalences is None
        else equivalences.loc[equivalences["tier"].isin(tiers)]
    )
    fold = fold_map(kb, applied)
    return Reference(
        name=name,
        canonical=canonical_id_map(kb),
        fold=fold,
        symmetric=folded_symmetric_ids(kb, fold),
        senses=dict(senses or {}) if tiers else {},
    )
