"""How a clustering revises the KB: merges, splits, direction mixing, polarity violations.

A clustering of KB-labelled mentions proposes a revised inventory. Read against the KB's
own relations, each emergent cluster can:

- **merge** relations — a cluster holds two or more relations, each a *component* of it;
- **split** a class — one class lies over two or more clusters;
- **mix directions** — a cluster holds both ``forward`` and ``inverse`` mentions of one
  relation (reported apart from merges: it is the same relation read both ways);
- **violate polarity** — a merge joins two relations the KB declares opposite
  ("activates" / "inhibits").

A *component* of a cluster is a key (relation, or relation and direction) whose mentions
in that cluster pass three floors: ``min_mentions`` mentions, a within-cluster share of at
least ``min_within`` (its mentions over the cluster's), and a capture share of at least
``min_capture`` (its mentions in the cluster over all its clustered mentions). Shares are
unweighted mention counts. HDBSCAN noise (cluster ``-1``) is excluded from both
denominators, so a key's capture shares sum to 1 over the emergent clusters.

Merges and direction mixing require all three floors on every component. A split requires
the mention floor and the capture floor only: a class that is a minority in two large
clusters is still spread over them.

Splits are counted per class, which is the ``(relation, direction)`` pair when directions
are known. Mentions of one relation in two voices landing in two clusters is therefore
not a split: it is the separation a direction-aware clustering should make.

Across stability draws, :func:`persistent_proposals` counts how many draws each merge and
split of a reference draw recurs in, through the cluster matching of
:mod:`pelinker.clustering.stability`. :func:`sample_exemplars` draws the mentions an
adjudicator reads for one entity in one cluster.
"""

from __future__ import annotations

import hashlib
import pathlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from pelinker.clustering.composition import HDBSCAN_NOISE_CLUSTER_ID
from pelinker.clustering.stability import PairMatching
from pelinker.kb.classes import (
    DIRECTION_FORWARD,
    DIRECTION_INVERSE,
    DIRECTION_SYMMETRIC,
    RELATION_COLUMN,
    RELATION_DIRECTION_COLUMN,
    KbClasses,
    class_key,
)

PolarityPairs = frozenset[frozenset[str]]
"""Unordered pairs of relation labels the KB declares of opposite polarity."""

POLARITY_LABEL_COLUMN = "label"
POLARITY_OPPOSITE_COLUMN = "opposite_label"


@dataclass(frozen=True)
class RevisionThresholds:
    """Floors a key must pass to count as a component of a cluster.

    Attributes:
        min_within: Minimum share of the cluster's mentions the key holds.
        min_capture: Minimum share of the key's clustered mentions the cluster holds.
        min_mentions: Minimum mentions of the key in the cluster.
    """

    min_within: float = 0.10
    min_capture: float = 0.10
    min_mentions: int = 5

    def __post_init__(self) -> None:
        for name in ("min_within", "min_capture"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.min_mentions < 1:
            raise ValueError(f"min_mentions must be >= 1, got {self.min_mentions}")


@dataclass(frozen=True)
class KeyShare:
    """One key's mass in one emergent cluster."""

    cluster_id: int
    key: str
    n_mentions: int
    within: float
    capture: float

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "key": self.key,
            "n_mentions": self.n_mentions,
            "within": self.within,
            "capture": self.capture,
        }


@dataclass(frozen=True)
class Merge:
    """A cluster holding two or more relations as components."""

    cluster_id: int
    relations: tuple[str, ...]
    shares: tuple[KeyShare, ...]


@dataclass(frozen=True)
class Split:
    """A class spread over two or more clusters."""

    key: str
    cluster_ids: tuple[int, ...]
    shares: tuple[KeyShare, ...]


@dataclass(frozen=True)
class DirectionMixing:
    """A cluster holding both directions of one relation as components."""

    cluster_id: int
    relation: str
    shares: tuple[KeyShare, ...]


@dataclass(frozen=True)
class PolarityViolation:
    """A merge joining two relations of opposite polarity."""

    cluster_id: int
    relations: tuple[str, str]


@dataclass(frozen=True)
class RevisionReport:
    """Revision events of one clustering.

    ``direction_mixing`` is ``None`` when no direction was given, and
    ``polarity_violations`` is ``None`` when no polarity pairs were given: unavailable,
    not zero.
    """

    n_rows: int
    n_noise: int
    n_clusters: int
    merges: tuple[Merge, ...]
    splits: tuple[Split, ...]
    direction_mixing: tuple[DirectionMixing, ...] | None
    polarity_violations: tuple[PolarityViolation, ...] | None

    def counts(self) -> dict[str, int | None]:
        """Event counts; ``None`` marks a count that could not be computed."""
        return {
            "n_rows": self.n_rows,
            "n_noise": self.n_noise,
            "n_clusters": self.n_clusters,
            "n_merges": len(self.merges),
            "n_merged_relations": len(
                {r for merge in self.merges for r in merge.relations}
            ),
            "n_splits": len(self.splits),
            "n_direction_mixing": (
                None if self.direction_mixing is None else len(self.direction_mixing)
            ),
            "n_polarity_violations": (
                None
                if self.polarity_violations is None
                else len(self.polarity_violations)
            ),
        }

    def events(self) -> list[dict[str, Any]]:
        """One flat record per event: ``kind``, clusters, keys, and the shares."""
        records: list[dict[str, Any]] = []
        for merge in self.merges:
            records.append(
                _event("merge", (merge.cluster_id,), merge.relations, merge.shares)
            )
        for split in self.splits:
            records.append(
                _event("split", split.cluster_ids, (split.key,), split.shares)
            )
        for mixing in self.direction_mixing or ():
            records.append(
                _event(
                    "direction_mixing",
                    (mixing.cluster_id,),
                    (mixing.relation,),
                    mixing.shares,
                )
            )
        for violation in self.polarity_violations or ():
            records.append(
                _event(
                    "polarity_violation",
                    (violation.cluster_id,),
                    violation.relations,
                    (),
                )
            )
        return records


def _event(
    kind: str,
    cluster_ids: Sequence[int],
    keys: Sequence[str],
    shares: Sequence[KeyShare],
) -> dict[str, Any]:
    return {
        "kind": kind,
        "cluster_ids": ";".join(str(c) for c in cluster_ids),
        "keys": ";".join(keys),
        "shares": ";".join(
            f"{s.cluster_id}:{s.key}:{s.n_mentions}:{s.within:.3f}:{s.capture:.3f}"
            for s in shares
        ),
    }


def key_shares(clusters: Iterable[int], keys: Iterable[str]) -> list[KeyShare]:
    """Every (emergent cluster, key) cell with its count and both shares.

    Args:
        clusters: Cluster id per mention; noise (``-1``) rows are dropped.
        keys: Key per mention, aligned with ``clusters``.
    """
    counts = Counter(
        (int(cluster), str(key)) for cluster, key in zip(clusters, keys, strict=True)
    )
    return shares_from_counts(counts)


def shares_from_counts(counts: Mapping[tuple[int, str], int]) -> list[KeyShare]:
    """:func:`key_shares` from mention counts per ``(cluster, key)`` cell.

    For producers that keep counts, not mentions (a fitted catalog). Noise cells and
    empty cells are dropped before the shares are taken.
    """
    if any(int(n) < 0 for n in counts.values()):
        raise ValueError("mention counts must be non-negative")
    cells = {
        (int(cluster), str(key)): int(n)
        for (cluster, key), n in counts.items()
        if int(cluster) != HDBSCAN_NOISE_CLUSTER_ID and int(n) > 0
    }
    cluster_total: dict[int, int] = {}
    key_total: dict[str, int] = {}
    for (cluster, key), n in cells.items():
        cluster_total[cluster] = cluster_total.get(cluster, 0) + n
        key_total[key] = key_total.get(key, 0) + n
    return [
        KeyShare(
            cluster_id=cluster,
            key=key,
            n_mentions=n,
            within=float(n) / float(cluster_total[cluster]),
            capture=float(n) / float(key_total[key]),
        )
        for (cluster, key), n in sorted(cells.items())
    ]


def _is_component(share: KeyShare, thresholds: RevisionThresholds) -> bool:
    return (
        share.n_mentions >= thresholds.min_mentions
        and share.within >= thresholds.min_within
        and share.capture >= thresholds.min_capture
    )


def _is_split_piece(share: KeyShare, thresholds: RevisionThresholds) -> bool:
    return (
        share.n_mentions >= thresholds.min_mentions
        and share.capture >= thresholds.min_capture
    )


def find_merges(
    clusters: Sequence[int],
    relations: Sequence[str],
    thresholds: RevisionThresholds,
) -> tuple[Merge, ...]:
    """Clusters holding two or more relations as components."""
    return merges_from_shares(key_shares(clusters, relations), thresholds)


def merges_from_shares(
    shares: Iterable[KeyShare], thresholds: RevisionThresholds
) -> tuple[Merge, ...]:
    """:func:`find_merges` over precomputed relation shares."""
    by_cluster: dict[int, list[KeyShare]] = {}
    for share in shares:
        if _is_component(share, thresholds):
            by_cluster.setdefault(share.cluster_id, []).append(share)
    return tuple(
        Merge(
            cluster_id=cid,
            relations=tuple(sorted(s.key for s in shares)),
            shares=tuple(sorted(shares, key=lambda s: (-s.n_mentions, s.key))),
        )
        for cid, shares in sorted(by_cluster.items())
        if len(shares) >= 2
    )


def find_splits(
    clusters: Sequence[int],
    class_keys: Sequence[str],
    thresholds: RevisionThresholds,
) -> tuple[Split, ...]:
    """Classes spread over two or more clusters (mention and capture floors only)."""
    return splits_from_shares(key_shares(clusters, class_keys), thresholds)


def splits_from_shares(
    shares: Iterable[KeyShare], thresholds: RevisionThresholds
) -> tuple[Split, ...]:
    """:func:`find_splits` over precomputed class shares."""
    by_key: dict[str, list[KeyShare]] = {}
    for share in shares:
        if _is_split_piece(share, thresholds):
            by_key.setdefault(share.key, []).append(share)
    return tuple(
        Split(
            key=key,
            cluster_ids=tuple(sorted(s.cluster_id for s in shares)),
            shares=tuple(sorted(shares, key=lambda s: s.cluster_id)),
        )
        for key, shares in sorted(by_key.items())
        if len(shares) >= 2
    )


_DIRECTION_SEPARATOR = "\x1f"


def find_direction_mixing(
    clusters: Sequence[int],
    relations: Sequence[str],
    directions: Sequence[str],
    thresholds: RevisionThresholds,
) -> tuple[DirectionMixing, ...]:
    """Clusters where one relation's ``forward`` and ``inverse`` mentions are both components.

    Shares are measured per ``(relation, direction)`` key. ``symmetric`` mentions have
    no orientation and never mix.
    """
    keys = [
        f"{relation}{_DIRECTION_SEPARATOR}{direction}"
        for relation, direction in zip(relations, directions, strict=True)
    ]
    found: dict[tuple[int, str], dict[str, KeyShare]] = {}
    for share in key_shares(clusters, keys):
        relation, direction = share.key.split(_DIRECTION_SEPARATOR, 1)
        if direction == DIRECTION_SYMMETRIC or not _is_component(share, thresholds):
            continue
        found.setdefault((share.cluster_id, relation), {})[direction] = share
    out: list[DirectionMixing] = []
    for (cid, relation), by_direction in sorted(found.items()):
        if DIRECTION_FORWARD in by_direction and DIRECTION_INVERSE in by_direction:
            out.append(
                DirectionMixing(
                    cluster_id=cid,
                    relation=relation,
                    shares=tuple(
                        _readable(by_direction[d], relation, d)
                        for d in (DIRECTION_FORWARD, DIRECTION_INVERSE)
                    ),
                )
            )
    return tuple(out)


def _readable(share: KeyShare, relation: str, direction: str) -> KeyShare:
    return KeyShare(
        cluster_id=share.cluster_id,
        key=class_key(relation, direction, "reldir", label=relation),
        n_mentions=share.n_mentions,
        within=share.within,
        capture=share.capture,
    )


def find_polarity_violations(
    merges: Sequence[Merge], polarity_pairs: PolarityPairs
) -> tuple[PolarityViolation, ...]:
    """Merges joining two relations declared of opposite polarity."""
    out: list[PolarityViolation] = []
    for merge in merges:
        members = merge.relations
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if frozenset((a, b)) in polarity_pairs:
                    out.append(
                        PolarityViolation(cluster_id=merge.cluster_id, relations=(a, b))
                    )
    return tuple(out)


def normalize_directions(directions: Iterable[object]) -> list[str]:
    """Matcher directions as ``forward`` / ``inverse`` / ``symmetric``.

    A missing value (a lexical, non-verb match) reads the label's own way, so it counts
    as ``forward``, as :func:`pelinker.kb.classes.relation_direction` does.
    """
    out: list[str] = []
    for direction in directions:
        if direction in (DIRECTION_INVERSE, DIRECTION_SYMMETRIC):
            out.append(str(direction))
        else:
            out.append(DIRECTION_FORWARD)
    return out


def relations_and_directions(
    frame: pd.DataFrame,
    *,
    entity_column: str = "entity",
    direction_column: str = "direction",
) -> tuple[list[str], list[str] | None]:
    """Relation and direction per mention row.

    Uses the class-view columns (:func:`pelinker.kb.classes.add_view_columns`) when
    present: canonical relation, direction relative to it. Otherwise the matched label
    is the relation and the matcher's direction column, if any, the direction.
    Directions are ``None`` when neither is present.
    """
    if RELATION_COLUMN in frame.columns and RELATION_DIRECTION_COLUMN in frame.columns:
        return (
            frame[RELATION_COLUMN].astype(str).tolist(),
            frame[RELATION_DIRECTION_COLUMN].astype(str).tolist(),
        )
    relations = frame[entity_column].astype(str).tolist()
    if direction_column not in frame.columns:
        return relations, None
    raw = [None if pd.isna(d) else d for d in frame[direction_column]]
    return relations, normalize_directions(raw)


def analyze_revision(
    clusters: Sequence[int],
    relations: Sequence[str],
    *,
    directions: Sequence[str] | None = None,
    thresholds: RevisionThresholds | None = None,
    polarity_pairs: PolarityPairs | None = None,
) -> RevisionReport:
    """Merges, splits, direction mixing and polarity violations of one clustering.

    Args:
        clusters: HDBSCAN cluster id per mention (``-1`` is noise).
        relations: KB relation per mention.
        directions: Direction of each mention relative to its relation; ``None`` makes
            direction mixing unavailable and splits count per relation.
        thresholds: Component floors; defaults to :class:`RevisionThresholds`.
        polarity_pairs: Opposite-polarity relation pairs; ``None`` makes polarity
            violations unavailable.
    """
    if len(clusters) != len(relations):
        raise ValueError("clusters and relations must have the same length")
    if directions is not None and len(directions) != len(relations):
        raise ValueError("directions must align with relations")
    thresholds = thresholds or RevisionThresholds()
    cluster_ids = [int(c) for c in clusters]
    emergent = {c for c in cluster_ids if c != HDBSCAN_NOISE_CLUSTER_ID}

    merges = find_merges(cluster_ids, relations, thresholds)
    if directions is None:
        split_keys = [str(r) for r in relations]
        mixing = None
    else:
        split_keys = [
            class_key(str(r), str(d), "reldir", label=str(r))
            for r, d in zip(relations, directions, strict=True)
        ]
        mixing = find_direction_mixing(cluster_ids, relations, directions, thresholds)
    splits = find_splits(cluster_ids, split_keys, thresholds)
    violations = (
        None
        if polarity_pairs is None
        else find_polarity_violations(merges, polarity_pairs)
    )
    return RevisionReport(
        n_rows=len(cluster_ids),
        n_noise=sum(1 for c in cluster_ids if c == HDBSCAN_NOISE_CLUSTER_ID),
        n_clusters=len(emergent),
        merges=merges,
        splits=splits,
        direction_mixing=mixing,
        polarity_violations=violations,
    )


def polarity_pairs_from_frame(
    frame: pd.DataFrame, *, canonical_label: Mapping[str, str] | None = None
) -> PolarityPairs:
    """Opposite-polarity pairs from a table with ``label`` and ``opposite_label`` columns.

    Labels are folded onto their canonical relation when ``canonical_label`` is given
    (:attr:`pelinker.kb.classes.KbClasses.canonical_label`), so the pairs compare with
    the relations of a class view. A pair that folds onto one relation is dropped.
    """
    missing = [
        c
        for c in (POLARITY_LABEL_COLUMN, POLARITY_OPPOSITE_COLUMN)
        if c not in frame.columns
    ]
    if missing:
        raise ValueError(f"polarity table is missing columns {missing}")
    fold = canonical_label or {}
    pairs: set[frozenset[str]] = set()
    for a, b in zip(frame[POLARITY_LABEL_COLUMN], frame[POLARITY_OPPOSITE_COLUMN]):
        if pd.isna(a) or pd.isna(b):
            continue
        left = fold.get(str(a).strip(), str(a).strip())
        right = fold.get(str(b).strip(), str(b).strip())
        if left != right:
            pairs.add(frozenset((left, right)))
    return frozenset(pairs)


def load_polarity_pairs(
    path: str | pathlib.Path, *, classes: KbClasses | None = None
) -> PolarityPairs:
    """:func:`polarity_pairs_from_frame` on a CSV file."""
    return polarity_pairs_from_frame(
        pd.read_csv(path),
        canonical_label=None if classes is None else classes.canonical_label,
    )


ProposalKind = Literal["merge", "split"]


@dataclass(frozen=True)
class ProposalPersistence:
    """How many stability draws one proposal of the reference draw recurs in.

    Attributes:
        kind: ``merge`` (a pair of relations) or ``split`` (one class).
        keys: The two relations of a merge, sorted; the one class key of a split.
        reference_cluster_ids: Reference-draw clusters the proposal was found in.
        draws: Draw indices the proposal occurs in, the reference draw included.
        n_draws: Draws compared, the reference draw included.
        min_draws: Occurrences a persistent proposal needs.
    """

    kind: ProposalKind
    keys: tuple[str, ...]
    reference_cluster_ids: tuple[int, ...]
    draws: tuple[int, ...]
    n_draws: int
    min_draws: int

    @property
    def n_occurrences(self) -> int:
        return len(self.draws)

    @property
    def persistent(self) -> bool:
        return self.n_occurrences >= self.min_draws

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "keys": ";".join(self.keys),
            "reference_cluster_ids": ";".join(
                str(c) for c in self.reference_cluster_ids
            ),
            "draws": ";".join(str(d) for d in self.draws),
            "n_occurrences": self.n_occurrences,
            "n_draws": self.n_draws,
            "min_draws": self.min_draws,
            "persistent": self.persistent,
        }


def _matched_clusters(matching: PairMatching, floor: float) -> dict[int, int]:
    """Reference cluster → its match in the other draw, at or above ``floor``."""
    return {a: b for a, b, j in matching.matches if j >= floor}


def _merge_pairs(report: RevisionReport) -> dict[tuple[str, str], set[int]]:
    """Every pair of relations two components of one merge form → those clusters."""
    pairs: dict[tuple[str, str], set[int]] = {}
    for merge in report.merges:
        members = merge.relations
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                pairs.setdefault((a, b), set()).add(merge.cluster_id)
    return pairs


def persistent_proposals(
    per_draw: Sequence[RevisionReport],
    matchings: Mapping[int, PairMatching],
    *,
    reference_index: int = 0,
    jaccard_floor: float = 0.5,
    min_draws: int = 4,
) -> tuple[ProposalPersistence, ...]:
    """Count the stability draws each merge and split of the reference draw recurs in.

    A merge of relations ``{A, B}`` in reference cluster ``c`` occurs in draw ``j``
    when the cluster of ``j`` matched to ``c`` at or above ``jaccard_floor`` is a merge
    holding both ``A`` and ``B`` as components. A split of class ``K`` over reference
    clusters ``S`` occurs in draw ``j`` when ``j`` splits ``K`` over at least two
    clusters matched to clusters of ``S``. Both use the events of
    :func:`analyze_revision` as they are, so one definition of a merge and a split holds
    in every draw. The reference draw counts as an occurrence; proposals found only in
    other draws are not reported.

    Args:
        per_draw: :func:`analyze_revision` of each draw, all under the same thresholds.
        matchings: Draw index → :func:`pelinker.clustering.stability.match_two_draws`
            of the reference draw (side ``a``) against that draw, for every other draw.
        reference_index: Draw whose proposals are counted.
        jaccard_floor: Overlap at or above which two clusters are the same cluster.
        min_draws: Occurrences, reference included, a persistent proposal needs.

    Returns:
        Merges by pair, then splits by class key.
    """
    n = len(per_draw)
    if not 0 <= reference_index < n:
        raise ValueError(f"reference_index {reference_index} is not a draw of {n}")
    expected = set(range(n)) - {reference_index}
    if set(matchings) != expected:
        raise ValueError(
            f"matchings must cover every draw but the reference: expected "
            f"{sorted(expected)}, got {sorted(matchings)}"
        )
    if not 1 <= min_draws <= n:
        raise ValueError(f"min_draws must be in [1, {n}], got {min_draws}")
    if not 0.0 < jaccard_floor <= 1.0:
        raise ValueError(f"jaccard_floor must be in (0, 1], got {jaccard_floor}")

    reference = per_draw[reference_index]
    matched = {
        j: _matched_clusters(matching, jaccard_floor)
        for j, matching in matchings.items()
    }
    merge_pairs = {j: _merge_pairs(per_draw[j]) for j in expected}
    split_clusters = {
        j: {s.key: set(s.cluster_ids) for s in per_draw[j].splits} for j in expected
    }

    out: list[ProposalPersistence] = []
    for pair, clusters in sorted(_merge_pairs(reference).items()):
        draws = [reference_index]
        for j in sorted(expected):
            targets = {matched[j][c] for c in clusters if c in matched[j]}
            if targets & merge_pairs[j].get(pair, set()):
                draws.append(j)
        out.append(
            ProposalPersistence(
                kind="merge",
                keys=pair,
                reference_cluster_ids=tuple(sorted(clusters)),
                draws=tuple(sorted(draws)),
                n_draws=n,
                min_draws=min_draws,
            )
        )
    for split in reference.splits:
        draws = [reference_index]
        for j in sorted(expected):
            targets = {matched[j][c] for c in split.cluster_ids if c in matched[j]}
            if len(targets & split_clusters[j].get(split.key, set())) >= 2:
                draws.append(j)
        out.append(
            ProposalPersistence(
                kind="split",
                keys=(split.key,),
                reference_cluster_ids=split.cluster_ids,
                draws=tuple(sorted(draws)),
                n_draws=n,
                min_draws=min_draws,
            )
        )
    return tuple(out)


EXEMPLAR_RANK_COLUMN = "exemplar_rank"
EXEMPLAR_SAMPLING_COLUMN = "sampling"
SAMPLING_UNIFORM = "uniform"
DEFAULT_SCORE_COLUMN = "cluster_score"


def _exemplar_rng(seed: int, cluster: int | None, entity: str) -> np.random.Generator:
    text = f"{seed}\x1f{cluster}\x1f{entity}"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def sample_exemplars(
    assignments: pd.DataFrame,
    cluster: int | None,
    entity: str,
    k: int = 10,
    *,
    stratify_by: str = DEFAULT_SCORE_COLUMN,
    entity_column: str = "entity",
    cluster_column: str = "cluster",
    seed: int = 0,
) -> pd.DataFrame:
    """Up to ``k`` mentions of ``entity`` in ``cluster``, spread over a per-mention score.

    With a ``stratify_by`` column, the candidates are ranked by score (highest first),
    cut into ``k`` strata of equal size, and one mention is drawn per stratum, so the
    exemplars run from a cluster's core to its edge. Without that column the draw is
    uniform. Every returned row says which in :data:`EXEMPLAR_SAMPLING_COLUMN`
    (``stratified:<column>`` or ``uniform``) and carries its order in
    :data:`EXEMPLAR_RANK_COLUMN`. All candidates are returned when there are at most
    ``k``. The draw is fixed by the seed, the cluster and the entity.

    Args:
        assignments: Mention rows.
        cluster: The cluster to draw from; ``None`` draws from every row of the entity.
        entity: Value of ``entity_column`` to draw.
        k: Exemplars wanted.
        stratify_by: Per-mention score column (cluster membership score).
        entity_column: Column holding the entity (a label, a relation, a class key).
        cluster_column: Column holding the cluster.
        seed: Fixes the draw.

    Raises:
        ValueError: ``k`` below 1, a missing column, or a candidate with no score.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if entity_column not in assignments.columns:
        raise ValueError(f"assignments have no {entity_column!r} column")
    mask = assignments[entity_column].astype(str) == str(entity)
    if cluster is not None:
        if cluster_column not in assignments.columns:
            raise ValueError(f"assignments have no {cluster_column!r} column")
        mask &= assignments[cluster_column].astype(int) == int(cluster)
    candidates = assignments.loc[mask].reset_index(drop=True)
    rng = _exemplar_rng(seed, cluster, str(entity))
    stratified = stratify_by in assignments.columns
    if stratified:
        scores = pd.to_numeric(candidates[stratify_by], errors="coerce")
        if scores.isna().any():
            raise ValueError(
                f"{int(scores.isna().sum())} candidate mentions have no {stratify_by!r}"
            )
        order = np.argsort(-scores.to_numpy(dtype=float), kind="stable")
        if len(order) <= k:
            picked = order
        else:
            picked = np.array(
                [int(rng.choice(stratum)) for stratum in np.array_split(order, k)]
            )
        sampling = f"stratified:{stratify_by}"
    else:
        positions = np.arange(len(candidates))
        picked = (
            positions
            if len(positions) <= k
            else rng.choice(positions, size=k, replace=False)
        )
        sampling = SAMPLING_UNIFORM
    out = candidates.iloc[list(picked)].reset_index(drop=True)
    return out.assign(
        **{
            EXEMPLAR_RANK_COLUMN: np.arange(len(out)),
            EXEMPLAR_SAMPLING_COLUMN: sampling,
        }
    )
