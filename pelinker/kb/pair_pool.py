"""Pooled candidate relation pairs for blind human adjudication.

Several sources each propose pairs of KB relations that may name one relation: a linker's
clusters at a few curve points, clustering baselines, a merge of KB labels, relations whose
labels share a lemma, pairs two annotators disagreed on, and random pairs as a control.
The pool is the union of their proposals. Each pair records every source that proposes it,
so a source's recall can be scored against the whole pool, and is assigned to a ``dev`` or
a ``report`` half: thresholds are tuned on ``dev`` and reported on ``report``.

Inputs are plain types, so any producer can feed the pool:

- **Pairs**: an iterable of ``(relation, relation)`` tuples. Order within a tuple does not
  matter; a pair is stored canonically as ``(min, max)``.
- **Grouping**: relation → group, a ``Mapping`` or a ``pandas.Series`` indexed by relation
  (a KB-label merge, a baseline's per-relation cluster). :func:`pairs_from_grouping` pairs
  every two relations of a group.
- **Assignments**: one ``(relation, group)`` per mention, as two aligned iterables (a
  clustering's labels next to the mentions' weak labels). :func:`pairs_from_assignments`
  pairs two relations when each is a component of a common group: at least
  ``min_share`` of the relation's grouped mentions fall in it (capture), and optionally
  it holds at least ``min_within`` of the group and ``min_mentions`` mentions there.

Groups listed in ``ignore_groups`` (default ``-1``, HDBSCAN's noise label) and missing
groups (``None``, NaN) form no pairs.

**Blindness.** :func:`export_pool` writes two files. The adjudication sheet carries the pair,
optional labels and descriptions, and empty ``verdict`` / ``note`` columns; its pair ids
and row order depend on the pair and the seed only, so nothing in it reveals which source
proposed a pair or which half it is in. The key file carries the sources and halves.

**Determinism.** Halves, the per-source draw under ``max_per_source``, random pairs and the
sheet's row order are each a hash of the seed and the pair: stable per pair and
independent of input order. Halves are balanced in expectation, not exactly.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import defaultdict
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

Pair = tuple[str, str]
Half = Literal["dev", "report"]

NOISE_GROUPS: tuple[Hashable, ...] = (-1,)
"""Groups that form no pairs by default: HDBSCAN's noise label."""

SOURCE_SEPARATOR = "|"
"""Joins source tags in the key file."""

VERDICT_COLUMNS = ("verdict", "note")


def canonical_pair(a: str, b: str) -> Pair:
    """The unordered pair ``{a, b}`` as ``(min, max)``; a relation never pairs with itself."""
    a, b = str(a), str(b)
    if a == b:
        raise ValueError(f"a pair needs two distinct relations, got {a!r} twice")
    return (a, b) if a < b else (b, a)


def _unit(seed: int, *parts: str) -> float:
    """A uniform number in [0, 1) fixed by the seed and the parts."""
    text = "\x1f".join([str(seed), *parts])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _is_missing(group: Hashable) -> bool:
    return group is None or (isinstance(group, float) and math.isnan(group))


def _pairs_within(members: Iterable[str]) -> set[Pair]:
    ordered = sorted(set(members))
    return {canonical_pair(a, b) for a, b in itertools.combinations(ordered, 2)}


def pairs_from_grouping(
    grouping: Mapping[str, Hashable] | pd.Series,
    *,
    ignore_groups: Iterable[Hashable] = NOISE_GROUPS,
) -> set[Pair]:
    """Every two relations that share a group.

    Args:
        grouping: relation → group.
        ignore_groups: groups that form no pairs.

    Returns:
        Canonical pairs.
    """
    ignored = set(ignore_groups)
    members: dict[Hashable, set[str]] = defaultdict(set)
    for relation, group in grouping.items():
        if _is_missing(group) or group in ignored:
            continue
        members[group].add(str(relation))
    pairs: set[Pair] = set()
    for group_members in members.values():
        pairs |= _pairs_within(group_members)
    return pairs


def pairs_from_assignments(
    relations: Iterable[str],
    groups: Iterable[Hashable],
    *,
    min_share: float,
    min_within: float = 0.0,
    min_mentions: int = 1,
    ignore_groups: Iterable[Hashable] = NOISE_GROUPS,
) -> set[Pair]:
    """Relations that are components of a common group, paired.

    Shares count grouped mentions only: mentions in an ignored or missing group are left
    out of every denominator.

    Args:
        relations: the relation of each mention.
        groups: the group of each mention, aligned with ``relations``.
        min_share: in (0, 1]; the group's share of the relation's grouped mentions.
        min_within: in [0, 1]; the relation's share of the group's mentions.
        min_mentions: the relation's mentions in the group.
        ignore_groups: groups that form no pairs.

    Returns:
        Canonical pairs.
    """
    if not 0.0 < min_share <= 1.0:
        raise ValueError(f"min_share must be in (0, 1], got {min_share}")
    if not 0.0 <= min_within <= 1.0:
        raise ValueError(f"min_within must be in [0, 1], got {min_within}")
    ignored = set(ignore_groups)
    totals: dict[str, int] = defaultdict(int)
    counts: dict[Hashable, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for relation, group in zip(relations, groups, strict=True):
        if _is_missing(group) or group in ignored:
            continue
        relation = str(relation)
        totals[relation] += 1
        counts[group][relation] += 1
    pairs: set[Pair] = set()
    for by_relation in counts.values():
        size = sum(by_relation.values())
        kept = [
            r
            for r, n in by_relation.items()
            if n >= min_mentions
            and n / totals[r] >= min_share
            and n / size >= min_within
        ]
        pairs |= _pairs_within(kept)
    return pairs


def random_pairs(relations: Iterable[str], n: int, *, seed: int) -> set[Pair]:
    """``n`` pairs drawn uniformly from all pairs of ``relations`` (all, if fewer exist).

    The draw ranks every pair by a hash of the seed and the pair, so it does not depend on
    the order of ``relations``.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    candidates = _pairs_within(str(r) for r in relations)
    ranked = sorted(candidates, key=lambda p: (_unit(seed, "random", *p), p))
    return set(ranked[:n])


def assign_half(pair: Pair, *, seed: int, dev_share: float = 0.5) -> Half:
    """``dev`` or ``report`` for a pair, fixed by the seed and the pair alone."""
    a, b = canonical_pair(*pair)
    return "dev" if _unit(seed, "half", a, b) < dev_share else "report"


def pair_id(pair: Pair) -> str:
    """A stable id of the pair, independent of seed and sources."""
    a, b = canonical_pair(*pair)
    return "p" + hashlib.sha256(f"{a}\x1f{b}".encode("utf-8")).hexdigest()[:10]


@dataclass(frozen=True)
class PooledPair:
    """One candidate pair of the pool."""

    a: str
    b: str
    sources: frozenset[str]
    """Every source that proposes the pair."""
    drawn_by: frozenset[str]
    """Sources whose draw put the pair in the pool; equals ``sources`` without a cap."""
    half: Half
    inclusion_probability: float
    """Chance the pair enters the pool under independent per-source draws; 1 uncapped."""

    @property
    def pair(self) -> Pair:
        return (self.a, self.b)


def build_pool(
    sources: Mapping[str, Iterable[Pair]],
    *,
    seed: int,
    max_per_source: int | None = None,
    dev_share: float = 0.5,
) -> list[PooledPair]:
    """Union the sources' proposals into one deduplicated pool.

    Args:
        sources: source tag → proposed pairs. Build pairs from a partition with
            :func:`pairs_from_grouping` or :func:`pairs_from_assignments`.
        seed: fixes halves and per-source draws.
        max_per_source: draw at most this many pairs from each source, by a seeded hash
            rank; ``None`` keeps every proposal. A drawn pair still lists every source
            that proposes it.
        dev_share: expected fraction of pairs in the ``dev`` half.

    Returns:
        The pool, sorted by pair.
    """
    if max_per_source is not None and max_per_source < 0:
        raise ValueError(f"max_per_source must be non-negative, got {max_per_source}")
    proposed: dict[str, set[Pair]] = {}
    for tag, pairs in sources.items():
        if not tag:
            raise ValueError("a source needs a non-empty tag")
        proposed[tag] = {canonical_pair(a, b) for a, b in pairs}

    proposers: dict[Pair, set[str]] = defaultdict(set)
    drawers: dict[Pair, set[str]] = defaultdict(set)
    draw_rate: dict[str, float] = {}
    for tag, pairs in proposed.items():
        for pair in pairs:
            proposers[pair].add(tag)
        if max_per_source is None or len(pairs) <= max_per_source:
            drawn = pairs
            draw_rate[tag] = 1.0
        else:
            ranked = sorted(pairs, key=lambda p: (_unit(seed, "draw", tag, *p), p))
            drawn = set(ranked[:max_per_source])
            draw_rate[tag] = max_per_source / len(pairs)
        for pair in drawn:
            drawers[pair].add(tag)

    pool = []
    for pair in sorted(drawers):
        missed = math.prod(1.0 - draw_rate[tag] for tag in proposers[pair])
        pool.append(
            PooledPair(
                a=pair[0],
                b=pair[1],
                sources=frozenset(proposers[pair]),
                drawn_by=frozenset(drawers[pair]),
                half=assign_half(pair, seed=seed, dev_share=dev_share),
                inclusion_probability=1.0 - missed,
            )
        )
    return pool


def adjudication_sheet(
    pool: Iterable[PooledPair],
    *,
    seed: int,
    labels: Mapping[str, str] | None = None,
    descriptions: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """The blind sheet: pair id, relations, optional labels and descriptions, verdict.

    Rows are in a seeded hash order of the pair, so neither order nor content depends on
    the sources or the half.
    """
    pairs = sorted((p.pair for p in pool), key=lambda p: (_unit(seed, "order", *p), p))
    rows = []
    for a, b in pairs:
        row: dict[str, str] = {
            "pair_id": pair_id((a, b)),
            "relation_a": a,
            "relation_b": b,
        }
        if labels is not None:
            row["label_a"] = labels.get(a, "")
            row["label_b"] = labels.get(b, "")
        if descriptions is not None:
            row["description_a"] = descriptions.get(a, "")
            row["description_b"] = descriptions.get(b, "")
        row.update(dict.fromkeys(VERDICT_COLUMNS, ""))
        rows.append(row)
    columns = ["pair_id", "relation_a", "relation_b"]
    if labels is not None:
        columns += ["label_a", "label_b"]
    if descriptions is not None:
        columns += ["description_a", "description_b"]
    return pd.DataFrame(rows, columns=[*columns, *VERDICT_COLUMNS])


def key_table(pool: Iterable[PooledPair]) -> pd.DataFrame:
    """The key: pair id, relations, half, sources, drawing sources, inclusion probability."""
    rows = [
        {
            "pair_id": pair_id(p.pair),
            "relation_a": p.a,
            "relation_b": p.b,
            "half": p.half,
            "sources": SOURCE_SEPARATOR.join(sorted(p.sources)),
            "drawn_by": SOURCE_SEPARATOR.join(sorted(p.drawn_by)),
            "inclusion_probability": p.inclusion_probability,
        }
        for p in sorted(pool, key=lambda p: p.pair)
    ]
    columns = [
        "pair_id",
        "relation_a",
        "relation_b",
        "half",
        "sources",
        "drawn_by",
        "inclusion_probability",
    ]
    return pd.DataFrame(rows, columns=columns)


def export_pool(
    pool: Iterable[PooledPair],
    sheet_path: str | Path,
    key_path: str | Path,
    *,
    seed: int,
    labels: Mapping[str, str] | None = None,
    descriptions: Mapping[str, str] | None = None,
) -> None:
    """Write the blind adjudication sheet and, separately, its key, as CSV.

    The two paths must differ, so the key never overwrites the sheet.
    """
    if Path(sheet_path).resolve() == Path(key_path).resolve():
        raise ValueError("the sheet and the key need different paths")
    pool = list(pool)
    sheet = adjudication_sheet(
        pool, seed=seed, labels=labels, descriptions=descriptions
    )
    sheet.to_csv(sheet_path, index=False)
    key_table(pool).to_csv(key_path, index=False)
