"""Draw the candidate pool of relation pairs, and the split candidates, for blind adjudication.

Each source proposes pairs of canonical KB relations that may name one relation; the pool
is their union (:func:`pelinker.kb.pair_pool.build_pool`), and a pair keeps the tag of
every source that proposes it. Every id is a canonical KB id: a converse-member id folds
onto its canonical member first, and a pair that folds onto one relation is dropped.

Sources (tags):

- ``pelinker_mcs<N>`` — every ``persistent`` merge of ``--persistence``
  (``run/analysis/revision_persistence.py``'s ``persistence_proposals.csv``) at
  ``min_cluster_size`` N, one source per N. Its keys are canonical relation labels; each
  is mapped to the id of the canonical KB entry carrying it, and a label no canonical
  entry carries is refused.
- the clustering baselines of ``run/eval/run_baselines.py`` (``kmeans_umap_k<n>``,
  ``kmeans_pca_k<n>``, ``agglomerative_pca_k<n>``, … named as it names them), fitted
  exactly as it fits them, from ``--model-path`` and ``--embeddings``: two relations pair
  when both are components of one cluster over the training mentions' canonical
  relations, under the component floors of the revision tooling (``--min-within``,
  ``--min-capture``, ``--min-mentions``).
- ``kb_label_merge`` — every two relations of one group of the KB label merge.
- ``shared_lemma`` — two canonical relations whose labels share a content lemma. A
  label's content lemmas are the lowercased spaCy lemmas (``--nlp-model``) of its tokens
  that are not punctuation, whitespace, adpositions (``pos == ADP``, the prepositions) or
  spaCy stop words; a label with none pairs with nothing.
- ``annotator_confusion`` — the two ids LLM annotators A and B gave one span, where they
  differ in canonical space. Spans are aligned as ``run/eval/gold_review_sheet.py``
  aligns them for κ (greedy overlap per document, documents both annotated); a span only
  one annotator marked forms no pair.
- ``random`` — ``--n-random`` pairs of the KB's canonical relations, a control.

**Scope.** The pool holds only relations the linker is fitted on: a KB label with at least
``--min-mentions-per-entity`` mentions in ``--embeddings`` (the fit's rare filter), folded
to canonical space. Every source's pairs are cut to that scope before the draw, and
``random`` draws from it, so each side of a pair has mentions to show.

At most ``--max-per-source`` pairs are drawn from each source by a seeded hash; halves
(``dev`` / ``report``) are assigned per pair by the seed alone.

**Split candidates.** The persistent splits of ``--persistence`` (class keys
``<relation label>|<direction>``, or a symmetric relation's label alone) are ranked by the
number of ``min_cluster_size`` values at which each is persistent, ties broken by a
seeded hash of the class key. Walking that ranking, a class is taken unless its relation
was already taken (``revision_sheet.py`` takes one split per relation), up to
``--n-splits``. Each is shown at the largest ``min_cluster_size`` at which it is
persistent, with that row's ``reference_cluster_ids``. Those are clusters of the
persistence run's **reference draw**, so the matching ``--split-labels`` of
``revision_sheet.py export`` is that draw's ``revision_grid_labels.parquet``.

Outputs, under ``--report-dir`` (refused when it exists and is not empty):

- ``pool.sheet.csv`` — the blind sheet (``pair_id``, ``relation_a``, ``relation_b``,
  ``label_a``, ``label_b``, ``verdict``, ``note``), the ``--pool-sheet`` of
  ``revision_sheet.py export``;
- ``pool.key.csv`` — the key (``pair_id``, relations, ``half``, ``sources``,
  ``drawn_by``, ``inclusion_probability``); never shown to an adjudicator;
- ``splits.csv`` — ``relation`` (canonical id), ``cluster_ids`` (``;``-joined),
  ``direction`` (empty for a symmetric relation), ``min_cluster_size``: the ``--splits``
  of ``revision_sheet.py export``;
- ``pool_sources.json`` — per source, pairs proposed (in scope), drawn (after the cap)
  and in the pool; the pool size; the relations in scope; the chosen split classes; the options. Names sources, so it is
  key-side.

Usage:

    uv run python run/eval/draw_pool.py \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --persistence <workdir>/revision-persistence/persistence_proposals.csv \
        --model-path <models>/<linker> \
        --embeddings <workdir>/<mentions>.parquet \
        --gold-a <workdir>/gold/gold.llm-a.json \
        --gold-b <workdir>/gold/gold.llm-b.json \
        --report-dir <workdir>/pool
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import pandas as pd
import pyarrow.parquet as pq

from pelinker.core.onto import NEGATIVE_LABEL, SimplifiedToken
from pelinker.core.paths import ExpandedPath
from pelinker.data.frames import drop_entities_with_few_mentions
from pelinker.eval.baselines import KbLabelMerge, MentionGrouping
from pelinker.eval.kb import canonical_id_map, canonical_kb
from pelinker.kb.classes import (
    CLASS_SEPARATOR,
    DIRECTION_FORWARD,
    DIRECTION_INVERSE,
)
from pelinker.kb.pair_pool import (
    Pair,
    _unit,
    build_pool,
    canonical_pair,
    export_pool,
    pairs_from_assignments,
    pairs_from_grouping,
    random_pairs,
)
from pelinker.kb.registry import kb_provenance

logger = logging.getLogger(__name__)

SHEET_NAME = "pool.sheet.csv"
KEY_NAME = "pool.key.csv"
SPLITS_NAME = "splits.csv"
SOURCES_NAME = "pool_sources.json"

MCS_COLUMN = "min_cluster_size"
PERSISTENCE_COLUMNS = (
    MCS_COLUMN,
    "kind",
    "keys",
    "reference_cluster_ids",
    "persistent",
)
SPLIT_COLUMNS = ("relation", "cluster_ids", "direction", MCS_COLUMN)
KEY_SEPARATOR = ";"

PELINKER_TAG = "pelinker_mcs{}"
SHARED_LEMMA_TAG = "shared_lemma"
ANNOTATOR_TAG = "annotator_confusion"
RANDOM_TAG = "random"
CLUSTER_METHODS = ("kmeans", "agglomerative")

_EXCLUDED_POS = frozenset({"PUNCT", "SPACE", "ADP"})
_DIRECTIONS = (DIRECTION_FORWARD, DIRECTION_INVERSE)


# --- ids ------------------------------------------------------------------------------


def canonical_ids_by_label(kb: pd.DataFrame) -> dict[str, str]:
    """Label of every canonical KB entry → its id (the ``relation`` of a class view)."""
    rows = canonical_kb(kb)
    return dict(
        zip(rows["label"].astype(str).str.strip(), rows["entity_id"].astype(str))
    )


def resolve_label(label: str, ids_by_label: Mapping[str, str], where: str) -> str:
    """The canonical id of a canonical relation label; any other label is refused."""
    try:
        return ids_by_label[label]
    except KeyError:
        raise ValueError(
            f"{where}: {label!r} is not the label of a canonical KB relation; pass the "
            "pairs KB the persistence run's mentions were labelled with"
        ) from None


def fitted_relations(
    entities: pd.Series,
    kb: pd.DataFrame,
    canonical: Mapping[str, str],
    *,
    min_mentions: int,
) -> frozenset[str]:
    """Canonical ids of the relations a fit with this rare filter trains on.

    A KB label is kept when it has at least ``min_mentions`` rows in ``entities`` (the
    fit's rule, per label), then folded onto its canonical relation.
    """
    frame = pd.DataFrame({"entity": entities.astype(str)})
    frame = frame.loc[frame["entity"] != NEGATIVE_LABEL]
    kept = drop_entities_with_few_mentions(frame, min_mentions)["entity"].unique()
    id_of_label = dict(zip(kb["label"].astype(str), kb["entity_id"].astype(str)))
    unknown = sorted(set(kept) - set(id_of_label))
    if unknown:
        raise ValueError(
            f"mention labels not in the KB: {unknown[:10]}; pass the KB the mentions "
            "were embedded with"
        )
    return frozenset(canonical[id_of_label[label]] for label in kept)


def in_scope(
    sources: Mapping[str, set[Pair]], relations: frozenset[str]
) -> dict[str, set[Pair]]:
    """Each source's pairs whose two relations are both in ``relations``."""
    return {
        tag: {p for p in pairs if p[0] in relations and p[1] in relations}
        for tag, pairs in sources.items()
    }


def fold_pairs(
    pairs: Iterable[tuple[str, str]], canonical: Mapping[str, str]
) -> set[Pair]:
    """Pairs of KB ids in canonical space; a pair folding onto one relation is dropped.

    Raises:
        ValueError: An id the KB does not hold.
    """
    out: set[Pair] = set()
    for a, b in pairs:
        for entity_id in (a, b):
            if entity_id not in canonical:
                raise ValueError(f"{entity_id!r} is not a KB entity_id")
        left, right = canonical[a], canonical[b]
        if left != right:
            out.add(canonical_pair(left, right))
    return out


# --- persistence: PELinker merges and split candidates --------------------------------


def read_persistence(path: str | Path) -> pd.DataFrame:
    """``persistence_proposals.csv``, refused without its columns or a boolean flag."""
    frame = pd.read_csv(path, dtype={"keys": str, "reference_cluster_ids": str})
    missing = [c for c in PERSISTENCE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if frame["persistent"].dtype != bool:
        raise ValueError(f"{path}: 'persistent' must be True/False")
    return frame


def pelinker_sources(
    persistence: pd.DataFrame, ids_by_label: Mapping[str, str]
) -> dict[str, set[Pair]]:
    """``pelinker_mcs<N>`` → the persistent merge pairs at that size, as canonical ids.

    Every size in the table has a source, empty when nothing at it persists.
    """
    sources: dict[str, set[Pair]] = {
        PELINKER_TAG.format(int(size)): set()
        for size in sorted(persistence[MCS_COLUMN].unique())
    }
    merges = persistence.loc[
        (persistence["kind"] == "merge") & persistence["persistent"]
    ]
    for size, keys in zip(merges[MCS_COLUMN], merges["keys"]):
        where = f"merge {keys!r} at {MCS_COLUMN} {int(size)}"
        labels = str(keys).split(KEY_SEPARATOR)
        if len(labels) != 2:
            raise ValueError(f"{where}: a merge names two relations")
        a, b = (resolve_label(label, ids_by_label, where) for label in labels)
        sources[PELINKER_TAG.format(int(size))].add(canonical_pair(a, b))
    return sources


@dataclass(frozen=True)
class SplitChoice:
    """One persistent split class, shown at one curve point."""

    class_key: str
    relation: str
    """Canonical KB id."""
    direction: str
    """``forward`` / ``inverse``; empty for a symmetric relation (a key with no direction)."""
    min_cluster_size: int
    cluster_ids: str
    """``;``-joined reference-draw clusters at ``min_cluster_size``."""
    n_curve_points: int

    def row(self) -> dict[str, Any]:
        return {
            "relation": self.relation,
            "cluster_ids": self.cluster_ids,
            "direction": self.direction,
            MCS_COLUMN: self.min_cluster_size,
        }


def parse_class_key(key: str) -> tuple[str, str]:
    """``(relation label, direction)`` of a split class key; direction empty if absent."""
    relation, sep, direction = key.rpartition(CLASS_SEPARATOR)
    if sep and direction in _DIRECTIONS:
        return relation, direction
    return key, ""


def choose_splits(
    persistence: pd.DataFrame,
    ids_by_label: Mapping[str, str],
    *,
    n_splits: int,
    seed: int,
) -> list[SplitChoice]:
    """The top ``n_splits`` persistent split classes, one per relation (module docstring)."""
    splits = persistence.loc[
        (persistence["kind"] == "split") & persistence["persistent"]
    ]
    by_key: dict[str, list[tuple[int, str]]] = {}
    for size, key, clusters in zip(
        splits[MCS_COLUMN], splits["keys"], splits["reference_cluster_ids"]
    ):
        by_key.setdefault(str(key), []).append((int(size), str(clusters)))
    ranked = sorted(
        by_key,
        key=lambda k: (-len({s for s, _ in by_key[k]}), _unit(seed, "split", k), k),
    )
    chosen: list[SplitChoice] = []
    taken: set[str] = set()
    for key in ranked:
        if len(chosen) == n_splits:
            break
        label, direction = parse_class_key(key)
        relation = resolve_label(label, ids_by_label, f"split {key!r}")
        if relation in taken:
            continue
        size, clusters = max(by_key[key])
        taken.add(relation)
        chosen.append(
            SplitChoice(
                class_key=key,
                relation=relation,
                direction=direction,
                min_cluster_size=size,
                cluster_ids=clusters,
                n_curve_points=len({s for s, _ in by_key[key]}),
            )
        )
    return chosen


# --- baselines ------------------------------------------------------------------------


def assignment_pairs(
    grouping: MentionGrouping,
    relation_ids: Sequence[str],
    canonical: Mapping[str, str],
    *,
    min_within: float,
    min_capture: float,
    min_mentions: int,
) -> set[Pair]:
    """Relations that are components of one group, read in canonical space.

    ``relation_ids`` are the KB ids of the mentions the grouping was fitted on.
    """
    relations = [canonical[str(r)] for r in relation_ids]
    return pairs_from_assignments(
        relations,
        grouping.mention_groups.tolist(),
        min_share=min_capture,
        min_within=min_within,
        min_mentions=min_mentions,
    )


def baseline_sources(
    kb: pd.DataFrame,
    canonical: Mapping[str, str],
    options: dict[str, Any],
    *,
    min_within: float,
    min_capture: float,
    min_mentions: int,
) -> dict[str, set[Pair]]:
    """The clustering baselines of ``run_baselines.py``, each as a source of pairs."""
    from run.eval.run_baselines import RunContext

    ctx = RunContext(docs=[], kb=kb, report_dir=Path("."), regimes=(), options=options)
    _, ids_train = ctx.training()
    sources: dict[str, set[Pair]] = {}
    for method, space, k in ctx.clustering_specs(CLUSTER_METHODS):
        baseline = ctx.fit_clustering(method, space, k)
        logger.info("Fitted %s", baseline.system)
        sources[baseline.system] = assignment_pairs(
            baseline.grouping,
            ids_train,
            canonical,
            min_within=min_within,
            min_capture=min_capture,
            min_mentions=min_mentions,
        )
    return sources


def kb_label_merge_pairs(
    kb: pd.DataFrame, canonical: Mapping[str, str], *, min_similarity: float
) -> set[Pair]:
    """Every two relations of one ``kb_label_merge`` group, in canonical space."""
    merge = KbLabelMerge(kb, min_similarity=min_similarity)
    return fold_pairs(pairs_from_grouping(merge.relation_groups), canonical)


# --- shared lemma ---------------------------------------------------------------------


def content_lemmas(tokens: Iterable[SimplifiedToken]) -> frozenset[str]:
    """Lowercased lemmas of the tokens that are not punctuation, adpositions or stop words."""
    return frozenset(
        t.lemma.lower()
        for t in tokens
        if t.pos not in _EXCLUDED_POS and not t.is_stop and t.lemma.strip()
    )


def shared_lemma_pairs(lemmas: Mapping[str, frozenset[str]]) -> set[Pair]:
    """Relations (id → content lemmas) sharing at least one lemma, paired."""
    by_lemma: dict[str, set[str]] = {}
    for relation, relation_lemmas in lemmas.items():
        for lemma in relation_lemmas:
            by_lemma.setdefault(lemma, set()).add(relation)
    pairs: set[Pair] = set()
    for lemma, relations in by_lemma.items():
        pairs |= pairs_from_grouping(dict.fromkeys(relations, lemma))
    return pairs


def label_lemmas(
    ids_by_label: Mapping[str, str], nlp: Any
) -> dict[str, frozenset[str]]:
    """Canonical id → the content lemmas of its label, tokenized by ``nlp``."""
    from pelinker.text.tokenize import text_to_tokens

    return {
        entity_id: content_lemmas(text_to_tokens(nlp, label))
        for label, entity_id in ids_by_label.items()
    }


def _load_nlp(name: str) -> Any:
    import spacy

    return spacy.load(name)


# --- annotator confusion --------------------------------------------------------------


def annotator_confusion_pairs(
    docs_a: list[dict], docs_b: list[dict], canonical: Mapping[str, str]
) -> set[Pair]:
    """Ids A and B gave one aligned span, where they differ in canonical space."""
    from run.eval.gold_review_sheet import align_hits

    linked = [
        (str(hit["entity_id"]), str(other["entity_id"]))
        for hit, other in align_hits(docs_a, docs_b, restrict_to_shared=True)
        if hit is not None and other is not None
    ]
    return fold_pairs(linked, canonical)


# --- pool -----------------------------------------------------------------------------


def source_counts(
    sources: Mapping[str, set[Pair]], pool: Sequence[Any]
) -> dict[str, dict[str, int]]:
    """Per source: pairs proposed, drawn under the cap, and in the pool."""
    return {
        tag: {
            "proposed": len(pairs),
            "drawn": sum(tag in p.drawn_by for p in pool),
            "in_pool": sum(tag in p.sources for p in pool),
        }
        for tag, pairs in sorted(sources.items())
    }


def _refuse_existing(path: Path) -> None:
    # The sheet may already carry verdicts; a new draw goes to a new place.
    if path.exists() and (path.is_file() or any(path.iterdir())):
        raise click.ClickException(f"{path} exists; write to a new path")


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--kb-csv-path", required=True, type=ExpandedPath(exists=True))
@click.option(
    "--persistence",
    required=True,
    type=ExpandedPath(exists=True),
    help="persistence_proposals.csv of revision_persistence.py.",
)
@click.option(
    "--model-path",
    required=True,
    type=ExpandedPath(),
    help="Fitted linker artifact: the cluster count and the clustering space.",
)
@click.option(
    "--embeddings",
    multiple=True,
    required=True,
    type=ExpandedPath(exists=True),
    help="Weak-labelled mention parquet(s) the linker was fitted on; repeat to fuse.",
)
@click.option("--gold-a", required=True, type=ExpandedPath(exists=True))
@click.option("--gold-b", required=True, type=ExpandedPath(exists=True))
@click.option("--report-dir", required=True, type=ExpandedPath())
@click.option("--min-within", default=0.10, show_default=True, type=float)
@click.option("--min-capture", default=0.10, show_default=True, type=float)
@click.option("--min-mentions", default=5, show_default=True, type=int)
@click.option(
    "--min-mentions-per-entity",
    default=20,
    show_default=True,
    type=click.IntRange(min=1),
    help=(
        "The fit's rare filter: relations whose KB labels all have fewer mentions in "
        "--embeddings are out of the pool and out of the baselines' training."
    ),
)
@click.option("--max-train-rows", default=100_000, show_default=True, type=int)
@click.option(
    "--agglomerative-max-rows",
    default=10_000,
    show_default=True,
    type=int,
    help="Ward clustering is quadratic: cluster a seeded subsample of this size.",
)
@click.option(
    "--kb-merge-min-similarity",
    default=0.5,
    show_default=True,
    type=float,
    help="kb_label_merge joins relations above this TF-IDF cosine similarity.",
)
@click.option("--nlp-model", default="en_core_web_lg", show_default=True)
@click.option("--n-random", default=15, show_default=True, type=click.IntRange(min=0))
@click.option(
    "--max-per-source", default=25, show_default=True, type=click.IntRange(min=0)
)
@click.option("--n-splits", default=20, show_default=True, type=click.IntRange(min=0))
@click.option("--seed", default=13, show_default=True, type=int)
def main(
    kb_csv_path: str,
    persistence: str,
    model_path: str,
    embeddings: tuple[str, ...],
    gold_a: str,
    gold_b: str,
    report_dir: str,
    min_within: float,
    min_capture: float,
    min_mentions: int,
    min_mentions_per_entity: int,
    max_train_rows: int,
    agglomerative_max_rows: int,
    kb_merge_min_similarity: float,
    nlp_model: str,
    n_random: int,
    max_per_source: int,
    n_splits: int,
    seed: int,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from pelinker.clustering.revision import RevisionThresholds
    from run.eval.gold_review_sheet import load_gold

    out = Path(report_dir)
    _refuse_existing(out)
    kb = pd.read_csv(kb_csv_path)
    try:
        RevisionThresholds(
            min_within=min_within, min_capture=min_capture, min_mentions=min_mentions
        )
        canonical = canonical_id_map(kb, kb_csv_path=kb_csv_path)
        ids_by_label = canonical_ids_by_label(kb)
        scope = fitted_relations(
            pq.read_table(embeddings[0], columns=["entity"])["entity"].to_pandas(),
            kb,
            canonical,
            min_mentions=min_mentions_per_entity,
        )
        table = read_persistence(persistence)
        sources = pelinker_sources(table, ids_by_label)
        splits = choose_splits(table, ids_by_label, n_splits=n_splits, seed=seed)
        sources |= baseline_sources(
            kb,
            canonical,
            {
                "model_path": model_path,
                "embeddings": embeddings,
                "min_mentions_per_entity": min_mentions_per_entity,
                "max_train_rows": max_train_rows,
                "agglomerative_max_rows": agglomerative_max_rows,
                "seed": seed,
            },
            min_within=min_within,
            min_capture=min_capture,
            min_mentions=min_mentions,
        )
        sources[KbLabelMerge.system] = kb_label_merge_pairs(
            kb, canonical, min_similarity=kb_merge_min_similarity
        )
        sources[SHARED_LEMMA_TAG] = shared_lemma_pairs(
            label_lemmas(ids_by_label, _load_nlp(nlp_model))
        )
        sources[ANNOTATOR_TAG] = annotator_confusion_pairs(
            load_gold(gold_a), load_gold(gold_b), canonical
        )
        sources = in_scope(sources, scope)
        sources[RANDOM_TAG] = random_pairs(scope, n_random, seed=seed)
        pool = build_pool(sources, seed=seed, max_per_source=max_per_source)
    except ValueError as err:
        raise click.ClickException(str(err)) from err

    out.mkdir(parents=True, exist_ok=True)
    label_of = {entity_id: label for label, entity_id in ids_by_label.items()}
    export_pool(pool, out / SHEET_NAME, out / KEY_NAME, seed=seed, labels=label_of)
    pd.DataFrame([s.row() for s in splits], columns=list(SPLIT_COLUMNS)).to_csv(
        out / SPLITS_NAME, index=False
    )
    report = {
        **kb_provenance(kb_csv_path),
        "persistence": str(persistence),
        "model_path": str(model_path),
        "embeddings": [str(e) for e in embeddings],
        "gold_a": str(gold_a),
        "gold_b": str(gold_b),
        "seed": seed,
        "max_per_source": max_per_source,
        "min_mentions_per_entity": min_mentions_per_entity,
        "relations_in_scope": sorted(scope),
        "thresholds": {
            "min_within": min_within,
            "min_capture": min_capture,
            "min_mentions": min_mentions,
        },
        "n_pool": len(pool),
        "sources": source_counts(sources, pool),
        "splits": [
            {
                "class_key": s.class_key,
                "relation": s.relation,
                MCS_COLUMN: s.min_cluster_size,
                "n_curve_points": s.n_curve_points,
            }
            for s in splits
        ],
    }
    (out / SOURCES_NAME).write_text(json.dumps(report, indent=1))
    logger.info(
        "Wrote a pool of %d pairs and %d splits to %s", len(pool), len(splits), out
    )


if __name__ == "__main__":
    main()
