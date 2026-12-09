"""Blind adjudication of proposed KB revisions: export, import, agreement.

The sheets put proposed merges (pairs of relations) and splits (one relation over several
clusters) in front of an adjudicator with no hint of what proposed them, then turn the
typed verdicts into tier 2 of the reference inventory
(:mod:`pelinker.eval.reference`). Relations are canonical KB ids throughout (the ``rel``
view); a converse-member id or an id the KB lacks is refused.

**export** writes, under ``--out-dir``:

- ``merges.tsv``: one row per pair of ``--pool-sheet`` (the blind sheet of
  :func:`pelinker.kb.pair_pool.export_pool`), in its order: ``pair_id``, both relations
  with label (and description when the KB has one), exemplar counts, and empty
  ``verdict`` / ``broader`` / ``note``;
- ``merge_exemplars.tsv``: up to ``--k`` mentions per side (``item_id``, ``side``
  ``a``/``b``, ``rank``, ``context``, ``surface``, ``direction`` relative to the
  relation, ``sampling``, ``pmid``, ``a_abs``, ``b_abs``). A side's exemplars are drawn
  from all of the relation's ``--mentions``, never from a proposing cluster, so they look
  the same whatever proposed the pair; stratified by ``--stratify-by`` when the mentions
  carry it, else uniform (``sampling`` says which);
- ``splits.tsv`` and ``split_exemplars.tsv`` with ``--splits``: one row per split
  candidate, its clusters shown as sides ``1..n`` with exemplars drawn per cluster from
  ``--split-labels`` (each row read under the ``relation`` / ``relation_direction`` it
  was clustered under, as stored), and empty ``verdict`` / ``glosses`` / ``note``;
- ``kappa/merges.tsv`` and ``kappa/merge_exemplars.tsv``: ``--kappa-n`` pairs, chosen by a
  seeded hash of the pair id, as a separate blank copy for a second adjudicator;
- ``export.json``: counts, seed, how each side was sampled, relations with no mentions.

The pool's key (sources, halves) is never read; a sheet with its columns is refused.

Verdicts:

- merges: ``synonym`` / ``subsumption`` / ``distinct`` / ``polarity`` /
  ``undecidable-in-text``. ``subsumption`` needs ``broader`` = ``a`` or ``b`` (the side
  naming the broader relation); every other verdict leaves it empty;
- splits: ``polysemy`` / ``topic`` / ``voice-syntax`` / ``register``. ``polysemy`` needs at
  least two sense glosses in ``glosses``, written ``<sense id>: <gloss>; <sense id>:
  <gloss>`` (sense ids: letters, digits, ``_``, ``-``; ``unclear`` is reserved); every
  other verdict leaves ``glosses`` empty.

**export-senses** is the second stage of a split: from the filled ``splits.tsv`` and the
gold, it writes one row per gold mention of each ``polysemy`` relation (folded onto its
canonical member), with its context and an empty ``sense`` column, and nothing about the
clusters. The adjudicator assigns each mention a sense id from the glosses, or
``unclear``.

**import** checks every sheet is fully decided, then writes, under ``--out-dir``:

- ``equivalences.tier2.csv``: one ``synonym`` row per member of each group of accepted
  synonyms onto the group's smallest id, then one ``subsumption`` row per accepted
  subsumption, narrower onto broader (both read after the synonyms and after the tier-1
  identities of ``--equivalences``). The equivalences format, adjudicated tiers only:
  :func:`pelinker.eval.reference.load_adjudicated_merges` reads it, and
  :func:`pelinker.eval.reference.combine_equivalences` joins it to the tier-1 file;
- ``senses.csv``: one row per gold mention assigned a sense (``itext``, ``a``, ``b``, the
  annotated ``entity_id``, ``sense``, ``note``), read by
  :func:`pelinker.eval.reference.load_senses`; ``unclear`` mentions are left out;
- ``verdicts.csv``: every typed verdict, for scoring against the pool's key;
- ``import.json``: verdict counts and, with ``--kappa-merges``, Cohen's κ with the second
  adjudicator over typed verdicts and over accepted-or-not.

``agreement`` prints the same κ for two merge sheets.

Usage:

    uv run python run/eval/revision_sheet.py export \
        --pool-sheet pool.sheet.csv --mentions mentions.parquet --texts texts.jsonl \
        --splits splits.csv --split-labels revision_grid_labels.parquet \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv --out-dir sheet/
    uv run python run/eval/revision_sheet.py export-senses \
        --splits-sheet sheet/splits.tsv --gold gold.verified.json \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --output sheet/senses.tsv
    uv run python run/eval/revision_sheet.py import \
        --merges sheet/merges.tsv --splits-sheet sheet/splits.tsv \
        --senses sheet/senses.tsv --kappa-merges second/merges.tsv \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --equivalences data/curated/equivalences.csv --out-dir tier2/
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import click
import pandas as pd
import pyarrow.parquet as pq

from pelinker.clustering.revision import (
    DEFAULT_SCORE_COLUMN,
    EXEMPLAR_RANK_COLUMN,
    EXEMPLAR_SAMPLING_COLUMN,
    sample_exemplars,
)
from pelinker.core.onto import NEGATIVE_LABEL
from pelinker.core.paths import ExpandedPath
from pelinker.eval.adjudication import (
    check_sense_id,
    context_window,
    verdict_kappa,
)
from pelinker.eval.reference import (
    EQUIVALENCE_COLUMNS,
    REFERENCE_NAMES,
    SENSE_COLUMNS,
    TIER_KB_IMPLIED,
    TIER_SUBSUMPTION,
    TIER_SYNONYM,
    combine_equivalences,
    fold_map,
    load_adjudicated_merges,
    load_equivalences,
    load_reference,
)
from pelinker.kb.classes import (
    RELATION_COLUMN,
    RELATION_DIRECTION_COLUMN,
    KbClasses,
    add_view_columns,
    canonical_id_map,
)
from pelinker.kb.registry import kb_provenance

logger = logging.getLogger(__name__)

MERGE_VERDICTS = (
    "synonym",
    "subsumption",
    "distinct",
    "polarity",
    "undecidable-in-text",
)
ACCEPTED_MERGES = ("synonym", "subsumption")
SPLIT_VERDICTS = ("polysemy", "topic", "voice-syntax", "register")
SENSE_UNCLEAR = "unclear"
BROADER_SIDES = ("a", "b")

KEY_COLUMNS = ("sources", "drawn_by", "half", "inclusion_probability")
"""Columns of the pool's key; a pool sheet carrying any of them is refused."""

RELATION_ID_COLUMN = "relation_id"
_MENTION_COLUMNS = ("pmid", "a_abs", "b_abs", "entity")
_EXEMPLAR_COLUMNS = (
    "item_id",
    "side",
    "relation",
    "label",
    "rank",
    "context",
    "surface",
    "direction",
    "sampling",
    "pmid",
    "a_abs",
    "b_abs",
)


@dataclass(frozen=True)
class Kb:
    """What the sheets read from the pairs KB."""

    frame: pd.DataFrame
    classes: KbClasses
    canonical: dict[str, str]
    label_of: dict[str, str]
    id_of_label: dict[str, str]
    description_of: dict[str, str] | None

    @classmethod
    def read(cls, path: str) -> Kb:
        frame = pd.read_csv(path)
        try:
            classes = KbClasses.from_kb(frame, kb_csv_path=path)
            canonical = canonical_id_map(frame, kb_csv_path=path)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        ids = frame["entity_id"].astype(str)
        labels = frame["label"].astype(str).str.strip()
        description_of = (
            dict(zip(ids, frame["description"].fillna("").astype(str)))
            if "description" in frame.columns
            else None
        )
        return cls(
            frame=frame,
            classes=classes,
            canonical=canonical,
            label_of=dict(zip(ids, labels)),
            id_of_label=dict(zip(labels, ids)),
            description_of=description_of,
        )

    def check_relation(self, relation: str, where: str) -> str:
        """``relation`` if it is a canonical KB id, else a ``ClickException``."""
        if relation not in self.canonical:
            raise click.ClickException(f"{where}: {relation!r} is not a KB entity_id")
        if self.canonical[relation] != relation:
            raise click.ClickException(
                f"{where}: {relation!r} is a converse member; use its canonical id "
                f"{self.canonical[relation]!r}"
            )
        return relation


def _unit(seed: int, *parts: str) -> float:
    text = "\x1f".join([str(seed), *parts])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_id(relation: str) -> str:
    """A stable id of a split candidate, from its relation alone."""
    return "s" + hashlib.sha256(relation.encode("utf-8")).hexdigest()[:10]


def read_table(
    path: str, required: tuple[str, ...], optional: tuple[str, ...]
) -> pd.DataFrame:
    """Read the ``required`` and present ``optional`` columns of a parquet, CSV or TSV."""
    suffixes = Path(path).suffixes
    if ".parquet" in suffixes:
        names = set(pq.read_schema(path).names)
        columns = [c for c in (*required, *optional) if c in names]
        frame = pd.read_parquet(path, columns=columns)
    elif ".tsv" in suffixes:
        frame = pd.read_csv(path, sep="\t")
    elif ".csv" in suffixes:
        frame = pd.read_csv(path)
    else:
        raise click.ClickException(f"{path}: expected .parquet, .csv or .tsv")
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise click.ClickException(f"{path}: missing columns {missing}")
    return frame[[c for c in (*required, *optional) if c in frame.columns]]


def read_texts(path: str) -> dict[str, str]:
    """``pmid`` → text from a JSON Lines, parquet, CSV or TSV table."""
    suffixes = Path(path).suffixes
    if ".jsonl" in suffixes:
        frame = pd.read_json(path, lines=True, dtype={"pmid": str})
    else:
        frame = read_table(path, ("pmid", "text"), ())
    if "pmid" not in frame.columns or "text" not in frame.columns:
        raise click.ClickException(f"{path}: texts need 'pmid' and 'text'")
    texts: dict[str, str] = {}
    for pmid, text in zip(frame["pmid"].astype(str), frame["text"].astype(str)):
        if texts.get(pmid, text) != text:
            raise click.ClickException(f"{path}: pmid {pmid} has two different texts")
        texts[pmid] = text
    return texts


def with_relation_ids(frame: pd.DataFrame, kb: Kb, where: str) -> pd.DataFrame:
    """Positive mention rows with their canonical relation id and direction to it."""
    rows = frame.loc[frame["entity"].astype(str) != NEGATIVE_LABEL]
    try:
        viewed = add_view_columns(rows.reset_index(drop=True), kb.classes, "reldir")
    except ValueError as exc:
        raise click.ClickException(f"{where}: {exc}") from exc
    return viewed.assign(
        **{
            "pmid": viewed["pmid"].astype(str),
            RELATION_ID_COLUMN: viewed[RELATION_COLUMN].map(kb.id_of_label),
        }
    )


def split_label_rows(frame: pd.DataFrame, kb: Kb, where: str) -> pd.DataFrame:
    """Positive rows of a clustering's labels, with the class each was clustered under.

    The labels carry their own ``relation`` / ``relation_direction``: a split is a class
    of that clustering, so its rows are read as stored, never re-derived from ``entity``.
    """
    rows = frame.loc[frame["entity"].astype(str) != NEGATIVE_LABEL].reset_index(
        drop=True
    )
    relation_ids = rows[RELATION_COLUMN].astype(str).map(kb.id_of_label)
    unknown = sorted(set(rows.loc[relation_ids.isna(), RELATION_COLUMN].astype(str)))
    if unknown:
        raise click.ClickException(
            f"{where}: relations not in the KB: {unknown[:10]}; pass the KB the "
            "clustering was labelled with"
        )
    return rows.assign(
        **{"pmid": rows["pmid"].astype(str), RELATION_ID_COLUMN: relation_ids}
    )


def exemplar_rows(
    picked: pd.DataFrame,
    texts: Mapping[str, str],
    *,
    item_id: str,
    side: str,
    relation: str,
    label: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in picked.to_dict("records"):
        pmid = str(row["pmid"])
        a, b = int(row["a_abs"]), int(row["b_abs"])
        if pmid not in texts:
            raise click.ClickException(
                f"no text for pmid {pmid} (exemplar of {relation})"
            )
        text = texts[pmid]
        if not 0 <= a < b <= len(text):
            raise click.ClickException(
                f"span ({a}, {b}) of pmid {pmid} is outside its text"
            )
        rows.append(
            {
                "item_id": item_id,
                "side": side,
                "relation": relation,
                "label": label,
                "rank": int(row[EXEMPLAR_RANK_COLUMN]),
                "context": context_window(text, a, b),
                "surface": text[a:b],
                "direction": row[RELATION_DIRECTION_COLUMN],
                "sampling": row[EXEMPLAR_SAMPLING_COLUMN],
                "pmid": pmid,
                "a_abs": a,
                "b_abs": b,
            }
        )
    return rows


def read_pool_sheet(path: str, kb: Kb) -> pd.DataFrame:
    sheet = pd.read_csv(path, dtype=str).fillna("")
    leaked = [c for c in KEY_COLUMNS if c in sheet.columns]
    if leaked:
        raise click.ClickException(
            f"{path} carries the pool key's columns {leaked}; pass the blind sheet"
        )
    missing = [c for c in ("pair_id", "relation_a", "relation_b") if c not in sheet]
    if missing:
        raise click.ClickException(f"{path}: missing columns {missing}")
    if sheet["pair_id"].duplicated().any():
        raise click.ClickException(f"{path}: a pair_id is listed twice")
    for row in sheet.to_dict("records"):
        kb.check_relation(row["relation_a"], f"pair {row['pair_id']}")
        kb.check_relation(row["relation_b"], f"pair {row['pair_id']}")
    return sheet


@dataclass(frozen=True)
class SplitCandidate:
    relation: str
    cluster_ids: tuple[int, ...]
    direction: str | None
    min_cluster_size: int | None


def read_splits(path: str, kb: Kb) -> list[SplitCandidate]:
    frame = pd.read_csv(path, dtype=str).fillna("")
    for column in ("relation", "cluster_ids"):
        if column not in frame.columns:
            raise click.ClickException(f"{path}: missing column {column!r}")
    if frame["relation"].duplicated().any():
        raise click.ClickException(
            f"{path}: a relation is listed twice; one split candidate per relation"
        )
    out = []
    for row in frame.to_dict("records"):
        relation = kb.check_relation(row["relation"].strip(), path)
        clusters = tuple(sorted({int(c) for c in row["cluster_ids"].split(";") if c}))
        if len(clusters) < 2:
            raise click.ClickException(f"{path}: {relation} needs two or more clusters")
        mcs = row.get("min_cluster_size", "").strip()
        out.append(
            SplitCandidate(
                relation=relation,
                cluster_ids=clusters,
                direction=row.get("direction", "").strip() or None,
                min_cluster_size=int(mcs) if mcs else None,
            )
        )
    return out


def split_labels_for(labels: pd.DataFrame, split: SplitCandidate) -> pd.DataFrame:
    """The proposing clustering's labels at the split's size and direction."""
    frame = labels
    if "min_cluster_size" in frame.columns:
        if split.min_cluster_size is None:
            sizes = sorted(frame["min_cluster_size"].unique())
            if len(sizes) > 1:
                raise click.ClickException(
                    f"split labels span sizes {sizes}; give the split of "
                    f"{split.relation} a min_cluster_size"
                )
        else:
            frame = frame.loc[frame["min_cluster_size"] == split.min_cluster_size]
    elif split.min_cluster_size is not None:
        raise click.ClickException(
            "a split names a min_cluster_size but the split labels have none"
        )
    if split.direction is not None:
        frame = frame.loc[frame[RELATION_DIRECTION_COLUMN] == split.direction]
    return frame


def _refuse_existing(path: Path) -> None:
    # A sheet on disk may hold hours of verdicts; a re-export must go to a new place.
    if path.exists() and (path.is_file() or any(path.iterdir())):
        raise click.ClickException(f"{path} exists; write to a new path")


def _write_tsv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, sep="\t", index=False)


@click.group()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


@main.command("export")
@click.option("--pool-sheet", required=True, type=ExpandedPath(exists=True))
@click.option(
    "--mentions",
    required=True,
    type=ExpandedPath(exists=True),
    help="Mention rows (pmid, a_abs, b_abs, entity; optional direction, a score column).",
)
@click.option(
    "--texts",
    required=True,
    type=ExpandedPath(exists=True),
    help="Document texts keyed by pmid (.jsonl, .parquet, .csv or .tsv).",
)
@click.option("--kb-csv-path", required=True, type=ExpandedPath(exists=True))
@click.option("--out-dir", required=True, type=ExpandedPath())
@click.option(
    "--splits",
    default=None,
    type=ExpandedPath(exists=True),
    help="Split candidates: relation, cluster_ids (;-joined), optional direction and "
    "min_cluster_size.",
)
@click.option(
    "--split-labels",
    default=None,
    type=ExpandedPath(exists=True),
    help=(
        "Cluster label per mention of the clustering that proposed the splits, with "
        "the class each was clustered under (relation, relation_direction)."
    ),
)
@click.option("--k", default=10, show_default=True, type=click.IntRange(min=1))
@click.option("--seed", default=13, show_default=True, type=int)
@click.option("--kappa-n", default=30, show_default=True, type=click.IntRange(min=0))
@click.option("--stratify-by", default=DEFAULT_SCORE_COLUMN, show_default=True)
def export_cmd(
    pool_sheet: str,
    mentions: str,
    texts: str,
    kb_csv_path: str,
    out_dir: str,
    splits: str | None,
    split_labels: str | None,
    k: int,
    seed: int,
    kappa_n: int,
    stratify_by: str,
) -> None:
    if (splits is None) != (split_labels is None):
        raise click.ClickException("--splits and --split-labels go together")
    out = Path(out_dir)
    _refuse_existing(out)
    kb = Kb.read(kb_csv_path)
    pool = read_pool_sheet(pool_sheet, kb)
    if kappa_n > len(pool):
        raise click.ClickException(
            f"--kappa-n {kappa_n} exceeds the {len(pool)} pairs of the pool"
        )
    candidates = read_splits(splits, kb) if splits is not None else []
    doc_texts = read_texts(texts)
    mention_rows = with_relation_ids(
        read_table(mentions, _MENTION_COLUMNS, ("direction", stratify_by)),
        kb,
        mentions,
    )

    def _describe(relation: str) -> dict[str, str]:
        return (
            {}
            if kb.description_of is None
            else {"description": kb.description_of[relation]}
        )

    merge_rows: list[dict[str, object]] = []
    merge_exemplars: list[dict[str, object]] = []
    no_mentions: set[str] = set()
    sampling: dict[str, int] = {}
    for pair in pool.to_dict("records"):
        pid = str(pair["pair_id"])
        row: dict[str, object] = {"pair_id": pid}
        for side, relation in (("a", pair["relation_a"]), ("b", pair["relation_b"])):
            picked = sample_exemplars(
                mention_rows,
                None,
                relation,
                k,
                stratify_by=stratify_by,
                entity_column=RELATION_ID_COLUMN,
                seed=seed,
            )
            if picked.empty:
                no_mentions.add(relation)
            for mode in picked[EXEMPLAR_SAMPLING_COLUMN].unique():
                sampling[str(mode)] = sampling.get(str(mode), 0) + 1
            merge_exemplars += exemplar_rows(
                picked,
                doc_texts,
                item_id=pid,
                side=side,
                relation=relation,
                label=kb.label_of[relation],
            )
            row[f"relation_{side}"] = relation
            row[f"label_{side}"] = kb.label_of[relation]
            row.update({f"{k_}_{side}": v for k_, v in _describe(relation).items()})
            row[f"n_exemplars_{side}"] = len(picked)
        row.update(verdict="", broader="", note="")
        merge_rows.append(row)

    split_rows: list[dict[str, object]] = []
    split_exemplars: list[dict[str, object]] = []
    if candidates:
        assert split_labels is not None
        labels = split_label_rows(
            read_table(
                split_labels,
                (
                    *_MENTION_COLUMNS,
                    RELATION_COLUMN,
                    RELATION_DIRECTION_COLUMN,
                    "cluster",
                ),
                ("min_cluster_size", stratify_by),
            ),
            kb,
            split_labels,
        )
        ordered = sorted(
            candidates, key=lambda s: (_unit(seed, "order", s.relation), s.relation)
        )
        for split in ordered:
            sid = split_id(split.relation)
            frame = split_labels_for(labels, split)
            for side, cluster in enumerate(split.cluster_ids, start=1):
                picked = sample_exemplars(
                    frame,
                    cluster,
                    split.relation,
                    k,
                    stratify_by=stratify_by,
                    entity_column=RELATION_ID_COLUMN,
                    seed=seed,
                )
                if picked.empty:
                    raise click.ClickException(
                        f"split of {split.relation}: cluster {cluster} holds none of "
                        "its mentions in --split-labels"
                    )
                split_exemplars += exemplar_rows(
                    picked,
                    doc_texts,
                    item_id=sid,
                    side=str(side),
                    relation=split.relation,
                    label=kb.label_of[split.relation],
                )
            split_rows.append(
                {
                    "split_id": sid,
                    "relation": split.relation,
                    "label": kb.label_of[split.relation],
                    **_describe(split.relation),
                    "direction": split.direction or "",
                    "n_sides": len(split.cluster_ids),
                    "verdict": "",
                    "glosses": "",
                    "note": "",
                }
            )

    out.mkdir(parents=True, exist_ok=True)
    merges_frame = pd.DataFrame(merge_rows)
    exemplars_frame = pd.DataFrame(merge_exemplars, columns=list(_EXEMPLAR_COLUMNS))
    _write_tsv(merges_frame, out / "merges.tsv")
    _write_tsv(exemplars_frame, out / "merge_exemplars.tsv")
    if candidates:
        _write_tsv(pd.DataFrame(split_rows), out / "splits.tsv")
        _write_tsv(
            pd.DataFrame(split_exemplars, columns=list(_EXEMPLAR_COLUMNS)),
            out / "split_exemplars.tsv",
        )
    kappa_ids = sorted(
        merges_frame["pair_id"], key=lambda p: (_unit(seed, "kappa", p), p)
    )[:kappa_n]
    if kappa_ids:
        (out / "kappa").mkdir()
        chosen = merges_frame["pair_id"].isin(kappa_ids)
        _write_tsv(merges_frame.loc[chosen], out / "kappa" / "merges.tsv")
        _write_tsv(
            exemplars_frame.loc[exemplars_frame["item_id"].isin(kappa_ids)],
            out / "kappa" / "merge_exemplars.tsv",
        )
    summary = {
        "n_pairs": len(merge_rows),
        "n_splits": len(split_rows),
        "k": k,
        "seed": seed,
        "stratify_by": stratify_by,
        "sides_by_sampling": sampling,
        "relations_without_mentions": sorted(no_mentions),
        "n_kappa_pairs": len(kappa_ids),
        **kb_provenance(kb_csv_path),
    }
    (out / "export.json").write_text(json.dumps(summary, indent=1))
    if no_mentions:
        logger.warning(
            "%d relations have no mentions to show: %s",
            len(no_mentions),
            sorted(no_mentions),
        )
    logger.info("Wrote the revision sheet to %s: %s", out, json.dumps(summary))


def _read_sheet(path: str, required: tuple[str, ...]) -> pd.DataFrame:
    sheet = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    missing = [c for c in required if c not in sheet.columns]
    if missing:
        raise click.ClickException(f"{path}: missing columns {missing}")
    return sheet


@dataclass(frozen=True)
class MergeVerdict:
    pair_id: str
    relation_a: str
    relation_b: str
    verdict: str
    broader: str
    note: str


def read_merge_verdicts(path: str) -> dict[str, MergeVerdict]:
    """Every row of a filled merge sheet, refused unless every row is decided."""
    sheet = _read_sheet(
        path, ("pair_id", "relation_a", "relation_b", "verdict", "broader", "note")
    )
    out: dict[str, MergeVerdict] = {}
    for row in sheet.to_dict("records"):
        verdict = row["verdict"].strip().lower()
        broader = row["broader"].strip().lower()
        where = f"{path}: pair {row['pair_id']}"
        if verdict not in MERGE_VERDICTS:
            raise click.ClickException(
                f"{where}: verdict must be one of {list(MERGE_VERDICTS)}, got "
                f"{row['verdict']!r} — every row needs an explicit decision"
            )
        if verdict == "subsumption" and broader not in BROADER_SIDES:
            raise click.ClickException(
                f"{where}: a subsumption needs broader = a or b, got {row['broader']!r}"
            )
        if verdict != "subsumption" and broader:
            raise click.ClickException(f"{where}: broader is for subsumption only")
        if row["pair_id"] in out:
            raise click.ClickException(f"{where}: listed twice")
        out[row["pair_id"]] = MergeVerdict(
            pair_id=row["pair_id"],
            relation_a=row["relation_a"],
            relation_b=row["relation_b"],
            verdict=verdict,
            broader=broader,
            note=row["note"],
        )
    return out


def parse_glosses(text: str, where: str) -> dict[str, str]:
    """``<id>: <gloss>; <id>: <gloss>`` → id → gloss."""
    glosses: dict[str, str] = {}
    for piece in (p.strip() for p in text.split(";")):
        if not piece:
            continue
        sense, sep, gloss = piece.partition(":")
        if not sep or not gloss.strip():
            raise click.ClickException(
                f"{where}: gloss {piece!r} is not '<id>: <gloss>'"
            )
        try:
            sense = check_sense_id(sense)
        except ValueError as exc:
            raise click.ClickException(f"{where}: {exc}") from exc
        if sense == SENSE_UNCLEAR or sense in glosses:
            raise click.ClickException(
                f"{where}: sense id {sense!r} reserved or repeated"
            )
        glosses[sense] = gloss.strip()
    return glosses


@dataclass(frozen=True)
class SplitVerdict:
    split_id: str
    relation: str
    verdict: str
    glosses: dict[str, str]
    note: str


def read_split_verdicts(path: str, kb: Kb) -> dict[str, SplitVerdict]:
    """Every row of a filled split sheet, refused unless every row is decided."""
    sheet = _read_sheet(path, ("split_id", "relation", "verdict", "glosses", "note"))
    out: dict[str, SplitVerdict] = {}
    for row in sheet.to_dict("records"):
        where = f"{path}: split {row['split_id']}"
        verdict = row["verdict"].strip().lower()
        if verdict not in SPLIT_VERDICTS:
            raise click.ClickException(
                f"{where}: verdict must be one of {list(SPLIT_VERDICTS)}, got "
                f"{row['verdict']!r} — every row needs an explicit decision"
            )
        glosses = parse_glosses(row["glosses"], where)
        if verdict == "polysemy" and len(glosses) < 2:
            raise click.ClickException(f"{where}: polysemy needs two or more glosses")
        if verdict != "polysemy" and glosses:
            raise click.ClickException(f"{where}: glosses are for polysemy only")
        if row["split_id"] in out:
            raise click.ClickException(f"{where}: listed twice")
        out[row["split_id"]] = SplitVerdict(
            split_id=row["split_id"],
            relation=kb.check_relation(row["relation"], where),
            verdict=verdict,
            glosses=glosses,
            note=row["note"],
        )
    return out


def _format_glosses(glosses: Mapping[str, str]) -> str:
    return "; ".join(f"{sense}: {gloss}" for sense, gloss in glosses.items())


@main.command("export-senses")
@click.option("--splits-sheet", required=True, type=ExpandedPath(exists=True))
@click.option("--gold", required=True, type=ExpandedPath(exists=True))
@click.option("--kb-csv-path", required=True, type=ExpandedPath(exists=True))
@click.option("--output", required=True, type=ExpandedPath())
def export_senses_cmd(
    splits_sheet: str, gold: str, kb_csv_path: str, output: str
) -> None:
    _refuse_existing(Path(output))
    kb = Kb.read(kb_csv_path)
    polysemous = {
        v.relation: v
        for v in read_split_verdicts(splits_sheet, kb).values()
        if v.verdict == "polysemy"
    }
    data = json.loads(Path(gold).read_text(encoding="utf-8"))
    docs = data if isinstance(data, list) else [data]
    rows: list[dict[str, object]] = []
    for doc_index, doc in enumerate(docs):
        text = str(doc["text"])
        for hit in doc.get("ground_truth") or []:
            annotated = str(hit.get("entity_id"))
            relation = kb.canonical.get(annotated, annotated)
            split = polysemous.get(relation)
            if split is None:
                continue
            a, b = int(hit["a"]), int(hit["b"])
            rows.append(
                {
                    "split_id": split.split_id,
                    "relation": relation,
                    "label": kb.label_of[relation],
                    "glosses": _format_glosses(split.glosses),
                    "doc_id": doc.get("doc_id", doc_index),
                    # The gold loader's span key: the hit's itext, else the doc position.
                    "itext": int(hit.get("itext", doc_index)),
                    "a": a,
                    "b": b,
                    "entity_id": annotated,
                    "annotated_label": kb.label_of.get(annotated, annotated),
                    "direction": hit.get("direction") or "",
                    "context": context_window(text, a, b),
                    "surface": text[a:b],
                    "sense": "",
                    "note": "",
                }
            )
    covered = {r["relation"] for r in rows}
    for relation in sorted(set(polysemous) - covered):
        logger.warning("polysemy split of %s has no gold mentions to assign", relation)
    _write_tsv(pd.DataFrame(rows), Path(output))
    logger.info(
        "Wrote %d gold mentions of %d polysemous relations to %s",
        len(rows),
        len(covered),
        output,
    )


def read_senses_sheet(
    path: str, splits: Mapping[str, SplitVerdict]
) -> list[dict[str, object]]:
    """Sense rows of a filled assignment sheet; ``unclear`` mentions are left out."""
    sheet = _read_sheet(
        path, ("split_id", "relation", "itext", "a", "b", "entity_id", "sense", "note")
    )
    rows: list[dict[str, object]] = []
    for row in sheet.to_dict("records"):
        where = (
            f"{path}: {row['split_id']} span ({row['itext']}, {row['a']}, {row['b']})"
        )
        split = splits.get(row["split_id"])
        if split is None or split.verdict != "polysemy":
            raise click.ClickException(
                f"{where}: not a polysemy split of the splits sheet"
            )
        sense = row["sense"].strip()
        if sense == SENSE_UNCLEAR:
            continue
        if sense not in split.glosses:
            raise click.ClickException(
                f"{where}: sense must be one of {sorted(split.glosses)} or "
                f"{SENSE_UNCLEAR!r}, got {row['sense']!r}"
            )
        rows.append(
            {
                "itext": int(row["itext"]),
                "a": int(row["a"]),
                "b": int(row["b"]),
                "entity_id": row["entity_id"],
                "sense": sense,
                "note": row["note"],
            }
        )
    return rows


class _Groups:
    """Union-find over relation ids; a group's root is its smallest id."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def tier2_equivalences(
    merges: Mapping[str, MergeVerdict],
    kb: Kb,
    tier1: pd.DataFrame | None,
) -> pd.DataFrame:
    """The accepted synonyms and subsumptions as equivalence rows (tier 2 only).

    Relations are read after ``tier1`` (tiers 0 and 1), so a row never restates or
    contradicts a KB-implied identity.
    """
    fold1 = fold_map(kb.frame, tier1)
    groups = _Groups()
    synonym_notes: dict[str, list[str]] = {}
    for v in merges.values():
        if v.verdict == "synonym":
            a, b = (
                fold1.get(v.relation_a, v.relation_a),
                fold1.get(v.relation_b, v.relation_b),
            )
            groups.union(a, b)
            for x in (a, b):
                synonym_notes.setdefault(x, []).append(v.pair_id)
    rows: list[dict[str, str]] = []
    for member in sorted(groups.parent):
        root = groups.find(member)
        if member != root:
            rows.append(
                {
                    "entity_id": member,
                    "equivalent_to": root,
                    "tier": TIER_SYNONYM,
                    "note": "adjudicated synonym: "
                    + "|".join(sorted(synonym_notes[member])),
                }
            )
    broader_of: dict[str, tuple[str, str]] = {}
    for v in merges.values():
        if v.verdict != "subsumption":
            continue
        narrow, broad = (
            (v.relation_b, v.relation_a)
            if v.broader == "a"
            else (v.relation_a, v.relation_b)
        )
        n = groups.find(fold1.get(narrow, narrow))
        b = groups.find(fold1.get(broad, broad))
        if n == b:
            raise click.ClickException(
                f"pair {v.pair_id}: subsumption between relations already identified "
                "as one (tier 1 or an accepted synonym)"
            )
        if n in broader_of and broader_of[n][0] != b:
            raise click.ClickException(
                f"pairs {broader_of[n][1]} and {v.pair_id} give {n} two broader "
                f"relations ({broader_of[n][0]}, {b}); a relation folds onto one"
            )
        broader_of[n] = (b, v.pair_id)
    for n, (b, pid) in sorted(broader_of.items()):
        rows.append(
            {
                "entity_id": n,
                "equivalent_to": b,
                "tier": TIER_SUBSUMPTION,
                "note": f"adjudicated subsumption: {pid}",
            }
        )
    return pd.DataFrame(rows, columns=list(EQUIVALENCE_COLUMNS))


def _accepted(verdicts: Mapping[str, MergeVerdict]) -> dict[str, str]:
    return {
        p: ("accepted" if v.verdict in ACCEPTED_MERGES else "not_accepted")
        for p, v in verdicts.items()
    }


def merge_agreement(
    first: Mapping[str, MergeVerdict], second: Mapping[str, MergeVerdict]
) -> dict[str, object]:
    """κ over typed verdicts and over accepted-or-not, on the pairs both decided."""
    unknown = sorted(set(second) - set(first))
    if unknown:
        raise click.ClickException(
            f"the second sheet has pairs the first lacks: {unknown}"
        )
    return {
        "typed": verdict_kappa(
            {p: v.verdict for p, v in first.items()},
            {p: v.verdict for p, v in second.items()},
        ),
        "accepted": verdict_kappa(_accepted(first), _accepted(second)),
    }


@main.command("import")
@click.option("--merges", required=True, type=ExpandedPath(exists=True))
@click.option("--splits-sheet", default=None, type=ExpandedPath(exists=True))
@click.option(
    "--senses",
    default=None,
    type=ExpandedPath(exists=True),
    help="Filled sense-assignment sheet (export-senses); needed for polysemy splits.",
)
@click.option(
    "--kappa-merges",
    default=None,
    type=ExpandedPath(exists=True),
    help="The second adjudicator's filled kappa/merges.tsv.",
)
@click.option("--kb-csv-path", required=True, type=ExpandedPath(exists=True))
@click.option(
    "--equivalences",
    default=None,
    type=ExpandedPath(exists=True),
    help="Tier-1 equivalences; tier 2 is read after them and checked against them.",
)
@click.option("--out-dir", required=True, type=ExpandedPath())
def import_cmd(
    merges: str,
    splits_sheet: str | None,
    senses: str | None,
    kappa_merges: str | None,
    kb_csv_path: str,
    equivalences: str | None,
    out_dir: str,
) -> None:
    out = Path(out_dir)
    _refuse_existing(out)
    kb = Kb.read(kb_csv_path)
    merge_verdicts = read_merge_verdicts(merges)
    for v in merge_verdicts.values():
        kb.check_relation(v.relation_a, f"{merges}: pair {v.pair_id}")
        kb.check_relation(v.relation_b, f"{merges}: pair {v.pair_id}")
    split_verdicts = (
        read_split_verdicts(splits_sheet, kb) if splits_sheet is not None else {}
    )
    if senses is not None and splits_sheet is None:
        raise click.ClickException("--senses needs --splits-sheet")
    has_polysemy = any(v.verdict == "polysemy" for v in split_verdicts.values())
    if has_polysemy and senses is None:
        raise click.ClickException(
            "the splits sheet accepts polysemy; pass the filled --senses sheet"
        )
    sense_rows = read_senses_sheet(senses, split_verdicts) if senses is not None else []

    tier1 = None
    if equivalences is not None:
        try:
            tier1 = load_equivalences(equivalences, kb=kb.frame)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        other = sorted(set(tier1["tier"]) - {TIER_KB_IMPLIED})
        if other:
            raise click.ClickException(
                f"{equivalences} holds tiers {other}; pass the tier-1 file only"
            )
    table = tier2_equivalences(merge_verdicts, kb, tier1)

    out.mkdir(parents=True, exist_ok=True)
    equivalences_path = out / "equivalences.tier2.csv"
    table.to_csv(equivalences_path, index=False)
    senses_path = out / "senses.csv"
    pd.DataFrame(sense_rows, columns=list(SENSE_COLUMNS)).sort_values(
        ["itext", "a", "b"], kind="stable"
    ).to_csv(senses_path, index=False)
    try:
        # Every reference must assemble from what was written, with tier 1: a cycle or
        # an id with two targets is refused here rather than at scoring time.
        reloaded = load_adjudicated_merges(equivalences_path, kb=kb.frame)
        joined = reloaded if tier1 is None else combine_equivalences(tier1, reloaded)
        for name in REFERENCE_NAMES:
            load_reference(kb.frame, name, equivalences=joined)
    except ValueError as exc:
        raise click.ClickException(
            f"the adjudicated tier 2 is inconsistent: {exc}"
        ) from exc

    verdict_rows = [
        {
            "item_id": v.pair_id,
            "kind": "merge",
            "relation_a": v.relation_a,
            "relation_b": v.relation_b,
            "verdict": v.verdict,
            "broader": v.broader,
            "note": v.note,
        }
        for v in merge_verdicts.values()
    ] + [
        {
            "item_id": v.split_id,
            "kind": "split",
            "relation_a": v.relation,
            "relation_b": "",
            "verdict": v.verdict,
            "broader": "",
            "note": v.note,
        }
        for v in split_verdicts.values()
    ]
    pd.DataFrame(verdict_rows).to_csv(out / "verdicts.csv", index=False)

    summary: dict[str, object] = {
        "merge_verdicts": pd.Series(
            [v.verdict for v in merge_verdicts.values()], dtype=str
        )
        .value_counts()
        .to_dict(),
        "split_verdicts": pd.Series(
            [v.verdict for v in split_verdicts.values()], dtype=str
        )
        .value_counts()
        .to_dict(),
        "n_tier1_rows": 0 if tier1 is None else len(tier1),
        "n_synonym_rows": int((table["tier"] == TIER_SYNONYM).sum()),
        "n_subsumption_rows": int((table["tier"] == TIER_SUBSUMPTION).sum()),
        "n_sense_rows": len(sense_rows),
        **kb_provenance(kb_csv_path),
    }
    if kappa_merges is not None:
        summary["agreement"] = merge_agreement(
            merge_verdicts, read_merge_verdicts(kappa_merges)
        )
    (out / "import.json").write_text(json.dumps(summary, indent=1))
    logger.info("Wrote tier 2 to %s: %s", out, json.dumps(summary))


@main.command("agreement")
@click.option("--merges", required=True, type=ExpandedPath(exists=True))
@click.option("--other", required=True, type=ExpandedPath(exists=True))
def agreement_cmd(merges: str, other: str) -> None:
    report = merge_agreement(read_merge_verdicts(merges), read_merge_verdicts(other))
    click.echo(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
