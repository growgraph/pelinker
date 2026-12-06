"""Score the linker and the reference baselines on a verified gold file.

Runs each selected system in every regime it applies to (end-to-end span+link,
linking-only over gold spans, and the partition of gold spans) through the shared
harness, so quality and runtime come from one pass. Results are written as JSON + CSV to ``--report-dir``; keep that directory
outside this repository — measured numbers belong with the measurement writeup, not in
the package.

Systems:

- ``lexical`` — lemma match to KB labels (both regimes)
- ``encoder`` — sentence-encoder cosine top-1 over KB label+description (linking-only;
  end-to-end reuses the lexical span proposer)
- ``llm`` — LLM constrained choice over the KB (linking-only; needs the ``eval`` extra
  and a provider credential; responses are cached under ``--llm-cache-dir``). Must not
  be the model that annotated the gold, or the comparison is circular.
- ``linker`` — a fitted PELinker artifact (all regimes), with the KB-out → KB-in id
  bridge applied so entity accuracy is comparable; the partition reads its decision on
  each gold span's own window
- ``weak_clf`` — logistic regression from the linker's mention vectors to the weak-label
  relation id (linking-only, partition)
- ``kmeans`` — k-means in the linker's clustering (UMAP) space at k = the linker's
  cluster count, and in its PCA space at k in {cluster count, modelled relations}
  (linking-only through the dominant weak label of each cluster, partition)
- ``agglomerative`` — Ward clustering in the PCA space at the same two k (as ``kmeans``)
- ``kb_label_merge`` — KB relations folded by label/definition similarity, no corpus;
  each mention gets the group of its lexical id (partition only)

The embedding baselines need ``--model-path`` (encoder, transformer, cluster count) and
``--embeddings`` (the weak-labelled mention parquet(s) the linker was fitted on). They
read each gold span's vector from the same window the linker decides on; they propose no
spans, so they have no end-to-end row. "Modelled relations" is the number of relation
ids left in the training mentions after the load filters.

Ids are scored in **canonical space**: gold carries the canonical member of each converse
pair, so every system's answer is folded the same way before comparison. The KB therefore
has to be the pairs KB (``run/preprocessing/derive_inverse_pairs.py``). Direction is not
scored here — the baselines assign an id and nothing else.

Usage:

    uv run python run/eval/run_baselines.py \
        --gold <workdir>/gold/gold.verified.json \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --report-dir <workdir>/eval-runs/<run-name> \
        --systems lexical,encoder \
        --model-path <models>/pelinker.pubmedbert.1

    uv run python run/eval/run_baselines.py \
        --gold <workdir>/gold/gold.verified.json \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --report-dir <workdir>/eval-runs/<run-name> \
        --systems linker,weak_clf,kmeans,agglomerative,kb_label_merge \
        --model-path <models>/pelinker.pubmedbert.1 \
        --embeddings <workdir>/res_pubmedbert_1.parquet
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import click
import numpy as np
import pandas as pd

from pelinker.core.onto import NEGATIVE_LABEL
from pelinker.core.paths import ExpandedPath
from pelinker.eval.baselines import (
    ClusterMethod,
    EmbeddingClusterBaseline,
    EmbeddingSpace,
    EncoderKnnBaseline,
    KbLabelMerge,
    LexicalLemmaBaseline,
    LlmLinkerBaseline,
    WeakLabelClassifier,
    kb_label_to_id,
    precomputed_link_fn,
    project_embeddings,
    vector_link_fn,
)
from pelinker.eval.harness import (
    EvalRun,
    GoldDoc,
    LinkFn,
    evaluate_end_to_end,
    evaluate_linking_only,
    evaluate_partition,
    load_gold_docs,
)
from pelinker.eval.kb import canonical_id_map
from pelinker.eval.llm import DEFAULT_MODEL, DEFAULT_PROVIDER, PROVIDERS
from pelinker.eval.reference import (
    REFERENCE_NAMES,
    Granularity,
    Reference,
    load_equivalences,
    load_reference,
)

logger = logging.getLogger(__name__)

_ALL_SYSTEMS = (
    "lexical",
    "encoder",
    "llm",
    "linker",
    "weak_clf",
    "kmeans",
    "agglomerative",
    "kb_label_merge",
)
_EMBEDDING_SYSTEMS = frozenset({"weak_clf", "kmeans", "agglomerative"})
_ALL_REGIMES = ("end_to_end", "linking_only", "partition")
_GRANULARITIES: tuple[Granularity, ...] = ("relation", "relation_direction")


def _parse_list(value: str, allowed: Sequence[str], what: str) -> list[str]:
    wanted = [s.strip() for s in value.split(",") if s.strip()]
    unknown = set(wanted) - set(allowed)
    if unknown:
        raise click.ClickException(
            f"unknown {what} {sorted(unknown)}; choose from {list(allowed)}"
        )
    return wanted


def _linker_predict_fn(linker, thr_score: float):
    def predict(texts: list[str]) -> list[dict]:
        result = linker.predict(texts, threshold=thr_score)
        return [dict(row) for row in (result.entities or [])]

    return predict


def _linker_link_fn(linker, thr_score: float):
    """Linking-only: predict over the span's own text and take the covering row."""

    def link(text: str, a: int, b: int) -> str | None:
        result = linker.predict([text], threshold=thr_score)
        best: tuple[int, str] | None = None
        for row in result.entities or []:
            ra, rb = int(row["a"]), int(row["b"])
            if ra < b and a < rb:  # overlaps the gold span
                overlap = min(b, rb) - max(a, ra)
                eid = row.get("entity_id_predicted")
                if eid is not None and (best is None or overlap > best[0]):
                    best = (overlap, str(eid))
        return None if best is None else best[1]

    return link


def _memo(link_fn: LinkFn) -> LinkFn:
    """Answer each span once, so a system scored in several regimes is run once."""
    cache: dict[tuple[str, int, int], str | None] = {}

    def link(text: str, a: int, b: int) -> str | None:
        key = (text, a, b)
        if key not in cache:
            cache[key] = link_fn(text, a, b)
        return cache[key]

    return link


def clustering_specs(
    methods: Sequence[str], *, n_clusters: int, n_relations: int
) -> list[tuple[ClusterMethod, EmbeddingSpace, int]]:
    """``(method, space, k)`` for each clustering baseline to run.

    k-means runs in the clustering (UMAP) space at the linker's cluster count; k-means
    and agglomerative run in the PCA space at the cluster count and at the number of
    modelled relations (once when the two coincide).
    """
    specs: list[tuple[ClusterMethod, EmbeddingSpace, int]] = []
    if "kmeans" in methods:
        specs.append(("kmeans", "umap", n_clusters))
    cluster_methods: tuple[ClusterMethod, ...] = ("kmeans", "agglomerative")
    for method in cluster_methods:
        if method in methods:
            for k in dict.fromkeys((n_clusters, n_relations)):
                specs.append((method, "pca", k))
    return specs


def training_arrays(
    frame: pd.DataFrame,
    kb: pd.DataFrame,
    *,
    max_rows: int | None,
    seed: int,
    negative_label: str = NEGATIVE_LABEL,
) -> tuple[np.ndarray, list[str]]:
    """Mention vectors and their weak-label relation ids from a mention frame.

    Synthetic negatives are dropped, and labels are translated into KB ids (a label the
    KB does not hold drops its rows, with a warning). ``max_rows`` keeps a seeded
    subsample, in frame order.
    """
    work = frame.loc[frame["entity"].astype(str) != negative_label].reset_index(
        drop=True
    )
    ids = work["entity"].astype(str).map(kb_label_to_id(kb))
    unmapped = ids.isna()
    if unmapped.any():
        logger.warning(
            "Dropping %d training mentions whose label is not in the KB",
            int(unmapped.sum()),
        )
    work = work.loc[~unmapped].reset_index(drop=True)
    ids = ids.loc[~unmapped].reset_index(drop=True)
    if max_rows is not None and len(work) > max_rows:
        keep = np.sort(
            np.random.default_rng(seed).choice(len(work), size=max_rows, replace=False)
        )
        work = work.iloc[keep]
        ids = ids.iloc[keep]
    if len(work) == 0:
        raise ValueError("no training mentions left after filtering")
    x = np.stack(work["embed"].to_numpy()).astype(np.float32)
    return x, [str(i) for i in ids]


def _load_training_mentions(
    paths: Sequence[str],
    kb: pd.DataFrame,
    *,
    min_mentions_per_entity: int | None,
    max_rows: int | None,
    seed: int,
) -> tuple[np.ndarray, list[str]]:
    from pelinker.core.config import ClusteringOptimizationConfig
    from pelinker.search.selection import load_selection_frame

    config = ClusteringOptimizationConfig(
        drop_rare_entities=min_mentions_per_entity is not None,
        min_mentions_per_entity=min_mentions_per_entity or 1,
    )
    frame = load_selection_frame(file_paths=[Path(p) for p in paths], config=config)
    if frame is None:
        raise click.ClickException("no mention rows loaded from --embeddings")
    return training_arrays(
        frame,
        kb,
        max_rows=max_rows,
        seed=seed,
        negative_label=config.ambient_screener.negative_label,
    )


def _cached_embedder(
    linker: Any, *, use_gpu: bool
) -> Callable[[str, Sequence[tuple[int, int]]], list[np.ndarray | None]]:
    """Span vectors from the linker's windows, encoded once per text."""
    from pelinker.linker.span_linking import embed_spans

    cache: dict[tuple[str, tuple[tuple[int, int], ...]], list[np.ndarray | None]] = {}

    def embed(text: str, spans: Sequence[tuple[int, int]]) -> list[np.ndarray | None]:
        key = (text, tuple(spans))
        if key not in cache:
            cache[key] = embed_spans(linker, text, spans, use_gpu=use_gpu)
        return cache[key]

    return embed


class _Scorer:
    """Runs one link function through the linking-only and partition regimes."""

    def __init__(
        self,
        docs: Sequence[GoldDoc],
        *,
        regimes: Sequence[str],
        reference: Reference,
        granularities: Sequence[Granularity],
        canonical: dict[str, str],
    ) -> None:
        self.docs = docs
        self.regimes = regimes
        self.reference = reference
        self.granularities = granularities
        self.canonical = canonical
        self.runs: list[EvalRun] = []

    def score(
        self,
        link_fn: LinkFn,
        system: str,
        *,
        linking: bool = True,
        bridge: dict[str, str] | None = None,
        prep_seconds: float = 0.0,
    ) -> None:
        """``prep_seconds`` (fitting, batch encoding) is added to each run's time."""
        link_fn = _memo(link_fn)
        new: list[EvalRun] = []
        if linking and "linking_only" in self.regimes:
            new.append(
                evaluate_linking_only(
                    link_fn,
                    self.docs,
                    system=system,
                    predicted_id_to_kb_in=bridge,
                    canonicalize=self.canonical,
                )
            )
        if "partition" in self.regimes:
            for granularity in self.granularities:
                new.append(
                    evaluate_partition(
                        link_fn,
                        self.docs,
                        system=system,
                        reference=self.reference,
                        granularity=granularity,
                    )
                )
        self.runs.extend(
            dataclasses.replace(r, wall_seconds=r.wall_seconds + prep_seconds)
            for r in new
        )


def _run_embedding_baselines(
    scorer: _Scorer,
    wanted: Sequence[str],
    *,
    linker: Any,
    kb: pd.DataFrame,
    embeddings: Sequence[str],
    min_mentions_per_entity: int | None,
    max_train_rows: int | None,
    agglomerative_max_rows: int | None,
    weak_clf_space: str,
    seed: int,
    use_gpu: bool,
) -> None:
    transformer = linker.transformer
    if transformer is None:
        raise click.ClickException("the linker artifact has no fitted transformer")
    x_train, ids_train = _load_training_mentions(
        embeddings,
        kb,
        min_mentions_per_entity=min_mentions_per_entity,
        max_rows=max_train_rows,
        seed=seed,
    )
    n_clusters = len(linker.cluster_id_to_entity_id)
    n_relations = len(set(ids_train))
    logger.info(
        "Embedding baselines: %d training mentions, %d relations, %d linker clusters",
        len(x_train),
        n_relations,
        n_clusters,
    )
    embedder = _cached_embedder(linker, use_gpu=use_gpu)
    spaces: dict[str, np.ndarray] = {}

    def train_space(space: EmbeddingSpace | None) -> np.ndarray:
        if space is None:
            return x_train
        if space not in spaces:
            spaces[space] = project_embeddings(transformer, x_train, space)
        return spaces[space]

    def projector(
        space: EmbeddingSpace | None,
    ) -> Callable[[np.ndarray], np.ndarray] | None:
        if space is None:
            return None
        return lambda x: project_embeddings(transformer, x, space)

    # The raw mention vectors, or one of the linker's reduced spaces.
    clf_space: EmbeddingSpace | None = (
        "pca"
        if weak_clf_space == "pca"
        else "umap"
        if weak_clf_space == "umap"
        else None
    )

    if "weak_clf" in wanted:
        t0 = time.perf_counter()
        clf = WeakLabelClassifier(seed=seed).fit(train_space(clf_space), ids_train)
        link = vector_link_fn(
            scorer.docs, embedder, clf.label, project=projector(clf_space)
        )
        scorer.score(
            link,
            f"{clf.system}_{weak_clf_space}",
            prep_seconds=time.perf_counter() - t0,
        )

    for method, space, k in clustering_specs(
        wanted, n_clusters=n_clusters, n_relations=n_relations
    ):
        t0 = time.perf_counter()
        baseline = EmbeddingClusterBaseline(
            method=method,
            k=k,
            space=space,
            seed=seed,
            max_fit_rows=agglomerative_max_rows if method == "agglomerative" else None,
        ).fit(train_space(space), ids_train)
        link = vector_link_fn(
            scorer.docs, embedder, baseline.label, project=projector(space)
        )
        scorer.score(
            link,
            baseline.system,
            bridge=baseline.bridge(),
            prep_seconds=time.perf_counter() - t0,
        )


@click.command()
@click.option("--gold", required=True, type=ExpandedPath(exists=True))
@click.option("--kb-csv-path", required=True, type=ExpandedPath(exists=True))
@click.option("--report-dir", required=True, type=ExpandedPath())
@click.option("--systems", default="lexical,encoder", show_default=True)
@click.option(
    "--regimes",
    default=",".join(_ALL_REGIMES),
    show_default=True,
    help="Comma-separated subset of end_to_end, linking_only, partition.",
)
@click.option(
    "--reference",
    "reference_name",
    type=click.Choice(REFERENCE_NAMES),
    default="kb",
    show_default=True,
    help="Reference inventory gold classes are folded into (partition regime).",
)
@click.option(
    "--equivalences",
    default=None,
    type=ExpandedPath(exists=True),
    help="Equivalences file for the adj_* references.",
)
@click.option(
    "--granularities",
    default=",".join(_GRANULARITIES),
    show_default=True,
    help="Gold class granularities scored in the partition regime.",
)
@click.option("--nlp-model", default="en_core_web_lg", show_default=True)
@click.option(
    "--encoder-model",
    default="neuml/pubmedbert-base-embeddings",
    show_default=True,
)
@click.option(
    "--llm-provider",
    type=click.Choice(PROVIDERS),
    default=DEFAULT_PROVIDER,
    show_default=True,
)
@click.option("--llm-model", default=DEFAULT_MODEL, show_default=True)
@click.option("--llm-cache-dir", default=None, type=ExpandedPath(file_okay=False))
@click.option(
    "--model-path",
    default=None,
    type=ExpandedPath(),
    help="Fitted linker artifact (systems: linker and the embedding baselines).",
)
@click.option("--thr-score", default=None, type=float)
@click.option("--match-mode", default="overlap", show_default=True)
@click.option(
    "--embeddings",
    multiple=True,
    type=ExpandedPath(exists=True),
    help="Weak-labelled mention parquet(s) the linker was fitted on; repeat to fuse.",
)
@click.option(
    "--min-mentions-per-entity",
    default=None,
    type=int,
    help="Drop relations with fewer training mentions (unset: keep all).",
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
    "--weak-clf-space",
    type=click.Choice(["embed", "pca", "umap"]),
    default="embed",
    show_default=True,
)
@click.option(
    "--kb-merge-min-similarity",
    default=0.5,
    show_default=True,
    type=float,
    help="kb_label_merge joins relations above this TF-IDF cosine similarity.",
)
@click.option("--seed", default=13, show_default=True, type=int)
@click.option("--use-gpu", is_flag=True, default=False)
def main(
    gold: str,
    kb_csv_path: str,
    report_dir: str,
    systems: str,
    regimes: str,
    reference_name: str,
    equivalences: str | None,
    granularities: str,
    nlp_model: str,
    encoder_model: str,
    llm_provider: str,
    llm_model: str,
    llm_cache_dir: str | None,
    model_path: str | None,
    thr_score: float | None,
    match_mode: str,
    embeddings: tuple[str, ...],
    min_mentions_per_entity: int | None,
    max_train_rows: int,
    agglomerative_max_rows: int,
    weak_clf_space: str,
    kb_merge_min_similarity: float,
    seed: int,
    use_gpu: bool,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    wanted = _parse_list(systems, _ALL_SYSTEMS, "systems")
    wanted_regimes = _parse_list(regimes, _ALL_REGIMES, "regimes")
    parsed_granularities = _parse_list(granularities, _GRANULARITIES, "granularities")
    wanted_granularities = [g for g in _GRANULARITIES if g in parsed_granularities]

    docs = load_gold_docs(gold)
    n_spans = sum(len(d.spans) for d in docs)
    logger.info("Gold: %d docs, %d spans", len(docs), n_spans)
    kb = pd.read_csv(kb_csv_path)
    try:
        # Gold is annotated in canonical space. The baselines choose from the whole KB,
        # which still holds both members of each converse pair, so their ids are folded
        # onto the canonical member before comparison — otherwise a correct "regulated by"
        # link scores as an error and the baselines measure the vocabulary's redundancy.
        canonical = canonical_id_map(kb, kb_csv_path=kb_csv_path)
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    reference = load_reference(
        kb,
        next(n for n in REFERENCE_NAMES if n == reference_name),
        equivalences=(
            None if equivalences is None else load_equivalences(equivalences, kb=kb)
        ),
    )
    scorer = _Scorer(
        docs,
        regimes=wanted_regimes,
        reference=reference,
        granularities=wanted_granularities,
        canonical=canonical,
    )
    runs = scorer.runs
    e2e = "end_to_end" in wanted_regimes

    if {"lexical", "encoder", "llm", "kb_label_merge"} & set(wanted):
        import spacy

        nlp = spacy.load(nlp_model)
        lexical = LexicalLemmaBaseline(kb, nlp)

    if "lexical" in wanted:
        if e2e:
            runs.append(
                evaluate_end_to_end(
                    lexical.predict,
                    docs,
                    system="lexical",
                    match_mode=match_mode,
                    canonicalize=canonical,
                )
            )
        scorer.score(lexical.link, "lexical")

    if "kb_label_merge" in wanted:
        merge = KbLabelMerge(kb, min_similarity=kb_merge_min_similarity)
        # A KB-only grouping has no id of its own to project back, so it is a partition.
        scorer.score(merge.compose(lexical.link), merge.system, linking=False)

    if "encoder" in wanted:
        enc = EncoderKnnBaseline(kb, model_name=encoder_model)
        scorer.score(enc.link, "encoder_knn")

        # End-to-end: lexical spans, encoder ids — isolates the id decision.
        def encoder_predict(texts: list[str]) -> list[dict]:
            rows = []
            for itext, text in enumerate(texts):
                for a, b, _ in lexical.proposer.propose(text):
                    rows.append(
                        {
                            "itext": itext,
                            "a": a,
                            "b": b,
                            "entity_id_predicted": enc.link(text, a, b),
                        }
                    )
            return rows

        if e2e:
            runs.append(
                evaluate_end_to_end(
                    encoder_predict,
                    docs,
                    system="encoder_knn",
                    match_mode=match_mode,
                    canonicalize=canonical,
                )
            )

    if "llm" in wanted:
        cache = Path(llm_cache_dir or (Path(report_dir) / ".llm_cache"))
        llm = LlmLinkerBaseline(
            kb, model=llm_model, cache_dir=cache, provider=llm_provider
        )
        scorer.score(llm.link, f"llm:{llm_provider}:{llm_model}")

    linker = None
    if ({"linker"} | _EMBEDDING_SYSTEMS) & set(wanted):
        if model_path is None:
            raise click.ClickException(
                "--model-path is required for systems linker, weak_clf, kmeans, "
                "agglomerative"
            )
        from pelinker.model import Linker

        linker = Linker.load(model_path)

    if "linker" in wanted:
        assert linker is not None
        from pelinker.kb.kb_out import kb_out_to_kb_in_map
        from pelinker.linker.span_linking import link_spans
        from pelinker.model import DEFAULT_CLUSTER_MEMBERSHIP_THRESHOLD

        thr = (
            thr_score if thr_score is not None else DEFAULT_CLUSTER_MEMBERSHIP_THRESHOLD
        )
        bridge = (
            kb_out_to_kb_in_map(linker.kb_out_catalog)
            if linker.kb_out_catalog is not None
            else None
        )
        if not bridge:
            logger.warning(
                "No KB-out → KB-in id bridge on this artifact; entity accuracy will be "
                "undefined (see the catalog's kb_in provenance block)."
            )
        if e2e:
            runs.append(
                evaluate_end_to_end(
                    _linker_predict_fn(linker, thr),
                    docs,
                    system="pelinker",
                    match_mode=match_mode,
                    predicted_id_to_kb_in=bridge,
                    canonicalize=canonical,
                )
            )
        if "linking_only" in wanted_regimes:
            runs.append(
                evaluate_linking_only(
                    _linker_link_fn(linker, thr),
                    docs,
                    system="pelinker",
                    predicted_id_to_kb_in=bridge,
                    canonicalize=canonical,
                )
            )
        if "partition" in wanted_regimes:
            # The partition forces a decision on each gold span's own window.
            t0 = time.perf_counter()
            span_link = precomputed_link_fn(
                docs,
                lambda text, spans: [
                    s.entity_id
                    for s in link_spans(
                        linker, text, spans, threshold=thr, use_gpu=use_gpu
                    )
                ],
            )
            scorer.score(
                span_link,
                "pelinker",
                linking=False,
                prep_seconds=time.perf_counter() - t0,
            )

    if _EMBEDDING_SYSTEMS & set(wanted):
        if not embeddings:
            raise click.ClickException(
                "--embeddings is required for systems weak_clf, kmeans, agglomerative"
            )
        _run_embedding_baselines(
            scorer,
            wanted,
            linker=linker,
            kb=kb,
            embeddings=embeddings,
            min_mentions_per_entity=min_mentions_per_entity,
            max_train_rows=max_train_rows,
            agglomerative_max_rows=agglomerative_max_rows,
            weak_clf_space=weak_clf_space,
            seed=seed,
            use_gpu=use_gpu,
        )

    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "gold_path": str(gold),
        "kb_csv_path": str(kb_csv_path),
        "n_docs": len(docs),
        "n_gold_spans": n_spans,
        "match_mode": match_mode,
        "reference": reference_name,
        "seed": seed,
        "runs": [r.to_jsonable() for r in runs],
    }
    (out / "baseline_results.json").write_text(json.dumps(payload, indent=1))
    pd.DataFrame([r.to_jsonable() for r in runs]).to_csv(
        out / "baseline_results.csv", index=False
    )
    for r in runs:
        logger.info("%s", json.dumps(r.to_jsonable()))
    logger.info("Wrote %d runs to %s", len(runs), out)


if __name__ == "__main__":
    main()
