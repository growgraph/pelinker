"""Score the linker and the reference baselines on a verified gold file.

Runs each selected system in every regime it applies to through the shared harness
(:mod:`pelinker.eval.harness`), so quality and runtime come from one pass:

- ``r1`` — the partition the system induces on the gold spans, against the gold classes
  under each ``--reference`` at each ``--granularities``;
- ``r2`` — each answer as a KB link: strict (canonical space) and in T̂ space, with
  direction for systems that emit one, stratified by dominant margin;
- ``e2e`` — span proposal plus linking on raw text.

Each regime writes ``<regime>.json`` and ``<regime>.csv`` to ``--report-dir``, one row per
system × reference × slice (× granularity in R1). Running the linker also writes the
gold-composed catalog ``rho_gold.json`` and its rows ``rho_gold.assignments.csv``. Keep
that directory outside this repository — measured numbers belong with the measurement
writeup, not in the package.

Systems (:data:`SYSTEM_BUILDERS`; a new system is one builder and one entry there):

- ``lexical`` — lemma match to KB labels (all regimes)
- ``encoder`` — sentence-encoder cosine top-1 over KB label+description (all regimes;
  end-to-end reuses the lexical span proposer)
- ``llm`` — an LLM links every gold span of a document in one call, choosing a
  canonical KB id and a direction (R1, R2; :mod:`pelinker.eval.llm_linker`). Needs the
  ``eval`` extra and a provider credential; ``--llm-base-url`` for an
  ``openai-compatible`` endpoint. Responses are cached under ``--llm-cache-dir``, shared
  with ``run/eval/link_llm.py``. Must not be a model that annotated the gold, or the
  comparison is circular.
- ``linker`` — a fitted PELinker artifact (all regimes). R1 and R2 force a decision on
  each gold span's own window. The span is given, so the negative screener does not
  apply; an abstention by the OOV gate, the head or the threshold is a singleton in R1
  and not linked in R2. End-to-end keeps every gate. R2 and end-to-end project clusters through the catalog's
  dominant map in canonical space; R2 reads each span's direction from the linker's
  own decision on it. Two R2-only rows ablate the direction on the same decisions:
  ``pelinker.dir_cluster`` (the cluster's majority direction from the catalog) and
  ``pelinker.dir_forward`` (always ``forward``).
- ``weak_clf`` — logistic regression from the linker's mention vectors to the weak-label
  relation id (R1, R2)
- ``kmeans`` — k-means in the linker's clustering (UMAP) space at k = the linker's
  cluster count, and in its PCA space at k in {cluster count, modelled relations} (R1,
  and R2 through each cluster's dominant weak label)
- ``agglomerative`` — Ward clustering in the PCA space at the same two k (as ``kmeans``)
- ``kb_label_merge`` — KB relations folded by label/definition similarity, no corpus;
  each mention gets the group of its lexical id (R1 only)

The embedding baselines need ``--model-path`` (encoder, transformer, cluster count) and
``--embeddings`` (the weak-labelled mention parquet(s) the linker was fitted on). They
read each gold span's vector from the same window the linker decides on; they propose no
spans, so they have no end-to-end row. "Modelled relations" is the number of relation
ids left in the training mentions after the load filters.

Ids are compared in **canonical space**: gold carries the canonical member of each
converse pair, so every system's answer is folded the same way before comparison. The KB
therefore has to be the pairs KB (``run/preprocessing/derive_inverse_pairs.py``).

Usage:

    uv run python run/eval/run_baselines.py \
        --gold <workdir>/gold/gold.verified.json \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --report-dir <workdir>/eval-runs/<run-name> \
        --systems lexical,encoder

    uv run python run/eval/run_baselines.py \
        --gold <workdir>/gold/gold.verified.json \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --report-dir <workdir>/eval-runs/<run-name> \
        --systems linker,weak_clf,kmeans,agglomerative,kb_label_merge \
        --reference kb,adj_syn --equivalences <equivalences.csv> \
        --model-path <models>/pelinker.pubmedbert.1 \
        --embeddings <workdir>/res_pubmedbert_1.parquet
"""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
    WeakLabelClassifier,
    kb_label_to_id,
    precomputed_answer_fn,
    precomputed_link_fn,
    project_embeddings,
    vector_link_fn,
)
from pelinker.eval.harness import (
    ABSTAIN,
    REGIME_E2E,
    REGIME_R1,
    REGIME_R2,
    REGIMES,
    AnswerFn,
    EvalRun,
    GoldDoc,
    LinkAnswer,
    LinkFn,
    PredictFn,
    evaluate_end_to_end,
    evaluate_linking,
    evaluate_partition,
    gold_class_sizes,
    id_answers,
    load_gold_docs,
    with_inclusion_probabilities,
)
from pelinker.eval.kb import canonical_id_map
from pelinker.eval.llm import DEFAULT_MODEL, DEFAULT_PROVIDER, PROVIDERS
from pelinker.eval.reference import (
    REFERENCE_NAMES,
    Granularity,
    Reference,
    ReferenceName,
    combine_equivalences,
    load_adjudicated_merges,
    load_equivalences,
    load_reference,
    load_senses,
)
from pelinker.kb.registry import kb_provenance

if TYPE_CHECKING:
    from pelinker.linker.span_linking import SpanLink

logger = logging.getLogger(__name__)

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


def _memo(fn: Callable[[str, int, int], Any]) -> Callable[[str, int, int], Any]:
    """Answer each span once, so a system scored in several regimes is run once."""
    cache: dict[tuple[str, int, int], Any] = {}

    def call(text: str, a: int, b: int) -> Any:
        key = (text, a, b)
        if key not in cache:
            cache[key] = fn(text, a, b)
        return cache[key]

    return call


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


# --- systems -------------------------------------------------------------------------


@dataclass
class System:
    """One scored system: what it answers in each regime it takes part in.

    A regime whose answer is ``None`` gets no row for this system.
    """

    name: str
    link: LinkFn | None = None
    """R1: the system's label per span (KB id, cluster or group id), ``None`` = abstain."""
    answer: AnswerFn | None = None
    """R2: the system's link per span."""
    predict: PredictFn | None = None
    """E2E: spans and ids proposed on raw text."""
    e2e_bridge: dict[str, str] | None = None
    """E2E: emitted id → KB id, for a system that emits cluster ids."""
    projection: str = "id"
    """How R2 answers reach the KB: ``id`` (emitted directly) or ``dominant``."""
    has_direction: bool = False
    modelled: frozenset[str] | None = None
    """Canonical ids the system can emit; ``None``: every KB relation."""
    prep_seconds: float = 0.0
    """Fitting or batch encoding, added to each run's time."""


@dataclass
class RunContext:
    """Inputs shared by the system builders; heavy resources load once, on first use."""

    docs: list[GoldDoc]
    kb: pd.DataFrame
    report_dir: Path
    regimes: Sequence[str]
    options: dict[str, Any]
    artifacts: dict[str, Any] = field(default_factory=dict)
    """File name → JSON payload or frame, written to the report directory."""
    _cache: dict[str, Any] = field(default_factory=dict)

    def _once(self, key: str, make: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def lexical(self) -> LexicalLemmaBaseline:
        def make() -> LexicalLemmaBaseline:
            import spacy

            return LexicalLemmaBaseline(self.kb, spacy.load(self.options["nlp_model"]))

        return self._once("lexical", make)

    def linker(self) -> Any:
        def make() -> Any:
            model_path = self.options["model_path"]
            if model_path is None:
                raise click.ClickException(
                    "--model-path is required for systems linker, weak_clf, kmeans, "
                    "agglomerative"
                )
            from pelinker.model import Linker

            return Linker.load(model_path)

        return self._once("linker", make)

    def threshold(self) -> float:
        from pelinker.model import DEFAULT_CLUSTER_MEMBERSHIP_THRESHOLD

        thr = self.options["thr_score"]
        return DEFAULT_CLUSTER_MEMBERSHIP_THRESHOLD if thr is None else float(thr)

    def training(self) -> tuple[np.ndarray, list[str]]:
        def make() -> tuple[np.ndarray, list[str]]:
            if not self.options["embeddings"]:
                raise click.ClickException(
                    "--embeddings is required for systems weak_clf, kmeans, "
                    "agglomerative"
                )
            return _load_training_mentions(
                self.options["embeddings"],
                self.kb,
                min_mentions_per_entity=self.options["min_mentions_per_entity"],
                max_rows=self.options["max_train_rows"],
                seed=self.options["seed"],
            )

        return self._once("training", make)

    def transformer(self) -> Any:
        transformer = self.linker().transformer
        if transformer is None:
            raise click.ClickException("the linker artifact has no fitted transformer")
        return transformer

    def embedder(self) -> Callable[..., list[np.ndarray | None]]:
        return self._once(
            "embedder",
            lambda: _cached_embedder(self.linker(), use_gpu=self.options["use_gpu"]),
        )

    def train_space(self, space: EmbeddingSpace | None) -> np.ndarray:
        x_train, _ = self.training()
        if space is None:
            return x_train
        return self._once(
            f"space:{space}",
            lambda: project_embeddings(self.transformer(), x_train, space),
        )

    def projector(
        self, space: EmbeddingSpace | None
    ) -> Callable[[np.ndarray], np.ndarray] | None:
        if space is None:
            return None
        transformer = self.transformer()
        return lambda x: project_embeddings(transformer, x, space)

    def clustering_specs(
        self, methods: Sequence[str]
    ) -> list[tuple[ClusterMethod, EmbeddingSpace, int]]:
        """:func:`clustering_specs` at the linker's cluster count and modelled relations."""
        _, ids_train = self.training()
        return clustering_specs(
            methods,
            n_clusters=len(self.linker().cluster_id_to_entity_id),
            n_relations=len(set(ids_train)),
        )

    def fit_clustering(
        self, method: ClusterMethod, space: EmbeddingSpace, k: int
    ) -> EmbeddingClusterBaseline:
        """One clustering baseline, fitted on the training mentions in ``space``."""
        _, ids_train = self.training()
        return EmbeddingClusterBaseline(
            method=method,
            k=k,
            space=space,
            seed=self.options["seed"],
            max_fit_rows=(
                self.options["agglomerative_max_rows"]
                if method == "agglomerative"
                else None
            ),
        ).fit(self.train_space(space), ids_train)


def _canonical_ids(ctx: RunContext, ids: Sequence[str]) -> frozenset[str]:
    canonical = canonical_id_map(ctx.kb)
    return frozenset(canonical.get(i, i) for i in ids)


def build_lexical(ctx: RunContext) -> list[System]:
    lexical = ctx.lexical()
    return [
        System(
            name="lexical",
            link=lexical.link,
            answer=id_answers(lexical.link),
            predict=lexical.predict,
        )
    ]


def build_kb_label_merge(ctx: RunContext) -> list[System]:
    merge = KbLabelMerge(ctx.kb, min_similarity=ctx.options["kb_merge_min_similarity"])
    # A KB-only grouping has no id of its own to project back, so it is a partition.
    return [System(name=merge.system, link=merge.compose(ctx.lexical().link))]


def build_encoder(ctx: RunContext) -> list[System]:
    enc = EncoderKnnBaseline(ctx.kb, model_name=ctx.options["encoder_model"])
    proposer = ctx.lexical().proposer

    # End-to-end: lexical spans, encoder ids — isolates the id decision.
    def predict(texts: list[str]) -> list[dict]:
        return [
            {
                "itext": itext,
                "a": a,
                "b": b,
                "entity_id_predicted": enc.link(text, a, b),
            }
            for itext, text in enumerate(texts)
            for a, b, _ in proposer.propose(text)
        ]

    return [
        System(
            name="encoder_knn",
            link=enc.link,
            answer=id_answers(enc.link),
            predict=predict,
        )
    ]


def build_llm(ctx: RunContext) -> list[System]:
    from pelinker.eval.llm import LLMIncompleteError
    from pelinker.eval.llm_linker import KbLlmLinker

    o = ctx.options
    cache = Path(o["llm_cache_dir"] or (ctx.report_dir / ".llm_cache"))
    try:
        linker = KbLlmLinker(
            ctx.kb,
            cache_dir=cache,
            provider=o["llm_provider"],
            model=o["llm_model"],
            base_url=o["llm_base_url"],
        )
    except ValueError as err:
        raise click.ClickException(str(err)) from err

    def answer_spans(text: str, spans: Sequence[tuple[int, int]]) -> list[LinkAnswer]:
        return [
            LinkAnswer(relation=link.entity_id, direction=link.direction)
            for link in linker.link_spans(text, spans)
        ]

    # Every document is linked once, here; the R1 labels below replay the cache.
    start = time.perf_counter()
    try:
        answer = precomputed_answer_fn(ctx.docs, answer_spans)
        link = precomputed_link_fn(ctx.docs, linker.label_spans)
    except LLMIncompleteError as err:
        raise click.ClickException(
            f"{err}; re-run with a larger output limit through run/eval/link_llm.py "
            "(--max-tokens), which fills the same cache"
        ) from err
    return [
        System(
            name=f"llm:{o['llm_provider']}:{o['llm_model']}",
            link=link,
            answer=answer,
            has_direction=True,
            prep_seconds=time.perf_counter() - start,
        )
    ]


def build_linker(ctx: RunContext) -> list[System]:
    from pelinker.eval.composition import (
        canonical_projection,
        dominant_components,
        gold_assignments,
        link_gold_spans,
        modelled_relations,
        rho_gold,
    )
    from pelinker.kb.classes import DIRECTION_FORWARD
    from pelinker.kb.kb_out import fit_provenance_from_catalog, kb_out_to_reldir_map

    linker = ctx.linker()
    catalog = linker.kb_out_catalog
    if not isinstance(catalog, dict) or "entity_membership" not in catalog:
        raise click.ClickException(
            "the linker artifact has no KB-out catalog with entity_membership; R2 and "
            "end-to-end cannot project its clusters onto the KB"
        )
    try:
        projection = canonical_projection(ctx.kb, key="label")
        dominant = dominant_components(catalog["entity_membership"], projection)
        modelled = modelled_relations(catalog["entity_membership"], projection)
    except ValueError as err:
        raise click.ClickException(f"linker catalog: {err}") from err

    t0 = time.perf_counter()
    links = link_gold_spans(
        linker, ctx.docs, threshold=ctx.threshold(), use_gpu=ctx.options["use_gpu"]
    )
    prep = time.perf_counter() - t0
    table = {
        (doc.text, link.a, link.b): link
        for doc, doc_links in zip(ctx.docs, links)
        for link in doc_links
    }

    def link_fn(text: str, a: int, b: int) -> str | None:
        return table[(text, a, b)].entity_id

    def answers(direction_of: Callable[[SpanLink], str | None]) -> AnswerFn:
        def answer(text: str, a: int, b: int) -> LinkAnswer:
            link = table[(text, a, b)]
            if link.entity_id is None:
                return ABSTAIN
            component = dominant.get(link.entity_id)
            if component is None:
                raise ValueError(
                    f"cluster {link.entity_id!r} is not in the catalog's composition"
                )
            return LinkAnswer(
                relation=component.relation,
                direction=direction_of(link),
                margin=component.margin,
            )

        return answer

    cluster_direction = {
        eid: direction for eid, (_, direction) in kb_out_to_reldir_map(catalog).items()
    }
    # Direction ablation: the same span decisions and projection, two simpler rules.
    ablations = [
        System(
            name=f"pelinker{suffix}",
            answer=answers(rule),
            projection="dominant",
            has_direction=True,
            modelled=modelled,
        )
        for suffix, rule in (
            (".dir_cluster", lambda link: cluster_direction.get(str(link.entity_id))),
            (".dir_forward", lambda link: DIRECTION_FORWARD),
        )
    ]

    assignments = gold_assignments(ctx.docs, links, ctx.kb)
    ctx.artifacts["rho_gold.assignments.csv"] = assignments
    ctx.artifacts["rho_gold.json"] = rho_gold(
        assignments,
        ctx.kb,
        kb_config=linker.kb_config,
        fit_provenance=fit_provenance_from_catalog(catalog),
    )
    return [
        System(
            name="pelinker",
            link=link_fn,
            answer=answers(lambda link: link.direction),
            predict=_linker_predict_fn(linker, ctx.threshold()),
            e2e_bridge={
                eid: c.relation for eid, c in dominant.items() if c.relation is not None
            },
            projection="dominant",
            has_direction=linker.direction_head is not None,
            modelled=modelled,
            prep_seconds=prep,
        ),
        *ablations,
    ]


def build_weak_clf(ctx: RunContext) -> list[System]:
    choice = ctx.options["weak_clf_space"]
    space: EmbeddingSpace | None = (
        "pca" if choice == "pca" else "umap" if choice == "umap" else None
    )
    _, ids_train = ctx.training()
    t0 = time.perf_counter()
    clf = WeakLabelClassifier(seed=ctx.options["seed"]).fit(
        ctx.train_space(space), ids_train
    )
    link = vector_link_fn(
        ctx.docs, ctx.embedder(), clf.label, project=ctx.projector(space)
    )
    return [
        System(
            name=f"{clf.system}_{choice}",
            link=link,
            answer=id_answers(link),
            modelled=_canonical_ids(ctx, ids_train),
            prep_seconds=time.perf_counter() - t0,
        )
    ]


def _build_clustering(ctx: RunContext, method: ClusterMethod) -> list[System]:
    from pelinker.eval.composition import (
        canonical_projection,
        dominant_components,
        modelled_relations,
    )

    projection = canonical_projection(ctx.kb)
    systems: list[System] = []
    for method_, space, k in ctx.clustering_specs([method]):
        t0 = time.perf_counter()
        baseline = ctx.fit_clustering(method_, space, k)
        link = vector_link_fn(
            ctx.docs, ctx.embedder(), baseline.label, project=ctx.projector(space)
        )
        membership = baseline.membership()
        systems.append(
            System(
                name=baseline.system,
                link=link,
                answer=dominant_answers(
                    link, dominant_components(membership, projection)
                ),
                projection="dominant",
                modelled=modelled_relations(membership, projection),
                prep_seconds=time.perf_counter() - t0,
            )
        )
    return systems


def dominant_answers(link: LinkFn, dominant: dict[str, Any]) -> AnswerFn:
    """R2 answers of a clustering system, through its dominant map."""

    def answer(text: str, a: int, b: int) -> LinkAnswer:
        emitted = link(text, a, b)
        if emitted is None:
            return ABSTAIN
        component = dominant[emitted]
        return LinkAnswer(relation=component.relation, margin=component.margin)

    return answer


def build_kmeans(ctx: RunContext) -> list[System]:
    return _build_clustering(ctx, "kmeans")


def build_agglomerative(ctx: RunContext) -> list[System]:
    return _build_clustering(ctx, "agglomerative")


SYSTEM_BUILDERS: dict[str, Callable[[RunContext], list[System]]] = {
    "lexical": build_lexical,
    "encoder": build_encoder,
    "llm": build_llm,
    "linker": build_linker,
    "weak_clf": build_weak_clf,
    "kmeans": build_kmeans,
    "agglomerative": build_agglomerative,
    "kb_label_merge": build_kb_label_merge,
}
"""``--systems`` name → builder. To add a system, write a builder returning
:class:`System` records and add its entry here."""


# --- scoring -------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoringPlan:
    regimes: Sequence[str]
    references: Sequence[Reference]
    granularities: Sequence[Granularity]
    canonical: dict[str, str]
    match_mode: str
    margin_cut: float | None
    min_class_mentions: int
    weighted: bool


def score_system(
    system: System, docs: Sequence[GoldDoc], plan: ScoringPlan
) -> list[EvalRun]:
    """Every row ``system`` gets under ``plan``."""
    runs: list[EvalRun] = []
    if REGIME_R1 in plan.regimes and system.link is not None:
        link = _memo(system.link)
        for reference in plan.references:
            for granularity in plan.granularities:
                runs.extend(
                    evaluate_partition(
                        link,
                        docs,
                        system=system.name,
                        reference=reference,
                        granularity=granularity,
                        modelled=system.modelled,
                        min_class_mentions=plan.min_class_mentions,
                        weighted=plan.weighted,
                    )
                )
    if REGIME_R2 in plan.regimes and system.answer is not None:
        answer = _memo(system.answer)
        for reference in plan.references:
            runs.extend(
                evaluate_linking(
                    answer,
                    docs,
                    system=system.name,
                    reference=reference,
                    projection=system.projection,
                    has_direction=system.has_direction,
                    modelled=system.modelled,
                    min_class_mentions=plan.min_class_mentions,
                    margin_cut=plan.margin_cut,
                )
            )
    if REGIME_E2E in plan.regimes and system.predict is not None:
        runs.append(
            evaluate_end_to_end(
                system.predict,
                docs,
                system=system.name,
                match_mode=plan.match_mode,
                predicted_id_to_kb_in=system.e2e_bridge,
                canonicalize=plan.canonical,
            )
        )
    return [
        dataclasses.replace(r, wall_seconds=r.wall_seconds + system.prep_seconds)
        for r in runs
    ]


def build_references(
    kb: pd.DataFrame,
    names: Sequence[str],
    *,
    docs: Sequence[GoldDoc],
    equivalences: str | None,
    adjudication: str | None,
    senses: str | None,
) -> list[Reference]:
    """One :class:`Reference` per name, from tier 0 plus the tier files given.

    Raises:
        click.ClickException: An ``adj_*`` reference without any tier file, which would
            score G_KB under another name.
    """
    frames = []
    if equivalences is not None:
        frames.append(load_equivalences(equivalences, kb=kb))
    if adjudication is not None:
        frames.append(load_adjudicated_merges(adjudication, kb=kb))
    folded = combine_equivalences(*frames) if frames else None
    sense_map = (
        None
        if senses is None
        else load_senses(senses, spans=[s for d in docs for s in d.spans])
    )
    if folded is None and sense_map is None and any(n != "kb" for n in names):
        raise click.ClickException(
            "references other than kb need --equivalences, --adjudication or --senses"
        )
    out: list[Reference] = []
    for name in names:
        ref_name: ReferenceName = next(n for n in REFERENCE_NAMES if n == name)
        out.append(load_reference(kb, ref_name, equivalences=folded, senses=sense_map))
    return out


def write_reports(
    out: Path,
    runs: Sequence[EvalRun],
    *,
    regimes: Sequence[str],
    meta: dict[str, Any],
    extra: dict[str, dict[str, Any]],
    artifacts: dict[str, Any],
) -> None:
    """``<regime>.json`` + ``<regime>.csv`` per regime, plus the artifacts."""
    out.mkdir(parents=True, exist_ok=True)
    for regime in regimes:
        rows = [r.to_jsonable() for r in runs if r.regime == regime]
        payload = {**meta, **extra.get(regime, {}), "runs": rows}
        (out / f"{regime}.json").write_text(json.dumps(payload, indent=1))
        pd.DataFrame(rows).to_csv(out / f"{regime}.csv", index=False)
    for name, value in artifacts.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(out / name, index=False)
        else:
            (out / name).write_text(json.dumps(value, indent=1))


def _inclusion_manifest(path: str) -> dict[int, float]:
    frame = pd.read_csv(path)
    missing = {"doc_id", "p_incl"} - set(frame.columns)
    if missing:
        raise click.ClickException(f"{path}: missing columns {sorted(missing)}")
    return {
        int(d): float(p)
        for d, p in zip(frame["doc_id"], frame["p_incl"])
        if not pd.isna(p)
    }


@click.command()
@click.option("--gold", required=True, type=ExpandedPath(exists=True))
@click.option("--kb-csv-path", required=True, type=ExpandedPath(exists=True))
@click.option("--report-dir", required=True, type=ExpandedPath())
@click.option(
    "--systems",
    default="lexical,encoder",
    show_default=True,
    help=f"Comma-separated subset of {', '.join(SYSTEM_BUILDERS)}.",
)
@click.option(
    "--regimes",
    default=",".join(REGIMES),
    show_default=True,
    help="Comma-separated subset of r1 (partition), r2 (linking), e2e (end to end).",
)
@click.option(
    "--reference",
    "references",
    default="kb",
    show_default=True,
    help=f"Comma-separated reference inventories, of {', '.join(REFERENCE_NAMES)}.",
)
@click.option(
    "--equivalences",
    default=None,
    type=ExpandedPath(exists=True),
    help="Tier-1 equivalences file (entity_id,equivalent_to,tier,note).",
)
@click.option(
    "--adjudication",
    default=None,
    type=ExpandedPath(exists=True),
    help="Tier-2 merge verdicts, in the equivalences format (synonym|subsumption).",
)
@click.option(
    "--senses",
    default=None,
    type=ExpandedPath(exists=True),
    help="Tier-2 sense assignments (itext,a,b,entity_id,sense,note).",
)
@click.option(
    "--granularities",
    default=",".join(_GRANULARITIES),
    show_default=True,
    help="Gold class granularities scored in R1.",
)
@click.option(
    "--margin-cut",
    default=None,
    type=click.FloatRange(0.0, 1.0),
    help="R2: a dominant margin below this counts as an abstention (unset: no cut).",
)
@click.option(
    "--min-class-mentions",
    default=5,
    show_default=True,
    type=click.IntRange(min=1),
    help="Class-size floor of the min-class slice.",
)
@click.option(
    "--sample-manifest",
    default=None,
    type=ExpandedPath(exists=True),
    help="CSV with doc_id,p_incl: weights R1 by 1/p_incl.",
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
    "--llm-base-url",
    default=None,
    help="Endpoint for --llm-provider openai-compatible.",
)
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
    references: str,
    equivalences: str | None,
    adjudication: str | None,
    senses: str | None,
    granularities: str,
    margin_cut: float | None,
    min_class_mentions: int,
    sample_manifest: str | None,
    **options: Any,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    wanted = _parse_list(systems, tuple(SYSTEM_BUILDERS), "systems")
    wanted_regimes = [
        r for r in REGIMES if r in _parse_list(regimes, REGIMES, "regimes")
    ]
    reference_names = _parse_list(references, REFERENCE_NAMES, "references")
    parsed_granularities = _parse_list(granularities, _GRANULARITIES, "granularities")
    wanted_granularities = [g for g in _GRANULARITIES if g in parsed_granularities]

    docs = load_gold_docs(gold)
    try:
        if sample_manifest is not None:
            docs = with_inclusion_probabilities(
                docs, _inclusion_manifest(sample_manifest)
            )
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    has_p = [d.p_incl is not None for d in docs]
    if any(has_p) and not all(has_p):
        raise click.ClickException("some gold documents carry p_incl and others do not")
    weighted = bool(docs) and all(has_p)
    n_spans = sum(len(d.spans) for d in docs)
    logger.info("Gold: %d docs, %d spans", len(docs), n_spans)
    kb = pd.read_csv(kb_csv_path)
    try:
        # Gold is annotated in canonical space. Systems choose from the whole KB, which
        # still holds both members of each converse pair, so their ids are folded onto
        # the canonical member before comparison.
        canonical = canonical_id_map(kb, kb_csv_path=kb_csv_path)
        reference_list = build_references(
            kb,
            reference_names,
            docs=docs,
            equivalences=equivalences,
            adjudication=adjudication,
            senses=senses,
        )
    except ValueError as err:
        raise click.ClickException(str(err)) from err

    plan = ScoringPlan(
        regimes=wanted_regimes,
        references=reference_list,
        granularities=wanted_granularities,
        canonical=canonical,
        match_mode=options["match_mode"],
        margin_cut=margin_cut,
        min_class_mentions=min_class_mentions,
        weighted=weighted,
    )
    ctx = RunContext(
        docs=docs,
        kb=kb,
        report_dir=Path(report_dir),
        regimes=wanted_regimes,
        options=options,
    )
    runs: list[EvalRun] = []
    for name in wanted:
        for system in SYSTEM_BUILDERS[name](ctx):
            runs.extend(score_system(system, docs, plan))

    meta = {
        "gold_path": str(gold),
        **kb_provenance(kb_csv_path),
        "n_docs": len(docs),
        "n_gold_spans": n_spans,
        "references": reference_names,
        "equivalences": equivalences,
        "adjudication": adjudication,
        "senses": senses,
        "margin_cut": margin_cut,
        "min_class_mentions": min_class_mentions,
        "weighted": weighted,
        "match_mode": options["match_mode"],
        "seed": options["seed"],
    }
    extra = {
        REGIME_R1: {
            "gold_class_sizes": {
                ref.name: {
                    g: gold_class_sizes(docs, ref, g) for g in wanted_granularities
                }
                for ref in reference_list
            }
        }
    }
    write_reports(
        Path(report_dir),
        runs,
        regimes=wanted_regimes,
        meta=meta,
        extra=extra,
        artifacts=ctx.artifacts,
    )
    logger.info("Wrote %d runs to %s", len(runs), report_dir)


if __name__ == "__main__":
    main()
