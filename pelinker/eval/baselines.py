"""Reference baselines for the gold evaluation.

All three baselines share one span proposer (:class:`LexicalSpanProposer`, lemma-window
matching against KB labels — the same idea the linker's stage (A) uses), and differ only
in how a span gets its id:

- :class:`LexicalLemmaBaseline` — the trivial baseline: the id of the KB label whose
  lemma sequence the span matches.
- :class:`EncoderKnnBaseline` — embed the span's context window and the KB's
  ``label: description`` strings with a sentence encoder; cosine top-1.
- :class:`LlmLinkerBaseline` — ask an LLM to pick an id from the full KB for the marked
  mention; disk-cached, so re-scoring is free. Configure a different model (ideally a
  different family) from the one that pre-annotated the gold, or the comparison is
  circular. Provider seam and credentials: :mod:`pelinker.eval.llm`.

The embedding-space baselines reuse the mention vectors and weak labels PELinker is fitted
on, and the KB-only baseline uses the KB alone:

- :class:`WeakLabelClassifier` (``weak_clf``) — logistic regression from mention vectors
  to the weak-label relation id: the same supervision, without clustering.
- :class:`EmbeddingClusterBaseline` — k-means or agglomerative clustering at a fixed
  ``k`` in the linker's PCA or clustering (UMAP) space.
- :class:`KbLabelMerge` (``kb_label_merge``) — KB relations folded by label/definition
  similarity, with no corpus.

Each yields a :class:`MentionGrouping` and reaches the harness as a link function.

Heavy imports (spaCy models, sentence-transformers, the LLM SDK, UMAP) happen at
construction or call time, never at module import.
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np
import pandas as pd

from pelinker.eval.harness import GoldDoc, LinkAnswer
from pelinker.eval.kb_prompt import render_kb_catalog
from pelinker.eval.llm import DEFAULT_PROVIDER, complete

if TYPE_CHECKING:
    from pelinker.clustering.transform import EmbeddingTransformer

_MAX_WINDOW = 4
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _label_records(kb: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(entity_id, label, description) rows with a usable label."""
    out: list[tuple[str, str, str]] = []
    for _, r in kb.iterrows():
        label = r.get("label")
        if pd.isna(label) or not str(label).strip():
            continue
        desc = "" if pd.isna(r.get("description")) else str(r["description"])
        out.append((str(r["entity_id"]), str(label), desc))
    return out


class LexicalSpanProposer:
    """Lemma-window span proposal over KB labels — shared by every baseline's e2e run."""

    def __init__(self, kb: pd.DataFrame, nlp: Any) -> None:
        self._nlp = nlp
        self._index: dict[tuple[str, ...], str] = {}
        # Sorted so a duplicated label resolves to the smallest id, deterministically.
        for entity_id, label, _ in sorted(_label_records(kb)):
            doc = nlp(label)
            lemmas = tuple(
                t.lemma_.lower() for t in doc if not (t.is_punct or t.is_space)
            )
            if 0 < len(lemmas) <= _MAX_WINDOW:
                self._index.setdefault(lemmas, entity_id)

    def lookup_lemmas(self, lemmas: tuple[str, ...]) -> str | None:
        return self._index.get(lemmas)

    def propose(self, text: str) -> list[tuple[int, int, str]]:
        """Non-overlapping ``(a, b, entity_id)`` spans, longest match first."""
        doc = self._nlp(text)
        tokens = [t for t in doc if not (t.is_punct or t.is_space)]
        lemmas = [t.lemma_.lower() for t in tokens]
        taken: set[int] = set()
        spans: list[tuple[int, int, str]] = []
        for width in range(_MAX_WINDOW, 0, -1):
            for i in range(len(tokens) - width + 1):
                if any(j in taken for j in range(i, i + width)):
                    continue
                entity_id = self._index.get(tuple(lemmas[i : i + width]))
                if entity_id is None:
                    continue
                a = tokens[i].idx
                b = tokens[i + width - 1].idx + len(tokens[i + width - 1])
                spans.append((a, b, entity_id))
                taken.update(range(i, i + width))
        return sorted(spans)

    def predict(self, texts: list[str]) -> list[dict[str, Any]]:
        """End-to-end prediction rows in the scorer's shape."""
        rows: list[dict[str, Any]] = []
        for itext, text in enumerate(texts):
            for a, b, entity_id in self.propose(text):
                rows.append(
                    {"itext": itext, "a": a, "b": b, "entity_id_predicted": entity_id}
                )
        return rows


class LexicalLemmaBaseline:
    """Trivial baseline: the span's id is the id of the lemma-matched KB label."""

    def __init__(self, kb: pd.DataFrame, nlp: Any) -> None:
        self._proposer = LexicalSpanProposer(kb, nlp)
        self._nlp = nlp

    @property
    def proposer(self) -> LexicalSpanProposer:
        return self._proposer

    def link(self, text: str, a: int, b: int) -> str | None:
        """Id for a given span: exact lemma match, else the longest matching sub-window.

        The back-off matters for fairness. Gold spans are annotated as whole predicate
        phrases ("is activated by") while KB labels are often the bare form
        ("activated"), so an exact-only baseline would abstain on precisely the mentions
        the task is about — making the comparison a strawman rather than a floor.
        """
        doc = self._nlp(text[a:b])
        lemmas = [t.lemma_.lower() for t in doc if not (t.is_punct or t.is_space)]
        exact = self._proposer.lookup_lemmas(tuple(lemmas))
        if exact is not None:
            return exact
        for width in range(min(len(lemmas), _MAX_WINDOW), 0, -1):
            for i in range(len(lemmas) - width + 1):
                hit = self._proposer.lookup_lemmas(tuple(lemmas[i : i + width]))
                if hit is not None:
                    return hit
        return None

    def predict(self, texts: list[str]) -> list[dict[str, Any]]:
        return self._proposer.predict(texts)


class EncoderKnnBaseline:
    """Sentence-encoder cosine top-1 of the mention against the KB label strings.

    Two defaults are deliberate, and both were chosen by sweeping them on gold rather
    than assumed:

    - ``context_chars=0`` — the mention is embedded alone. Padding it with surrounding
      sentence text makes the vector a function of the *sentence* rather than the
      predicate: adjacent mentions then collapse onto the same prediction, and accuracy
      falls off a cliff as the window grows.
    - ``include_description=False`` — labels are matched bare. A KB description is prose
      about the relation, and concatenating it pulls the label vector away from the
      surface form the mention actually resembles.

    Getting these wrong turns a competitive baseline into a strawman, which is precisely
    the failure the baseline exists to rule out.
    """

    def __init__(
        self,
        kb: pd.DataFrame,
        *,
        model_name: str = "neuml/pubmedbert-base-embeddings",
        context_chars: int = 0,
        include_description: bool = False,
        min_similarity: float | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._context_chars = context_chars
        self._min_similarity = min_similarity
        records = _label_records(kb)
        self._entity_ids = [eid for eid, _, _ in records]
        self._model = SentenceTransformer(model_name)
        label_texts = [
            f"{label}: {desc}" if (include_description and desc) else label
            for _, label, desc in records
        ]
        kb_matrix = np.asarray(
            self._model.encode(label_texts, batch_size=32, show_progress_bar=False)
        )
        self._kb_matrix = kb_matrix / np.linalg.norm(kb_matrix, axis=1, keepdims=True)

    def _context(self, text: str, a: int, b: int) -> str:
        lo = max(0, a - self._context_chars)
        hi = min(len(text), b + self._context_chars)
        return text[lo:hi]

    def link(self, text: str, a: int, b: int) -> str | None:
        vec = np.asarray(
            self._model.encode([self._context(text, a, b)], show_progress_bar=False)
        )[0]
        vec = vec / np.linalg.norm(vec)
        sims = self._kb_matrix @ vec
        best = int(np.argmax(sims))
        if self._min_similarity is not None and sims[best] < self._min_similarity:
            return None
        return self._entity_ids[best]


class LlmLinkerBaseline:
    """LLM constrained choice over the KB for a marked mention; disk-cached."""

    _SYSTEM_TEMPLATE = (
        "You link predicate mentions in biomedical text to a fixed list of relations.\n\n"
        "Relations (numbered; label in quotes):\n\n"
        "{kb_table}\n\n"
        "The user message contains a passage with ONE mention marked between 【 and 】. "
        "Reply with the single best-matching relation label, copied exactly and without "
        "quotes, or NONE if no relation fits. Reply with only that label."
    )

    def __init__(
        self,
        kb: pd.DataFrame,
        *,
        model: str,
        cache_dir: pathlib.Path | str,
        provider: str = DEFAULT_PROVIDER,
        context_chars: int = 240,
    ) -> None:
        records = _label_records(kb)
        # Labels, not ids, and rendered through the same cleaner the annotator uses: a
        # baseline handicapped by a messier prompt than the system it is compared with
        # is not a baseline, it is a strawman.
        self._label_index = {label.strip().casefold(): eid for eid, label, _ in records}
        self._system = self._SYSTEM_TEMPLATE.replace(
            "{kb_table}", render_kb_catalog(kb)
        )
        self._model_name = model
        self._provider = provider
        self._cache_dir = pathlib.Path(cache_dir)
        self._context_chars = context_chars

    def link(self, text: str, a: int, b: int) -> str | None:
        lo = max(0, a - self._context_chars)
        hi = min(len(text), b + self._context_chars)
        marked = text[lo:a] + "【" + text[a:b] + "】" + text[b:hi]
        raw = complete(
            system=self._system,
            user=marked,
            cache_dir=self._cache_dir,
            provider=self._provider,
            model=self._model_name,
            max_output_tokens=64,
        )
        answer = _FENCE_RE.sub("", raw.strip()).strip().strip('"')
        if not answer or answer.upper() == "NONE":
            return None
        return self._label_index.get(answer.casefold())


# --- Embedding-space and KB-only baselines -------------------------------------------
#
# These baselines answer "does clustering earn its place?" with the same mention vectors
# and the same supervision PELinker has. Each one produces a uniform grouping
# (:class:`MentionGrouping`) and a labelling of new vectors, and reaches the harness as a
# :data:`~pelinker.eval.harness.LinkFn`, so it is scored by the same path as the linker.

EmbeddingSpace = Literal["pca", "umap"]
"""Where a clustering baseline runs: the linker's PCA output, or the space HDBSCAN sees."""

ClusterMethod = Literal["kmeans", "agglomerative"]

GROUP_SEPARATOR = "::G"
"""Joins a baseline's name and a group number in a group id (``kmeans_pca_k12::G0003``)."""

SpanEmbedder = Callable[[str, Sequence[tuple[int, int]]], list[np.ndarray | None]]
"""(text, spans) → one vector per span, ``None`` where the span has no vector."""

SpanLabeller = Callable[[str, Sequence[tuple[int, int]]], list[str | None]]
"""(text, spans) → one id per span, ``None`` to abstain."""


def group_id(system: str, group: int) -> str:
    """The string id of ``group`` of ``system``, as emitted to the scorer."""
    return f"{system}{GROUP_SEPARATOR}{group:04d}"


@dataclass(frozen=True)
class MentionGrouping:
    """Uniform output of a grouping baseline, for scoring and for pooling candidate pairs.

    Attributes:
        system: The baseline's name; every group id starts with it.
        mention_groups: One integer group per training mention, aligned with the rows
            the baseline was fitted on. A group is any set of mentions the baseline puts
            together: a cluster, a predicted relation, or a folded set of KB relations.
        relation_groups: KB relation id → group, for a baseline that groups relations
            rather than mentions (``kb_label_merge``); empty otherwise.
    """

    system: str
    mention_groups: np.ndarray
    relation_groups: Mapping[str, int] = field(default_factory=dict)

    def mention_group_ids(self) -> list[str]:
        """The group id of every training mention."""
        return [group_id(self.system, int(g)) for g in self.mention_groups]


def kb_label_to_id(kb: pd.DataFrame) -> dict[str, str]:
    """KB label → entity id; a label shared by several ids resolves to the smallest.

    Weak labels in a mention frame are KB labels, so the embedding baselines translate
    them into ids before training.
    """
    out: dict[str, str] = {}
    for entity_id, label, _ in sorted(_label_records(kb)):
        out.setdefault(label, entity_id)
    return out


def dominant_relations(
    groups: np.ndarray, relation_ids: Sequence[str]
) -> dict[int, str]:
    """Group → its most frequent relation id (ties: the smallest id).

    This is the projection onto KB ids that linking accuracy needs, read the same way
    as the linker's dominant-component map.
    """
    if len(groups) != len(relation_ids):
        raise ValueError(
            f"got {len(groups)} groups for {len(relation_ids)} relation ids"
        )
    counts: dict[int, dict[str, int]] = {}
    for g, rel in zip(groups, relation_ids):
        per = counts.setdefault(int(g), {})
        per[str(rel)] = per.get(str(rel), 0) + 1
    return {
        g: min(per.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        for g, per in counts.items()
    }


def project_embeddings(
    transformer: EmbeddingTransformer, embeddings: np.ndarray, space: EmbeddingSpace
) -> np.ndarray:
    """``embeddings`` in the fitted linker's PCA space or clustering (UMAP) space.

    The clustering space is what HDBSCAN sees: the UMAP image, or the PCA output when the
    transformer skips UMAP.
    """
    from pelinker.clustering.transform import score_transform_artifacts

    frame = pd.DataFrame({"embed": list(np.asarray(embeddings))})
    artifacts = score_transform_artifacts(
        frame, transformer, include_umap=space == "umap"
    )
    if space == "pca":
        return np.asarray(artifacts.pca_reduced)
    return np.asarray(artifacts.umap_clustering)


class WeakLabelClassifier:
    """Logistic regression from mention vectors to the weak-label relation id.

    It sees the same vectors and the same supervision as the clustering, so its margin
    over PELinker (or PELinker's over it) says whether clustering earns its place over
    plain classification. Inputs are standardized; the fit is seeded.
    """

    system = "weak_clf"

    def __init__(self, *, seed: int = 0, c: float = 1.0, max_iter: int = 1000) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self._model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c, max_iter=max_iter, random_state=seed),
        )
        self._classes: list[str] = []
        self._grouping: MentionGrouping | None = None

    def fit(self, x: np.ndarray, relation_ids: Sequence[str]) -> WeakLabelClassifier:
        labels = [str(r) for r in relation_ids]
        if len(set(labels)) < 2:
            raise ValueError("weak_clf needs at least two relations to classify")
        self._model.fit(np.asarray(x), labels)
        self._classes = [str(c) for c in self._model.classes_]
        index = {c: i for i, c in enumerate(self._classes)}
        groups = np.array([index[p] for p in self.label(x)], dtype=np.int64)
        self._grouping = MentionGrouping(system=self.system, mention_groups=groups)
        return self

    @property
    def grouping(self) -> MentionGrouping:
        """Training mentions grouped by their predicted relation (group = class index)."""
        if self._grouping is None:
            raise ValueError("weak_clf is not fitted")
        return self._grouping

    @property
    def classes(self) -> list[str]:
        """Relation id of each group, by group number."""
        return list(self._classes)

    def label(self, x: np.ndarray) -> list[str]:
        """Predicted relation id per row."""
        return [str(p) for p in self._model.predict(np.asarray(x))]


class EmbeddingClusterBaseline:
    """k-means or agglomerative (Ward) clustering of mention vectors at a fixed ``k``.

    New vectors are assigned with ``KMeans.predict``, or, for agglomerative clustering,
    to the nearest cluster centroid. Agglomerative clustering is quadratic in rows, so
    with ``max_fit_rows`` it clusters a seeded subsample and assigns the remaining
    training rows the same way as new vectors.

    Emitted ids are group ids; :meth:`bridge` projects them onto the dominant weak-label
    relation for linking accuracy.
    """

    def __init__(
        self,
        *,
        method: ClusterMethod,
        k: int,
        space: str,
        seed: int = 0,
        max_fit_rows: int | None = None,
    ) -> None:
        if k < 2:
            raise ValueError(f"k must be >= 2, got {k}")
        if method not in ("kmeans", "agglomerative"):
            raise ValueError(f"unknown clustering method {method!r}")
        self.method: ClusterMethod = method
        self.k = k
        self.space = space
        self.seed = seed
        self.max_fit_rows = max_fit_rows
        self._kmeans: Any = None
        self._centroids: np.ndarray | None = None
        self._grouping: MentionGrouping | None = None
        self._dominant: dict[int, str] = {}
        self._relation_ids: list[str] = []

    @property
    def system(self) -> str:
        return f"{self.method}_{self.space}_k{self.k}"

    def fit(
        self, x: np.ndarray, relation_ids: Sequence[str]
    ) -> EmbeddingClusterBaseline:
        from sklearn.cluster import AgglomerativeClustering, KMeans

        x = np.asarray(x, dtype=np.float64)
        if len(x) != len(relation_ids):
            raise ValueError(f"got {len(x)} vectors for {len(relation_ids)} labels")
        fit_idx = np.arange(len(x))
        if self.max_fit_rows is not None and len(x) > self.max_fit_rows:
            rng = np.random.default_rng(self.seed)
            fit_idx = np.sort(rng.choice(len(x), size=self.max_fit_rows, replace=False))
        if len(fit_idx) < self.k:
            raise ValueError(f"{len(fit_idx)} rows cannot form {self.k} clusters")
        x_fit = x[fit_idx]
        if self.method == "kmeans":
            self._kmeans = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed)
            self._kmeans.fit(x_fit)
        else:
            fit_labels = AgglomerativeClustering(
                n_clusters=self.k, linkage="ward"
            ).fit_predict(x_fit)
            self._centroids = np.stack(
                [x_fit[fit_labels == g].mean(axis=0) for g in range(self.k)]
            )
        groups = self.assign(x)
        if self.method == "agglomerative":
            # Rows the tree saw keep the tree's label, not their nearest centroid's.
            groups[fit_idx] = fit_labels
        self._grouping = MentionGrouping(system=self.system, mention_groups=groups)
        self._relation_ids = [str(r) for r in relation_ids]
        self._dominant = dominant_relations(groups, self._relation_ids)
        return self

    @property
    def grouping(self) -> MentionGrouping:
        if self._grouping is None:
            raise ValueError(f"{self.system} is not fitted")
        return self._grouping

    def assign(self, x: np.ndarray) -> np.ndarray:
        """Group number per row."""
        x = np.asarray(x, dtype=np.float64)
        if self._kmeans is not None:
            return np.asarray(self._kmeans.predict(x), dtype=np.int64)
        if self._centroids is None:
            raise ValueError(f"{self.system} is not fitted")
        d2 = ((x[:, None, :] - self._centroids[None, :, :]) ** 2).sum(axis=2)
        return np.asarray(np.argmin(d2, axis=1), dtype=np.int64)

    def label(self, x: np.ndarray) -> list[str]:
        """Group id per row."""
        return [group_id(self.system, int(g)) for g in self.assign(x)]

    def bridge(self) -> dict[str, str]:
        """Group id → dominant weak-label relation id among its training mentions."""
        return {group_id(self.system, g): rel for g, rel in self._dominant.items()}

    def membership(self) -> dict[str, list[dict[str, Any]]]:
        """Weak-label composition of the groups, in a KB-out catalog's
        ``entity_membership`` shape: relation id → one row per group it has mentions in.
        """
        groups = self.grouping.mention_groups
        cells: dict[tuple[str, int], int] = {}
        for g, rel in zip(groups, self._relation_ids):
            cells[(rel, int(g))] = cells.get((rel, int(g)), 0) + 1
        group_total: dict[int, int] = {}
        rel_total: dict[str, int] = {}
        for (rel, g), n in cells.items():
            group_total[g] = group_total.get(g, 0) + n
            rel_total[rel] = rel_total.get(rel, 0) + n
        out: dict[str, list[dict[str, Any]]] = {}
        for (rel, g), n in sorted(cells.items()):
            out.setdefault(rel, []).append(
                {
                    "cluster_id": g,
                    "entity_id": group_id(self.system, g),
                    "within_cluster_fraction": n / group_total[g],
                    "capture_fraction": n / rel_total[rel],
                }
            )
        return out


class KbLabelMerge:
    """KB relations folded by the similarity of their label and definition; no corpus.

    Each relation is the text ``label: description``, vectorized by TF-IDF over
    character n-grams within words (so inflections of one verb share most features);
    relations are joined by average-linkage agglomerative clustering on cosine distance,
    cut where similarity drops below ``min_similarity``. Deterministic and offline.

    It is a KB-only transformation: whatever PELinker gains over it comes from usage.
    It cannot split a relation. A mention reaches a group through the relation another
    linker assigns it (:meth:`compose`), or, for training mentions, its weak label.
    """

    system = "kb_label_merge"

    def __init__(self, kb: pd.DataFrame, *, min_similarity: float = 0.5) -> None:
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        if not 0.0 < min_similarity <= 1.0:
            raise ValueError(f"min_similarity must be in (0, 1], got {min_similarity}")
        records = sorted(_label_records(kb))
        if not records:
            raise ValueError("the KB has no labelled relation")
        ids = [eid for eid, _, _ in records]
        texts = [f"{label}: {desc}" if desc else label for _, label, desc in records]
        if len(records) == 1:
            labels = np.zeros(1, dtype=np.int64)
        else:
            tfidf = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
            ).fit_transform(texts)
            distance = np.clip(1.0 - cosine_similarity(tfidf), 0.0, None)
            labels = AgglomerativeClustering(
                n_clusters=None,
                metric="precomputed",
                linkage="average",
                distance_threshold=1.0 - min_similarity,
            ).fit_predict(distance)
        # Renumber groups by their smallest member id, so numbering does not depend on
        # the clustering's internal order.
        first: dict[int, str] = {}
        for eid, g in zip(ids, labels):
            first.setdefault(int(g), eid)
        order = {g: i for i, g in enumerate(sorted(first, key=lambda g: first[g]))}
        self.relation_groups: dict[str, int] = {
            eid: order[int(g)] for eid, g in zip(ids, labels)
        }
        self.min_similarity = min_similarity

    def grouping(self, relation_ids: Sequence[str]) -> MentionGrouping:
        """Mentions grouped through their relation ids (e.g. weak labels).

        An id the KB does not hold gets its own group, numbered after the KB's groups in
        sorted id order.
        """
        n_kb = len(set(self.relation_groups.values()))
        unknown = sorted({str(r) for r in relation_ids} - set(self.relation_groups))
        extra = {eid: n_kb + i for i, eid in enumerate(unknown)}
        groups = np.array(
            [
                self.relation_groups.get(str(r), extra.get(str(r), -1))
                for r in relation_ids
            ],
            dtype=np.int64,
        )
        return MentionGrouping(
            system=self.system,
            mention_groups=groups,
            relation_groups=dict(self.relation_groups),
        )

    def group_of(self, relation_id: str | None) -> str | None:
        """Group id of a relation id; an id outside the KB is its own group."""
        if relation_id is None:
            return None
        g = self.relation_groups.get(relation_id)
        if g is None:
            return f"{self.system}{GROUP_SEPARATOR}{relation_id}"
        return group_id(self.system, g)

    def compose(self, link_fn: Callable[[str, int, int], str | None]):
        """A link function that emits the group of the relation ``link_fn`` assigns."""

        def link(text: str, a: int, b: int) -> str | None:
            return self.group_of(link_fn(text, a, b))

        return link


_T = TypeVar("_T")


def _precompute(
    docs: Sequence[GoldDoc],
    per_doc: Callable[[str, Sequence[tuple[int, int]]], Sequence[_T]],
) -> Callable[[str, int, int], _T]:
    table: dict[tuple[str, int, int], _T] = {}
    for doc in docs:
        spans = [(s.a, s.b) for s in doc.spans]
        outs = per_doc(doc.text, spans)
        if len(outs) != len(spans):
            raise ValueError(f"got {len(outs)} answers for {len(spans)} spans")
        for (a, b), out in zip(spans, outs):
            table[(doc.text, a, b)] = out
    return _lookup(table)


def precomputed_link_fn(
    docs: Sequence[GoldDoc], label_spans: SpanLabeller
) -> Callable[[str, int, int], str | None]:
    """Label every gold span once, document by document; the result is a lookup.

    A link function the harness calls per span would otherwise encode a document once
    per span. The lookup refuses a span it was not built for.
    """
    return _precompute(docs, label_spans)


SpanAnswerer = Callable[[str, Sequence[tuple[int, int]]], list[LinkAnswer]]
"""(text, spans) → one R2 answer per span."""


def precomputed_answer_fn(
    docs: Sequence[GoldDoc], answer_spans: SpanAnswerer
) -> Callable[[str, int, int], LinkAnswer]:
    """:func:`precomputed_link_fn` for R2 answers (a KB id with a direction)."""
    return _precompute(docs, answer_spans)


def vector_link_fn(
    docs: Sequence[GoldDoc],
    embed_spans: SpanEmbedder,
    label: Callable[[np.ndarray], Sequence[str]],
    *,
    project: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Callable[[str, int, int], str | None]:
    """Embed every gold span, project and label the vectors in one batch; a lookup.

    A span without a vector (``embed_spans`` returned ``None``) is an abstention, the
    same outcome the linker has on it.
    """
    keys: list[tuple[str, int, int]] = []
    vectors: list[np.ndarray] = []
    table: dict[tuple[str, int, int], str | None] = {}
    for doc in docs:
        spans = [(s.a, s.b) for s in doc.spans]
        for (a, b), vec in zip(spans, embed_spans(doc.text, spans)):
            if vec is None:
                table[(doc.text, a, b)] = None
                continue
            keys.append((doc.text, a, b))
            vectors.append(np.asarray(vec, dtype=np.float32))
    if vectors:
        x = np.stack(vectors)
        if project is not None:
            x = project(x)
        for key, out in zip(keys, label(x)):
            table[key] = str(out)
    return _lookup(table)


def _lookup(
    table: dict[tuple[str, int, int], _T],
) -> Callable[[str, int, int], _T]:
    def link(text: str, a: int, b: int) -> _T:
        try:
            return table[(text, a, b)]
        except KeyError:
            raise ValueError(
                f"span ({a}, {b}) was not precomputed for this text"
            ) from None

    return link
