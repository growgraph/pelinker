"""Embedding-space and KB-only baselines, scored through the shared harness."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pelinker.eval.baselines import (
    EmbeddingClusterBaseline,
    KbLabelMerge,
    MentionGrouping,
    WeakLabelClassifier,
    dominant_relations,
    group_id,
    kb_label_to_id,
    precomputed_link_fn,
    vector_link_fn,
)
from pelinker.eval.composition import canonical_projection, dominant_components
from pelinker.eval.harness import (
    GoldDoc,
    evaluate_linking,
    evaluate_partition,
    id_answers,
)
from pelinker.eval.reference import load_reference
from pelinker.kb.ground_truth import GtSpan

_MODULE_PATH = Path(__file__).resolve().parents[1] / "run" / "eval" / "run_baselines.py"

RELATIONS = ("R.1", "R.2", "R.3")
CENTRES = {
    "R.1": np.array([5.0, 0.0, 0.0, 0.0]),
    "R.2": np.array([0.0, 5.0, 0.0, 0.0]),
    "R.3": np.array([0.0, 0.0, 5.0, 0.0]),
}


def _kb() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["R.1", "R.1i", "R.2", "R.3"],
            "label": ["activates", "activated by", "binds to", "is part of"],
            "description": [
                "a process that activates another",
                "a process that is activated by another",
                "physically binds to another molecule",
                "a structural part of a whole",
            ],
            "is_canonical": [True, False, True, True],
            "canonical_entity_id": ["R.1", "R.1", "R.2", "R.3"],
        }
    )


def _training(n_per: int = 20, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    x = np.concatenate(
        [CENTRES[r] + rng.normal(scale=0.3, size=(n_per, 4)) for r in RELATIONS]
    )
    return x, [r for r in RELATIONS for _ in range(n_per)]


def _gold() -> tuple[list[GoldDoc], dict[tuple[str, int, int], np.ndarray]]:
    """Two documents; each span's vector sits on its gold relation's centre."""
    docs = [
        GoldDoc(
            doc_id=0,
            text="alpha beta gamma",
            spans=(
                GtSpan(itext=0, a=0, b=5, entity_id="R.1", direction="forward"),
                GtSpan(itext=0, a=6, b=10, entity_id="R.2", direction="forward"),
            ),
        ),
        GoldDoc(
            doc_id=1,
            text="delta epsilon zeta",
            spans=(
                GtSpan(itext=1, a=0, b=5, entity_id="R.3", direction="forward"),
                GtSpan(itext=1, a=6, b=13, entity_id="R.1", direction="inverse"),
                GtSpan(itext=1, a=14, b=18, entity_id="R.2", direction="forward"),
            ),
        ),
    ]
    vectors = {
        (doc.text, s.a, s.b): CENTRES[str(s.entity_id)]
        for doc in docs
        for s in doc.spans
    }
    # The last span has no window: an abstention.
    vectors.pop(("delta epsilon zeta", 14, 18))
    return docs, vectors


class _Embedder:
    """Span vectors from a table; records which texts were encoded."""

    def __init__(self, vectors: dict[tuple[str, int, int], np.ndarray]) -> None:
        self.vectors = vectors
        self.calls: list[str] = []

    def __call__(self, text, spans):
        self.calls.append(text)
        return [self.vectors.get((text, a, b)) for a, b in spans]


def _embedder(vectors) -> _Embedder:
    return _Embedder(vectors)


# --- weak_clf ------------------------------------------------------------------------


def test_weak_clf_runs_through_both_scoring_regimes() -> None:
    x, ids = _training()
    clf = WeakLabelClassifier(seed=0).fit(x, ids)
    docs, vectors = _gold()
    link = vector_link_fn(docs, _embedder(vectors), clf.label)

    reference = load_reference(_kb(), "kb")
    linking = evaluate_linking(
        id_answers(link),
        docs,
        system=clf.system,
        reference=reference,
        projection="id",
        has_direction=False,
    )[0]
    partition = evaluate_partition(link, docs, system=clf.system, reference=reference)[
        0
    ]

    assert linking.score["n_spans"] == 5
    assert linking.score["n_linked"] == 4  # one span had no vector
    assert linking.score["strict_correct"] == 4
    assert (partition.regime, partition.score["slice"]) == ("r1", "all")
    assert partition.score["bcubed_precision"] == pytest.approx(1.0)
    assert partition.score["coverage"] == pytest.approx(4 / 5)


def test_weak_clf_groups_training_mentions_by_predicted_relation() -> None:
    x, ids = _training()
    clf = WeakLabelClassifier(seed=0).fit(x, ids)

    grouping = clf.grouping
    assert isinstance(grouping, MentionGrouping)
    assert len(grouping.mention_groups) == len(ids)
    assert [clf.classes[g] for g in grouping.mention_groups] == ids
    assert grouping.relation_groups == {}


def test_weak_clf_refuses_a_single_relation() -> None:
    with pytest.raises(ValueError, match="two relations"):
        WeakLabelClassifier().fit(np.zeros((3, 2)), ["R.1"] * 3)


# --- clustering baselines -------------------------------------------------------------


@pytest.mark.parametrize("method", ["kmeans", "agglomerative"])
def test_a_clustering_baseline_links_through_its_dominant_relation(method) -> None:
    x, ids = _training()
    baseline = EmbeddingClusterBaseline(method=method, k=3, space="pca", seed=0).fit(
        x, ids
    )
    docs, vectors = _gold()
    link = vector_link_fn(docs, _embedder(vectors), baseline.label)

    rb = _runner()
    dominant = dominant_components(baseline.membership(), canonical_projection(_kb()))
    reference = load_reference(_kb(), "kb")
    linking = evaluate_linking(
        rb.dominant_answers(link, dominant),
        docs,
        system=baseline.system,
        reference=reference,
        projection="dominant",
        has_direction=False,
    )[0]
    partition = evaluate_partition(
        link, docs, system=baseline.system, reference=reference
    )[0]

    assert baseline.system == f"{method}_pca_k3"
    assert linking.score["strict_correct"] == 4
    assert {c.margin for c in dominant.values()} == {1.0}
    assert partition.score["homogeneity"] == pytest.approx(1.0)
    assert sorted(baseline.bridge().values()) == list(RELATIONS)
    assert all(
        gid.startswith(f"{baseline.system}::G")
        for gid in baseline.grouping.mention_group_ids()
    )


@pytest.mark.parametrize("method", ["kmeans", "agglomerative"])
def test_a_clustering_baseline_is_deterministic_under_its_seed(method) -> None:
    x, ids = _training()

    def groups() -> np.ndarray:
        return (
            EmbeddingClusterBaseline(
                method=method, k=4, space="pca", seed=7, max_fit_rows=40
            )
            .fit(x, ids)
            .grouping.mention_groups
        )

    np.testing.assert_array_equal(groups(), groups())


def test_agglomerative_on_a_subsample_still_groups_every_training_row() -> None:
    x, ids = _training()
    baseline = EmbeddingClusterBaseline(
        method="agglomerative", k=3, space="pca", seed=0, max_fit_rows=15
    ).fit(x, ids)

    groups = baseline.grouping.mention_groups
    assert len(groups) == len(ids)
    assert set(groups.tolist()) == {0, 1, 2}


def test_a_clustering_baseline_refuses_more_clusters_than_rows() -> None:
    with pytest.raises(ValueError, match="cannot form"):
        EmbeddingClusterBaseline(method="kmeans", k=5, space="pca").fit(
            np.zeros((3, 2)), ["a", "b", "c"]
        )


def test_dominant_relation_breaks_ties_by_smallest_id() -> None:
    assert dominant_relations(np.array([0, 0, 1]), ["R.2", "R.1", "R.3"]) == {
        0: "R.1",
        1: "R.3",
    }


def test_vector_link_fn_projects_in_one_batch_and_encodes_each_text_once() -> None:
    docs, vectors = _gold()
    embed = _embedder(vectors)
    batches: list[int] = []

    def project(x: np.ndarray) -> np.ndarray:
        batches.append(len(x))
        return x

    link = vector_link_fn(docs, embed, lambda x: ["g"] * len(x), project=project)

    assert batches == [4]
    assert embed.calls == [d.text for d in docs]
    assert link("alpha beta gamma", 0, 5) == "g"
    assert link("delta epsilon zeta", 14, 18) is None
    with pytest.raises(ValueError, match="not precomputed"):
        link("alpha beta gamma", 1, 2)


def test_precomputed_link_fn_labels_each_document_once() -> None:
    docs, _ = _gold()
    seen: list[str] = []

    def label(text, spans):
        seen.append(text)
        return [f"{text[:1]}{a}" for a, _ in spans]

    link = precomputed_link_fn(docs, label)

    assert link("delta epsilon zeta", 6, 13) == "d6"
    assert seen == [d.text for d in docs]


# --- kb_label_merge -------------------------------------------------------------------


def test_kb_label_merge_folds_similar_labels_and_keeps_distinct_ones() -> None:
    merge = KbLabelMerge(_kb(), min_similarity=0.3)

    groups = merge.relation_groups
    assert groups["R.1"] == groups["R.1i"]
    assert len({groups["R.1"], groups["R.2"], groups["R.3"]}) == 3
    # Numbered by smallest member id, so the result does not depend on fit order.
    assert groups["R.1"] == 0


def test_kb_label_merge_is_deterministic_and_order_free() -> None:
    kb = _kb()
    shuffled = kb.sample(frac=1.0, random_state=3)

    assert KbLabelMerge(kb).relation_groups == KbLabelMerge(shuffled).relation_groups


def test_kb_label_merge_at_full_similarity_folds_nothing() -> None:
    merge = KbLabelMerge(_kb(), min_similarity=1.0)

    assert len(set(merge.relation_groups.values())) == 4


def test_kb_label_merge_grouping_reports_both_maps() -> None:
    merge = KbLabelMerge(_kb(), min_similarity=0.3)

    grouping = merge.grouping(["R.1i", "R.3", "X.9"])

    assert grouping.relation_groups == merge.relation_groups
    g = grouping.mention_groups
    assert g[0] == merge.relation_groups["R.1i"]
    assert g[2] == len(set(merge.relation_groups.values()))  # unknown: own group


def test_kb_label_merge_scores_as_a_partition_over_another_linker() -> None:
    merge = KbLabelMerge(_kb(), min_similarity=0.3)
    docs, _ = _gold()
    answers = {
        ("alpha beta gamma", 0, 5): "R.1",
        ("alpha beta gamma", 6, 10): "R.2",
        ("delta epsilon zeta", 0, 5): "R.3",
        ("delta epsilon zeta", 6, 13): "R.1i",
        ("delta epsilon zeta", 14, 18): None,
    }

    def lexical(text, a, b):
        return answers[(text, a, b)]

    link = merge.compose(lexical)
    run = evaluate_partition(
        link, docs, system=merge.system, reference=load_reference(_kb(), "kb")
    )[0]

    assert link("delta epsilon zeta", 6, 13) == group_id(merge.system, 0)
    assert link("delta epsilon zeta", 14, 18) is None
    # The converse member's mention joins its relation's group: no merge error.
    assert run.score["bcubed_precision"] == pytest.approx(1.0)


def test_kb_label_to_id_resolves_a_shared_label_to_the_smallest_id() -> None:
    kb = pd.DataFrame(
        {"entity_id": ["B.2", "A.1"], "label": ["binds", "binds"], "description": ""}
    )
    assert kb_label_to_id(kb) == {"binds": "A.1"}


# --- runner wiring --------------------------------------------------------------------


def _runner():
    spec = importlib.util.spec_from_file_location("run_baselines", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_clustering_specs_cover_both_spaces_and_both_k() -> None:
    rb = _runner()

    specs = rb.clustering_specs(
        ["kmeans", "agglomerative"], n_clusters=12, n_relations=30
    )

    assert specs == [
        ("kmeans", "umap", 12),
        ("kmeans", "pca", 12),
        ("kmeans", "pca", 30),
        ("agglomerative", "pca", 12),
        ("agglomerative", "pca", 30),
    ]
    assert rb.clustering_specs(["agglomerative"], n_clusters=5, n_relations=5) == [
        ("agglomerative", "pca", 5)
    ]


def test_training_arrays_drop_negatives_map_labels_and_subsample_by_seed() -> None:
    rb = _runner()
    frame = pd.DataFrame(
        {
            "entity": [
                "activates",
                "__NEGATIVE__",
                "binds to",
                "unknown",
                "activated by",
            ],
            "embed": [np.full(3, float(i)) for i in range(5)],
        }
    )

    x, ids = rb.training_arrays(frame, _kb(), max_rows=None, seed=0)
    assert ids == ["R.1", "R.2", "R.1i"]
    assert x.shape == (3, 3)

    x2, ids2 = rb.training_arrays(frame, _kb(), max_rows=2, seed=5)
    x3, ids3 = rb.training_arrays(frame, _kb(), max_rows=2, seed=5)
    assert ids2 == ids3 and len(ids2) == 2
    np.testing.assert_array_equal(x2, x3)


# --- spaces and span vectors ----------------------------------------------------------


def _transformer(*, skip_umap: bool):
    from pelinker.clustering.transform import EmbeddingTransformer, TransformConfig

    x, _ = _training()
    config = TransformConfig(
        pca_components=3,
        umap_components=2,
        umap_seed=0,
        skip_umap=skip_umap,
        cluster_viz_components=2,
    )
    return EmbeddingTransformer(config).fit(x), x


def test_project_embeddings_under_skip_umap_reads_pca_as_the_clustering_space() -> None:
    from pelinker.eval.baselines import project_embeddings

    transformer, x = _transformer(skip_umap=True)

    pca = project_embeddings(transformer, x, "pca")
    umap = project_embeddings(transformer, x, "umap")

    assert pca.shape == (len(x), 3)
    np.testing.assert_allclose(pca, umap)


def test_kmeans_runs_in_the_umap_space_of_a_fitted_transformer() -> None:
    from pelinker.eval.baselines import project_embeddings

    transformer, x = _transformer(skip_umap=False)
    _, ids = _training()
    space = project_embeddings(transformer, x, "umap")
    baseline = EmbeddingClusterBaseline(method="kmeans", k=3, space="umap", seed=0).fit(
        space, ids
    )
    docs, vectors = _gold()
    link = vector_link_fn(
        docs,
        _embedder(vectors),
        baseline.label,
        project=lambda v: project_embeddings(transformer, v, "umap"),
    )

    run = evaluate_partition(
        link, docs, system=baseline.system, reference=load_reference(_kb(), "kb")
    )[0]

    assert space.shape == (len(x), 2)
    assert run.score["n_scored"] == 5


def test_embed_spans_returns_the_vector_of_each_spans_window(monkeypatch) -> None:
    import torch

    from pelinker.core.onto import MentionCandidate
    from pelinker.linker.span_linking import embed_spans
    from pelinker.model import Linker

    linker = Linker()
    windows = [(0, 5), (6, 10)]
    mentions = [
        MentionCandidate(mention="m", a=a, b=b, a_abs=a, b_abs=b, itext=0)
        for a, b in windows
    ]
    matrix = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    monkeypatch.setattr(
        linker,
        "encode_windows",
        lambda texts, max_length=None, *, use_gpu=False: (matrix, mentions),
    )

    out = embed_spans(linker, "alpha beta", [(6, 10), (0, 4), (40, 45)])

    np.testing.assert_array_equal(out[0], [0.0, 1.0])
    np.testing.assert_array_equal(out[1], [1.0, 0.0])  # overlap fallback
    assert out[2] is None
    assert embed_spans(linker, "alpha beta", []) == []


def test_the_runner_scores_every_embedding_baseline_through_the_harness(
    monkeypatch,
) -> None:
    import torch

    from pelinker.core.onto import MentionCandidate
    from pelinker.model import Linker

    rb = _runner()
    transformer, x = _transformer(skip_umap=True)
    _, ids = _training()
    docs, vectors = _gold()
    linker = Linker()
    linker.transformer = transformer
    linker.cluster_id_to_entity_id = {0: "K.0", 1: "K.1", 2: "K.2"}

    def encode_windows(texts, max_length=None, *, use_gpu=False):
        (text,) = texts
        keys = [k for k in vectors if k[0] == text]
        mentions = [
            MentionCandidate(mention="m", a=a, b=b, a_abs=a, b_abs=b, itext=0)
            for _, a, b in keys
        ]
        matrix = torch.tensor(np.stack([vectors[k] for k in keys]), dtype=torch.float32)
        return matrix, mentions

    monkeypatch.setattr(linker, "encode_windows", encode_windows)
    monkeypatch.setattr(rb, "_load_training_mentions", lambda *args, **kwargs: (x, ids))
    ctx = rb.RunContext(
        docs=docs,
        kb=_kb(),
        report_dir=Path("unused"),
        regimes=["r1", "r2"],
        options={
            "embeddings": ["unused.parquet"],
            "min_mentions_per_entity": None,
            "max_train_rows": None,
            "agglomerative_max_rows": None,
            "weak_clf_space": "pca",
            "seed": 0,
            "use_gpu": False,
        },
    )
    ctx._cache["linker"] = linker
    plan = rb.ScoringPlan(
        regimes=["r1", "r2"],
        references=[load_reference(_kb(), "kb")],
        granularities=["relation"],
        canonical={"R.1i": "R.1"},
        match_mode="overlap",
        margin_cut=None,
        min_class_mentions=5,
        weighted=False,
    )

    runs = [
        run
        for name in ("weak_clf", "kmeans", "agglomerative")
        for system in rb.SYSTEM_BUILDERS[name](ctx)
        for run in rb.score_system(system, docs, plan)
    ]

    systems = {(r.system, r.regime) for r in runs if r.score["slice"] == "all"}
    assert systems == {
        (s, regime)
        for s in (
            "weak_clf_pca",
            "kmeans_umap_k3",
            "kmeans_pca_k3",
            "agglomerative_pca_k3",
        )
        for regime in ("r1", "r2")
    }
    for run in runs:
        if run.regime == "r2" and run.score["slice"] == "all":
            # Toy clusters are clean: every committed answer is right.
            assert run.score["strict_correct"] == run.score["n_linked"]
            assert run.score["t_hat_correct"] == run.score["strict_correct"]
