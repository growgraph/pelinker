"""The R3 pool driver: sources, label resolution, split choice, and its outputs' readers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from pelinker.core.onto import SimplifiedToken
from pelinker.eval.baselines import MentionGrouping

_EVAL = Path(__file__).resolve().parents[1] / "run" / "eval"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _EVAL / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dp = _load("draw_pool")
rs = _load("revision_sheet")


@pytest.fixture
def kb() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entity_id": ["R.1", "R.1i", "R.2", "R.3", "R.4", "R.5"],
            "label": [
                "regulates",
                "regulated by",
                "binds",
                "positively regulates",
                "induces",
                "interacts with",
            ],
            "description": ["", "", "", "", "", ""],
            "is_canonical": [True, False, True, True, True, True],
            "canonical_entity_id": ["R.1", "R.1", "R.2", "R.3", "R.4", "R.5"],
            "is_symmetric": [False, False, False, False, False, True],
        }
    )


@pytest.fixture
def kb_path(kb: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "kb.pairs.csv"
    kb.to_csv(path, index=False)
    return path


def _persistence_rows() -> list[dict]:
    def row(size, kind, keys, clusters, persistent):
        return {
            "min_cluster_size": size,
            "kind": kind,
            "keys": keys,
            "reference_cluster_ids": clusters,
            "draws": "0;1;2;3",
            "n_occurrences": 4 if persistent else 1,
            "n_draws": 4,
            "min_draws": 4,
            "persistent": persistent,
        }

    return [
        row(5, "merge", "binds;induces", "3", True),
        row(5, "merge", "induces;regulates", "4", False),
        row(10, "merge", "positively regulates;regulates", "1", True),
        row(20, "merge", "binds;regulates", "2", False),
        # induces|forward: persistent at three sizes; shown at the largest.
        row(5, "split", "induces|forward", "1;2", True),
        row(10, "split", "induces|forward", "3;4", True),
        row(20, "split", "induces|forward", "5;6", True),
        # regulates: both voices persist; only the higher-ranked class is taken.
        row(5, "split", "regulates|inverse", "7;8", True),
        row(10, "split", "regulates|inverse", "7;9", True),
        row(5, "split", "regulates|forward", "1;3", True),
        # a symmetric relation's class key is its label alone.
        row(10, "split", "interacts with", "2;5", True),
        row(20, "split", "binds|forward", "1;2", False),
    ]


@pytest.fixture
def persistence_path(tmp_path: Path) -> Path:
    path = tmp_path / "persistence_proposals.csv"
    pd.DataFrame(_persistence_rows()).to_csv(path, index=False)
    return path


# --- label → id ----------------------------------------------------------------------


def test_canonical_labels_resolve_to_canonical_ids(kb: pd.DataFrame) -> None:
    ids = dp.canonical_ids_by_label(kb)

    assert dp.resolve_label("regulates", ids, "here") == "R.1"
    assert "regulated by" not in ids


@pytest.mark.parametrize("label", ["regulated by", "unknown relation"])
def test_a_converse_or_unknown_label_is_refused(kb: pd.DataFrame, label: str) -> None:
    with pytest.raises(ValueError, match="not the label of a canonical"):
        dp.resolve_label(label, dp.canonical_ids_by_label(kb), "here")


def test_a_merge_naming_an_unknown_label_is_refused(
    kb: pd.DataFrame, persistence_path: Path
) -> None:
    table = dp.read_persistence(persistence_path)
    table.loc[0, "keys"] = "binds;transmogrifies"

    with pytest.raises(ValueError, match="transmogrifies"):
        dp.pelinker_sources(table, dp.canonical_ids_by_label(kb))


def test_persistence_without_its_columns_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "p.csv"
    pd.DataFrame({"kind": ["merge"], "keys": ["a;b"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing columns"):
        dp.read_persistence(path)


# --- sources -------------------------------------------------------------------------


def test_one_pelinker_source_per_size_holds_its_persistent_merges(
    kb: pd.DataFrame, persistence_path: Path
) -> None:
    sources = dp.pelinker_sources(
        dp.read_persistence(persistence_path), dp.canonical_ids_by_label(kb)
    )

    assert sources == {
        "pelinker_mcs5": {("R.2", "R.4")},
        "pelinker_mcs10": {("R.1", "R.3")},
        "pelinker_mcs20": set(),
    }


def test_annotator_confusion_folds_converses_and_drops_agreement(
    kb: pd.DataFrame,
) -> None:
    from pelinker.eval.kb import canonical_id_map

    docs_a = [
        {
            "doc_id": 1,
            "text": "x",
            "ground_truth": [
                {"a": 0, "b": 5, "entity_id": "R.1"},  # B: converse member → agree
                {"a": 10, "b": 15, "entity_id": "R.1i"},  # B: R.3 → (R.1, R.3)
                {"a": 20, "b": 25, "entity_id": "R.2"},  # B: no span
            ],
        },
        # B never annotated this document.
        {
            "doc_id": 2,
            "text": "y",
            "ground_truth": [{"a": 0, "b": 5, "entity_id": "R.4"}],
        },
    ]
    docs_b = [
        {
            "doc_id": 1,
            "text": "x",
            "ground_truth": [
                {"a": 1, "b": 5, "entity_id": "R.1i"},
                {"a": 10, "b": 14, "entity_id": "R.3"},
                {"a": 30, "b": 35, "entity_id": "R.5"},  # A: no span
            ],
        }
    ]

    pairs = dp.annotator_confusion_pairs(docs_a, docs_b, canonical_id_map(kb))

    assert pairs == {("R.1", "R.3")}


def test_fold_pairs_refuses_an_id_outside_the_kb(kb: pd.DataFrame) -> None:
    from pelinker.eval.kb import canonical_id_map

    with pytest.raises(ValueError, match="R.99"):
        dp.fold_pairs([("R.1", "R.99")], canonical_id_map(kb))


def _token(lemma: str, pos: str, is_stop: bool = False) -> SimplifiedToken:
    return SimplifiedToken(
        ix=0, ix_end=1, text=lemma, lemma=lemma, tag="", pos=pos, is_stop=is_stop
    )


def test_content_lemmas_drop_stop_words_adpositions_and_punctuation() -> None:
    tokens = [
        _token("Positively", "ADV"),
        _token("regulate", "VERB"),
        _token("by", "ADP", is_stop=True),
        _token("through", "ADP"),
        _token("be", "AUX", is_stop=True),
        _token("-", "PUNCT"),
    ]

    assert dp.content_lemmas(tokens) == frozenset({"positively", "regulate"})


def test_shared_lemma_pairs_relations_sharing_any_content_lemma() -> None:
    lemmas = {
        "R.1": frozenset({"regulate"}),
        "R.3": frozenset({"positively", "regulate"}),
        "R.6": frozenset({"positively", "correlate"}),
        "R.2": frozenset({"bind"}),
        "R.7": frozenset(),
    }

    assert dp.shared_lemma_pairs(lemmas) == {("R.1", "R.3"), ("R.3", "R.6")}


def test_assignment_pairs_apply_the_component_floors_in_canonical_space(
    kb: pd.DataFrame,
) -> None:
    from pelinker.eval.kb import canonical_id_map

    # Group 0: R.1 (3 active + 3 converse mentions, folded) and R.2 (6): both components.
    # Group 1: R.4 (6) and one R.3 mention, below min_mentions.
    relation_ids = ["R.1"] * 3 + ["R.1i"] * 3 + ["R.2"] * 6 + ["R.4"] * 6 + ["R.3"]
    groups = np.array([0] * 12 + [1] * 7)
    grouping = MentionGrouping(system="kmeans_pca_k2", mention_groups=groups)

    pairs = dp.assignment_pairs(
        grouping,
        relation_ids,
        canonical_id_map(kb),
        min_within=0.10,
        min_capture=0.10,
        min_mentions=5,
    )

    assert pairs == {("R.1", "R.2")}


# --- splits --------------------------------------------------------------------------


def test_splits_rank_by_curve_points_one_per_relation_at_the_largest_size(
    kb: pd.DataFrame, persistence_path: Path
) -> None:
    chosen = dp.choose_splits(
        dp.read_persistence(persistence_path),
        dp.canonical_ids_by_label(kb),
        n_splits=10,
        seed=13,
    )

    by_key = {s.class_key: s for s in chosen}
    assert [s.class_key for s in chosen][:2] == ["induces|forward", "regulates|inverse"]
    assert set(by_key) == {"induces|forward", "regulates|inverse", "interacts with"}
    assert (
        by_key["induces|forward"].min_cluster_size,
        by_key["induces|forward"].cluster_ids,
    ) == (20, "5;6")
    assert by_key["induces|forward"].n_curve_points == 3
    assert by_key["regulates|inverse"].row() == {
        "relation": "R.1",
        "cluster_ids": "7;9",
        "direction": "inverse",
        "min_cluster_size": 10,
    }
    assert by_key["interacts with"].direction == ""
    assert by_key["interacts with"].relation == "R.5"


def test_splits_take_at_most_n(kb: pd.DataFrame, persistence_path: Path) -> None:
    chosen = dp.choose_splits(
        dp.read_persistence(persistence_path),
        dp.canonical_ids_by_label(kb),
        n_splits=1,
        seed=13,
    )

    assert [s.class_key for s in chosen] == ["induces|forward"]


# --- CLI, with the baselines' training mentions stubbed ------------------------------


class _StubLinker:
    cluster_id_to_entity_id = {1: "kb::C0001", 2: "kb::C0002"}


def _training():
    """Two blobs: one holds R.2 and R.4, the other R.3 (and R.1's converse folded)."""
    rng = np.random.default_rng(0)
    x = np.vstack(
        [rng.normal(0.0, 0.01, (20, 2)), rng.normal(10.0, 0.01, (20, 2))]
    ).astype(np.float32)
    ids = ["R.2"] * 10 + ["R.4"] * 10 + ["R.3"] * 20
    return x, ids


class _FakeToken:
    def __init__(self, text: str, idx: int) -> None:
        self.text = text
        self.lemma_ = text.removesuffix("s")
        self.tag_ = ""
        self.pos_ = "ADP" if text in {"by", "with"} else "VERB"
        self.is_stop = text in {"by", "with"}
        self.i = 0
        self.head = self
        self.dep_ = ""
        self.idx = idx

    def __len__(self) -> int:
        return len(self.text)


def _fake_nlp(text: str) -> list[_FakeToken]:
    tokens, pos = [], 0
    for word in text.split():
        tokens.append(_FakeToken(word, text.index(word, pos)))
        pos = tokens[-1].idx + len(word)
    return tokens


@pytest.fixture
def stubbed(monkeypatch):
    from pelinker.model import Linker

    monkeypatch.setattr(Linker, "load", staticmethod(lambda path: _StubLinker()))
    monkeypatch.setattr(
        "run.eval.run_baselines.RunContext.training", lambda self: _training()
    )
    monkeypatch.setattr(
        "run.eval.run_baselines.RunContext.train_space",
        lambda self, space: _training()[0],
    )
    monkeypatch.setattr(dp, "_load_nlp", lambda name: _fake_nlp)


def _gold(tmp_path: Path) -> tuple[Path, Path]:
    a = tmp_path / "gold.llm-a.json"
    b = tmp_path / "gold.llm-b.json"
    a.write_text(
        json.dumps(
            [
                {
                    "doc_id": 1,
                    "text": "t",
                    "ground_truth": [{"a": 0, "b": 4, "entity_id": "R.2"}],
                }
            ]
        )
    )
    b.write_text(
        json.dumps(
            [
                {
                    "doc_id": 1,
                    "text": "t",
                    "ground_truth": [{"a": 0, "b": 4, "entity_id": "R.5"}],
                }
            ]
        )
    )
    return a, b


MENTION_COUNTS = {
    "regulates": 25,
    "binds": 25,
    "positively regulates": 25,
    "induces": 25,
    "interacts with": 25,
    "__NEGATIVE__": 3,
}


def _mentions(path: Path, counts: dict[str, int]) -> Path:
    labels = [label for label, n in counts.items() for _ in range(n)]
    pd.DataFrame({"entity": labels}).to_parquet(path, index=False)
    return path


def _invoke(
    kb_path: Path,
    persistence_path: Path,
    tmp_path: Path,
    out: Path,
    *extra,
    counts: dict[str, int] = MENTION_COUNTS,
):
    gold_a, gold_b = _gold(tmp_path)
    embeddings = _mentions(tmp_path / "mentions.parquet", counts)
    return CliRunner().invoke(
        dp.main,
        [
            "--kb-csv-path",
            str(kb_path),
            "--persistence",
            str(persistence_path),
            "--model-path",
            str(tmp_path / "linker"),
            "--embeddings",
            str(embeddings),
            "--gold-a",
            str(gold_a),
            "--gold-b",
            str(gold_b),
            "--report-dir",
            str(out),
            *extra,
        ],
        catch_exceptions=False,
    )


def test_cli_writes_a_pool_revision_sheet_accepts(
    stubbed, kb_path: Path, persistence_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pool"

    result = _invoke(kb_path, persistence_path, tmp_path, out)

    assert result.exit_code == 0, result.output
    report = json.loads((out / "pool_sources.json").read_text())
    sources = report["sources"]
    assert set(sources) == {
        "pelinker_mcs5",
        "pelinker_mcs10",
        "pelinker_mcs20",
        "kmeans_umap_k2",
        "kmeans_pca_k2",
        "kmeans_pca_k3",
        "agglomerative_pca_k2",
        "agglomerative_pca_k3",
        "kb_label_merge",
        "shared_lemma",
        "annotator_confusion",
        "random",
    }
    assert sources["kmeans_pca_k2"]["proposed"] == 1  # R.2 + R.4 share a blob
    assert sources["annotator_confusion"]["proposed"] == 1
    assert sources["shared_lemma"]["proposed"] == 1  # regulate: R.1, R.3
    assert sources["random"]["proposed"] == 10  # every pair of five relations

    key = pd.read_csv(out / "pool.key.csv")
    assert report["n_pool"] == len(key)
    assert {("R.2", "R.4"), ("R.1", "R.3"), ("R.2", "R.5")} <= set(
        zip(key["relation_a"], key["relation_b"])
    )

    kb = rs.Kb.read(str(kb_path))
    sheet = rs.read_pool_sheet(str(out / "pool.sheet.csv"), kb)
    assert len(sheet) == len(key)
    splits = rs.read_splits(str(out / "splits.csv"), kb)
    assert [s.relation for s in splits] == ["R.4", "R.1", "R.5"]
    assert splits[0].min_cluster_size == 20 and splits[0].direction == "forward"
    assert list(pd.read_csv(out / "splits.csv").columns) == [
        "relation",
        "cluster_ids",
        "direction",
        "min_cluster_size",
    ]
    with pytest.raises(Exception, match="pool key"):
        rs.read_pool_sheet(str(out / "pool.key.csv"), kb)


def test_cli_caps_every_source(
    stubbed, kb_path: Path, persistence_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pool"

    result = _invoke(kb_path, persistence_path, tmp_path, out, "--max-per-source", "2")

    assert result.exit_code == 0, result.output
    sources = json.loads((out / "pool_sources.json").read_text())["sources"]
    assert (sources["random"]["proposed"], sources["random"]["drawn"]) == (10, 2)
    assert all(counts["drawn"] <= 2 for counts in sources.values())


def test_cli_keeps_the_pool_to_relations_the_fit_trains_on(
    stubbed, kb_path: Path, persistence_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pool"
    counts = {**MENTION_COUNTS, "interacts with": 19}

    result = _invoke(kb_path, persistence_path, tmp_path, out, counts=counts)

    assert result.exit_code == 0, result.output
    report = json.loads((out / "pool_sources.json").read_text())
    assert report["relations_in_scope"] == ["R.1", "R.2", "R.3", "R.4"]
    assert report["sources"]["annotator_confusion"]["proposed"] == 0  # R.2 + R.5
    assert report["sources"]["random"]["proposed"] == 6  # every pair of four
    key = pd.read_csv(out / "pool.key.csv")
    assert "R.5" not in set(key["relation_a"]) | set(key["relation_b"])


def test_a_converse_label_counts_for_its_canonical_relation(kb: pd.DataFrame) -> None:
    entities = pd.Series(["regulated by"] * 20 + ["binds"] * 19 + ["__NEGATIVE__"] * 30)
    canonical = dict(zip(kb["entity_id"], kb["canonical_entity_id"]))

    scope = dp.fitted_relations(entities, kb, canonical, min_mentions=20)

    assert scope == frozenset({"R.1"})


def test_a_mention_label_outside_the_kb_is_refused(kb: pd.DataFrame) -> None:
    canonical = dict(zip(kb["entity_id"], kb["canonical_entity_id"]))

    with pytest.raises(ValueError, match="not in the KB"):
        dp.fitted_relations(pd.Series(["unknown"] * 20), kb, canonical, min_mentions=1)


def test_cli_refuses_a_non_empty_report_dir(
    stubbed, kb_path: Path, persistence_path: Path, tmp_path: Path
) -> None:
    out = tmp_path / "pool"
    out.mkdir()
    (out / "pool.sheet.csv").write_text("filled\n")

    result = CliRunner().invoke(
        dp.main,
        [
            "--kb-csv-path",
            str(kb_path),
            "--persistence",
            str(persistence_path),
            "--model-path",
            str(tmp_path / "linker"),
            "--embeddings",
            str(kb_path),
            "--gold-a",
            str(kb_path),
            "--gold-b",
            str(kb_path),
            "--report-dir",
            str(out),
        ],
    )

    assert result.exit_code != 0
    assert "exists" in result.output
