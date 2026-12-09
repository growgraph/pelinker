"""Wiring of the fitted-linker system in the baseline runner, and a CLI smoke run.

`Linker.predict` takes `threshold`; the runner once called it with `thr_score`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

_MODULE_PATH = Path(__file__).resolve().parents[1] / "run" / "eval" / "run_baselines.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_baselines", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rb = _load_module()


class RecordingLinker:
    """Accepts only the kwargs `Linker.predict` really has."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict(self, texts, threshold=0.0, **kwargs):
        self.calls.append({"n_texts": len(texts), "threshold": threshold, **kwargs})

        class _Result:
            entities = [
                {"itext": 0, "a": 0, "b": 4, "entity_id_predicted": "kb::C0001"}
            ]

        return _Result()


def test_predict_receives_threshold_not_thr_score() -> None:
    linker = RecordingLinker()

    rows = rb._linker_predict_fn(linker, 0.25)(["some text", "other text"])

    assert linker.calls[0]["threshold"] == 0.25
    assert "thr_score" not in linker.calls[0]
    assert rows and rows[0]["entity_id_predicted"] == "kb::C0001"


def test_one_predict_call_covers_the_whole_batch() -> None:
    linker = RecordingLinker()

    rb._linker_predict_fn(linker, 0.0)(["a", "b", "c"])

    assert len(linker.calls) == 1
    assert linker.calls[0]["n_texts"] == 3


# --- CLI smoke run on fixtures, with a stubbed linker ---------------------------------


TEXT = "aaaa bbbb cccc"


def _write_fixtures(tmp_path: Path) -> dict[str, Path]:
    gold = tmp_path / "gold.json"
    gold.write_text(
        json.dumps(
            [
                {
                    "doc_id": 3,
                    "text": TEXT,
                    "ground_truth": [
                        {"a": 0, "b": 4, "entity_id": "R.3", "direction": "forward"},
                        {"a": 5, "b": 9, "entity_id": "R.1", "direction": "inverse"},
                        {"a": 10, "b": 14, "entity_id": "R.2", "direction": "forward"},
                    ],
                }
            ]
        )
    )
    kb = tmp_path / "kb.pairs.csv"
    pd.DataFrame(
        {
            "entity_id": ["R.1", "R.1i", "R.2", "R.3", "R.4"],
            "label": ["regulates", "regulated by", "binds", "causes", "induces"],
            "is_canonical": [True, False, True, True, True],
            "canonical_entity_id": ["R.1", "R.1", "R.2", "R.3", "R.4"],
            "is_symmetric": [False] * 5,
        }
    ).to_csv(kb, index=False)
    adjudication = tmp_path / "merges.csv"
    pd.DataFrame(
        {
            "entity_id": ["R.4"],
            "equivalent_to": ["R.3"],
            "tier": ["synonym"],
            "note": [""],
        }
    ).to_csv(adjudication, index=False)
    return {"gold": gold, "kb": kb, "adjudication": adjudication}


class _StubLinker:
    """Two clusters: C0001 is mostly 'induces', C0002 both voices of 'regulates'.

    The catalog's dominant directions are the opposite of what the linker decides per
    span, so R2 direction can only be right when read from the span decisions.
    """

    kb_config = None
    direction_head = object()
    cluster_id_to_entity_id = {1: "kb::C0001", 2: "kb::C0002"}
    kb_out_catalog = {
        "entity_membership": {
            "induces": [{"entity_id": "kb::C0001", "within_cluster_fraction": 0.8}],
            "causes": [{"entity_id": "kb::C0001", "within_cluster_fraction": 0.2}],
            "regulates": [{"entity_id": "kb::C0002", "within_cluster_fraction": 0.4}],
            "regulated by": [
                {"entity_id": "kb::C0002", "within_cluster_fraction": 0.6}
            ],
        },
        "clusters": [
            {
                "cluster_id": 1,
                "entity_id": "kb::C0001",
                "dominant_direction": "inverse",
            },
            {
                "cluster_id": 2,
                "entity_id": "kb::C0002",
                "dominant_direction": "forward",
            },
        ],
        "provenance": {"fit": {"min_cluster_size": 5}},
    }

    def predict(self, texts, threshold=0.0, **kwargs):
        class _Result:
            entities = [
                {"itext": 0, "a": 0, "b": 4, "entity_id_predicted": "kb::C0001"}
            ]

        return _Result()


def _stub_links(linker, docs, *, threshold, use_gpu=False):
    from pelinker.linker.span_linking import SpanLink
    from pelinker.model import RowDecision

    def decided(
        a: int, b: int, cluster: int, emitted: str | None, direction: str
    ) -> SpanLink:
        decision = RowDecision(
            screener_pass=True,
            oov_pass=True,
            cluster_id=cluster,
            membership=0.9 if emitted else 0.01,
            entity_id=f"kb::C{cluster:04d}",
            direction=direction,
            direction_score=0.8,
        )
        return SpanLink(a, b, "exact", (a, b), decision, emitted)

    return [
        [
            decided(0, 4, 1, "kb::C0001", "forward"),
            decided(5, 9, 2, "kb::C0002", "inverse"),
            # Below the threshold: an abstention.
            decided(10, 14, 1, None, "forward"),
        ]
        for _ in docs
    ]


@pytest.fixture
def stubbed(monkeypatch):
    from pelinker.model import Linker

    monkeypatch.setattr(Linker, "load", staticmethod(lambda path: _StubLinker()))
    monkeypatch.setattr("pelinker.eval.composition.link_gold_spans", _stub_links)


def _invoke(paths: dict[str, Path], out: Path, *extra: str):
    return CliRunner().invoke(
        rb.main,
        [
            "--gold",
            str(paths["gold"]),
            "--kb-csv-path",
            str(paths["kb"]),
            "--report-dir",
            str(out),
            "--systems",
            "linker",
            "--model-path",
            "unused",
            *extra,
        ],
        catch_exceptions=False,
    )


def test_cli_writes_one_report_per_regime_with_strict_and_t_hat_columns(
    tmp_path: Path, stubbed
) -> None:
    paths = _write_fixtures(tmp_path)
    out = tmp_path / "report"

    result = _invoke(
        paths,
        out,
        "--regimes",
        "r1,r2,e2e",
        "--reference",
        "kb,adj_syn",
        "--adjudication",
        str(paths["adjudication"]),
    )

    assert result.exit_code == 0, result.output
    for name in ("r1", "r2", "e2e"):
        assert (out / f"{name}.json").exists() and (out / f"{name}.csv").exists()
    assert json.loads((out / "rho_gold.json").read_text())["clusters"]
    assert (out / "rho_gold.assignments.csv").exists()

    r2 = pd.read_csv(out / "r2.csv")
    rows = r2.loc[(r2["slice"] == "all") & (r2["system"] == "pelinker")].set_index(
        "reference"
    )
    # C0001 projects onto R.4: wrong strictly, right once R.4 ≡ R.3 is accepted.
    assert rows.loc["kb", "strict_correct"] == rows.loc["kb", "t_hat_correct"] == 1
    assert rows.loc["adj_syn", "strict_correct"] == 1
    assert rows.loc["adj_syn", "t_hat_correct"] == 2
    # The span in C0002 is decided inverse, as gold has it, though the cluster's
    # dominant direction is forward: right relation, right direction.
    assert rows.loc["kb", "reldir_correct"] == 1
    assert rows.loc["kb", "n_linked"] == 2  # the third span abstained
    assert (r2["projection"] == "dominant").all()

    r1 = pd.read_csv(out / "r1.csv")
    assert set(r1["reference"]) == {"kb", "adj_syn"}
    assert set(r1["granularity"]) == {"relation", "relation_direction"}
    assert {"all", "modelled", "min5"} <= set(r1["slice"])
    assert "gold_class_sizes" in json.loads((out / "r1.json").read_text())

    e2e = pd.read_csv(out / "e2e.csv")
    assert e2e.loc[0, "n_id_comparable"] == 1


def test_direction_ablation_rows_share_the_decisions_and_differ_only_in_direction(
    tmp_path: Path, stubbed
) -> None:
    paths = _write_fixtures(tmp_path)
    out = tmp_path / "report"

    result = _invoke(paths, out, "--regimes", "r1,r2")

    assert result.exit_code == 0, result.output
    r2 = pd.read_csv(out / "r2.csv")
    rows = r2.loc[(r2["slice"] == "all") & (r2["reference"] == "kb")].set_index(
        "system"
    )
    assert set(rows.index) == {
        "pelinker",
        "pelinker.dir_cluster",
        "pelinker.dir_forward",
    }
    # Same links, same projection: the relation columns agree across the three rules.
    assert rows["strict_correct"].nunique() == 1
    assert rows["n_linked"].nunique() == 1
    # The C0002 span is gold-inverse and decided inverse; its cluster's majority is
    # forward, and so is the naive rule.
    assert rows.loc["pelinker", "reldir_correct"] == 1
    assert rows.loc["pelinker.dir_cluster", "reldir_correct"] == 0
    assert rows.loc["pelinker.dir_forward", "reldir_correct"] == 0
    # The ablations answer R2 only; the partition is the linker's own.
    r1 = pd.read_csv(out / "r1.csv")
    assert set(r1["system"]) == {"pelinker"}


def test_cli_runs_only_the_requested_regime(tmp_path: Path, stubbed) -> None:
    paths = _write_fixtures(tmp_path)
    out = tmp_path / "report"

    result = _invoke(paths, out, "--regimes", "r2", "--margin-cut", "0.7")

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.glob("r*.csv")) == [
        "r2.csv",
        "rho_gold.assignments.csv",
    ]
    r2 = pd.read_csv(out / "r2.csv")
    row = r2.loc[r2["slice"] == "all"].iloc[0]
    # C0001's margin is 0.8 - 0.2 and falls under the cut; C0002 folds both voices
    # of R.1 into one component, margin 1.
    assert row["n_margin_abstained"] == 1
    assert row["n_linked"] == 1
    assert row["margin_cut"] == 0.7


def test_cli_refuses_an_adjudicated_reference_without_tier_files(
    tmp_path: Path, stubbed
) -> None:
    paths = _write_fixtures(tmp_path)

    result = CliRunner().invoke(
        rb.main,
        [
            "--gold",
            str(paths["gold"]),
            "--kb-csv-path",
            str(paths["kb"]),
            "--report-dir",
            str(tmp_path / "report"),
            "--systems",
            "linker",
            "--model-path",
            "unused",
            "--reference",
            "adj_syn",
        ],
    )

    assert result.exit_code != 0
    assert "--equivalences" in result.output


# --- the KB-constrained LLM linker as a system ----------------------------------------


@pytest.fixture
def stubbed_llm(monkeypatch):
    from pelinker.eval.llm_linker import KbLlmLinker, SpanLink

    answers = {
        (0, 4): SpanLink(0, 4, "R.3", "forward", "linked"),
        (5, 9): SpanLink(5, 9, "R.1", "inverse", "linked"),
        (10, 14): SpanLink(10, 14, None, None, "abstained"),
    }

    def link_spans(self, text, spans):
        return [answers[(int(a), int(b))] for a, b in spans]

    monkeypatch.setattr(KbLlmLinker, "link_spans", link_spans)


def test_llm_system_scores_relation_and_direction(tmp_path: Path, stubbed_llm) -> None:
    paths = _write_fixtures(tmp_path)
    out = tmp_path / "report"

    result = CliRunner().invoke(
        rb.main,
        [
            "--gold",
            str(paths["gold"]),
            "--kb-csv-path",
            str(paths["kb"]),
            "--report-dir",
            str(out),
            "--systems",
            "llm",
            "--regimes",
            "r1,r2",
            "--llm-provider",
            "openai-compatible",
            "--llm-model",
            "some-open-model",
            "--llm-base-url",
            "http://localhost:1/v1",
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0, result.output
    r2 = pd.read_csv(out / "r2.csv")
    row = r2.loc[r2["slice"] == "all"].iloc[0]
    assert row["system"] == "llm:openai-compatible:some-open-model"
    assert row["n_linked"] == 2  # the third span abstained
    assert row["strict_correct"] == 2
    assert row["reldir_correct"] == 2
    assert (pd.read_csv(out / "r1.csv")["system"] == row["system"]).all()


def test_llm_system_refuses_a_base_url_for_another_provider(tmp_path: Path) -> None:
    paths = _write_fixtures(tmp_path)

    result = CliRunner().invoke(
        rb.main,
        [
            "--gold",
            str(paths["gold"]),
            "--kb-csv-path",
            str(paths["kb"]),
            "--report-dir",
            str(tmp_path / "report"),
            "--systems",
            "llm",
            "--llm-provider",
            "anthropic",
            "--llm-base-url",
            "http://localhost:1/v1",
        ],
    )

    assert result.exit_code != 0
    assert "base_url" in result.output
