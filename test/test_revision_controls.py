"""Polarity violations and tier-1 merges on a toy catalog with a planted violation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from pelinker.core.onto import NEGATIVE_LABEL
from pelinker.kb.kb_out import KB_OUT_SCHEMA

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "run" / "analysis" / "revision_controls.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("revision_controls", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rc = _load_module()


def _membership(cluster: int, within: float) -> dict:
    return {"cluster_id": cluster, "within_cluster_fraction": within}


CATALOG = {
    "schema": KB_OUT_SCHEMA,
    "clusters": [
        {"cluster_id": 0, "mention_count": 20},
        {"cluster_id": 1, "mention_count": 12},
        {"cluster_id": 2, "mention_count": 10},
    ],
    "entity_membership": {
        "activates": [_membership(0, 0.5)],
        "activated by": [_membership(0, 0.1)],  # folds onto activates
        "inhibits": [_membership(0, 0.4)],  # planted: opposite of activates
        "associated with": [_membership(1, 0.5)],
        "associates": [_membership(1, 0.5)],
        "binds": [_membership(2, 0.8)],
        NEGATIVE_LABEL: [_membership(2, 0.2)],
    },
}


@pytest.fixture
def inputs(tmp_path: Path) -> dict[str, Path]:
    ids = ["R1", "R1i", "R3", "R4", "K1", "K2"]
    labels = [
        "activates",
        "activated by",
        "inhibits",
        "binds",
        "associated with",
        "associates",
    ]
    pd.DataFrame(
        {
            "entity_id": ids,
            "label": labels,
            "is_symmetric": [False] * 6,
            "is_canonical": [i != "R1i" for i in ids],
            "canonical_entity_id": ["R1" if i == "R1i" else i for i in ids],
        }
    ).to_csv(tmp_path / "kb.csv", index=False)
    pd.DataFrame({"label": ["activates"], "opposite_label": ["inhibits"]}).to_csv(
        tmp_path / "polarity.csv", index=False
    )
    pd.DataFrame(
        {
            "entity_id": ["K1", "R1i"],
            "equivalent_to": ["K2", "R1"],
            "tier": ["kb_implied", "kb_implied"],
            "note": ["", ""],
        }
    ).to_csv(tmp_path / "equivalences.csv", index=False)
    (tmp_path / "kb_out.json").write_text(json.dumps(CATALOG))
    grid = pd.DataFrame(
        {
            "min_cluster_size": [5] * 20 + [10] * 20,
            "entity": (["activates"] * 10 + ["inhibits"] * 10) * 2,
            "cluster": [0] * 20 + [0] * 10 + [1] * 10,
        }
    )
    grid.to_parquet(tmp_path / "grid.parquet", index=False)
    return {
        "kb": tmp_path / "kb.csv",
        "polarity": tmp_path / "polarity.csv",
        "equivalences": tmp_path / "equivalences.csv",
        "kb_out": tmp_path / "kb_out.json",
        "grid": tmp_path / "grid.parquet",
        "report": tmp_path / "report",
    }


def _run(inputs: dict[str, Path], *extra: str):
    return CliRunner().invoke(
        rc.main,
        [
            "--kb-out", str(inputs["kb_out"]),
            "--class-kb-path", str(inputs["kb"]),
            "--polarity-pairs", str(inputs["polarity"]),
            "--equivalences", str(inputs["equivalences"]),
            "--report-dir", str(inputs["report"]),
            *extra,
        ],
    )  # fmt: skip


def test_the_planted_violation_and_the_tier1_merge_are_reported(
    inputs: dict[str, Path],
) -> None:
    result = _run(inputs, "--grid-labels", str(inputs["grid"]))
    assert result.exit_code == 0, result.output

    summary = json.loads((inputs["report"] / "revision_controls.json").read_text())
    assert summary["sources"]["kb_out"] == {
        "n_merges": 2,
        "n_polarity_violations": 1,
        "n_tier1_identities": 2,
        "n_tier1_merged": 1,
        "n_tier1_not_merged": 0,
        "n_tier1_folded": 1,
    }
    assert summary["sources"]["min_cluster_size=5"]["n_polarity_violations"] == 1
    assert summary["sources"]["min_cluster_size=10"]["n_polarity_violations"] == 0
    assert summary["sources"]["min_cluster_size=10"]["n_tier1_not_merged"] == 1

    events = pd.read_csv(inputs["report"] / "revision_controls_events.csv")
    violation = events.loc[
        (events["source"] == "kb_out") & (events["kind"] == "polarity_violation")
    ]
    assert violation[["relation_a", "relation_b"]].values.tolist() == [
        ["activates", "inhibits"]
    ]


def test_catalog_counts_fold_converses_and_drop_the_negative_label() -> None:
    classes = rc.KbClasses(
        canonical_label={
            "activates": "activates",
            "activated by": "activates",
            "inhibits": "inhibits",
            "associated with": "associated with",
            "associates": "associates",
            "binds": "binds",
        },
        converse_labels=frozenset({"activated by"}),
        symmetric_labels=frozenset(),
    )

    counts = rc.catalog_counts(CATALOG, classes)

    assert counts[(0, "activates")] == 12
    assert counts[(2, "binds")] == 8
    assert not any(relation == NEGATIVE_LABEL for _, relation in counts)


def test_a_missing_polarity_file_stops_the_run(inputs: dict[str, Path]) -> None:
    inputs["polarity"] = inputs["polarity"].with_name("absent.csv")

    result = _run(inputs)

    assert result.exit_code != 0
    assert "does not exist" in result.output


def test_fractions_that_are_not_whole_mentions_are_refused(
    inputs: dict[str, Path],
) -> None:
    broken = json.loads(json.dumps(CATALOG))
    broken["entity_membership"]["binds"] = [_membership(2, 0.75)]
    inputs["kb_out"].write_text(json.dumps(broken))

    result = _run(inputs)

    assert result.exit_code != 0
    assert "disagree" in result.output
