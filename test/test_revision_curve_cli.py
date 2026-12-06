"""Smoke test of the revision-curve script on a tiny synthetic embedding parquet."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from click.testing import CliRunner

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "run" / "analysis" / "revision_curve.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("revision_curve_cli", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = _load_module()


def _write_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Three well-separated blobs; ``activates`` and ``inhibits`` share one of them."""
    rng = np.random.default_rng(0)
    centres = np.eye(8) * 10.0
    blobs = [
        (0, ["activates"] * 15 + ["inhibits"] * 15, ["forward"] * 30),
        (1, ["regulates"] * 15 + ["regulated by"] * 15, ["forward"] * 30),
        (2, ["binds"] * 30, [None] * 30),
    ]
    rows: list[dict[str, object]] = []
    for centre, labels, directions in blobs:
        for i, (label, direction) in enumerate(zip(labels, directions)):
            vec = centres[centre] + rng.normal(scale=0.3, size=8)
            rows.append(
                {
                    "pmid": f"p{centre}",
                    "itext": 0,
                    "a_abs": 10 * i,
                    "b_abs": 10 * i + 5,
                    "entity": label,
                    "mention": label,
                    "direction": direction,
                    "embed": vec.astype(np.float32).tolist(),
                }
            )
    parquet = tmp_path / "res_toy_1.parquet"
    pd.DataFrame(rows).to_parquet(parquet, index=False)

    kb = pd.DataFrame(
        {
            "entity_id": ["A", "I", "R", "Rc", "B"],
            "label": ["activates", "inhibits", "regulates", "regulated by", "binds"],
            "is_canonical": [True, True, True, False, True],
            "canonical_entity_id": ["A", "I", "R", "R", "B"],
            "is_symmetric": [False, False, False, False, True],
        }
    )
    kb_path = tmp_path / "kb.pairs.csv"
    kb.to_csv(kb_path, index=False)

    polarity = tmp_path / "polarity.csv"
    pd.DataFrame({"label": ["activates"], "opposite_label": ["inhibits"]}).to_csv(
        polarity, index=False
    )
    return parquet, kb_path, polarity


def test_revision_curve_writes_counts_and_labels_per_grid_size(tmp_path: Path) -> None:
    parquet, kb_path, polarity = _write_inputs(tmp_path)
    out = tmp_path / "report"

    result = CliRunner().invoke(
        cli.main,
        [
            "--input-parquet",
            str(parquet),
            "--class-kb-path",
            str(kb_path),
            "--polarity-pairs",
            str(polarity),
            "--report-dir",
            str(out),
            "--skip-umap",
            "--pca-components",
            "3",
            "--mcs",
            "5",
            "--mcs",
            "10",
        ],
    )
    assert result.exit_code == 0, result.output

    curve = pd.read_csv(out / "revision_curve.csv")
    assert curve["min_cluster_size"].tolist() == [5, 10]
    at_5 = curve.iloc[0]
    # The activates/inhibits blob is one merge and one polarity violation; the
    # regulates blob holds both directions of one relation.
    assert at_5["n_merges"] == 1
    assert at_5["n_polarity_violations"] == 1
    assert at_5["n_direction_mixing"] == 1

    labels = pd.read_parquet(out / "revision_grid_labels.parquet")
    assert len(labels) == 2 * 90
    assert set(labels["min_cluster_size"]) == {5, 10}
    assert {"pmid", "itext", "a_abs", "b_abs", "cluster", "relation"} <= set(
        labels.columns
    )
    one_size = labels.loc[labels["min_cluster_size"] == 5]
    assert not one_size.duplicated(["pmid", "itext", "a_abs", "b_abs"]).any()

    events = pd.read_csv(out / "revision_events.csv")
    assert "polarity_violation" in set(events["kind"])

    summary = json.loads((out / "revision_curve.json").read_text())
    assert summary["polarity_available"] is True
    assert summary["transform"]["umap_dim"] == 0


def test_polarity_is_reported_unavailable_without_pairs(tmp_path: Path) -> None:
    parquet, _, _ = _write_inputs(tmp_path)
    out = tmp_path / "report"

    result = CliRunner().invoke(
        cli.main,
        [
            "--input-parquet",
            str(parquet),
            "--class-view",
            "raw",
            "--report-dir",
            str(out),
            "--skip-umap",
            "--pca-components",
            "3",
            "--mcs",
            "5",
        ],
    )
    assert result.exit_code == 0, result.output

    curve = pd.read_csv(out / "revision_curve.csv")
    assert curve["n_polarity_violations"].isna().all()
    summary = json.loads((out / "revision_curve.json").read_text())
    assert summary["polarity_available"] is False


def test_reldir_view_without_a_kb_is_refused(tmp_path: Path) -> None:
    parquet, _, _ = _write_inputs(tmp_path)

    result = CliRunner().invoke(
        cli.main,
        ["--input-parquet", str(parquet), "--report-dir", str(tmp_path / "r")],
    )

    assert result.exit_code != 0
    assert "--class-kb-path" in result.output


def test_grid_workers_write_the_same_curve_and_labels(tmp_path: Path) -> None:
    parquet, kb_path, polarity = _write_inputs(tmp_path)
    outputs = {}
    for jobs in ("1", "2"):
        out = tmp_path / f"report-{jobs}"
        result = CliRunner().invoke(
            cli.main,
            [
                "--input-parquet",
                str(parquet),
                "--class-kb-path",
                str(kb_path),
                "--polarity-pairs",
                str(polarity),
                "--report-dir",
                str(out),
                "--skip-umap",
                "--pca-components",
                "3",
                "--mcs",
                "5",
                "--mcs",
                "10",
                "--mcs",
                "20",
                "--grid-jobs",
                jobs,
            ],
        )
        assert result.exit_code == 0, result.output
        outputs[jobs] = out

    for name in ("revision_curve.csv", "revision_events.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(outputs["1"] / name), pd.read_csv(outputs["2"] / name)
        )
    pd.testing.assert_frame_equal(
        pd.read_parquet(outputs["1"] / "revision_grid_labels.parquet"),
        pd.read_parquet(outputs["2"] / "revision_grid_labels.parquet"),
    )
