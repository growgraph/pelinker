"""Per-size persistence of merge and split proposals over per-draw grid labels."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "run" / "analysis" / "revision_persistence.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("revision_persistence", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = _load_module()

N = 10  # mentions per relation, above the default 5-mention component floor


def _draw(sample_idx: int, cluster_of: dict[str, list[int]], mcs: int = 50):
    """Rows of relations X, Y, Z (forward) and W (split), each N mentions."""
    rows = []
    for relation, clusters in cluster_of.items():
        for i in range(N):
            rows.append(
                {
                    "pmid": f"{relation}{i}",
                    "itext": 0,
                    "a_abs": i,
                    "b_abs": i + 3,
                    "relation": relation,
                    "relation_direction": "forward",
                    "min_cluster_size": mcs,
                    "cluster": clusters[i % len(clusters)],
                    "sample_idx": sample_idx,
                }
            )
    return pd.DataFrame(rows)


MERGED = {"X": [0], "Y": [0], "Z": [1], "W": [3, 4]}
NOT_MERGED = {"X": [0], "Y": [2], "Z": [1], "W": [3, 4]}


def _write(tmp_path: Path, draws: list[pd.DataFrame]) -> list[str]:
    paths = []
    for k, frame in enumerate(draws):
        path = tmp_path / f"draw{k}.parquet"
        frame.to_parquet(path)
        paths.append(str(path))
    return paths


def _run(paths: list[str], out: Path, *extra: str):
    args = [a for p in paths for a in ("--labels", p)]
    return CliRunner().invoke(
        cli.main, [*args, "--report-dir", str(out), *extra], catch_exceptions=False
    )


def test_a_merge_persists_only_where_it_recurs_often_enough(tmp_path: Path) -> None:
    paths = _write(tmp_path, [_draw(0, MERGED), _draw(1, MERGED), _draw(2, NOT_MERGED)])

    for min_draws, expected in ((2, True), (3, False)):
        out = tmp_path / f"out{min_draws}"
        result = _run(paths, out, "--min-draws", str(min_draws))
        assert result.exit_code == 0, result.output
        rows = pd.read_csv(out / "persistence_proposals.csv")
        merge = rows.loc[rows["kind"] == "merge"].iloc[0]
        assert merge["keys"] == "X;Y"
        assert merge["draws"] == "0;1"
        assert bool(merge["persistent"]) is expected


def test_a_split_present_in_every_draw_persists(tmp_path: Path) -> None:
    paths = _write(tmp_path, [_draw(0, MERGED), _draw(1, MERGED), _draw(2, NOT_MERGED)])
    out = tmp_path / "out"

    assert _run(paths, out, "--min-draws", "3").exit_code == 0

    rows = pd.read_csv(out / "persistence_proposals.csv")
    split = rows.loc[rows["kind"] == "split"].iloc[0]
    assert split["draws"] == "0;1;2"
    assert bool(split["persistent"])
    summary = json.loads((out / "persistence_summary.json").read_text())
    at = summary["by_min_cluster_size"]["50"]
    assert at["n_split_persistent"] == 1 and at["n_merge_persistent"] == 0


def test_each_size_is_counted_separately(tmp_path: Path) -> None:
    draws = [
        pd.concat([_draw(k, MERGED, 50), _draw(k, NOT_MERGED, 500)]) for k in range(2)
    ]
    out = tmp_path / "out"

    assert _run(_write(tmp_path, draws), out, "--min-draws", "2").exit_code == 0

    rows = pd.read_csv(out / "persistence_proposals.csv")
    merges = rows.loc[rows["kind"] == "merge"]
    assert merges["min_cluster_size"].tolist() == [50]


@pytest.mark.parametrize(
    ("draws", "message"),
    [
        ([_draw(0, MERGED)], "at least two draws"),
        ([_draw(0, MERGED), _draw(0, MERGED)], "given twice"),
        ([_draw(0, MERGED), _draw(1, MERGED, mcs=60)], "different MCS grids"),
        (
            [_draw(0, MERGED).drop(columns=["relation_direction"]), _draw(1, MERGED)],
            "missing columns",
        ),
    ],
)
def test_labels_that_do_not_fit_together_are_refused(
    tmp_path: Path, draws, message
) -> None:
    with pytest.raises(ValueError, match=message):
        cli.load_draw_labels(_write(tmp_path, draws))
