"""The min_cluster_size grid gives the same rows in worker processes as in-process."""

from __future__ import annotations

import operator
from functools import partial

import click
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from pelinker.cli import dim_selection, model_selection, scale_curve
from pelinker.cli.options import grid_jobs_option
from pelinker.clustering.fit import hdbscan_labels_at_size
from pelinker.clustering.grid import (
    check_grid_jobs,
    core_dist_jobs_for,
    evaluate_cluster_size_grid,
    map_cluster_sizes,
)
from pelinker.core.onto import NEGATIVE_LABEL
from pelinker.search.model_selection.fusion import (
    clustering_optimization_config_for_run,
)

SIZES = [5, 10, 20, 40, 80]


def _blobs() -> pd.DataFrame:
    """Four labelled blobs of unequal size and spread in 2D."""
    rng = np.random.default_rng(7)
    parts = []
    for i, (n, spread) in enumerate([(120, 0.3), (90, 0.5), (60, 0.2), (30, 0.8)]):
        xy = rng.normal(loc=4.0 * i, scale=spread, size=(n, 2))
        parts.append(
            pd.DataFrame({"u0": xy[:, 0], "u1": xy[:, 1], "entity": f"rel{i}"})
        )
    return pd.concat(parts, ignore_index=True)


def test_parallel_grid_matches_sequential_row_for_row() -> None:
    frame = _blobs()
    sequential = evaluate_cluster_size_grid(frame, ["u0", "u1"], SIZES, n_jobs=1)
    parallel = evaluate_cluster_size_grid(frame, ["u0", "u1"], SIZES, n_jobs=2)
    assert len(sequential) > 0
    # icm is a torch reduction whose summation order follows the thread count.
    exact = ["min_cluster_size", "n_clusters", "dbcv", "ari"]
    pd.testing.assert_frame_equal(sequential[exact], parallel[exact], check_exact=True)
    np.testing.assert_allclose(sequential["icm"], parallel["icm"], rtol=0, atol=1e-9)


def test_parallel_labels_match_sequential() -> None:
    frame = _blobs()
    coords = frame[["u0", "u1"]].to_numpy(dtype=np.float32)
    reference = frame[["entity"]]
    runs = {
        n_jobs: map_cluster_sizes(
            partial(
                hdbscan_labels_at_size, coords, reference, core_dist_jobs_for(n_jobs)
            ),
            SIZES,
            n_jobs,
        )
        for n_jobs in (1, 2)
    }
    for (labels_a, dbcv_a, ari_a), (labels_b, dbcv_b, ari_b) in zip(
        runs[1], runs[2], strict=True
    ):
        np.testing.assert_array_equal(labels_a, labels_b)
        assert (dbcv_a, ari_a) == (dbcv_b, ari_b)


def test_map_cluster_sizes_keeps_grid_order() -> None:
    sizes = [40, 5, 20, 10]
    assert map_cluster_sizes(partial(operator.mul, 3), sizes, n_jobs=2) == [
        120,
        15,
        60,
        30,
    ]


@pytest.mark.parametrize("n_jobs", [1, 4, -1])
def test_check_grid_jobs_accepts(n_jobs: int) -> None:
    assert check_grid_jobs(n_jobs) == n_jobs


@pytest.mark.parametrize("n_jobs", [0, -2])
def test_check_grid_jobs_refuses(n_jobs: int) -> None:
    with pytest.raises(ValueError, match="grid n_jobs"):
        check_grid_jobs(n_jobs)


def test_core_dist_jobs_stay_single_inside_workers() -> None:
    assert core_dist_jobs_for(1) == 4
    assert core_dist_jobs_for(4) == 1
    assert core_dist_jobs_for(-1) == 1


def _config(grid_n_jobs: int):
    return clustering_optimization_config_for_run(
        min_class_size=20,
        max_scale=100,
        min_scale=None,
        clustering_grid_step=5,
        seed=13,
        clustering_sample_rows=None,
        batch_size=1000,
        negative_label=NEGATIVE_LABEL,
        screener_kind="lda",
        drop_rare_entities=False,
        min_mentions_per_entity=20,
        max_mentions_per_entity=None,
        max_mentions_negative=None,
        mention_cap_seed=13,
        grid_n_jobs=grid_n_jobs,
    )


def test_run_config_carries_grid_jobs() -> None:
    assert _config(3).grid_n_jobs == 3
    with pytest.raises(ValueError):
        _config(0)


def test_grid_jobs_option_rejects_zero() -> None:
    @click.command()
    @grid_jobs_option
    def cmd(grid_n_jobs: int) -> None:
        click.echo(str(grid_n_jobs))

    runner = CliRunner()
    assert runner.invoke(cmd, ["--grid-jobs", "-1"]).output.strip() == "-1"
    assert runner.invoke(cmd, []).output.strip() == "1"
    refused = runner.invoke(cmd, ["--grid-jobs", "0"])
    assert refused.exit_code == 2
    assert "grid n_jobs" in refused.output


@pytest.mark.parametrize("module", [model_selection, dim_selection, scale_curve])
def test_search_clis_take_grid_jobs(module) -> None:
    assert "grid_n_jobs" in {p.name for p in module.main.params}
