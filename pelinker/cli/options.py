"""Click options shared by the search CLIs."""

from __future__ import annotations

import click

from pelinker.clustering.grid import check_grid_jobs


def _grid_jobs(_ctx: click.Context, _param: click.Parameter, value: int) -> int:
    try:
        return check_grid_jobs(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


grid_jobs_option = click.option(
    "--grid-jobs",
    "grid_n_jobs",
    type=click.INT,
    default=1,
    show_default=True,
    callback=_grid_jobs,
    help=(
        "Worker processes for the min_cluster_size grid; -1 uses every core. Each grid "
        "value is an independent HDBSCAN fit: clusters, DBCV, ARI and the chosen MCS do "
        "not depend on this."
    ),
)
"""``--grid-jobs`` → ``grid_n_jobs``; validated by :func:`check_grid_jobs`."""
