"""The format version :meth:`Linker.dump` stamps and :meth:`Linker.load` checks."""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
import pytest

from pelinker.linker.direction_head import fit_direction_head
from pelinker.linker.entity_head import fit_mlp_entity_head
from pelinker.model import (
    LINKER_FORMAT_VERSION,
    Linker,
    UnsupportedLinkerFormatError,
)


def _gz(base: Path) -> Path:
    return base.with_name(base.name + ".gz")


def test_dump_stamps_the_current_format_version(tmp_path: Path) -> None:
    base = tmp_path / "linker"
    Linker(labels_map={"e0": "p0"}).dump(base)

    loaded = Linker.load(base)

    assert loaded.format_version == LINKER_FORMAT_VERSION
    assert loaded.labels_map == {"e0": "p0"}


def test_an_unstamped_artifact_is_refused_with_a_refit_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    linker = Linker(labels_map={"e0": "p0"})
    # What an artifact written before stamping holds: the default pickle reduction and
    # no version.
    del linker.format_version
    base = tmp_path / "old"
    with monkeypatch.context() as m:
        m.setattr(Linker, "__reduce__", object.__reduce__)
        joblib.dump(linker, _gz(base), compress=3)

    with pytest.raises(UnsupportedLinkerFormatError, match="re-fit") as exc_info:
        Linker.load(base)

    assert "format version 0 predates" in str(exc_info.value)
    assert str(_gz(base)) in str(exc_info.value)


def test_a_newer_artifact_is_refused_naming_both_versions(tmp_path: Path) -> None:
    linker = Linker()
    linker.format_version = LINKER_FORMAT_VERSION + 1
    base = tmp_path / "future"
    joblib.dump(linker, _gz(base), compress=3)  # Linker.dump would re-stamp it

    with pytest.raises(UnsupportedLinkerFormatError) as exc_info:
        Linker.load(base)

    message = str(exc_info.value)
    assert f"version {LINKER_FORMAT_VERSION + 1}" in message
    assert f"the {LINKER_FORMAT_VERSION} this pelinker reads" in message
    assert str(_gz(base)) in message


def test_a_newer_version_stored_only_as_an_attribute_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    linker = Linker()
    linker.format_version = LINKER_FORMAT_VERSION + 1
    base = tmp_path / "future_attr"
    with monkeypatch.context() as m:
        m.setattr(Linker, "__reduce__", object.__reduce__)
        joblib.dump(linker, _gz(base), compress=3)

    with pytest.raises(UnsupportedLinkerFormatError, match="newer"):
        Linker.load(base)


def test_copying_keeps_the_format_version() -> None:
    assert copy.deepcopy(Linker()).format_version == LINKER_FORMAT_VERSION


def _dump_as_version(linker: Linker, base: Path, version: int) -> None:
    linker.format_version = version
    joblib.dump(linker, _gz(base), compress=3)  # Linker.dump would re-stamp it


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("predict_mode", ["compact", "legacy"])
def test_an_artifact_older_than_format_3_is_refused_in_every_mode(
    tmp_path: Path, version: int, predict_mode: str
) -> None:
    base = tmp_path / f"{predict_mode}_v{version}"
    _dump_as_version(
        Linker(labels_map={"e0": "p0"}, predict_mode=predict_mode), base, version
    )

    with pytest.raises(UnsupportedLinkerFormatError, match="re-fit") as exc_info:
        Linker.load(base)

    message = str(exc_info.value)
    assert (
        f"format version {version} predates format {LINKER_FORMAT_VERSION}" in message
    )
    assert str(_gz(base)) in message


def _two_cluster_linker() -> Linker:
    """Compact heads for two clusters, one with a direction model, one constant."""
    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0], [5.0, 5.0]])
    y = np.repeat([0, 1], 40)
    X = centers[y] + rng.normal(scale=0.3, size=(80, 2))
    head = fit_mlp_entity_head(X, y, np.ones(80), hidden_layer_sizes=(8,))
    offset = np.where(np.arange(80) % 2 == 0, 1.0, -1.0)
    X_pca = np.column_stack([X[:, 0], offset + rng.normal(scale=0.1, size=80)])
    directions = np.where(offset > 0, "forward", "inverse")
    directions[y == 1] = "forward"
    direction_head = fit_direction_head(
        y, X_pca, np.full(80, "R"), directions, min_class_size=5, random_state=0
    )
    return Linker(
        labels_map={"e0": "p0"},
        entity_head=head,
        direction_head=direction_head,
        predict_mode="compact",
    )


def test_a_format_3_artifact_round_trips_with_identical_predictions(
    tmp_path: Path,
) -> None:
    linker = _two_cluster_linker()
    base = tmp_path / "compact_v3"
    linker.dump(base)

    loaded = Linker.load(base)

    assert LINKER_FORMAT_VERSION == 3
    assert loaded.format_version == 3
    assert loaded.entity_head is not None and linker.entity_head is not None
    assert loaded.direction_head is not None and linker.direction_head is not None
    X = np.array([[0.0, 0.0], [5.0, 5.0], [2.5, 2.5]])
    labels, scores = loaded.entity_head.predict(X)
    want_labels, want_scores = linker.entity_head.predict(X)
    np.testing.assert_array_equal(labels, want_labels)
    np.testing.assert_allclose(scores, want_scores)

    X_pca = np.array([[0.0, 1.0], [0.0, -1.0], [5.0, 0.0]])
    clusters = np.array([0, 0, 1])
    directions, direction_scores = loaded.direction_head.predict(clusters, X_pca)
    want_directions, want_direction_scores = linker.direction_head.predict(
        clusters, X_pca
    )
    assert directions == want_directions == ["forward", "inverse", "forward"]
    np.testing.assert_allclose(direction_scores, want_direction_scores)
