"""The format version :meth:`Linker.dump` stamps and :meth:`Linker.load` checks."""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
import pytest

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


def test_an_unstamped_artifact_loads_as_version_zero_with_backfilled_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    linker = Linker(labels_map={"e0": "p0"})
    # What an artifact written before stamping holds: the default pickle reduction, and
    # neither the version nor a field added since.
    del linker.format_version
    del linker.cluster_direction
    base = tmp_path / "old"
    with monkeypatch.context() as m:
        m.setattr(Linker, "__reduce__", object.__reduce__)
        joblib.dump(linker, _gz(base), compress=3)

    loaded = Linker.load(base)

    assert loaded.format_version == 0
    assert loaded.cluster_direction == {}
    assert loaded.labels_map == {"e0": "p0"}

    loaded.dump(base)
    assert Linker.load(base).format_version == LINKER_FORMAT_VERSION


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


def test_copying_keeps_the_loaded_format_version() -> None:
    linker = Linker()
    linker.format_version = 0

    assert copy.deepcopy(linker).format_version == 0


def _compact_linker() -> Linker:
    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0], [5.0, 5.0]])
    y = np.repeat([0, 1], 40)
    X = centers[y] + rng.normal(scale=0.3, size=(80, 2))
    head = fit_mlp_entity_head(X, y, np.ones(80), hidden_layer_sizes=(8,))
    return Linker(labels_map={"e0": "p0"}, entity_head=head, predict_mode="compact")


def _dump_as_version(linker: Linker, base: Path, version: int) -> None:
    linker.format_version = version
    joblib.dump(linker, _gz(base), compress=3)  # Linker.dump would re-stamp it


def test_a_format_1_compact_artifact_is_refused_with_a_refit_message(
    tmp_path: Path,
) -> None:
    base = tmp_path / "compact_v1"
    _dump_as_version(_compact_linker(), base, 1)

    with pytest.raises(UnsupportedLinkerFormatError, match="re-fit") as exc_info:
        Linker.load(base)

    assert "compact linker artifact format version 1" in str(exc_info.value)
    assert str(_gz(base)) in str(exc_info.value)


def test_an_unstamped_compact_artifact_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    linker = _compact_linker()
    del linker.format_version
    base = tmp_path / "compact_v0"
    with monkeypatch.context() as m:
        m.setattr(Linker, "__reduce__", object.__reduce__)
        joblib.dump(linker, _gz(base), compress=3)

    with pytest.raises(UnsupportedLinkerFormatError, match="re-fit"):
        Linker.load(base)


def test_a_format_1_legacy_artifact_loads(tmp_path: Path) -> None:
    base = tmp_path / "legacy_v1"
    _dump_as_version(Linker(labels_map={"e0": "p0"}), base, 1)

    loaded = Linker.load(base)

    assert loaded.format_version == 1
    assert loaded.predict_mode == "legacy"
    assert loaded.labels_map == {"e0": "p0"}


def test_a_format_2_compact_artifact_round_trips(tmp_path: Path) -> None:
    linker = _compact_linker()
    base = tmp_path / "compact_v2"
    linker.dump(base)

    loaded = Linker.load(base)

    assert LINKER_FORMAT_VERSION == 2
    assert loaded.format_version == 2
    assert loaded.entity_head is not None and linker.entity_head is not None
    X = np.array([[0.0, 0.0], [5.0, 5.0], [2.5, 2.5]])
    labels, scores = loaded.entity_head.predict(X)
    want_labels, want_scores = linker.entity_head.predict(X)
    np.testing.assert_array_equal(labels, want_labels)
    np.testing.assert_allclose(scores, want_scores)
