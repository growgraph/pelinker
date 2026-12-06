"""The format version :meth:`Linker.dump` stamps and :meth:`Linker.load` checks."""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import pytest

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
