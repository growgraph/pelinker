"""The polarity pairs derivation: family cross product, explicit pairs, refusals."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from pelinker.clustering.revision import load_polarity_pairs

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "run"
    / "preprocessing"
    / "derive_polarity_pairs.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("derive_polarity_pairs", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()

KB = pd.DataFrame(
    {
        "entity_id": ["A", "I", "U", "D", "P", "N", "X"],
        "label": [
            "activates",
            "inhibits",
            "upregulates",
            "downregulates",
            "positively correlated with",
            "negatively correlated with",
            "binds to",
        ],
    }
)
COLUMNS = [
    "kind",
    "entity_id",
    "label",
    "family",
    "opposite_entity_id",
    "opposite_label",
    "suggested",
    "verdict",
    "note",
]


def _row(kind, eid, label, family="", oid="", olabel="", verdict="accept"):
    return [kind, eid, label, family, oid, olabel, "accept", verdict, ""]


def _review(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS)


def _labels() -> dict[str, str]:
    return dict(zip(KB["entity_id"], KB["label"]))


def test_family_cross_product_and_explicit_pairs() -> None:
    review = _review(
        [
            _row("family", "A", "activates", "raise"),
            _row("family", "U", "upregulates", "raise"),
            _row("family", "I", "inhibits", "lower"),
            _row("family", "D", "downregulates", "lower", verdict="reject"),
            _row(
                "pair",
                "P",
                "positively correlated with",
                oid="N",
                olabel="negatively correlated with",
            ),
        ]
    )
    mod.check_review(review, _labels())
    pairs = mod.derive_pairs(review)
    got = {frozenset((a, b)) for a, b in zip(pairs.label, pairs.opposite_label)}
    assert got == {
        frozenset(("activates", "inhibits")),
        frozenset(("upregulates", "inhibits")),
        frozenset(("positively correlated with", "negatively correlated with")),
    }
    assert sorted(pairs.source) == ["family", "family", "pair"]


def test_duplicate_pair_is_written_once() -> None:
    review = _review(
        [
            _row("family", "A", "activates", "raise"),
            _row("family", "I", "inhibits", "lower"),
            _row("pair", "I", "inhibits", oid="A", olabel="activates"),
        ]
    )
    assert len(mod.derive_pairs(review)) == 1


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (_row("family", "A", "activates", "raise", verdict=""), "verdict"),
        (_row("family", "A", "activates", "up"), "family"),
        (_row("family", "Z", "zaps", "raise"), "not in the KB"),
        (_row("family", "A", "activate", "raise"), "KB label"),
        (
            _row("pair", "P", "positively correlated with", oid="Q", olabel="q"),
            "not in the KB",
        ),
        (_row("both", "A", "activates"), "kind"),
    ],
)
def test_unreviewed_or_stale_rows_are_refused(row, message) -> None:
    with pytest.raises(ValueError, match=message):
        mod.check_review(_review([row]), _labels())


def test_cli_output_loads_as_polarity_pairs(tmp_path: Path) -> None:
    review = tmp_path / "polarity.review.csv"
    _review(
        [
            _row("family", "A", "activates", "raise"),
            _row("family", "I", "inhibits", "lower"),
        ]
    ).to_csv(review, index=False)
    kb = tmp_path / "kb.csv"
    KB.to_csv(kb, index=False)
    out = tmp_path / "polarity_pairs.csv"
    result = CliRunner().invoke(
        mod.main,
        [
            "--review-csv",
            str(review),
            "--kb-csv-path",
            str(kb),
            "--output-path",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert load_polarity_pairs(out) == frozenset({frozenset(("activates", "inhibits"))})


def test_cli_refuses_the_unreviewed_sheet(tmp_path: Path) -> None:
    review = tmp_path / "polarity.review.csv"
    _review([_row("family", "A", "activates", "raise", verdict="")]).to_csv(
        review, index=False
    )
    kb = tmp_path / "kb.csv"
    KB.to_csv(kb, index=False)
    result = CliRunner().invoke(
        mod.main,
        [
            "--review-csv",
            str(review),
            "--kb-csv-path",
            str(kb),
            "--output-path",
            str(tmp_path / "o.csv"),
        ],
    )
    assert result.exit_code != 0
    assert "verdict" in result.output
