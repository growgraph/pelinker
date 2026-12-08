"""Shared pieces of the human adjudication sheets: context windows, verdict κ, sense ids."""

from __future__ import annotations

import re
from collections.abc import Mapping

from sklearn.metrics import cohen_kappa_score


CONTEXT_CHARS = 60
SPAN_OPEN = "【"
SPAN_CLOSE = "】"

SENSE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
"""A sense id: letters, digits, ``_`` and ``-``, so it never holds a class-key separator.

Separators in use: :data:`~pelinker.eval.reference.SENSE_SEPARATOR` and
:data:`~pelinker.kb.classes.CLASS_SEPARATOR`.
"""


def context_window(text: str, a: int, b: int, *, chars: int = CONTEXT_CHARS) -> str:
    """``text[a:b]`` marked in place, with ``chars`` characters either side, on one line."""
    lo = max(0, a - chars)
    hi = min(len(text), b + chars)
    return (
        (text[lo:a] + SPAN_OPEN + text[a:b] + SPAN_CLOSE + text[b:hi])
        .replace("\t", " ")
        .replace("\n", " ")
    )


def verdict_kappa(
    first: Mapping[str, str], second: Mapping[str, str]
) -> dict[str, float | int]:
    """Cohen's κ between two adjudicators' verdicts on the items both decided.

    ``kappa`` is absent, not 0, when fewer than two items are shared or the two sides use
    a single category between them: κ is undefined there.
    """
    shared = sorted(set(first) & set(second))
    a = [first[i] for i in shared]
    b = [second[i] for i in shared]
    report: dict[str, float | int] = {
        "n_items_first": len(first),
        "n_items_second": len(second),
        "n_items_shared": len(shared),
        "n_agree": sum(x == y for x, y in zip(a, b)),
    }
    if shared:
        report["observed_agreement"] = report["n_agree"] / len(shared)
    if len(shared) >= 2 and len(set(a) | set(b)) > 1:
        report["kappa"] = float(cohen_kappa_score(a, b))
    return report


def check_sense_id(sense: str) -> str:
    """``sense`` stripped, or a ``ValueError`` when it is not a valid sense id."""
    value = sense.strip()
    if not SENSE_ID_PATTERN.match(value):
        raise ValueError(
            f"sense id {sense!r} must match {SENSE_ID_PATTERN.pattern} (letters, "
            "digits, '_' and '-')"
        )
    return value
