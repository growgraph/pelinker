"""Span-forced linking: the linker's decision on a span someone else chose.

:meth:`~pelinker.model.Linker.predict` proposes its own spans, so scoring it against gold
by overlap mixes two questions: did it find the predicate, and did it link it right.
:func:`link_spans` answers only the second. For each gold span it takes the W1–W3 window
the span covers (the window stage (A) would have drawn a training vector from) and
returns what each gate of the linker says about that window.

The span is given, so whether it is a predicate mention at all is already answered: the
negative screener's verdict is reported but never makes a given span abstain. The OOV
gate, the cluster head and the membership threshold decide whether the linker can link it.

A span with no window of its own (longer than three words, or cut mid-token) falls back
to the window with the largest Jaccard overlap (ties: the shorter window, then the
first), and is marked ``overlap`` so it can be sliced out of a score.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from pelinker.core.onto import MentionCandidate
from pelinker.model import RowDecision, Linker

WindowMatch = Literal["exact", "overlap", "none"]


@dataclass(frozen=True)
class SpanLink:
    """The linker's decision on one given span."""

    a: int
    b: int
    window_match: WindowMatch
    window: tuple[int, int] | None
    """Character range of the window the decision was read from."""
    decision: RowDecision | None
    """Every gate's verdict on that window; ``None`` without a window."""
    entity_id: str | None
    """KB-out id when every gate passes and membership clears the threshold, else
    ``None`` (the system abstains on this span)."""

    @property
    def direction(self) -> str | None:
        """The mention's own direction (:attr:`RowDecision.direction`) when linked."""
        return (
            None
            if self.entity_id is None or self.decision is None
            else self.decision.direction
        )

    @property
    def direction_score(self) -> float | None:
        """Probability of :attr:`direction`; ``None`` when there is no direction."""
        return (
            None
            if self.entity_id is None or self.decision is None
            else self.decision.direction_score
        )


def match_window(
    a: int, b: int, windows: Sequence[tuple[int, int]]
) -> tuple[int | None, WindowMatch]:
    """Index of the window for span ``[a, b)``, and how it matched."""
    best: tuple[float, int, int] | None = None
    for i, (wa, wb) in enumerate(windows):
        if (wa, wb) == (a, b):
            return i, "exact"
        overlap = min(b, wb) - max(a, wa)
        if overlap <= 0:
            continue
        jaccard = overlap / (max(b, wb) - min(a, wa))
        # Larger overlap first, then the shorter window.
        key = (jaccard, -(wb - wa), -i)
        if best is None or key > best:
            best = key
    if best is None:
        return None, "none"
    return -best[2], "overlap"


def _decided_entity(decision: RowDecision, threshold: float) -> str | None:
    """The id the linker emits for this given span, or ``None``.

    The screener is not consulted: a given span is a predicate mention by assumption.
    """
    if not decision.oov_pass:
        return None
    if decision.membership < threshold:
        return None
    return decision.entity_id


def link_spans(
    linker: Linker,
    text: str,
    spans: Sequence[tuple[int, int]],
    *,
    threshold: float,
    use_gpu: bool = False,
    max_length: int | None = None,
) -> list[SpanLink]:
    """Force a decision on each ``(a, b)`` span of ``text`` (absolute offsets)."""
    if not spans:
        return []
    embeddings, mentions = linker.encode_windows([text], max_length, use_gpu=use_gpu)
    windows, rows = _windows_of_first_text(mentions)
    decisions = [] if embeddings is None else linker.decide_rows(embeddings)
    out: list[SpanLink] = []
    for a, b in spans:
        idx, how = match_window(a, b, windows)
        if idx is None:
            out.append(SpanLink(a, b, "none", None, None, None))
            continue
        decision = decisions[rows[idx]]
        out.append(
            SpanLink(
                a=a,
                b=b,
                window_match=how,
                window=windows[idx],
                decision=decision,
                entity_id=_decided_entity(decision, threshold),
            )
        )
    return out


def embed_spans(
    linker: Linker,
    text: str,
    spans: Sequence[tuple[int, int]],
    *,
    use_gpu: bool = False,
    max_length: int | None = None,
) -> list[np.ndarray | None]:
    """The fused vector of the window each span is read from, as in :func:`link_spans`.

    ``None`` for a span no window touches. Lets another model decide on exactly the
    vector the linker would have decided on.
    """
    if not spans:
        return []
    embeddings, mentions = linker.encode_windows([text], max_length, use_gpu=use_gpu)
    windows, rows = _windows_of_first_text(mentions)
    matrix = None if embeddings is None else embeddings.detach().cpu().numpy()
    out: list[np.ndarray | None] = []
    for a, b in spans:
        idx, _ = match_window(a, b, windows)
        out.append(None if idx is None or matrix is None else matrix[rows[idx]])
    return out


def _windows_of_first_text(
    mentions: Sequence[MentionCandidate],
) -> tuple[list[tuple[int, int]], list[int]]:
    """Absolute ranges of the windows of text 0, and their row in the mention tensor."""
    windows: list[tuple[int, int]] = []
    rows: list[int] = []
    for row, m in enumerate(mentions):
        if m.itext not in (0, None) or m.a_abs is None or m.b_abs is None:
            continue
        windows.append((m.a_abs, m.b_abs))
        rows.append(row)
    return windows, rows
