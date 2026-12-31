"""Audit event coverage across frame budgets without loading a checkpoint."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .media import MAX_SLOTS, Source
from .sampling import Event, metrics, normalize, uniform


def sweep(
    path: str | Path,
    evidence: Iterable[Event | tuple],
    budgets: Iterable[int] = (4, 8, 16, 32, 64),
) -> list[dict]:
    """Index one clip once, then simulate each uniform budget on that same PTS list."""
    counts = list(budgets)
    if not counts or any(type(n) is not int or not 1 <= n <= MAX_SLOTS for n in counts):
        raise ValueError(f"Choose integer budgets in [1, {MAX_SLOTS}]")
    src = Source.load(path)
    if not src.video:
        raise ValueError("A sampling sweep needs a video")
    events = normalize(evidence, src.info["duration"])
    if not events:
        raise ValueError("Provide at least one event")
    rows = []
    for n in counts:
        indices = uniform(src.times, n)
        rows.append(dict(indices=indices, **metrics(src.times, indices, events)))
    return rows
