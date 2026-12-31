"""Sampling and event metrics on an explicit presentation-time axis."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    start: float
    end: float
    label: str = ""

    def __post_init__(self):
        if not (
            math.isfinite(self.start) and math.isfinite(self.end) and 0 <= self.start < self.end
        ):
            raise ValueError("Evidence needs finite seconds with 0 <= start < end")
        if not isinstance(self.label, str):
            raise ValueError("Event label must be text")


def normalize(events: Iterable, duration: float) -> list[Event]:
    result = []
    for item in events:
        event = item if isinstance(item, Event) else Event(*item)
        if event.end > duration + 1e-6 or event.start >= duration:
            raise ValueError(f"Event falls outside the {duration:.6f}s video")
        result.append(event)
    return result


def nearest(times: Sequence[float], t: float) -> int:
    j = bisect_left(times, t)
    if not j:
        return 0
    if j == len(times) or t - times[j - 1] <= times[j] - t + 1e-10:
        return j - 1
    return j


def uniform(times: Sequence[float], n: int) -> list[int]:
    """Nearest PTS on an endpoint-inclusive time grid. Keep repeated indices."""
    if n <= 0:
        raise ValueError("Frame count must be positive")
    if n == 1:
        return [nearest(times, times[-1] / 2)]
    return [nearest(times, i * times[-1] / (n - 1)) for i in range(n)]


def cover(times: Sequence[float], base: list[int], events: list[Event]) -> list[int]:
    """Greedy right-endpoint interval stabbing with a fixed number of slots."""
    if not events:
        raise ValueError("Evidence replay needs at least one event")
    if all(
        any(event.start <= times[j] < event.end for j in base)
        or bisect_left(times, event.start) == bisect_left(times, event.end)
        for event in events
    ):
        return list(base)
    plan = list(base)
    locked: set[int] = set()
    for event in sorted(events, key=lambda e: e.end):
        if any(event.start <= times[plan[i]] < event.end for i in locked):
            continue
        last = bisect_left(times, event.end) - 1
        if last < 0 or times[last] < event.start:
            continue  # impossible even with every frame
        available = set(range(len(plan))) - locked
        if not available:
            raise ValueError("Too few frames to cover the events. Increase --frames")
        # Prefer moving a slot that already hits this window.
        hits = [i for i in available if event.start <= times[plan[i]] < event.end]
        idx = min(hits or available, key=lambda i: (abs(times[plan[i]] - times[last]), i))
        plan[idx] = last
        locked.add(idx)
    return sorted(plan)


def metrics(times: Sequence[float], indices: list[int], events: list[Event]) -> dict:
    selected = set(indices)
    rows = []
    for i, e in enumerate(events):
        a, b = bisect_left(times, e.start), bisect_left(times, e.end)
        hits = sorted(j for j in selected if a <= j < b)
        rows.append(
            dict(
                label=e.label or f"Event {i + 1}",
                start=e.start,
                end=e.end,
                available=b - a,
                hits=hits,
                covered=bool(hits),
            )
        )
    covered = sum(r["covered"] for r in rows)
    return dict(
        selected=len(indices),
        unique=len(selected),
        repeats=len(indices) - len(selected),
        skipped=len(times) - len(selected),
        events=rows,
        covered=covered,
        coverage=covered / len(rows) if rows else None,
    )


def miss_risk(duration: float, selected_times: Iterable[float], window: float) -> dict:
    """Exact miss probability for a uniformly located, fully contained event.

    A sample at t hits an event starting in (t - window, t]. Each uncovered
    gap of length g contributes max(0, g - window) to the measure of misses.
    This includes the gaps before the first sample and after the last.
    """
    if not math.isfinite(duration) or not math.isfinite(window) or not 0 < window <= duration:
        raise ValueError("Choose a positive event duration no longer than the video")
    times = sorted(set(selected_times))
    if any(not 0 <= t <= duration for t in times):
        raise ValueError("Sample timestamps must lie inside the video")
    boundaries = [0.0, *times, duration]
    pairs = list(zip(boundaries[:-1], boundaries[1:], strict=True))
    a, b = max(pairs, key=lambda pair: pair[1] - pair[0])
    if window == duration:
        risk = float(not any(t < duration for t in times))
    else:
        missed = math.fsum(max(0.0, end - start - window) for start, end in pairs)
        risk = min(1.0, missed / (duration - window))
    return dict(window=window, miss_rate=risk, largest_gap=b - a, gap_start=a, gap_end=b)
