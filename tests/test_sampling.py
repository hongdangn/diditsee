import itertools
import math

import pytest

from diditsee.sampling import Event, cover, metrics, normalize, uniform


def test_reference_indices():
    assert uniform([0, 0.1, 0.4, 0.9], 3) == [0, 2, 3]
    assert uniform([0, 0.1, 0.2], 1) == [1]
    assert uniform([0.0], 4) == [0] * 4
    with pytest.raises(ValueError):
        uniform([0.0], 0)


def test_repeats_and_boundaries():
    m = metrics([0, 0.1, 0.2], [0, 0, 2], [Event(0, 0.2), Event(0.05, 0.1), Event(0.1, 0.2)])
    assert m["events"][0]["hits"] == [0]
    assert m["events"][1]["available"] == 0
    assert m["events"][2]["available"] == 1
    assert m["repeats"] == 1 and m["skipped"] == 1
    assert m["coverage"] == pytest.approx(1 / 3)
    assert metrics([0], [0], [])["coverage"] is None


@pytest.mark.parametrize("bad", [(-0.1, 1), (0, 0), (math.nan, 2), (1, math.inf), (3, 1), (0, 9)])
def test_bad_event(bad):
    with pytest.raises(ValueError):
        normalize([bad], 4)


def test_existing_plan_is_preserved():
    assert cover([0, 1, 2, 3], [0, 1, 3], [Event(1, 3)]) == [0, 1, 3]
    assert cover([0, 1], [0], [Event(0.1, 0.5)]) == [0]


def test_discrete_oracle_against_exhaustive_search():
    times = list(range(5))
    windows = [Event(i, j) for i, j in itertools.combinations(range(6), 2)]
    for events in itertools.combinations(windows, 3):
        for n in [1, 2, 3]:
            possible = any(
                all(any(e.start <= t < e.end for t in subset) for e in events)
                for subset in itertools.combinations(times, n)
            )
            if possible:
                out = cover(times, uniform(times, n), list(events))
                assert sorted(out) == out and len(out) == n
                assert metrics(times, out, list(events))["coverage"] == 1
            else:
                with pytest.raises(ValueError, match="Too few"):
                    cover(times, uniform(times, n), list(events))
