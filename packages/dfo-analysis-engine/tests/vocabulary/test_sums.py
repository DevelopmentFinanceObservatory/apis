"""`ExactTotal` rounds a total as `summed_total` does, for any addends in any order and split."""

from __future__ import annotations

import math
import random
import struct

import pytest

from dfo_analysis_engine.vocabulary.sums import ExactTotal, summed_total

_SPECIAL = (
    0.0,
    -0.0,
    5e-324,
    -5e-324,
    2.2250738585072014e-308,
    1.0,
    -1.0,
    1e308,
    -1e308,
    1.7976931348623157e308,
    -1.7976931348623157e308,
    math.inf,
    -math.inf,
    math.nan,
    1e16,
)


def _drawn(rng: random.Random) -> list[float]:
    values: list[float] = []
    for _ in range(rng.randint(0, 50)):
        kind = rng.random()
        if kind < 0.3:
            values.append(rng.choice(_SPECIAL))
        elif kind < 0.6:
            values.append(struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0])
        elif kind < 0.8:
            values.append(rng.uniform(-1.0, 1.0) * 10.0 ** rng.randint(-320, 308))
        else:
            values.append(float(rng.randint(-(10**6), 10**6)))
    return values


def _same(left: float, right: float) -> bool:
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    return struct.pack("<d", left) == struct.pack("<d", right)


@pytest.mark.parametrize("seed", range(4))
def test_an_exact_total_equals_summed_total_bit_for_bit(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(1000):
        values = _drawn(rng)
        whole = ExactTotal()
        for value in values:
            whole.add(value)
        # The same addends in two parts, merged.
        cut = rng.randint(0, len(values))
        first, second = ExactTotal(), ExactTotal()
        for value in values[:cut]:
            first.add(value)
        for value in values[cut:]:
            second.add(value)
        first.merge(second)

        expected = summed_total(values)
        assert _same(whole.total(), expected), values
        assert _same(first.total(), expected), values
