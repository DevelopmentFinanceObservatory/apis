"""What each step of a calculation keeps of what its values are divided by."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.analysis.builds.frame_facts import FrameFacts, after
from dfo_apis.datasets.serving.builds.price_basis import NativePrices


def _base(variable: str, word: str | None) -> FrameFacts:
    listed = {(None, word)} | ({(variable, word)} if word else set())
    return FrameFacts(prices=NativePrices(per=frozenset(listed)), kinds={None: None})


def _step(verb: Verb, **parameters: object) -> SimpleNamespace:
    return SimpleNamespace(verb=verb, parameters=SimpleNamespace(**parameters))


_PER_PERSON, _TOTAL = _base("PerHead", "person"), _base("Amount", None)


@pytest.mark.parametrize(
    ("verb", "sides", "word"),
    [
        (Verb.COMPARE, [_PER_PERSON, _PER_PERSON], "person"),
        (Verb.SUM_OF, [_PER_PERSON, _PER_PERSON], "person"),
        (Verb.QUOTIENT_OF, [_PER_PERSON, _PER_PERSON], None),
        (Verb.SHARE_OF, [_PER_PERSON, _PER_PERSON], None),
        (Verb.COMPARE, [_PER_PERSON, _TOTAL], None),
        (Verb.COMPARE, [_TOTAL, _TOTAL], None),
    ],
)
def test_a_difference_of_amounts_per_person_is_per_person_and_a_quotient_is_not(
    verb: Verb, sides: list[FrameFacts], word: str | None
) -> None:
    made = after(_step(verb), sides, name="ops_a")

    assert made.prices.divisor_of("dcid:ops_a") == word
    # A share states the amounts of its two sides beside it, in their own units.
    assert made.prices.divisor_of("PerHead") == ("person" if _PER_PERSON in sides else word)
    beside = after(_step(Verb.JOIN), [made, _TOTAL, _PER_PERSON], name="ops_b").prices
    assert beside.divisor_of("dcid:ops_a") == word
    assert (beside.divisor_of("PerHead"), beside.divisor_of("Amount")) == ("person", None)
