from __future__ import annotations

from typing import get_args

from dfo_spec_kit.registry import WARNING_REASONS

from dfo_apis.search.models.parts.warning_codes import (
    BILATERAL_READING_UNAVAILABLE,
    STATED_CHOICE_NOT_APPLIED,
)
from dfo_apis.search.scope.axes.provider_options import (
    WITHHELD_WHYS,
    NotOfferedWhy,
    Withheld,
    WithheldWhy,
)
from search.engine.region.scope_decision import _NOT_OFFERED_WHYS, _withheld_warning


def test_the_bilateral_reading_warning_states_the_registered_reasons_and_no_other():
    assert frozenset(WARNING_REASONS[BILATERAL_READING_UNAVAILABLE]) == WITHHELD_WHYS
    for why in get_args(WithheldWhy):
        slot = "crsTypeOfFinance" if why == "slot_not_served" else None
        warning = _withheld_warning("spec", Withheld(why=why, slot=slot))
        expected = {"why": why} if slot is None else {"why": why, "slot": slot}
        assert (warning.code, warning.params) == (BILATERAL_READING_UNAVAILABLE, expected)


def test_the_stated_choice_warning_states_the_registered_reasons_and_no_other():
    whys = frozenset(get_args(NotOfferedWhy.__value__))
    assert "constant_prices" in whys
    assert whys == frozenset(_NOT_OFFERED_WHYS)
    assert frozenset(WARNING_REASONS[STATED_CHOICE_NOT_APPLIED]) == whys
