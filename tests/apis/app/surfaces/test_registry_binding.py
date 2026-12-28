"""Retained endpoints and Search scope warnings match the code registry."""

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
    """Every `why` Search can put on `bilateral_reading_unavailable` (`WITHHELD_WHYS`) is a
    reason the registry lists for it, every listed reason is one Search can state, and each
    has a message, `slot_not_served` alone naming the slot in `params`."""
    assert frozenset(WARNING_REASONS[BILATERAL_READING_UNAVAILABLE]) == WITHHELD_WHYS
    for why in get_args(WithheldWhy):
        slot = "crsTypeOfFinance" if why == "slot_not_served" else None
        warning = _withheld_warning("spec", Withheld(why=why, slot=slot))
        expected = {"why": why} if slot is None else {"why": why, "slot": slot}
        assert (warning.code, warning.params) == (BILATERAL_READING_UNAVAILABLE, expected)


def test_the_stated_choice_warning_states_the_registered_reasons_and_no_other():
    """Every `why` a `provider_not_offered` option can carry (`provider_options.NotOfferedWhy`, which
    types every builder) has a message reason on `stated_choice_not_applied`
    (`scope_decision._NOT_OFFERED_WHYS`), and the registry lists exactly those reasons for
    the code."""
    whys = frozenset(get_args(NotOfferedWhy.__value__))
    assert "constant_prices" in whys
    assert whys == frozenset(_NOT_OFFERED_WHYS)
    assert frozenset(WARNING_REASONS[STATED_CHOICE_NOT_APPLIED]) == whys
