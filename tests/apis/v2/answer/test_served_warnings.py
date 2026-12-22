"""Every warning code the engine can emit is one the v2 contract declares or one
`served_warnings.DROPPED` leaves out with a reason."""

from __future__ import annotations

from dfo_apis.v2.answer.served_warnings import DROPPED
from dfo_apis.v2.contract import warning_codes
from search.engine.codes import WARNING_CODES


def test_every_engine_warning_code_is_declared_or_dropped() -> None:
    assert sorted(WARNING_CODES - warning_codes() - DROPPED.keys()) == []


def test_a_dropped_code_is_an_engine_code_the_contract_does_not_declare() -> None:
    assert sorted(DROPPED.keys() - WARNING_CODES) == []
    assert sorted(DROPPED.keys() & warning_codes()) == []
    assert all(reason.strip() for reason in DROPPED.values())
