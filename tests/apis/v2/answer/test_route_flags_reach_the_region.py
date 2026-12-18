"""Route 4's question path binds two flags for its run (`route._engine_answer`): it counts a
bound slot's other values (`bound_options.counting_bound_options`) and leaves party totals out
of the open roles' groups (`party_totals.leaving_party_totals_out`). The region code reads both
on whatever thread the engine runs it on, so each read there must see the flag the route set.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any

import pytest

import search.engine.region.observations.party_totals as party_totals
import search.engine.region.option_coverage as option_coverage
import search.engine.region.phase_answer as phase_answer
import search.engine.region.promote_shape as promote_shape
from search.engine.region.bound_options import counts_bound_options
from search.engine.region.observations.party_totals import leaves_party_totals_out
from tests.apis.v2.answer.doubles import Definitions, Ledger
from tests.apis.v2.answer.recorded_questions import RECORDED_QUESTIONS
from tests.apis.v2.answer.test_route import (
    _app,
    _cell,
    _pinned_date,
    _services,
    _SpendingBank,
    call,
)

_COUNTING = "search.engine.region.option_coverage.counts_bound_options"
_PARTY_TOTALS = "search.engine.region.phase_answer.leaves_party_totals_out"


def _spy(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    name: str,
    reads: list[tuple[str, bool, str]],
) -> None:
    real: Callable[[], bool] = getattr(module, name)

    def read() -> bool:
        value = real()
        reads.append((f"{module.__name__}.{name}", value, threading.current_thread().name))
        return value

    monkeypatch.setattr(module, name, read)


def _counting_a_bound_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """The recorded question binds no slot whose other values are counted, so the menu count
    reads the counting flag as `_known_option_members` does for a bound slot, on the thread
    the count runs on."""
    count = phase_answer.counted_slot_options

    def counted(*args: Any, **kwargs: Any) -> Any:
        option_coverage.counts_bound_options()
        return count(*args, **kwargs)

    monkeypatch.setattr(phase_answer, "counted_slot_options", counted)


def test_a_question_answer_reads_its_flags_set_in_the_region_code(
    monkeypatch: pytest.MonkeyPatch,
):
    reads: list[tuple[str, bool, str]] = []
    _spy(monkeypatch, promote_shape, "counts_bound_options", reads)
    _spy(monkeypatch, option_coverage, "counts_bound_options", reads)
    _spy(monkeypatch, party_totals, "leaves_party_totals_out", reads)
    _spy(monkeypatch, phase_answer, "leaves_party_totals_out", reads)
    _counting_a_bound_slot(monkeypatch)
    app = _app(_services(Definitions(), Ledger()), _cell(llm=_SpendingBank()))

    with _pinned_date():
        reply = asyncio.run(call(app, {"question": RECORDED_QUESTIONS["agricultural-land-kenya"]}))

    assert reply.status == 200
    sites = {site for site, _, _ in reads}
    assert {_COUNTING, _PARTY_TOTALS} <= sites, reads
    assert all(value for _, value, _ in reads), reads
    assert not counts_bound_options()
    assert not leaves_party_totals_out()
