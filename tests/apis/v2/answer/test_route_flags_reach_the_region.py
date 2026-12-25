"""Route 4's question path binds two flags for its run (`route._engine_answer`): it leaves out
the previews and menus no part shows (`unshown_reads.leaving_unshown_out`) and leaves party
totals out of the open roles' groups (`party_totals.leaving_party_totals_out`). The region code
reads both on whatever thread the engine runs it on, so each read there must see the flag the
route set.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

import search.engine.region.observations.dispatch as dispatch
import search.engine.region.observations.party_totals as party_totals
import search.engine.region.option_coverage as option_coverage
import search.engine.region.phase_answer as phase_answer
import search.engine.region.unshown_reads as unshown_reads
from search.engine.region.observations.party_totals import leaves_party_totals_out
from search.engine.region.unshown_reads import leaves_unshown_out
from tests.apis.v2.answer.offline import offline_app

_UNSHOWN = "search.engine.region.unshown_reads.leaves_unshown_out"
_PARTY_TOTALS = "search.engine.region.observations.party_totals.leaves_party_totals_out"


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


def test_a_question_answer_reads_its_flags_set_in_the_region_code(
    monkeypatch: pytest.MonkeyPatch,
):
    """The run of a question with four series counts no slot menu, builds the provenance facet
    menu alone and reads no preview. Its `unit_per_series` names come from the read plan."""
    reads: list[tuple[str, bool, str]] = []
    _spy(monkeypatch, unshown_reads, "leaves_unshown_out", reads)
    _spy(monkeypatch, phase_answer, "leaves_unshown_out", reads)
    _spy(monkeypatch, party_totals, "leaves_party_totals_out", reads)
    _spy(monkeypatch, phase_answer, "leaves_party_totals_out", reads)
    counted: list[object] = []
    monkeypatch.setattr(option_coverage, "option_axis_facts", lambda *a, **_: counted.append(a))
    _spy(monkeypatch, option_coverage, "leaves_slot_menus_out", reads)
    axes: list[Any] = []
    build = option_coverage._facet_options

    def menus(*args: Any, **kwargs: Any) -> Any:
        axes.append(kwargs["axes"])
        return build(*args, **kwargs)

    monkeypatch.setattr(option_coverage, "_facet_options", menus)
    previews: list[object] = []
    monkeypatch.setattr(dispatch, "_build_observations", lambda *a, **_: previews.append(a))

    with offline_app() as app, TestClient(app) as client:
        reply = client.post("/v2/search/resolve", json={"question": "urban population"})

    assert reply.status_code == 200
    (part,) = reply.json()["parts"]
    assert part["coverage"]["series"] == 4
    (warning,) = [w for w in part["warnings"] if w["code"] == "unit_per_series"]
    assert [m["id"] for m in warning["params"]["members"]] == ["Count_Person_Urban"]
    sites = {site for site, _, _ in reads}
    assert {_UNSHOWN, _PARTY_TOTALS} <= sites, reads
    assert all(value for _, value, _ in reads), reads
    assert counted == previews == []
    assert set(axes) == {("provenance",)}
    assert not leaves_unshown_out()
    assert not leaves_party_totals_out()
