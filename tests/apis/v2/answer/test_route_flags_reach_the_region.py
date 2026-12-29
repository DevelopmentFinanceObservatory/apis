"""Route 4's question path binds `answer_profile.V2` for its run (`route._engine_answer`): it
leaves out the previews and menus no part shows and leaves party totals out of the open roles'
groups. The region code reads the profile on whatever thread the engine runs it on, so each read
there must see the one the route set.
"""

from __future__ import annotations

import sys
import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient

import search.engine.region.observations.dispatch as dispatch
import search.engine.region.option_coverage as option_coverage
from dfo_apis.search.models.spec.observations import (
    ObservationPoint,
    ObservationSeries,
    SeriesEntityRef,
    SeriesStatVarRef,
    SpecObservations,
)
from dfo_apis.search.runtime import answer_profile
from dfo_apis.stores.database.withheld_rows import WithheldRows
from tests.apis.v2.answer.offline import offline_app

_REGION = "search.engine.region."


def test_a_question_answer_reads_its_flags_set_in_the_region_code(
    monkeypatch: pytest.MonkeyPatch,
):
    """The run of a question with four series counts no slot menu, builds the provenance facet
    menu alone and reads no preview. Its `unit_per_series` names come from the read plan."""
    reads: list[tuple[str, answer_profile.AnswerProfile, str]] = []
    real = answer_profile.current

    def read() -> answer_profile.AnswerProfile:
        profile = real()
        site = sys._getframe(1).f_globals["__name__"]
        reads.append((site, profile, threading.current_thread().name))
        return profile

    monkeypatch.setattr(answer_profile, "current", read)
    counted: list[object] = []
    monkeypatch.setattr(option_coverage, "option_axis_facts", lambda *a, **_: counted.append(a))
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
    sites = {site.removeprefix(_REGION) for site, _, _ in reads}
    assert {"unshown_reads", "phase_answer", "option_coverage"} <= sites, reads
    assert all(p.unshown_left_out and p.party_totals_left_out for _, p, _ in reads), reads
    assert counted == previews == []
    assert set(axes) == {("provenance",)}
    assert real() == answer_profile.API


class _Named:
    """No withdrawn dataset, and `row` named as wrong, by `named` calls of `rows`."""

    def __init__(self, row: WithheldRows, *, named: int) -> None:
        self._row, self._left = row, named

    def begin(self) -> None: ...

    async def current(self) -> frozenset[str]:
        return frozenset()

    def rows(self) -> frozenset[WithheldRows]:
        self._left -= 1
        return frozenset() if self._left >= 0 else frozenset({self._row})


@pytest.mark.parametrize(
    ("variable", "named", "code"),
    [
        pytest.param("Count_Person_Urban", 0, "observations_withdrawn", id="before the run"),
        pytest.param("Count_Person_Urban", 1, "withdrawal_check_failed", id="during the run"),
        pytest.param("Count_Person", 0, None, id="another variable"),
    ],
)
def test_an_answer_of_many_series_states_no_count_read_from_a_named_row(
    monkeypatch: pytest.MonkeyPatch, variable: str, named: int, code: str | None
) -> None:
    """An answer that shows no preview reads one where a row of its variable is named, and one
    whose run began before the row was named is taken as not compared."""
    series = ObservationSeries(
        stat_var=SeriesStatVarRef(ref="Count_Person_Urban"),
        entities=[SeriesEntityRef(role="observationAbout", ref="country/KEN")],
        points=[ObservationPoint(date="2021", value=1.0)],
        total_obs=1,
    )
    preview = SpecObservations(series=[series], total_obs=1, truncated=False)
    read: list[object] = []
    monkeypatch.setattr(dispatch, "_build_observations", lambda *a, **_: (preview, read.append(a)))
    withdrawn = _Named(WithheldRows(version_id="cv_a", stat_var=variable), named=named)
    with offline_app(withdrawn=withdrawn) as app, TestClient(app) as client:
        reply = client.post("/v2/search/resolve", json={"question": "urban population"})

    (part,) = reply.json()["parts"]
    codes = {w["code"] for w in part["warnings"]}
    assert codes & {"observations_withdrawn", "withdrawal_check_failed"} == ({code} - {None})
    assert ("series" in part.get("coverage", {})) is (code is None)
    assert bool(read) is (code == "observations_withdrawn")
