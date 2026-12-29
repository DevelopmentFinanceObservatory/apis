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
from dfo_apis.search.runtime import answer_profile
from dfo_apis.stores.database.withheld_rows import WithheldRows
from tests.apis.v2.answer.offline import offline_app
from tests.apis.v2.answer.test_route import Withdrawn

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


@pytest.mark.parametrize(
    ("variable", "withheld"), [("Count_Person_Urban", True), ("Count_Person", False)]
)
def test_an_answer_that_can_have_a_named_row_states_no_count_and_reads_no_preview(
    monkeypatch: pytest.MonkeyPatch, variable: str, withheld: bool
) -> None:
    """The answer of four series shows no preview, and reads none for a row of its variable."""
    previews: list[object] = []
    monkeypatch.setattr(dispatch, "_build_observations", lambda *a, **_: previews.append(a))
    withdrawn = Withdrawn(rows=frozenset({WithheldRows(version_id="cv_a", stat_var=variable)}))
    with offline_app(withdrawn=withdrawn) as app, TestClient(app) as client:
        reply = client.post("/v2/search/resolve", json={"question": "urban population"})

    (part,) = reply.json()["parts"]
    codes = {warning["code"] for warning in part["warnings"]}
    assert ("observations_withdrawn" in codes) is withheld
    assert "withdrawal_check_failed" not in codes
    assert ("series" in part.get("coverage", {})) is not withheld
    assert previews == []
