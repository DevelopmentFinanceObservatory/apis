"""An answer no one dataset family holds (`FamilyUnplaced`), placed by the identity rules
themselves: a question's part answers no_data, an unplaced alternate is left out of its part,
a merge of two parts leaves them apart, and a resubmit refuses with a 422. A posted definition
the rules refuse is a 400 whose reply and log hold none of the caller's text."""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import search.engine.v1.routes as v1_routes
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from search.engine import app as search_app_module
from tests.apis.search import test_dataset_resubmit as resubmit
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    member_walk_reader,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.search.v2_identity.test_family_unplaced import (
    _counted,
    _entry,
    _families,
    _people,
    _pinned,
    _population,
    _resubmitted,
    _unplaced,
)
from tests.apis.search.v2_identity.test_family_unplaced import (
    _listed_catalogue as _listed_catalogue,
)
from tests.fixtures import FakeLLM, PinnedDatetime, make_resolver

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_listed_catalogue",
    "_doors_issue_version_2",
)

_PEOPLE = "Person|count|measuredValue||"
_CRS = "provenance/OECDCreditorReportingSystem"
_CENSUS = "dc/base/IndiaCensus"
_OTHER = "dc/base/WorldDevelopmentIndicators"
_WIKIDATA = "dc/base/WikidataPopulation"
_ELECTED = "FinancialFlow|grantEquivalent|measuredValue|Nominal|"
_ALTERNATE = "FinancialObligation|amount|measuredValue|Nominal|"
_PROPERTIES = (
    "crsCooperationModality",
    "crsPurpose",
    "crsTypeOfFinance",
    "crsTypeOfFlow",
    "financialFlowType",
    "financialObligationType",
    "gender",
)
_TYPED = "callerTypedThisText"


@pytest.fixture
def _doors_issue_version_2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Search's own doors, which issue version 1, here serve what `/v2` runs the engine for."""
    monkeypatch.setattr(search_app_module, "admitting", lambda _version: admitting(2))
    for name in ("resolve_async", "resolve_events"):
        resolve = getattr(v1_routes, name)

        def version_2(*args, _resolve=resolve, **kwargs):
            kwargs["identity_version"] = 2
            return _resolve(*args, **kwargs)

        monkeypatch.setattr(v1_routes, name, version_2)


def _post(
    body: dict[str, Any],
    *,
    served: dict[str, list[dict[str, Any]]] | None = None,
    door: str = "resolve",
) -> tuple[int, dict[str, Any]]:
    """The reply of `door` to `body`, over the counts `served` where given."""
    graph = resubmit.gender_fold_graph()
    # The male count is another publisher's.
    graph._obs[f"{resubmit.MALE_SV}|country/IND"] = [
        {**row, "provenanceId": _OTHER} for row in graph._obs[f"{resubmit.MALE_SV}|country/IND"]
    ]
    graph._obs.update(served or {})
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        materialise_graph=member_walk_reader(graph),
    )
    with (
        patch("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime),
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        reply = client.post(f"/api/search/{door}", json=body)
    return reply.status_code, reply.json()


_FAMILY = f"@{_PEOPLE}"
_SOUND = _population(family=_FAMILY)
_OUTSIDE = _population(
    family=_FAMILY, slots=[{"property": _TYPED, "binding": {"state": "value", "ref": _TYPED}}]
)
_OUTSIDE_UNBOUND = _population(
    family=_FAMILY, slots=[{"property": _TYPED, "binding": {"state": "unbound"}}]
)
_FAMILYLESS_UNBOUND = _population(slots=[{"property": _TYPED, "binding": {"state": "unbound"}}])
_ORIGIN = {
    "entity_groups": {},
    "asked": {"measure": [], "window": "all"},
}


@pytest.mark.parametrize(
    ("entries", "pointer"),
    [
        ([_entry(_OUTSIDE)], "/input/entries/0/identity"),
        ([_entry(_OUTSIDE_UNBOUND)], "/input/entries/0/identity"),
        ([_entry(_FAMILYLESS_UNBOUND)], "/input/entries/0/identity"),
        ([_entry(_SOUND), _entry(_OUTSIDE)], "/input/entries/1/identity"),
        (
            [
                {
                    "entry_kind": "candidates",
                    "variable_text": "people",
                    "ordering": "intent_rank",
                    "truncated": False,
                    "candidates": [{"identity": _SOUND}, {"identity": _OUTSIDE}],
                }
            ],
            "/input/entries/0/candidates/1/identity",
        ),
        (
            [_entry(_SOUND, origin={**_ORIGIN, "identity": _OUTSIDE})],
            "/input/entries/0/origin/identity",
        ),
    ],
    ids=["entry", "unbound-slot", "unbound-slot-no-family", "second-entry", "candidate", "origin"],
)
def test_a_posted_slot_outside_its_family_refuses_without_the_callers_text(
    entries, pointer, caplog
):
    with caplog.at_level(logging.DEBUG):
        status, body = _post(_resubmitted(*entries))
    assert (status, body["code"], body["pointer"]) == (400, "request_invalid", pointer)
    assert _TYPED not in str(body)
    assert _TYPED not in caplog.text


@pytest.mark.parametrize("identity", [_OUTSIDE_UNBOUND, _FAMILYLESS_UNBOUND])
def test_options_refuses_an_unbound_slot_outside_every_family(identity, caplog):
    body = {"identity": identity, "for": {"role": "observationAbout", "scope": "peers"}}
    with caplog.at_level(logging.DEBUG):
        status, reply = _post(body, door="options")
    assert (status, reply["code"], reply["pointer"]) == (400, "request_invalid", "/identity")
    assert _TYPED not in str(reply)
    assert _TYPED not in caplog.text


@pytest.mark.parametrize(
    "slot",
    [
        {"property": "gender", "binding": {"state": "unbound"}},
        {"property": _TYPED, "binding": {"state": "value", "ref": _TYPED}},
        {"property": _TYPED, "binding": {"state": "absent"}},
    ],
    ids=["family-property", "bound", "absent"],
)
def test_an_identity_naming_no_family_keeps_the_slots_a_stored_one_may_state(slot):
    status, body = _post(_resubmitted(_entry(_population(slots=[slot]))))
    assert status == 200, body


@pytest.mark.parametrize(
    ("source", "datasets"),
    [(_CRS, [_CENSUS]), (_CENSUS, [_CENSUS])],
    ids=["source-outside-family", "two-families-hold-source"],
)
def test_a_resubmit_pinning_a_source_is_refused_at_its_pin(source, datasets):
    with _unplaced(_PEOPLE, datasets=datasets):
        status, body = _post(_resubmitted(_people("Female", **_pinned(source))))
    assert (status, body["code"]) == (422, "facet_not_available")
    assert body["pointer"] == "/input/entries/0/identity/facets/provenance"
    assert source in body["detail"]
    assert FamilyUnplaced.detail not in body["detail"]


def test_a_resubmit_pinning_no_source_is_asked_for_one():
    with _unplaced(_PEOPLE, datasets=[_CENSUS]):
        status, body = _post(_resubmitted(_people("Female")))
    assert (status, body["code"]) == (422, "facet_not_available")
    assert body["detail"] == FamilyUnplaced.detail


def test_a_question_answers_no_data():
    with _unplaced(_PEOPLE):
        status, body = _post({"input": {"kind": "raw_text", "query": "total population India"}})
    assert status == 200
    (part,) = body["parts"]
    assert (part["status"], part["no_data"]["reason"]) == ("no_data", "facet_not_available")


def test_a_merge_leaves_its_parts_apart():
    entries = _resubmitted(_people("Female"), _people("Male"))
    with _families(
        ("census", _PEOPLE, [_CENSUS], ["gender"]), ("wdi", _PEOPLE, [_OTHER], ["gender"])
    ):
        status, body = _post(entries)
    assert status == 200
    assert [part["status"] for part in body["parts"]] == ["definite", "definite"]
    assert len({part["spec"]["spec_id"] for part in body["parts"]}) == 2


def test_a_merge_its_family_publishes_no_source_of_leaves_its_parts_apart():
    """Both counts name no source, so a read of the merged identity's family serves neither."""
    served = {
        f"{sv}|country/IND": [_counted(None, 2000, 2009)]
        for sv in (resubmit.FEMALE_SV, resubmit.MALE_SV)
    }
    with _families(("census", _PEOPLE, [_CENSUS], ["gender"])):
        status, body = _post(_resubmitted(_people("Female"), _people("Male")), served=served)
    assert status == 200, body
    assert [part["status"] for part in body["parts"]] == ["definite", "definite"]
    assert len({part["spec"]["spec_id"] for part in body["parts"]}) == 2
