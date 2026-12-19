"""An answer no one dataset family holds (`FamilyUnplaced`), placed by the identity rules
themselves: a question's part answers no_data, an unplaced alternate is left out of its part,
a merge of two parts leaves them apart, and a resubmit refuses with a 422. A posted definition
the rules refuse is a 400 whose reply and log hold none of the caller's text."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from dfo_spec_kit.identity import IdentityError
from fastapi.testclient import TestClient

from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.v2 import FamilyUnplaced, Taxonomy
from search.engine.region import candidate_collapse, candidate_grounding
from search.engine.region.result import RegionResult
from tests.apis.search import test_candidate_provenance as two_candidates
from tests.apis.search import test_dataset_resubmit as resubmit
from tests.apis.search.support._binders import ReplyBinder
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.support._search_app import search_app
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.fixtures import FakeLLM, PinnedDatetime, fixture_provenance_names, make_resolver

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_listed_catalogue",
)

_PEOPLE = "Person|count|measuredValue||"
_CRS = "provenance/OECDCreditorReportingSystem"
_CENSUS = "dc/base/IndiaCensus"
_OTHER = "dc/base/WorldDevelopmentIndicators"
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
def _listed_catalogue(bind_catalogue, serve_catalogue) -> None:
    catalogue = listing(fixture_provenance_names(_CENSUS, _OTHER))
    bind_catalogue(catalogue)
    serve_catalogue(catalogue)


@contextmanager
def _families(*families: tuple[str, str, Sequence[str], Sequence[str]]) -> Iterator[None]:
    """Rules with `families` alone, each an id, five-tuple, datasets and properties. A read of
    any other five-tuple states no family."""
    taxonomy = Taxonomy.model_validate(
        {
            "families": [
                {"id": name, "five_tuple": key, "datasets": datasets, "properties": properties}
                for name, key, datasets, properties in families
            ]
        }
    )
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    with patch.object(runtime, "runtime_rules", return_value=rules):
        yield


def _unplaced(*five_tuples: str, datasets: Sequence[str] = ()) -> AbstractContextManager[None]:
    """Rules under which a read of each of `five_tuples` falls in two families alike."""
    return _families(
        *((f"{n}@{key}", key, datasets, _PROPERTIES) for key in five_tuples for n in "ab")
    )


def _two_candidates() -> RegionResult:
    """The part of a question that elects `_ELECTED` and offers `_ALTERNATE` beside it."""
    return two_candidates.run(
        two_candidates.QUERY,
        two_candidates.ElectShape0AlsoPlausibleShape1LLM(),
        binder=ReplyBinder(),
    )


def _post(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    graph = resubmit.gender_fold_graph()
    # The male count is another publisher's.
    graph._obs[f"{resubmit.MALE_SV}|country/IND"] = [
        {**row, "provenanceId": _OTHER} for row in graph._obs[f"{resubmit.MALE_SV}|country/IND"]
    ]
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
        reply = client.post("/api/search/resolve", json=body)
    return reply.status_code, reply.json()


def _population(**members: Any) -> dict[str, Any]:
    return {
        "identity_version": 2,
        "shape": {
            "kind": "statvar_schema",
            "population_type": "Person",
            "measured_property": "count",
            "stat_type": "measuredValue",
        },
        "slots": [],
        "entities": {"observationAbout": ["country/IND"]},
        "requested_window": {"kind": "all"},
        **members,
    }


def _entry(identity: dict[str, Any], **members: Any) -> dict[str, Any]:
    return {"entry_kind": "identity", "variable_text": "people", "identity": identity, **members}


def _resubmitted(*entries: dict[str, Any]) -> dict[str, Any]:
    return {"input": {"kind": "dataset_resubmit", "entries": list(entries)}}


def _people(gender: str, **members: Any) -> dict[str, Any]:
    """An entry posting the spec1 identity of India's `gender` population."""
    slot = {"property": "gender", "binding": {"state": "value", "ref": gender}}
    return _entry(_population(identity_version="spec1", slots=[slot], **members))


def _pinned(source: str) -> dict[str, Any]:
    return {"facets": {"provenance": {"state": "value", "ref": source}}}


_FAMILY = f"@{_PEOPLE}"
_SOUND = _population(family=_FAMILY)
_OUTSIDE = _population(
    family=_FAMILY, slots=[{"property": _TYPED, "binding": {"state": "value", "ref": _TYPED}}]
)
_OUTSIDE_UNBOUND = _population(
    family=_FAMILY, slots=[{"property": _TYPED, "binding": {"state": "unbound"}}]
)
_ORIGIN = {
    "entity_groups": {},
    "asked": {"measure": [], "window": "all"},
}


@pytest.mark.parametrize(
    ("entries", "pointer"),
    [
        ([_entry(_OUTSIDE)], "/input/entries/0/identity"),
        ([_entry(_OUTSIDE_UNBOUND)], "/input/entries/0/identity"),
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
    ids=["entry", "unbound-slot", "second-entry", "candidate", "origin"],
)
def test_a_posted_slot_outside_its_family_refuses_without_the_callers_text(
    entries, pointer, caplog
):
    with caplog.at_level(logging.DEBUG):
        status, body = _post(_resubmitted(*entries))
    assert (status, body["code"], body["pointer"]) == (400, "request_invalid", pointer)
    assert _TYPED not in str(body)
    assert _TYPED not in caplog.text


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


def test_an_unplaced_alternate_leaves_the_elected_reading_standing():
    ground = candidate_collapse.ground_candidates
    kept = []
    with (
        _unplaced(_ALTERNATE),
        patch.object(
            candidate_collapse,
            "ground_candidates",
            side_effect=lambda *args: kept.append(ground(*args)) or kept[-1],
        ),
    ):
        part = _two_candidates()
    assert [grounded.left_out for grounded in kept] == [True]
    assert part.status == "definite"
    assert part.spec.definition.identity.shape.population_type == "FinancialFlow"


@pytest.mark.parametrize("unplaced", [(_ELECTED,), (_ELECTED, _ALTERNATE)], ids=["alone", "both"])
def test_an_unplaced_elected_reading_refuses_the_part(unplaced):
    """The alternate does not answer in its place."""
    with _unplaced(*unplaced):
        part = _two_candidates()
    assert (part.status, part.no_data_reason) == ("no_data", "facet_not_available")
    assert part.specs == ()


def test_readings_left_out_beside_an_elected_one_without_data_answer_no_data():
    with (
        _unplaced(_ELECTED, _ALTERNATE),
        patch.object(candidate_grounding, "_is_elected", return_value=False),
    ):
        part = _two_candidates()
    assert (part.status, part.no_data_reason) == ("no_data", "facet_not_available")


def test_an_engine_slot_outside_its_family_stays_a_fault():
    """The family lacks the properties the engine read on the graph, a fault in the rules, so
    the part does not answer no_data."""
    with (
        _families(("flows", _ELECTED, [], [])),
        pytest.raises(IdentityError, match="outside family") as raised,
    ):
        _two_candidates()
    assert not isinstance(raised.value, FamilyUnplaced)
