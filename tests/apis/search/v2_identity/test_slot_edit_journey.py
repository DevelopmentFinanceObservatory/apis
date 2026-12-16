"""A constraint slot picked from route 7 and stored on route 5: route 4 describes a stored
dataset, route 7 lists its `crsPurpose` codes with rows, parents and the edit that binds each,
route 5 stores the edit posted as route 7 wrote it, and routes 6, 4 and 7 read the new dataset.

The dataset is `test_provider`'s health aid from the United States to Kenya on the CRS,
stored at identity version 2 as minted, with `crsPurpose` bound to the set of health
(`CRSPurposeCode120`) and population policy (`CRSPurposeCode130`), whose parent is social
infrastructure (`CRSPurposeCode100`). Its coverage holds CRS rows and imputed multilateral
rows, two facets of two provenances, of which the CRS dataset reads only the CRS facet.

An exact slot binding (`{"exact": code}`) stores on route 5 and reads on route 6, and no
Search door reads it, so route 4 answers it `description_unavailable`. Not covered offline:
route 8, whose build reads the live dataset store
(`tests/apis/v2/test_versions_live.py` builds a stored definition), and a multi-part answer,
since a first route 4 answer of several parts needs the extraction model and this app has
none to call.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest
from fastapi.testclient import TestClient

import dfo_apis.v2.answer.edits as answer_edits
import dfo_apis.v2.definitions as definitions_module
import search.engine.core as search_core
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.v2 import contract
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.app import search_documents
from search.engine.deps import SearchDepsCell, search_deps
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.scope.test_described_scope import _stored
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.v2_identity.test_scope_option_journey import (
    _Admitted,
    _described,
)
from tests.apis.v2.answer.test_route import _SKILLS, Definitions, Ledger, _services, call
from tests.apis.v2.options_support import FailingLLM, StoredDatasets
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_PURPOSE = "crsPurpose"
_HEALTH = "CRSPurposeCode120"
_POPULATION = "CRSPurposeCode130"
_SOCIAL = "CRSPurposeCode100"
_GENERAL_HEALTH = "CRSPurposeCode121"
_CRS = "provenance/OECDCreditorReportingSystem"
_OPTION_PAGE = jsonschema.Draft202012Validator(
    {"$ref": "#/components/schemas/OptionPage", "components": contract.document()["components"]}
)
_DATASET = jsonschema.Draft202012Validator(
    {"$ref": "#/components/schemas/Dataset", "components": contract.document()["components"]}
)


@pytest.fixture
def first(monkeypatch: pytest.MonkeyPatch) -> Spec:
    """The health aid answer, over coverage the edit arms of route 5 read too."""
    provider._cover(monkeypatch, provider._ALL_YEARS)
    for module in (definitions_module, answer_edits):
        monkeypatch.setattr(
            module, "get_coverage_service", lambda: search_core.get_coverage_service()
        )
    return provider._ask("health aid from the United States to Kenya", time="2015-2020")


def _app(store: StoredDatasets, graph: FakeGraph, llm: FailingLLM) -> Any:
    """Routes 4 to 7 over `store`, with no model to call, and route 5's checks reading the
    bound release's code index and `graph`."""
    cell = SearchDepsCell()
    cell.set(
        search_deps(
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            documents=search_documents(),
            materialise_graph=member_walk_reader(graph),
            skills_index=SimpleNamespace(index=_SKILLS),  # type: ignore[arg-type]
        ),
        request_scope=nullcontext,
    )
    runtime = SimpleNamespace(
        store=store,
        admission=_Admitted(),
        request_scope=nullcontext,
        definition_deps=lambda: SimpleNamespace(
            code_index=get_index(), graph=member_walk_reader(graph)
        ),
    )
    return build_v2_app(
        [RouteGroup.SEARCH, RouteGroup.DATASETS],
        datasets=runtime,  # type: ignore[arg-type]
        search_deps=cell,
        search_answers=_services(Definitions(), Ledger()),
    )


def _items(client: TestClient, dataset_id: str, role: str) -> list[dict[str, Any]]:
    """Route 7's items of `role` on `dataset_id`, checked against the contract."""
    response = client.get(f"/v2/datasets/{dataset_id}/options", params={"role": role})
    assert response.status_code == 200, response.text
    page = response.json()
    assert list(_OPTION_PAGE.iter_errors(page)) == []
    return page["items"]


def _posted(client: TestClient, edit: dict[str, Any], status: int) -> dict[str, Any]:
    """Route 5's dataset for `edit`, posted as written, at `status`."""
    response = client.post("/v2/datasets", json=edit)
    assert response.status_code == status, response.text
    return response.json()


def _read(client: TestClient, dataset_id: str) -> dict[str, Any]:
    """Route 6's dataset `dataset_id`, checked against the contract."""
    response = client.get(f"/v2/datasets/{dataset_id}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert list(_DATASET.iter_errors(body)) == []
    return body


def test_a_slot_item_edit_stores_on_route_5_and_reads_on_routes_6_4_and_7(first: Spec):
    stored = _stored(first)
    store = StoredDatasets({stored.spec_id: stored})
    llm = FailingLLM()
    app = _app(store, basis._graph("health aid", provider._CRS_MEMBERS), llm)
    client = TestClient(app)
    base_slots = stored.identity["shape"]["slots"]
    assert base_slots[_PURPOSE] == {"set": [_HEALTH, _POPULATION]}

    _described(app, stored.spec_id)
    purposes = {item["id"]: item for item in _items(client, stored.spec_id, _PURPOSE)}
    assert [
        (i, item["rows"], item["rows_exact"], item.get("parent")) for i, item in purposes.items()
    ] == [
        (_SOCIAL, 12, True, None),
        (_HEALTH, 6, True, _SOCIAL),
        (_POPULATION, 6, True, _SOCIAL),
    ]

    # The health item's edit, posted as route 7 wrote it, binds the slot to health and its
    # descendants, keeping the measure and every other slot.
    health_edit = purposes[_HEALTH]["edit"]
    assert health_edit == {"base": stored.spec_id, "set": {"slots": {_PURPOSE: _HEALTH}}}
    health = _posted(client, health_edit, 201)
    assert health["id"] not in (stored.spec_id,)
    assert health["definition"]["shape"]["slots"] == base_slots | {_PURPOSE: _HEALTH}
    assert _read(client, health["id"])["definition"] == health["definition"]
    # The same edit names the same dataset.
    assert _posted(client, health_edit, 200)["id"] == health["id"]

    # The exact form of the same code is another dataset, health alone with no descendant,
    # which route 6 serves. No Search door reads an exact slot binding, so route 4 answers it
    # description_unavailable and route 7 lists no item with that form.
    exact = {"base": stored.spec_id, "set": {"slots": {_PURPOSE: {"exact": _HEALTH}}}}
    health_exact = _posted(client, exact, 201)
    assert health_exact["id"] not in (stored.spec_id, health["id"])
    assert _read(client, health_exact["id"])["definition"]["shape"]["slots"][_PURPOSE] == {
        "exact": _HEALTH
    }
    reply = asyncio.run(call(app, {"base": health_exact["id"]}))
    (unread,) = reply.json()["parts"]
    assert unread["refusal"]["code"] == "description_unavailable"
    assert all(
        isinstance(item["edit"]["set"]["slots"][_PURPOSE], str) for item in purposes.values()
    )

    # Route 4 describes the inexact dataset, and route 7 lists its codes, each with its own
    # edit of that dataset.
    _described(app, health["id"])
    # Route 7 on the health dataset offers health's child, general health, with its rows
    # and parent, and its edit of the health dataset stores and describes too.
    again = {item["id"]: item for item in _items(client, health["id"], _PURPOSE)}
    child = again[_GENERAL_HEALTH]
    assert (child["rows"], child["rows_exact"], child["parent"]) == (6, True, _HEALTH)
    assert child["edit"] == {"base": health["id"], "set": {"slots": {_PURPOSE: _GENERAL_HEALTH}}}
    general = _posted(client, child["edit"], 201)
    assert general["definition"]["shape"]["slots"] == base_slots | {_PURPOSE: _GENERAL_HEALTH}
    _described(app, general["id"])

    # Of the two facets the coverage holds, the CRS dataset lists the CRS provenance alone.
    assert [item["id"] for item in _items(client, health["id"], "source")] == [_CRS]

    # A role item's edit posts too: the bound provider is the only one with data, and its
    # edit is the dataset itself.
    (usa,) = _items(client, health["id"], "provider")
    assert usa["id"] == provider._USA
    assert _posted(client, usa["edit"], 200)["id"] == health["id"]
    assert llm.calls == []


def test_a_slot_code_route_7_does_not_list_refuses_by_code(first: Spec):
    stored = _stored(first)
    store = StoredDatasets({stored.spec_id: stored})
    client = TestClient(
        _app(store, basis._graph("health aid", provider._CRS_MEMBERS), FailingLLM())
    )
    refused = client.post(
        "/v2/datasets",
        json={"base": stored.spec_id, "set": {"slots": {_PURPOSE: "CRSCooperationModalityA01"}}},
    )
    assert refused.status_code == 422, refused.text
    problem = refused.json()
    assert (problem["code"], problem["pointer"]) == (
        "requested_option_unavailable",
        f"/set/slots/{_PURPOSE}",
    )
