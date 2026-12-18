"""A scope option taken from an answer: route 4 describes a dataset, its provider
alternative's edit posts to route 5, which compiles the option with no model call, and route 4
describes the new dataset with that option active and `settled_by: held`.

The dataset is `test_provider`'s health aid from the United States to Kenya, counted on
bilateral flows, whose provider axis offers the inclusive scope, a rule-compiled option that
no `set` or `clear` states. The base is stored at identity version 2 as minted, and at
identity version 1 as its spec1 original, which route 5 edits to the same dataset.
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
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.admission import Admitted
from dfo_apis.v2.limits.ledger import Window
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from search.engine.app import search_documents
from search.engine.deps import SearchDepsCell, search_deps
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.scope.test_described_scope import _stored
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.v2.answer.test_route import _SKILLS, Definitions, Ledger, _services, call
from tests.apis.v2.options_support import FailingLLM, StoredDatasets
from tests.apis.v2.support import fake_graph_checks
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_MESSAGE = "health aid from the United States to Kenya, 2015 to 2020"
_EDIT = jsonschema.Draft202012Validator(
    {"$ref": "#/components/schemas/Edit", "components": contract.document()["components"]}
)


class _Admitted:
    """An admission that admits every request, with a full per-minute window."""

    async def admit(self, request: object, kind: object) -> Admitted:
        return Admitted(
            caller=V2Caller(tier=Tier.ANONYMOUS, key="unresolved"),
            window=Window(limit=20, used=1, reset_seconds=3),
        )


def _app(store: StoredDatasets, graph: FakeGraph, llm: FailingLLM) -> Any:
    """Routes 4 and 5 over `store`, with no model to call."""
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
    runtime = SimpleNamespace(store=store, admission=_Admitted(), request_scope=nullcontext)
    return build_v2_app(
        [RouteGroup.SEARCH, RouteGroup.DATASETS],
        datasets=runtime,  # type: ignore[arg-type]
        search_deps=cell,
        search_answers=_services(Definitions(), Ledger()),
        edit_checks=fake_graph_checks(),
    )


def _described(app: Any, dataset_id: str) -> dict[str, Any]:
    """Route 4's one part for `{"base": dataset_id}`."""
    reply = asyncio.run(call(app, {"base": dataset_id}))
    assert reply.status == 200, reply.body
    (part,) = reply.json()["parts"]
    assert part["status"] == "definite", part
    return part


def _provider_alternatives(part: dict[str, Any]) -> list[dict[str, Any]]:
    return [a for a in part["alternatives"] if a["relation"] == "scope" and a["axis"] == "provider"]


@pytest.fixture
def first(monkeypatch: pytest.MonkeyPatch) -> Spec:
    provider._cover(monkeypatch, provider._ALL_YEARS)
    # Route 4 checks the edit over the coverage route 5 compiles it with.
    for module in (definitions_module, answer_edits):
        monkeypatch.setattr(
            module, "get_coverage_service", lambda: search_core.get_coverage_service()
        )
    spec = provider._ask(_MESSAGE, time="2015-2020")
    assert provider._provider(spec).active == "provider:bilateral"
    return spec


def test_an_answers_provider_option_edits_on_route_5_and_describes_held(first: Spec):
    stored = _stored(first)
    store = StoredDatasets({stored.spec_id: stored})
    graph = basis._graph("health aid", provider._CRS_MEMBERS)
    llm = FailingLLM()
    app = _app(store, graph, llm)

    alternatives = _provider_alternatives(_described(app, stored.spec_id))
    (active,) = [a for a in alternatives if a.get("active")]
    assert (active["id"], active["settled_by"]) == ("provider:bilateral", "held")
    (inclusive,) = [a for a in alternatives if a["id"] == "provider:inclusive"]
    assert inclusive["available"] is True
    edit = inclusive["edit"]
    assert edit == {"base": stored.spec_id, "options": ["provider:inclusive"]}
    assert list(_EDIT.iter_errors(edit)) == []

    reply = TestClient(app).post("/v2/datasets", json=edit)
    assert reply.status_code == 201, reply.text
    body = reply.json()
    edited = body["id"]
    assert edited != stored.spec_id
    assert body["definition"]["identity_version"] == 2
    assert edited in store.stored and edited in store.datasets

    again = _provider_alternatives(_described(app, edited))
    (switched,) = [a for a in again if a.get("active")]
    assert (switched["id"], switched["settled_by"]) == ("provider:inclusive", "held")
    assert llm.calls == []

    # The same edit names the same dataset, and an option the axis does not offer refuses.
    assert TestClient(app).post("/v2/datasets", json=edit).json()["id"] == edited
    unknown = TestClient(app).post(
        "/v2/datasets", json={"base": stored.spec_id, "options": ["provider:nobody"]}
    )
    assert unknown.status_code == 422, unknown.text
    problem = unknown.json()
    assert (problem["code"], problem["pointer"]) == ("requested_option_unavailable", "/options/0")
