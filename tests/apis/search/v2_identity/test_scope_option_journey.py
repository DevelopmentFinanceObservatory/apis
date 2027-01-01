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
from dfo_apis import contract
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.scope.axes.region import policy_members
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.admission import Admitted
from dfo_apis.v2.limits.ledger import Window
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.app import search_documents
from search.engine.deps import SearchDepsCell, search_deps
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.scope.test_described_scope import _stored
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.search.test_served_slot_options import (
    _DEU,
    _PROJECT_EDUCATION,
    _ROLE_NAMES,
    _index_member_nodes,
)
from tests.apis.search.test_v2_dataset_options import _aid_identity
from tests.apis.v2.answer.test_route import _SKILLS, Definitions, Ledger, _services, call
from tests.apis.v2.options_support import (
    FailingLLM,
    StoredDatasets,
    stored_definition,
)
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
    return [
        a for a in part["alternatives"] if a["relation"] == "scope" and a["axis"] == "flow_scope"
    ]


@pytest.fixture
def first(monkeypatch: pytest.MonkeyPatch) -> Spec:
    provider._cover(monkeypatch, provider._ALL_YEARS)
    # Route 4 checks the edit over the coverage route 5 compiles it with.
    for module in (definitions_module, answer_edits):
        monkeypatch.setattr(
            module, "get_coverage_service", lambda: search_core.get_coverage_service()
        )
    spec = provider._ask(_MESSAGE, identity_version=2, time="2015-2020")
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
    assert (active["id"], active["settled_by"]) == ("flow_scope:bilateral", "held")
    (inclusive,) = [a for a in alternatives if a["id"] == "flow_scope:inclusive"]
    assert inclusive["available"] is True
    edit = inclusive["edit"]
    assert edit == {"base": stored.spec_id, "options": ["flow_scope:inclusive"]}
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
    assert (switched["id"], switched["settled_by"]) == ("flow_scope:inclusive", "held")
    assert llm.calls == []

    # The same edit names the same dataset, and an option the axis does not offer refuses.
    assert TestClient(app).post("/v2/datasets", json=edit).json()["id"] == edited
    unknown = TestClient(app).post(
        "/v2/datasets", json={"base": stored.spec_id, "options": ["flow_scope:nobody"]}
    )
    assert unknown.status_code == 422, unknown.text
    problem = unknown.json()
    assert (problem["code"], problem["pointer"]) == ("requested_option_unavailable", "/options/0")


@pytest.fixture
def headline(monkeypatch: pytest.MonkeyPatch) -> Spec:
    """The United States' OECD headline ODA of 2000 to 2025."""
    basis._cover(monkeypatch, basis._DAC1_MEMBERS)
    for module in (definitions_module, answer_edits):
        monkeypatch.setattr(
            module, "get_coverage_service", lambda: search_core.get_coverage_service()
        )
    spec = basis._ask("aid", time="2000-2025", recipient=False, identity_version=2)
    assert basis._basis_choice(spec)[0] == "measure_basis:oecd_headline"
    return spec


@pytest.mark.parametrize(
    ("years", "held"),
    [
        pytest.param((2021, 2025), "measure_basis:grant_equivalent", id="from-2018"),
        pytest.param((2010, 2015), "measure_basis:net", id="before-2018"),
    ],
)
def test_the_headline_cut_to_one_side_of_2018_describes_and_edits(
    headline: Spec, years: tuple[int, int], held: str
):
    """A window edit on route 5 cuts the headline to years it counts on one basis. Route 4
    describes that dataset, whole and streamed, holding that basis once and no headline option,
    and route 5 stores every edit it offers. Its window set back gives the first dataset."""
    stored = _stored(headline)
    app = _app(
        StoredDatasets({stored.spec_id: stored}),
        basis._graph("aid", basis._ALL_MEMBERS),
        FailingLLM(),
    )
    client = TestClient(app)

    def cut(base: str, window: tuple[int, int]) -> str:
        edit = {"window": {"kind": "range", "from": window[0], "to": window[1]}}
        reply = client.post("/v2/datasets", json={"base": base, "set": edit})
        assert reply.status_code in (200, 201), reply.text
        return reply.json()["id"]

    edited = cut(stored.spec_id, years)

    options = [
        a for a in _described(app, edited)["alternatives"] if a.get("axis") == "measure_basis"
    ]
    assert [(a["id"], a["settled_by"]) for a in options if a["active"]] == [(held, "held")]
    assert "measure_basis:oecd_headline" not in {a["id"] for a in options}
    offered = [a["edit"] for a in options if "edit" in a]
    assert offered
    for edit in offered:
        reply = client.post("/v2/datasets", json=edit)
        assert reply.status_code in (200, 201), reply.text
    kept = client.post("/v2/datasets", json={"base": edited, "options": [held]})
    assert kept.json()["id"] == edited
    streamed = asyncio.run(call(app, {"base": edited}, sse=True))
    assert streamed.status == 200 and "internal_error" not in str(streamed.body)
    assert cut(edited, (2000, 2025)) == stored.spec_id


def test_a_regions_members_switch_to_its_residuals_and_back_twice_by_base(
    monkeypatch: pytest.MonkeyPatch,
):
    """A stored definition lists a region's members and names no region. Read by `base`, it
    offers the other reading, and so does each dataset that reading's edit names."""
    members = sorted(policy_members("africa"))
    base = stored_definition(_aid_identity({"origin": [_DEU], "destination": members}))
    rows = [(_PROJECT_EDUCATION, "crs", _DEU, member, [2020]) for member in members]
    patch_coverage(monkeypatch, rows, role_names={_PROJECT_EDUCATION: _ROLE_NAMES})
    for module in (definitions_module, answer_edits):
        monkeypatch.setattr(
            module, "get_coverage_service", lambda: search_core.get_coverage_service()
        )
    places = [*members, _DEU, *get_index().parties["DACAfrica"].residuals]
    nodes = {d: {"label": d, "type": "Country"} for d in places}
    graph = FakeGraph(nodes=dict(_index_member_nodes()) | nodes, obs={})
    app = _app(StoredDatasets({base.spec_id: base}), graph, FailingLLM())

    def switched(dataset_id: str, option_id: str) -> str:
        """The dataset the edit of `option_id`, read by `base`, names."""
        alternatives = _described(app, dataset_id)["alternatives"]
        (option,) = [a for a in alternatives if a.get("id") == option_id]
        reply = TestClient(app).post("/v2/datasets", json=option["edit"])
        assert reply.status_code in (200, 201), reply.text
        return reply.json()["id"]

    said = _described(app, base.spec_id)["sentence"]
    assert f"the {len(members)} countries and territories in Africa" in said, said
    wider = switched(base.spec_id, "region:members_and_residuals")
    narrower = switched(wider, "region:members_only")

    assert wider != narrower
    assert switched(narrower, "region:members_and_residuals") == wider
    assert switched(wider, "region:members_only") == narrower
