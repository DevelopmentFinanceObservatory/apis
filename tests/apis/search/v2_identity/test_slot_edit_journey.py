"""A constraint slot picked from route 7 and stored on route 5: route 4 describes a stored
dataset, route 7 lists its `crsPurpose` codes with rows, parents and the edit that binds each,
route 5 stores the edit posted as route 7 wrote it, and routes 6, 4 and 7 read the new dataset.

The dataset is `test_provider`'s health aid from the United States to Kenya on the CRS,
stored at identity version 2 as minted, with `crsPurpose` bound to the set of health
(`CRSPurposeCode120`) and population policy (`CRSPurposeCode130`), whose parent is social
infrastructure (`CRSPurposeCode100`). Its coverage holds CRS rows and imputed multilateral
rows, two facets of two provenances, of which the CRS dataset reads only the CRS facet.

Route 5 refuses an exact slot binding (`{"exact": code}`), which no Search door reads. Not
covered offline: route 8, whose build reads the live dataset store
(`tests/apis/v2/test_versions_live.py` builds a stored definition), and a multi-part answer,
since a first route 4 answer of several parts needs the extraction model and this app has
none to call.
"""

from __future__ import annotations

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
from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.models.request import ResubmitIdentityPayload
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.v2.answer.described import PARTS
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.scope_names import public_option
from dfo_data_tools.indexes.binding.release import bound_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from search.engine.app import search_documents
from search.engine.deps import SearchDepsCell, search_deps
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.withheld_options import Picks
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.scope.test_described_scope import _stored
from tests.apis.search.support._base_identity import destination_entity, make_base
from tests.apis.search.support._builders import value_slot
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader, walk_options
from tests.apis.search.support._picks import stated_picks
from tests.apis.search.test_promote_shape_sample import member_node
from tests.apis.search.v2_identity.test_scope_option_journey import (
    _Admitted,
    _described,
)
from tests.apis.v2.answer.test_route import _SKILLS, Definitions, Ledger, _services
from tests.apis.v2.options_support import FailingLLM, StoredDatasets, changes, edit_of
from tests.apis.v2.support import fake_graph_checks
from tests.data_tools.release.support import origin_release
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
    return provider._ask(
        "health aid from the United States to Kenya", identity_version=2, time="2015-2020"
    )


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
        edit_checks=fake_graph_checks(member_walk_reader(graph)),
    )


def _items(client: TestClient, dataset_id: str, role: str) -> list[dict[str, Any]]:
    """Route 7's items of `role` on `dataset_id`, checked against the contract."""
    response = client.get(f"/v2/datasets/{dataset_id}/options", params={"axis": role})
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

    # The definition binds the purpose to two codes and the two variables state one each, so
    # the answer lists the axis as bound.
    (purpose,) = [a for a in _described(app, stored.spec_id)["open_axes"] if a.get("bound")]
    assert (purpose["axis"], purpose["distinct"], purpose["summable"]) == (_PURPOSE, 2, True)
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
    health_edit = edit_of(purposes[_HEALTH])
    assert health_edit == {"base": stored.spec_id, "set": {"slots": {_PURPOSE: _HEALTH}}}
    health = _posted(client, health_edit, 201)
    assert health["id"] not in (stored.spec_id,)
    assert health["definition"]["shape"]["slots"] == base_slots | {_PURPOSE: _HEALTH}
    assert _read(client, health["id"])["definition"] == health["definition"]
    # The same edit names the same dataset.
    assert _posted(client, health_edit, 200)["id"] == health["id"]

    # Route 5 refuses the exact form of a code, which no Search door reads, and stores
    # nothing for it.
    exact = {"base": stored.spec_id, "set": {"slots": {_PURPOSE: {"exact": _HEALTH}}}}
    held = set(store.stored)
    refused = client.post("/v2/datasets", json=exact)
    assert refused.status_code == 400, refused.text
    assert (refused.json()["code"], refused.json()["pointer"]) == ("request_invalid", "/set/slots")
    assert set(store.stored) == held
    assert all(
        isinstance(edit_of(item)["set"]["slots"][_PURPOSE], str) for item in purposes.values()
    )

    # Route 4 describes the inexact dataset, and route 7 lists its codes, each with its own
    # edit of that dataset.
    described = _described(app, health["id"])
    # One variable states a purpose under health, so the bound axis does not vary.
    assert not any(axis.get("bound") for axis in described.get("open_axes", []))
    # Route 7 on the health dataset offers health's child, general health, with its rows
    # and parent, and its edit of the health dataset stores and describes too.
    again = {item["id"]: item for item in _items(client, health["id"], _PURPOSE)}
    child = again[_GENERAL_HEALTH]
    assert (child["rows"], child["rows_exact"], child["parent"]) == (6, True, _HEALTH)
    assert edit_of(child) == {"base": health["id"], "set": {"slots": {_PURPOSE: _GENERAL_HEALTH}}}
    general = _posted(client, edit_of(child), 201)
    assert general["definition"]["shape"]["slots"] == base_slots | {_PURPOSE: _GENERAL_HEALTH}
    _described(app, general["id"])

    # Of the two facets the coverage holds, the CRS dataset lists the CRS provenance alone.
    assert [item["id"] for item in _items(client, health["id"], "source")] == [_CRS]

    # A role item's edit posts too: the bound provider is the only one with data, and its
    # edit is the dataset itself.
    (usa,) = _items(client, health["id"], "provider")
    assert usa["id"] == provider._USA
    assert _posted(client, edit_of(usa), 200)["id"] == health["id"]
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


@pytest.fixture
def two_donors(monkeypatch: pytest.MonkeyPatch) -> Spec:
    """The health aid answer over coverage that holds CRS rows to Kenya from the United
    States and from the United Kingdom, read by the edit arms of route 5 too."""
    rows, extra = provider._coverage_rows(provider._ALL_YEARS)
    patch_coverage(monkeypatch, [*rows, *provider._rows_for((provider._GBR,), imputed=())], **extra)
    for module in (definitions_module, answer_edits):
        monkeypatch.setattr(
            module, "get_coverage_service", lambda: search_core.get_coverage_service()
        )
    return provider._ask(
        "health aid from the United States to Kenya", identity_version=2, time="2015-2020"
    )


def _page(client: TestClient, dataset_id: str, role: str) -> dict[str, Any]:
    """Route 7's page of `role` on `dataset_id`, checked against the contract."""
    response = client.get(f"/v2/datasets/{dataset_id}/options", params={"axis": role})
    assert response.status_code == 200, response.text
    page = response.json()
    assert list(_OPTION_PAGE.iter_errors(page)) == []
    return page


def test_entity_items_add_remove_and_clear_post_on_route_5(two_donors: Spec):
    stored = _stored(two_donors)
    store = StoredDatasets({stored.spec_id: stored})
    # The registry row of the stored base, which route 5 promotes again when an edit names it.
    store.registered[stored.spec_id] = {
        "identity_version": stored.identity_version,
        "identity_bytes": stored.identity_bytes,
        "identity_digest": stored.identity_digest,
    }
    graph = FakeGraph(
        nodes={
            provider._USA: {"label": "United States", "type": "Country"},
            provider._GBR: {"label": "United Kingdom", "type": "Country"},
            provider._KEN: {"label": "Kenya", "type": "Country"},
            **{dcid: basis._member_node(dcid) for dcid in provider._CRS_MEMBERS},
        },
        detect={"health aid": {"svs": list(provider._CRS_MEMBERS), "cosine_scores": [0.9] * 2}},
        resolve={"United States": provider._USA, "Kenya": provider._KEN},
    )
    client = TestClient(_app(store, graph, FailingLLM()))
    usa, gbr = provider._USA, provider._GBR

    # On the dataset bound to the United States, the United Kingdom's item adds it, and the
    # United States' item, the role's one member, offers no remove, which would leave the
    # role empty.
    page = _page(client, stored.spec_id, "provider")
    items = {item["id"]: item for item in page["items"]}
    assert set(items) == {usa, gbr}
    assert {i: changes(item) for i, item in items.items()} == {usa: ["set"], gbr: ["set", "add"]}
    assert edit_of(items[gbr], "add") == {
        "base": stored.spec_id,
        "set": {"roles": {"provider": [gbr, usa]}},
    }

    both = _posted(client, edit_of(items[gbr], "add"), 201)
    assert both["definition"]["roles"]["provider"] == [gbr, usa]

    # On the two-member dataset both items are bound, each with the remove that keeps the
    # other.
    again = {item["id"]: item for item in _page(client, both["id"], "provider")["items"]}
    assert {i: changes(item) for i, item in again.items()} == {
        usa: ["set", "remove"],
        gbr: ["set", "remove"],
    }
    assert [e["label"] for e in again[gbr]["edits"]] == [
        again[gbr]["label"],
        f"Remove {again[gbr]['label']}",
    ]
    alone = _posted(client, edit_of(again[gbr], "remove"), 200)
    assert alone["id"] == stored.spec_id
    assert alone["definition"]["roles"]["provider"] == [usa]

    # The page's clear leaves the provider unstated.
    clear = _page(client, both["id"], "provider")["clear"]
    assert clear == {"base": both["id"], "clear": ["roles.provider"]}
    unstated = _posted(client, clear, 201)
    assert "provider" not in unstated["definition"].get("roles", {})
    assert "provider" not in unstated["definition"].get("open_roles", [])


_IDS = "provenance/WorldBankInternationalDebtStatistics"
_FLOW_TYPE = "financialFlowType"
_GUARANTEED = {"guaranteeStatus": "PublicOrPubliclyGuaranteed"}
_SERVICE = "debt_service"
_INTEREST = "debt_interest"
# Debt service and interest have rows to Kenya. Disbursements have none, and grants have a
# flow type no variable includes beside a guarantee status.
_DEBT_FAMILY = {
    _SERVICE: {_FLOW_TYPE: "ServicingPayment", **_GUARANTEED},
    _INTEREST: {_FLOW_TYPE: "InterestPayment", **_GUARANTEED},
    "debt_disbursement": {_FLOW_TYPE: "Disbursement", **_GUARANTEED},
    "grants": {_FLOW_TYPE: "Grant"},
}


def _debt_row(dcid: str) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="FinancialFlow",
        measured_property="amount",
        stat_type="measuredValue",
        measurement_qualifier="Nominal",
        measurement_denominator=None,
        observation_properties=("financingRecipient",),
        constraint_properties=_DEBT_FAMILY[dcid],
    )


@pytest.mark.parametrize("source", ["listed", "walked", "lost"])
def test_a_bound_slot_the_graph_walk_decides_offers_the_edits_its_family_serves(
    source: str, unlisted_index: CodeIndex, monkeypatch: pytest.MonkeyPatch
):
    """Debt service to Kenya is a family the code index does not decide. Route 7 lists its
    flow type's other values with rows, from the variables the index lists for the five-tuple
    or from the graph's, and the edit each carries stores a dataset route 4 describes with
    those rows. When the graph read is lost, route 7 answers a partial page no cache may keep.
    Route 4, which shows no menu, does not ask for it."""
    rows = [_debt_row(dcid) for dcid in _DEBT_FAMILY]
    if source == "listed":

        def unread(reader, dcid, **read):
            raise AssertionError(f"a listed family read the graph for {dcid}")

        monkeypatch.setattr(FakeMintGraphReader, "node_subjects", unread)
        unlisted_index.listed_statvars = tuple(rows)
        unlisted_index.listed_by_five_tuple = {
            FiveTuple("FinancialFlow", "amount", "measuredValue", "Nominal"): tuple(rows)
        }
    kenya = provider._KEN
    patch_coverage(
        monkeypatch,
        [
            (_SERVICE, "ids", ABSENT_ENTITY, kenya, [2019, 2020, 2021]),
            (_INTEREST, "ids", ABSENT_ENTITY, kenya, [2020, 2021]),
        ],
        role_names=dict.fromkeys(
            _DEBT_FAMILY, RoleNames(donor=None, recipient="financingRecipient")
        ),
        facet_metadata={"ids": FacetMetadata(provenance_id=_IDS, unit="USDollar")},
    )
    for module in (definitions_module, answer_edits):
        monkeypatch.setattr(
            module, "get_coverage_service", lambda: search_core.get_coverage_service()
        )
    nodes = {row.dcid: member_node(row) for row in rows}
    codes = {
        code: {"label": code, "type": "Thing"}
        for constraints in _DEBT_FAMILY.values()
        for code in constraints.values()
    }
    graph = FakeGraph(nodes={kenya: {"label": "Kenya", "type": "Country"}, **codes, **nodes})
    _, identity = make_base(
        identity_shape_for(
            pop_type_dcid="FinancialFlow",
            meas_prop_dcid="amount",
            stat_type_dcid="measuredValue",
            meas_qual_dcid="Nominal",
            meas_denom_dcid=None,
        ),
        [value_slot("how", prop, prop, value) for prop, value in _DEBT_FAMILY[_SERVICE].items()],
        entities=[destination_entity(kenya)],
    )
    with bound_release(origin_release({dcid: node["arcs"] for dcid, node in nodes.items()})):
        region = resolve_spec_resubmit(
            identity_version=2,
            inp=ResubmitIdentityPayload(identity=identity),
            graph=graph,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=search_core.get_coverage_service().snapshot(),
            options=walk_options(graph),
        )
        assert region.status == "definite", region.no_data_reason
        stored = _stored(region.specs[0])
        app = _app(StoredDatasets({stored.spec_id: stored}), graph, FailingLLM())
        client = TestClient(app)
        # The three sources describe one dataset, whose page the process keeps by its id.
        PARTS.clear()

        if source == "lost":
            answer = FakeMintGraphReader.node_subjects
            asked: list[str] = []

            def lost_sample(reader, dcid, *, max_results, **read):
                if max_results == settings().resubmit_axis_sample:
                    asked.append(dcid)
                    raise GraphInfraError("family sample")
                return answer(reader, dcid, max_results=max_results, **read)

            monkeypatch.setattr(FakeMintGraphReader, "node_subjects", lost_sample)
            assert _described(app, stored.spec_id)["coverage"]["rows"] == 3
            assert asked == []
            page = client.get(f"/v2/datasets/{stored.spec_id}/options", params={"axis": _FLOW_TYPE})
            assert page.status_code == 200, page.text
            assert [item["id"] for item in page.json()["items"]] == ["ServicingPayment"]
            assert page.json()["partial"] is True
            assert page.headers["Cache-Control"] == "no-store"
            return

        items = {item["id"]: item for item in _items(client, stored.spec_id, _FLOW_TYPE)}
        assert {i: (item["rows"], item["rows_exact"]) for i, item in items.items()} == {
            "ServicingPayment": (3, True),
            "InterestPayment": (2, True),
        }

        edit = edit_of(items["InterestPayment"])
        assert edit == {
            "base": stored.spec_id,
            "set": {"slots": {_FLOW_TYPE: "InterestPayment"}},
        }
        interest = _posted(client, edit, 201)
        assert _described(app, interest["id"])["coverage"]["rows"] == 2


@pytest.mark.parametrize(
    "asked",
    [
        ("health aid", "2015-2020"),
        # A composite answers the one year both its tables cover, which its base does not state.
        ("total health aid", "latest"),
    ],
    ids=["range", "latest-composite"],
)
def test_an_option_states_nothing_of_the_dataset_route_5_gives_for_it_while_that_is_withdrawn(
    monkeypatch: pytest.MonkeyPatch, first: Spec, asked: tuple[str, str]
):
    """Every pick is posted to route 5 and the dataset it answers is withdrawn. The option
    loses its rows or its years, and the others keep theirs."""
    # The imputed table starts later than the CRS, so the inclusive scope states its years.
    provider._cover(monkeypatch, range(2016, 2024))
    words, time = asked
    spec = provider._ask(f"{words} from the United States to Kenya", identity_version=2, time=time)
    stored = _stored(spec)
    client = TestClient(
        _app(
            StoredDatasets({stored.spec_id: stored}),
            basis._graph("health aid", provider._CRS_MEMBERS),
            FailingLLM(),
        )
    )
    choice = provider._provider(spec)
    # A switch back states no years here, so it is given some.
    offered = [
        option.model_copy(
            update={
                "availability": option.availability.model_copy(update={"years": [(2016, 2020)]})
            }
        )
        for option in choice.options
        if option.option_id != choice.active and option.availability.status != "unavailable"
    ]
    scope = provider._scope(spec)
    kept = {option.option_id: option for option in offered}
    choices = [
        c.model_copy(update={"options": [kept.get(o.option_id, o) for o in c.options]})
        if c.axis == "provider"
        else c
        for c in scope.choices
    ]
    resolved = spec.resolved.model_copy(
        update={"scope_choices": scope.model_copy(update={"choices": choices})}
    )
    spec = spec.model_copy(update={"resolved": resolved})

    stated = stated_picks(spec)
    served = {}
    for axis, value in stated:
        edit = (
            {"options": [public_option(value)]}
            if axis == "scope"
            else {"set": {"slots": {axis: value}}}
        )
        if value == choice.active or axis == "crsTypeOfFlow":
            continue  # the answer itself, which holds the one type of flow there is
        reply = client.post("/v2/datasets", json={"base": stored.spec_id, **edit})
        if reply.status_code < 300:
            served[axis, value] = reply.json()["id"]
    assert {axis for axis, _ in served} >= {"scope", _PURPOSE}
    for spec_id in set(served.values()) - {spec.spec_id}:
        left = stated_picks(Picks().shown(spec, frozenset({spec_id})))
        gone = {pick for pick, given in served.items() if given == spec_id}
        assert stated.keys() - left.keys() == gone
