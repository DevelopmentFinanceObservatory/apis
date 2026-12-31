"""Route 7, `GET /v2/datasets/{id}/options`, over the engine and a fake dataset store.

The datasets are CRS aid to Guatemala, the identity `test_served_slot_options` counts, against
its coverage rows: gross ODA disbursements from Germany with purpose, modality and finance
type open, and the same with the donor open. A picker opened on route 7 must show the row
counts and parents the website's pickers show today, which come from the `slot_options`
events a v1 resolve stream sends after its `response` when it asks for option coverage.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import jsonschema
import pytest
from fastapi.testclient import TestClient

import dfo_apis.v2.answer.described as described_module
import dfo_apis.v2.options as options_module
from dfo_apis import contract
from dfo_apis.search.models.outcomes import NoData
from dfo_apis.search.models.response import NoDataPart
from dfo_apis.search.models.spec.resolved_facts import (
    ConversionCurrency,
    PriceBasisRoute,
    ResolvedFacet,
    UnitConversion,
)
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.retrieval.units import conversion
from dfo_apis.search.runtime.errors import (
    EngineInputError,
    GraphDeadlineFailure,
    GraphInfraError,
)
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer import described
from dfo_apis.v2.answer.base import description_unavailable
from dfo_apis.v2.answer.described import PARTS, described_part
from dfo_apis.v2.answer.identity_entry import base_definition
from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
from dfo_apis.v2.edits import edited_definition
from dfo_apis.v2.limits.ledger import CountExhausted, Window
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.options import base_year_items, currency_items
from dfo_apis.v2.search import bound_search_deps
from dfo_data_tools.datacommons.graph.errors import GraphOmittedDcidsError, GraphReadError
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.wire.problem import Cause
from search.engine.app import search_documents
from search.engine.deps import SearchDepsCell, search_deps
from search.engine.region import option_coverage
from tests.apis.search.support._axis_doubles import axis_confirming_reader
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import with_member_arcs
from tests.apis.search.test_options_surface import (
    _LIFE_EXPECTANCY_ARCS,
    _LIFE_EXPECTANCY_SHAPE,
    _LIFE_EXPECTANCY_SV,
    _PLACE_OBS,
    _materialise_graph_for,
    _place_graph,
)
from tests.apis.search.test_place_scope_default import (
    _RELAX_AGE,
    _RELAX_SEX,
    OpenSlotsBindLLM,
    _open_gender_clients,
    run,
)
from tests.apis.search.test_served_slot_options import (
    _DEU,
    _FRA,
    _GTM,
    _ODA,
    _PROJECT_EDUCATION,
    _ROLE_NAMES,
    _ROWS,
    _index_member_nodes,
)
from tests.apis.v2.answer.test_route import _SKILLS, Ledger
from tests.apis.v2.options_support import (
    FailingLLM,
    StoredDatasets,
    changes,
    edit_of,
    stored_definition,
)
from tests.apis.v2.support import fake_graph_checks
from tests.data_tools.materialise._rate_table_support import CONVERTIBLE_STAT_VAR_ARCS
from tests.data_tools.materialise._scope_availability import ScopeAvailability
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver
from tests.fixtures.provenance import index_provenance
from tests.version_2 import version_2

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_PURPOSE = "crsPurpose"
_DESCRIBED_ROLES = ("currency", "unit", "source", "method")
_MODALITY = "crsCooperationModality"
_KEN = "country/KEN"
_GBR = "country/GBR"
_SOLOLA = "wikidataId/Q178136"
_SHORT = "public, max-age=0, must-revalidate, s-maxage=60"
_MEMBERS = list(dict.fromkeys(row[0] for row in _ROWS))


def _aid_identity(entities: dict[str, list[str]]) -> dict[str, Any]:
    """Gross ODA disbursements to `entities`, purpose, modality and finance type open."""
    return {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "FinancialFlow",
            "measured_property": "amount",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
        },
        "slots": [
            {"property": _MODALITY, "binding": {"state": "unbound"}},
            {"property": _PURPOSE, "binding": {"state": "unbound"}},
            {"property": "crsTypeOfFinance", "binding": {"state": "unbound"}},
            {"property": "crsTypeOfFlow", "binding": {"state": "value", "ref": _ODA}},
            {
                "property": "financialFlowType",
                "binding": {"state": "value", "ref": "Disbursement"},
            },
            {"property": "nettingBasis", "binding": {"state": "value", "ref": "Gross"}},
        ],
        "entities": entities,
        "requested_window": {"kind": "all"},
    }


GERMANY_TO_GUATEMALA = stored_definition(_aid_identity({"origin": [_DEU], "destination": [_GTM]}))
ANY_DONOR_TO_GUATEMALA = stored_definition(_aid_identity({"destination": [_GTM]}))
OPEN_DONOR_TO_GUATEMALA = stored_definition(
    _aid_identity({"destination": [_GTM]}) | {"open_roles": ["origin"]}
)
OPEN_DONOR_TO_GUATEMALA_TO_2020 = stored_definition(
    _aid_identity({"destination": [_GTM]})
    | {
        "open_roles": ["origin"],
        "requested_window": {"kind": "range", "start_year": 2019, "end_year": 2020},
    }
)
_NO_FAMILIES = runtime.Taxonomy(families=())
_NO_FAMILY_RULES = runtime.IdentityRules(baseline=_NO_FAMILIES, working=_NO_FAMILIES, aliases={})
# A stored definition `describe` cannot state: a derived definition, read back through
# `registry_projection` over rules with no families (`no_families`).
_DERIVED_ID, _DERIVED_BYTES = prepare_definition(
    {
        "identity_version": 2,
        "inputs": {"aid": GERMANY_TO_GUATEMALA.spec_id},
        "steps": [{"input": "aid", "as": "total", "op": "aggregate", "by": "region"}],
    },
    rules=_NO_FAMILY_RULES,
)
DERIVED = StoredDefinition(
    spec_id=_DERIVED_ID,
    schema_version=1,
    identity=json.loads(_DERIVED_BYTES),
    identity_bytes=_DERIVED_BYTES,
    identity_digest="sha256:test",
    identity_version="2",
)
PINNED = stored_definition(
    {
        "identity_version": "spec1",
        "shape": {"kind": "stat_var", "id": "TestDisbursements"},
        "slots": [],
        # The names the variable declares, which only a pinned definition may key its roles by.
        "entities": {"financingProvider": [_DEU], "financingRecipient": [_GTM]},
        "requested_window": {"kind": "all"},
    }
)
"""A version 1 dataset of one named variable, its roles keyed as its caller spelled them."""
UNKNOWN = "spec_" + "0" * 32

_EDIT = jsonschema.Draft202012Validator(
    {"$ref": "#/components/schemas/Edit", "components": contract.document()["components"]}
)
_OPTION_PAGE = jsonschema.Draft202012Validator(
    {"$ref": "#/components/schemas/OptionPage", "components": contract.document()["components"]}
)


@pytest.fixture
def no_families(monkeypatch: pytest.MonkeyPatch):
    """Identity rules with no families."""
    monkeypatch.setattr(runtime, "runtime_rules", lambda: _NO_FAMILY_RULES)


@pytest.fixture(scope="module", autouse=True)
def _version_2():
    with version_2():
        yield


@pytest.fixture(autouse=True)
def _no_kept_parts():
    PARTS.clear()
    yield
    PARTS.clear()


@dataclasses.dataclass
class Rig:
    """The fixture's graph and coverage behind a v1 Search app and a `/v2` app with route 7.
    `describes` records the coverage flag of each describe route 7 runs."""

    graph: FakeGraph
    materialise_graph: Any
    cell: SearchDepsCell
    generation: FakeGeneration
    llm: FailingLLM
    datasets: StoredDatasets
    describes: list[bool]
    ledger: Ledger = dataclasses.field(default_factory=Ledger)

    def v2(
        self, groups: tuple[RouteGroup, ...] = (RouteGroup.SEARCH,), *, graph: Any = None
    ) -> TestClient:
        """The `/v2` app over the rig, its Datasets runtime reading `graph`, the rig's graph
        when omitted."""
        services = AnswerServices(
            callers=AnswerCallers.from_env(),
            ledger=lambda: self.ledger,
            # A frozen clock: no bucket refills while the reads run.
            buckets=MinuteBuckets(clock=lambda: 1_000 * 10**9),
        )
        app = build_v2_app(
            groups,
            datasets=self.datasets.runtime(graph=graph or self.graph),
            search_deps=self.cell,
            edit_checks=fake_graph_checks(graph or self.graph),
            search_answers=services,  # type: ignore[arg-type]
        )
        return TestClient(app, raise_server_exceptions=True)


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Rig:
    members = list(dict.fromkeys(row[0] for row in _ROWS))
    nodes = dict(_index_member_nodes())
    nodes |= {
        _DEU: {"label": "Germany", "type": "Country"},
        _FRA: {"label": "France", "type": "Country"},
        _GTM: {"label": "Guatemala", "type": "Country"},
        _KEN: {"label": "Kenya", "type": "Country"},
        _GBR: {"label": "United Kingdom", "type": "Country"},
    }
    graph = FakeGraph(nodes=nodes, obs={})
    materialise_graph = with_member_arcs(
        axis_confirming_reader(
            *members,
            graph=graph,
            inner=FakeGraphReader(arcs=dict.fromkeys(members, CONVERTIBLE_STAT_VAR_ARCS)),
        ),
        graph,
    )
    patch_coverage(monkeypatch, _ROWS, role_names=dict.fromkeys(members, _ROLE_NAMES))
    generation = FakeGeneration(token="g1")
    llm = FailingLLM()
    cell = SearchDepsCell()
    cell.set(
        search_deps(
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            documents=search_documents(),
            generation=generation,
            materialise_graph=materialise_graph,
            skills_index=SimpleNamespace(index=_SKILLS),  # type: ignore[arg-type]
        ),
        request_scope=nullcontext,
    )
    datasets = StoredDatasets(
        {
            s.spec_id: s
            for s in (
                GERMANY_TO_GUATEMALA,
                ANY_DONOR_TO_GUATEMALA,
                OPEN_DONOR_TO_GUATEMALA,
                OPEN_DONOR_TO_GUATEMALA_TO_2020,
                DERIVED,
            )
        }
    )
    describes: list[bool] = []
    real = described_module.describe_resolution

    async def counted(stored, *, option_coverage=False, **asked):
        describes.append(option_coverage)
        return await real(stored, option_coverage=option_coverage, **asked)

    monkeypatch.setattr(described_module, "describe_resolution", counted)
    return Rig(graph, materialise_graph, cell, generation, llm, datasets, describes)


def _options(client: TestClient, stored: StoredDefinition, role: str, **params: Any):
    return client.get(f"/v2/datasets/{stored.spec_id}/options", params={"axis": role, **params})


def _page(response) -> list[dict]:
    """The page's items, each without its `kind`, which every item of one page shares."""
    assert response.status_code == 200, response.text
    body = response.json()
    assert list(_OPTION_PAGE.iter_errors(body)) == []
    assert len({item.pop("kind") for item in body["items"]}) <= 1
    return body["items"]


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    event: str | None = None
    for line in body.splitlines():
        if line.startswith("event:"):
            event = line.removeprefix("event:").strip()
        elif line.startswith("data:") and event is not None:
            frames.append((event, json.loads(line.removeprefix("data:").strip())))
            event = None
    return frames


def test_a_route_7_picker_counts_the_fixture_rows_and_states_their_parents(rig: Rig):
    with rig.v2() as v2:
        purpose = _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        modality = _page(_options(v2, GERMANY_TO_GUATEMALA, _MODALITY))
    assert {
        item["id"]: (item["rows"], item["rows_exact"], item.get("parent")) for item in purpose
    } == {
        "CRSPurposeCode100": (4, True, None),
        "CRSPurposeCode110": (3, True, "CRSPurposeCode100"),
        "CRSPurposeCode120": (1, True, "CRSPurposeCode100"),
    }
    assert {item["id"]: (item["rows"], item["rows_exact"]) for item in modality} == {
        "CRSCooperationModalityC": (3, True),
        "CRSCooperationModalityC01": (3, True),
        "CRSCooperationModalityD": (1, True),
        "CRSCooperationModalityD02": (1, True),
    }
    assert rig.llm.calls == []


def test_each_role_class_lists_its_options(rig: Rig):
    with rig.v2() as v2:
        donors = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, "provider"))
        recipients = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, "recipient"))
        sources = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, "source"))
        purposes = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, _PURPOSE))
        # The dataset has no method or unit menu.
        empty = {
            role: _page(_options(v2, ANY_DONOR_TO_GUATEMALA, role)) for role in ("method", "unit")
        }
        kinds = {
            axis: {i["kind"] for i in _options(v2, ANY_DONOR_TO_GUATEMALA, axis).json()["items"]}
            for axis in ("provider", "recipient", "source", _PURPOSE)
        }
    assert kinds == {
        "provider": {"entity"},
        "recipient": {"entity"},
        "source": {"facet"},
        _PURPOSE: {"slot"},
    }
    # Entity options carry coverage over the dataset's window, the edit that picks each and, on
    # a provider role that binds no member, the one that adds it, and never rows or a parent.
    assert [(d["id"], d["coverage"]) for d in donors] == [
        (_DEU, {"from": 2019, "to": 2021}),
        (_FRA, {"from": 2021, "to": 2021}),
    ]
    assert all(d.keys() == {"id", "label", "coverage", "edits"} for d in donors)
    assert [[(e["label"], e["change"]) for e in d["edits"]] for d in donors] == [
        [(d["label"], "set"), (f"Add {d['label']}", "add")] for d in donors
    ]
    assert [(r["id"], r["coverage"]) for r in recipients] == [(_GTM, {"from": 2019, "to": 2021})]
    assert sources == [
        {
            "id": "provenance/OECDCreditorReportingSystem",
            "label": "provenance/OECDCreditorReportingSystem",
            "edits": [
                {
                    "label": "provenance/OECDCreditorReportingSystem",
                    "change": "set",
                    "edit": {
                        "base": ANY_DONOR_TO_GUATEMALA.spec_id,
                        "set": {"facets": {"provenance": "provenance/OECDCreditorReportingSystem"}},
                    },
                }
            ],
        }
    ]
    assert all("rows" in p and "rows_exact" in p for p in purposes)
    assert any("parent" in p for p in purposes)
    assert all(items == [] for items in empty.values())
    # The code index lists the family, so one describe serves every role of the dataset.
    assert rig.describes == [True]
    assert rig.llm.calls == []


# Germany also gives to Kenya, and the United Kingdom gives to Kenya alone.
_PEER_ROWS = [
    *_ROWS,
    (_PROJECT_EDUCATION, "crs", _DEU, _KEN, [2020]),
    (_PROJECT_EDUCATION, "crs", _GBR, _KEN, [2019]),
]


def test_a_bound_entity_role_lists_the_peers_with_data_and_the_edits_that_pick_them(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    members = list(dict.fromkeys(row[0] for row in _PEER_ROWS))
    patch_coverage(monkeypatch, _PEER_ROWS, role_names=dict.fromkeys(members, _ROLE_NAMES))
    with rig.v2() as v2:
        recipients = _page(_options(v2, GERMANY_TO_GUATEMALA, "recipient"))
        providers = _page(_options(v2, GERMANY_TO_GUATEMALA, "provider"))
    # Germany's recipients, and Guatemala's providers: the United Kingdom gives to neither.
    assert [(r["id"], r["label"], r["coverage"]) for r in recipients] == [
        (_GTM, "Guatemala", {"from": 2019, "to": 2021}),
        (_KEN, "Kenya", {"from": 2020, "to": 2020}),
    ]
    assert [(p["id"], p["coverage"]) for p in providers] == [
        (_DEU, {"from": 2019, "to": 2021}),
        (_FRA, {"from": 2021, "to": 2021}),
    ]
    assert edit_of(recipients[1]) == {
        "base": GERMANY_TO_GUATEMALA.spec_id,
        "set": {"roles": {"recipient": [_KEN]}},
    }
    assert edit_of(providers[1]) == {
        "base": GERMANY_TO_GUATEMALA.spec_id,
        "set": {"roles": {"provider": [_FRA]}},
    }


def test_an_open_entity_role_lists_the_entities_with_data_in_the_dataset_window(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    members = list(dict.fromkeys(row[0] for row in _PEER_ROWS))
    patch_coverage(monkeypatch, _PEER_ROWS, role_names=dict.fromkeys(members, _ROLE_NAMES))
    with rig.v2() as v2:
        providers = _page(_options(v2, OPEN_DONOR_TO_GUATEMALA_TO_2020, "provider"))
    # France gives to Guatemala in 2021 alone, outside the window, and the United Kingdom
    # gives to Kenya alone.
    assert [(p["id"], p["coverage"]) for p in providers] == [(_DEU, {"from": 2019, "to": 2020})]
    assert edit_of(providers[0]) == {
        "base": OPEN_DONOR_TO_GUATEMALA_TO_2020.spec_id,
        "set": {"roles": {"provider": [_DEU]}},
        "clear": ["open_roles.provider"],
    }


# Germany's grant-equivalent aid to Guatemala, the identity's method bound.
GRANT_EQUIVALENT_TO_GUATEMALA = stored_definition(
    _aid_identity({"origin": [_DEU], "destination": [_GTM]})
    | {"facets": {"measurementMethod": {"state": "value", "ref": "GrantEquivalent"}}}
)


def test_a_peer_with_data_only_on_another_facet_is_not_listed(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """The United Kingdom gives to Guatemala only under another measurement method, so the
    edit that picks it, which keeps the bound method, would read no data, and it is not
    listed; France gives under the bound method and is."""
    rows = [*_ROWS, (_PROJECT_EDUCATION, "crs-flow", _GBR, _GTM, [2020])]
    members = list(dict.fromkeys(row[0] for row in rows))
    provenance = index_provenance(_PROJECT_EDUCATION)
    patch_coverage(
        monkeypatch,
        rows,
        role_names=dict.fromkeys(members, _ROLE_NAMES),
        facet_metadata={
            "crs": FacetMetadata(provenance_id=provenance, measurement_method="GrantEquivalent"),
            "crs-flow": FacetMetadata(provenance_id=provenance, measurement_method="Disbursements"),
        },
    )
    rig.datasets.stored[GRANT_EQUIVALENT_TO_GUATEMALA.spec_id] = GRANT_EQUIVALENT_TO_GUATEMALA
    with rig.v2() as v2:
        providers = _page(_options(v2, GRANT_EQUIVALENT_TO_GUATEMALA, "provider"))
        unbound = _page(_options(v2, GERMANY_TO_GUATEMALA, "provider"))
    assert [p["id"] for p in providers] == [_DEU, _FRA]
    assert [p["id"] for p in unbound] == [_DEU, _FRA, _GBR]


def test_a_provider_option_that_is_no_single_party_states_its_kind(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    parties = get_index().parties.values()
    total, residual = (
        next(row.dcid for row in parties if row.kind_over("origin") == kind)
        for kind in ("total", "residual")
    )
    rows = [
        *_ROWS,
        *((_PROJECT_EDUCATION, "crs", party, _GTM, [2020]) for party in (total, residual)),
    ]
    patch_coverage(monkeypatch, rows, role_names=dict.fromkeys(_MEMBERS, _ROLE_NAMES))
    for party in (total, residual):
        rig.graph._nodes[party] = {"label": party, "type": "Organization"}
    with rig.v2() as v2:
        providers = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, "provider"))
    kinds = {item["id"]: item.get("party_kind") for item in providers}
    assert kinds == {_DEU: None, _FRA: None, total: "total", residual: "residual"}


def test_an_entity_role_reads_coverage_once_and_describes_nothing(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """An entity picker reads the stored identity and runs the options door's coverage read
    once, with no describe of the dataset."""
    index = patch_coverage(monkeypatch, _ROWS, role_names=dict.fromkeys(_MEMBERS, _ROLE_NAMES))
    reads: list[str] = []
    real = type(index).axis_years

    def counted(self, **kwargs):
        reads.append(kwargs["axis"])
        return real(self, **kwargs)

    monkeypatch.setattr(type(index), "axis_years", counted)
    with rig.v2() as v2:
        providers = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, "provider"))
    assert [p["id"] for p in providers] == [_DEU, _FRA]
    assert len(reads) == 1
    assert rig.describes == []


def test_a_read_past_the_request_deadline_answers_503(rig: Rig, monkeypatch: pytest.MonkeyPatch):
    async def stalled(*_args, **_kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(options_module, "role_options", stalled)
    monkeypatch.setattr(options_module, "settings", lambda: SimpleNamespace(request_timeout_s=0.05))
    with rig.v2() as v2:
        refused = _options(v2, ANY_DONOR_TO_GUATEMALA, "provider")
    assert (refused.status_code, refused.json()["code"]) == (503, "service_unavailable")


@pytest.mark.parametrize(
    "error", [GraphInfraError("graph down"), GraphDeadlineFailure("late")], ids=["failed", "late"]
)
def test_a_lost_graph_read_answers_503_and_a_fault_of_our_own_does_not(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, error: Exception
):
    raised: list[Exception] = [error, ValueError("a fault of our own")]

    async def lost(*_args, **_kwargs):
        raise raised.pop(0)

    monkeypatch.setattr(options_module, "role_options", lost)
    with rig.v2() as v2:
        refused = _options(v2, ANY_DONOR_TO_GUATEMALA, "provider")
        # The client raises what the app answers as an unhandled 500.
        with pytest.raises(ValueError, match="a fault of our own"):
            _options(v2, ANY_DONOR_TO_GUATEMALA, "provider")
    problem = refused.json()
    assert (refused.status_code, problem["code"]) == (503, "service_unavailable")


# Life expectancy in Sololá, a department, whose type the options door's peers scope has no
# peers for.
SOLOLA_LIFE_EXPECTANCY, GUATEMALA_LIFE_EXPECTANCY, EVERY_LIFE_EXPECTANCY = (
    stored_definition(
        {
            "identity_version": "spec1",
            "shape": _LIFE_EXPECTANCY_SHAPE,
            "slots": [],
            "entities": entities,
            "requested_window": {"kind": "all"},
        }
    )
    for entities in ({"observationAbout": [_SOLOLA]}, {"observationAbout": [_GTM]}, {})
)


def _serve_life_expectancy(rig: Rig) -> None:
    seen = _PLACE_OBS[f"{_LIFE_EXPECTANCY_SV}|{_GTM}"]
    graph = _place_graph(_PLACE_OBS | {f"{_LIFE_EXPECTANCY_SV}|{_SOLOLA}": seen})
    cell = SearchDepsCell()
    cell.set(
        search_deps(
            graph=graph,
            resolver=make_resolver(graph),
            llm=rig.llm,
            sdmx=FakeSdmxClient(observations={}, availability={}),
            documents=search_documents(),
            generation=rig.generation,
            materialise_graph=_materialise_graph_for(graph, arcs=_LIFE_EXPECTANCY_ARCS),
            skills_index=SimpleNamespace(index=_SKILLS),  # type: ignore[arg-type]
        ),
        request_scope=nullcontext,
    )
    rig.cell, rig.graph = cell, graph
    for stored in (SOLOLA_LIFE_EXPECTANCY, GUATEMALA_LIFE_EXPECTANCY, EVERY_LIFE_EXPECTANCY):
        rig.datasets.stored[stored.spec_id] = stored


def test_place_scope_inside_lists_the_places_inside_the_bound_one(rig: Rig):
    _serve_life_expectancy(rig)
    with rig.v2() as v2:
        peers = _page(_options(v2, GUATEMALA_LIFE_EXPECTANCY, "place"))
        assert peers == _page(_options(v2, GUATEMALA_LIFE_EXPECTANCY, "place", place_scope="peers"))
        response = _options(v2, GUATEMALA_LIFE_EXPECTANCY, "place", place_scope="inside")
        refused = [
            _options(v2, stored, axis, place_scope=scope).json()
            for stored, axis, scope in (
                (GUATEMALA_LIFE_EXPECTANCY, "place", "children"),
                (GUATEMALA_LIFE_EXPECTANCY, "source", "inside"),
                (SOLOLA_LIFE_EXPECTANCY, "place", "inside"),
                (EVERY_LIFE_EXPECTANCY, "place", "inside"),
            )
        ]
    assert "country/GTM" in {item["id"] for item in peers}
    (inside,) = _page(response)
    assert (inside["id"], edit_of(inside)["set"]) == (_SOLOLA, {"roles": {"place": [_SOLOLA]}})
    assert {(p["status"], p["code"], p["parameter"]) for p in refused} == {
        (400, "request_invalid", "place_scope")
    }


def test_a_bound_place_the_peers_scope_cannot_anchor_on_lists_no_options(
    rig: Rig, caplog: pytest.LogCaptureFixture
):
    _serve_life_expectancy(rig)
    with caplog.at_level(logging.INFO, logger=options_module.__name__), rig.v2() as v2:
        response = _options(v2, SOLOLA_LIFE_EXPECTANCY, "place")
    assert _page(response) == []
    assert response.headers["Cache-Control"] == "no-store"
    (line,) = [r.getMessage() for r in caplog.records if r.name == options_module.__name__]
    assert line.startswith("route 7 lists no place options for ")
    assert line.endswith(": unsupported_peers_anchor_type (1 bound)")


@pytest.mark.parametrize("role", ["crsSector", "place"])
def test_a_role_the_dataset_does_not_take_answers_400_listing_the_roles_it_takes(
    rig: Rig, role: str
):
    with rig.v2() as v2:
        refused = _options(v2, GERMANY_TO_GUATEMALA, role)
    assert refused.status_code == 400
    problem = refused.json()
    assert (problem["code"], problem["parameter"]) == ("request_invalid", "axis")
    for taken in ("provider", "source", "method", _PURPOSE, _MODALITY, "nettingBasis"):
        assert taken in problem["detail"]


def test_an_unknown_axis_lists_only_the_axes_the_dataset_takes(rig: Rig):
    with rig.v2() as v2:
        unknown, place = (_options(v2, GERMANY_TO_GUATEMALA, axis) for axis in ("nope", "place"))
        listed = unknown.json()["detail"].removeprefix("This dataset takes axis ").removesuffix(".")
        entity_roles = [axis for axis in listed.split(", ") if axis in options_module.ENGINE_ROLES]
        taken = [_options(v2, GERMANY_TO_GUATEMALA, axis) for axis in entity_roles]

    assert unknown.json()["detail"] == place.json()["detail"]
    assert entity_roles == ["provider", "recipient"]
    assert [reply.status_code for reply in taken] == [200, 200]


@pytest.mark.parametrize(
    ("raised", "listed"),
    [
        (EngineInputError("not here", code="role_incompatible"), False),
        (GraphInfraError("the graph is down"), True),
        (TimeoutError(), True),
    ],
    ids=["refused", "graph_down", "out_of_time"],
)
def test_an_unknown_axis_is_refused_whatever_a_role_answers(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, raised: Exception, listed: bool
):
    async def role_target(*_: object) -> None:
        raise raised

    monkeypatch.setattr(options_module, "role_target", role_target)
    with rig.v2() as v2:
        refused = _options(v2, GERMANY_TO_GUATEMALA, "nope")

    assert (refused.status_code, refused.json()["parameter"]) == (400, "axis")
    taken = refused.json()["detail"]
    assert [role in taken for role in options_module.ENGINE_ROLES] == [listed] * 3


def test_every_read_is_admitted_as_read_heavy_by_the_minute_and_by_the_day(rig: Rig):
    """Each read takes a token from the caller's `read-heavy` bucket and adds one to its daily
    `read-heavy` count; past the minute's tokens the read answers `429 rate_limited`, and past
    the day's count `429 allowance_exhausted`, each before any describe."""
    minute = contract.document()["x-limits"]["anonymous"]["read-heavy"]["minute"]
    with rig.v2() as v2:
        replies = [_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE) for _ in range(minute + 1)]
    assert [r.status_code for r in replies[:minute]] == [200] * minute
    assert rig.ledger.daily == {"read-heavy": minute}
    assert (replies[-1].status_code, replies[-1].json()["code"]) == (429, "rate_limited")
    assert replies[-1].headers["X-RateLimit-Remaining"] == "0"
    assert "X-RateLimit-Limit" not in replies[0].headers

    exhausted = CountExhausted(
        metered_class="read-heavy", window=Window(limit=3_000, used=3_000, reset_seconds=60)
    )

    def refuse(*_: object, **__: object) -> None:
        raise exhausted

    rig.ledger.take = refuse  # type: ignore[method-assign]
    describes = len(rig.describes)
    with rig.v2() as v2:
        refused = _options(v2, GERMANY_TO_GUATEMALA, _PURPOSE)
    assert (refused.status_code, refused.json()["code"]) == (429, "allowance_exhausted")
    assert refused.headers["X-RateLimit-Limit"] == "3000"
    assert len(rig.describes) == describes


def test_pages_follow_their_token_and_refuse_another_roles(rig: Rig):
    with rig.v2() as v2:
        whole = _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        seen: list[dict] = []
        response = _options(v2, GERMANY_TO_GUATEMALA, _PURPOSE, page_size=2)
        while True:
            seen += _page(response)
            token = response.json().get("next_page_token")
            if token is None:
                assert "Link" not in response.headers
                break
            assert f"page_token={token}" in response.headers["Link"]
            response = _options(v2, GERMANY_TO_GUATEMALA, _PURPOSE, page_size=2, page_token=token)
        first = _options(v2, GERMANY_TO_GUATEMALA, _PURPOSE, page_size=1).json()
        token = first["next_page_token"]
        other_role = _options(v2, GERMANY_TO_GUATEMALA, _MODALITY, page_token=token)
        other_dataset = _options(v2, ANY_DONOR_TO_GUATEMALA, _PURPOSE, page_token=token)
    assert len(whole) == 3
    assert seen == whole
    for other in (other_role, other_dataset):
        assert (other.status_code, other.json()["code"]) == (400, "request_invalid")
        assert other.json()["parameter"] == "page_token"


def test_a_token_from_the_moved_to_id_on_the_old_id_answers_308(rig: Rig):
    """A client that follows a 308 and pages with the token appended to its original URL
    is redirected again, since the id resolves before the token is compared with it."""
    rig.datasets.id_map[GERMANY_TO_GUATEMALA.spec_id] = ANY_DONOR_TO_GUATEMALA.spec_id
    with rig.v2() as v2:
        first = _options(v2, ANY_DONOR_TO_GUATEMALA, _PURPOSE, page_size=1).json()
        moved = v2.get(
            f"/v2/datasets/{GERMANY_TO_GUATEMALA.spec_id}/options",
            params={"axis": _PURPOSE, "page_size": 1, "page_token": first["next_page_token"]},
            follow_redirects=False,
        )
    assert moved.status_code == 308


def test_a_repeat_naming_the_etag_answers_304(rig: Rig):
    with rig.v2() as v2:
        first = _options(v2, GERMANY_TO_GUATEMALA, _PURPOSE)
        etag = first.headers["ETag"]
        again = v2.get(
            f"/v2/datasets/{GERMANY_TO_GUATEMALA.spec_id}/options",
            params={"axis": _PURPOSE},
            headers={"If-None-Match": etag},
        )
    assert first.json()["partial"] is False
    assert first.headers["Cache-Control"] == _SHORT
    assert (again.status_code, again.content, again.headers["ETag"]) == (304, b"", etag)


def test_a_page_checks_its_edits_against_the_graph_route_5_checks_against(rig: Rig):
    """Route 7 reads an entity page's `typeOf` through the Datasets runtime's graph, the one
    route 5 checks every stored edit against."""
    reads: list[list[str]] = []
    arcs = rig.graph.node_arcs_many

    class Datasets:
        def node_arcs_many(self, dcids, *, properties, deadline=None):
            reads.append(list(dcids))
            return arcs(dcids, properties=properties, deadline=deadline)

    with rig.v2(graph=Datasets()) as v2:
        donors = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, "provider"))
    assert reads
    assert all(changes(item) == ["set", "add"] for item in donors)


def test_a_page_whose_edit_check_the_graph_did_not_answer_is_partial(rig, monkeypatch):
    """A page decorated after the graph failed an edit check's `typeOf` read is partial and
    is not cached."""
    listed = options_module.role_listing
    arcs = rig.graph.node_arcs_many

    def down(dcids, *, properties, deadline=None):
        if _NOWHERE in dcids:
            raise GraphReadError("down")
        return arcs(dcids, properties=properties, deadline=deadline)

    def unanswered(*args, **kwargs):
        listing = listed(*args, **kwargs)

        def decorate(shown):
            checks = edit_checks.current()
            assert checks is not None
            with pytest.raises(GraphReadError):
                checks.types([_NOWHERE])
            return listing.decorate(shown)

        return dataclasses.replace(listing, decorate=decorate)

    monkeypatch.setattr(rig.graph, "node_arcs_many", down)
    monkeypatch.setattr(options_module, "role_listing", unanswered)
    with rig.v2() as v2:
        response = _options(v2, GERMANY_TO_GUATEMALA, _PURPOSE)
    assert _page(response)
    assert response.json()["partial"] is True
    assert response.headers["Cache-Control"] == "no-store"
    assert "ETag" not in response.headers


@pytest.mark.parametrize(
    "omitted", [pytest.param(False, id="read-down"), pytest.param(True, id="one-node-omitted")]
)
def test_an_entity_page_whose_type_read_the_graph_did_not_answer_is_partial(
    rig, monkeypatch, omitted: bool
):
    """An entity page whose `typeOf` read the graph does not answer, for every node or for one
    it omits, answers 200 as a partial page no cache keeps. An entity whose edit check needs
    that node, one no code index party or membership group names, is listed with no edit,
    `add` or `remove`, and the others keep theirs when the graph omits it alone."""
    listed = options_module.role_options
    arcs = rig.graph.node_arcs_many

    async def nowhere(request, deps, **kwargs):
        computed = await listed(request, deps, **kwargs)
        first = computed.options.items[0]
        value = first.value.model_copy(
            update={"ref": first.value.ref.model_copy(update={"ref": _NOWHERE})}
        )
        items = [*computed.options.items, first.model_copy(update={"value": value})]
        return dataclasses.replace(
            computed, options=computed.options.model_copy(update={"items": items})
        )

    def down(dcids, *, properties, deadline=None):
        if list(properties) == ["typeOf"] and not omitted:
            raise GraphReadError("down")
        if list(properties) == ["typeOf"] and _NOWHERE in dcids:
            raise GraphReadError("omitted") from GraphOmittedDcidsError("again", dcids=[_NOWHERE])
        return arcs(dcids, properties=properties, deadline=deadline)

    monkeypatch.setattr(options_module, "role_options", nowhere)
    monkeypatch.setattr(rig.graph, "node_arcs_many", down)
    with rig.v2() as v2:
        response = _options(v2, ANY_DONOR_TO_GUATEMALA, "provider")
    (unknown,) = [item for item in _page(response) if item["id"] == _NOWHERE]
    assert unknown["edits"] == []
    if omitted:
        others = [item for item in _page(response) if item["id"] != _NOWHERE]
        assert others
        assert all(item["edits"] for item in others)
    assert response.json()["partial"] is True
    assert response.headers["Cache-Control"] == "no-store"
    assert "ETag" not in response.headers


def test_a_page_checks_the_edits_of_its_own_items_only(rig, monkeypatch):
    """Route 7 lists a role whole and checks only the page's items: walking the provider
    role one item a page primes each page's `typeOf` read with that page's item alone, and
    the pages hold the whole list's items in its order."""
    primed: list[list[str]] = []
    prime = edit_checks.EditChecks.prime

    def counted(self, dcids, *, aliases):
        primed.append(list(dcids))
        return prime(self, primed[-1], aliases=aliases)

    monkeypatch.setattr(edit_checks.EditChecks, "prime", counted)
    with rig.v2() as v2:
        whole = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, "provider"))
        primed.clear()
        seen: list[dict] = []
        response = _options(v2, ANY_DONOR_TO_GUATEMALA, "provider", page_size=1)
        while True:
            seen += _page(response)
            if (token := response.json().get("next_page_token")) is None:
                break
            response = _options(
                v2, ANY_DONOR_TO_GUATEMALA, "provider", page_size=1, page_token=token
            )
    ids = {item["id"] for item in whole}
    assert len(whole) > 1
    assert seen == whole
    assert [[dcid for dcid in batch if dcid in ids] for batch in primed] == [
        [item["id"]] for item in whole
    ]


def test_a_part_built_from_a_cut_read_answers_no_store_and_is_not_kept(rig, monkeypatch):
    counted = described_module.describe_resolution

    async def timed_out(definition, **asked):
        resolution = await counted(definition, **asked)
        diagnostics = resolution.diagnostics.model_copy(update={"timed_out": True})
        return resolution.model_copy(update={"diagnostics": diagnostics})

    monkeypatch.setattr(described_module, "describe_resolution", timed_out)
    with rig.v2() as v2:
        responses = [_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE) for _ in range(2)]
    for response in responses:
        _page(response)
        assert response.json()["partial"] is True
        assert response.headers["Cache-Control"] == "no-store"
        assert "ETag" not in response.headers
    assert rig.describes == [True, True]


@pytest.mark.parametrize(
    ("module", "lost", "partial"),
    [
        pytest.param(option_coverage, "standard_option_coverage", {_PURPOSE}, id="slot"),
        pytest.param(option_coverage, "_enrich_entity_options", set(), id="entity-labels"),
        pytest.param(option_coverage, "_facet_options", {"unit", "source", "method"}, id="facet"),
        pytest.param(conversion, "conversion_catalogue_unavailable", {"currency"}, id="currency"),
        pytest.param(
            described_module, "_unsettled", {_PURPOSE, *_DESCRIBED_ROLES}, id="places-unsettled"
        ),
    ],
)
def test_a_lost_read_marks_partial_only_the_lists_it_fills(
    rig: Rig, monkeypatch, module, lost: str, partial: set[str]
):
    def read(*_args, **_kwargs):
        if module is not option_coverage:
            return True
        raise GraphInfraError("lost")

    monkeypatch.setattr(module, lost, read)
    if lost == "standard_option_coverage":
        monkeypatch.setattr(option_coverage, "_uncounted", lambda _menu: True)
    monkeypatch.setattr(conversion, "_states_currency", lambda _spec: True)
    dataset = OPEN_DONOR_TO_GUATEMALA
    with rig.v2() as v2:
        pages = {r: _options(v2, dataset, r).json() for r in (*_DESCRIBED_ROLES, _PURPOSE)}
    assert {role for role, page in pages.items() if page["partial"]} == partial
    # A cut part is not kept, so every picker describes again.
    assert len(rig.describes) == len(pages)


@pytest.mark.parametrize(
    ("dataset_id", "code"),
    [
        pytest.param(UNKNOWN, "dataset_unknown", id="unregistered"),
        pytest.param("spec_not_an_id", "dataset_unknown", id="malformed"),
        pytest.param(DERIVED.spec_id, "not_found", id="derived"),
    ],
)
def test_a_dataset_route_7_cannot_describe_answers_404(
    rig: Rig, no_families, dataset_id: str, code: str
):
    with rig.v2() as v2:
        refused = v2.get(f"/v2/datasets/{dataset_id}/options", params={"axis": "provider"})
    assert (refused.status_code, refused.json()["code"]) == (404, code)
    assert refused.headers["Cache-Control"] == "no-store"
    assert rig.describes == []


@pytest.mark.parametrize("axis", ["provider", "source", "currency"])
def test_a_dataset_of_one_named_variable_says_it_has_no_options(rig: Rig, no_families, axis: str):
    rig.datasets.stored[PINNED.spec_id] = PINNED
    with rig.v2() as v2:
        refused = _options(v2, PINNED, axis)
    assert (refused.status_code, refused.json()["code"]) == (422, "pinned_variable")
    assert rig.describes == []


@pytest.mark.parametrize(
    ("prop", "refs"),
    [
        pytest.param("crsTypeOfFlow", [_ODA, "CRSTypeOfFlow11"], id="flow-code"),
        pytest.param("financialFlowType", ["Disbursement", "Pledge"], id="uncoded-property"),
        pytest.param(_PURPOSE, ["CRSPurposeCode110", "Say_this"], id="no-number"),
    ],
)
def test_a_code_nothing_has_leaves_the_rest_of_its_set_described(
    rig: Rig, prop: str, refs: list[str]
):
    """A stored definition can name a code the graph lacks. The dataset has the rows of its
    other codes, and is described under its own id."""
    document = _aid_identity({"origin": [_DEU], "destination": [_GTM]})
    for slot in document["slots"]:
        if slot["property"] == prop:
            slot["binding"] = {"state": "set", "refs": refs}
    stored = stored_definition(document)
    rig.datasets.stored[stored.spec_id] = stored
    with rig.v2() as v2:
        purposes = _page(_options(v2, stored, _PURPOSE))
    assert purposes
    assert {e["edit"]["base"] for p in purposes for e in p["edits"]} == {stored.spec_id}


@pytest.mark.parametrize(
    ("path", "refusal"),
    [
        ("/v2/datasets/spec_%00/options?axis=provider", (404, "not_found", None)),
        (
            f"/v2/datasets/{UNKNOWN}/options?axis=base_year&currency=%00",
            (400, "request_invalid", "currency"),
        ),
    ],
)
def test_a_parameter_with_the_zero_character_is_refused_before_the_store_is_read(
    rig: Rig, no_families, path: str, refusal: tuple[int, str, str | None]
):
    with rig.v2() as v2:
        refused = v2.get(path)
    problem = refused.json()
    assert (refused.status_code, problem["code"], problem.get("parameter")) == refusal


@pytest.mark.parametrize("axis", ["currency", "provider"])
def test_a_definition_the_engine_refuses_states_the_reason_on_routes_7_and_4(
    rig: Rig, monkeypatch, axis: str
):
    """Route 5 stores a unit no build accepts, so the reads of that dataset say why."""
    error = EngineInputError("No recipe.", code="recipe_not_declared", status=422)

    async def refused(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(described_module, "describe_resolution", refused)
    _stating_riyals(monkeypatch)
    with rig.v2() as v2:
        page = _options(v2, GERMANY_TO_GUATEMALA, axis)
    assert page.status_code == 422
    assert (page.json()["code"], page.json()["detail"]) == ("recipe_not_declared", "No recipe.")

    refusal = description_unavailable(
        described.NotDescribed(GERMANY_TO_GUATEMALA.spec_id, "engine", error)
    )
    assert (refusal["code"], refusal["detail"]) == ("recipe_not_declared", "No recipe.")


def _stating_riyals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route 7 reads the public definition of each dataset as stating current riyals."""
    described_identity = options_module.described_identity

    async def stating(*args, **kwargs):
        found = await described_identity(*args, **kwargs)
        unit = {"unit": {"currency": "SAR", "prices": "current"}}
        return dataclasses.replace(found, definition=dict(found.definition or {}) | unit)

    monkeypatch.setattr(options_module, "described_identity", stating)


def _rate_missing(rate_gap: dict[str, Any]) -> NoData:
    return NoData(
        reason="rate_coverage_gap",
        message="No data is available for this query.",
        cause=Cause(code="rate_missing", entities=["CurrencySAR@2024"], truncated=False),
        rate_gap=rate_gap,
    )


_NO_RIYAL_BASE = _rate_missing({"unrated": {"SAR": [2024]}, "asked": 2024, "accepted": [2023]})
_NO_FACET = NoData(reason="facet_not_available", message="No facet serves this unit.")


@pytest.mark.parametrize(
    ("no_data", "axis", "code"),
    [
        pytest.param(_NO_RIYAL_BASE, "currency", "rate_coverage_gap", id="target-currency"),
        pytest.param(_NO_RIYAL_BASE, "provider", "rate_coverage_gap", id="target-provider"),
        pytest.param(
            _rate_missing({"unrated": {"SAR": [2024]}}),
            "provider",
            "rate_coverage_gap",
            id="target-at-current-prices",
        ),
        pytest.param(_NO_FACET, "currency", "facet_not_available", id="facet-currency"),
        pytest.param(_NO_FACET, "provider", None, id="facet-provider"),
        pytest.param(
            _rate_missing({"unrated": {"KES": [1979]}, "asked": 2023, "accepted": []}),
            "provider",
            None,
            id="native-provider",
        ),
        pytest.param(
            _rate_missing({"unrated": {"SAR": [1979]}, "asked": 2023, "accepted": []}),
            "provider",
            None,
            id="native-riyals-provider",
        ),
        pytest.param(
            NoData(
                reason="rate_coverage_gap",
                message="No data is available for this query.",
                cause=Cause(code="deflator_missing", entities=["country/DEU@2023"]),
                rate_gap={"unrated": {}, "asked": 2023, "accepted": []},
            ),
            "provider",
            None,
            id="deflator-provider",
        ),
    ],
)
def test_a_dataset_refused_as_a_part_lists_the_members_that_can_bring_data(
    rig: Rig, monkeypatch, no_data: NoData, axis: str, code: str | None
):
    """The describe of a definition whose unit cannot be served is a refused part, which has
    no menu. An entity axis lists its members unless none can serve the unit, since another
    can have the source, the rate of its own currency or the deflator this one lacks."""
    described_part = options_module.described_part

    async def refused(*args, **kwargs):
        found = await described_part(*args, **kwargs)
        part = NoDataPart(status="no_data", no_data=no_data)
        resolution = found.resolution.model_copy(update={"parts": [part]})
        return dataclasses.replace(found, resolution=resolution)

    monkeypatch.setattr(options_module, "described_part", refused)
    _stating_riyals(monkeypatch)
    with rig.v2() as v2:
        page = _options(v2, GERMANY_TO_GUATEMALA, axis)

    if code is None:
        assert _page(page)
        return
    assert (page.status_code, page.json()["code"]) == (422, code)
    if no_data is _NO_RIYAL_BASE:
        assert page.json()["cause"] == "rate_missing"
        assert page.json()["params"] == {"base_years": [{"from": 2023, "to": 2023}]}


def test_a_failed_describe_leaves_the_members_listed(rig: Rig, monkeypatch):
    """The describe beside an entity axis only says whether the unit can be served. Without
    it the page may list members no build can serve, so it is partial and no cache keeps it."""

    async def lost(*_args, **_kwargs):
        raise GraphInfraError("the graph did not answer")

    monkeypatch.setattr(described_module, "describe_resolution", lost)
    with rig.v2() as v2:
        plain = _options(v2, GERMANY_TO_GUATEMALA, "provider")
        _stating_riyals(monkeypatch)
        beside = _options(v2, GERMANY_TO_GUATEMALA, "provider")
    assert [item["id"] for item in _page(beside)] == [item["id"] for item in _page(plain)]
    assert (plain.json()["partial"], beside.json()["partial"]) == (False, True)
    assert "no-store" in beside.headers["cache-control"]


def test_a_quarantined_definition_answers_404(rig: Rig):
    rig.datasets.quarantined.add(GERMANY_TO_GUATEMALA.spec_id)
    with rig.v2() as v2:
        refused = _options(v2, GERMANY_TO_GUATEMALA, "provider")
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")
    assert rig.describes == []


@pytest.mark.parametrize(
    ("change", "status"),
    [pytest.param("move", 308, id="moved"), pytest.param("quarantine", 404, id="quarantined")],
)
def test_a_kept_part_never_answers_for_an_id_moved_or_quarantined_since(
    rig: Rig, change: str, status: int
):
    with rig.v2() as v2:
        _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        if change == "move":
            rig.datasets.id_map[GERMANY_TO_GUATEMALA.spec_id] = ANY_DONOR_TO_GUATEMALA.spec_id
        else:
            rig.datasets.quarantined.add(GERMANY_TO_GUATEMALA.spec_id)
        after = v2.get(
            f"/v2/datasets/{GERMANY_TO_GUATEMALA.spec_id}/options",
            params={"axis": _PURPOSE},
            follow_redirects=False,
        )
    assert after.status_code == status
    assert rig.describes == [True]


def test_parts_are_kept_per_generation_and_a_coverage_part_serves_an_ask_without(rig: Rig):
    async def ask(coverage: bool):
        async with bound_search_deps(rig.cell) as deps:
            return await described_part(
                GERMANY_TO_GUATEMALA.spec_id,
                coverage=coverage,
                deps=deps,
                store=rig.datasets,  # type: ignore[arg-type]
            )

    with rig.v2() as v2:
        _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        _page(_options(v2, GERMANY_TO_GUATEMALA, _MODALITY))
        assert v2.portal.call(ask, False).coverage is True
        assert rig.describes == [True]
        rig.generation.advance("g2")
        _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        assert rig.describes == [True, True]
        # The code index lists the family, so an ask without coverage describes with it.
        rig.generation.advance("g3")
        assert v2.portal.call(ask, False).coverage is True
        assert v2.portal.call(ask, True).coverage is True
    assert rig.describes == [True, True, True]


def test_a_part_kept_under_one_release_is_described_again_under_another_of_one_generation(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """Two releases of one generation stamp that serve different views, such as a coverage
    rebuild, share no described part: each option's availability reads the bound release."""
    with rig.v2() as v2:
        _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        assert rig.describes == [True]
        monkeypatch.setattr(described, "served_content_key", lambda: "another-release")
        _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
    assert rig.describes == [True, True]


def test_the_route_is_absent_without_the_search_group(rig: Rig):
    with rig.v2(groups=(RouteGroup.DATASETS,)) as v2:
        missing = _options(v2, GERMANY_TO_GUATEMALA, _PURPOSE)
    assert (missing.status_code, missing.json()["code"]) == (404, "not_found")
    assert rig.describes == []


@pytest.mark.parametrize(
    ("stored", "clears"),
    [
        pytest.param(ANY_DONOR_TO_GUATEMALA, None, id="role-not-stated"),
        pytest.param(OPEN_DONOR_TO_GUATEMALA, ["open_roles.provider"], id="role-open"),
    ],
)
def test_an_entity_item_carries_the_edit_that_picks_it(rig: Rig, stored, clears):
    with rig.v2() as v2:
        donors = _page(_options(v2, stored, "provider"))
    assert [d["id"] for d in donors] == [_DEU, _FRA]
    base = base_definition(stored)
    assert base is not None
    for donor in donors:
        edit = edit_of(donor)
        assert list(_EDIT.iter_errors(edit)) == []
        assert edit == {
            "base": stored.spec_id,
            "set": {"roles": {"provider": [donor["id"]]}},
            **({"clear": clears} if clears else {}),
        }
        _, canonical = edited_definition(
            base, edit, base_id=stored.spec_id, rules=runtime.runtime_rules()
        )
        picked = json.loads(canonical)
        assert picked["roles"]["provider"] == [donor["id"]]
        assert "provider" not in picked.get("open_roles", [])


def test_a_facet_item_and_a_slot_item_bind_their_value(rig: Rig, monkeypatch: pytest.MonkeyPatch):
    """A constraint-slot item carries the route 5 edit that binds the slot to its code, with
    its rows and parent, and the edit keeps the measure and every other slot; a facet item
    carries the one that binds its axis."""
    patch_coverage(
        monkeypatch,
        _ROWS,
        role_names=dict.fromkeys(_MEMBERS, _ROLE_NAMES),
        facet_metadata={
            "crs": FacetMetadata(
                provenance_id=index_provenance(_PROJECT_EDUCATION),
                measurement_method="GrantEquivalent",
                unit="USDollar",
            )
        },
    )
    rig.graph._nodes["USDollar"] = {"label": "US dollar", "type": "Currency"}
    rig.graph._nodes["GrantEquivalent"] = {"label": "Grant equivalent", "type": "Thing"}
    with rig.v2() as v2:
        slot = _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        facets = {
            member: _page(_options(v2, ANY_DONOR_TO_GUATEMALA, axis))
            for axis, member in (
                ("source", "provenance"),
                ("unit", "unit"),
                ("method", "measurement_method"),
            )
        }
    for member, items in facets.items():
        assert items
        for item in items:
            assert edit_of(item) == {
                "base": ANY_DONOR_TO_GUATEMALA.spec_id,
                "set": {"facets": {member: item["id"]}},
            }
    base = base_definition(GERMANY_TO_GUATEMALA)
    assert base is not None
    assert any("parent" in item for item in slot)
    for item in slot:
        edit = edit_of(item)
        assert list(_EDIT.iter_errors(edit)) == []
        assert edit == {
            "base": GERMANY_TO_GUATEMALA.spec_id,
            "set": {"slots": {_PURPOSE: item["id"]}},
        }
        _, canonical = edited_definition(
            base, edit, base_id=GERMANY_TO_GUATEMALA.spec_id, rules=runtime.runtime_rules()
        )
        shape = json.loads(canonical)["shape"]
        assert shape["slots"][_PURPOSE] == item["id"]
        assert {k: v for k, v in shape.items() if k != "slots"} == {
            k: v for k, v in base["shape"].items() if k != "slots"
        }


def test_an_option_with_no_counted_data_carries_no_edit(rig: Rig, monkeypatch: pytest.MonkeyPatch):
    """A slot option the probe left uncounted, and an entity option whose coverage is
    unknown, are listed without an edit, `add` or `remove`, since route 5 would store a
    dataset that may hold no rows."""
    counted = described_module.describe_resolution
    listed = options_module.role_options

    async def uncounted(definition, **asked):
        resolution = await counted(definition, **asked)
        (part,) = resolution.parts
        menus = [
            menu.model_copy(
                update={
                    "options": [
                        o.model_copy(update={"served_rows": None, "served_rows_exact": None})
                        for o in menu.options
                    ]
                }
            )
            for menu in part.spec.resolved.slot_options
        ]
        resolved = part.spec.resolved.model_copy(update={"slot_options": menus})
        spec = part.spec.model_copy(update={"resolved": resolved})
        return resolution.model_copy(update={"parts": [part.model_copy(update={"spec": spec})]})

    async def unknown_coverage(request, deps, **kwargs):
        computed = await listed(request, deps, **kwargs)
        items = [o.model_copy(update={"coverage": None}) for o in computed.options.items]
        options = computed.options.model_copy(update={"items": items})
        return dataclasses.replace(computed, options=options)

    monkeypatch.setattr(described_module, "describe_resolution", uncounted)
    monkeypatch.setattr(options_module, "role_options", unknown_coverage)
    with rig.v2() as v2:
        slot = _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        donors = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, "provider"))
    assert slot and donors
    for item in [*slot, *donors]:
        assert item["edits"] == []


@pytest.mark.parametrize("timed_out", [False, True])
def test_a_counted_option_keeps_its_edit_where_the_place_check_timed_out(
    monkeypatch: pytest.MonkeyPatch, timed_out: bool
) -> None:
    """The dataset names no place. A page built while its place check timed out counts the
    countries alone, so it states no count, and each option it counted can still be picked."""
    stat_vars = (_RELAX_SEX, _RELAX_AGE)
    with admitting("spec1"):
        answered = run(llm=OpenSlotsBindLLM("gender"), **_open_gender_clients(*stat_vars))
    identity = answered.spec.definition.identity.model_dump(mode="json", exclude_none=True)
    stored = stored_definition(identity)
    clients = _open_gender_clients(*stat_vars)
    graph = clients["graph"]
    if timed_out:

        def past_its_bound(self, **_: Any) -> list[str]:
            raise TimeoutError("the read ran past its bound")

        monkeypatch.setattr(ScopeAvailability, "availability_values", past_its_bound)
    generation, llm, cell = FakeGeneration(token="g1"), FailingLLM(), SearchDepsCell()
    cell.set(
        search_deps(
            resolver=make_resolver(graph),
            llm=llm,
            documents=search_documents(),
            generation=generation,
            **clients,
        ),
        request_scope=nullcontext,
    )
    rig = Rig(
        graph,
        clients["materialise_graph"],
        cell,
        generation,
        llm,
        StoredDatasets({stored.spec_id: stored}),
        [],
    )

    with rig.v2() as v2:
        response = _options(v2, stored, "gender")

    assert response.json()["partial"] is timed_out
    items = _page(response)
    assert {item["id"] for item in items} == {"Male", "Female"}
    for item in items:
        assert edit_of(item) == {
            "base": stored.spec_id,
            "set": {"slots": {"gender": item["id"]}},
        }
        assert {"rows", "rows_exact", "coverage"}.isdisjoint(item) is timed_out


_NOWHERE = "country/NOWHERE"
"""An entity no graph node, code index party or membership group names."""


def test_an_option_route_5_would_refuse_carries_no_edit_and_a_page_reads_types_once(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """Route 7 checks each edit as route 5 checks it (`edit_checks.checked_edit`): a slot
    code the code index lacks and an entity the graph has no node for are listed with no
    edit, `add` or `remove`, and an entity page reads `typeOf` in one batch."""
    counted = described_module.describe_resolution
    listed = options_module.role_options

    async def unindexed(definition, **asked):
        resolution = await counted(definition, **asked)
        (part,) = resolution.parts
        menus = []
        for menu in part.spec.resolved.slot_options:
            first = menu.options[0]
            value = first.value.model_copy(
                update={"ref": first.value.ref.model_copy(update={"ref": "CRSPurposeCode0"})}
            )
            menus.append(
                menu.model_copy(
                    update={"options": [*menu.options, first.model_copy(update={"value": value})]}
                )
            )
        resolved = part.spec.resolved.model_copy(update={"slot_options": menus})
        spec = part.spec.model_copy(update={"resolved": resolved})
        return resolution.model_copy(update={"parts": [part.model_copy(update={"spec": spec})]})

    async def nowhere(request, deps, **kwargs):
        computed = await listed(request, deps, **kwargs)
        first = computed.options.items[0]
        value = first.value.model_copy(
            update={"ref": first.value.ref.model_copy(update={"ref": _NOWHERE})}
        )
        items = [*computed.options.items, first.model_copy(update={"value": value})]
        options = computed.options.model_copy(update={"items": items})
        return dataclasses.replace(computed, options=options)

    reads: list[list[str]] = []
    arcs = rig.graph.node_arcs_many

    def recorded(dcids, *, properties, deadline=None):
        if list(properties) == ["typeOf"]:
            reads.append(list(dcids))
        return arcs(dcids, properties=properties, deadline=deadline)

    monkeypatch.setattr(described_module, "describe_resolution", unindexed)
    monkeypatch.setattr(options_module, "role_options", nowhere)
    monkeypatch.setattr(rig.graph, "node_arcs_many", recorded)
    with rig.v2() as v2:
        slot = _page(_options(v2, GERMANY_TO_GUATEMALA, _PURPOSE))
        reads.clear()
        donors = _page(_options(v2, ANY_DONOR_TO_GUATEMALA, "provider"))
    (unindexed_code,) = [item for item in slot if item["id"] == "CRSPurposeCode0"]
    assert unindexed_code["edits"] == []
    assert all(item["edits"] for item in slot if item is not unindexed_code)
    (unknown,) = [item for item in donors if item["id"] == _NOWHERE]
    assert unknown["edits"] == []
    assert all(changes(item) == ["set", "add"] for item in donors if item is not unknown)
    assert len(reads) == 1


_CONVERSION = UnitConversion(
    currencies=[
        ConversionCurrency(
            code="EUR",
            noun="euros",
            current_years=TimeWindow(start_year=2015, end_year=2022),
            current_shown=TimeWindow(start_year=2015, end_year=2022),
            constant_years=TimeWindow(start_year=2016, end_year=2022),
            constant_shown=TimeWindow(start_year=2016, end_year=2022),
            base_year_min=2019,
            base_year_max=2021,
            base_years=[2019, 2020, 2021],
        ),
        ConversionCurrency(
            code="GTQ",
            noun="Guatemalan quetzales",
            current_years=TimeWindow(start_year=2015, end_year=2022),
            current_shown=TimeWindow(start_year=2015, end_year=2022),
            constant_years=None,
            base_year_min=None,
            base_year_max=None,
        ),
    ],
    default_base_year=2022,
    role_currencies={"destination": "GTQ"},
)


@pytest.fixture
def converting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Describes state `_CONVERSION` as their part's unit conversion. The fixture binds no
    conversion tables, so its describes state none."""
    counted = described_module.describe_resolution

    async def converted(definition, **asked):
        resolution = await counted(definition, **asked)
        (part,) = resolution.parts
        resolved = part.spec.resolved.model_copy(update={"unit_conversion": _CONVERSION})
        spec = part.spec.model_copy(update={"resolved": resolved})
        return resolution.model_copy(update={"parts": [part.model_copy(update={"spec": spec})]})

    monkeypatch.setattr(described_module, "describe_resolution", converted)


def _applied_unit(stored: StoredDefinition, edit: dict[str, Any]) -> dict[str, Any]:
    """The unit the definition route 5 stores for `edit` of `stored` states."""
    assert list(_EDIT.iter_errors(edit)) == []
    base = base_definition(stored)
    assert base is not None
    _, canonical = edited_definition(
        base, edit, base_id=stored.spec_id, rules=runtime.runtime_rules()
    )
    return json.loads(canonical)["unit"]


@pytest.mark.usefixtures("converting")
def test_currencies_list_the_unit_conversion_with_the_edits_that_state_each(rig: Rig):
    with rig.v2() as v2:
        listed = _options(v2, GERMANY_TO_GUATEMALA, "currency")
        assert {item["kind"] for item in listed.json()["items"]} == {"currency"}
        currencies = _page(listed)
    offers = [(c["id"], offer) for c in currencies for offer in c.pop("edits")]
    # The default base year, 2022, lies past EUR's base years and completes to the last.
    assert currencies == [
        {
            "id": "EUR",
            "label": "euros",
            "current": {"coverage": {"from": 2015, "to": 2022}, "active": False},
            "constant": {
                "coverage": {"from": 2016, "to": 2022},
                "base_years": [{"from": 2019, "to": 2021}],
                "base_year": 2021,
                "active": False,
            },
        },
        {
            "id": "GTQ",
            "label": "Guatemalan quetzales",
            "roles": ["recipient"],
            "current": {"coverage": {"from": 2015, "to": 2022}, "active": False},
        },
    ]
    assert [
        (code, e["label"], e["change"], e["prices"], _applied_unit(GERMANY_TO_GUATEMALA, e["edit"]))
        for code, e in offers
    ] == [
        ("EUR", "Current euros", "set", "current", {"currency": "EUR", "prices": "current"}),
        (
            "EUR",
            "Constant 2021 euros",
            "set",
            "constant",
            {"currency": "EUR", "prices": "constant", "base_year": 2021},
        ),
        (
            "GTQ",
            "Current Guatemalan quetzales",
            "set",
            "current",
            {"currency": "GTQ", "prices": "current"},
        ),
    ]
    assert rig.llm.calls == []


@pytest.mark.usefixtures("converting")
def test_a_currencys_base_years_each_carry_the_edit_that_states_it(rig: Rig):
    with rig.v2() as v2:
        listed = _options(v2, GERMANY_TO_GUATEMALA, "base_year", currency="EUR")
        assert {item["kind"] for item in listed.json()["items"]} == {"base_year"}
        years = _page(listed)
        none = _page(_options(v2, GERMANY_TO_GUATEMALA, "base_year", currency="GTQ"))
        first = _options(v2, GERMANY_TO_GUATEMALA, "base_year", currency="EUR", page_size=1)
        token = first.json()["next_page_token"]
        followed = _options(
            v2, GERMANY_TO_GUATEMALA, "base_year", currency="EUR", page_size=1, page_token=token
        )
        other = _options(v2, GERMANY_TO_GUATEMALA, "base_year", currency="GTQ", page_token=token)
    assert [(y["id"], y["label"], y["active"]) for y in years] == [
        (str(y), str(y), False) for y in (2019, 2020, 2021)
    ]
    assert [[(e["label"], e["prices"]) for e in y["edits"]] for y in years] == [
        [(f"Constant {year} euros", "constant")] for year in (2019, 2020, 2021)
    ]
    assert [_applied_unit(GERMANY_TO_GUATEMALA, edit_of(y)) for y in years] == [
        {"currency": "EUR", "prices": "constant", "base_year": year} for year in (2019, 2020, 2021)
    ]
    assert none == []
    assert _page(followed) == years[1:2]
    assert (other.status_code, other.json()["parameter"]) == (400, "page_token")


@pytest.mark.parametrize(
    ("role", "params"),
    [
        pytest.param("base_year", {}, id="base-year-without-currency"),
        pytest.param("base_year", {"currency": "JPY"}, id="currency-not-converted"),
        pytest.param("currency", {"currency": "EUR"}, id="currency-beside-another-role"),
        pytest.param(_PURPOSE, {"currency": "EUR"}, id="currency-beside-a-slot"),
    ],
)
@pytest.mark.usefixtures("converting")
def test_a_currency_the_role_cannot_take_answers_400(rig: Rig, role, params):
    with rig.v2() as v2:
        refused = _options(v2, GERMANY_TO_GUATEMALA, role, **params)
    problem = refused.json()
    assert (refused.status_code, problem["code"], problem["parameter"]) == (
        400,
        "request_invalid",
        "currency",
    )


@pytest.mark.parametrize(
    ("unit", "served", "active", "base_year"),
    [
        pytest.param(
            {"currency": "EUR", "prices": "constant", "base_year": 2020},
            None,
            ("EUR", "constant"),
            "2020",
            id="constant-euros",
        ),
        pytest.param(
            {"currency": "EUR", "prices": "current"},
            None,
            ("EUR", "current"),
            None,
            id="current-euros",
        ),
        pytest.param(
            {"currency": {"role": "recipient"}, "prices": "current"},
            ("EUR", "current"),
            ("GTQ", "current"),
            None,
            id="recipient-currency-over-the-facet",
        ),
        pytest.param(None, ("EUR", "current"), ("EUR", "current"), None, id="served-current"),
        pytest.param(None, ("EUR", "constant"), ("EUR", "constant"), None, id="served-constant"),
        pytest.param(None, ("GTQ", "constant"), None, None, id="served-unconverted-basis"),
    ],
)
@pytest.mark.usefixtures("converting")
def test_the_unit_the_definition_states_is_active(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, unit, served, active, base_year
):
    """The unit in force is the one the definition states, a role's currency read as the
    conversion's code for that role whatever the unit facet's currency, and where the
    definition states none, the unit facet's currency at the price basis the part serves
    (`served`). A natively served constant-price unit states no base year a request names."""

    # The fixture binds no conversion tables, so the part is described from the definition
    # with no unit, and the route reads the unit from the definition it is handed.
    async def stating(*args: Any, **kwargs: Any) -> described.DescribedPart:
        part = await described_part(*args, **kwargs)
        assert part.definition is not None
        definition = {k: v for k, v in part.definition.items() if k != "unit"}
        if served is not None:
            code, prices = served
            facet = ResolvedFacet(basis="bound", ref=f"Currency{code}", label=code, currency=code)
            resolved = part.part.spec.resolved
            resolved = resolved.model_copy(
                update={
                    "facets": dict(resolved.facets) | {"unit": facet},
                    "price_bases": [PriceBasisRoute(prices=prices, via="served")],
                }
            )
            spec = part.part.spec.model_copy(update={"resolved": resolved})
            parts = [part.part.model_copy(update={"spec": spec})]
            part = dataclasses.replace(
                part, resolution=part.resolution.model_copy(update={"parts": parts})
            )
        return dataclasses.replace(part, definition=definition | ({"unit": unit} if unit else {}))

    monkeypatch.setattr(options_module, "described_part", stating)
    with rig.v2() as v2:
        currencies = _page(_options(v2, GERMANY_TO_GUATEMALA, "currency"))
        years = _page(_options(v2, GERMANY_TO_GUATEMALA, "base_year", currency="EUR"))
    marked = [
        (c["id"], prices)
        for c in currencies
        for prices in ("current", "constant")
        if c.get(prices, {}).get("active")
    ]
    assert marked == ([active] if active else [])
    assert [y["id"] for y in years if y["active"]] == ([base_year] if base_year else [])
    # The base year the definition states has no edit, since route 5 refuses no change.
    assert all(bool(y["edits"]) != y["active"] for y in years)


def test_a_dataset_with_no_unit_conversion_lists_no_currency(rig: Rig):
    with rig.v2() as v2:
        assert _page(_options(v2, GERMANY_TO_GUATEMALA, "currency")) == []


@pytest.mark.parametrize(
    ("current", "constant", "offered"),
    [
        (TimeWindow(start_year=2015, end_year=2022), None, ["current"]),
        (TimeWindow(start_year=2015, end_year=None), None, []),
        (None, TimeWindow(start_year=None, end_year=2022), []),
        (None, TimeWindow(start_year=2016, end_year=2022), ["constant"]),
    ],
    ids=["closed-current", "open-current", "open-constant", "closed-constant"],
)
def test_a_price_basis_whose_years_lack_a_bound_is_not_offered(current, constant, offered):
    """`ConversionPrices.coverage` states both years, so a price basis whose conversion
    window lacks either is left off its currency item."""
    euros = _CONVERSION.currencies[0].model_copy(
        update={"current_shown": current, "constant_shown": constant}
    )
    conversion = _CONVERSION.model_copy(update={"currencies": [euros]})
    (item,) = currency_items(conversion, base_id=GERMANY_TO_GUATEMALA.spec_id, base=None)
    assert [prices for prices in ("current", "constant") if prices in item] == offered
    for prices in offered:
        assert set(item[prices]["coverage"]) == {"from", "to"}


def test_the_unit_a_base_states_has_no_edit():
    base = base_definition(GERMANY_TO_GUATEMALA)
    assert base is not None
    stating = base | {"unit": {"currency": "EUR", "prices": "current"}}
    with edit_checks.unchecked():
        (euros, quetzales) = currency_items(
            _CONVERSION, base_id=GERMANY_TO_GUATEMALA.spec_id, base=stating
        )
    assert [e["prices"] for e in euros["edits"]] == ["constant"]
    assert [e["prices"] for e in quetzales["edits"]] == ["current"]


_GAPPED = _CONVERSION.model_copy(
    update={
        "currencies": [
            _CONVERSION.currencies[0].model_copy(
                update={
                    "current_shown": TimeWindow(start_year=2017, end_year=2020),
                    "constant_shown": TimeWindow(start_year=2018, end_year=2022),
                    "current_unrated": [2015, 2016, 2021],
                    "constant_unrated": [2017],
                }
            )
        ]
    }
)


@pytest.mark.parametrize(
    ("window", "sets"),
    [
        (None, {}),
        ({"kind": "all"}, {}),
        ({"kind": "range", "from": 2015}, {}),
        ({"kind": "range", "from": 2015, "include": ["partial"]}, {"include": ["partial"]}),
        ({"kind": "latest"}, None),
    ],
    ids=["unstated", "all", "range", "range-including-partial", "latest"],
)
def test_the_edit_of_a_currency_without_every_rate_states_the_years_that_convert(window, sets):
    """A build refuses a year without a rate, so an edit of the unit alone would store a
    dataset no build serves. A latest window has no range to state, so it has no edit."""
    base = dict(base_definition(GERMANY_TO_GUATEMALA) or {})
    base.pop("window", None)
    base |= {"window": window} if window else {}
    spec_id = GERMANY_TO_GUATEMALA.spec_id
    with edit_checks.unchecked():
        (euros,) = currency_items(_GAPPED, base_id=spec_id, base=base)
        years = base_year_items(_GAPPED, "EUR", base_id=spec_id, base=base)

    def window_of(first: int, last: int) -> dict[str, Any] | None:
        return None if sets is None else {"kind": "range", "from": first, "to": last} | sets

    def stated(item: dict[str, Any], prices: str) -> dict[str, Any] | None:
        edit = edit_of(item, prices=prices)
        return None if edit is None else edit["set"]["window"]

    assert euros["current"]["years_without_rate"] == [
        {"from": 2015, "to": 2016},
        {"from": 2021, "to": 2021},
    ]
    assert euros["constant"]["years_without_rate"] == [{"from": 2017, "to": 2017}]
    assert stated(euros, "current") == window_of(2017, 2020)
    assert [stated(item, "constant") for item in (euros, *years)] == [window_of(2018, 2022)] * 4


def test_the_base_years_of_a_currency_with_a_gap_are_every_one_that_converts():
    """Euros lack a rate in 2020 and in the default year, 2022. The menu lists the years on
    either side, the offer spans the same years, and it takes the latest before the default."""
    gapped = _CONVERSION.model_copy(
        update={
            "currencies": [
                _CONVERSION.currencies[0].model_copy(
                    update={"base_years": [2018, 2019, 2021, 2023, 2024], "base_year_max": 2024}
                )
            ]
        }
    )
    base = base_definition(GERMANY_TO_GUATEMALA)
    spec_id = GERMANY_TO_GUATEMALA.spec_id
    with edit_checks.unchecked():
        (euros,) = currency_items(gapped, base_id=spec_id, base=base)
        years = base_year_items(gapped, "EUR", base_id=spec_id, base=base)
    offer = euros["constant"]
    assert offer["base_year"] == 2021
    assert offer["base_years"] == [
        {"from": 2018, "to": 2019},
        {"from": 2021, "to": 2021},
        {"from": 2023, "to": 2024},
    ]
    assert edit_of(euros, prices="constant")["set"]["unit"]["base_year"] == 2021
    assert [item["id"] for item in years] == ["2018", "2019", "2021", "2023", "2024"]


def test_a_currency_with_every_rate_edits_the_unit_alone():
    base = base_definition(GERMANY_TO_GUATEMALA)
    with edit_checks.unchecked():
        items = currency_items(_CONVERSION, base_id=GERMANY_TO_GUATEMALA.spec_id, base=base)
    offers = [(item[offer["prices"]], offer["edit"]) for item in items for offer in item["edits"]]
    assert [(list(edit["set"]), "years_without_rate" in basis) for basis, edit in offers] == [
        (["unit"], False)
    ] * 3
