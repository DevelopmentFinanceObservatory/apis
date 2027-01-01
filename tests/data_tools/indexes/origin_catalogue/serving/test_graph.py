"""`OriginGraphClient`: routing by dcid, admission, the domain filter, the
withheld read, table-backed presence, and the catalogue it reads per call."""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest

from dfo_apis.search.models.terms.identity import IdentityBindingValue
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.retrieval.plans.facet_policy import read_declared_policies
from dfo_data_tools.datacommons.graph.client import (
    GraphClient,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.arcs import (
    parse_arcs,
)
from dfo_data_tools.datacommons.graph.wire.facets import (
    FacetDefaultPolicy,
)
from dfo_data_tools.datacommons.graph.wire.records import (
    ArcSubject,
    ArcSubjectPage,
    SubjectPage,
)
from dfo_data_tools.indexes.binding.catalogue import (
    CatalogueNotBound,
    bound_catalogue,
    pinned_reads,
    recording_un_blocked_places,
    unit_held_reads,
    unit_lifted_reads,
)
from dfo_data_tools.indexes.binding.release import ReleaseNotBound, bound_release, current_release
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    STALE_AFTER,
    Catalogue,
    CatalogueSnapshot,
    ProvenanceRow,
    SourceRef,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph import (
    OriginGraphClient,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    DUPLICATE_LONE_NODE_READS_ENV,
    UN_DUPLICATE_LONE_NODE_READS_ENV,
    build_graph_client,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import (
    UnGeneration,
    is_un_dcid,
)
from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import (
    UnitRefHold,
)
from dfo_data_tools.indexes.origin_catalogue.tables import (
    frozen_arcs,
)
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    EMPTY_ARC_TABLES,
    ArcTables,
    WalkPage,
    WalkPages,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import (
    BASE,
    DFO,
    UN_SYSTEM,
)
from dfo_data_tools.indexes.origin_catalogue.tables.schema import WalkRequest
from dfo_data_tools.indexes.origin_catalogue.tables.topic_walk import walk_topics
from dfo_data_tools.indexes.statvar_members.enumerate import (
    enumerate_resolved,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    DEFAULT_MEMBER_CAP,
    MultiValuedConstraint,
    candidate_properties,
)
from dfo_data_tools.indexes.statvar_members.types import EMPTY_READINGS, FiveTuple
from dfo_data_tools.materialise.reads.arc_memo import MemoGraphReader
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.publication.jobs import Ingestion
from search.engine.region.definition_request import identity_unit_held_reads
from tests.data_tools.datacommons.graph.lone_name_mixer import wire_nodes
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    restrictive_catalogue,
    un_mirror,
    un_variable,
)
from tests.data_tools.indexes.origin_catalogue.support import build_arc_tables
from tests.data_tools.release.support import origin_release

OURS_HOST = "graph.example.org"
UN_HOST = "un.example.org"

_CRS = "provenance/OECDCreditorReportingSystem"
_WDI = "dc/base/WorldDevelopmentIndicators"
_CENSUS = "dc/base/USCensusPEP"
_UN_WHO = "undata/p/WHO"
_UN_UNKNOWN = "undata/p/NOT_REGISTERED"

_POPULATION = "Count_Person"
_DROPPED = "dfo/dropped"
_GDP = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
_CRS_VARIABLE = "Amount_FinancialFlow_Gross_Disbursement_Nominal_ODA"
UN_MORTALITY = "undata/who/MORT_U5_RATE"
_UN_AGE = "undataAge"
_UN_SERIES = "undata/who/SERIES-MORT_U5_RATE"
_UN_MORTALITY_FEMALE = "undata/who/MORT_U5_RATE.SEX--F"
_UN_SEX = "undataSex"
_UN_FEMALE = "undata/SEX-F"
_UN_TOPIC = "undata/topic/who/MORT_U5_RATE"
_UN_AID = "undata/who/ODA_1_3"
_UN_AID_SERIES = "undata/who/SERIES-ODA_1_3"
_UN_UNIT = "undata/UNIT_MEASURE-PT"

_UN_TABLES = un_mirror(
    {
        UN_MORTALITY: un_variable(_UN_SERIES, name="Under-five mortality"),
        _UN_MORTALITY_FEMALE: un_variable(
            _UN_SERIES,
            name="Under-five mortality [Sex=Female]",
            constraints={_UN_SEX: ("Sex", _UN_FEMALE, "Female")},
        ),
    },
    excluded={_UN_AID: _UN_AID_SERIES},
    topics={_UN_TOPIC: (UN_MORTALITY, _UN_MORTALITY_FEMALE)},
    superseded_by=_CRS,
)

_MEMBER_PROVENANCE = "dc/base/Schema"
"""The provenance every `<-typeOf` member the fake graph serves is declared by."""

_OUR_TOPIC = "dc/topic/Economy"
_UNLISTED = "Count_Person_Female"
_HOUSEHOLDS = "Count_Household"
_RECIPIENT = "financingRecipient"
_FLOW = "FinancialFlow"
_AMOUNT = "amount"
_STATVAR = {"dcid": "StatisticalVariable", "name": "StatisticalVariable", "types": ["Class"]}

_CRS_ARCS = {
    "typeOf": {"nodes": [_STATVAR, _STATVAR]},
    "name": {"nodes": [{"value": "Gross ODA disbursements"}]},
    "constraintProperties": {
        "nodes": [
            {"dcid": _RECIPIENT, "name": "Financing recipient", "types": ["Property"]},
            {"dcid": "sourceIndicatorCode", "types": ["Property"]},
        ]
    },
    "observationProperties": {"nodes": [{"dcid": _RECIPIENT, "types": ["Property"]}]},
    "populationType": {"nodes": [{"dcid": _FLOW, "name": "Financial flow"}]},
    "measuredProperty": {"nodes": [{"dcid": _AMOUNT, "types": ["Property", "Thing"]}]},
    "measurementDenominator": {"nodes": [{"dcid": _HOUSEHOLDS}]},
    "statType": {"nodes": [{"dcid": "measuredValue", "types": ["Property"]}]},
}
"""DFO's CRS variable: two `typeOf` arcs a redeclaring import repeats, an import-added
constraint property and a denominator."""

_ARCS = build_arc_tables(
    dfo={_CRS_VARIABLE: _CRS_ARCS, _DROPPED: None},
    base={
        _GDP: {
            "typeOf": {"nodes": [_STATVAR]},
            "name": {"nodes": [{"value": "GDP"}, {"value": "Gross domestic product"}]},
            "alternateName": {"nodes": [{"value": "Economic output"}]},
        },
        _POPULATION: None,
    },
    schema={
        _HOUSEHOLDS: {"typeOf": {"nodes": [_STATVAR]}},
        _RECIPIENT: {
            "name": {"nodes": [{"value": "Financing recipient"}]},
            "rangeIncludes": {"nodes": [{"dcid": "Country", "types": ["Class"]}]},
        },
        "Country": {"subClassOf": {"nodes": [{"dcid": "Place", "types": ["Class"]}]}},
        "Place": {},
    },
)
"""DFO's CRS variable (`_CRS_ARCS`); GDP's names; the population variable held empty; and the
schema the CRS variable's role and denominator depend on."""

_URLS = {
    _CRS: "https://data-explorer.oecd.org/crs",
    _WDI: "https://datatopics.worldbank.org/wdi",
    _CENSUS: "https://www.census.gov/pep",
    _UN_WHO: "https://data.who.int/gho",
    _UN_UNKNOWN: "https://example.org/unknown",
}


def _row(provenance_id: str, origin, *, segment: str | None = None) -> ProvenanceRow:
    return ProvenanceRow(
        id=provenance_id,
        data_commons=origin,
        source=SourceRef(ref=provenance_id, label=provenance_id),
        name=provenance_id,
        url=_URLS[provenance_id],
        segment=segment,
    )


def origin_catalogue(
    *,
    un_system_enabled: bool = True,
    build_id: str = "build-a",
    un_blocked_places: tuple[str, ...] = (),
    overlaps: tuple[str, ...] = (),
    arcs: ArcTables = EMPTY_ARC_TABLES,
) -> CatalogueSnapshot:
    """Admits CRS (DFO), WDI (base) and WHO (UN). The US Census provenance is not admitted.
    `_GDP` holds data at KEN; KEN and USA are scan places, `geoId/06` is not. `overlaps` are
    base variables DFO also holds. The UN tables hold `_UN_MORTALITY`, its by-sex variant
    and a topic reaching both, and exclude `_UN_AID`. The topic table holds `_OUR_TOPIC`.
    `arcs` are the arc tables, none by default."""
    return restrictive_catalogue(
        provenances=[_row(_CRS, DFO), _row(_WDI, BASE), _row(_UN_WHO, UN_SYSTEM, segment="who")],
        dfo_variables=[_CRS_VARIABLE, *overlaps],
        base_variables={_GDP: ([_WDI], ["country/KEN"]), _POPULATION: ([_WDI], ["country/USA"])},
        topics={_OUR_TOPIC: (_GDP, _POPULATION, _UNLISTED)},
        scan_places=["country/KEN", "country/USA"],
        un_blocked_places=un_blocked_places,
        un_mirror=_UN_TABLES,
        arcs=arcs,
        un_system_enabled=un_system_enabled,
        build_id=build_id,
    )


@dataclass
class Graph:
    """Both deployments behind one mock transport, told apart by host.

    `labels` answers node reads; `facets` maps `(variable, entity)` to provenance ids, one facet
    each, whose unit `units` gives by provenance, none by default. Our mixer honours
    `filter.domains` as the real one does, by hostname suffix. A GET naming a place in
    `refused` gets the UN front door's 403 refusal page, as the real one does for some
    places.
    """

    labels: dict[str, str] = field(default_factory=dict)
    facets: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)
    threads: list[tuple[str, str]] = field(default_factory=list)
    refused: set[str] = field(default_factory=set)
    un_observation_status: int = 200
    on_request: Callable[[httpx.Request], None] | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.threads.append((request.url.host, threading.current_thread().name))
        if self.on_request is not None:
            self.on_request(request)
        if request.url.path.endswith("/v2/resolve"):
            return httpx.Response(200, json={"entities": []})
        if (
            request.url.host == UN_HOST
            and request.url.path.endswith("/v2/observation")
            and self.un_observation_status != 200
        ):
            return httpx.Response(self.un_observation_status, json={"error": "unavailable"})
        if request.method == "GET" and self.refused & set(
            request.url.params.get_list("entity.dcids")
        ):
            return httpx.Response(
                403,
                text="<!doctype html><title>403</title>403 Forbidden",
                headers={"content-type": "text/html; charset=UTF-8"},
            )
        if request.url.path.endswith("/v2/node"):
            payload = json.loads(request.content)
            return httpx.Response(200, json=self._node(payload["nodes"], payload["property"]))
        return httpx.Response(200, json=self._observation(request))

    def _node(self, nodes: list[str], prop: str) -> dict:
        data: dict = {}
        for dcid in nodes:
            label = self.labels.get(dcid)
            if label is None:
                data[dcid] = {}
                continue
            name = {"nodes": [{"value": label}]}
            if prop == "->*":
                data[dcid] = {"arcs": {"name": name, "rangeIncludes": {"nodes": [{"dcid": "C"}]}}}
            elif prop == "<-typeOf":
                member = {
                    "dcid": f"{dcid}/member",
                    "name": f"{label} member",
                    "types": [dcid],
                    "provenanceId": _MEMBER_PROVENANCE,
                }
                data[dcid] = {"arcs": {"typeOf": {"nodes": [member]}}}
            else:
                data[dcid] = {"arcs": {"name": name}}
        return {"data": data}

    def _observation(self, request: httpx.Request) -> dict:
        if request.method == "POST":
            payload = json.loads(request.content)
            variables = payload["variable"]["dcids"]
            entities = payload["entity"]["dcids"]
            select = payload["select"]
            domains = payload.get("filter", {}).get("domains")
        else:
            params = request.url.params
            variables = params.get_list("variable.dcids")
            entities = params.get_list("entity.dcids")
            select = params.get_list("select")
            domains = params.get_list("filter.domains") or None
        by_variable: dict = {}
        facet_map: dict = {}
        for variable in variables:
            by_entity: dict = {}
            for entity in entities:
                held = [
                    pid
                    for pid in self.facets.get((variable, entity), [])
                    if "facet" not in select
                    or domains is None
                    or any(httpx.URL(_URLS[pid]).host.endswith(domain) for domain in domains)
                ]
                if not held:
                    continue
                if "facet" not in select:
                    by_entity[entity] = {}
                    continue
                blocks = []
                for pid in held:
                    facet_map[pid] = {"provenanceId": pid} | (
                        {"unit": self.units[pid]} if pid in self.units else {}
                    )
                    blocks.append({"facetId": pid, "obsCount": 1})
                by_entity[entity] = {"orderedFacets": blocks}
            if by_entity:
                by_variable[variable] = {"byEntity": by_entity}
        return {"byVariable": by_variable, "facets": facet_map}

    def on(self, host: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.host == host]

    def observation_requests(self, host: str) -> list[httpx.Request]:
        return [r for r in self.on(host) if r.url.path.endswith("/v2/observation")]

    def dcids_sent(self, host: str) -> list[str]:
        sent: list[str] = []
        for request in self.on(host):
            if request.method == "POST":
                payload = json.loads(request.content)
                sent.extend(wire_nodes(payload) if "nodes" in payload else [])
                sent.extend(payload.get("variable", {}).get("dcids", []))
            else:
                sent.extend(request.url.params.get_list("variable.dcids"))
        return sent


def origin_graph_client(
    graph: Graph, *, today: Callable[[], date] | None = None, un_budget: int = 7_000
) -> OriginGraphClient:
    transport = httpx.MockTransport(graph.handler)
    return OriginGraphClient(
        ours=GraphClient(
            base_url=f"https://{OURS_HOST}/core/api",
            token="secret",
            transport=transport,
            generation=FakeGeneration(token="rev-1"),
            obs_cache_size=64,
        ),
        un=GraphClient(
            base_url=f"https://{UN_HOST}/core/api",
            transport=transport,
            generation=UnGeneration(today=today),
            observation_get_url_budget_bytes=un_budget,
            obs_cache_size=64,
        ),
    )


@pytest.fixture
def graph() -> Graph:
    return Graph(
        labels={
            "country/KEN": "Kenya",
            "country/USA": "United States",
            UN_MORTALITY: "Under-five mortality",
            _UN_AGE: "Age",
            "C": "Age group",
        },
        facets={
            (_POPULATION, "country/KEN"): [_CRS, _WDI, _CENSUS],
            (_POPULATION, "country/USA"): [_WDI, _CENSUS],
            (_POPULATION, "geoId/06"): [_CENSUS],
            (_GDP, "geoId/06"): [_WDI],
            (_GDP, "geoId/08"): [_CENSUS],
            (_CRS_VARIABLE, "country/KEN"): [_CRS],
            (UN_MORTALITY, "country/KEN"): [_UN_WHO, _UN_UNKNOWN],
            (UN_MORTALITY, "country/USA"): [_UN_UNKNOWN],
        },
    )


@pytest.fixture
def released_crs() -> Iterator[None]:
    """Binds a release holding DFO's CRS variable with `_CRS_ARCS`, the arcs the catalogue's
    DFO table holds for it, as a release and a catalogue build of one import do."""
    with bound_release(origin_release({_CRS_VARIABLE: _CRS_ARCS})):
        yield


@pytest.fixture
def client(graph: Graph) -> Iterator[OriginGraphClient]:
    with origin_graph_client(graph) as origin:
        yield origin


def _providers(facets: dict[str, list]) -> dict[str, list[str | None]]:
    return {entity: [f.provenance_id for f in listed] for entity, listed in facets.items()}


# -- routing --


@pytest.mark.parametrize(
    ("dcid", "expected"),
    [
        (UN_MORTALITY, True),
        ("undata/p/WHO", True),
        (_UN_AGE, True),
        ("undataCoo", True),
        ("undatabase", False),
        (_POPULATION, False),
        ("dc/base/UN_SDG", False),
        ("country/KEN", False),
    ],
)
def test_un_dcids_are_undata_nodes_and_undata_properties(dcid: str, expected: bool) -> None:
    assert is_un_dcid(dcid) is expected


def test_batch_reads_split_by_origin_and_merge_in_first_occurrence_order(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    labels = client.node_labels_batch(
        [UN_MORTALITY, "country/KEN", _UN_AGE, "country/USA", UN_MORTALITY]
    )

    assert list(labels) == [UN_MORTALITY, "country/KEN", _UN_AGE, "country/USA"]
    assert graph.dcids_sent(OURS_HOST) == ["country/KEN", "country/USA"]
    # The UN tables name the variable, and no arc of theirs names `undataAge`.
    assert graph.dcids_sent(UN_HOST) == [_UN_AGE]


def test_node_arcs_many_and_names_keep_every_requested_dcid_in_order(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    names = client.node_names_many(["country/USA", _UN_AGE, "country/KEN"])
    arcs = client.node_arcs_many([_UN_AGE, "country/KEN"], properties=["name"])

    assert names == {
        "country/USA": ("United States",),
        _UN_AGE: ("Age",),
        "country/KEN": ("Kenya",),
    }
    assert list(names) == ["country/USA", _UN_AGE, "country/KEN"]
    assert arcs == {_UN_AGE: {"name": ("Age",)}, "country/KEN": {"name": ("Kenya",)}}


@pytest.mark.parametrize("batched", [False, True], ids=["one", "many"])
@pytest.mark.parametrize(
    ("lead", "host", "name"),
    [
        pytest.param("country/KEN", OURS_HOST, "Kenya member", id="ours"),
        pytest.param(_UN_AGE, UN_HOST, "Age member", id="un_lead"),
    ],
)
def test_arc_subject_reads_go_to_the_backend_their_names_need(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    batched: bool,
    lead: str,
    host: str,
    name: str,
) -> None:
    """The catalogue's tables hold no subject names or provenances, so each read is live."""
    bind_catalogue(origin_catalogue())
    expected = ArcSubject(dcid=f"{lead}/member", names=(name,), provenances=(_MEMBER_PROVENANCE,))

    if batched:
        read = client.node_arc_subjects_many([lead], property="typeOf", max_results=5)
        assert read == {lead: ((expected,), "complete")}
    else:
        page = client.node_arc_subjects(lead, property="typeOf", max_results=5)
        assert page == ArcSubjectPage(subjects=(expected,), truncated=False)
    assert graph.dcids_sent(host) == [lead]
    assert [request.url.host for request in graph.requests] == [host]


def test_enum_members_route_on_the_property(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    assert client.enum_members(_UN_AGE) == ["C/member"]
    assert graph.on(OURS_HOST) == []


def test_reads_that_never_carry_un_dcids_go_to_our_mixer(
    graph: Graph, client: OriginGraphClient
) -> None:
    client.post("/v2/node", {"nodes": ["country/KEN"], "property": "->name"})
    client.resolve_by_arc(["Kenya"], arc="<-description->dcid")

    assert len(graph.on(OURS_HOST)) == 2
    assert graph.on(UN_HOST) == []


_UN_DEBT_SERIES = "undata/sdg/SERIES-DT_DOD_DECT_GN_ZS"


@pytest.mark.parametrize(
    "filters",
    [
        pytest.param(
            {"populationType": _UN_DEBT_SERIES, "statType": "measuredValue"}, id="un_value_first"
        ),
        pytest.param(
            {"statType": "measuredValue", "populationType": _UN_DEBT_SERIES}, id="un_value_last"
        ),
        pytest.param({"statType": "measuredValue", _UN_AGE: "Years15To24"}, id="un_filter_key"),
    ],
)
def test_a_reverse_read_filtered_on_a_un_name_goes_to_the_un(
    graph: Graph, client: OriginGraphClient, filters: dict[str, str]
) -> None:
    client.node_subjects("value", property="measuredProperty", filters=filters, max_results=10)

    assert len(graph.on(UN_HOST)) == 1
    assert graph.on(OURS_HOST) == []


def test_a_reverse_read_naming_no_un_node_goes_to_our_mixer(
    graph: Graph, client: OriginGraphClient
) -> None:
    client.node_subjects(
        "count",
        property="measuredProperty",
        filters={"populationType": "Person", "statType": "measuredValue"},
        max_results=10,
    )
    client.node_subjects("count", property="measuredProperty", max_results=10)

    assert len(graph.on(OURS_HOST)) == 2
    assert graph.on(UN_HOST) == []


def test_un_disabled_answers_a_un_filtered_reverse_read_empty_and_sends_nothing(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue(un_system_enabled=False))

    page = client.node_subjects(
        "value",
        property="measuredProperty",
        filters={"populationType": _UN_DEBT_SERIES, "statType": "measuredValue"},
        max_results=10,
    )

    assert (page.dcids, page.truncated) == ((), False)
    assert graph.requests == []


def test_un_disabled_answers_un_dcids_empty_and_sends_them_nowhere(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue(un_system_enabled=False))

    assert client.node_label(UN_MORTALITY) is None
    assert client.node_arcs(_UN_AGE) is None
    assert client.enum_members(_UN_AGE) == []
    assert client.node_labels_batch([UN_MORTALITY, "country/KEN"]) == {"country/KEN": "Kenya"}
    assert client.node_names_many([_UN_AGE, "country/KEN"]) == {
        _UN_AGE: (),
        "country/KEN": ("Kenya",),
    }
    assert client.node_arcs_batch([_UN_AGE])[_UN_AGE] is None
    assert client.node_subjects_many(["country/KEN"], property=_UN_AGE, max_results=5) == {
        "country/KEN": ((), "complete")
    }
    # The subject reads with names and provenances agree: the UN origin off lists nothing.
    assert client.node_arc_subjects_many(["country/KEN"], property=_UN_AGE, max_results=5) == {
        "country/KEN": ((), "complete")
    }
    assert client.node_arc_subjects_many([_UN_AGE], property="typeOf", max_results=5) == {
        _UN_AGE: ((), "complete")
    }
    assert client.node_arc_subjects(_UN_AGE, property="typeOf", max_results=5) == ArcSubjectPage(
        subjects=(), truncated=False
    )
    assert client.node_subjects(_UN_AGE, property="typeOf", max_results=5) == SubjectPage(
        dcids=(), truncated=False
    )
    facets = client.observation_facets_batch([UN_MORTALITY], ["country/KEN"])
    assert facets == {UN_MORTALITY: {"country/KEN": []}}
    assert client.entities_with_data([UN_MORTALITY], ["country/KEN"]) == []
    assert client.withheld_provenances([UN_MORTALITY], ["country/KEN"]) == ()

    assert graph.on(UN_HOST) == []
    assert not any(is_un_dcid(dcid) for dcid in graph.dcids_sent(OURS_HOST))


# -- UN node facts from the catalogue's UN tables --


def test_a_un_variables_facts_come_from_the_un_tables_with_no_un_request(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    members = [UN_MORTALITY, _UN_MORTALITY_FEMALE]

    arcs = client.node_arcs_batch(members)
    labels = client.node_labels_batch([*members, _UN_SEX, _UN_FEMALE, _UN_SERIES])

    assert parse_arcs(arcs[_UN_MORTALITY_FEMALE] or {}, ["populationType", _UN_SEX, "name"]) == {
        "populationType": (_UN_SERIES,),
        _UN_SEX: (_UN_FEMALE,),
        "name": ("Under-five mortality [Sex=Female]",),
    }
    assert client.node_arcs(UN_MORTALITY) == arcs[UN_MORTALITY]
    assert labels == {
        UN_MORTALITY: "Under-five mortality",
        _UN_MORTALITY_FEMALE: "Under-five mortality [Sex=Female]",
        _UN_SEX: "Sex",
        _UN_FEMALE: "Female",
        _UN_SERIES: f"{_UN_SERIES} name",
    }
    assert client.node_label(_UN_FEMALE) == "Female"
    assert client.node_types_batch([UN_MORTALITY, _UN_TOPIC, _UN_FEMALE]) == {
        UN_MORTALITY: ("StatisticalVariable",),
        _UN_TOPIC: ("Topic",),
        _UN_FEMALE: ("Enumeration",),
    }
    assert client.node_type(UN_MORTALITY) == "StatisticalVariable"
    assert client.node_observation_properties_batch(members) == dict.fromkeys(members, ())
    assert client.node_arcs_many(members, properties=["constraintProperties"]) == {
        UN_MORTALITY: {"constraintProperties": ()},
        _UN_MORTALITY_FEMALE: {"constraintProperties": (_UN_SEX,)},
    }
    assert client.node_arc_values(_UN_MORTALITY_FEMALE, properties=[_UN_SEX, "unit"]) == {
        _UN_SEX: (_UN_FEMALE,),
        "unit": (),
    }
    assert client.node_names_many([UN_MORTALITY]) == {UN_MORTALITY: ("Under-five mortality",)}
    assert client.exists(UN_MORTALITY)
    assert client.exists_batch([*members, _UN_AID, _UN_TOPIC]) == {*members, _UN_TOPIC}
    assert graph.on(UN_HOST) == []


@pytest.mark.parametrize(
    ("filters", "max_results", "expected"),
    [
        pytest.param({}, 10, ((UN_MORTALITY, _UN_MORTALITY_FEMALE), False), id="whole_series"),
        pytest.param(
            {_UN_SEX: _UN_FEMALE}, 10, ((_UN_MORTALITY_FEMALE,), False), id="bound_breakdown"
        ),
        pytest.param({_UN_SEX: "undata/SEX-M"}, 10, ((), False), id="value_no_member_holds"),
        pytest.param({"statType": "medianValue"}, 10, ((), False), id="other_stat_type"),
        pytest.param({}, 1, ((UN_MORTALITY,), True), id="past_the_cap"),
        pytest.param({}, 2, ((UN_MORTALITY, _UN_MORTALITY_FEMALE), False), id="at_the_cap"),
    ],
)
def test_a_un_series_subjects_come_from_the_un_tables_with_no_request(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    filters: dict[str, str],
    max_results: int,
    expected: tuple[tuple[str, ...], bool],
) -> None:
    """The series decides the read whether it is the lead or a filter value."""
    bind_catalogue(origin_catalogue())

    as_filter = client.node_subjects(
        "value",
        property="measuredProperty",
        filters={"populationType": _UN_SERIES, **filters},
        max_results=max_results,
    )
    as_lead = client.node_subjects(
        _UN_SERIES,
        property="populationType",
        filters={"measuredProperty": "value", **filters},
        max_results=max_results,
    )

    assert (as_filter.dcids, as_filter.truncated) == expected
    assert as_lead == as_filter
    assert graph.requests == []


def test_an_excluded_un_series_has_no_subjects_and_sends_no_request(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    page = client.node_subjects(
        "value",
        property="measuredProperty",
        filters={"populationType": _UN_AID_SERIES},
        max_results=10,
    )

    assert (page.dcids, page.truncated) == ((), False)
    assert graph.requests == []


def test_subject_reads_naming_no_series_the_un_tables_hold_route_as_before(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """A base series goes to our mixer, and a UN name beside no held series to the UN."""
    bind_catalogue(origin_catalogue())

    client.node_subjects(
        "count", property="measuredProperty", filters={"populationType": "Person"}, max_results=10
    )
    assert [wire_nodes(json.loads(r.content)) for r in graph.on(OURS_HOST)] == [["count"]]
    assert graph.on(UN_HOST) == []

    client.node_subjects(
        "value",
        property="measuredProperty",
        filters={"populationType": _UN_DEBT_SERIES, _UN_SEX: _UN_FEMALE},
        max_results=10,
    )
    client.node_subjects(_UN_FEMALE, property=_UN_SEX, max_results=10)
    assert len(graph.on(UN_HOST)) == 2
    assert len(graph.on(OURS_HOST)) == 1


def test_a_batch_of_series_leads_reads_only_the_ones_the_un_tables_lack(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    pages = client.node_subjects_many(
        [_UN_SERIES, "Person", _UN_AID_SERIES], property="populationType", max_results=1
    )

    assert pages == {
        _UN_SERIES: ((UN_MORTALITY,), "capped"),
        "Person": ((), "complete"),
        _UN_AID_SERIES: ((), "complete"),
    }
    assert graph.dcids_sent(OURS_HOST) == ["Person"]
    assert graph.on(UN_HOST) == []


def test_a_un_topic_walks_to_its_table_leaves_with_no_un_request(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    walked = walk_topics([_UN_TOPIC], graph=client)

    assert walked == {_UN_TOPIC: [UN_MORTALITY, _UN_MORTALITY_FEMALE]}
    assert graph.on(UN_HOST) == []


def test_an_excluded_un_variable_reads_as_an_absent_node_and_holds_no_data(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    graph.labels[_UN_AID] = "Aid for health"
    graph.facets[(_UN_AID, "country/KEN")] = [_UN_WHO]
    bind_catalogue(origin_catalogue())

    assert client.node_arcs_batch([_UN_AID]) == {_UN_AID: None}
    assert client.node_labels_batch([_UN_AID]) == {}
    assert client.node_arcs_many([_UN_AID], properties=["name"]) == {_UN_AID: None}
    assert client.node_observation_properties_batch([_UN_AID]) == {_UN_AID: ()}
    assert not client.exists(_UN_AID)
    assert client.observation_facets_batch([_UN_AID], ["country/KEN"]) == {
        _UN_AID: {"country/KEN": []}
    }
    assert client.entities_with_data([_UN_AID], ["country/KEN"]) == []
    assert client.entities_with_data_by_variable([_UN_AID], ["country/KEN"]) == {_UN_AID: []}
    assert graph.on(UN_HOST) == []


def test_withheld_at_names_every_provenance_holding_an_excluded_un_variable(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    graph.facets[(_UN_AID, "country/KEN")] = [_UN_WHO]
    bind_catalogue(origin_catalogue())

    assert client.withheld_at([_UN_AID], ["country/KEN", "country/USA"]) == {
        "country/KEN": (_UN_WHO,)
    }


def test_a_un_dcid_outside_the_un_tables_is_read_live_as_a_node_and_never_for_data(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    unknown = "undata/who/NOT_IN_THE_BUILD"
    graph.labels[_UN_UNIT] = "Percent"
    graph.facets[(unknown, "country/KEN")] = [_UN_WHO]
    bind_catalogue(origin_catalogue())

    assert client.node_labels_batch([_UN_UNIT]) == {_UN_UNIT: "Percent"}
    assert graph.dcids_sent(UN_HOST) == [_UN_UNIT]
    assert client.observation_facets_batch([unknown], ["country/KEN"]) == {
        unknown: {"country/KEN": []}
    }
    assert client.withheld_at([unknown], ["country/KEN"]) == {}
    assert graph.observation_requests(UN_HOST) == []


def test_with_the_un_off_the_un_tables_answer_nothing(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue(un_system_enabled=False))

    assert client.node_arcs_batch([UN_MORTALITY]) == {UN_MORTALITY: None}
    assert client.node_labels_batch([UN_MORTALITY, _UN_FEMALE]) == {}
    assert client.node_type(_UN_TOPIC) is None
    assert graph.on(UN_HOST) == []


# -- DFO and base node facts from the arc tables --


@pytest.mark.usefixtures("released_crs")
def test_our_nodes_facts_come_from_the_arc_tables_with_no_request(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """Table answers, the release's DFO arcs among them, reach neither backend nor its caches:
    the counters do not move."""
    bind_catalogue(origin_catalogue(arcs=_ARCS))
    before = client.stats()

    arcs = client.node_arcs_batch([_CRS_VARIABLE, _GDP])

    assert parse_arcs(
        arcs[_CRS_VARIABLE] or {},
        ["typeOf", "constraintProperties", "populationType", "measurementDenominator"],
    ) == {
        "typeOf": ("StatisticalVariable",),
        "constraintProperties": (_RECIPIENT,),
        "populationType": (_FLOW,),
        "measurementDenominator": (_HOUSEHOLDS,),
    }
    assert [node["dcid"] for node in arcs[_CRS_VARIABLE]["constraintProperties"]["nodes"]] == [
        _RECIPIENT
    ]
    assert client.node_arcs(_GDP) == arcs[_GDP]
    assert client.node_labels_batch([_CRS_VARIABLE, _GDP, _RECIPIENT, _FLOW]) == {
        _CRS_VARIABLE: "Gross ODA disbursements",
        _GDP: "Gross domestic product",
        _RECIPIENT: "Financing recipient",
        _FLOW: "Financial flow",
    }
    assert client.node_label(_FLOW) == "Financial flow"
    # The recipient role is held with no `typeOf` arc, so it has no type to read.
    assert client.node_types_batch(
        [_CRS_VARIABLE, _HOUSEHOLDS, _RECIPIENT, "measuredValue", _OUR_TOPIC]
    ) == {
        _CRS_VARIABLE: ("StatisticalVariable",),
        _HOUSEHOLDS: ("StatisticalVariable",),
        "measuredValue": ("Property",),
        _OUR_TOPIC: ("Topic",),
    }
    assert client.node_type(_GDP) == "StatisticalVariable"
    assert client.node_names_many([_GDP]) == {
        _GDP: ("GDP", "Gross domestic product", "Economic output")
    }
    assert client.node_observation_properties_batch([_CRS_VARIABLE, _GDP]) == {
        _CRS_VARIABLE: (_RECIPIENT,),
        _GDP: (),
    }
    assert client.node_arcs_many(
        [_RECIPIENT, "Country"], properties=["rangeIncludes", "subClassOf"]
    ) == {
        _RECIPIENT: {"rangeIncludes": ("Country",), "subClassOf": ()},
        "Country": {"rangeIncludes": (), "subClassOf": ("Place",)},
    }
    assert client.node_arc_values(_CRS_VARIABLE, properties=["measuredProperty", "unit"]) == {
        "measuredProperty": (_AMOUNT,),
        "unit": (),
    }
    assert client.exists(_HOUSEHOLDS)
    assert client.exists_batch([_CRS_VARIABLE, _GDP, "Place", _OUR_TOPIC]) == {
        _CRS_VARIABLE,
        _GDP,
        _OUR_TOPIC,
    }
    assert graph.requests == []
    assert client.stats() == before


def test_a_table_answer_is_built_once_per_build_and_release_and_shared_read_only(
    client: OriginGraphClient, bind_catalogue
) -> None:
    """Every read of a dcid the tables hold serves the answer the build's first read built,
    the release's DFO arcs among them, until a release holding other rows binds."""
    bind_catalogue(origin_catalogue(arcs=_ARCS))
    with bound_release(origin_release({_CRS_VARIABLE: _CRS_ARCS})):
        first = client.node_arcs_batch([_CRS_VARIABLE, _GDP])
        again = client.node_arcs_batch([_GDP, _CRS_VARIABLE])
    with bound_release(origin_release({_CRS_VARIABLE: _CRS_ARCS})):
        released = client.node_arcs_batch([_CRS_VARIABLE, _GDP])

    assert again[_CRS_VARIABLE] is first[_CRS_VARIABLE]
    assert again[_GDP] is first[_GDP]
    assert released[_GDP] is first[_GDP]
    assert released[_CRS_VARIABLE] == first[_CRS_VARIABLE]
    assert released[_CRS_VARIABLE] is not first[_CRS_VARIABLE]
    with pytest.raises(TypeError):
        first[_GDP]["typeOf"]["nodes"].append({"dcid": "Place"})


def test_an_existence_check_builds_no_answer_and_agrees_with_the_arc_read(
    graph: Graph, client: OriginGraphClient, bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`exists`, `exists_batch` and `arcs_complete` read the rows the tables hold without
    building an answer, so they keep none in the build's memo, and each says of a held node,
    an empty one, a UN variable, an excluded one and a topic what the arc read says."""
    bind_catalogue(origin_catalogue(arcs=_ARCS))
    built: list[object] = []
    build = frozen_arcs.served_arcs
    monkeypatch.setattr(frozen_arcs, "served_arcs", lambda rows: built.append(rows) or build(rows))
    dcids = [_CRS_VARIABLE, _GDP, _DROPPED, UN_MORTALITY, _UN_AID, _UN_TOPIC, _OUR_TOPIC]

    with bound_release(origin_release({_CRS_VARIABLE: _CRS_ARCS})):
        found = client.exists_batch(dcids)
        each = {dcid for dcid in dcids if client.exists(dcid)}
        complete = [dcid for dcid in dcids if client.arcs_complete(dcid)]
        assert built == []
        arcs = client.node_arcs_batch(dcids)

    assert found == each == {dcid for dcid, answer in arcs.items() if answer is not None}
    assert found == {_CRS_VARIABLE, _GDP, UN_MORTALITY, _UN_TOPIC, _OUR_TOPIC}
    assert complete == dcids
    assert graph.requests == []


def test_a_node_an_arc_names_takes_its_label_from_the_labels_and_keeps_its_arc_name(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """The graph's `->*` read names a nameless node by its dcid and a node of several names
    by its first, and `node_label` gives the first no label and the second its `display_name`.
    The release and the tables answer each read as the graph does, with no request."""
    age, alcohol = "Years0", "Alcohol"
    crs = {
        "typeOf": {"nodes": [_STATVAR]},
        "constraintProperties": {
            "nodes": [
                {"dcid": age, "name": age, "types": ["Quantity"]},
                {"dcid": alcohol, "name": "Alcohol", "types": ["Substance"]},
            ]
        },
    }
    arcs = build_arc_tables(
        dfo={_CRS_VARIABLE: crs},
        base={},
        schema={},
        labels={age: None, alcohol: "Alcoholic beverages"},
    )
    bind_catalogue(origin_catalogue(arcs=arcs))
    release = origin_release({_CRS_VARIABLE: crs})

    with bound_release(release):
        labels = client.node_labels_batch([age, alcohol])
        nodes = client.node_arcs_batch([_CRS_VARIABLE])[_CRS_VARIABLE] or {}

    assert labels == {alcohol: "Alcoholic beverages"}
    assert client.node_label(age) is None
    assert {node["dcid"]: node["name"] for node in nodes["constraintProperties"]["nodes"]} == {
        age: age,
        alcohol: "Alcohol",
    }
    assert graph.requests == []


def test_a_node_held_with_only_member_of_reads_as_a_whole_body_with_no_definition_arc(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """Dev's base table holds `Count_Person_15OrMoreYears_Female_Unmarried` as one `memberOf`
    arc. The member walk reads only the arcs that define a StatVar and its slots
    (`candidate_properties`), so its read is a held body with every requested arc empty, not
    an absence, and the tables answer it whole (`arcs_complete`), with no request."""
    stub = "Count_Person_15OrMoreYears_Female_Unmarried"
    group = "dc/g/Person_Gender-Female_MaritalStatus-Unmarried"
    arcs = build_arc_tables(
        dfo={}, base={stub: {"memberOf": {"nodes": [{"dcid": group}]}}}, schema={}
    )
    bind_catalogue(origin_catalogue(arcs=arcs))
    properties = candidate_properties({"gender": ("unbound",), "maritalStatus": ("unbound",)})

    assert client.node_arcs_many([stub], properties=properties) == {
        stub: dict.fromkeys(properties, ())
    }
    assert client.arcs_complete(stub)
    assert graph.requests == []


def test_a_node_the_arc_tables_hold_empty_reads_as_absent_with_no_request(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """An index variable with no arcs and no observations is absent, whatever the graph says."""
    graph.labels[_DROPPED] = "Dropped"
    bind_catalogue(origin_catalogue(arcs=_ARCS))

    assert client.node_arcs_batch([_DROPPED]) == {_DROPPED: None}
    assert client.node_arcs(_DROPPED) is None
    assert client.node_arcs_many([_DROPPED], properties=["name"]) == {_DROPPED: None}
    assert client.node_arc_values(_DROPPED, properties=["name"]) == {"name": ()}
    assert client.node_labels_batch([_DROPPED]) == {}
    assert client.node_label(_DROPPED) is None
    assert client.node_types_batch([_DROPPED]) == {}
    assert client.node_names_many([_DROPPED]) == {_DROPPED: ()}
    assert client.node_observation_properties_batch([_DROPPED]) == {_DROPPED: ()}
    assert not client.exists(_DROPPED)
    assert client.exists_batch([_DROPPED]) == set()
    assert graph.requests == []


def test_a_variable_with_observations_the_arc_tables_hold_empty_reads_live(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """The graph can gain the node of a listed variable after the build read its arcs."""
    graph.labels[_POPULATION] = "Population"
    bind_catalogue(origin_catalogue(arcs=_ARCS))

    assert client.node_arcs_many([_POPULATION], properties=["name"]) == {
        _POPULATION: {"name": ("Population",)}
    }
    assert client.node_label(_POPULATION) == "Population"
    assert client.exists(_POPULATION)


@pytest.mark.usefixtures("released_crs")
def test_a_dcid_outside_the_arc_tables_is_read_live_and_alone(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """An unlisted variable is out of the tables' scope, not absent, so it reads from our
    mixer, and a batch sends only it. A node an arc names with several types reads its type
    live, since the arc gives them in no order the graph's `typeOf` read shares."""
    graph.labels[_UNLISTED] = "Female population"
    bind_catalogue(origin_catalogue(arcs=_ARCS))

    arcs = client.node_arcs_batch([_GDP, _UNLISTED, _CRS_VARIABLE])
    labels = client.node_labels_batch([_GDP, _UNLISTED])
    client.node_types_batch([_RECIPIENT, _AMOUNT])

    assert list(arcs) == [_GDP, _UNLISTED, _CRS_VARIABLE]
    assert parse_arcs(arcs[_UNLISTED] or {}, ["name"]) == {"name": ("Female population",)}
    assert labels == {_GDP: "Gross domestic product", _UNLISTED: "Female population"}
    assert graph.dcids_sent(OURS_HOST) == [_UNLISTED, _UNLISTED, _AMOUNT]
    assert graph.on(UN_HOST) == []


def test_our_topic_walks_to_its_table_leaves_with_no_request(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """The walk keeps every leaf the topic table holds, those the tables hold no arcs for
    too, and its admission filter applies as on a live walk."""
    bind_catalogue(origin_catalogue(arcs=_ARCS))

    walked = walk_topics([_OUR_TOPIC], graph=client)
    admitted = walk_topics([_OUR_TOPIC], graph=client, admit=lambda dcid: dcid != _UNLISTED)

    assert walked == {_OUR_TOPIC: [_GDP, _POPULATION, _UNLISTED]}
    assert admitted == {_OUR_TOPIC: [_GDP, _POPULATION]}
    assert graph.requests == []


# -- the walk table --

_COUNT = "count"
_WALK_FILTERS = {"statType": "measuredValue", "populationType": "Person"}
_WALK_FEMALE = "Count_Person_Female_Walked"
_WALK_RACES = "Count_Person_AsianAlone_WhiteAlone"


def _walked(constraint: str, *values: str) -> dict:
    return {
        "typeOf": {"nodes": [_STATVAR]},
        "populationType": {"nodes": [{"dcid": "Person", "types": ["Class"]}]},
        "measuredProperty": {"nodes": [{"dcid": _COUNT, "types": ["Property"]}]},
        "statType": {"nodes": [{"dcid": "measuredValue", "types": ["Property"]}]},
        "constraintProperties": {"nodes": [{"dcid": constraint, "types": ["Property"]}]},
        constraint: {"nodes": [{"dcid": value} for value in values]},
    }


_WALK_ARCS = build_arc_tables(
    dfo={},
    base={_POPULATION: None},
    schema={},
    walk={
        _WALK_FEMALE: _walked("gender", "Female"),
        _WALK_RACES: _walked("race", "AsianAlone", "WhiteAlone"),
    },
)
"""The population variable held empty in the base table, and two unlisted members of its
family in the walk table, one asserting two `race` values as two provenances can."""


def _walk_catalogue(
    *,
    truncated: bool = True,
    ingestion: str | None = "bound",
    build_id: str = "walk-build",
    built_at: datetime | None = None,
) -> CatalogueSnapshot:
    """`origin_catalogue` with `_WALK_ARCS` and one stored page, the population family's unfiltered
    reverse read capped at 3, whose walk pages record the bound release's ingestion, another
    one, or none."""
    execution = (
        current_release().manifest.import_execution_id if ingestion == "bound" else ingestion
    )
    page = WalkPage(subjects=(_POPULATION, _WALK_FEMALE, _WALK_RACES), truncated=truncated, cap=3)
    base = origin_catalogue(arcs=_WALK_ARCS, build_id=build_id)
    return replace(
        base,
        manifest=replace(base.manifest, built_at=built_at or datetime.now(UTC)),
        walk_pages=WalkPages(
            pages={
                WalkRequest.of(_COUNT, property="measuredProperty", filters=_WALK_FILTERS): page
            },
            ingestion=None
            if execution is None
            else Ingestion(workflow_execution_id=execution, creation_timestamp="2026-12-02"),
        ),
    )


@pytest.mark.parametrize(
    ("truncated", "max_results", "subjects", "page_truncated"),
    [
        (True, 3, (_POPULATION, _WALK_FEMALE, _WALK_RACES), True),
        (True, 2, (_POPULATION, _WALK_FEMALE), True),
        (False, 3, (_POPULATION, _WALK_FEMALE, _WALK_RACES), False),
        (False, 2, (_POPULATION, _WALK_FEMALE), True),
    ],
)
def test_a_stored_walk_page_answers_its_exact_request_as_a_prefix_with_no_request(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    truncated: bool,
    max_results: int,
    subjects: tuple[str, ...],
    page_truncated: bool,
) -> None:
    """The filters match in any order, and a page shorter than the stored one is truncated."""
    bind_catalogue(_walk_catalogue(truncated=truncated))

    page = client.node_subjects(
        _COUNT,
        property="measuredProperty",
        filters=dict(reversed(_WALK_FILTERS.items())),
        max_results=max_results,
    )

    assert page == SubjectPage(dcids=subjects, truncated=page_truncated)
    assert graph.requests == []


@pytest.mark.parametrize(
    ("dcid", "prop", "filters", "max_results"),
    [
        pytest.param(_COUNT, "measuredProperty", _WALK_FILTERS, 4, id="past-the-cap"),
        pytest.param(
            _COUNT, "measuredProperty", {**_WALK_FILTERS, "gender": "Female"}, 3, id="value-filter"
        ),
        pytest.param(
            _COUNT, "measuredProperty", {"populationType": "Person"}, 3, id="fewer-filters"
        ),
        pytest.param(_COUNT, "measuredProperty", None, 3, id="no-filters"),
        pytest.param(_COUNT, "populationType", _WALK_FILTERS, 3, id="another-property"),
        pytest.param("age", "measuredProperty", _WALK_FILTERS, 3, id="another-dcid"),
    ],
)
def test_a_reverse_read_the_walk_table_does_not_store_goes_to_our_mixer(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    dcid: str,
    prop: str,
    filters: dict[str, str] | None,
    max_results: int,
) -> None:
    bind_catalogue(_walk_catalogue(truncated=False))

    client.node_subjects(dcid, property=prop, filters=filters, max_results=max_results)

    assert graph.dcids_sent(OURS_HOST) == [dcid]
    assert graph.on(UN_HOST) == []


def test_walk_rows_answer_arc_reads_after_the_release_and_never_as_held_arcs(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """Every reader of a node's arcs serves the walk rows with no request, every value of a
    constraint arc kept in order, and `arcs_complete` says so. `held_arcs` and the readers of
    names, labels and types read them live. A release holding the node wins."""
    catalogue = _walk_catalogue()
    bind_catalogue(catalogue)
    properties = ["gender", "race", "measuredProperty"]

    arcs = client.node_arcs_many([_WALK_FEMALE, _WALK_RACES], properties=properties)
    batch = client.node_arcs_batch([_WALK_RACES])
    found = client.exists_batch([_WALK_FEMALE, _WALK_RACES])
    complete = [client.arcs_complete(dcid) for dcid in (_WALK_FEMALE, _WALK_RACES, _UNLISTED)]

    assert arcs == {
        _WALK_FEMALE: {"gender": ("Female",), "race": (), "measuredProperty": (_COUNT,)},
        _WALK_RACES: {
            "gender": (),
            "race": ("AsianAlone", "WhiteAlone"),
            "measuredProperty": (_COUNT,),
        },
    }
    assert [node["dcid"] for node in (batch[_WALK_RACES] or {})["race"]["nodes"]] == [
        "AsianAlone",
        "WhiteAlone",
    ]
    assert found == {_WALK_FEMALE, _WALK_RACES}
    assert complete == [True, True, False]
    assert graph.requests == []
    assert catalogue.held_arcs(_WALK_RACES) is None
    assert catalogue.arcs.arcs(_WALK_RACES) is None

    client.node_labels_batch([_WALK_RACES])
    assert graph.dcids_sent(OURS_HOST) == [_WALK_RACES]

    released = {**_walked("gender", "Male"), "name": {"nodes": [{"value": "Men"}]}}
    with bound_release(origin_release({_WALK_FEMALE: released})):
        assert client.node_arcs_many([_WALK_FEMALE], properties=["gender"]) == {
            _WALK_FEMALE: {"gender": ("Male",)}
        }
    assert graph.dcids_sent(OURS_HOST) == [_WALK_RACES]


def test_walk_rows_answer_outside_the_catalogue_memo_of_answers(
    client: OriginGraphClient, bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A walk reads each subject once, so its rows never enter the catalogue's memo of
    answers, where they would evict the held families' answers a bind decodes next."""
    catalogue = _walk_catalogue()
    bind_catalogue(catalogue)
    memoised: list[str] = []
    answer = catalogue.arc_answers.answer

    def spy(dcid, rows):
        memoised.append(dcid)
        return answer(dcid, rows)

    monkeypatch.setattr(catalogue.arc_answers, "answer", spy)

    arcs = client.node_arcs_many([_WALK_FEMALE, _WALK_RACES], properties=["gender"])

    assert arcs == {_WALK_FEMALE: {"gender": ("Female",)}, _WALK_RACES: {"gender": ()}}
    assert memoised == []


def test_a_walk_over_the_table_meets_both_values_of_a_two_valued_constraint(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """The walk reads its page and its members' arcs from the table, all but the member held
    empty, and refuses the member whose `race` arc names two values, as it does over the graph's read. The page is stored
    whole, since a truncated first page with no confirmed root leaves its conflicts to the full
    read."""
    bind_catalogue(_walk_catalogue(truncated=False))

    with pytest.raises(MultiValuedConstraint) as refused:
        enumerate_resolved(
            FiveTuple(
                population_type="Person", measured_property=_COUNT, stat_type="measuredValue"
            ),
            slots={"gender": ("unbound",), "race": ("unbound",)},
            graph=client,
            readings=EMPTY_READINGS,
            member_cap=DEFAULT_MEMBER_CAP,
            candidate_cap=3,
        )

    assert (refused.value.stat_var, refused.value.property, refused.value.values) == (
        _WALK_RACES,
        "race",
        ("AsianAlone", "WhiteAlone"),
    )
    assert {node for sent in graph.requests for node in json.loads(sent.content)["nodes"]} == {
        _POPULATION
    }


@pytest.mark.parametrize(
    ("ingestion", "stale_lines"), [("import-other", 1), (None, 1)], ids=["another", "none"]
)
def test_a_walk_table_of_another_ingestion_sends_every_walk_read_to_our_mixer(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    caplog: pytest.LogCaptureFixture,
    ingestion: str | None,
    stale_lines: int,
) -> None:
    """A page lists the DFO variables of its build's ingestion, so under a release of another
    one, or a build recording none, the walk table answers nothing, and says so once per build
    and release."""
    caplog.set_level(
        logging.WARNING, logger="dfo_data_tools.indexes.origin_catalogue.serving.catalogue"
    )
    bind_catalogue(_walk_catalogue(ingestion=ingestion, build_id=f"walk-build-{ingestion}"))

    for _ in range(2):
        client.node_subjects(
            _COUNT, property="measuredProperty", filters=_WALK_FILTERS, max_results=3
        )
        client.node_arcs_many([_WALK_RACES], properties=["race"])
    complete = client.arcs_complete(_WALK_RACES)

    assert graph.dcids_sent(OURS_HOST) == [_COUNT, _WALK_RACES] * 2
    assert not complete
    stale = [r for r in caplog.records if r.getMessage().startswith("origin_catalogue_walk_stale ")]
    assert len(stale) == stale_lines


def test_a_walk_table_older_than_the_freshness_limit_sends_walk_reads_to_our_mixer(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The ingestion matches the bound release and the catalogue pointer is unchanged, but the
    build is past `STALE_AFTER`, so the stored page and walk rows stop answering, and one
    WARNING line per build says so."""
    caplog.set_level(
        logging.WARNING, logger="dfo_data_tools.indexes.origin_catalogue.serving.catalogue"
    )
    old = datetime.now(UTC) - STALE_AFTER - timedelta(days=1)
    bind_catalogue(_walk_catalogue(built_at=old, build_id="walk-build-expired"))

    client.node_subjects(_COUNT, property="measuredProperty", filters=_WALK_FILTERS, max_results=3)
    client.node_arcs_many([_WALK_RACES], properties=["race"])

    assert graph.dcids_sent(OURS_HOST) == [_COUNT, _WALK_RACES]
    stale = [r for r in caplog.records if r.getMessage().startswith("origin_catalogue_walk_stale ")]
    assert len(stale) == 1
    assert "walk-build-expired" in stale[0].getMessage()
    assert old.isoformat() in stale[0].getMessage()
    assert f'"stale_after_days": {STALE_AFTER.days}' in stale[0].getMessage()


def test_an_unbound_release_raises_for_a_walk_table_past_the_freshness_limit() -> None:
    """The release check runs before the age check, so a stale build that recorded an ingestion
    still raises `ReleaseNotBound` with no release bound."""
    old = datetime.now(UTC) - STALE_AFTER - timedelta(days=1)
    catalogue = _walk_catalogue(built_at=old, build_id="walk-build-expired-unbound")

    with pytest.raises(ReleaseNotBound):
        contextvars.Context().run(catalogue.walk_current)


# -- admission and the domain filter --


def test_facets_are_admitted_per_place_from_every_origin(
    client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    facets = client.observation_facets_batch(
        [_POPULATION, UN_MORTALITY], ["country/KEN", "country/USA", "geoId/06"]
    )

    assert _providers(facets[_POPULATION]) == {
        "country/KEN": [_CRS, _WDI],
        "country/USA": [_WDI],
        "geoId/06": [],
    }
    assert _providers(facets[UN_MORTALITY]) == {
        "country/KEN": [_UN_WHO],
        "country/USA": [],
        "geoId/06": [],
    }


def test_our_facet_reads_send_the_admitted_hostnames_and_the_un_reads_none(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    client.observation_facets_batch_many(
        stat_vars=[_POPULATION, UN_MORTALITY], entities=["country/KEN"]
    )

    [ours] = graph.observation_requests(OURS_HOST)
    assert json.loads(ours.content)["filter"] == {
        "domains": ["data-explorer.oecd.org", "datatopics.worldbank.org"]
    }
    [un] = graph.observation_requests(UN_HOST)
    assert un.method == "GET"
    assert "filter.domains" not in un.url.params


def test_read_groups_start_at_each_un_request_and_keep_the_input_order(
    graph: Graph, bind_catalogue
) -> None:
    """Under a URL budget that fits one UN variable to a GET, a read of two UN variables
    among ours is two groups, each sending one UN request, and a read naming none is one."""
    bind_catalogue(origin_catalogue())
    stat_vars = [_POPULATION, UN_MORTALITY, _GDP, _UN_MORTALITY_FEMALE, _CRS_VARIABLE]

    with origin_graph_client(graph, un_budget=150) as client:
        groups = client.observation_read_groups(stat_vars, ["country/KEN"])
        planned_without_a_request = not graph.requests
        for group in groups:
            client.observation_facets_batch(group, ["country/KEN"])
        ours_alone = client.observation_read_groups([_POPULATION, _GDP], ["country/KEN"])

    assert planned_without_a_request
    assert groups == [
        [_POPULATION, UN_MORTALITY, _GDP],
        [_UN_MORTALITY_FEMALE, _CRS_VARIABLE],
    ]
    assert [
        request.url.params.get_list("variable.dcids")
        for request in graph.observation_requests(UN_HOST)
    ] == [[UN_MORTALITY], [_UN_MORTALITY_FEMALE]]
    assert ours_alone == [[_POPULATION, _GDP]]


def test_the_domain_filter_is_part_of_the_observation_cache_key(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    client.observation_facets_batch([_POPULATION], ["country/USA"])
    client.observation_facets_batch([_POPULATION], ["country/USA"])
    assert len(graph.observation_requests(OURS_HOST)) == 1

    wider = restrictive_catalogue(
        provenances=[_row(_WDI, BASE), _row(_CENSUS, BASE)], scan_places=[]
    )
    bind_catalogue(wider)
    facets = client.observation_facets_batch([_POPULATION], ["country/USA"])

    assert len(graph.observation_requests(OURS_HOST)) == 2
    assert _providers(facets[_POPULATION]) == {"country/USA": [_WDI, _CENSUS]}


def test_withheld_provenances_reads_once_without_a_filter(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    withheld = client.withheld_provenances(
        [_POPULATION], ["country/KEN", "country/USA", "geoId/06"]
    )

    assert withheld == (_CENSUS,)
    [request] = graph.observation_requests(OURS_HOST)
    assert "filter" not in json.loads(request.content)
    assert client.withheld_provenances([UN_MORTALITY], ["country/USA"]) == (_UN_UNKNOWN,)


def test_withheld_provenances_reads_each_backend_once_for_many_variables(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    withheld = client.withheld_provenances(
        [UN_MORTALITY, _POPULATION, UN_MORTALITY], ["country/KEN", "country/USA"]
    )

    assert withheld == (_UN_UNKNOWN,)
    assert len(graph.observation_requests(OURS_HOST)) == 1
    assert len(graph.observation_requests(UN_HOST)) == 1


def test_withheld_at_names_only_pairs_with_no_admitted_facet(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """USA holds admitted WDI beside Census, so nothing is withheld there; `geoId/06` holds
    only Census for population and only admitted WDI for GDP; `geoId/08` holds only Census."""
    bind_catalogue(origin_catalogue())
    places = ["country/USA", "geoId/06", "geoId/08", "country/KEN"]

    withheld = client.withheld_at([_POPULATION, _GDP, UN_MORTALITY], places)

    assert withheld == {
        "country/USA": (_UN_UNKNOWN,),
        "geoId/06": (_CENSUS,),
        "geoId/08": (_CENSUS,),
    }
    assert client.withheld_provenances([_POPULATION, _GDP, UN_MORTALITY], places) == (
        _UN_UNKNOWN,
        _CENSUS,
    )


@pytest.mark.parametrize(
    ("allowed", "withheld"),
    [
        # Every facet at KEN and USA sits outside the scope: the request left them out.
        ({_UN_WHO}, {}),
        # Census is outside the scope, so `geoId/06` withholds nothing it would name.
        ({_WDI, _CRS}, {}),
        # Census inside the scope and still not admitted is named.
        ({_WDI, _CENSUS}, {"geoId/06": (_CENSUS,)}),
    ],
)
def test_withheld_at_never_names_a_provenance_outside_the_scope(
    client: OriginGraphClient, bind_catalogue, allowed: set[str], withheld: dict
) -> None:
    bind_catalogue(origin_catalogue().scoped(frozenset(allowed)))

    assert client.withheld_at([_POPULATION], ["country/KEN", "country/USA", "geoId/06"]) == withheld


def test_withheld_reads_carry_the_deadline_and_byte_cap(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    with pytest.raises(GraphCapExceededError):
        client.withheld_at([_POPULATION], ["country/KEN"], max_bytes=10)
    with pytest.raises(GraphDeadlineExceededError):
        client.withheld_provenances([_POPULATION], ["country/KEN"], deadline=time.monotonic() - 1.0)


# -- presence --


def test_base_presence_answers_scan_places_from_the_table_and_reads_the_rest(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    places = ["geoId/08", "country/USA", "geoId/06", "country/KEN"]

    present = client.entities_with_data([_GDP], places, max_bytes=1_000_000)

    assert present == ["geoId/06", "country/KEN"]
    [request] = graph.observation_requests(OURS_HOST)
    payload = json.loads(request.content)
    assert payload["entity"]["dcids"] == ["geoId/08", "geoId/06"]
    assert payload["select"] == ["variable", "entity", "facet"]
    assert payload["filter"] == {"domains": ["data-explorer.oecd.org", "datatopics.worldbank.org"]}


def _usd_hold(*stat_vars: str) -> UnitRefHold:
    return UnitRefHold(units=frozenset({"CurrencyUSD"}), stat_vars=frozenset(stat_vars))


@pytest.mark.parametrize(
    ("narrow", "present", "read"),
    [
        (
            lambda catalogue: catalogue.scoped(frozenset({_CRS})),
            [],
            ["country/KEN", "geoId/06"],
        ),
        (
            lambda catalogue: catalogue.holding_unit(_usd_hold(_GDP)),
            [],
            ["country/KEN", "geoId/06"],
        ),
        (
            lambda catalogue: catalogue.holding_unit(_usd_hold(_POPULATION)),
            ["country/KEN", "geoId/06"],
            ["geoId/06"],
        ),
    ],
    ids=["scope", "unit-hold", "unit-hold-on-another-variable"],
)
def test_presence_under_a_scope_or_unit_hold_reads_scan_places_live(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    narrow: Callable[[CatalogueSnapshot], Catalogue],
    present: list[str],
    read: list[str],
) -> None:
    """The table places `_GDP` at Kenya under WDI, which knows no unit. A scope holding only
    CRS leaves that row out, as a hold of `_GDP` to US dollars does for WDI's facet in
    shillings, so Kenya is read live, where `_GDP` holds no facet either admits. A hold of
    another variable leaves `_GDP`'s presence to the table at Kenya."""
    graph.units = {_WDI: "CurrencyKES"}
    bind_catalogue(narrow(origin_catalogue()))
    places = ["country/KEN", "geoId/06"]

    assert client.entities_with_data([_GDP], places) == present
    assert client.entities_with_data_by_variable([_GDP], places) == {_GDP: present}
    assert [
        json.loads(r.content)["entity"]["dcids"] for r in graph.observation_requests(OURS_HOST)
    ] == [read, read]


def test_a_unit_hold_narrows_admission_and_leaves_unheld_reads_and_the_cache_whole(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """A hold to US dollars keeps CRS's dollar facet at Kenya and empties the United States,
    whose one admitted facet is WDI's in shillings, and records that pair. `geoId/06` holds
    only Census, which admission drops before the hold, so the hold records nothing there. A
    read under `pinned_reads` (a composite's or provider's) or `unit_lifted_reads` (the
    options') sees every admitted facet, and so does one after the block, all served by the
    backend cache the held read filled."""
    graph.units = {_CRS: "CurrencyUSD", _WDI: "CurrencyKES", _CENSUS: "CurrencyUSD"}
    bind_catalogue(origin_catalogue())
    places = ["country/KEN", "country/USA", "geoId/06"]
    whole = {"country/KEN": [_CRS, _WDI], "country/USA": [_WDI], "geoId/06": []}

    with unit_held_reads(_usd_hold(_POPULATION, _GDP)) as emptied:
        held = client.observation_facets_batch([_POPULATION], places)
        with pinned_reads(None):
            pinned = client.observation_facets_batch([_POPULATION], places)
        with unit_lifted_reads():
            lifted = client.observation_facets_batch([_POPULATION], places)
    after = client.observation_facets_batch([_POPULATION], places)

    assert _providers(held[_POPULATION]) == {
        "country/KEN": [_CRS],
        "country/USA": [],
        "geoId/06": [],
    }
    assert emptied is not None
    assert emptied.pairs() == ((_POPULATION, "country/USA"),)
    assert [_providers(read[_POPULATION]) for read in (pinned, lifted, after)] == [whole] * 3
    assert len(graph.observation_requests(OURS_HOST)) == 1


def test_a_scope_excluding_dfo_lets_a_base_facet_serve_at_a_dfo_place(
    client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue().scoped(frozenset({_WDI, _CENSUS})))

    facets = client.observation_facets_batch([_POPULATION], ["country/KEN", "geoId/06"])

    assert _providers(facets[_POPULATION]) == {"country/KEN": [_WDI], "geoId/06": []}


def test_presence_reads_nothing_when_the_table_covers_every_place(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    assert client.entities_with_data([_GDP, _POPULATION], ["country/KEN", "country/USA"]) == [
        "country/KEN",
        "country/USA",
    ]
    assert graph.requests == []


def test_dfo_presence_reads_admitted_facets_and_skips_places_with_only_excluded_data(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """`_POPULATION` is an overlap: USA answers from the table and KEN holds DFO's CRS facet.
    At `geoId/06` both variables hold only the non-admitted Census facet, as a DFO variable
    an excluded base provenance also holds does; a plain presence read would count it."""
    bind_catalogue(origin_catalogue(overlaps=(_POPULATION,)))
    graph.facets[(_CRS_VARIABLE, "geoId/06")] = [_CENSUS]
    places = ["geoId/06", "country/USA", "country/KEN"]

    assert client.entities_with_data([_POPULATION], places) == ["country/USA", "country/KEN"]
    assert client.entities_with_data([_CRS_VARIABLE], places) == ["country/KEN"]
    requests = [json.loads(r.content) for r in graph.observation_requests(OURS_HOST)]
    assert [r["entity"]["dcids"] for r in requests] == [
        ["geoId/06", "country/KEN"],
        places,
    ]
    assert all(r["select"][-1] == "facet" and "filter" in r for r in requests)


def test_presence_by_variable_admits_each_variable_at_its_own_places(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    """`_GDP` answers Kenya from the table and holds admitted WDI at `geoId/06` and only Census
    at `geoId/08`. The UN variable holds an admitted WHO facet at Kenya and only an unregistered
    provenance at the USA."""
    bind_catalogue(origin_catalogue())
    places = ["geoId/06", "geoId/08", "country/USA", "country/KEN"]

    present = client.entities_with_data_by_variable([_GDP, _CRS_VARIABLE, UN_MORTALITY], places)

    assert present == {
        _GDP: ["geoId/06", "country/KEN"],
        _CRS_VARIABLE: ["country/KEN"],
        UN_MORTALITY: ["country/KEN"],
    }
    assert UN_MORTALITY not in graph.dcids_sent(OURS_HOST)
    assert set(graph.dcids_sent(UN_HOST)) == {UN_MORTALITY}


def test_presence_by_variable_with_no_variable_or_no_entity_reads_nothing(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    assert client.entities_with_data_by_variable([], ["country/KEN"]) == {}
    assert client.entities_with_data_by_variable([_CRS_VARIABLE], []) == {}
    assert graph.requests == []


@pytest.mark.parametrize("variable", [_CRS_VARIABLE, UN_MORTALITY], ids=["ours", "un"])
def test_presence_by_variable_reads_carry_the_deadline(
    client: OriginGraphClient, bind_catalogue, variable: str
) -> None:
    bind_catalogue(origin_catalogue())

    with pytest.raises(GraphDeadlineExceededError):
        client.entities_with_data_by_variable(
            [variable], ["geoId/06"], deadline=time.monotonic() - 1.0
        )


# -- a UN failure inside a read naming our variables --


def test_a_mixed_facet_read_serves_ours_and_records_the_un_failure(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    graph.un_observation_status = 404
    places = ["country/KEN", "country/USA"]

    with recording_un_blocked_places() as record:
        facets = client.observation_facets_batch([_POPULATION, UN_MORTALITY], places)

    assert _providers(facets[_POPULATION]) == {"country/KEN": [_CRS, _WDI], "country/USA": [_WDI]}
    assert facets[UN_MORTALITY] == {"country/KEN": [], "country/USA": []}
    [failure] = record.failures()
    assert (failure.variables, failure.places) == ((UN_MORTALITY,), tuple(places))
    assert "404" in failure.detail
    assert record.places() == ()


def test_mixed_presence_and_withheld_reads_serve_ours_and_record_the_un_failure(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    graph.un_observation_status = 404

    with recording_un_blocked_places() as record:
        present = client.entities_with_data([_GDP, UN_MORTALITY], ["geoId/06", "country/USA"])
        withheld = client.withheld_provenances([_POPULATION, UN_MORTALITY], ["geoId/06"])

    assert present == ["geoId/06"]
    assert withheld == (_CENSUS,)
    assert [(f.variables, f.places) for f in record.failures()] == [
        ((UN_MORTALITY,), ("country/USA",)),
        ((UN_MORTALITY,), ("geoId/06",)),
    ]


def test_a_un_failure_raises_without_a_record_or_when_the_read_names_only_un_variables(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    graph.un_observation_status = 404

    with pytest.raises(GraphReadError):
        client.observation_facets_batch([_POPULATION, UN_MORTALITY], ["country/KEN"])
    with recording_un_blocked_places() as record, pytest.raises(GraphReadError):
        client.observation_facets_batch([UN_MORTALITY], ["country/KEN"])
    assert record.failures() == ()


# -- the catalogue each call reads --


def test_a_call_admits_with_the_catalogue_bound_at_entry(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    admits_the_unknown_agency = restrictive_catalogue(
        provenances=[_row(_UN_UNKNOWN, UN_SYSTEM, segment="unknown")], scan_places=[]
    )
    graph.on_request = lambda _request: bind_catalogue(admits_the_unknown_agency)

    facets = client.observation_facets_batch([UN_MORTALITY], ["country/USA"])

    assert _providers(facets[UN_MORTALITY]) == {"country/USA": []}


def test_both_halves_run_at_once_and_admit_with_the_callers_catalogue(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    facets = client.observation_facets_batch_many(
        stat_vars=[_POPULATION, UN_MORTALITY], entities=["country/KEN"]
    )

    assert _providers(facets[UN_MORTALITY]) == {"country/KEN": [_UN_WHO]}
    threads = dict(graph.threads)
    assert threads[OURS_HOST] == threading.current_thread().name
    assert threads[UN_HOST].startswith("origin-un")


def test_a_read_from_a_pool_without_the_callers_context_refuses(
    client: OriginGraphClient,
) -> None:
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client.node_labels_batch, ["country/KEN"])
        with pytest.raises(CatalogueNotBound):
            future.result()


# -- caches --


def test_un_reads_cache_for_the_rest_of_the_utc_day(graph: Graph, bind_catalogue) -> None:
    bind_catalogue(origin_catalogue())
    today = [date(2026, 9, 29)]
    with origin_graph_client(graph, today=lambda: today[0]) as origin:
        origin.observation_facets_batch([UN_MORTALITY], ["country/KEN"])
        origin.observation_facets_batch([UN_MORTALITY], ["country/KEN"])
        assert len(graph.observation_requests(UN_HOST)) == 1

        today[0] = date(2026, 9, 30)
        origin.observation_facets_batch([UN_MORTALITY], ["country/KEN"])

    assert len(graph.observation_requests(UN_HOST)) == 2


def test_un_generation_keys_on_the_bound_build_and_utc_date() -> None:
    generation = UnGeneration(today=lambda: date(2026, 9, 29))

    with bound_catalogue(origin_catalogue(build_id="build-a")):
        assert generation.stamp().key == "build-a+2026-09-29"
    # A fresh context has no catalogue bound.
    with pytest.raises(CatalogueNotBound):
        contextvars.Context().run(generation.stamp)


def test_a_request_bound_to_an_older_build_seeds_nothing_into_the_newer_builds_cache(
    graph: Graph, bind_catalogue
) -> None:
    with origin_graph_client(graph) as origin:
        # A request bound to build A finishes its read after the service has loaded build B.
        bind_catalogue(origin_catalogue(build_id="build-a", un_blocked_places=("country/USA",)))
        origin.observation_facets_batch([UN_MORTALITY], ["country/KEN"])

        bind_catalogue(origin_catalogue(build_id="build-b"))
        assert origin.un_blocked_places() == frozenset()
        origin.observation_facets_batch([UN_MORTALITY], ["country/KEN", "country/USA"])

    last = graph.observation_requests(UN_HOST)[-1]
    assert set(last.url.params.get_list("entity.dcids")) == {"country/KEN", "country/USA"}


# -- the factory --


def test_factory_sends_the_token_to_our_mixer_only_and_reads_the_un_by_get(
    graph: Graph, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    with build_graph_client(
        base_url=f"https://{OURS_HOST}/core/api",
        token="secret",
        un_base_url=f"https://{UN_HOST}/core/api",
        transport=httpx.MockTransport(graph.handler),
    ) as origin:
        origin.observation_facets_batch([_POPULATION, UN_MORTALITY], ["country/KEN"])

    [ours] = graph.on(OURS_HOST)
    [un] = graph.on(UN_HOST)
    assert ours.headers["x-graph-token"] == "secret"
    assert "x-graph-token" not in un.headers
    assert un.method == "GET"


@pytest.mark.parametrize(
    ("ours_env", "un_env", "ours_sent", "un_sent"),
    [
        (None, None, ["a"], ["a"]),
        ("true", None, ["a", "a"], ["a"]),
        (None, "true", ["a"], ["a", "a"]),
        ("TRUE", "false", ["a", "a"], ["a"]),
    ],
)
def test_the_factory_doubles_lone_reads_for_the_backends_its_settings_name(
    monkeypatch: pytest.MonkeyPatch,
    ours_env: str | None,
    un_env: str | None,
    ours_sent: list[str],
    un_sent: list[str],
) -> None:
    """Each backend names a lone dcid twice only when its own environment setting is on."""
    for name, value in (
        (DUPLICATE_LONE_NODE_READS_ENV, ours_env),
        (UN_DUPLICATE_LONE_NODE_READS_ENV, un_env),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    sent: dict[str, list[str]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent[request.url.host] = json.loads(request.content)["nodes"]
        return httpx.Response(200, json={"data": {}})

    with build_graph_client(
        base_url=f"https://{OURS_HOST}/core/api",
        token=None,
        un_base_url=f"https://{UN_HOST}/core/api",
        transport=httpx.MockTransport(handler),
    ) as origin:
        origin.post("/v2/node", {"nodes": ["a"], "property": "->*"})
        origin._un.post("/v2/node", {"nodes": ["a"], "property": "->*"})

    assert sent == {OURS_HOST: ours_sent, UN_HOST: un_sent}


def test_the_factory_reads_the_types_of_un_nodes_in_smaller_requests() -> None:
    """The UN front door refuses some batches, so its client names 50 nodes a request."""
    sent: dict[str, list[int]] = {OURS_HOST: [], UN_HOST: []}

    def handler(request: httpx.Request) -> httpx.Response:
        nodes = json.loads(request.content)["nodes"]
        sent[request.url.host].append(len(nodes))
        arcs = {"arcs": {"typeOf": {"nodes": [{"dcid": "Country"}]}}}
        return httpx.Response(200, json={"data": dict.fromkeys(nodes, arcs)})

    nodes = [f"country/{index}" for index in range(120)]
    with build_graph_client(
        base_url=f"https://{OURS_HOST}/core/api",
        token=None,
        un_base_url=f"https://{UN_HOST}/core/api",
        transport=httpx.MockTransport(handler),
    ) as origin:
        origin._ours.node_arcs_many(nodes, properties=("typeOf",))
        origin._un.node_arcs_many(nodes, properties=("typeOf",))

    assert {host: sorted(sizes) for host, sizes in sent.items()} == {
        OURS_HOST: [120],
        UN_HOST: [20, 50, 50],
    }


def test_the_factory_refuses_a_lone_read_setting_it_cannot_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DUPLICATE_LONE_NODE_READS_ENV, "yes")

    with pytest.raises(ValueError, match=DUPLICATE_LONE_NODE_READS_ENV):
        build_graph_client(base_url=f"https://{OURS_HOST}/core/api", token=None)


def test_the_catalogue_protocol_carries_what_routing_reads() -> None:
    catalogue: Catalogue = origin_catalogue(un_system_enabled=False)

    assert catalogue.un_system_enabled is False
    assert catalogue.mixer_domains == ("data-explorer.oecd.org", "datatopics.worldbank.org")
    assert catalogue.is_scan_place("country/KEN")
    assert not catalogue.is_scan_place("geoId/06")


def test_places_the_un_front_door_refuses_are_served_empty_and_exposed(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    graph.refused = {"country/USA"}

    facets = client.observation_facets_batch(
        [_POPULATION, UN_MORTALITY], ["country/KEN", "country/USA"]
    )

    assert _providers(facets[UN_MORTALITY]) == {"country/KEN": [_UN_WHO], "country/USA": []}
    assert _providers(facets[_POPULATION]) == {"country/KEN": [_CRS, _WDI], "country/USA": [_WDI]}
    assert client.un_blocked_places() == {"country/USA"}


def test_places_the_catalogue_found_refused_are_never_sent_to_the_un(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue(un_blocked_places=("country/USA",)))
    graph.refused = {"country/USA"}

    facets = client.observation_facets_batch([UN_MORTALITY], ["country/KEN", "country/USA"])
    present = client.entities_with_data([UN_MORTALITY], ["country/KEN", "country/USA"])

    assert _providers(facets[UN_MORTALITY]) == {"country/KEN": [_UN_WHO], "country/USA": []}
    assert present == ["country/KEN"]
    sent = graph.observation_requests(UN_HOST)
    assert len(sent) == 2
    assert all(r.url.params.get_list("entity.dcids") == ["country/KEN"] for r in sent)
    assert client.un_blocked_places() == {"country/USA"}


# -- recall resolves and refused places --


def test_resolve_indicators_posts_to_the_named_deployment(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())

    client.resolve_indicators("child mortality", target="base_and_custom")
    client.resolve_indicators("child mortality", target="custom_only", un=True)

    (ours,) = graph.on(OURS_HOST)
    (un,) = graph.on(UN_HOST)
    assert json.loads(ours.content) == {
        "nodes": ["child mortality"],
        "resolver": "indicator",
        "target": "base_and_custom",
    }
    assert json.loads(un.content)["target"] == "custom_only"
    assert "x-graph-token" not in un.headers


def test_a_un_resolve_with_the_un_off_sends_nothing(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue(un_system_enabled=False))

    body = client.resolve_indicators("child mortality", target="custom_only", un=True)

    assert body == {"entities": []}
    assert graph.requests == []


def test_un_reads_note_refused_places_for_the_callers_record(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue())
    graph.refused = {"country/USA"}

    with recording_un_blocked_places() as record:
        client.observation_facets_batch([_POPULATION], ["country/USA"])
        assert record.places() == ()
        client.observation_facets_batch([_POPULATION, UN_MORTALITY], ["country/KEN", "country/USA"])
        client.entities_with_data([UN_MORTALITY], ["country/USA", "country/KEN"])

    assert record.places() == ("country/USA",)

    sent = len(graph.requests)
    with recording_un_blocked_places() as later:
        client.observation_facets_batch([UN_MORTALITY], ["country/KEN", "country/USA"])
    assert later.places() == ("country/USA",)
    assert len(graph.requests) == sent  # the facet cache answered


def test_a_refused_place_the_catalogue_found_is_noted_once_a_read_names_it(
    graph: Graph, client: OriginGraphClient, bind_catalogue
) -> None:
    bind_catalogue(origin_catalogue(un_blocked_places=("country/USA",)))

    with recording_un_blocked_places() as record:
        client.entities_with_data([UN_MORTALITY], ["country/KEN"])
        assert record.places() == ()
        client.entities_with_data([UN_MORTALITY], ["country/KEN", "country/USA"])

    assert record.places() == ("country/USA",)
    client.observation_facets_batch([UN_MORTALITY], ["country/USA"])
    assert record.places() == ("country/USA",)


# -- dated facet reads through the wrappers --


def _wrapped(
    wrapper: str, graph: Graph, client: OriginGraphClient, monkeypatch: pytest.MonkeyPatch
) -> GraphReader:
    """The reader `wrapper` names over `graph`: the origin client, the memo a mint reads
    through over it, or Search's live client, whose own transport `graph` answers."""
    if wrapper == "origin":
        return client
    if wrapper == "memo":
        return MemoGraphReader(client, properties=())

    def send(_client: httpx.Client, request: httpx.Request, **_kwargs: object) -> httpx.Response:
        return graph.handler(request)

    monkeypatch.setattr(httpx.Client, "send", send)
    return LiveGraphClient(base=f"https://{OURS_HOST}", un_base_url=f"https://{UN_HOST}/core/api")


@pytest.mark.parametrize("needs_dates", [False, True])
@pytest.mark.parametrize("method", ["variable_facets_batch", "observation_facets_batch_many"])
@pytest.mark.parametrize("wrapper", ["origin", "memo", "live"])
def test_a_wrapped_facet_read_selects_dates_only_when_asked(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    monkeypatch: pytest.MonkeyPatch,
    wrapper: str,
    method: str,
    needs_dates: bool,
) -> None:
    bind_catalogue(origin_catalogue())
    reader = _wrapped(wrapper, graph, client, monkeypatch)

    if method == "variable_facets_batch":
        reader.variable_facets_batch(
            stat_var=_POPULATION, entities=["country/USA"], needs_dates=needs_dates
        )
    else:
        reader.observation_facets_batch_many(
            stat_vars=[_POPULATION], entities=["country/USA"], needs_dates=needs_dates
        )

    (request,) = graph.observation_requests(OURS_HOST)
    select = set(json.loads(request.content)["select"])
    assert ({"date", "value"} <= select) is needs_dates


# -- a declared default method --

_CLIMATE_RECEIVED = "Amount_FinancialObligation_Commitment_ClimateChange_Nominal"
_ONE_WEIGHTING = "ONEClimateFinanceWeighting"
"""A ONE Data Climate Finance received StatVar and the method its pipeline declares as its
default: the climate finance export writes `defaultMeasurementMethod:
dcid:ONEClimateFinanceWeighting` on it, and its observations carry the same method."""


@pytest.mark.parametrize("wrapper", ["origin", "memo", "live"])
def test_a_held_variables_declared_method_comes_from_its_arc_rows_with_no_request(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    monkeypatch: pytest.MonkeyPatch,
    wrapper: str,
) -> None:
    """A variable the catalogue holds answers its `defaultMeasurementMethod` arc from the held
    rows, a variable without the arc and every other axis answer no policy, and no read sends
    either backend a request."""
    declaring = {
        "typeOf": {"nodes": [_STATVAR]},
        "defaultMeasurementMethod": {"nodes": [{"dcid": _ONE_WEIGHTING}]},
    }
    bind_catalogue(origin_catalogue(overlaps=(_CLIMATE_RECEIVED,)))
    reader = _wrapped(wrapper, graph, client, monkeypatch)

    with bound_release(origin_release({_CLIMATE_RECEIVED: declaring, _CRS_VARIABLE: _CRS_ARCS})):
        policies = {
            (variable, axis): reader.default_facet_policy(stat_var=f"dcid:{variable}", axis=axis)
            for variable in (_CLIMATE_RECEIVED, _CRS_VARIABLE)
            for axis in ("provenance", "measurementMethod", "unit")
        }

    assert {key: policy for key, policy in policies.items() if policy is not None} == {
        (_CLIMATE_RECEIVED, "measurementMethod"): FacetDefaultPolicy(
            resolved_ref=_ONE_WEIGHTING,
            policy_node="defaultMeasurementMethod",
            policy_version="1",
            selection_reason="graph_declared",
        )
    }
    assert graph.requests == []


def test_declared_methods_read_unheld_variables_in_one_request(
    graph: Graph, client: OriginGraphClient, bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Search reads every admitted variable's declared method at once
    (`facet_policy.read_declared_policies`): a variable the catalogue holds answers from its
    arc rows, and the variables it does not hold go to the graph in one request."""
    unheld = [f"TESTFIXTURE/DeclaredMethods/Unheld{i}" for i in range(3)]
    graph.labels.update({dcid: dcid for dcid in unheld})
    declaring = {
        "typeOf": {"nodes": [_STATVAR]},
        "defaultMeasurementMethod": {"nodes": [{"dcid": _ONE_WEIGHTING}]},
    }
    bind_catalogue(origin_catalogue(overlaps=(_CLIMATE_RECEIVED,)))
    reader = _wrapped("live", graph, client, monkeypatch)
    assert isinstance(reader, LiveGraphClient)

    with bound_release(origin_release({_CLIMATE_RECEIVED: declaring})):
        declared = read_declared_policies(reader, [_CLIMATE_RECEIVED, *unheld], deadline=None)

    assert declared == {
        _CLIMATE_RECEIVED: {
            "measurementMethod": FacetDefaultPolicy(
                resolved_ref=_ONE_WEIGHTING,
                policy_node="defaultMeasurementMethod",
                policy_version="1",
                selection_reason="graph_declared",
            )
        }
    }
    assert [wire_nodes(json.loads(r.content)) for r in graph.on(OURS_HOST)] == [unheld]


# -- a growth rate's stated unit --

_GROWTH_TABLES = build_arc_tables(
    dfo={},
    base={_GDP: {"statType": {"nodes": [{"dcid": "growthRate", "types": ["Property"]}]}}},
    schema={},
)
"""`_GDP` typed a growth rate, whose WDI facet states no unit."""


@pytest.mark.parametrize(
    ("tables", "unit"),
    [(_GROWTH_TABLES, "Percent"), (EMPTY_ARC_TABLES, None)],
    ids=["growth-rate", "no-stat-type"],
)
def test_a_facet_stating_no_unit_reads_in_the_unit_its_stat_type_fixes(
    graph: Graph,
    client: OriginGraphClient,
    bind_catalogue,
    tables: ArcTables,
    unit: str | None,
) -> None:
    """A WDI growth rate's facet the source serves with no unit is admitted in `Percent`, as
    the `statType` the catalogue's arc tables state fixes it, under its upstream facet id.
    A resubmit binding the unit a preview showed (`identity_unit_held_reads`) keeps it and
    empties no place. A variable the tables type nothing keeps the facet unitless."""
    bind_catalogue(origin_catalogue(arcs=tables))
    with unit_lifted_reads():
        (upstream,) = client.observation_facets(stat_var=_GDP, entity="geoId/06")

    (facet,) = client.observation_facets(stat_var=_GDP, entity="geoId/06")
    with identity_unit_held_reads(
        {"unit": IdentityBindingValue(ref="Percent")}, members=[_GDP]
    ) as emptied:
        held = client.observation_facets(stat_var=_GDP, entity="geoId/06")

    assert (facet.unit, facet.facet_id) == (unit, upstream.facet_id)
    assert [f.facet_id for f in held] == ([upstream.facet_id] if unit else [])
    assert emptied is not None and bool(emptied.pairs()) is (unit is None)
