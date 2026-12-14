"""Fixtures for options-route tests.

The life-expectancy shape is a fixture-only five-tuple absent from the fixture index, so
population comes from graph arcs. The GDP shape carries currency facets for elected-unit
convertibility tests.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from dfo_apis.search.models.doors.options_door import (
    OptionsFor,
    OptionsRequest,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingUnbound,
    IdentityShapeSchema,
    IdentitySlot,
    IdentityWindowAll,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet as MaterialiseFacet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._search_app import search_app
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

LIFE_EXPECTANCY_SHAPE = IdentityShapeSchema(
    population_type="Person", measured_property="lifeExpectancy", stat_type="measuredValue"
)
LIFE_EXPECTANCY_SV = "LifeExpectancy_Person"
LIFE_EXPECTANCY_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    LIFE_EXPECTANCY_SV: {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("lifeExpectancy",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": (),
        "observationProperties": (),
    },
}
LIFE_EXPECTANCY_SUBJECTS = {
    ("lifeExpectancy", "measuredProperty"): SubjectPage(
        dcids=(LIFE_EXPECTANCY_SV,), truncated=False
    )
}

KENYA_DCID = "country/KEN"
_UGANDA_DCID = "country/UGA"

_PLACE_NODES = {
    KENYA_DCID: {"label": "Kenya", "type": "Country"},
    _UGANDA_DCID: {"label": "Uganda", "type": "Country"},
}
_PLACE_CHILDREN = {"Earth": {"Country": [KENYA_DCID, _UGANDA_DCID]}}
# Kenya alone has data, so union options must exclude Uganda.
_PLACE_OBS = {
    f"{LIFE_EXPECTANCY_SV}|{KENYA_DCID}": [
        {"earliestDate": "1960", "latestDate": "2024", "obsCount": 65},
    ],
}
_PLACE_FACETS = {
    (LIFE_EXPECTANCY_SV, KENYA_DCID): [
        MaterialiseFacet(
            facet_id="f1",
            provenance_id="dc/base/TestProvenance",
            measurement_method=None,
            unit=None,
            obs_count=65,
            earliest_date="1960",
            latest_date="2024",
        )
    ],
}


def place_graph() -> FakeGraph:
    return FakeGraph(
        nodes=_PLACE_NODES,
        obs=_PLACE_OBS,
        detect={},
        resolve={},
        children=_PLACE_CHILDREN,
        enum_members={},
    )


_ACTIVITY_SOURCE_PROP = "activitySource"

# This shape has no fixture-index row, so population comes from graph arcs.
GDP_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "EconomicActivity",
    "measured_property": "amount",
    "stat_type": "measuredValue",
    "measurement_qualifier": "Nominal",
}

_STANDARD_GDP_SV = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"


def gdp_sv_node() -> dict:
    fixture_path = Path(__file__).parents[3] / "fixtures" / "graph_nodes.json"
    with open(fixture_path) as f:
        return json.load(f)[_STANDARD_GDP_SV]


# Guatemala and the United States are the place options. The GDP node supplies
# the source copied by the second-StatVar fixture.
GDP_PLACE_NODES = {
    _STANDARD_GDP_SV: gdp_sv_node(),
    "country/GTM": {"label": "Guatemala", "type": "Country"},
    "country/USA": {"label": "United States", "type": "Country"},
}

GDP_PLACE_CHILDREN = {
    "Earth": {"Country": ["country/GTM", "country/USA"]},
}


def _standard_place_identity(
    entities: dict[str, list[str]] | None = None,
    *,
    activity_source_refs: list[str] | None = None,
) -> BaseIdentity:
    # The set does not create the extra members; it keeps the identity grammar valid when
    # tests narrow a multi-member family to selected activitySource values.
    binding = (
        IdentityBindingSet(refs=activity_source_refs)
        if activity_source_refs is not None
        else IdentityBindingUnbound()
    )
    return BaseIdentity(
        shape=GDP_SHAPE,
        slots=[IdentitySlot(property=_ACTIVITY_SOURCE_PROP, binding=binding)],
        entities=entities or {},
        requested_window=IdentityWindowAll(),
    )


def standard_place_request(
    *,
    entities: dict[str, list[str]] | None = None,
    scope: str | None = None,
    activity_source_refs: list[str] | None = None,
    include_coverage: bool = False,
) -> OptionsRequest:
    return OptionsRequest(
        identity=_standard_place_identity(entities, activity_source_refs=activity_source_refs),
        **{"for": OptionsFor(role="observationAbout", scope=scope)},
        include_coverage=include_coverage,
    )


def place_materialise_graph() -> FakeGraphReader:
    """Serve member arcs and coverage facets through one graph double."""
    return FakeGraphReader(
        arcs=LIFE_EXPECTANCY_ARCS, subjects=LIFE_EXPECTANCY_SUBJECTS, facets=_PLACE_FACETS
    )


def options_identity(
    *,
    entities: dict[str, list[str]] | None = None,
    requested_window: IdentityWindowAll | None = None,
) -> BaseIdentity:
    return BaseIdentity(
        shape=LIFE_EXPECTANCY_SHAPE,
        slots=[],
        entities=entities or {},
        requested_window=requested_window or IdentityWindowAll(),
    )


def options_request(
    *,
    entities: dict[str, list[str]] | None = None,
    scope: str | None = None,
    include_coverage: bool = False,
    role: str = "observationAbout",
) -> OptionsRequest:
    return OptionsRequest(
        identity=options_identity(entities=entities),
        **{"for": OptionsFor(role=role, scope=scope)},
        include_coverage=include_coverage,
    )


def pin_arm_options_request() -> OptionsRequest:
    """Build a pinned identity rejected before population derivation."""
    identity = BaseIdentity(
        shape={"kind": "stat_var", "id": LIFE_EXPECTANCY_SV},
        slots=[],
        entities={},
        requested_window=IdentityWindowAll(),
    )
    return OptionsRequest(identity=identity, **{"for": OptionsFor(role="observationAbout")})


def options_client(
    *,
    sdmx: FakeSdmxClient | None = None,
    materialise_graph: FakeGraphReader | None = None,
) -> TestClient:
    graph = place_graph()
    app = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        llm=FakeLLM(),
        sdmx=sdmx if sdmx is not None else FakeSdmxClient(observations={}),
        materialise_graph=(
            materialise_graph if materialise_graph is not None else place_materialise_graph()
        ),
    )
    return TestClient(app, raise_server_exceptions=False)
