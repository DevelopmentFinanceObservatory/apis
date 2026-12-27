"""End-to-end tests for resolved.facets in buffered, SSE, and resubmit responses."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from search.engine.core import resolve_async
from tests.apis.search.support._base_identity import (
    PERSON_COUNT_SHAPE,
    make_identity,
    subject_entity,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
    run_pinned,
    with_member_arcs,
)
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# ---------------------------------------------------------------------------
# Preview-enabled definite responses publish resolved facets on every transport.
# ---------------------------------------------------------------------------


_PERSON_ETH_OBS: dict = {
    "Count_Person|country/ETH": [
        {
            "earliestDate": "1960",
            "latestDate": "2024",
            "obsCount": 65,
            "provenanceId": "dc/base/WorldDevelopmentIndicators",
        },
        {
            "earliestDate": "1960",
            "latestDate": "2023",
            "obsCount": 58,
            "provenanceId": "dc/base/WikidataPopulation",
            "measurementMethod": "WikidataPopulation",
        },
        {
            "earliestDate": "2002",
            "latestDate": "2022",
            "obsCount": 11,
            "provenanceId": "dc/base/EthiopiaStatistics",
        },
        {
            "earliestDate": "2000",
            "latestDate": "2016",
            "obsCount": 17,
            "provenanceId": "dc/base/Subnational_Demographics_Stats",
            "measurementMethod": "WorldBankSubnationalPopulationEstimate",
        },
    ],
}


def _person_eth_materialise_double():
    """Builds materialise facets from graph summaries without point rows."""
    return materialise_double_from_obs(_PERSON_ETH_OBS)


def _person_eth_resubmit_input(facets: dict | None = None) -> dict:
    """Builds an Ethiopia resubmit entry with four measurement-method facets."""
    entities = [subject_entity("country/ETH", "Ethiopia")]
    explicit_facets = None
    if facets is not None:
        explicit_facets = BaseIdentity.model_validate(
            {
                "shape": PERSON_COUNT_SHAPE,
                "slots": [],
                "entities": {},
                "requested_window": {"kind": "all"},
                "facets": facets,
            }
        ).facets
    result = {
        "entry_kind": "identity",
        "variable_text": "population of Ethiopia",
        "identity": make_identity(
            PERSON_COUNT_SHAPE,
            entities=entities,
            explicit_facets=explicit_facets,
        ).model_dump(mode="json"),
    }
    return result


def test_preview_enabled_buffered_definite_populates_resolved_facets_with_fallback_basis():
    """An unbound resubmit aggregates fallback facets from its series data."""
    materialise_graph, materialise_sdmx = _person_eth_materialise_double()
    result = run_pinned(
        resolve_async(
            ResolveRequest(
                input=DatasetResubmitInput(
                    entries=[ResubmitIdentityEntry(**_person_eth_resubmit_input())]
                ),
                response_options=ResolveOptions(include_observations=True),
            ),
            identity_version="spec1",
            graph=FakeGraph(),
            llm=FakeLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=with_member_arcs(materialise_graph, FakeGraph()),
            materialise_sdmx=materialise_sdmx,
        )
    ).parts[0]
    assert result.status == "definite"
    facets = result.spec.resolved.facets
    assert facets["provenance"].basis == "fallback"
    assert facets["provenance"].ref == "dc/base/WorldDevelopmentIndicators"
