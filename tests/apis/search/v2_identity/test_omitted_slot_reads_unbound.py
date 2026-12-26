"""A version 2 definition read by the engine: a family property it omits reads as unbound,
and an `absent` slot reads as excluded.

The world is India's nominal GDP on the offline fixture graph. Its members assert
`activitySource`, and the US industry series among them assert `naics` too. The family
`gdp` holds both properties. A spec1 identity binding `activitySource` unbound and naming no
`naics` elects the national series alone, since spec1 reads an omitted property as excluded.
Imported (`import_v1`), it states the family, writes `naics` absent and omits
`activitySource`, which version 2 reads as unbound. Described, it must elect the same
members; with its `naics` slot deleted it must elect what spec1 elects with `naics` unbound.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Reference, import_v1
from dfo_apis.datasets.serving.builds.engine_query import scope_to_family
from dfo_apis.search.models.request import DatasetResubmitInput, ResolveRequest
from dfo_apis.search.models.response import Part
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.v2 import Taxonomy, canonical_projection
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from search.engine.entry.describe import DescribeEntry, DescribeInput, DescribeRequest
from tests.apis.search.support._base_identity import GDP_SHAPE
from tests.apis.search.support._harness import offline_resolve
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.fixtures import FakeGraph, fixture_provenance_names

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_listed_catalogue",
    "_gdp_family",
)

_NATIONAL = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"


@pytest.fixture
def _listed_catalogue(bind_catalogue, serve_catalogue) -> None:
    catalogue = listing(fixture_provenance_names("dc/base/IndiaCensus"))
    bind_catalogue(catalogue)
    serve_catalogue(catalogue)


@pytest.fixture
def _gdp_family() -> Iterator[None]:
    """The packaged rules with one family over the fixture's nominal GDP five-tuple."""
    taxonomy = Taxonomy.model_validate(
        {
            "families": [
                {
                    "id": "gdp",
                    "five_tuple": "EconomicActivity|amount|measuredValue|Nominal|",
                    "datasets": [],
                    "properties": ["activitySource", "naics"],
                }
            ]
        }
    )
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    with patch.object(runtime, "runtime_rules", return_value=rules):
        yield


def _spec1(*slots: tuple[str, str]) -> dict[str, Any]:
    """India's nominal GDP at spec1, each of `slots` a (property, state) unbound slot."""
    return identity.build_projection(
        {
            "identity_version": identity.IDENTITY_VERSION,
            "shape": GDP_SHAPE,
            "slots": [{"property": prop, "binding": {"state": state}} for prop, state in slots],
            "entities": {"observationAbout": ["country/IND"]},
            "requested_window": {"kind": "all"},
        }
    )


def _imported(document: dict[str, Any]) -> dict[str, Any]:
    """`document` imported to version 2 under the test family, as the registry stores it."""
    rules = runtime.runtime_rules()
    ref = Reference(key="gdp", spec_id=identity.spec_id_from_value(document), definition=document)
    return canonical_projection(import_v1(ref, rules.baseline, rules), rules=rules)


def _resubmitted(document: dict[str, Any]) -> Part:
    """The part a spec1 identity entry answers for `document`."""
    entry = {"entry_kind": "identity", "variable_text": "gdp", "identity": document}
    (part,) = offline_resolve(
        ResolveRequest(input=DatasetResubmitInput.model_validate({"entries": [entry]})),
        identity_version=2,
    ).parts
    return part


def _described(document: dict[str, Any], *, graph: FakeGraph | None = None) -> Part:
    """The part the describe entry answers for the stored version 2 `document`, on `graph`
    or the fixture graph."""
    stored = BaseIdentity.model_validate(document)
    entry = DescribeEntry(dataset_id=identity_spec_id(stored), identity=stored)
    (part,) = offline_resolve(
        DescribeRequest(input=DescribeInput(entry=entry)), identity_version=2, graph=graph
    ).parts
    return part


def _election(part: Part) -> tuple[int | None, list[str]]:
    """The size of the population `part` elected and the members it serves at India."""
    assert part.status == "definite", part.status
    resolved = part.spec.resolved
    return resolved.shape.member_count, sorted(member.ref.ref for member in resolved.members)


def _without(document: dict[str, Any], prop: str) -> dict[str, Any]:
    slots = [slot for slot in document["slots"] if slot["property"] != prop]
    assert len(slots) == len(document["slots"]) - 1
    return {**document, "slots": slots}


def test_an_imported_definition_elects_the_members_its_spec1_identity_elects():
    posted = _spec1(("activitySource", "unbound"))
    stored = _imported(posted)
    assert stored["family"] == "gdp"
    assert stored["slots"] == [{"property": "naics", "binding": {"state": "absent"}}]

    described = _described(stored)

    assert _election(described) == _election(_resubmitted(posted)) == (1, [_NATIONAL])
    stored_id = identity_spec_id(BaseIdentity.model_validate(stored))
    assert described.spec.spec_id == stored_id
    # The resubmit door reads the same member query and mints the posted definition.
    resubmitted = _resubmitted(stored)
    assert _election(resubmitted) == (1, [_NATIONAL])
    assert resubmitted.spec.spec_id == stored_id


def test_a_deleted_absent_slot_reads_its_property_unbound():
    stored = _without(_imported(_spec1(("activitySource", "unbound"))), "naics")

    elected, served = _election(_described(stored))

    open_naics = _spec1(("activitySource", "unbound"), ("naics", "unbound"))
    assert (elected, served) == _election(_resubmitted(open_naics))
    # The US industry series join the population; India has data for the national one.
    assert elected is not None and elected > 1
    assert served == [_NATIONAL]


def test_an_omitted_family_property_stays_definite_where_spec1_finds_no_slice():
    stored = _imported(_spec1(("activitySource", "unbound")))
    assert "activitySource" not in {slot["property"] for slot in stored["slots"]}

    # Spec1 reads the omitted property as excluded, and every member asserts it.
    assert _resubmitted(_spec1()).status != "definite"
    assert _election(_described(stored)) == (1, [_NATIONAL])


_WDI = "dc/base/WorldDevelopmentIndicators"


def _gdp_published_by_wdi() -> FakeGraph:
    """The fixture graph with India's nominal GDP facets each carrying the provenance the
    recorded GDP-ratio facets at India carry, the World Development Indicators."""
    fixtures = Path(__file__).parents[3] / "fixtures"
    obs = json.loads((fixtures / "graph_obs.json").read_text())
    nodes = json.loads((fixtures / "graph_nodes.json").read_text())
    key = f"{_NATIONAL}|country/IND"
    obs[key] = [facet | {"provenanceId": _WDI} for facet in obs[key]]
    return FakeGraph(nodes=nodes, obs=obs)


@pytest.mark.parametrize(
    ("dataset", "described"),
    [(_WDI, True), ("dc/base/IndiaCensus", False)],
    ids=["in-family", "out-of-family"],
)
def test_a_describe_reads_the_facets_a_build_of_the_definition_reads(dataset, described):
    """The family names one dataset. A facet outside it is one the build's member read does
    not admit (`scope_to_family`), and the describe refuses it too."""
    family = runtime.runtime_rules().working.families[0]
    taxonomy = Taxonomy(families=(family.model_copy(update={"datasets": frozenset({dataset})}),))
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    stored = _imported(_spec1(("activitySource", "unbound")))
    with patch.object(runtime, "runtime_rules", return_value=rules):
        definition = StoredDefinition(
            spec_id=identity_spec_id(BaseIdentity.model_validate(stored)),
            schema_version=1,
            identity=stored,
            identity_bytes=b"{}",
            identity_digest="sha256:test",
            identity_version="2",
        )
        member = MaterialisationRequest(
            stat_var=_NATIONAL,
            role_bindings={},
            declared_roles=(),
            facet_bindings={},
            window=RequestedWindow(kind="all"),
        )
        (built,) = scope_to_family(definition, [member])
        assert built.candidate_filter is not None
        wdi = Facet(obs_count=1, earliest_date="2020", latest_date="2020", provenance_id=_WDI)
        assert built.candidate_filter(wdi) is described
        part = _described(stored, graph=_gdp_published_by_wdi())
    if described:
        assert _election(part) == (1, [_NATIONAL])
    else:
        assert part.status != "definite"


_CENSUS = "dc/base/IndiaCensus"


def _gdp_published_by_two_sources() -> FakeGraph:
    """The fixture graph with India's nominal GDP published by the World Development
    Indicators, every recorded facet, and by the India census over one recorded facet, the
    census covering fewer years, so an election among both elects the World Bank's."""
    fixtures = Path(__file__).parents[3] / "fixtures"
    obs = json.loads((fixtures / "graph_obs.json").read_text())
    nodes = json.loads((fixtures / "graph_nodes.json").read_text())
    key = f"{_NATIONAL}|country/IND"
    recorded = obs[key]
    obs[key] = [facet | {"provenanceId": _WDI} for facet in recorded] + [
        recorded[-1] | {"provenanceId": _CENSUS}
    ]
    return FakeGraph(nodes=nodes, obs=obs)


def _family_of(dataset: str) -> runtime.IdentityRules:
    family = runtime.runtime_rules().working.families[0]
    taxonomy = Taxonomy(families=(family.model_copy(update={"datasets": frozenset({dataset})}),))
    return runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})


@pytest.mark.parametrize("dataset", [_WDI, _CENSUS])
def test_a_describe_elects_the_source_a_build_of_the_definition_reads(dataset):
    """Two sources publish the member. The family names one, the one a build reads
    (`scope_to_family`), and the describe elects it, whichever covers more."""
    stored = _imported(_spec1(("activitySource", "unbound")))
    with patch.object(runtime, "runtime_rules", return_value=_family_of(dataset)):
        part = _described(stored, graph=_gdp_published_by_two_sources())
    assert part.status == "definite", part.status
    observations = part.spec.resolved.observations
    sources = {
        ref.ref
        for series in (observations.series if observations else [])
        for ref in series.source_refs
    } | {ref.ref for ref in part.spec.resolved.trace.resolved_sources}
    assert sources == {dataset}
