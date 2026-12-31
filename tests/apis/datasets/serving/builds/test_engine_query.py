"""The query a version build hands the build core (`builds.engine_query`), over the contract's
fixture taxonomy and identity vectors."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.execution.v2_jobs import not_buildable_problem
from dfo_apis.datasets.identities.import_v1 import Reference, import_base
from dfo_apis.datasets.serving.builds.engine_query import (
    DefinitionNotBuildable,
    legacy_build_definition,
    scope_to_family,
    sharing_years,
)
from dfo_apis.search.retrieval.plans.plan_kinds import names_places
from dfo_apis.stores.specs import definition_plan as definition_plan_module
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.v2 import prepare_definition, project_v1
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import CRS, CRS_INCLUSIVE
from dfo_data_tools.materialise.facets.candidates import ElectedDataset
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from search.engine.region import resubmit_request

_CONTRACT = Path(__file__).resolve().parents[5] / "contract"
_TAXONOMY = runtime.Taxonomy.model_validate_json(
    (_CONTRACT / "identity-v2" / "taxonomy.fixture.json").read_bytes()
)
_RULES = runtime.IdentityRules(baseline=_TAXONOMY, working=_TAXONOMY, aliases={})
_SCHEMA_SHAPE = {
    "measure": "amount",
    "population_type": "FinancialFlow",
    "stat_type": "measuredValue",
}


@pytest.fixture(autouse=True)
def _fixture_rules():
    with (
        patch.object(runtime, "runtime_rules", return_value=_RULES),
        patch.object(runtime, "opens_new_definitions", return_value=True),
    ):
        yield


def _stored(definition: dict) -> StoredDefinition:
    """`definition` as the registry reads it back (`reader.read_stored_definitions`)."""
    spec_id, canonical = prepare_definition(definition, rules=_RULES)
    return StoredDefinition(
        spec_id=spec_id,
        schema_version=1,
        identity=runtime.registry_projection(json.loads(canonical), "2"),
        identity_bytes=canonical,
        identity_digest="sha256:test",
        identity_version="2",
    )


def _legacy_vectors() -> list[tuple[str, dict]]:
    expected = json.loads((_CONTRACT / "identity-v2" / "legacy.json").read_bytes())
    vectors = []
    for name, target in expected.items():
        if target is None:
            continue
        vector = json.loads((_CONTRACT / "vectors" / "identity" / f"{name}.json").read_bytes())
        if "input_bytes" in vector:
            document = identity.parse_identity_bytes(bytes.fromhex(vector["input_bytes"]))
        else:
            document = vector["input"]
        assert isinstance(document, dict)
        vectors.append((name, document))
    return vectors


def test_the_build_reads_the_version_1_query_of_every_imported_vector():
    vectors = _legacy_vectors()
    assert len(vectors) == 58
    for name, document in vectors:
        reference = Reference(
            key=name, definition=document, spec_id=identity.spec_id_from_value(document)
        )
        canonical = import_base(reference, _TAXONOMY, _TAXONOMY, {})
        stored = _stored(json.loads(canonical))
        if name == "limit-schema-roles-at-limit":  # Its roles are made up.
            with pytest.raises(DefinitionNotBuildable, match="a role other than"):
                legacy_build_definition(stored)
            continue
        assert legacy_build_definition(stored).identity == project_v1(document, _RULES), name


def test_a_version_1_definition_is_its_own_query():
    stored = StoredDefinition(
        spec_id="spec_" + "0" * 32,
        schema_version=1,
        identity={"identity_version": "spec1"},
        identity_bytes=b"{}",
        identity_digest="sha256:test",
    )
    assert legacy_build_definition(stored) is stored


def test_a_definition_the_build_cannot_read_refuses():
    definition = {
        "facets": {"provenance": None, "unit": "USD"},
        "identity_version": 2,
        "roles": {"recipient": ["country/KEN"]},
        "shape": {"variable": "MalariaGrantDisbursements"},
        "window": {"kind": "all"},
    }
    with pytest.raises(DefinitionNotBuildable) as refusal:
        legacy_build_definition(_stored(definition))
    assert not_buildable_problem(refusal.value)["code"] == "requested_option_unavailable"


def test_a_definition_leaving_party_totals_out_reads_the_query_of_its_kept_twin():
    left_out = {
        "family": "test-flow",
        "identity_version": 2,
        "open_roles": ["provider"],
        "party_totals": "left_out",
        "shape": _SCHEMA_SHAPE,
        "window": {"kind": "all"},
    }
    stored = _stored(left_out)
    query = legacy_build_definition(stored)
    assert query.spec_id == stored.spec_id
    assert (
        query.identity
        == legacy_build_definition(_stored(left_out | {"party_totals": "kept"})).identity
    )


def _request(dataset: str | None) -> MaterialisationRequest:
    return MaterialisationRequest(
        stat_var="dcid:Member",
        role_bindings={},
        declared_roles=(),
        facet_bindings={},
        window=RequestedWindow(kind="all"),
        dataset=None
        if dataset is None
        else ElectedDataset(provenance=dataset, provenances=(dataset,), recorded_provenances=()),
    )


def _facet(provenance: str | None) -> Facet:
    return Facet(obs_count=1, earliest_date="2020", latest_date="2020", provenance_id=provenance)


_PINNED = {
    "facets": {"provenance": "OECD_DAC2A", "unit": "USD"},
    "identity_version": 2,
    "roles": {"recipient": ["country/KEN"]},
    "shape": {"variable": "MalariaGrantDisbursements"},
    "window": {"kind": "all"},
}
_FAMILY = {
    "family": "test-flow",
    "identity_version": 2,
    "shape": _SCHEMA_SHAPE,
    "window": {"kind": "all"},
}


@pytest.mark.parametrize(
    ("definition", "datasets", "refused"),
    [
        (_FAMILY, ("provenance/testFlow",), False),
        (_FAMILY, ("provenance/testFlow", "OECD_DAC2A"), True),
        (_PINNED, ("OECD_DAC2A", None), False),
    ],
    ids=["in-family", "outside-family", "no-family"],
)
def test_elected_members_must_come_from_the_stated_family(definition, datasets, refused):
    stored = _stored(definition)
    requests = [_request(name) for name in datasets]
    if refused:
        with pytest.raises(DefinitionNotBuildable) as refusal:
            scope_to_family(stored, requests)
        assert not_buildable_problem(refusal.value)["code"] == "requested_option_unavailable"
    else:
        assert scope_to_family(stored, requests) == requests


def test_a_graph_read_member_reads_only_facets_of_the_stated_family():
    graph_read = _request(None)
    (scoped,) = scope_to_family(_stored(_FAMILY), [graph_read])
    assert scoped.candidate_filter is not None
    assert scoped.candidate_filter(_facet("provenance/testFlow"))
    assert not scoped.candidate_filter(_facet("OECD_DAC2A"))
    assert not scoped.candidate_filter(_facet(None))


def test_the_describe_scope_and_the_build_admit_a_member_provenance_the_release_adds():
    """A member provenance the bound release's code index lists under the family's dataset,
    which the taxonomy's `Family.members` predates: the describe's and the options' catalogue
    scope (`resubmit_request.plan_scoped_reads`) and the build's facet filter
    (`scope_to_family`) both admit it, so an entity offered through it builds with data."""
    later = "member/testFlowLater"
    index = SimpleNamespace(
        provenances_of=lambda dataset: {"provenance/testFlow": (later,)}.get(dataset, (dataset,))
    )
    stored = _stored(_FAMILY)
    scopes: list[frozenset[str] | None] = []

    def recorded(allowed: frozenset[str] | None) -> nullcontext[None]:
        scopes.append(allowed)
        return nullcontext()

    with (
        patch.object(definition_plan_module, "get_index", return_value=index),
        patch.object(resubmit_request, "get_index", return_value=index),
        patch.object(resubmit_request, "scoped_reads", side_effect=recorded),
    ):
        plan = definition_plan_module.definition_plan(stored.identity)
        with resubmit_request.plan_scoped_reads(plan):
            pass
        (scoped,) = scope_to_family(stored, [_request(None)])
        assert scoped.candidate_filter is not None
        built = {
            provenance: scoped.candidate_filter(_facet(provenance))
            for provenance in (later, "provenance/testFlow", "OECD_DAC2A")
        }
    (scope,) = scopes
    assert scope is not None
    described = {provenance: provenance in scope for provenance in built}
    assert described == built == {later: True, "provenance/testFlow": True, "OECD_DAC2A": False}


def test_a_graph_read_family_keeps_the_filter_a_member_already_has():
    graph_read = replace(_request(None), candidate_filter=lambda facet: facet.unit == "USD")
    (scoped,) = scope_to_family(_stored(_FAMILY), [graph_read])
    assert scoped.candidate_filter is not None
    assert scoped.candidate_filter(replace(_facet("provenance/testFlow"), unit="USD"))
    assert not scoped.candidate_filter(replace(_facet("provenance/testFlow"), unit="EUR"))


def test_a_searched_base_family_builds_from_its_graph_read_members():
    """The definition route 4 answers for "Life expectancy at birth by place", over the
    packaged taxonomy, whose family lists the base provenances publishing its variables.
    Loading that taxonomy takes about a second."""
    rules = runtime.load_rules(Path(runtime.__file__).with_name("taxonomy"))
    definition = {
        "family": "@Person|lifeExpectancy|measuredValue||",
        "identity_version": 2,
        "shape": {
            "measure": "lifeExpectancy",
            "population_type": "Person",
            "stat_type": "measuredValue",
        },
        "window": {"kind": "all"},
    }
    with patch.object(runtime, "runtime_rules", return_value=rules):
        spec_id, canonical = prepare_definition(definition, rules=rules)
        assert spec_id == "spec_999860e798252a3368e08288150a61bc"
        stored = StoredDefinition(
            spec_id=spec_id,
            schema_version=1,
            identity=runtime.registry_projection(json.loads(canonical), "2"),
            identity_bytes=canonical,
            identity_digest="sha256:test",
            identity_version="2",
        )
        legacy_build_definition(stored)
        (scoped,) = scope_to_family(stored, [_request(None)])
    assert scoped.candidate_filter is not None
    assert scoped.candidate_filter(_facet("dc/base/WorldDevelopmentIndicators"))
    assert not scoped.candidate_filter(_facet("dc/base/UN_SDG"))


def test_a_family_the_taxonomy_no_longer_states_refuses_the_build():
    stored = _stored(_FAMILY)
    without = runtime.Taxonomy(families=())
    rules = runtime.IdentityRules(baseline=without, working=without, aliases={})
    with (
        patch.object(runtime, "runtime_rules", return_value=rules),
        pytest.raises(DefinitionNotBuildable) as refusal,
    ):
        legacy_build_definition(stored)
    assert not_buildable_problem(refusal.value)["code"] == "requested_option_unavailable"


def test_the_crs_inclusive_composite_builds_from_both_component_datasets():
    """The shipped CRS-inclusive composite over the packaged taxonomy: its family is the
    CRS's, and its imputed component reads ONE's imputed multilateral table, which the family
    lists among its composite sources, not its datasets. A third dataset stays refused."""
    rules = runtime.load_rules(Path(runtime.__file__).with_name("taxonomy"))
    definition = {
        "facets": {"provenance": CRS_INCLUSIVE},
        "family": f"{CRS}@FinancialFlow|amount|measuredValue|Nominal|",
        "identity_version": 2,
        "roles": {"provider": ["country/DEU"]},
        "shape": {
            "measure": "amount",
            "measurement_qualifier": "Nominal",
            "population_type": "FinancialFlow",
            "stat_type": "measuredValue",
        },
        "window": {"kind": "all"},
    }
    imputed = next(
        r.dataset for r in DECLARED_COMPOSITES[CRS_INCLUSIVE].components if r.dataset != CRS
    )
    with patch.object(runtime, "runtime_rules", return_value=rules):
        spec_id, canonical = prepare_definition(definition, rules=rules)
        stored = StoredDefinition(
            spec_id=spec_id,
            schema_version=1,
            identity=runtime.registry_projection(json.loads(canonical), "2"),
            identity_bytes=canonical,
            identity_digest="sha256:test",
            identity_version="2",
        )
        requests = [_request(CRS), _request(imputed)]
        assert scope_to_family(stored, requests) == requests
        with pytest.raises(DefinitionNotBuildable) as refusal:
            scope_to_family(stored, [_request(CRS), _request("provenance/OECDDAC2A")])
    assert not_buildable_problem(refusal.value)["code"] == "requested_option_unavailable"


@pytest.mark.parametrize(
    ("places", "shared"),
    [(1, False), (2, True), (16, True), (17, False)],
    ids=[
        "What is Kenya's latest Gini index?",
        "Which has the higher Gini index now, Kenya or Uganda?",
        "What is the latest Gini index of the 16 states of ECOWAS and Chad?",
        "What is the latest Gini index of these 17 countries?",
    ],
)
def test_a_build_shares_a_year_where_search_names_the_places(places: int, shared: bool):
    named = [f"country/{number}" for number in range(places)]
    request = replace(
        _request(None),
        role_bindings={"observationAbout": named},
        declared_roles=("observationAbout",),
        window=RequestedWindow(kind="latest"),
    )
    (built,) = sharing_years(_stored(_PINNED), [request])
    with admitting("spec1"):
        assert (built.window.shared, names_places(named, share_latest_year=True)) == (
            shared,
            shared,
        )
    with admitting(2):
        assert not names_places(named, share_latest_year=False)
