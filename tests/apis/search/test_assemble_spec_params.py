from __future__ import annotations

import pytest
from pydantic import ValidationError

from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedFacet,
)
from search.engine.spec_build import build_spec
from tests.apis.search.support._assemble_fixtures import (
    directional_entity,
    make_coverage,
    make_entity,
    make_spec,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_build_spec_facets_serialised_body_has_the_four_resolved_facet_shapes():
    spec = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
    )
    facets = {
        "measurementMethod": ResolvedFacet(
            basis="bound", ref="GrossDisbursement", label="Gross Disbursement"
        ),
        "provenance": ResolvedFacet(basis="fallback", selection="per_series"),
        "unit": ResolvedFacet(
            basis="bound",
            ref="EUR",
            label="Euro",
            request_basis={"currency": "bound", "prices": "bound"},
        ),
    }
    result = build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=spec.resolved.shape,
        slots=[],
        stat_vars=[],
        entities=[],
        coverage=make_coverage(),
        facets=facets,
    )
    body = result.model_dump(mode="json", exclude_none=True)
    resolved_facets = body["resolved"]["facets"]

    assert resolved_facets["measurementMethod"] == {
        "basis": "bound",
        "ref": "GrossDisbursement",
        "label": "Gross Disbursement",
    }
    assert resolved_facets["provenance"] == {"basis": "fallback", "selection": "per_series"}
    assert resolved_facets["unit"] == {
        "basis": "bound",
        "ref": "EUR",
        "label": "Euro",
        "request_basis": {"currency": "bound", "prices": "bound"},
    }
    assert set(resolved_facets) == {"measurementMethod", "provenance", "unit"}


def test_build_spec_facets_defaults_to_empty_when_not_supplied():
    spec = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
    )
    result = build_spec(
        identity_version="spec1",
        composite=None,
        open_roles=(),
        measure_elected_properties=frozenset(),
        shape=spec.resolved.shape,
        slots=[],
        stat_vars=[],
        entities=[],
        coverage=make_coverage(),
    )
    assert result.resolved.facets == {}
    body = result.model_dump(mode="json", exclude_none=True)
    assert body["resolved"]["facets"] == {}


def test_build_spec_rejects_request_basis_on_a_non_unit_axis():
    spec = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
    )
    facets = {
        "measurementMethod": ResolvedFacet(
            basis="bound",
            ref="GrossDisbursement",
            request_basis={"currency": "bound"},
        ),
    }
    with pytest.raises(ValidationError, match="request_basis is only meaningful"):
        build_spec(
            identity_version="spec1",
            composite=None,
            open_roles=(),
            measure_elected_properties=frozenset(),
            shape=spec.resolved.shape,
            slots=[],
            stat_vars=[],
            entities=[],
            coverage=make_coverage(),
            facets=facets,
        )


def test_build_spec_identity_entities_none_hashes_entities_itself():
    entities = [make_entity("country/ETH", "Ethiopia")]
    with_default = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
        entities=entities,
    )
    explicit_same = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
        entities=entities,
        identity_entities=entities,
    )
    assert with_default.spec_id == explicit_same.spec_id


def test_build_spec_identity_entities_overrides_hash_not_presentation():
    presented = [make_entity("country/ETH", "Ethiopia")]
    hashed_as_directional = [directional_entity("country/ETH", "destination")]

    subject_spec = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
        entities=presented,
    )
    overridden_spec = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
        entities=presented,
        identity_entities=hashed_as_directional,
    )

    assert overridden_spec.resolved.entities == subject_spec.resolved.entities
    assert all(e.role == "observationAbout" for e in overridden_spec.resolved.entities)
    assert overridden_spec.spec_id != subject_spec.spec_id


def test_build_spec_place_constraint_off_directional_collision_fixed():
    presented = [
        make_entity("country/USA", "United States"),
        make_entity("country/ETH", "Ethiopia"),
    ]

    usa_to_eth = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
        entities=presented,
        identity_entities=[
            directional_entity("country/USA", "origin"),
            directional_entity("country/ETH", "destination"),
        ],
    )
    eth_to_usa = make_spec(
        sv_dcid="Count_Person",
        purpose_dcid="DAC/Health",
        place_dcid="country/ETH",
        entities=presented,
        identity_entities=[
            directional_entity("country/ETH", "origin"),
            directional_entity("country/USA", "destination"),
        ],
    )

    assert usa_to_eth.resolved.entities == eth_to_usa.resolved.entities
    assert all(e.role == "observationAbout" for e in usa_to_eth.resolved.entities)
    assert usa_to_eth.spec_id != eth_to_usa.spec_id
