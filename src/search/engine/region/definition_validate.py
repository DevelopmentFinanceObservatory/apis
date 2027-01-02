"""Validate the posted identity and read its bound values for standard resubmit."""

from __future__ import annotations

import dataclasses

from dfo_apis.search.families.identity_edit import refuse_over_place_bound, validate_edited_identity
from dfo_apis.search.families.values.measure_election import (
    refuse_source_outside_family,
)
from dfo_apis.search.families.values.walked_members import (
    canonicalise_identity,
)
from search.engine.envelope import now_ms
from search.engine.region.definition_request import _reject_inexpressible_unit
from search.engine.region.definition_state import _DefinitionState
from search.engine.region.place_roles import place_order


def _phase_validate(state: _DefinitionState) -> None:
    """Validate the posted identity and derive place roles, raising `EngineInputError`.

    The identity is read in canonical form, so a pin posted bound and one posted unbound mint one
    spec_id.
    """
    t0 = now_ms()
    try:
        validate_edited_identity(state.inp.identity)
        refuse_over_place_bound(state.inp.identity.entities)
        # Each invariant of a named dataset reads bound, as a first answer mints it, so one family
        # keeps one spec_id.
        identity = canonicalise_identity(state.inp.identity)
        state.inp = dataclasses.replace(state.inp, identity=identity)
        refuse_source_outside_family(identity, pointer="/input/identity/facets/provenance")
        _reject_inexpressible_unit(identity.facets)

        state.identity_entities = {role: list(dcids) for role, dcids in identity.entities.items()}
        destinations = state.identity_entities.get("destination", [])
        subjects = state.identity_entities.get("observationAbout", [])
        state.standard_where_dcids = place_order(destinations or subjects)
        state.entity_dcid = state.standard_where_dcids[0] if state.standard_where_dcids else None
        state.origin_dcids = state.identity_entities.get("origin", [])
    finally:
        state.timing["validate"] = now_ms() - t0
