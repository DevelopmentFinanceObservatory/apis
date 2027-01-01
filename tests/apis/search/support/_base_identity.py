from __future__ import annotations

from collections.abc import Mapping

from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.models.spec.spec_id import build_spec_identity, entity_role_key
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityRoleDirectional,
    EntityRoleSubject,
)
from dfo_apis.search.models.terms.grammar import (
    BindingValue,
    GraphRef,
    RequestedWindow,
    Slot,
    SlotKey,
    SlotValue,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetBinding,
)

_RECIPIENT_ROLE_DCID = "DevelopmentFinanceRecipient"
_DONOR_ROLE_DCID = "observationAbout"

DECLARING_SHAPE: dict = identity_shape_for(
    pop_type_dcid="CreditorDebtorFlow",
    meas_prop_dcid="flowAmount",
    stat_type_dcid="measuredValue",
    meas_qual_dcid=None,
    meas_denom_dcid=None,
)

# Real GDP shape: resubmit re-derives it from graph arcs, so a placeholder fails the structural
# match.
GDP_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "EconomicActivity",
    "measured_property": "amount",
    "stat_type": "measuredValue",
    "measurement_qualifier": "Nominal",
}

# Real `Count_Person` shape for the same structural resubmit check.
PERSON_COUNT_SHAPE: dict = {
    "kind": "statvar_schema",
    "population_type": "Person",
    "measured_property": "count",
    "stat_type": "measuredValue",
}


def shape_for(name: str) -> dict:
    return {"kind": "statvar_schema", "population_type": name}


def make_base(
    shape: Mapping[str, object],
    slots: list[Slot] | None = None,
    *,
    entities: list[Entity] | None = None,
    requested_window: RequestedWindow | None = None,
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
) -> tuple[str, BaseIdentity]:
    slots = slots or []
    return build_spec_identity(
        shape,
        slots,
        identity_version="spec1",
        entities=entities,
        requested_window=requested_window,
        explicit_facets=explicit_facets,
        open_roles=(),
    )


def make_identity(
    shape: Mapping[str, object],
    slots: list[Slot] | None = None,
    *,
    entities: list[Entity] | None = None,
    requested_window: RequestedWindow | None = None,
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
) -> BaseIdentity:
    return make_base(
        shape,
        slots,
        entities=entities,
        requested_window=requested_window,
        explicit_facets=explicit_facets,
    )[1]


def subject_entity(dcid: str, label: str | None = None) -> Entity:
    return Entity(ref=GraphRef(ref=dcid, label=label or dcid), role=EntityRoleSubject())


def destination_entity(dcid: str, label: str | None = None) -> Entity:
    return Entity(
        ref=GraphRef(ref=dcid, label=label or dcid),
        role=EntityRoleDirectional(
            role=GraphRef(ref=_RECIPIENT_ROLE_DCID, label="recipient"), axis="destination"
        ),
    )


def base_from_spec(spec) -> tuple[str, BaseIdentity]:
    return spec.spec_id, spec.definition.identity


def where_slots_for(entities: list[Entity] | None) -> list[Slot]:
    slots: list[Slot] = []
    for entity in entities or []:
        role = entity_role_key(entity)
        if role == "destination":
            key = SlotKey(
                axis="where",
                property=GraphRef(ref=_RECIPIENT_ROLE_DCID, label="recipient"),
                label="recipient",
            )
        elif role == "observationAbout":
            key = SlotKey(axis="where", property=None, label="place")
        else:
            continue
        slots.append(
            Slot(
                key=key, binding=BindingValue(value=SlotValue(ref=entity.ref, value_kind="entity"))
            )
        )
    return slots


def origin_entity(dcid: str, label: str | None = None) -> Entity:
    return Entity(
        ref=GraphRef(ref=dcid, label=label or dcid),
        role=EntityRoleDirectional(
            role=GraphRef(ref=_DONOR_ROLE_DCID, label="donor"), axis="origin"
        ),
    )
