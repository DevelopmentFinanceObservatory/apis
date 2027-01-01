"""Sets an identity document's measure basis from the declared basis measures. Search's option and
the OECD headline composite both edit here, so a basis binds the same shape and slots.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BASIS_MEASURES,
    NETTING_BASIS_SLOT,
    ODA_FLOW,
    ODA_FLOW_SYSTEM,
    BasisMeasure,
)

_FLOW_TYPE_PROPERTIES = frozenset(row.flow_type[0] for row in BASIS_MEASURES)
_BASIS_POPULATIONS = frozenset(row.population_type for row in BASIS_MEASURES)
_DESCRIBED = "statvar_schema"

type IdentitySlotDocument = Mapping[str, object]


def declared_basis(measured_property: str, netting_basis: str | None) -> BasisMeasure | None:
    return next(
        (
            row
            for row in BASIS_MEASURES
            if (row.measured_property, row.netting_basis) == (measured_property, netting_basis)
        ),
        None,
    )


def edit_basis(
    identity: Mapping[str, object], *, measured_property: str, netting_basis: str | None
) -> dict[str, object]:
    """`identity` measured as `measured_property` with its netting-basis slot bound to
    `netting_basis`, or removed when `None`.

    A declared basis also sets the population, flow-type slot and ODA flows. The result is
    uncanonicalised. Raises `ValueError` for a pinned shape, which has no measure to set.
    """
    shape = cast("Mapping[str, object]", identity["shape"])
    if shape.get("kind") != _DESCRIBED:
        raise ValueError("a pinned shape has no measure to set")
    basis = declared_basis(measured_property, netting_basis)
    update: dict[str, object] = {"measured_property": measured_property}
    if basis is not None and shape.get("population_type") in _BASIS_POPULATIONS:
        update["population_type"] = basis.population_type
    else:
        basis = None
    slots = list(cast("Sequence[IdentitySlotDocument]", identity.get("slots", ())))
    if netting_basis is None:
        slots = [slot for slot in slots if slot["property"] != NETTING_BASIS_SLOT]
    else:
        slots = with_slot(
            slots,
            {"property": NETTING_BASIS_SLOT, "binding": {"state": "value", "ref": netting_basis}},
        )
    if basis is not None:
        slots = _basis_slots(slots, basis)
    return {**identity, "shape": {**shape, **update}, "slots": slots}


def with_slot(
    slots: Sequence[IdentitySlotDocument], slot: IdentitySlotDocument
) -> list[IdentitySlotDocument]:
    kept = [s for s in slots if s["property"] != slot["property"]]
    return [*kept, slot]


def _basis_slots(
    slots: Sequence[IdentitySlotDocument], basis: BasisMeasure
) -> list[IdentitySlotDocument]:
    flow_type, flow_value = basis.flow_type
    oda_readings = {frozenset(row.oda_flows) for row in BASIS_MEASURES}
    edited: list[IdentitySlotDocument] = []
    for slot in slots:
        if slot["property"] in _FLOW_TYPE_PROPERTIES:
            slot = {"property": flow_type, "binding": {"state": "value", "ref": flow_value}}
        elif slot["property"] == ODA_FLOW_SYSTEM and bound_refs(slot) in oda_readings:
            slot = {
                "property": slot["property"],
                "binding": (
                    {"state": "value", "ref": ODA_FLOW}
                    if basis.oda_flows == (ODA_FLOW,)
                    else {"state": "set", "refs": list(basis.oda_flows)}
                ),
            }
        edited.append(slot)
    return edited


def bound_refs(slot: IdentitySlotDocument) -> frozenset[str]:
    binding = cast("Mapping[str, object]", slot["binding"])
    if binding.get("state") == "value":
        return frozenset((cast(str, binding["ref"]),))
    if binding.get("state") == "set":
        return frozenset(cast("Sequence[str]", binding["refs"]))
    return frozenset()
