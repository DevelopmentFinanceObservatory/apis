"""The identity edit each scope option makes.

An edit replaces whatever a sibling option put there, so it does not record what it replaces. It
returns the identity uncanonicalised.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.models.spec.scope import (
    EntitiesBinding,
    OptionBinding,
    ProviderBinding,
    ShapeBinding,
    SideBinding,
    SlotBinding,
    YearSpan,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityShapeSchema,
    IdentitySlot,
    IdentityWindowRange,
    legacy_read_identity,
)
from dfo_apis.search.models.terms.vocab import (
    ScopeAxis,
)
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_apis.stores.specs.runtime import family_datasets, import_search_query
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    composite_ref,
    provenance_datasets,
    reads_one_line,
)
from dfo_data_tools.indexes.code_index.model.declarations import COMPOSITES
from dfo_data_tools.indexes.code_index.model.measure_basis import edit_basis
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BILATERAL_SOURCES,
    BilateralSource,
)
from dfo_data_tools.indexes.code_index.model.types import CompositeKind
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

BindingKind = Literal["slot", "entities", "shape", "provider", "side"]
IdentityMember = Literal["slots", "entities", "shape", "facets", "requested_window"]

HEADLINE_PROVENANCE: str = next(c.provenance for c in COMPOSITES if c.kind == "spliced")
_PROVENANCE = "provenance"


class ScopeTableError(ValueError):
    """An axis table or option that no edit can apply: a programming error in a rule."""


@dataclass(frozen=True)
class Edit:
    """The identity members an edit touches and the edit itself."""

    members: frozenset[IdentityMember]
    apply: Callable[[BaseIdentity, OptionBinding, Sequence[OptionBinding]], BaseIdentity] | None


AXIS_BINDING: Mapping[ScopeAxis, BindingKind] = {
    "sector": "slot",
    "region": "entities",
    "measure_basis": "shape",
    "provider": "provider",
    "donor": "side",
    "recipient": "side",
}
PUBLISHED_BINDING: Mapping[ScopeAxis, BindingKind] = {"provider": "slot"}
"""A published total's provider option binds the code of the total that counts its scope."""


def _with_slot(identity: BaseIdentity, slot: IdentitySlot) -> list[IdentitySlot]:
    kept = [s for s in identity.slots if s.property != slot.property]
    return [*kept, slot]


def _edit_slot(
    identity: BaseIdentity, binding: OptionBinding, siblings: Sequence[OptionBinding]
) -> BaseIdentity:
    assert isinstance(binding, SlotBinding)
    bound = (
        IdentityBindingValue(ref=binding.refs[0])
        if binding.state == "value"
        else IdentityBindingSet(refs=list(binding.refs))
    )
    slot = IdentitySlot(property=binding.slot, binding=bound)
    edited = identity.model_copy(update={"slots": _with_slot(identity, slot)})
    return _with_window(edited, binding.window)


def option_entities(
    held: Sequence[str], binding: EntitiesBinding, siblings: Sequence[OptionBinding]
) -> list[str]:
    """`held` less every entity a sibling option adds to the role, then the option's."""
    sibling_adds = {
        dcid
        for sibling in siblings
        if isinstance(sibling, EntitiesBinding) and sibling.role == binding.role
        for dcid in sibling.add
    }
    kept = [dcid for dcid in held if dcid not in sibling_adds]
    return [*kept, *(dcid for dcid in binding.add if dcid not in kept)]


def _edit_entities(
    identity: BaseIdentity, binding: OptionBinding, siblings: Sequence[OptionBinding]
) -> BaseIdentity:
    assert isinstance(binding, EntitiesBinding)
    held = identity.entities.get(binding.role, [])
    entities = option_entities(held, binding, siblings)
    if not entities:
        raise ScopeTableError(f"the option would leave {binding.role!r} with no entity")
    return identity.model_copy(update={"entities": {**identity.entities, binding.role: entities}})


def _edit_shape(
    identity: BaseIdentity, binding: OptionBinding, siblings: Sequence[OptionBinding]
) -> BaseIdentity:
    assert isinstance(binding, ShapeBinding)
    if not isinstance(identity.shape, IdentityShapeSchema):
        raise ScopeTableError("a pinned shape has no measure to set")
    edited = edit_basis(
        legacy_read_identity(identity).model_dump(mode="json"),
        measured_property=binding.measured_property,
        netting_basis=binding.netting_basis,
    )
    result = _with_source(BaseIdentity.model_validate(edited), binding.provenance, kind="spliced")
    if identity.identity_version != 2:
        return result
    projection = import_search_query(
        result.model_dump(mode="json", exclude_none=True),
        near_family=family_datasets(identity.model_dump(mode="json", exclude_none=True)),
    )
    if identity.party_totals is not None:
        projection["party_totals"] = identity.party_totals
    return BaseIdentity.model_validate(projection)


def _edit_provider(
    identity: BaseIdentity,
    binding: OptionBinding,
    siblings: Sequence[OptionBinding],
    *,
    identity_version: IdentityVersion,
) -> BaseIdentity:
    """Bind the stacked composite the option names, or remove one when it names none.

    Removing a composite that reads the bilateral destinations, from an identity that neither names
    nor lists a destination, names the total of both sides: a read over the open side would count
    the total to all recipients beside its regional totals.
    """
    assert isinstance(binding, ProviderBinding)
    if binding.provenance is None:
        if binding.scope == "inclusive":
            raise ScopeTableError("the inclusive option names no composite source")
        return spanning_destinations(identity, _with_source(identity, None, kind="stacked"))
    edited = _with_source(identity, binding.provenance, kind="stacked")
    rebound = rebound_destinations(edited, binding.provenance)
    if follows_latest_year(rebound, identity_version=identity_version):
        return rebound
    return _with_window(rebound, binding.window)


def _edit_side(
    identity: BaseIdentity, binding: OptionBinding, siblings: Sequence[OptionBinding]
) -> BaseIdentity:
    """Set the option's role to its parties, or state the side open for an option that sums it.

    A role neither named nor open reads the dataset's default, which a containing total may bind.
    """
    assert isinstance(binding, SideBinding)
    entities = {key: dcids for key, dcids in identity.entities.items() if key != binding.role}
    axis = role_key_axis(binding.role)
    open_roles = [role for role in identity.open_roles or () if role != axis]
    if binding.refs:
        entities[binding.role] = list(binding.refs)
    elif axis is not None:
        open_roles = sorted({*open_roles, axis})
    return identity.model_copy(
        update={"entities": dict(sorted(entities.items())), "open_roles": open_roles or None}
    )


def rebound_destinations(identity: BaseIdentity, provenance: str) -> BaseIdentity:
    """`identity` naming the bilateral side's total in place of the total of both sides.

    Applies where the composite reads bilateral destinations, whose population has no row for the
    total of both sides.
    """
    composite = DECLARED_COMPOSITES.get(provenance)
    if composite is None:
        return identity
    bound = {
        recipe.dataset for recipe in composite.components if recipe.destinations == "bilateral"
    }
    rebound = {row.spanning: row.rebound for row in BILATERAL_SOURCES if row.dataset in bound}
    entities = dict(identity.entities)
    for key, held in identity.entities.items():
        if role_key_axis(key) == "destination" and rebound.keys() & set(held):
            entities[key] = list(dict.fromkeys(rebound.get(dcid, dcid) for dcid in held))
    if entities == identity.entities:
        return identity
    return identity.model_copy(update={"entities": entities})


def spanning_destinations(held: BaseIdentity, edited: BaseIdentity) -> BaseIdentity:
    """`edited` naming the total of both sides where `held`'s composite reads the bilateral
    destinations and `held` neither names nor lists one.
    """
    pin = (held.facets or {}).get(_PROVENANCE)
    composite = DECLARED_COMPOSITES.get(pin.ref) if isinstance(pin, IdentityBindingValue) else None
    if (
        composite is None
        or "destination" in (held.open_roles or ())
        or any(role_key_axis(key) == "destination" for key in held.entities)
    ):
        return edited
    bound = {
        recipe.dataset for recipe in composite.components if recipe.destinations == "bilateral"
    }
    spanning = [row.spanning for row in BILATERAL_SOURCES if row.dataset in bound]
    if len(spanning) != 1:
        return edited
    open_roles = [role for role in edited.open_roles or () if role != "destination"]
    return edited.model_copy(
        update={
            "entities": dict(sorted({**edited.entities, "destination": spanning}.items())),
            "open_roles": open_roles or None,
        }
    )


def counted_bilateral_source(
    identity: BaseIdentity, *, dataset_of: Callable[[BaseIdentity], str | None]
) -> BilateralSource | None:
    """The bilateral source whose published total `identity`'s slots count, or None.

    `dataset_of` runs only where a slot binds such a code, since electing a dataset reads the code
    index.
    """
    bound = {
        (slot.property, slot.binding.ref)
        for slot in legacy_read_identity(identity).slots
        if isinstance(slot.binding, IdentityBindingValue)
    }
    sources = [row for row in BILATERAL_SOURCES if (row.code_system, row.code) in bound]
    if not sources:
        return None
    dataset = dataset_of(identity)
    return next((row for row in sources if row.dataset == dataset), None)


def follows_latest_year(identity: BaseIdentity, *, identity_version: IdentityVersion) -> bool:
    """Whether composite `identity` keeps its `latest` window, so each build elects its year.

    Only identity version 2 on a one-line composite: the Datasets mint refuses the window otherwise.
    """
    if identity.requested_window.kind != "latest" or identity_version != 2:
        return False
    ref = composite_ref(identity.model_dump(mode="json", include={"facets"}))
    return ref is not None and reads_one_line(DECLARED_COMPOSITES[ref])


def _with_window(identity: BaseIdentity, window: YearSpan | None) -> BaseIdentity:
    if window is None:
        return identity
    first, last = window
    include = identity.requested_window.include
    return identity.model_copy(
        update={
            "requested_window": IdentityWindowRange(
                start_year=first, end_year=last, include=include
            )
        }
    )


def _replaceable_pins(provenance: str) -> frozenset[str]:
    datasets = provenance_datasets(provenance)
    composite = DECLARED_COMPOSITES.get(provenance)
    pins = set(datasets) if composite is None or len(datasets) == 1 else set()
    if composite is not None and composite.kind == "stacked":
        pins.update(r.dataset for r in composite.components if r.role == "bilateral")
    return frozenset(pins)


def _with_source(
    identity: BaseIdentity, provenance: str | None, *, kind: CompositeKind
) -> BaseIdentity:
    """`identity` binding `provenance` as its source, or dropping a composite of `kind` when None.

    A source pinning a table the composite reads gives way to it. Any other source raises
    `ScopeTableError`, since no option replaces it.
    """
    facets = dict(identity.facets or {})
    held = facets.get(_PROVENANCE)
    held_ref = held.ref if isinstance(held, IdentityBindingValue) else None
    held_composite = DECLARED_COMPOSITES.get(held_ref) if held_ref is not None else None
    if held is not None and (held_composite is None or held_composite.kind != kind):
        if provenance is None:
            return identity
        if held_composite is not None or held_ref not in _replaceable_pins(provenance):
            raise ScopeTableError(f"the identity's source binds {held_ref or 'a set'}")
    if provenance is None:
        facets.pop(_PROVENANCE, None)
    else:
        facets[_PROVENANCE] = IdentityBindingValue(ref=provenance)
    return identity.model_copy(update={"facets": facets or None})


EDITS: Mapping[BindingKind, Edit] = {
    "slot": Edit(members=frozenset({"slots", "requested_window"}), apply=_edit_slot),
    "entities": Edit(members=frozenset({"entities"}), apply=_edit_entities),
    "shape": Edit(members=frozenset({"shape", "slots", "facets"}), apply=_edit_shape),
    "provider": Edit(members=frozenset({"facets", "entities", "requested_window"}), apply=None),
    "side": Edit(members=frozenset({"entities"}), apply=_edit_side),
}


def applies_in_pass(binding: OptionBinding) -> bool:
    """Whether a fresh search applies `binding` to the identity it resolved.

    Any other option reads another identity, which a switch or resubmit serves.
    """
    return isinstance(binding, ProviderBinding) or (
        isinstance(binding, ShapeBinding) and binding.provenance is not None
    )


def apply_binding(
    identity: BaseIdentity,
    binding: OptionBinding,
    siblings: Sequence[OptionBinding],
    *,
    identity_version: IdentityVersion,
) -> BaseIdentity:
    """`identity` edited onto `binding`. Raises `ScopeTableError` for a binding kind with no edit."""
    edit = EDITS.get(binding.kind)
    if edit is None:
        raise ScopeTableError(f"no identity edit is declared for a {binding.kind!r} binding")
    if edit.apply is None:
        return _edit_provider(identity, binding, siblings, identity_version=identity_version)
    return edit.apply(identity, binding, siblings)
