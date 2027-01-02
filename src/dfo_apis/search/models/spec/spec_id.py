"""Map engine models to the spec1 identity document and mint ids through `dfo_spec_kit.identity`.

The id hashes the whole `BaseIdentity`, null members omitted. The requested window stands for the
`when` axis and entities for `where`, so neither is hashed as a slot. An exclusion is not a facet:
the identity binds only the table that serves. Identities are canonical: dataset invariants are
bound, so answers, alternates and suggestions mint one spec_id.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from dfo_spec_kit import identity

from dfo_apis.search.models.terms.entity import (
    Entity,
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingUnbound,
    BindingValue,
    RequestedWindow,
    Slot,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityFacetBinding,
    IdentityFacetValueAbsent,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.stores.specs.issued import IdentityVersion, validate_identity_version
from dfo_apis.stores.specs.runtime import (
    engine_bytes,
    import_search_query,
    search_projection,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import canonical_identity
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)

# `when` rides on `requested_window`, `where` on the entities and `source` on the facets.
_EXCLUDED_SLOT_AXES = frozenset({"when", "where", "source"})


def slot_binding_member(binding: object) -> dict:
    if isinstance(binding, BindingValue):
        ref = binding.value.ref
        if ref is None:
            raise ValueError(
                "BindingValue has no ref; a literal/time-window SlotValue must never reach identity"
            )
        return {"state": "value", "ref": ref.ref}

    if isinstance(binding, BindingSet):
        refs: list[str] = []
        for member in binding.values:
            if member.ref is None:
                raise ValueError(
                    "BindingSet member has no ref; a literal/time-window "
                    "SlotValue must never reach identity"
                )
            refs.append(member.ref.ref)
        return {"state": "set", "refs": refs}

    if isinstance(binding, BindingUnbound):
        return {"state": "unbound"}

    raise ValueError(f"Unknown binding type: {type(binding)!r}")


def _slots_member(slots: list[Slot]) -> list[dict]:
    """Sorted by property so the served document is in hash order."""
    result: list[dict] = []
    for slot in slots:
        if slot.key.axis in _EXCLUDED_SLOT_AXES:
            continue
        prop = slot.key.property
        if prop is None:
            raise ValueError(
                f"{slot.key.axis!r}-axis slot has no constraint property; "
                "every what/how slot must carry one"
            )
        result.append(
            {
                "property": prop.ref,
                "binding": slot_binding_member(slot.binding),
            }
        )
    result.sort(key=lambda entry: entry["property"])
    return result


def entity_role_key(entity: Entity) -> EntityRoleKey:
    role = entity.role
    if role.kind == "subject":
        return "observationAbout"
    if role.kind == "directional":
        return role.axis
    raise ValueError(f"unknown entity role kind: {role.kind!r}")


def _entities_member(entities: list[Entity] | None) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for entity in entities or []:
        result.setdefault(entity_role_key(entity), []).append(entity.ref.ref)
    return result


def _identity_facet_binding_member(binding: IdentityFacetBinding) -> dict:
    if isinstance(binding, IdentityBindingValue | IdentityFacetValueAbsent):
        return {"state": "value", "ref": binding.ref}
    if isinstance(binding, IdentityBindingSet):
        return {"state": "set", "refs": list(binding.refs)}
    if isinstance(binding, IdentityFacetValueRequest):
        return {"state": "value", "request": binding.request.model_dump(exclude_none=True)}
    if isinstance(binding, IdentityFacetValueNationalCurrency):
        return {"state": "value", "national_currency": binding.national_currency.model_dump()}
    raise ValueError(f"Unknown IdentityFacetBinding type: {type(binding)!r}")


def facets_member(
    slots: list[Slot],
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
) -> dict[str, dict]:
    """Merge source-slot provenance with explicit facets. Explicit `provenance` entries are ignored."""
    source_slots = [s for s in slots if s.key.axis == "source"]
    if len(source_slots) > 1:
        raise ValueError(f"expected at most one source-axis slot, got {len(source_slots)}")
    source_slot = source_slots[0] if source_slots else None

    result: dict[str, dict] = {}
    if source_slot is not None and not isinstance(source_slot.binding, BindingUnbound):
        result["provenance"] = slot_binding_member(source_slot.binding)
    for axis, binding in (explicit_facets or {}).items():
        if axis == "provenance":
            continue
        result[axis] = _identity_facet_binding_member(binding)
    return result


def bound_facet_axes(
    slots: list[Slot],
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
) -> frozenset[str]:
    """Must use the same mapping as identity hashing, so edit accounting matches the hash."""
    return frozenset(facets_member(slots, explicit_facets))


def requested_window_member(requested_window: RequestedWindow | None) -> dict:
    """A range includes `include` only when it has an opt-in."""
    if requested_window is None:
        return {"kind": "all"}
    if requested_window == "latest":
        return {"kind": "latest"}

    tw: TimeWindow = requested_window
    if tw.start_year is None and tw.end_year is None:
        # `TimeWindow.at_least_one_bound` should make this unreachable; fail loudly if not.
        raise ValueError("TimeWindow has neither start_year nor end_year")
    result: dict[str, object] = {"kind": "range"}
    if tw.start_year is not None:
        result["start_year"] = tw.start_year
    if tw.end_year is not None:
        result["end_year"] = tw.end_year
    if tw.include:
        result["include"] = list(tw.include)
    return result


def build_identity_projection(
    shape: Mapping[str, object],
    slots: list[Slot],
    *,
    identity_version: IdentityVersion,
    entities: list[Entity] | None = None,
    open_roles: Collection[RoleAxis],
    requested_window: RequestedWindow | None = None,
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
    sources: Collection[str] = (),
) -> dict:
    """Build the canonical identity document without hashing it.

    The caller validates it. A version 2 document states the family of the variables read from
    `sources`, the datasets the engine elected, where the five-tuple has several.
    """
    validate_identity_version(identity_version)
    projection: dict = {
        "identity_version": identity_version,
        "shape": dict(shape),
        "slots": _slots_member(slots),
        "entities": _entities_member(entities),
        "requested_window": requested_window_member(requested_window),
    }
    if open_roles:
        projection["open_roles"] = sorted(set(open_roles))
    facets = facets_member(slots, explicit_facets)
    if facets:
        projection["facets"] = facets
    if projection["identity_version"] == 2:
        return import_search_query(projection, sources=sources)
    return dict(canonical_identity(get_index(), projection))


def compute_spec_id(
    shape: Mapping[str, object],
    slots: list[Slot],
    *,
    identity_version: IdentityVersion,
    entities: list[Entity] | None = None,
    open_roles: Collection[RoleAxis],
    requested_window: RequestedWindow | None = None,
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
    sources: Collection[str] = (),
) -> str:
    """Returns a 37-character `spec_` id. Slot order and duplicate entity dcids do not affect it.

    Raises `identity.IdentityError` on schema errors and `ValueError` on adapter failures.
    """
    projection = build_identity_projection(
        shape,
        slots,
        identity_version=identity_version,
        entities=entities,
        open_roles=open_roles,
        requested_window=requested_window,
        explicit_facets=explicit_facets,
        sources=sources,
    )
    if projection["identity_version"] == 2:
        return identity.mint_spec_id(engine_bytes(projection))
    return identity.spec_id_from_value(projection)


def mint_identity(projection: Mapping[str, object]) -> tuple[str, BaseIdentity]:
    """Hash the validated document after the package's normalisation, so the hash matches it."""
    normalized = (
        search_projection(projection)
        if projection.get("identity_version") == 2
        else identity.build_projection(projection)
    )
    definition = BaseIdentity.model_validate(normalized)
    return identity_spec_id(definition), definition


def _canonical_bytes(definition: BaseIdentity) -> bytes:
    document = definition.model_dump(exclude_none=True)
    if definition.identity_version == 2:
        return engine_bytes(document)
    return identity.canonicalize(identity.build_projection(document))


def identity_spec_id(definition: BaseIdentity) -> str:
    return identity.mint_spec_id(_canonical_bytes(definition))


def build_spec_identity(
    shape: Mapping[str, object],
    slots: list[Slot],
    *,
    identity_version: IdentityVersion,
    entities: list[Entity] | None = None,
    open_roles: Collection[RoleAxis],
    requested_window: RequestedWindow | None = None,
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
    sources: Collection[str] = (),
) -> tuple[str, BaseIdentity]:
    """Mint the id and return the document it hashes, in hash order so that clients can reproduce it
    with JCS and SHA-256.
    """
    projection = build_identity_projection(
        shape,
        slots,
        identity_version=identity_version,
        entities=entities,
        open_roles=open_roles,
        requested_window=requested_window,
        explicit_facets=explicit_facets,
        sources=sources,
    )
    return mint_identity(projection)


def slots_in_identity_order(slots: list[Slot], identity_doc: BaseIdentity) -> list[Slot]:
    """A resubmit rebuilds a set from the identity's sorted refs, so order the Spec's set the same
    way. Values outside the identity keep their order after the refs.
    """
    set_refs = {
        slot.property: slot.binding.refs
        for slot in identity_doc.slots
        if isinstance(slot.binding, IdentityBindingSet)
    }
    ordered: list[Slot] = []
    for slot in slots:
        binding = slot.binding
        refs = set_refs.get(slot.key.property.ref) if slot.key.property is not None else None
        if refs is None or not isinstance(binding, BindingSet):
            ordered.append(slot)
            continue
        rank = {dcid: i for i, dcid in enumerate(refs)}
        values = sorted(
            binding.values,
            key=lambda v: rank.get(v.ref.ref, len(rank)) if v.ref is not None else len(rank),
        )
        ordered.append(
            slot.model_copy(update={"binding": binding.model_copy(update={"values": values})})
        )
    return ordered
