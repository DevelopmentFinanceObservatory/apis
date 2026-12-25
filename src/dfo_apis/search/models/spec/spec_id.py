"""Map engine models to the spec1 identity document and mint ids through
``dfo_spec_kit.identity``. Canonicalisation, validation, and hashing live in that
package. A spec id is 37 characters: ``spec_`` plus 32 lowercase SHA-256 hex digits.

The adapter maps ``shape``, ``slots``, ``entities``, ``open_roles``, ``facets``, and
``requested_window``. The rules below explain which model fields feed each member.

The caller's requested window represents the ``when`` axis separately from the
coverage-narrowed slot. Entities represent the ``where`` axis. Hashing both would
duplicate destination identity. The ``source`` axis maps to
``facets.provenance``. What/how slots require a constraint property. A missing
property raises ``ValueError``.

Bindings map to ``value``/``ref``, ``set``/``refs``, or ``unbound``. A missing ref
raises ``ValueError``. Set taxonomy refs stay outside identity as provenance.
Inapplicable properties are graph state, reported in ``ResolvedSpec.inapplicable_slots``
and excluded from identity.

Subject entities use the ``observationAbout`` role. Directional entities use their
``origin`` or ``destination`` axis as the role key. The directional role property
records provenance. Identity normalisation sorts and deduplicates entity dcids. Absent
entities map to ``{}``. ``open_roles`` names the flow axes asked for member by member, and
the member is omitted when none is.

The source slot supplies ``facets.provenance``. Explicit facets supply
``measurementMethod`` and ``unit``. Explicit ``provenance`` entries are ignored.
The facets member is omitted when empty.

An identity records the resolved selection. A part that names a table binds that table as
``facets.provenance``. An exclusion is not an identity facet. When excluding a table changes
which table serves, the identity binds the table that serves. When it changes nothing, the
identity is the plain question's and mints the same spec_id, so the exclusion does not persist
if the serving order later changes.

A missing requested window maps to ``{"kind": "all"}``, ``"latest"`` maps to that
kind, and a ``TimeWindow`` maps to a range with its bounds. Empty ranges raise
``ValueError``.

Every identity built here is canonical (`dfo_data_tools.indexes.code_index.views.members.canonical_identity`): each
slot an invariant of the dataset the identity names fixes binds the invariant's value, so an
answer, an alternate candidate and a suggestion naming one dataset mint one spec_id regardless of which invariants their bindings include. The module
reads the release's code index for that election and is otherwise pure apart from the
identity package call.

The id hashes the whole ``BaseIdentity`` document, dumped with null members omitted.

``identity_spec_id`` is the one function that hashes a definition into the id an answer
names, and ``mint_identity`` hashes through it. Inside ``collecting_definitions`` it records
each id with the canonical bytes it hashed (``Minted``), so a caller has the definition of every
id its run minted, in whichever thread or task of the run's context it was minted. At identity
version 2 those bytes are the public form ``engine_bytes`` writes, which ``/v2`` reads; at
version 1 they are the identity package's canonical JSON.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Collection, Generator, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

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
from dfo_apis.stores.specs.issued import issued_version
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

# Axes excluded from slot hashing are `when` (time rides on requested_window
# only), `where` (the property-less subject slot, since the entity itself is
# what identity hashes, via Spec.resolved.entities), and `source` (a facet,
# see facets_member).
_EXCLUDED_SLOT_AXES = frozenset({"when", "where", "source"})


def slot_binding_member(binding: object) -> dict:
    """Map a slot binding to the identity core's binding shape."""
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
    """Build the identity core's what/how slots, sorted by property dcid.

    Sorting keeps the served document in hash order. A surviving slot without a
    constraint property raises ValueError.
    """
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
    """Return ``observationAbout`` for subjects or the flow axis for directional entities."""
    role = entity.role
    if role.kind == "subject":
        return "observationAbout"
    if role.kind == "directional":
        return role.axis
    raise ValueError(f"unknown entity role kind: {role.kind!r}")


def _entities_member(entities: list[Entity] | None) -> dict[str, list[str]]:
    """Map role keys to dcids. Empty input gives ``{}``, and the package sorts buckets."""
    result: dict[str, list[str]] = {}
    for entity in entities or []:
        result.setdefault(entity_role_key(entity), []).append(entity.ref.ref)
    return result


def _identity_facet_binding_member(binding: IdentityFacetBinding) -> dict:
    """Map a measurementMethod or unit binding to the identity core's binding shape."""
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
    """Merge source-slot provenance with explicit measurementMethod/unit facets.

    Ignores explicit provenance and returns ``{}`` when neither source contributes.
    """
    source_slots = [s for s in slots if s.key.axis == "source"]
    if len(source_slots) > 1:
        # Multiple source slots violate the shape grammar and make provenance ambiguous.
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
    """Return bound facet axes using the same mapping as identity hashing.

    Shared with ``engine.identity_edit`` so edit accounting matches the hash.
    """
    return frozenset(facets_member(slots, explicit_facets))


def requested_window_member(requested_window: RequestedWindow | None) -> dict:
    """The identity core's `requested_window` tagged union. A range includes its opt-in
    (`TimeWindow.include`) in normal form, and no `include` key when it has none."""
    if requested_window is None:
        return {"kind": "all"}
    if requested_window == "latest":
        return {"kind": "latest"}

    tw: TimeWindow = requested_window
    if tw.start_year is None and tw.end_year is None:
        # Structurally unreachable -- TimeWindow.at_least_one_bound already
        # refuses to construct this -- but this mapping fails loud rather
        # than trusting that invariant silently (see module docstring).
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
    entities: list[Entity] | None = None,
    open_roles: Collection[RoleAxis],
    requested_window: RequestedWindow | None = None,
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
    sources: Collection[str] = (),
) -> dict:
    """Build the canonical identity document without minting a hash.

    ``shape`` is an identity-core wire member. ``open_roles`` are the axes asked for member
    by member, written sorted and omitted when empty. ``explicit_facets`` adds posted
    measurementMethod/unit bindings beside source-slot provenance. Each slot an invariant of
    the dataset the identity names fixes, left unbound, binds the invariant's value
    (`dfo_data_tools.indexes.code_index.views.members.canonical_identity`). The
    caller validates the completed projection when it becomes a document. The document has the
    identity version the request issues (`dfo_apis.stores.specs.issued`). An identity
    version 2 document states the family of the variables read from ``sources``, the
    datasets the engine elected, where the five-tuple has several
    (`dfo_apis.stores.specs.runtime.import_search_query`).
    """
    projection: dict = {
        "identity_version": issued_version(),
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
    entities: list[Entity] | None = None,
    open_roles: Collection[RoleAxis],
    requested_window: RequestedWindow | None = None,
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
    sources: Collection[str] = (),
) -> str:
    """Build and hash the identity document.

    Slot order and duplicate entity dcids do not affect the hash. Identity-schema
    errors propagate as ``identity.IdentityError``. Adapter invariant failures raise
    ``ValueError``. Returns a 37-character ``spec_`` id. ``sources`` are the datasets the
    engine read the variables from (``build_identity_projection``).
    """
    projection = build_identity_projection(
        shape,
        slots,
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
    """Normalise, validate, and hash a projection as one identity document.

    Hashes the validated ``BaseIdentity`` after the identity package's NFC,
    sorting, deduplication, and singleton-set collapse, so its hash matches the
    returned definition.
    """
    normalized = (
        search_projection(projection)
        if projection.get("identity_version") == 2
        else identity.build_projection(projection)
    )
    definition = BaseIdentity.model_validate(normalized)
    return identity_spec_id(definition), definition


@dataclass(frozen=True, slots=True)
class Minted:
    """A definition as ``identity_spec_id`` hashed it: its identity version and the canonical
    bytes whose hash is the id."""

    identity_version: Literal["spec1", 2]
    canonical: bytes


_MINTED: ContextVar[dict[str, Minted] | None] = ContextVar("minted_definitions", default=None)


@contextlib.contextmanager
def collecting_definitions() -> Generator[dict[str, Minted]]:
    """Collect every id ``identity_spec_id`` mints in this context, and in the tasks and
    threads that copy it, with the canonical bytes it hashed, until the block ends."""
    minted: dict[str, Minted] = {}
    token = _MINTED.set(minted)
    try:
        yield minted
    finally:
        # An async generator suspended inside the block may be closed from another context,
        # where the token does not apply. That context never saw the collector.
        with contextlib.suppress(ValueError):
            _MINTED.reset(token)


_LISTED: ContextVar[set[str] | None] = ContextVar("listed_offers", default=None)


@contextlib.contextmanager
def collecting_offers() -> Generator[set[str]]:
    """Collect every id `note_offers` records in this context, and in the tasks and threads that
    copy it: the ids a run's source listing put on the wire as offers, until the block ends."""
    listed: set[str] = set()
    token = _LISTED.set(listed)
    try:
        yield listed
    finally:
        with contextlib.suppress(ValueError):
            _LISTED.reset(token)


def collects_offers() -> bool:
    """Whether a `collecting_offers` block is open in this context, so `note_offers` records."""
    return _LISTED.get() is not None


def note_offers(spec_ids: Iterable[str]) -> None:
    """Record `spec_ids`, offers this run's listing minted, while a `collecting_offers` block is
    open."""
    if (listed := _LISTED.get()) is not None:
        listed.update(spec_ids)


def held_offers[**P, R](
    listing: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs
) -> tuple[R, set[str]]:
    """`listing`'s result and the ids it noted (`note_offers`), collected in a block of their
    own, so they reach no open `collecting_offers` block. The caller notes them once it
    accepts the result: a listing that raises, or one whose result is discarded at a
    deadline, names no id."""
    with collecting_offers() as offered:
        result = listing(*args, **kwargs)
    return result, offered


def _canonical_bytes(definition: BaseIdentity) -> bytes:
    document = definition.model_dump(exclude_none=True)
    if definition.identity_version == 2:
        return engine_bytes(document)
    return identity.canonicalize(identity.build_projection(document))


def unrecorded_spec_id(definition: BaseIdentity) -> str:
    """The spec id of `definition`, which no ``collecting_definitions`` block records: for a
    dataset that is looked up and not answered with."""
    return identity.mint_spec_id(_canonical_bytes(definition))


def minted_form(definition: BaseIdentity) -> BaseIdentity:
    """`definition`, as a caller posted it or the registry holds it, as a Spec built from it
    states it (``build_identity_projection``), so that an edit of it has the id of the dataset the
    edit reads."""
    document = definition.model_dump(mode="json", exclude_none=True)
    if issued_version() != 2:
        document = identity.build_projection(canonical_identity(get_index(), document))
    elif definition.identity_version == 2:
        document = search_projection(document)
    else:
        document = import_search_query(document)
    return BaseIdentity.model_validate(document)


def identity_spec_id(definition: BaseIdentity) -> str:
    """The spec id of `definition`, hashed whole, recorded with the bytes it hashed while a
    ``collecting_definitions`` block is open."""
    canonical = _canonical_bytes(definition)
    spec_id = identity.mint_spec_id(canonical)
    if (minted := _MINTED.get()) is not None:
        minted[spec_id] = Minted(identity_version=definition.identity_version, canonical=canonical)
    return spec_id


def build_spec_identity(
    shape: Mapping[str, object],
    slots: list[Slot],
    *,
    entities: list[Entity] | None = None,
    open_roles: Collection[RoleAxis],
    requested_window: RequestedWindow | None = None,
    explicit_facets: Mapping[str, IdentityFacetBinding] | None = None,
    sources: Collection[str] = (),
) -> tuple[str, BaseIdentity]:
    """Mint the id and return the ``BaseIdentity`` document it hashes.

    Both derive from one normalised projection through ``mint_identity``. The served
    document is in hash order, so clients can reproduce the id with JCS and SHA-256.
    Use ``compute_spec_id`` when only the id is needed. ``sources`` are the datasets the
    engine read the variables from (``build_identity_projection``).
    """
    projection = build_identity_projection(
        shape,
        slots,
        entities=entities,
        open_roles=open_roles,
        requested_window=requested_window,
        explicit_facets=explicit_facets,
        sources=sources,
    )
    return mint_identity(projection)


def slots_in_identity_order(slots: list[Slot], identity_doc: BaseIdentity) -> list[Slot]:
    """``slots`` with each set binding's values in the order ``identity_doc`` has its
    refs. The identity core sorts a set's refs, and a resubmit rebuilds the set from
    them, so a Spec built from the request states its set in the order its resubmit
    will. Values outside the identity, such as literals, keep their order after its refs."""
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
