"""The edit form of route 5: a stored base definition with `set` and `clear` applied.

`set` merges `roles`, `facets` and `shape.slots` by key and replaces every other member whole.
`null` inside `facets` is a binding and is kept. `unit` and `facets.unit` state the one unit facet,
so setting either replaces the other. `edited_definition` is the one path by which route 5 stores an
edit and route 4 checks every edit it offers.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from dfo_spec_kit import identity
from dfo_spec_kit.identity import IdentityError

from dfo_apis.datasets.identities.import_v1 import Held, Reference, import_publishable
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.definition import engine_definition, public_definition
from dfo_apis.stores.specs.identity import stored_identity
from dfo_apis.stores.specs.v2 import IdentityRules, canonicalize
from dfo_apis.stores.specs.v2 import _role_dcid as role_dcid
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import declared_unit

logger = logging.getLogger(__name__)

SET_MEMBERS = frozenset(
    {"shape", "slots", "roles", "open_roles", "window", "unit", "facets", "party_totals"}
)
_MERGED = ("roles", "facets")
_CLEAR_MEMBERS = ("roles", "open_roles", "facets")
_FACET_AXIS = r"^[A-Za-z0-9_]+$"
_MAX_SLOTS = 64
"""`DefinitionSet.slots` maxProperties."""


def apply_edit(base: Mapping[str, Any], edit: Mapping[str, Any]) -> dict[str, Any]:
    """`base`, a canonical public base definition, with the edit's `set` and `clear` applied. Pure.

    Raises `ProblemError` (`400 request_invalid`).
    """
    changes = edit.get("set", {})
    paths = edit.get("clear", [])
    if "set" not in edit and "clear" not in edit:
        raise _invalid("An edit has set, clear or both.", pointer="")
    changes = _checked_set(changes)
    if "clear" in edit:
        paths = _checked_clear(paths, changes)
    edited = dict(base)
    for member, value in changes.items():
        if member == "slots":
            shape = base.get("shape")
            if not isinstance(shape, dict) or "variable" in shape:
                raise _invalid(
                    "The base's shape names a variable, which has no slots to set.",
                    pointer="/set/slots",
                )
            edited["shape"] = {**shape, "slots": {**shape.get("slots", {}), **value}}
        elif member in _MERGED:
            edited[member] = {**base.get(member, {}), **value}
        else:
            edited[member] = value
    if "unit" in changes and "unit" not in changes.get("facets", {}):
        _drop(edited, "facets", "unit")
    if "unit" in changes.get("facets", {}) and "unit" not in changes:
        edited.pop("unit", None)
    for member, name in paths:
        if member == "open_roles":
            opened = [role for role in edited.get("open_roles", []) if role != name]
            edited["open_roles"] = opened
            if not opened:
                del edited["open_roles"]
            continue
        _drop(edited, member, name)
        if (member, name) == ("facets", "unit"):
            edited.pop("unit", None)
    return edited


class NamedIdentityMismatch(Exception):
    """An answer names a dataset by an id its stated identity does not hash to, a fault in the
    answer.

    Route 4 checks before it keeps the document as a definition row, so the fault writes none.
    """

    def __init__(self, *, dataset_id: str, hashed: str) -> None:
        super().__init__(f"the answer identity named {dataset_id!r} hashes to {hashed!r}")
        self.dataset_id = dataset_id
        self.hashed = hashed


def named_public(document: Mapping[str, Any], dataset_id: str) -> dict[str, Any]:
    """Raises `NamedIdentityMismatch` (logged) and `IdentityError`."""
    shape = document.get("shape")
    try:
        public = (
            public_definition(dict(document))
            if isinstance(shape, Mapping) and "kind" in shape
            else dict(document)
        )
        encoded = identity.canonicalize(public)
    except (KeyError, ValueError, TypeError, UnicodeError) as error:
        raise IdentityError("schema_violation", "Invalid identity in the answer") from error
    if (hashed := identity.mint_spec_id(encoded)) != dataset_id:
        logger.error("the answer identity named %s hashes to %s", dataset_id, hashed)
        raise NamedIdentityMismatch(dataset_id=dataset_id, hashed=hashed)
    return json.loads(stored_identity(dataset_id, encoded).identity_bytes)


def public_base(
    document: Mapping[str, Any], *, rules: IdentityRules, dataset_id: str | None = None
) -> dict[str, Any]:
    """The identity version 2 public definition an edit of the engine identity `document` applies
    to.

    A version 2 document named by `dataset_id` is read by its bytes, with no rule read. A spec1 one
    is imported under the cutover taxonomy. Raises `ProblemError`, `IdentityError` and
    `NamedIdentityMismatch`.
    """
    if document.get("identity_version") == 2:
        if dataset_id is not None:
            return named_public(document, dataset_id)
        return json.loads(runtime.registry_bytes(dict(document)))
    projection = identity.build_projection(dict(document))
    spec_id = identity.spec_id_from_value(projection)
    reference = Reference(key=spec_id, spec_id=spec_id, definition=projection)
    try:
        canonical = import_publishable(reference, rules.baseline, dict(rules.aliases))
    except Held as held:
        raise ProblemError(str(held), detail=f"The importer holds {spec_id}: {held}.") from None
    except IdentityError as exc:
        raise ProblemError("placement_error", detail=str(exc)) from None
    return json.loads(canonical)


def without_declared_unit(definition: Mapping[str, Any]) -> Mapping[str, Any]:
    """`definition` without a `unit` that asks for the one its series is declared in, as its figures
    are in that unit with nothing converted.
    """
    unit, shape = definition.get("unit"), definition.get("shape")
    if not isinstance(unit, dict) or not isinstance(shape, dict):
        return definition
    names = [shape.get(member) for member in ("variable", "population_type", "measure")]
    if unit != declared_unit(name for name in names if isinstance(name, str)):
        return definition
    return {member: value for member, value in definition.items() if member != "unit"}


def edited_definition(
    base: Mapping[str, Any], edit: Mapping[str, Any], *, base_id: str, rules: IdentityRules
) -> tuple[str, bytes]:
    """The id and canonical bytes of the edit as route 5 stores it. An edit that changes nothing
    gives the base's, even a base stored with a declared unit. Raises `ProblemError`.
    """
    asked = apply_edit(base, edit)
    edited = without_declared_unit(asked)
    changes = edit.get("set", {})
    if "shape" in changes and changes_shape(base, changes["shape"], rules=rules):
        raise ProblemError(
            "edit_changes_shape",
            detail=f"An edit keeps the measure of {base_id}. Post a definition to ask for "
            "another measure.",
            pointer="/set/shape",
        )
    try:
        canonical = canonicalize(asked, rules=rules)
        if edited is not asked and identity.mint_spec_id(canonical) != base_id:
            canonical = canonicalize(edited, rules=rules)
    except IdentityError as exc:
        pointer = "/set" if "set" in edit else "/clear"
        raise _invalid(str(exc), pointer=pointer) from None
    edited_id = identity.mint_spec_id(canonical)
    if edited_id == base_id:
        return base_id, canonical
    if "family" not in edited:
        document = engine_definition(json.loads(canonical))
        if families := sorted(
            family.id for family in rules.working.families_for(document["shape"])
        ):
            raise ProblemError(
                "edit_changes_shape",
                detail=f"{base_id} has no family, and an edit cannot set one. Post the edited "
                f"definition with a family: {', '.join(families)}.",
                pointer="/base",
            )
    return edited_id, canonical


def changes_shape(base: Mapping[str, Any], shape: object, *, rules: IdentityRules) -> bool:
    """Compared in canonical form, so that a node alias is no change. Raises `ProblemError`."""
    try:
        measure = _measure(shape, rules=rules)
    except IdentityError as exc:
        raise _invalid(str(exc), pointer="/set/shape") from None
    return measure != _measure(base["shape"], rules=rules)


def _measure(shape: object, *, rules: IdentityRules) -> object:
    if not isinstance(shape, dict):
        raise IdentityError("schema_violation", "The shape is a JSON object.")
    bare = {key: value for key, value in shape.items() if key != "slots"}
    canonical = canonicalize({"identity_version": 2, "shape": bare}, rules=rules)
    return json.loads(canonical)["shape"]


def _checked_set(changes: object) -> dict[str, Any]:
    """`changes` with its role keys in NFC form, the form a canonical base stores.

    Raises `ProblemError`, as for two role keys of one form.
    """
    if not isinstance(changes, dict):
        raise _invalid("The set is a JSON object.", pointer="/set")
    for member, value in changes.items():
        if member not in SET_MEMBERS:
            raise _invalid(
                f"An edit sets {', '.join(sorted(SET_MEMBERS))}.", pointer=f"/set/{member}"
            )
        if member in (*_MERGED, "slots") and not isinstance(value, dict):
            raise _invalid(f"The set's {member} is a JSON object.", pointer=f"/set/{member}")
    if "slots" in changes and "shape" in changes:
        raise _invalid("An edit sets either slots or a shape.", pointer="/set/slots")
    slots = changes.get("slots", {})
    if not all(isinstance(code, str) and code for code in slots.values()):
        raise _invalid("The set's slots bind each slot to one code.", pointer="/set/slots")
    if "slots" in changes and not 1 <= len(slots) <= _MAX_SLOTS:
        raise _invalid(f"The set's slots bind from 1 to {_MAX_SLOTS} slots.", pointer="/set/slots")
    if "roles" not in changes:
        return changes
    roles: dict[str, Any] = {}
    for name, binding in changes["roles"].items():
        key = unicodedata.normalize("NFC", name)
        if key in roles:
            raise _invalid(
                f"The set's roles name {key} twice.", pointer=f"/set/roles/{escaped(name)}"
            )
        roles[key] = binding
    return {**changes, "roles": roles}


def _checked_clear(paths: object, changes: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Raises `ProblemError` for a path of the wrong form or one the edit also sets."""
    if not isinstance(paths, list) or not paths:
        raise _invalid("The clear is a list of at least one path.", pointer="/clear")
    cleared = []
    for index, path in enumerate(paths):
        pointer = f"/clear/{index}"
        named = _clear_path(path)
        if named is None:
            raise _invalid(
                "A clear path is roles.<role>, open_roles.<role> or facets.<axis>.",
                pointer=pointer,
            )
        member, name = named
        set_too = (
            "open_roles" in changes
            if member == "open_roles"
            else name in changes.get(member, {})
            or ((member, name) == ("facets", "unit") and "unit" in changes)
        )
        if set_too:
            raise _invalid(f"The edit both sets and clears {path}.", pointer=pointer)
        cleared.append(named)
    return cleared


def _clear_path(path: object) -> tuple[str, str] | None:
    if not isinstance(path, str) or "." not in path:
        return None
    member, name = path.split(".", 1)
    if member not in _CLEAR_MEMBERS:
        return None
    if member == "facets":
        return (member, name) if re.fullmatch(_FACET_AXIS, name) else None
    try:
        return member, role_dcid(name)
    except IdentityError:
        return None


def _drop(definition: dict[str, Any], member: str, key: str) -> None:
    if key not in definition.get(member, {}):
        return
    remaining = {name: value for name, value in definition[member].items() if name != key}
    if remaining:
        definition[member] = remaining
    else:
        del definition[member]


def escaped(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _invalid(detail: str, *, pointer: str) -> ProblemError:
    return ProblemError("request_invalid", detail=detail, pointer=pointer)


__all__ = [
    "SET_MEMBERS",
    "apply_edit",
    "changes_shape",
    "edited_definition",
    "escaped",
    "public_base",
]
