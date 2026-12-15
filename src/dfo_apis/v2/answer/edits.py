"""Translate the engine's edits and re-asks into the v2 `Edit` and `ask`.

A v2 edit is `{base, set, clear}` over the public definition of the base dataset
(`dfo_apis.datasets.identities.edit.apply_edit` applies it). The engine states its edits in
three forms, and each has one translation here:

- A target identity, in a source option's resubmit request or an alternative measure's
  definition: `edit_between` writes the difference of the two public definitions as
  `set` and `clear`.
- A binding ref (`origin:`, `where:`, `source:`, `method:`, `when:`), as an assumption or a
  departure names it: `clearing_edit` returns the bound value to unstated.
- A scope option's binding: `option_edit` sets the roles it names.

An edit that changes the measure, its slots or its family is a new question, and an edit that
would remove the unit conversion has no `clear` path, so both translate to `None`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

from dfo_spec_kit import identity
from dfo_spec_kit.identity import IdentityError

from dfo_apis.stores.specs.definition import ROLES, public_definition
from dfo_apis.stores.specs.runtime import registry_bytes

SPEC1_PUBLIC_VERSION = 1
"""The public `identity_version` of a spec1 definition."""

_KEPT = ("shape", "family")
"""Members an edit cannot change: a change is a new question."""
_MERGED = ("roles", "facets")
_REPLACED = ("window", "unit", "party_totals")
_REF_FACETS = {"source:": "provenance", "method:": "measurement_method"}
_ALL_YEARS = {"kind": "all"}


def public_of(identity_document: Mapping[str, Any]) -> dict[str, Any] | None:
    """The public definition of an identity document at its identity version,
    `identity_version` 1 for spec1 and 2 for identity version 2, or `None` for a document the
    identity rules refuse. A version 2 document is engine-shaped or, as a wire identity
    dumps it, already public (`runtime.registry_bytes` reads both)."""
    try:
        if identity_document.get("identity_version") == 2:
            return json.loads(registry_bytes(dict(identity_document)))
        definition = public_definition(identity.build_projection(dict(identity_document)))
    except (IdentityError, KeyError, TypeError):
        return None
    definition["identity_version"] = SPEC1_PUBLIC_VERSION
    return definition


def edit_between(
    base_id: str, base: Mapping[str, Any] | None, target: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The edit of `base_id` that turns the public definition `base` into `target`, or
    `None` when either is missing, they are equal, or the change is not an edit."""
    if base is None or target is None:
        return None
    if any(base.get(member) != target.get(member) for member in _KEPT):
        return None
    edit_set: dict[str, Any] = {}
    clear: list[str] = []
    for member in _MERGED:
        before, after = base.get(member) or {}, target.get(member) or {}
        changed = {
            key: value for key, value in after.items() if key not in before or before[key] != value
        }
        if changed:
            edit_set[member] = changed
        clear += [f"{member}.{key}" for key in sorted(before.keys() - after.keys())]
    before_open, after_open = base.get("open_roles") or [], target.get("open_roles") or []
    if sorted(before_open) != sorted(after_open):
        if after_open:
            edit_set["open_roles"] = sorted(after_open)
        else:
            clear += [f"open_roles.{role}" for role in sorted(before_open)]
    for member in _REPLACED:
        if base.get(member) == target.get(member):
            continue
        if member not in target:
            if member != "window":
                return None
            edit_set["window"] = dict(_ALL_YEARS)
            continue
        edit_set[member] = target[member]
    return _edit(base_id, edit_set, clear)


def clearing_edit(
    base_id: str, base: Mapping[str, Any] | None, binding_ref: str | None
) -> dict[str, Any] | None:
    """The edit that returns the binding `binding_ref` names to unstated, or `None` when no
    edit of the definition does: a slot of the measure (`how:`), the unit, a role nothing
    binds, or a departure with no binding."""
    if base is None or binding_ref is None:
        return None
    if binding_ref == "when:":
        if base.get("window", _ALL_YEARS) == _ALL_YEARS:
            return None
        return _edit(base_id, {"window": dict(_ALL_YEARS)}, [])
    if axis := _REF_FACETS.get(binding_ref):
        return _edit(base_id, {}, [f"facets.{axis}"]) if axis in base.get("facets", {}) else None
    if (role := _ref_role(base, binding_ref)) is None:
        return None
    if role in base.get("open_roles", []):
        return _edit(base_id, {}, [f"open_roles.{role}"])
    if role in base.get("roles", {}):
        return _edit(base_id, {}, [f"roles.{role}"])
    return None


def option_edit(
    base_id: str, base: Mapping[str, Any] | None, binding: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The edit that applies a scope option's `binding` to the base, or `None` for a binding
    of a slot, the shape or the provider scope, which change the measure. An edit that binds
    a role the base leaves open also clears it from `open_roles`."""
    if base is None:
        return None
    roles = base.get("roles", {})
    opened = base.get("open_roles", [])
    match binding.get("kind"):
        case "entities":
            role = ROLES.get(binding.get("role") or "", binding.get("role"))
            added = sorted({*roles.get(role, []), *(binding.get("add") or [])})
            if not role or not added:
                return None
            return _edit(base_id, {"roles": {role: added}}, _reopened(role, opened))
        case "side":
            role = ROLES.get(binding.get("role") or "", binding.get("role"))
            if not role:
                return None
            if refs := sorted(binding.get("refs") or []):
                return _edit(base_id, {"roles": {role: refs}}, _reopened(role, opened))
            return _edit(base_id, {}, [f"roles.{role}"]) if role in roles else None
    return None


def _reopened(role: str, opened: Iterable[str]) -> list[str]:
    """`clear` for binding `role`: its `open_roles` entry when the base leaves it open."""
    return [f"open_roles.{role}"] if role in opened else []


def _ref_role(base: Mapping[str, Any], binding_ref: str) -> str | None:
    """The public role a role binding ref names. `where:` is the recipient on a flow and the
    place elsewhere."""
    if binding_ref == "origin:":
        return "provider"
    if binding_ref != "where:":
        return None
    stated = {*base.get("roles", {}), *base.get("open_roles", [])}
    if "recipient" in stated or "provider" in stated:
        return "recipient"
    return "place"


def _edit(base_id: str, edit_set: Mapping[str, Any], clear: list[str]) -> dict[str, Any] | None:
    if not edit_set and not clear:
        return None
    edit: dict[str, Any] = {"base": base_id}
    if edit_set:
        edit["set"] = dict(edit_set)
    if clear:
        edit["clear"] = clear
    return edit
