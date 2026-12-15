"""Translate the engine's edits and re-asks into the v2 `Edit` and `ask`.

A v2 edit is `{base, set, clear}` over the identity version 2 public definition of the base
dataset (`public_of`), a spec1 base's import under the cutover taxonomy, which route 5 edits
(`dfo_apis.v2.edits`). The engine states its edits in three forms, and each has one
translation here:

- A target identity, in a source option's resubmit request or an alternative measure's
  definition: `edit_between` writes the difference of the two public definitions as
  `set` and `clear`.
- A binding ref (`origin:`, `where:`, `source:`, `method:`, `when:`), as an assumption or a
  departure names it: `clearing_edit` returns the bound value to unstated.
- A scope option's binding: `option_edit` sets the roles it names.
- A scope option no binding edit states: `options_edit` switches it on by its id, as route 5's
  `options` compile it (`scope_edit.options_definition`), or gives the reason route 5
  refuses it.

An edit that changes the measure, its slots or its family is a new question, and an edit that
would remove the unit conversion has no `clear` path, so both translate to `None`. Each edit is
applied as route 5 applies it (`v2.edits.edited_definition`), and one route 5 would refuse
translates to `None` too, so every edit offered is one route 5 stores. An `options` edit is
compiled over the bound release's coverage and stored as route 5 stores it, and one that does
not compile translates to the reason it does not.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from dfo_spec_kit.identity import IdentityError
from pydantic import ValidationError

from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.definition import ROLES
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2.edits import edited_definition, public_base
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.scope_edit import options_definition
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service

_KEPT = ("shape", "family")
"""Members an edit cannot change: a change is a new question."""
_MERGED = ("roles", "facets")
_REPLACED = ("window", "unit", "party_totals")
_REF_FACETS = {"source:": "provenance", "method:": "measurement_method"}
_ALL_YEARS = {"kind": "all"}


def public_of(identity_document: Mapping[str, Any]) -> dict[str, Any] | None:
    """The identity version 2 public definition an edit of the identity document applies to
    (`v2.edits.public_base`), a spec1 document's import under the packaged cutover taxonomy,
    or `None` for a document the identity rules refuse or the importer holds. A version 2
    document is engine-shaped or, as a wire identity dumps it, already public
    (`runtime.registry_bytes` reads both)."""
    try:
        return public_base(identity_document, rules=runtime.runtime_rules())
    except (IdentityError, ProblemError, KeyError, TypeError):
        return None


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
    return _edit(base_id, base, edit_set, clear)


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
        return _edit(base_id, base, {"window": dict(_ALL_YEARS)}, [])
    if axis := _REF_FACETS.get(binding_ref):
        return (
            _edit(base_id, base, {}, [f"facets.{axis}"]) if axis in base.get("facets", {}) else None
        )
    if (role := _ref_role(base, binding_ref)) is None:
        return None
    if role in base.get("open_roles", []):
        return _edit(base_id, base, {}, [f"open_roles.{role}"])
    if role in base.get("roles", {}):
        return _edit(base_id, base, {}, [f"roles.{role}"])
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
            return _edit(base_id, base, {"roles": {role: added}}, _reopened(role, opened))
        case "side":
            role = ROLES.get(binding.get("role") or "", binding.get("role"))
            if not role:
                return None
            if refs := sorted(binding.get("refs") or []):
                return _edit(base_id, base, {"roles": {role: refs}}, _reopened(role, opened))
            return _edit(base_id, base, {}, [f"roles.{role}"]) if role in roles else None
    return None


def options_edit(
    base_id: str, identity_document: Mapping[str, Any], option_id: str
) -> dict[str, Any] | str:
    """The edit that switches on the scope option `option_id` of the dataset `base_id`, whose
    engine identity is `identity_document`, or, for one route 5 refuses, the reason it
    refuses. Route 5's `options` compile the option over the bound release's coverage
    (`scope_edit.options_definition`) and store the result as a new definition
    (`v2.prepare_definition`). The reason is the compile's cause, an option reason such as
    `provider_not_offered` or `option_not_covered`, else the code of the refusal, such as an
    importer's `no_family`. With no release bound the coverage is unknown
    (`coverage_unknown`)."""
    if bound_release_or_none() is None:
        return "coverage_unknown"
    rules = runtime.runtime_rules()
    try:
        base = BaseIdentity.model_validate(dict(identity_document))
        coverage = get_coverage_service().snapshot()
        definition = options_definition(
            base, [option_id], base_id=base_id, coverage=coverage, rules=rules
        )
        prepare_definition(definition, rules=rules)
    except ProblemError as refused:
        return refused.cause or refused.code
    except IdentityError as refused:
        return refused.category
    except ValidationError:
        return "schema_violation"
    return {"base": base_id, "options": [option_id]}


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


def _edit(
    base_id: str, base: Mapping[str, Any], edit_set: Mapping[str, Any], clear: list[str]
) -> dict[str, Any] | None:
    """The edit of `base_id` that sets `edit_set` and clears `clear`, or `None` for an edit
    with neither or one route 5 refuses on `base` (`v2.edits.edited_definition`)."""
    if not edit_set and not clear:
        return None
    edit: dict[str, Any] = {"base": base_id}
    if edit_set:
        edit["set"] = dict(edit_set)
    if clear:
        edit["clear"] = clear
    try:
        edited_definition(base, edit, base_id=base_id, rules=runtime.runtime_rules())
    except ProblemError:
        return None
    return edit
