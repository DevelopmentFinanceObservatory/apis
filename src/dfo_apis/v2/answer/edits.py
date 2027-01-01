"""Translate the engine's edits and re-asks into the v2 `Edit` and `ask`.

A v2 edit is `{base, set, clear}` over the identity version 2 public definition of the base dataset
(`public_of`). Every edit is checked as route 5 checks it, so that every edit offered is one route 5
stores. An edit that changes the measure or its family is a new question, and one that would remove
the unit conversion has no `clear` path, so both translate to `None`.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.models.spec.scope import EntitiesBinding
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.scope.edits import ScopeTableError, option_entities
from dfo_apis.search.scope.stored_scope import StoredScope, read_stored_scope
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.definition import ROLES
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.edits import edited_definition, public_base
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.scope_edit import not_applicable, options_definition
from dfo_apis.v2.scope_names import public_option
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service

_KEPT = ("shape", "family")
_MERGED = ("roles", "facets")
_REPLACED = ("window", "unit", "party_totals")
_REF_FACETS = {"source:": "provenance", "method:": "measurement_method"}
_ALL_YEARS = {"kind": "all"}
logger = logging.getLogger(__name__)

_STORED_SCOPES: ContextVar[dict[str, StoredScope] | None] = ContextVar(
    "v2_option_check_scopes", default=None
)


def public_of(
    identity_document: Mapping[str, Any], *, dataset_id: str | None = None
) -> dict[str, Any] | None:
    """The public definition an edit of `identity_document` applies to, or `None` for one the
    identity rules refuse or the importer reads.
    """
    public = public_or_refusal(identity_document, dataset_id=dataset_id)
    return None if isinstance(public, EditRefused) else public


@dataclass(frozen=True)
class EditRefused:
    """Why route 5 refuses the edit an alternative makes."""

    code: str
    cause: str | None = None


def public_or_refusal(
    identity_document: Mapping[str, Any], *, dataset_id: str | None = None
) -> dict[str, Any] | EditRefused:
    """The public definition an edit of the identity document applies to, or route 5's refusal.

    A version 2 document that is the stored definition of `dataset_id` is read by its bytes. One
    whose bytes hash to another id is a defect, and `NamedIdentityMismatch` fails the request.
    """
    try:
        return public_base(identity_document, rules=runtime.runtime_rules(), dataset_id=dataset_id)
    except ProblemError as refused:
        return EditRefused(refused.code, refused.cause)
    except IdentityError:
        return EditRefused("placement_error")


def edit_to(
    base_id: str, base: Mapping[str, Any] | EditRefused, identity_document: Mapping[str, Any]
) -> dict[str, Any] | EditRefused:
    """The edit of `base_id` that turns its public definition `base` into that of the engine
    identity `identity_document`, or why route 5 refuses it.

    A `base` that is itself a refusal is returned as it is, since route 5 answers every edit of that
    base with it. A target equal to the base is `request_invalid` (`no_change`), and one that drops
    the unit or the party totals is `<member>_not_clearable`, as no `clear` path removes them.
    """
    if isinstance(base, EditRefused):
        return base
    try:
        target = public_base(identity_document, rules=runtime.runtime_rules())
    except ProblemError as refused:
        return EditRefused(refused.code, refused.cause)
    except IdentityError as refused:
        return EditRefused("placement_error", refused.category)
    return _edit_to_target(base_id, base, target)


def switched_nodes(base: Mapping[str, Any], identity_document: Mapping[str, Any]) -> list[str]:
    """The graph nodes the check of `edit_to`'s edit of `base` into `identity_document` reads."""
    checks = edit_checks.current()
    target = public_of(identity_document) if checks is not None else None
    if (
        checks is None
        or target is None
        or any(base.get(member) != target.get(member) for member in _KEPT)
    ):
        return []
    return edit_checks.names_read(
        checks,
        roles=_changed(base, target, "roles"),
        facets=_changed(base, target, "facets"),
        aliases=runtime.runtime_rules().aliases,
        kept=base.get("facets"),
    )


def _changed(base: Mapping[str, Any], target: Mapping[str, Any], member: str) -> dict[str, Any]:
    before, after = base.get(member) or {}, target.get(member) or {}
    return {key: value for key, value in after.items() if key not in before or before[key] != value}


def unit_edit(
    base_id: str, base: Mapping[str, Any] | EditRefused, unit: Mapping[str, Any]
) -> dict[str, Any] | EditRefused:
    """The edit of `base_id` that states `unit` (the definition's `unit` member), or why route 5
    refuses it.
    """
    if isinstance(base, EditRefused):
        return base
    return _edit_to_target(base_id, base, dict(base) | {"unit": dict(unit)})


def conversion_edit(
    base_id: str,
    base: Mapping[str, Any] | EditRefused,
    unit: Mapping[str, Any],
    *,
    years: tuple[int, int],
    unrated: Collection[int],
) -> dict[str, Any] | EditRefused:
    """The edit of `base_id` that states `unit`, as one a build accepts.

    A build refuses a year it reads and lacks a rate in. Where the dataset has any (`unrated`), the
    edit also sets the window to `years`, the years that convert. No range states a `latest` window,
    which reads each series' last year, so there the edit is refused as the build refuses it
    (`rate_coverage_gap`, cause `rate_missing`).
    """
    if isinstance(base, EditRefused) or not unrated or base.get("unit") == unit:
        return unit_edit(base_id, base, unit)
    window = base.get("window") or _ALL_YEARS
    if window["kind"] == "latest":
        return EditRefused("rate_coverage_gap", "rate_missing")
    kept = {"include": window["include"]} if "include" in window else {}
    converted = {"kind": "range", "from": years[0], "to": years[1]} | kept
    return _edit_to_target(base_id, base, dict(base) | {"unit": dict(unit), "window": converted})


def year_runs(years: Iterable[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for year in sorted(set(years)):
        if runs and year == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], year)
        else:
            runs.append((year, year))
    return runs


def year_spans(years: Iterable[int]) -> list[dict[str, int]]:
    return [{"from": first, "to": last} for first, last in year_runs(years)]


def slot_edit(base_id: str, base: Mapping[str, Any], prop: str, code: str) -> dict[str, Any] | None:
    """The edit of `base_id` that binds the constraint slot `prop` to `code`, or `None` where `base`
    binds that already or route 5 refuses it.
    """
    slots = base.get("shape", {}).get("slots", {}) if isinstance(base.get("shape"), dict) else {}
    if slots.get(prop) == code:
        return None
    return _edit(base_id, base, {"slots": {prop: code}}, [])


def facet_edit(base_id: str, base: Mapping[str, Any], axis: str, ref: str) -> dict[str, Any] | None:
    """The edit of `base_id` that binds the facet axis `axis` to `ref` alone, or `None` where `base`
    binds that already or route 5 refuses it.
    """
    aliases = runtime.runtime_rules().aliases
    if (base.get("facets") or {}).get(axis) == aliases.get(ref, ref):
        return None
    return _edit(base_id, base, {"facets": {axis: ref}}, [])


def edit_between(
    base_id: str, base: Mapping[str, Any] | None, target: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """`None` when either definition is missing or route 5 refuses the edit."""
    if base is None or target is None:
        return None
    edit = _edit_to_target(base_id, base, target)
    return None if isinstance(edit, EditRefused) else edit


def _edit_to_target(
    base_id: str, base: Mapping[str, Any], target: Mapping[str, Any]
) -> dict[str, Any] | EditRefused:
    for member in _KEPT:
        if base.get(member) != target.get(member):
            return EditRefused("edit_changes_shape", member)
    edit_set: dict[str, Any] = {}
    clear: list[str] = []
    for member in _MERGED:
        before, after = base.get(member) or {}, target.get(member) or {}
        if changed := _changed(base, target, member):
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
                return EditRefused("request_invalid", f"{member}_not_clearable")
            edit_set["window"] = dict(_ALL_YEARS)
            continue
        edit_set[member] = target[member]
    return _checked_edit(base_id, base, edit_set, clear)


def clearing_edit(
    base_id: str, base: Mapping[str, Any] | None, binding_ref: str | None
) -> dict[str, Any] | None:
    """The edit that returns the binding `binding_ref` names to unstated, or `None` when no edit of
    the definition does.
    """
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
    return role_clearing_edit(base_id, base, role)


def role_clearing_edit(base_id: str, base: Mapping[str, Any], role: str) -> dict[str, Any] | None:
    """`None` where `base` states neither a binding nor an opening of `role`, or route 5 refuses."""
    if role in base.get("open_roles", []):
        return _edit(base_id, base, {}, [f"open_roles.{role}"])
    if role in base.get("roles", {}):
        return _edit(base_id, base, {}, [f"roles.{role}"])
    return None


def listing_edit(
    base_id: str, base: Mapping[str, Any] | None, binding_ref: str | None
) -> dict[str, Any] | None:
    """The edit of `base_id` that lists the parties of the flow side `binding_ref` names one by one.

    It opens the side and clears what `base` binds there: a side cleared alone reads as their total,
    and its version has the group totals beside the parties.
    """
    if base is None or binding_ref is None:
        return None
    role, opened = _ref_role(base, binding_ref), base.get("open_roles", [])
    if role not in ("provider", "recipient") or role in opened:
        return None
    clear = [f"roles.{role}"] if role in base.get("roles", {}) else []
    return _edit(base_id, base, {"open_roles": sorted([*opened, role])}, clear)


def member_toggle_edits(
    base_id: str, base: Mapping[str, Any], role: str, ref: str
) -> dict[str, dict[str, Any]]:
    """`{"remove": edit}` where `base` binds the entity `ref` on `role`, else `{"add": edit}`.

    `{}` where route 5 refuses the edit, as it refuses a role of no members or of more than its
    member cap. `ref` is read under its node alias, as the canonicaliser stores members.
    """
    members = list(base.get("roles", {}).get(role, []))
    canonical = runtime.runtime_rules().aliases.get(ref, ref)
    if canonical in members:
        kept = sorted(m for m in members if m != canonical)
        edit = _edit(base_id, base, {"roles": {role: kept}}, [])
        return {} if edit is None else {"remove": edit}
    added = sorted({*members, canonical})
    edit = _edit(
        base_id, base, {"roles": {role: added}}, _reopened(role, base.get("open_roles", []))
    )
    return {} if edit is None else {"add": edit}


def option_edit(
    base_id: str,
    base: Mapping[str, Any] | None,
    binding: Mapping[str, Any],
    siblings: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any] | None:
    """The edit that applies a scope option's `binding` to the base, or `None` for a binding of a
    slot, the shape or the provider scope, which change the measure.

    `siblings` are the bindings of its axis.
    """
    if base is None:
        return None
    roles = base.get("roles", {})
    opened = base.get("open_roles", [])
    match binding.get("kind"):
        case "entities":
            role = ROLES.get(binding.get("role") or "", binding.get("role"))
            entities = option_entities(
                roles.get(role, []),
                EntitiesBinding.model_validate(binding),
                [
                    EntitiesBinding.model_validate(sibling)
                    for sibling in siblings
                    if sibling.get("kind") == "entities"
                ],
            )
            added = sorted(entities)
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


@contextmanager
def option_checks() -> Generator[None]:
    """Within it, `options_edit` reads the stored scope of every base once."""
    token = _STORED_SCOPES.set({})
    try:
        yield
    finally:
        _STORED_SCOPES.reset(token)


def options_edit(
    base_id: str, identity_document: Mapping[str, Any], option_id: str
) -> dict[str, Any] | str:
    """The edit that switches on the scope option `option_id`, or the reason route 5 refuses it.

    The reason is the compile's cause, else the code of the refusal or the category of the identity
    error. With no release bound it is `coverage_unknown`. Any other exception is logged and raised.
    """
    if bound_release_or_none() is None:
        return "coverage_unknown"
    rules = runtime.runtime_rules()
    try:
        definition = options_definition(
            _stored_scope(base_id, identity_document), [option_id], base_id=base_id, rules=rules
        )
        prepare_definition(definition, rules=rules)
    except ProblemError as refused:
        return refused.cause or refused.code
    except IdentityError as refused:
        return refused.category
    except Exception:
        logger.exception("scope option %s of %s failed its check", option_id, base_id)
        raise
    return {"base": base_id, "options": [public_option(option_id)]}


def _stored_scope(base_id: str, identity_document: Mapping[str, Any]) -> StoredScope:
    """The stored scope of `base_id`, read once inside `option_checks`.

    Raises `ProblemError` (`scope_edit.not_applicable`) where the base's identity cannot take an
    option a record of it has.
    """
    scopes = _STORED_SCOPES.get()
    if scopes is not None and (stored := scopes.get(base_id)) is not None:
        return stored
    base = BaseIdentity.model_validate(dict(identity_document))
    try:
        stored = read_stored_scope(
            base, coverage=get_coverage_service().snapshot(), identity_version=2
        )
    except ScopeTableError as exc:
        raise not_applicable(base_id, exc) from None
    if scopes is not None:
        scopes[base_id] = stored
    return stored


def _reopened(role: str, opened: Iterable[str]) -> list[str]:
    return [f"open_roles.{role}"] if role in opened else []


def _ref_role(base: Mapping[str, Any], binding_ref: str) -> str | None:
    """`where:` is the recipient on a flow and the place elsewhere."""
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
    edit = _checked_edit(base_id, base, edit_set, clear)
    return None if isinstance(edit, EditRefused) else edit


def _checked_edit(
    base_id: str, base: Mapping[str, Any], edit_set: Mapping[str, Any], clear: list[str]
) -> dict[str, Any] | EditRefused:
    """The edit of `base_id` that sets `edit_set` and clears `clear`, or why route 5 refuses it.

    An edit whose check the graph does not answer is not offered (`service_unavailable`). Inside
    `edit_checks.unchecked` the edit is applied without checks.

    Raises `edit_checks.ChecksNotOpen` when neither scope is open.
    """
    if not edit_set and not clear:
        return EditRefused("request_invalid", "no_change")
    edit: dict[str, Any] = {"base": base_id}
    if edit_set:
        edit["set"] = dict(edit_set)
    if clear:
        edit["clear"] = clear
    rules = runtime.runtime_rules()
    checks = edit_checks.current()
    try:
        if checks is None:
            edited_definition(base, edit, base_id=base_id, rules=rules)
        else:
            edit_checks.checked_edit(checks, base, edit, base_id=base_id, rules=rules)
    except ProblemError as refused:
        return EditRefused(refused.code, refused.cause)
    return edit
