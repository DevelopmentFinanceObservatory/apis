"""Translate the engine's edits and re-asks into the v2 `Edit` and `ask`.

A v2 edit is `{base, set, clear}` over the identity version 2 public definition of the base
dataset (`public_of`), a spec1 base's import under the cutover taxonomy, which route 5 edits
(`dfo_apis.v2.edits`). The engine states its edits in these forms, and every form has one
translation here:

- A target identity, in a source option's resubmit request or an alternative measure's
  definition. `edit_between` writes the difference of the two public definitions as
  `set` and `clear`. `edit_to` gives that edit or the code and cause route 5 refuses it
  with (`EditRefused`).
- A unit, as a price basis or a currency the answer converts to: `unit_edit` sets it, or
  gives the code and cause route 5 refuses it with. `conversion_edit` also states the years
  that convert, where the exchange-rate table lacks a rate in some year of the dataset.
- A binding ref (`origin:`, `where:`, `source:`, `method:`, `when:`), as an assumption or a
  departure names it: `clearing_edit` returns the bound value to unstated.
- A scope option's binding: `option_edit` sets the roles it names.
- An entity role, as route 7 lists it: `member_toggle_edits` adds an entity to its members or
  removes one, and `role_clearing_edit` returns it to unstated. The entity reads under its
  first name (`taxonomy/aliases.json`). A base binds members by their first names only, so
  the table leaves a member's name as the base states it and maps only a later name.
- A constraint slot's code, as route 7 lists it: `slot_edit` binds the slot to it.
- A scope option no binding edit states: `options_edit` switches it on by its id, as route 5's
  `options` compile it (`scope_edit.options_definition`), or gives the reason route 5
  refuses it.

An edit that changes the measure or its family is a new question, and an edit that
would remove the unit conversion has no `clear` path, so both translate to `None`. Every edit is
checked as route 5 checks it (`v2.edit_checks.checked_edit`, inside the `checking` scope
routes 4 and 7 open), and one route 5 would refuse translates to `None` too, so every edit
offered is one route 5 stores. An `options` edit is
compiled over the bound release's coverage and stored as route 5 stores it, and one that does
not compile translates to the reason it does not. Inside `option_checks`, the options of one
base compile from its stored scope read once (`stored_scope.read_stored_scope`).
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
"""Members an edit cannot change, since a change is a new question."""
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
    """The identity version 2 public definition an edit of the identity document, named by
    `dataset_id` where the answer names it, applies to (`public_or_refusal`), or `None` for a
    document the identity rules refuse or the importer reads."""
    public = public_or_refusal(identity_document, dataset_id=dataset_id)
    return None if isinstance(public, EditRefused) else public


@dataclass(frozen=True)
class EditRefused:
    """Why route 5 refuses the edit an alternative makes: `code`, one route 5 lists, and
    `cause` where one names what refused it."""

    code: str
    cause: str | None = None


def public_or_refusal(
    identity_document: Mapping[str, Any], *, dataset_id: str | None = None
) -> dict[str, Any] | EditRefused:
    """The identity version 2 public definition an edit of the identity document applies to
    (`v2.edits.public_base`). For a spec1 document it is the import under the packaged cutover taxonomy,
    or the refusal route 5 answers every edit of that base with (`scope_edit.public_v2`).
    That refusal is the importer's reason, such as `no_family`, for a document the importer
    declines, and `placement_error` for one the identity rules do not read. A version 2
    document is engine-shaped or, as a wire identity dumps it, already public
    (`runtime.registry_bytes` reads both). A version 2 document that is the stored definition
    of `dataset_id` is read by its bytes (`v2.edits.public_base`). One whose bytes hash to
    another id is a defect, and `NamedIdentityMismatch` fails the request."""
    try:
        return public_base(identity_document, rules=runtime.runtime_rules(), dataset_id=dataset_id)
    except ProblemError as refused:
        return EditRefused(refused.code, refused.cause)
    except IdentityError:
        return EditRefused("placement_error")


def edit_to(
    base_id: str, base: Mapping[str, Any] | EditRefused, identity_document: Mapping[str, Any]
) -> dict[str, Any] | EditRefused:
    """The edit of `base_id` that turns its public definition `base` into the public
    definition of the engine identity `identity_document` (`public_of`), or why route 5
    refuses it:

    - `base` itself where it is the refusal of the base (`public_or_refusal`), which route 5
      answers every edit of that base with.
    - the importer's reason, such as `no_family`, when the importer reads the target, and
      `placement_error`, with the identity error's category, when the identity rules do not
      read it.
    - `edit_changes_shape`, cause `shape` or `family`, when the target has another measure
      or family, which is a new question.
    - `request_invalid`, cause `no_change`, when the two are equal, and cause
      `<member>_not_clearable` when the target drops the unit or the party totals, which no
      `clear` path removes.
    - the code and cause route 5 answers the edit with (`v2.edits.edited_definition`).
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
    """The graph nodes the check of `edit_to`'s edit of `base` into `identity_document` reads
    (`edit_checks.names_read`), over the roles and facets the target binds otherwise than
    `base`. Empty where the check reads none, as for a source the code index declares, where
    the identity rules or the importer refuse the target, or it is a new question, since
    `edit_to` then checks no edit, and inside `edit_checks.unchecked`."""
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
    """The entries of `target`'s `member`, one of `_MERGED`, that `base` does not bind alike."""
    before, after = base.get(member) or {}, target.get(member) or {}
    return {key: value for key, value in after.items() if key not in before or before[key] != value}


def unit_edit(
    base_id: str, base: Mapping[str, Any] | EditRefused, unit: Mapping[str, Any]
) -> dict[str, Any] | EditRefused:
    """The edit of `base_id` that states `unit`, the definition's `unit` member (`currency`,
    `prices` and, at constant prices, `base_year`), on its public definition `base`, or why
    route 5 refuses it. As `edit_to` gives it, it is `base` itself where it is the refusal of the
    base. It is `request_invalid` with cause `no_change` where `base` states that unit, else the
    code and cause route 5 answers the edit with."""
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
    """The edit of `base_id` that states `unit` (`unit_edit`), as one a build accepts.

    A build refuses a year it reads and lacks a rate in. Where the dataset has any, `unrated`,
    the edit also sets the window to `years`, the years that convert, keeping the base's
    `include`. A `latest` window reads each series' own last year and no range states that,
    so there the edit is refused as the build refuses it: `rate_coverage_gap`, cause
    `rate_missing`. A base that states `unit` already is refused as `unit_edit` refuses it."""
    if isinstance(base, EditRefused) or not unrated or base.get("unit") == unit:
        return unit_edit(base_id, base, unit)
    window = base.get("window") or _ALL_YEARS
    if window["kind"] == "latest":
        return EditRefused("rate_coverage_gap", "rate_missing")
    kept = {"include": window["include"]} if "include" in window else {}
    converted = {"kind": "range", "from": years[0], "to": years[1]} | kept
    return _edit_to_target(base_id, base, dict(base) | {"unit": dict(unit), "window": converted})


def year_runs(years: Iterable[int]) -> list[tuple[int, int]]:
    """`years` as runs of consecutive years, each its first and last, in order."""
    runs: list[tuple[int, int]] = []
    for year in sorted(set(years)):
        if runs and year == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], year)
        else:
            runs.append((year, year))
    return runs


def year_spans(years: Iterable[int]) -> list[dict[str, int]]:
    """`years` as the `{from, to}` spans a member of years states, one per run (`year_runs`)."""
    return [{"from": first, "to": last} for first, last in year_runs(years)]


def slot_edit(base_id: str, base: Mapping[str, Any], prop: str, code: str) -> dict[str, Any] | None:
    """The edit of `base_id` that binds the constraint slot `prop` to the code `code` on its
    public definition `base` (`set.slots`, which keeps the measure and every other slot), or
    `None` where `base` binds that already or route 5 refuses the edit."""
    slots = base.get("shape", {}).get("slots", {}) if isinstance(base.get("shape"), dict) else {}
    if slots.get(prop) == code:
        return None
    return _edit(base_id, base, {"slots": {prop: code}}, [])


def facet_edit(base_id: str, base: Mapping[str, Any], axis: str, ref: str) -> dict[str, Any] | None:
    """The edit of `base_id` that binds the facet axis `axis` to the node `ref` alone, or `None`
    where the public definition `base` binds that already or route 5 refuses the edit."""
    aliases = runtime.runtime_rules().aliases
    if (base.get("facets") or {}).get(axis) == aliases.get(ref, ref):
        return None
    return _edit(base_id, base, {"facets": {axis: ref}}, [])


def edit_between(
    base_id: str, base: Mapping[str, Any] | None, target: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The edit of `base_id` that turns the public definition `base` into `target`, or
    `None` when either is missing or route 5 refuses the edit (`edit_to` says why)."""
    if base is None or target is None:
        return None
    edit = _edit_to_target(base_id, base, target)
    return None if isinstance(edit, EditRefused) else edit


def _edit_to_target(
    base_id: str, base: Mapping[str, Any], target: Mapping[str, Any]
) -> dict[str, Any] | EditRefused:
    """The edit of `base_id` that turns the public definition `base` into `target`, or why
    route 5 refuses it (`edit_to`)."""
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
    return role_clearing_edit(base_id, base, role)


def role_clearing_edit(base_id: str, base: Mapping[str, Any], role: str) -> dict[str, Any] | None:
    """The edit of `base_id` that returns the public role `role` to unstated on its public
    definition `base`: `clear` of `open_roles.<role>` where `base` leaves it open, of
    `roles.<role>` where `base` binds it, and `None` where `base` states neither or route 5
    refuses the edit."""
    if role in base.get("open_roles", []):
        return _edit(base_id, base, {}, [f"open_roles.{role}"])
    if role in base.get("roles", {}):
        return _edit(base_id, base, {}, [f"roles.{role}"])
    return None


def listing_edit(
    base_id: str, base: Mapping[str, Any] | None, binding_ref: str | None
) -> dict[str, Any] | None:
    """The edit of `base_id` that lists the parties of the flow side `binding_ref` names one by
    one: it opens the side, and clears the party or total the public definition `base` binds
    there. A side cleared alone reads as their total, and its version holds the group totals
    beside the parties. `None` for another binding, for a side already open, or where route 5
    refuses the edit."""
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
    """`{"remove": ...}` where the public definition `base` binds the entity `ref` on the
    public role `role`, the edit of `base_id` that binds the role to its members less `ref`.
    Otherwise it is `{"add": ...}`, the edit that binds it to its members and `ref`, clearing
    the role from `open_roles` where `base` leaves it open. `{}` where route 5 refuses the
    edit, as it refuses a role of no members or of more than its member cap. `ref` is read
    under its node alias, as the canonicaliser stores members."""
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
    """The edit that applies a scope option's `binding` to the base, among the `siblings`
    bindings of its axis, or `None` for a binding of a slot, the shape or the provider
    scope, which change the measure. An entities binding leaves its role the entities the
    engine's switch leaves it (`option_entities`). An edit that binds a role the base leaves
    open also clears it from `open_roles`."""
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
    """Within it, `options_edit` reads the stored scope of every base once and compiles every
    option of that base from it."""
    token = _STORED_SCOPES.set({})
    try:
        yield
    finally:
        _STORED_SCOPES.reset(token)


def options_edit(
    base_id: str, identity_document: Mapping[str, Any], option_id: str
) -> dict[str, Any] | str:
    """The edit that switches on the scope option `option_id` of the dataset `base_id`, whose
    engine identity is `identity_document`, or, for one route 5 refuses, the reason it
    refuses. Route 5's `options` compile the option over the base's stored scope under the
    bound release's coverage (`scope_edit.options_definition`) and store the result as a new
    definition (`v2.prepare_definition`). The reason is the compile's cause, an option reason
    such as `provider_not_offered` or `option_not_covered`, else the code of the refusal, such
    as an importer's `no_family`, or the category of the identity error the store raises.
    With no release bound the coverage is unknown (`coverage_unknown`). Any other exception
    is logged with the option and the base, and raises. While route 5 is closed
    (`_route_5_closed`) the reason is `service_unavailable`."""
    if _route_5_closed():
        return "service_unavailable"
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

    Raises:
        ProblemError: `scope_edit.not_applicable` where the base's identity cannot take an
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
    """`clear` for binding `role`, its `open_roles` entry when the base leaves it open."""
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
    with neither or one route 5 refuses on `base` (`_checked_edit`)."""
    edit = _checked_edit(base_id, base, edit_set, clear)
    return None if isinstance(edit, EditRefused) else edit


def _route_5_closed() -> bool:
    """Whether a served answer offers its edits while `DFO_V2_IDENTITY` is off, when no route takes
    them. Inside `edit_checks.unchecked` no request is served."""
    return edit_checks.current() is not None and not runtime.opens_new_definitions()


def _checked_edit(
    base_id: str, base: Mapping[str, Any], edit_set: Mapping[str, Any], clear: list[str]
) -> dict[str, Any] | EditRefused:
    """The edit of `base_id` that sets `edit_set` and clears `clear`, or why route 5 refuses
    it on `base`: `request_invalid`, cause `no_change`, for an edit with neither, else route
    5's code and cause. Inside `edit_checks.checking`, as routes 4 and 7 run, the edit is
    checked as route 5 checks it (`edit_checks.checked_edit`), its slot codes and graph refs
    included. An edit whose check the graph does not answer is not offered
    (`service_unavailable`, and the scope logs the failure once), and none is while route 5 is
    closed (`_route_5_closed`), with the same code. Inside `edit_checks.unchecked`
    the edit is applied alone (`v2.edits.edited_definition`).

    Raises:
        edit_checks.ChecksNotOpen: neither scope is open.
    """
    if not edit_set and not clear:
        return EditRefused("request_invalid", "no_change")
    if _route_5_closed():
        return EditRefused("service_unavailable")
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
