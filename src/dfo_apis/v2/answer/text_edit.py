"""Route 4's text edit: a `{"base", "text"}` body, the change in words applied to the stored
dataset `base`.

One model call reads the text against the base's described part (`edit_description`) and
answers a closed `EditRead` (`model_reads.edit_read`). Code does the rest: it resolves the
names the read wrote with the resolver the parsed door uses, builds the edit's `set` and
`clear` (`edit_of`), applies it to the base's public definition (`apply_edit`), describes the
edited definition without a model call (`describe_resolution`) and projects it as a one-part
answer whose part has the edit. The read never writes an id and never changes the measure.

A text whose read states no change answers `400 request_invalid` at `/text`. A text that
asks for a change the read cannot state as an edit (`EditRead.other`), a name that resolves
to no member, and an edit the base or the engine refuses are refusals inside a `200` answer
(`refused_answer`), and nothing is applied. A base that cannot be described is refused the
same way, with or without text (`description_unavailable`).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from dfo_spec_kit.identity import IdentityError

from dfo_apis.datasets.identities.edit import EditRefused, apply_edit
from dfo_apis.search.models.doors.response import DefinitePart, Part
from dfo_apis.search.reading.model_reads.edit_read import EditRead, RoleEdit, read_edit
from dfo_apis.search.runtime.clients.llm import uncached
from dfo_apis.search.runtime.errors import EngineInputError, LLMInfraError
from dfo_apis.v2.answer import edits
from dfo_apis.v2.answer.describe import describe_resolution
from dfo_apis.v2.answer.described import DescribedPart, NotDescribed
from dfo_apis.v2.answer.identity_entry import NotDescribable
from dfo_apis.v2.answer.projection import Projected, project_named, projection_context
from dfo_apis.v2.answer.request_map import BaseRequest
from dfo_apis.v2.contract import code_rules, document
from dfo_apis.v2.limits.spend import RequestSpend
from dfo_apis.v2.options import role_items
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.entity_resolution.types import (
    Ambiguous,
    Entity,
    Group,
    Resolved,
)
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from search.engine.core import request_budget
from search.engine.deps import SearchDeps

ROLE_MEMBERS_LISTED = 50
"""Members of one role the description lists before "and N more"."""
SOURCES_LISTED = 30
"""Sources the description lists."""
ROLES = ("provider", "recipient", "place")
_ENGINE_ROLE = {"provider": "origin", "recipient": "destination", "place": "observationAbout"}
_ANSWER_PATH = "/v2/search/resolve"


def _route_refusal_codes() -> frozenset[str]:
    operation = document()["paths"][_ANSWER_PATH]["post"]
    return frozenset(operation["x-refusal-codes"]) | frozenset(
        operation["x-refusal-codes-edit"]["codes"]
    )


def edit_refusal_code(exc: EngineInputError) -> str:
    """The refusal code an answer carries when the engine refuses an edited request: the
    engine's code where the route lists it as a refusal, else
    `requested_option_unavailable`."""
    return exc.code if exc.code in _route_refusal_codes() else "requested_option_unavailable"


# ---------------------------------------------------------------- refusals


class TextEditRefusal(Exception):
    """A text edit refused inside the answer: the refusal's `code`, `detail`, and the
    `alternatives` it offers, wire `Alternative` objects."""

    def __init__(
        self, code: str, detail: str, alternatives: Sequence[Mapping[str, Any]] = ()
    ) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.alternatives = tuple(alternatives)


def refused_answer(
    *,
    question: str,
    release: str,
    as_of: date,
    refusal: Mapping[str, Any],
    rows: Projected | None = None,
) -> Projected:
    """The one-part `unsupported` answer whose part has `refusal`. `rows` is the projection
    whose first part's definition rows cover the ids the refusal's alternatives name."""
    part = {"index": 0, "status": "unsupported", "refusal": dict(refusal)}
    answer = {
        "release": release,
        "question": question,
        "as_of": as_of.isoformat(),
        "status": "unsupported",
        "parts": [part],
    }
    part_rows = rows.parts[0] if rows is not None and rows.parts else {}
    return Projected(answer=answer, parts=(part_rows,), outside={})


def _refusal(code: str, detail: str, alternatives: Sequence[Mapping[str, Any]] = ()) -> dict:
    refusal: dict[str, Any] = {"code": code, "action": code_rules()[code].action}
    refusal["detail"] = detail
    if alternatives:
        refusal["alternatives"] = [dict(a) for a in alternatives]
    return refusal


def description_unavailable(exc: NotDescribed) -> dict[str, Any]:
    """The refusal of a base `describe` cannot state: the engine's code for an identity
    it refuses outright, when route 4 lists that code as a refusal, else
    `description_unavailable`, naming the routes that serve the dataset."""
    cause = exc.cause
    if (
        exc.kind == "engine"
        and isinstance(cause, EngineInputError)
        and cause.code in _route_refusal_codes()
    ):
        return _refusal(cause.code, str(cause))
    what = {
        "derived": "a derived dataset",
        "party_totals": "a dataset of party totals",
        "identity_version": "a dataset hashed under identity version 2",
        "engine": "a dataset the engine cannot read again",
    }[exc.kind]
    refusal = _refusal(
        "description_unavailable",
        f"{exc.dataset_id} is {what}, which this route cannot describe or edit. "
        "Read it from its dataset and versions routes.",
    )
    refusal["next"] = [
        {"tool": "get_data", "method": "GET", "href": f"/v2/datasets/{exc.dataset_id}"},
        {"method": "GET", "href": f"/v2/datasets/{exc.dataset_id}/versions"},
    ]
    return refusal


# ---------------------------------------------------------------- the description


def edit_description(
    described: DescribedPart, definition: Mapping[str, Any], *, as_of: date
) -> str:
    """The base as the edit read sees it: its sentence, each role it binds or offers with its
    members' labels (at most `ROLE_MEMBERS_LISTED` a role), the years asked for and the
    years with data, the unit, the sources as `id: label` (at most `SOURCES_LISTED`), and the
    current year."""
    part = described.part
    resolved = part.spec.resolved if isinstance(part, DefinitePart) else None
    sentence = (resolved.rendered_sentence if resolved else None) or _part_sentence(part)
    lines = [f"Measure: {sentence or 'not stated'}"]
    labels = {e.ref: e.label or e.ref for e in (resolved.entities if resolved else [])}
    bound = definition.get("roles") or {}
    opened = definition.get("open_roles") or []
    for role in ROLES:
        offered = [
            item["label"] or item["id"]
            for item in role_items(part, role, base_id=described.dataset_id)
        ]
        if role in bound:
            names = [labels.get(ref, ref) for ref in bound[role]]
            lines.append(f"{role.capitalize()}: restricted to {_listed(names)}")
        elif role in opened:
            lines.append(
                f"{role.capitalize()}: one series per member; members with data: {_listed(offered)}"
            )
        elif offered:
            lines.append(f"{role.capitalize()}: not restricted; members: {_listed(offered)}")
    lines.append(f"Years asked for: {_window(definition.get('window') or {'kind': 'all'})}")
    if (years := _data_years(resolved)) is not None:
        lines.append(f"Years with data: {years[0]} to {years[1]}")
    lines.append(f"Unit: {_unit(definition.get('unit'))}")
    sources = role_items(part, "source", base_id=described.dataset_id)[:SOURCES_LISTED]
    if sources:
        lines.append("Sources:")
        lines += [f"- {item['id']}: {item['label'] or item['id']}" for item in sources]
    lines.append(f"Current year: {as_of.year}")
    return "\n".join(lines)


def _part_sentence(part: Part) -> str | None:
    return getattr(part, "rendered_sentence", None)


def _listed(names: Sequence[str]) -> str:
    shown = ", ".join(names[:ROLE_MEMBERS_LISTED])
    if len(names) > ROLE_MEMBERS_LISTED:
        shown += f" and {len(names) - ROLE_MEMBERS_LISTED} more"
    return shown or "none"


def _window(window: Mapping[str, Any]) -> str:
    match window.get("kind"):
        case "latest":
            return "the latest year"
        case "range":
            start, end = window.get("from"), window.get("to")
            if start is not None and end is not None:
                return str(start) if start == end else f"{start} to {end}"
            if start is not None:
                return f"from {start}"
            if end is not None:
                return f"up to {end}"
    return "all years"


def _data_years(resolved: Any) -> tuple[int, int] | None:
    if resolved is None:
        return None
    if (years := resolved.years_with_data) is not None:
        return years.start_year, years.end_year
    window = getattr(resolved.coverage, "window", None)
    if window is not None and window.start_year is not None and window.end_year is not None:
        return window.start_year, window.end_year
    return None


def _unit(unit: Mapping[str, Any] | None) -> str:
    if not unit:
        return "as published"
    words = [str(unit["currency"])] if isinstance(unit.get("currency"), str) else []
    if unit.get("prices") == "constant":
        base_year = unit.get("base_year")
        words.append(f"constant {base_year} prices" if base_year else "constant prices")
    elif unit.get("prices") == "current":
        words.append("current prices")
    return ", ".join(words) or "as published"


# ---------------------------------------------------------------- the edit


def states_no_change(read: EditRead) -> bool:
    """Whether `read` asks for nothing at all."""
    return not (read.roles or read.window or read.unit or read.source or read.other)


def edit_of(
    read: EditRead,
    base: Mapping[str, Any],
    resolved: Mapping[str, str],
    *,
    sources: Sequence[str] = (),
) -> tuple[dict[str, Any], list[str]]:
    """The `set` and `clear` that apply `read` to the public definition `base`, both empty
    when the read changes nothing. `resolved` maps each name the read writes to its node id,
    and `sources` lists the source ids the read may choose.

    `only` replaces a role's members, `add` and `remove` write its full list from the base's
    members, `each` lists the role member by member, and `all` returns it to unstated. `add`
    on a role the base leaves unbound or open changes nothing, since that role already
    includes every member. A role bound where the base lists it open leaves `open_roles`
    (`clear` names it). The
    window replaces the base's, the unit merges over the base's unit, and the source binds
    the provenance facet.

    Raises:
        TextEditRefusal: `edit_changes_shape` when the read asks for a change no edit
            states (`EditRead.other`), and `requested_option_unavailable` for a source
            outside `sources`, a member removed that the role does not name, or a role the
            edit leaves with no member.
    """
    if read.other:
        quoted = ", ".join(f'"{words}"' for words in read.other)
        raise TextEditRefusal(
            "edit_changes_shape",
            f"The text asks for {quoted}, which changes the measure. Ask it as a new question.",
        )
    target = {key: _copied(value) for key, value in base.items()}
    roles: dict[str, list[str]] = {k: list(v) for k, v in (base.get("roles") or {}).items()}
    opened = list(base.get("open_roles") or [])
    for change in read.roles:
        _apply_role(change, roles, opened, resolved)
    target.pop("roles", None)
    target.pop("open_roles", None)
    if roles:
        target["roles"] = roles
    if opened:
        target["open_roles"] = sorted(opened)
    if read.window is not None and (window := _window_of(read.window)) is not None:
        target["window"] = window
    if read.unit is not None:
        target["unit"] = _unit_over(base.get("unit") or {}, read.unit)
    if read.source is not None:
        if read.source not in sources:
            raise TextEditRefusal(
                "requested_option_unavailable",
                f"{read.source} is not a source of this dataset.",
            )
        target.setdefault("facets", {})
        target["facets"] = {**target["facets"], "provenance": read.source}
    edit = edits.edit_between("", base, target)
    if edit is None:
        return {}, []
    return dict(edit.get("set") or {}), list(edit.get("clear") or [])


def _copied(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _copied(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copied(v) for v in value]
    return value


def _apply_role(
    change: RoleEdit,
    roles: dict[str, list[str]],
    opened: list[str],
    resolved: Mapping[str, str],
) -> None:
    role = change.role
    ids = list(dict.fromkeys(resolved[name] for name in change.names))
    match change.change:
        case "only":
            if not ids:
                raise TextEditRefusal(
                    "requested_option_unavailable", f"The text names no {role} to keep."
                )
            roles[role] = ids
            if role in opened:
                opened.remove(role)
        case "add":
            # A role the base leaves unbound or open already includes every member.
            if role in roles:
                roles[role] += [ref for ref in ids if ref not in roles[role]]
        case "remove":
            members = roles.get(role, [])
            if missing := [n for n in change.names if resolved[n] not in members]:
                raise TextEditRefusal(
                    "requested_option_unavailable",
                    f"{', '.join(missing)} is not among the {role}s of this dataset.",
                )
            kept = [ref for ref in members if ref not in ids]
            if not kept:
                raise TextEditRefusal(
                    "requested_option_unavailable",
                    f"Removing {', '.join(change.names)} leaves no {role}.",
                )
            roles[role] = kept
        case "each":
            roles.pop(role, None)
            if role not in opened:
                opened.append(role)
        case "all":
            roles.pop(role, None)
            if role in opened:
                opened.remove(role)


def _window_of(window: Any) -> dict[str, Any] | None:
    if window.kind != "range":
        return {"kind": window.kind}
    if window.start is None and window.end is None:
        return None
    out: dict[str, Any] = {"kind": "range"}
    if window.start is not None:
        out["from"] = window.start
    if window.end is not None:
        out["to"] = window.end
    return out


def _unit_over(base: Mapping[str, Any], unit: Any) -> dict[str, Any]:
    merged = dict(base)
    if unit.currency is not None:
        merged["currency"] = unit.currency.upper()
    if unit.prices is not None:
        merged["prices"] = unit.prices
        if unit.prices == "current":
            merged.pop("base_year", None)
    if unit.base_year is not None:
        merged["base_year"] = unit.base_year
        if unit.prices is None:
            # A base year states constant prices, whatever prices the base had.
            merged["prices"] = "constant"
    return merged


def edit_body(base_id: str, edit_set: Mapping[str, Any], clear: Sequence[str]) -> dict | None:
    """The wire `Edit` of `base_id` with `edit_set` and `clear`, each member present only
    when it has a value, or `None` when both are empty."""
    if not edit_set and not clear:
        return None
    edit: dict[str, Any] = {"base": base_id}
    if edit_set:
        edit["set"] = dict(edit_set)
    if clear:
        edit["clear"] = list(clear)
    return edit


# ---------------------------------------------------------------- names


async def resolve_names(
    read: EditRead,
    part: Part,
    *,
    deps: SearchDeps,
    base_id: str,
    base: Mapping[str, Any],
    sources: Sequence[str] = (),
) -> dict[str, str]:
    """Each name the read writes, mapped to its node id.

    A name the resolver reads as one entity, or as a group with a node, is that node. An
    ambiguous name takes the one candidate among the role's options on `part`, when exactly
    one is. `sources` lists the source ids the read may choose (`edit_of`), which the
    alternatives of an ambiguous name read too.

    Raises:
        TextEditRefusal: `requested_option_unavailable` for a name that resolves to no
            member, or that stays ambiguous; for an ambiguous one its alternatives are the
            edits each candidate gives.
    """
    named = [(change.role, name) for change in read.roles for name in change.names]
    names = list(dict.fromkeys(name for _, name in named))
    if not names:
        return {}
    results = dict(zip(names, await deps.resolver.resolve(names), strict=True))
    resolved: dict[str, str] = {}
    ambiguous: dict[str, tuple[str, tuple[Entity, ...]]] = {}
    for role, name in named:
        match results[name]:
            case Resolved(entity=entity):
                resolved[name] = entity.dcid
            case Group(dcid=str(dcid)):
                resolved[name] = dcid
            case Group(entity=Entity(dcid=dcid)):
                resolved[name] = dcid
            case Ambiguous(candidates=candidates):
                offered = {item["id"] for item in role_items(part, role, base_id=base_id)}
                held = [c for c in candidates if c.dcid in offered]
                if len(held) == 1:
                    resolved[name] = held[0].dcid
                else:
                    ambiguous[name] = (role, tuple(held or candidates))
            case _:
                raise TextEditRefusal(
                    "requested_option_unavailable", f'No member "{name}" was found.'
                )
    if ambiguous:
        name, (_, candidates) = next(iter(ambiguous.items()))
        alternatives = []
        if len(ambiguous) == 1:
            for candidate in candidates:
                try:
                    edit_set, clear = edit_of(
                        read, base, resolved | {name: candidate.dcid}, sources=sources
                    )
                except TextEditRefusal:
                    continue
                edit = edit_body(base_id, edit_set, clear)
                if edit is not None:
                    alternatives.append({"relation": "edit", "label": candidate.name, "edit": edit})
        raise TextEditRefusal(
            "requested_option_unavailable",
            f'"{name}" names more than one member.',
            tuple(alternatives),
        )
    return resolved


# ---------------------------------------------------------------- the answer


async def text_edit_answer(
    request: BaseRequest,
    described: DescribedPart,
    base: Mapping[str, Any],
    *,
    deps: SearchDeps,
    release: str,
    as_of: date,
    spend: RequestSpend,
) -> Projected:
    """The answer to a base with text, `described` the base's described part and `base` its
    public definition. Call under the request's `spending(spend)` scope.

    Raises:
        ProblemError: `request_invalid` at `/text` for a text that states no change,
            `model_unavailable` when the read fails, and the ledger's refusal when it
            refused the read's reservation.
    """
    assert request.text is not None
    question = request.text
    context = projection_context(release=release, as_of=as_of, question=question)
    base_projected = project_named(described.resolution, context=context)
    llm = uncached(deps.llm) if request.skip_cache else deps.llm
    budget = request_budget(kind="raw_text")
    description = edit_description(described, base, as_of=as_of)
    try:
        with request_deadline(budget.hard):
            async with asyncio.timeout(budget.hard - time.monotonic()):
                read = await read_edit(description, request.text, llm=llm)
    except LLMInfraError as exc:
        if spend.refusal is not None:
            raise spend.refusal from exc
        raise ProblemError(
            "model_unavailable", detail="The edit could not be read. Try again."
        ) from exc
    if spend.refusal is not None:
        raise spend.refusal
    if states_no_change(read):
        raise ProblemError(
            "request_invalid", detail="The text states no change to the dataset.", pointer="/text"
        )
    try:
        return await _edited_answer(
            read,
            described,
            base,
            base_projected,
            deps=deps,
            base_id=request.base,
            context_args={"release": release, "as_of": as_of, "question": question},
        )
    except TextEditRefusal as refused:
        alternatives = refused.alternatives
        if refused.code == "edit_changes_shape":
            alternatives = tuple(
                a
                for a in base_projected.answer["parts"][0].get("alternatives") or []
                if a["relation"] in ("measure", "scope")
            )
        return refused_answer(
            question=question,
            release=release,
            as_of=as_of,
            refusal=_refusal(refused.code, refused.detail, alternatives),
            rows=base_projected,
        )


async def _edited_answer(
    read: EditRead,
    described: DescribedPart,
    base: Mapping[str, Any],
    base_projected: Projected,
    *,
    deps: SearchDeps,
    base_id: str,
    context_args: Mapping[str, Any],
) -> Projected:
    part = described.part
    if read.other:
        edit_of(read, base, {})  # raises the shape refusal before any name is resolved
    sources = [item["id"] for item in role_items(part, "source", base_id=base_id)[:SOURCES_LISTED]]
    resolved = await resolve_names(
        read, part, deps=deps, base_id=base_id, base=base, sources=sources
    )
    edit_set, clear = edit_of(read, base, resolved, sources=sources)
    if not edit_set and not clear:
        return base_projected
    try:
        edited = apply_edit(base, set=edit_set or None, clear=clear or None)
    except EditRefused as exc:
        raise TextEditRefusal(exc.code, exc.detail) from exc
    try:
        resolution = await describe_resolution(edited, context=deps)
    except EngineInputError as exc:
        raise TextEditRefusal(edit_refusal_code(exc), str(exc)) from exc
    except (NotDescribable, IdentityError) as exc:
        raise TextEditRefusal("requested_option_unavailable", str(exc)) from exc
    projected = project_named(resolution, context=projection_context(**context_args))
    edit = edit_body(base_id, edit_set, clear)
    assert edit is not None
    projected.answer["parts"][0]["edit"] = edit
    return projected
