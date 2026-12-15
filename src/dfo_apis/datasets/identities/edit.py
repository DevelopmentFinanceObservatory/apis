"""Apply an edit, `set` and `clear`, to a public base definition.

`set` merges `roles` and `facets` by key, so a role or facet axis it names is replaced whole
and every other one stays. `window`, `unit`, `open_roles` and `party_totals` are replaced
whole, and `shape` must equal the base's. `clear` returns each `roles.<role>`,
`open_roles.<role>` or `facets.<axis>` it names to unstated. `null` inside `facets` is a
binding and stays. An edit the merge cannot apply raises `EditRefused` with its contract code.
"""

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

type EditRefusalCode = Literal[
    "request_invalid", "edit_changes_shape", "conflicting_requested_options"
]

SET_MEMBERS = frozenset(
    {"shape", "roles", "open_roles", "window", "unit", "facets", "party_totals"}
)
MERGED_MEMBERS = ("roles", "facets")
PUBLIC_ROLES = frozenset({"provider", "recipient", "place"})
CLEAR_PATH = re.compile(r"^(roles|open_roles|facets)\.([A-Za-z0-9_]+)$")


class EditRefused(Exception):
    """An edit that cannot apply to its base, with the contract code, the JSON pointer into
    the edit body (`/set/...` or `/clear/<i>`) and a detail for the caller."""

    def __init__(self, code: EditRefusalCode, *, detail: str, pointer: str | None = None):
        super().__init__(f"{code}: {detail}")
        self.code: EditRefusalCode = code
        self.detail = detail
        self.pointer = pointer


def apply_edit(
    definition: Mapping[str, Any],
    *,
    set: Mapping[str, Any] | None = None,
    clear: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return `definition` after the edit. The input is left unchanged.

    Raises:
        EditRefused: `request_invalid` for an edit with neither member, a `set` member or
            role the definition has no place for, an empty role (removal is `clear`), a
            malformed `clear` path, or a derived base. `edit_changes_shape` for a `set`
            shape other than the base's. `conflicting_requested_options` for an edit that
            sets and clears one path, or a result that binds and opens one role.
    """
    if set is None and clear is None:
        raise EditRefused("request_invalid", detail="An edit needs set, clear or both.")
    if "inputs" in definition or "steps" in definition:
        raise EditRefused(
            "request_invalid",
            detail="A derived dataset has no roles, window, unit or facets to edit.",
            pointer="/base",
        )
    edit_set = dict(set or {})
    paths = _clear_paths(clear) if clear is not None else []
    _check_set(definition, edit_set)

    result = copy.deepcopy(dict(definition))
    for member, value in edit_set.items():
        if member in MERGED_MEMBERS:
            result.setdefault(member, {}).update(copy.deepcopy(value))
        else:
            result[member] = copy.deepcopy(value)
    for index, (group, name) in enumerate(paths):
        if _sets_path(edit_set, group, name):
            raise EditRefused(
                "conflicting_requested_options",
                detail=f"The edit both sets and clears {group}.{name}.",
                pointer=f"/clear/{index}",
            )
        if group == "open_roles":
            remaining = [role for role in result.get("open_roles", []) if role != name]
            result["open_roles"] = remaining
        else:
            result.get(group, {}).pop(name, None)
    for group in ("roles", "facets", "open_roles"):
        if group in result and not result[group]:
            del result[group]

    if both := sorted(result.get("roles", {}).keys() & frozenset(result.get("open_roles", []))):
        raise EditRefused(
            "conflicting_requested_options",
            detail=(
                f"The edited dataset would both name members of {both[0]} and list it "
                "member by member. Clear one of roles or open_roles for that role."
            ),
            pointer="/set",
        )
    return result


def _clear_paths(clear: Sequence[str]) -> list[tuple[str, str]]:
    if isinstance(clear, str) or not clear:
        raise EditRefused(
            "request_invalid", detail="clear lists at least one path.", pointer="/clear"
        )
    paths = []
    for index, path in enumerate(clear):
        match = CLEAR_PATH.match(path) if isinstance(path, str) else None
        if match is None:
            raise EditRefused(
                "request_invalid",
                detail="A clear path is roles.<role>, open_roles.<role> or facets.<axis>.",
                pointer=f"/clear/{index}",
            )
        paths.append((match[1], match[2]))
    return paths


def _check_set(definition: Mapping[str, Any], edit_set: Mapping[str, Any]) -> None:
    if unknown := sorted(edit_set.keys() - SET_MEMBERS):
        raise EditRefused(
            "request_invalid",
            detail=f"set takes {', '.join(sorted(SET_MEMBERS))}, not {unknown[0]}.",
            pointer=f"/set/{unknown[0]}",
        )
    if "shape" in edit_set and edit_set["shape"] != definition.get("shape"):
        raise EditRefused(
            "edit_changes_shape",
            detail="An edit keeps the measure. A different measure is a new question.",
            pointer="/set/shape",
        )
    for member in MERGED_MEMBERS:
        if member in edit_set and not isinstance(edit_set[member], Mapping):
            raise EditRefused(
                "request_invalid", detail=f"set.{member} is an object.", pointer=f"/set/{member}"
            )
    for role, members in edit_set.get("roles", {}).items():
        if role not in PUBLIC_ROLES:
            raise EditRefused(
                "request_invalid",
                detail=f"A role is provider, recipient or place, not {role}.",
                pointer=f"/set/roles/{role}",
            )
        if not members:
            raise EditRefused(
                "request_invalid",
                detail=f"set.roles.{role} names at least one member. Removal is clear.",
                pointer=f"/set/roles/{role}",
            )


def _sets_path(edit_set: Mapping[str, Any], group: str, name: str) -> bool:
    if group == "open_roles":
        return name in edit_set.get("open_roles", ())
    return name in edit_set.get(group, {})
