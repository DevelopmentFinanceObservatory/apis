"""``entities``: the exact set of (dcid, role) pairs the answer binds.

Reads ``roles`` in the stored definition of each dataset the part names and, for an entity
marked ``expands``, ``parts[].names[].{node,kind,member_of,total_of}``: a group read as members
passes when a name bound on its role states it is a member of that group. A group named by
``label`` is the membership registry's group of that label, ignoring case and surrounding
space. A group the answer reads as its published total is not read as members, so it fails
unless ``or_total`` names that total and it alone is bound on the role. The members on a
group's role are left out of the exact comparison.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.stores.specs.definition import ROLES
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from search.eval.cases import ExpectedEntity, StatusExpect
from search.eval.checks.base import (
    NA,
    PASS,
    READ_ERRORS,
    PartView,
    Result,
    ScoreContext,
    all_of,
    fail,
    infra_error,
    register_part,
    unconfirmed,
    unverifiable,
)
from search.eval.checks.native import dataset_ids


def _same_label(a: object, b: str) -> bool:
    return isinstance(a, str) and a.strip().casefold() == b.strip().casefold()


@register_part("entities")
def entities(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The answer binds exactly the expected entities on their roles."""
    expected = block.entities
    if expected is None:
        return NA
    return _native_entities(expected, part, ctx)


def _native_entities(expected: list[ExpectedEntity], part: PartView, ctx: ScoreContext) -> Result:
    if any(unconfirmed(entity.dcid, entity.role) for entity in expected):
        return unverifiable("entities are unconfirmed")
    ids = dataset_ids(part)
    if ctx.datasets is None or ids is None:
        return unverifiable("entities: dataset definitions are unavailable or incomplete")
    groups = [entity for entity in expected if entity.expands]
    group_roles = {ROLES[str(entity.role)] for entity in groups}
    want = {
        (str(entity.dcid), ROLES[str(entity.role)]) for entity in expected if not entity.expands
    }
    results = []
    try:
        for dataset_id in ids:
            dataset = ctx.datasets(dataset_id)
            definition = dataset.get("definition")
            if dataset.get("kind") != "base" or not isinstance(definition, Mapping):
                results.append(unverifiable("entities: base definition is unavailable"))
                continue
            roles = definition.get("roles", {})
            if not isinstance(roles, Mapping) or any(
                not isinstance(values, list) or not all(isinstance(value, str) for value in values)
                for values in roles.values()
            ):
                results.append(unverifiable("entities: invalid roles"))
                continue
            got = {
                (dcid, role)
                for role, dcids in roles.items()
                if role not in group_roles
                for dcid in dcids
            }
            checks = [
                PASS
                if got == want
                else fail(f"entities: extra {sorted(got - want)}, missing {sorted(want - got)}")
            ]
            checks.extend(_native_group(entity, roles, part) for entity in groups)
            results.append(all_of(checks))
    except READ_ERRORS as exc:
        return infra_error(f"entities: dataset read failed: {exc}")
    return all_of(results)


def _native_group(entity: ExpectedEntity, roles: Mapping[str, list[str]], part: PartView) -> Result:
    """Whether the part reads `entity` as its members. A bound party's name states the group
    it was expanded from (``member_of``) or is the published total of (``total_of``), so a
    name stating another group, or this group's total, contradicts the case. With neither the
    answer has no evidence of the group."""
    role = ROLES[str(entity.role)]
    bound = roles.get(role, [])
    if entity.or_total is not None and bound == [entity.or_total]:
        return PASS
    names = part.body.get("names")
    parties = [
        name
        for name in (names if isinstance(names, list) else ())
        if isinstance(name, Mapping) and name.get("kind") == role
    ]
    served = [name for name in parties if name.get("node") in bound]
    stated = {name["member_of"] for name in served if isinstance(name.get("member_of"), str)}
    totals = {name["total_of"] for name in served if isinstance(name.get("total_of"), str)}
    if entity.label is None:
        wanted = {str(entity.group_id or entity.dcid)}
        others = stated - wanted
    else:
        policy = shared_membership_policy()
        registered = {
            ref: _same_label(policy.get(ref).label, entity.label)
            for ref in stated | totals | {name.get("node") for name in parties}
            if isinstance(ref, str) and policy.kind_of(ref) is not None
        }
        named = {name.get("node") for name in parties}
        wanted = {ref for ref, same in registered.items() if same and ref in named}
        others = {ref for ref in stated if registered.get(ref) is False}
    where = f"group {entity.label or entity.group_id or entity.dcid} on {role}"
    if len(wanted) == 1 and stated & wanted:
        return PASS
    if others:
        return fail(f"{where}: the answer names members of {sorted(others)}")
    if totals & wanted:
        return fail(f"{where}: read as the total {bound}, accepted total {entity.or_total!r}")
    return unverifiable(f"{where}: the answer states no group membership")
