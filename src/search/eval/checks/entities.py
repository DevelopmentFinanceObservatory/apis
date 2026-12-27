"""``entities``: the exact set of (dcid, role) pairs the answer binds.

Reads ``definition.identity.entities`` (role to dcids) and, for an entity marked
``expands``, ``resolved.entity_groups``: a group read as members passes when the answer
records that group's node on its role and binds at least one member there. A group named by
``group_id`` matches a recorded group with the same membership registry ``group_id``. A
group named by ``label`` matches a recorded group with no node (a null dcid) whose label
is the same, ignoring case and surrounding space. An unsupported answer has no ``resolved`` half and
records no group. A group the answer reads as its published total (a recorded ``total``) is
not read as members, so it fails unless ``or_total`` names that total and it alone is bound
on the role. The members on a group's role are left out of the exact comparison.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from search.eval.cases import ExpectedEntity, StatusExpect
from search.eval.checks.answers import Answer, over_answers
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


def _group(entity: ExpectedEntity, answer: Answer, ctx: ScoreContext) -> Result:
    role = str(entity.role)
    bound = (answer.identity("entities", ctx) or {}).get(role)
    if entity.or_total is not None and list(bound or ()) == [entity.or_total]:
        return PASS
    recorded = answer.read("resolved.entity_groups", ctx) if answer.is_spec else None
    group = (recorded or {}).get(role) or {}
    dcid = group.get("ref")
    if entity.group_id is not None:
        name = entity.group_id
        group_id = group.get("group_id")
        if group_id != name:
            named = dcid or group_id or group.get("label")
            return fail(f"group {name} on {role}: the answer names group {named!r}")
    elif entity.label is not None:
        name = entity.label
        label = group.get("label")
        if dcid is not None or not _same_label(label, name):
            return fail(f"group {name!r} on {role}: the answer names group {dcid or label!r}")
    else:
        name = str(entity.dcid)
        if dcid != entity.dcid:
            return fail(f"group {name} on {role}: the answer names group {dcid!r}")
    if not bound:
        return fail(f"group {name} on {role}: no member is bound")
    total = group.get("total")
    if total is not None:
        return fail(
            f"group {name} on {role}: read as total {total!r} with {list(bound)} bound, "
            f"accepted total {entity.or_total!r}"
        )
    return PASS


def match_entities(expected: list[ExpectedEntity], answer: Answer, ctx: ScoreContext) -> Result:
    if any(unconfirmed(e.dcid, e.role) for e in expected):
        return unverifiable("entities are unconfirmed")
    groups = [e for e in expected if e.expands]
    group_roles = {str(e.role) for e in groups}
    bound = answer.identity("entities", ctx) or {}
    got = {
        (dcid, role) for role, dcids in bound.items() if role not in group_roles for dcid in dcids
    }
    want = {(str(e.dcid), str(e.role)) for e in expected if not e.expands}
    exact = (
        PASS
        if got == want
        else fail(f"entities: extra {sorted(got - want)}, missing {sorted(want - got)}")
    )
    return all_of([exact, *(_group(e, answer, ctx) for e in groups)])


@register_part("entities")
def entities(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    """The answer binds exactly the expected entities on their roles."""
    expected = block.entities
    if expected is None:
        return NA
    if ctx.api_version == 2:
        return _native_entities(expected, part, ctx)
    return over_answers(
        part, ctx, lambda answer: match_entities(expected, answer, ctx), reading=False
    )


def _native_entities(expected: list[ExpectedEntity], part: PartView, ctx: ScoreContext) -> Result:
    if any(unconfirmed(entity.dcid, entity.role) for entity in expected):
        return unverifiable("entities are unconfirmed")
    ids = dataset_ids(part)
    if ctx.datasets is None or ids is None:
        return unverifiable("entities: dataset definitions are unavailable or incomplete")
    role_of = {"observationAbout": "place", "origin": "provider", "destination": "recipient"}
    groups = [entity for entity in expected if entity.expands]
    group_roles = {role_of[str(entity.role)] for entity in groups}
    want = {
        (str(entity.dcid), role_of[str(entity.role)]) for entity in expected if not entity.expands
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
            for entity in groups:
                bound = roles.get(role_of[str(entity.role)], [])
                if entity.or_total is not None and bound == [entity.or_total]:
                    checks.append(PASS)
                elif entity.dcid is not None or entity.group_id is not None:
                    group = entity.group_id or entity.dcid
                    names = part.body.get("names")
                    matched = isinstance(names, list) and any(
                        isinstance(name, Mapping)
                        and name.get("kind") == role_of[str(entity.role)]
                        and name.get("member_of") == group
                        and name.get("node") in bound
                        for name in names
                    )
                    checks.append(
                        PASS
                        if matched
                        else unverifiable("entities: group membership is not evidenced")
                    )
                else:
                    names = part.body.get("names")
                    policy = shared_membership_policy()
                    group_refs = (
                        {
                            name["node"]
                            for name in names
                            if isinstance(name, Mapping)
                            and name.get("kind") == role_of[str(entity.role)]
                            and isinstance(name.get("node"), str)
                            and policy.kind_of(name["node"]) is not None
                            and _same_label(policy.get(name["node"]).label, str(entity.label))
                        }
                        if isinstance(names, list)
                        else set()
                    )
                    matched = (
                        isinstance(names, list)
                        and len(group_refs) == 1
                        and any(
                            isinstance(name, Mapping)
                            and name.get("kind") == role_of[str(entity.role)]
                            and name.get("member_of") in group_refs
                            and name.get("node") in bound
                            for name in names
                        )
                    )
                    checks.append(
                        PASS
                        if matched
                        else unverifiable(
                            "entities: group expansion is not stated by the definition"
                        )
                    )
            results.append(all_of(checks))
    except READ_ERRORS as exc:
        return infra_error(f"entities: dataset read failed: {exc}")
    return all_of(results)
