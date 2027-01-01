"""Read shape identity, constraint and role facts from fetched graph arcs.

A `FrozenArcs` is shared by every request of its snapshot, so parsed immutable values are kept on
it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from dfo_apis.search.runtime.errors import RoleSignatureError
from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name
from dfo_data_tools.indexes.origin_catalogue.tables.frozen_arcs import FrozenArcs
from dfo_data_tools.indexes.statvar_members.types import FiveTuple as FiveTuple
from dfo_data_tools.platform.vocabulary.declared_roles import declared_roles, roles_by_axis

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.families.shape import SlotKeyDraft

_OBSERVATION_ABOUT = "observationAbout"


def _kept_on_answer[T](read: Callable[[dict], T]) -> Callable[[dict], T]:
    """`read` must return an immutable value."""

    @functools.wraps(read)
    def kept(arcs: dict) -> T:
        if isinstance(arcs, FrozenArcs):
            return arcs.derived(read)
        return read(arcs)

    return kept


def dcids_for(arcs: dict, prop: str) -> list[str]:
    nodes = arcs.get(prop, {}).get("nodes", [])
    return [n["dcid"] for n in nodes if "dcid" in n]


def read_name(arcs: dict, dcid: str) -> str | None:
    names = [value for n in arcs.get("name", {}).get("nodes", []) if (value := n.get("value"))]
    return label_or_self_name(names, dcid)


def value_for(arcs: dict, prop: str) -> str | None:
    nodes = arcs.get(prop, {}).get("nodes", [])
    for n in nodes:
        if "value" in n:
            return n["value"]
    dcids = dcids_for(arcs, prop)
    return dcids[0] if dcids else None


def _is_unresolved(arcs: dict, prop: str) -> bool:
    nodes = arcs.get(prop, {}).get("nodes", [])
    return bool(nodes) and value_for(arcs, prop) is None


def _is_provisional_target(arcs: dict, prop: str) -> bool:
    """A ProvisionalNode target may have a dangling dcid. The exact-type check keeps a target with a
    real type too.
    """
    nodes = arcs.get(prop, {}).get("nodes", [])
    return bool(nodes) and all(n.get("types") == ["ProvisionalNode"] for n in nodes)


@_kept_on_answer
def read_five_tuple(sv_arcs: dict) -> FiveTuple:
    """A ProvisionalNode qualifier reads as `None`. `denominator_unresolved` can coexist with the
    dcid kept for grouping.
    """
    pop_type = value_for(sv_arcs, "populationType") or ""
    meas_prop = value_for(sv_arcs, "measuredProperty") or ""
    stat_type = value_for(sv_arcs, "statType") or ""
    meas_qual = (
        None
        if _is_provisional_target(sv_arcs, "measurementQualifier")
        else value_for(sv_arcs, "measurementQualifier")
    )
    meas_denom = value_for(sv_arcs, "measurementDenominator")
    meas_denom_unresolved = _is_unresolved(
        sv_arcs, "measurementDenominator"
    ) or _is_provisional_target(sv_arcs, "measurementDenominator")
    return FiveTuple(
        population_type=pop_type,
        measured_property=meas_prop,
        stat_type=stat_type,
        measurement_qualifier=meas_qual,
        measurement_denominator=meas_denom,
        denominator_unresolved=meas_denom_unresolved,
    )


def standard_shape_id_for(five_tuple: FiveTuple) -> str:
    """A display slug, not identity. An unresolved denominator wins over its dcid, which keeps
    dangling per-capita shapes apart from aggregates.
    """
    if five_tuple.denominator_unresolved:
        denom_suffix = "_per_unresolved"
    elif five_tuple.measurement_denominator:
        denom_suffix = f"_per_{five_tuple.measurement_denominator}"
    else:
        denom_suffix = ""
    return (
        f"{five_tuple.population_type}_{five_tuple.measured_property}"
        f"_{five_tuple.stat_type}"
        + (f"_{five_tuple.measurement_qualifier}" if five_tuple.measurement_qualifier else "")
        + denom_suffix
    ).lower()


def read_constraints(sv_arcs: dict) -> dict[str, str]:
    """Unresolved arcs are omitted."""
    return dict(_constraint_pairs(sv_arcs))


@_kept_on_answer
def _constraint_pairs(sv_arcs: dict) -> tuple[tuple[str, str], ...]:
    result: dict[str, str] = {}
    for prop_dcid in dcids_for(sv_arcs, "constraintProperties"):
        value = value_for(sv_arcs, prop_dcid)
        if value is not None:
            result[prop_dcid] = value
    return tuple(result.items())


@_kept_on_answer
def read_declared_constraint_properties(sv_arcs: dict) -> tuple[str, ...]:
    return tuple(dcids_for(sv_arcs, "constraintProperties"))


@_kept_on_answer
def read_unresolved_constraints(sv_arcs: dict) -> frozenset[str]:
    """Properties whose asserted values lack dcids. Treat these as neither a match nor silence."""
    constraint_prop_dcids = dcids_for(sv_arcs, "constraintProperties")
    return frozenset(p for p in constraint_prop_dcids if _is_unresolved(sv_arcs, p))


class GroupRoles(NamedTuple):
    declared: tuple[str, ...]
    optional: frozenset[str]


def group_roles(arcs_by_sv: Mapping[str, dict]) -> GroupRoles:
    """Raises `RoleSignatureError` or `DegenerateObservationProperties`."""
    return union_roles([read_declared_roles(arcs) for arcs in arcs_by_sv.values()])


def union_roles(role_sets: Sequence[tuple[str, ...]]) -> GroupRoles:
    """The union of a group's role sets, with roles outside some set optional.

    Differing sets order by the widest, so input order does not matter. Raises `RoleSignatureError`
    when no one axis mapping covers the group.
    """
    optional: frozenset[str] = frozenset()
    if len({frozenset(roles) for roles in role_sets}) <= 1:
        declared = next(iter(role_sets), (_OBSERVATION_ABOUT,))
    else:
        if any(roles == (_OBSERVATION_ABOUT,) for roles in role_sets):
            raise RoleSignatureError(
                f"group mixes subject-only and role-bearing members: {sorted(role_sets)!r}"
            )
        ordered = sorted(role_sets, key=lambda roles: (-len(roles), roles))
        declared = tuple(dict.fromkeys(role for roles in ordered for role in roles))
        shared = frozenset.intersection(*(frozenset(roles) for roles in role_sets))
        optional = frozenset(declared) - shared
    try:
        roles_by_axis(declared)
    except ValueError as exc:
        raise RoleSignatureError(f"group roles cannot share one axis mapping: {exc}") from exc
    return GroupRoles(declared=declared, optional=optional)


@_kept_on_answer
def read_declared_roles(sv_arcs: dict) -> tuple[str, ...]:
    """No arc means `observationAbout`. A non-empty arc naming it raises
    `DegenerateObservationProperties`.
    """
    return declared_roles(tuple(dcids_for(sv_arcs, "observationProperties")))


def read_slot_taxonomy(
    *,
    slot_keys: Sequence[SlotKeyDraft],
    member_facts: Mapping[str, MemberFacts],
) -> dict[str, list[str]]:
    """Bindable values per slot, in first-seen order over `member_facts`."""
    observed: dict[str, dict[str, None]] = {}
    for member in member_facts.values():
        for prop_dcid, value_dcid in member.read_constraints().items():
            observed.setdefault(prop_dcid, {})[value_dcid] = None

    taxonomy = {}
    for slot in slot_keys:
        prop = slot.property_dcid
        if prop is None:
            continue
        values = observed.get(prop)
        if values:
            taxonomy[f"{slot.axis}:{prop}"] = list(values)

    return taxonomy
