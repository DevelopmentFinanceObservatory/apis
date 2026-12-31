"""What identifies a line of a base definition (`base_lines`), from which
`dfo_analysis_engine.definition.lines` derives the lines of each step over it.

A base definition's key columns are its open roles, each role bound to more than one member and
each slot bound to a set of more than one node, since each member has a line. A definition that
names no role of a measure observed at places reads every place
(`stores.specs.runtime.holds_every_place`), and its key column is `place`. A step reads the rows of
a party that the definition leaves unnamed without their group totals
(`serving.builds.unstated_parties`). An `aggregate` directly over the definition may name a slot
that the definition leaves unbound, or binds to one code (the rows then contain that code and those
below it), where the slot's codes add up to the total (`stores.specs.runtime.left_out_codes`). The
root of the `aggregate` is then summed by that slot too. An open role that is no party
(`provider`, `recipient` or `place`), such as `sector`, and a slot bound to a set are properties of
the statistical variables, which the build keeps as `stat_var_<slot>` columns."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1

from dfo_analysis_engine.definition.lines import FLOW_PARTIES, PARTY_WORDS, Lines, is_named
from dfo_analysis_engine.definition.values import Values
from dfo_apis.stores.specs.definition import ROLES, public_definition
from dfo_apis.stores.specs.derived import column_name
from dfo_apis.stores.specs.node_names import bound_ids
from dfo_apis.stores.specs.runtime import (
    bound_codes,
    holds_every_place,
    is_summable,
    left_out_codes,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis


def variables_between_parties(code_index: CodeIndex | None) -> Callable[[str], bool]:
    """A function that says whether `code_index` observes a statistical variable between parties,
    as `base_lines` asks (`observed_party_axes`)."""
    return lambda variable: bool(observed_party_axes(code_index, variable))


def observed_party_axes(code_index: CodeIndex | None, variable: str) -> frozenset[RoleAxis]:
    """The axes of the parties that `code_index` observes `variable` by. A variable the index lacks
    is taken as observed at places.

    Raises:
        ValueError: there is no index to ask.
    """
    if code_index is None:
        raise ValueError(f"No code index says what {variable} is observed at")
    row = code_index.statvar_by_dcid(variable)
    properties = () if row is None else row.observation_properties
    return frozenset(axis for each in properties if (axis := role_key_axis(each)) is not None)


def bound_members(
    definition: Mapping[str, Any], *, aliases: Mapping[str, str]
) -> dict[str, frozenset[str]]:
    """The ids that a public or legacy base definition binds each column to, a slot's or a role's,
    by the name `base_lines` gives the column."""
    if legacy := definition.get("identity_version") == SPEC1:
        definition = public_definition(dict(definition))
    roles = {
        _role_word(role, legacy=legacy): binding
        for role, binding in definition.get("roles", {}).items()
    }
    bindings = {**definition.get("shape", {}).get("slots", {}), **roles}
    return {
        column_name(word, aliases): bound_ids(binding, aliases)
        for word, binding in bindings.items()
    }


def _role_word(role: str, *, legacy: bool) -> str:
    """The word of the column of `role`. A legacy pin preserves the caller's graph role spelling, as
    named before materialisation."""
    axis = role_key_axis(role) if legacy else None
    return role if axis is None else ROLES[axis]


def base_lines(
    definition: Mapping[str, Any],
    *,
    between_parties: Callable[[str], bool],
    name: Callable[[str], str] = str,
) -> Lines:
    """The lines of a public or legacy base definition, with the deployment's column aliases.
    `between_parties` says whether a statistical variable is observed between parties, so that
    it has no `place` column (`variables_between_parties`). The definition does not say whether its
    rows are ratios, so `Lines.wholes` is empty (`stored_inputs.StoredInputs.lines`)."""
    legacy = definition.get("identity_version") == SPEC1
    if legacy:
        definition = public_definition(dict(definition))

    def role_name(role: str) -> str:
        return name(_role_word(role, legacy=legacy))

    opened = {role_name(role) for role in definition.get("open_roles", ())}
    keys: set[str] = set(opened)
    columns: set[str] = set()
    for role, members in definition.get("roles", {}).items():
        (keys if isinstance(members, list) and len(members) > 1 else columns).add(role_name(role))
    named_lists = {
        role_name(role)
        for role, members in definition.get("roles", {}).items()
        if isinstance(members, list) and is_named(members)
    }
    members = {
        word: bound if isinstance(bound, str) else bound[0]
        for role, bound in definition.get("roles", {}).items()
        if (word := role_name(role)) in columns
    }
    slots = opened - PARTY_WORDS
    for slot, binding in definition.get("shape", {}).get("slots", {}).items():
        match binding:
            case {"set": [_, _, *_]}:
                slots.add(name(slot))
            case (str() as one) | {"exact": str() as one} | {"set": [str() as one]}:
                members[name(slot)] = one
    every_place = holds_every_place(definition, between_parties=between_parties)
    if every_place:
        keys.add("place")
    named = keys | columns
    # A definition that names a party measures a flow, and so does one that names no role and
    # reads no places.
    unstated = (
        FLOW_PARTIES - named
        if named & FLOW_PARTIES or not (named or every_place)
        else frozenset[str]()
    )
    codes, overlapping = (
        frozenset(map(name, left_out)) - named - slots - FLOW_PARTIES
        for left_out in left_out_codes(definition)
    )
    held = bound_codes(definition)
    one_code = {slot for slot, bound in held.items() if len(bound) == 1}
    summable = {slot for slot in one_code if is_summable(slot)}
    window = definition.get("window", {})
    first, last = window.get("from"), window.get("to")
    return Lines(
        keys=frozenset(keys | slots),
        columns=frozenset(columns),
        slots=frozenset(slots),
        base=True,
        values=_base_values(definition.get("shape", {})),
        one_period=window.get("kind") == "latest" or (first is not None and first == last),
        codes=codes | set(map(name, summable)),
        overlapping=overlapping | set(map(name, one_code - summable)),
        bound={name(slot): bound for slot, bound in held.items()},
        unstated=unstated,
        named=frozenset(named_lists & PARTY_WORDS),
        members=members,
    )


def _base_values(shape: Mapping[str, Any]) -> Values | None:
    """What the values of a base definition of `shape` are. A denominator is of a rate or of a
    percentage, and the name of a variable says neither."""
    return None if {"variable", "measurement_denominator"} & shape.keys() else Values.AMOUNTS


__all__ = ["base_lines", "bound_members", "observed_party_axes", "variables_between_parties"]
