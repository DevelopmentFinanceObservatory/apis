"""The form in which a dataset states its lines to whoever calculates over it, the `as_input` of
`GET /v2/datasets/{id}`: `as_input` writes it, and `read_as_input` reads it back.

It has what a step needs to know of its input. A key that holds one member is marked on its
column, and `base` follows from the depth, which is 0 for a base dataset alone. Reading leaves the
other members of `Lines` at their defaults, since the form does not state them: `slots`,
`overlapping`, `bound`, `broken_down`, `named`, `members`, and `wholes`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.definition.values import Values


def as_input(lines: Lines, *, depth: int) -> dict[str, Any]:
    """What a dataset of `lines` states, whose definition is `depth` calculations deep. `values`
    is left out where the definition does not say what they are."""
    states = {
        "key": lines.keys,
        "single": lines.columns,
        "summed": lines.codes,
        "unstated": lines.unstated,
    }
    columns = [
        {"name": name, "state": state}
        | ({"one_member": True} if state == "key" and name in lines.one_member else {})
        for state, names in states.items()
        for name in names
    ]
    return {
        "columns": sorted(columns, key=lambda column: column["name"]),
        "kind": lines.kind,
        "spans": lines.spans,
        "one_period": lines.one_period,
        **({"values": lines.values} if lines.values is not None else {}),
        "depth": depth,
    }


def read_as_input(stated: Mapping[str, Any]) -> Lines:
    """The lines that `as_input` wrote as `stated`. A word that a later writer added reads as the
    contract says: a column of an unknown `state` as one that no step can name, an unknown `kind`
    as `points`, and unknown `values` as rates, which no step can add up or divide."""

    def named(state: str) -> frozenset[str]:
        return frozenset(each["name"] for each in stated["columns"] if each["state"] == state)

    values = stated.get("values")
    if values is not None:
        values = Values(values) if values in Values else Values.RATES
    return Lines(
        keys=named("key"),
        columns=named("single"),
        kind="span" if stated["kind"] == "span" else "points",
        base=stated["depth"] == 0,
        values=values,
        one_member=frozenset(each["name"] for each in stated["columns"] if each.get("one_member")),
        one_period=stated["one_period"],
        codes=named("summed"),
        unstated=named("unstated"),
        spans=stated["spans"],
    )


__all__ = ["as_input", "read_as_input"]
