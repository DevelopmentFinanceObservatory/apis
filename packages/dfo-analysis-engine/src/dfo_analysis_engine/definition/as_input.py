"""The `as_input` of `GET /v2/datasets/{id}`: writing and reading the lines a step needs.

Reading leaves the `Lines` members the form does not state at their defaults.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.definition.values import Values


def as_input(lines: Lines, *, depth: int) -> dict[str, Any]:
    """`values` is left out where the definition does not say what they are."""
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
    """Words a later writer added read as the contract says: an unknown `state` as a column no step
    can name, an unknown `kind` as `points`, unknown `values` as rates, which cannot be summed or
    divided.
    """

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
