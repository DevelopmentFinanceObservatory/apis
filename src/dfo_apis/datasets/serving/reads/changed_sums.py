"""Whether a calculation has a change over a sum, which its version states the `one_year_members` of.

A `growth` reads a sum where its input is an `aggregate` whose operation is `sum`, through any
`filter` between them. The sum can be a step of the calculation or the last step of one it reads, and
it can add the rows of another sum below it. A sum over all years has no two years to compare.
A build computes the sums under an input again to tell their members, and a head whose facts say
nothing of them is due a build, both by this rule.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dfo_apis.stores.database.v2_versions import Version

type Steps = Sequence[Mapping[str, Any]]


def changed_inputs(steps: Steps) -> frozenset[str]:
    """The inputs of a calculation of `steps` whose rows a `growth` compares, or a sum that it
    compares adds."""
    read = [_read(steps, step["input"]) for step in steps if step["op"] == "growth"]
    return frozenset(name for name, _ in read if name is not None)


def added_inputs(steps: Steps) -> frozenset[str]:
    """The input whose rows are those of the last of `steps`, or that it adds as a sum."""
    name, _ = _read(steps, steps[-1]["as"])
    return frozenset() if name is None else frozenset({name})


def changes_a_sum(
    steps: Steps,
    inputs: Mapping[str, str],
    *,
    version: Callable[[str], Version | None],
    steps_of: Callable[[str], Steps | None],
) -> bool | None:
    """Whether a `growth` of `steps`, over the versions `inputs` by name, reads a sum. `version`
    gives the row of a version, and `steps_of` the steps of a derived dataset. `None` where one that
    a row or a definition is gone of may be a sum."""

    def sums(at: Steps, name: str, read: Mapping[str, str]) -> bool | None:
        source, summed = _read(at, name)
        if summed or source is None:
            return summed
        row = version(read[source]) if source in read else None
        if row is None:
            return None
        if not row.inputs:
            return False
        below = steps_of(row.dataset_id)
        return None if below is None else sums(below, below[-1]["as"], row.inputs)

    found = {sums(steps, step["input"], inputs) for step in steps if step["op"] == "growth"}
    return True if True in found else None if None in found else False


def is_a_sum(
    version_id: str,
    *,
    version: Callable[[str], Version | None],
    steps_of: Callable[[str], Steps | None],
) -> bool | None:
    """Whether the rows of `version_id` are those of a sum, as `changes_a_sum` reads one."""
    change = [{"as": "", "op": "growth", "input": "of"}]
    return changes_a_sum(change, {"of": version_id}, version=version, steps_of=steps_of)


def _read(steps: Steps, name: str) -> tuple[str | None, bool]:
    """The input under the step or input `name` of `steps`, through filters and sums alone, `None`
    where another step is between them, and whether the first step under them all is a sum."""
    by_name = {step["as"]: step for step in steps}
    summed = False
    while (step := by_name.get(name)) is not None:
        if step["op"] == "aggregate" and step["operation"] == "sum" and step.get("period") != "all":
            summed = True
        elif step["op"] != "filter":
            return None, summed
        name = step["input"]
    return name, summed


__all__ = ["Steps", "added_inputs", "changed_inputs", "changes_a_sum", "is_a_sum"]
