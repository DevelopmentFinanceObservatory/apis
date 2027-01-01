"""What the rows of a result measure, read from the steps that made it, since the id of a `compare`,
sum or share says nothing of it. A step id rests on the engine's version where the step reads
another, so a stored row under one is of any step of its version that makes one, and a filter can
be refused where the same steps in one definition are not.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.analysis.builds.tree import verb_of
from dfo_apis.datasets.analysis.runner.requests import SLOTS

_NAMING = frozenset({Verb.COMPARE, Verb.SUM_OF, Verb.SHARE_OF, Verb.QUOTIENT_OF})


@dataclass(frozen=True, slots=True)
class Stated:
    """What the statistical `variables` state, whose rows are one amount."""

    variables: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Made:
    operation: str
    sides: tuple[frozenset[Measure], ...]


@dataclass(frozen=True, slots=True)
class NotKnown:
    """The measure of a result whose steps cannot be read."""


type Measure = Stated | Made | NotKnown


@dataclass(frozen=True, slots=True)
class Step:
    """One step over the steps and versions it reads. `makes` is its `operation` where that changes
    what is measured. `name` is the id its rows have, `None` where it is not known."""

    makes: str | None
    names_rows: bool
    sides: tuple[Node, ...]
    name: str | None = None


type Node = Step | str


def computed_node(tree: Mapping[str, Any], version_of: Callable[[str], str]) -> Node:
    """`version_of` gives a root's version by the content version of its frame."""
    if "root" in tree:
        return version_of(tree["frame"]["content_version"])
    verb, parameters = tree["op_spec"]["verb"], tree["op_spec"]["parameters"]
    makes = _made(
        verb,
        change=parameters.get("change"),
        position=bool(parameters.get("per_period")) and parameters.get("limit") is None,
    )
    return Step(
        makes=makes,
        names_rows=verb in _NAMING,
        sides=tuple(
            computed_node(tree["inputs"][slot], version_of)
            for slot in SLOTS[verb]
            if slot is not None
        ),
        name=tree["frame"]["spec_id"],
    )


def stored_node(steps: Sequence[Mapping[str, Any]], inputs: Mapping[str, str]) -> Node:
    nodes: dict[str, Node] = dict(inputs)
    for step in steps:
        verb = verb_of(step)
        nodes[step["as"]] = Step(
            makes=_made(
                verb,
                change="absolute" if step.get("operation") == "difference" else "relative",
                position=step.get("output") == "position",
            ),
            names_rows=verb in _NAMING,
            sides=tuple(nodes[step[side]] for side in ("input", "of") if side in step),
        )
    return nodes[steps[-1]["as"]]


def _made(verb: str, *, change: object, position: bool) -> str | None:
    if verb in _NAMING:
        return str(verb)
    if verb == Verb.GROWTH:
        return f"{verb} {change}"
    return "position" if verb == Verb.RANK and position else None


def measures(
    node: Node, name: str | None, *, of_version: Callable[[str, str | None], frozenset[Measure]]
) -> frozenset[Measure]:
    """`name` `None` means all rows. The result is empty where there are no such rows."""

    def walk(node: Node, *, by_id: bool) -> frozenset[Measure]:
        if isinstance(node, str):
            # A name that a step of this run made is in no stored row.
            return frozenset() if by_id else of_version(node, name)
        if node.names_rows:
            if name is not None and not (
                node.name == name if by_id else node.name is None and _is_an_id(name)
            ):
                return frozenset()
            sides = [measures(side, None, of_version=of_version) for side in node.sides]
            assert node.makes is not None
            return frozenset({Made(node.makes, tuple(sides))})
        found = frozenset[Measure]().union(*(walk(side, by_id=by_id) for side in node.sides))
        if node.makes is None:
            return found
        return frozenset(Made(node.makes, (frozenset({each}),)) for each in found)

    if name is not None and (found := walk(node, by_id=True)):
        return found
    return walk(node, by_id=False)


def alike(found: frozenset[Measure], *, one: Callable[[Sequence[Stated]], bool]) -> bool:
    stated = [each for each in found if isinstance(each, Stated)]
    made = [each for each in found if isinstance(each, Made)]
    if stated:
        return len(stated) == len(found) and one(stated)
    if not made or len(made) < len(found) or len({each.operation for each in made}) > 1:
        return False
    return all(
        alike(frozenset().union(*sides), one=one)
        for sides in zip(*(each.sides for each in made), strict=True)
    )


def _is_an_id(name: str) -> bool:
    return name.startswith(("ops_", "mv_"))
