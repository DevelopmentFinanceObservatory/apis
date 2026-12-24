"""What the rows of a result measure, read from the steps that made it.

The rows a `compare`, a sum or a share gives are named by an id that says nothing of what they
measure. Their steps say it: an amount measures what its statistical variables state (`Stated`), a
two-sided step, a growth and a position measure their operation over what each side does (`Made`),
an `aggregate`, a `filter` and any other `rank` measure what their input does, and a `join` keeps
the measure of each side. A stored result is read through the steps of its definition, so it
measures what the same steps in one definition do.

The id of a step rests on the engine's version wherever the step reads another, so the id in a
stored row cannot be made again from the definition. A stored row under such an id is of any of the
steps of its version that make one. So where a stored `join` has two such results, a `filter` that
leaves the rows of one can still be refused beside a third, though the same steps in one definition
are not.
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
    """What `operation` gives of `sides`, each the measures its rows can be of."""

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


# A step, or the version id of a dataset one reads.
type Node = Step | str


def computed_node(tree: Mapping[str, Any], version_of: Callable[[str], str]) -> Node:
    """The `tree` of a run as it computed it (`Evaluation.tree`). `version_of` gives the version of
    a root by the content version of its frame."""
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
    """The last of the `steps` of a definition whose inputs are at the version ids `inputs`."""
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
    """What the rows of `node` under the variable `name` can measure, or all its rows where that is
    `None`: none where it has no such rows. `of_version` gives this of a version."""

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
    """Whether every one of `found` is known and of one measure. `one` says it of what variables
    state."""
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
    """Whether `name` is one a step gives its rows (`output_digest.minted_variable_names`)."""
    return name.startswith(("ops_", "mv_"))
