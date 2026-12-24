"""What a derived build says of a step that surely counts the same amounts twice.

The engine finds three faults (`Evaluation.counted_twice`, `added_over_years` and
`part_of_no_whole`): two series that share amounts, the years of an amount at one date added up, and
a share of a total that has nothing of its part. A certain one is refused before a file is written
(`refused`), with the words of `dfo_apis.datasets.wire.shared_amounts` and the step to change.

`unlisted_series` reads what the check needs of the statistical variables the code index does not
list. It fails open to a caution: what it cannot read is not known, which refuses nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Any

from dfo_analysis_engine.kernel.memberships import (
    AddedOverYears,
    CountedTwice,
    PartOfNoWhole,
    ShareFault,
)
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.reader_words import Sides, listed
from dfo_apis.datasets.analysis.builds.tree import step_names
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.wire.shared_amounts import (
    Labels,
    SharedAmountsRefusal,
    amount_of,
    series_counted_twice,
    share_part_outside,
    stock_added_over_years,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.series_relations import SeriesDefinition
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.materialise.reads.enrichment import INDIVIDUAL_PROBE_BUDGET
from dfo_data_tools.materialise.reads.graph import GraphReader

logger = logging.getLogger(__name__)

UNLISTED_READ_S = 3.0
"""The most seconds a build waits for the definitions of the variables its code index lacks."""

_CONSTRAINTS = "constraintProperties"
_TYPE_OF = "typeOf"
_STATISTICAL_VARIABLE = "StatisticalVariable"
_MEASURE_ARCS = {
    "population_type": "populationType",
    "measured_property": "measuredProperty",
    "stat_type": "statType",
    "measurement_qualifier": "measurementQualifier",
    "measurement_denominator": "measurementDenominator",
}
"""The arc of each field of a `FiveTuple`."""

type Fault = CountedTwice | AddedOverYears | PartOfNoWhole


def unlisted_series(
    variables: Collection[str], *, index: CodeIndex, graph: GraphReader, deadline: float | None
) -> dict[str, SeriesDefinition]:
    """The definition of each of `variables`, bare dcids, that `index` does not list, as the graph
    states it. One is left out where the graph has several values of an arc of its measure, or none
    of a constraint it declares. None is there where the graph does not answer by `deadline` or
    within `UNLISTED_READ_S`."""
    refs = sorted(ref for ref in variables if index.statvar_by_dcid(ref) is None)
    if not refs:
        return {}
    ends_at = monotonic() + UNLISTED_READ_S
    ends_at = ends_at if deadline is None else min(ends_at, deadline)

    def read(dcids: Sequence[str], properties: Sequence[str]) -> Mapping[str, Any]:
        return graph.node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=INDIVIDUAL_PROBE_BUDGET,
            deadline=ends_at,
        )

    try:
        found = {
            ref: arcs
            for ref, arcs in read(refs, (_TYPE_OF, *_MEASURE_ARCS.values(), _CONSTRAINTS)).items()
            if arcs and _STATISTICAL_VARIABLE in arcs.get(_TYPE_OF, ())
        }
        stated = sorted({prop for arcs in found.values() for prop in arcs.get(_CONSTRAINTS, ())})
        bound = read(sorted(found), stated) if stated else {}
    except Exception:
        logger.warning(
            "The definitions of %d statistical variables could not be read",
            len(refs),
            exc_info=True,
        )
        return {}
    definitions = {}
    for ref, arcs in found.items():
        measure = {name: arcs.get(arc, ()) for name, arc in _MEASURE_ARCS.items()}
        held = bound.get(ref) or {}
        values = {prop: frozenset(held.get(prop, ())) for prop in arcs.get(_CONSTRAINTS, ())}
        if all(values.values()) and all(len(each) < 2 for each in measure.values()):
            stated_once = {name: each[0] for name, each in measure.items() if each}
            definitions[ref] = SeriesDefinition(
                measure=FiveTuple(**stated_once), values=values, name=ref
            )
    return definitions


class SharedAmountsRefused(Exception):
    """A step surely counts the same amounts twice. `problem` is what the build's job fails with."""

    def __init__(self, problem: Mapping[str, object]) -> None:
        super().__init__(problem["detail"])
        self.problem = problem


def certain_faults(evaluation: Evaluation) -> list[Fault]:
    """The faults of `evaluation` that refuse it: series, then years, then a share."""
    found = (evaluation.counted_twice, evaluation.added_over_years, evaluation.part_of_no_whole)
    return [each for each in found if each is not None and each.certain]


def named_refs(faults: Collection[Fault]) -> set[str]:
    """The cells of the `faults` that a sentence names, whose names the graph gives."""
    refs: set[str] = set()
    for fault in faults:
        if isinstance(fault, AddedOverYears):
            refs.update((fault.series, fault.part))
        else:
            refs.update((*fault.series, *fault.refs))
        if isinstance(fault, CountedTwice):
            refs.update(fault.donors)
    return refs - {""}


@dataclass(frozen=True, kw_only=True)
class SeriesWords:
    """What the sentences about the series of a derived `definition` call them. `held` has the
    variables of each input, as bare dcids, and those of the inputs it was computed from.
    `stands_for` has the variables behind each name that a sum of several gives its rows, `names`
    the graph's name of each variable, place and party that has one."""

    definition: Mapping[str, Any]
    sides: Sides
    held: Mapping[str, frozenset[str]]
    stands_for: Mapping[str, tuple[str, ...]]
    names: Mapping[str, str]
    codes: CodeIndex

    def variables(self, series: str) -> tuple[str, ...]:
        """The variables, as bare dcids, that the rows under the cell `series` are of."""
        cell = bare_dcid(series)
        return tuple(map(bare_dcid, self.stands_for.get(cell, (cell,))))

    def inputs(self, series: str, *, step: str) -> list[str]:
        """The inputs that have `series`, of those that `step` reads."""
        wanted = set(self.variables(series))
        read = self._read_by(step)
        return [name for name, held in self.held.items() if name in read and wanted <= held]

    def pair(self, one: str, other: str, *, step: str) -> Labels:
        """The labels of two series. Two of one label, as those of one input are, have the names of
        their variables, and both are empty where one has no name."""
        labels = self.label(one, step=step), self.label(other, step=step)
        if labels[0] == labels[1]:
            labels = self._own(one), self._own(other)
        return labels if all(labels) else ("", "")

    def label(self, series: str, *, step: str) -> str:
        """What the one input of `step` with `series` measures, else the variable's own name, and
        nothing where it has none."""
        inputs = self.inputs(series, step=step)
        if len(inputs) == 1 and self.sides.has_measure(inputs[0]):
            return self.sides.called(inputs[0])
        return self._own(series)

    def node(self, series: str, *, step: str) -> dict[str, str]:
        """`series` as the `params` of a problem name it: its variable, or the dataset of a sum of
        several, whose cell starts with the dataset's id."""
        variables = self.variables(series)
        if len(variables) == 1:
            return {"id": variables[0], "label": self.names.get(variables[0], variables[0])}
        dataset = bare_dcid(series).partition(".")[0]
        return {"id": dataset, "label": self.label(series, step=step).strip('"') or dataset}

    def share_labels(self, found: PartOfNoWhole, *, step: str) -> Labels:
        """The part and the whole, each with its place or party where those tell the two apart. The
        two are the sides of the share where no name does."""
        one, other = found.series or ("", "")
        labels = self.pair(one, other, step=step) if one and other else ("", "")
        if not all(labels):
            labels = self._shared_sides(step)
        named = [
            amount_of(label, name, role=found.dimension) if (name := self.names.get(ref)) else label
            for label, ref in zip(labels, found.refs, strict=False)
        ]
        part, whole = (*named, *labels[len(named) :])
        return self._shared_sides(step) if part == whole else (part, whole)

    def coded_under_whole(self, found: PartOfNoWhole) -> bool:
        """Whether the part has a code under that of the whole, and all else alike."""
        if len(found.series) != 2 or found.refs:
            return False
        rows = [
            None if len(variables) != 1 else self.codes.statvar_by_dcid(variables[0])
            for variables in map(self.variables, found.series)
        ]
        part, whole = rows
        if part is None or whole is None:
            return False
        mine, theirs = part.constraint_properties, whole.constraint_properties
        differing = {prop for prop in {*mine, *theirs} if mine.get(prop) != theirs.get(prop)}
        return len(differing) == 1 and all(
            prop in mine and prop in theirs and mine[prop] in self.codes.descendants(theirs[prop])
            for prop in differing
        )

    def _own(self, series: str) -> str:
        variables = self.variables(series)
        name = self.names.get(variables[0]) if len(variables) == 1 else None
        return f'"{name}"' if name else ""

    def _shared_sides(self, step: str) -> Labels:
        found = _step(self.definition, step)
        if "of" not in found:
            found = next(each for each in reversed(self.definition["steps"]) if "of" in each)
        return self.sides.pair(found["as"], found["input"])

    def _read_by(self, name: str) -> set[str]:
        """The inputs that the step or input `name` reads, directly or through other steps."""
        if name in self.definition["inputs"]:
            return {name}
        step = _step(self.definition, name)
        return set().union(*(self._read_by(step[side]) for side in ("input", "of") if side in step))


def refused(
    faults: Sequence[Fault], *, evaluation: Evaluation, words: SeriesWords
) -> SharedAmountsRefused:
    """The refusal of the first of the certain `faults`, whose `params` have the `others`, so that
    one edit settles them all."""
    first, *others = [_told(fault, evaluation=evaluation, words=words) for fault in faults]
    params = {**first.pop("params"), **({"others": others} if others else {})}
    return SharedAmountsRefused(
        {
            "status": 422,
            "code": "derive_step_invalid",
            "action": "fix",
            **first,
            "params": params,
        }
    )


def _told(fault: Fault, *, evaluation: Evaluation, words: SeriesWords) -> dict[str, Any]:
    """The members of a problem that say what `fault` is, and in which step: the last where the
    engine does not know it."""
    steps = words.definition["steps"]
    known = fault.node is not None
    name = (
        step_names(words.definition, evaluation.tree)[fault.node]
        if fault.node is not None
        else steps[-1]["as"]
    )
    refusal, series, period = _refusal(fault, step=name, words=words)
    inputs = sorted({each for ref in series for each in words.inputs(ref, step=name)})
    where = f" The fault is in the step {name}" if known else ""
    if where and inputs:
        where += f", which reads {listed(inputs)}"
    return {
        "cause": refusal.cause.value,
        "detail": f"{refusal.detail}{where}{'.' if where else ''}",
        "pointer": f"/derive/steps/{[step['as'] for step in steps].index(name)}",
        "params": {
            "step": name,
            "inputs": inputs,
            "members": [words.node(ref, step=name) for ref in dict.fromkeys(series)],
            **({"period": period} if period else {}),
        },
    }


def _refusal(
    fault: Fault, *, step: str, words: SeriesWords
) -> tuple[SharedAmountsRefusal, tuple[str, ...], str]:
    """The refusal of `fault`, the series it is of and their period."""
    match fault:
        case CountedTwice(series=(one, other), relation=relation) if relation is not None:
            inputs = words.inputs(one, step=step), words.inputs(other, step=step)
            refusal = series_counted_twice(
                words.pair(one, other, step=step),
                relation,
                in_one_input=len(inputs[0]) == 1 and inputs[0] == inputs[1],
            )
            return refusal, (one, other), fault.period
        case AddedOverYears(series=one, part=part):
            if part:
                label, inside = words.pair(one, part, step=step)
            else:
                label, inside = words.label(one, step=step), ""
            refusal = stock_added_over_years(label or "a series", part=inside)
            return refusal, (one, part) if part else (one,), ""
        case PartOfNoWhole():
            part, whole = words.share_labels(fault, step=step)
            refusal = share_part_outside(
                part,
                whole,
                whole_inside_part=fault.fault is ShareFault.REVERSED,
                coded_under_whole=words.coded_under_whole(fault),
            )
            return refusal, fault.series, fault.period
    raise ValueError(f"{fault} is no certain fault")


def _step(definition: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    return next(step for step in definition["steps"] if step["as"] == name)
