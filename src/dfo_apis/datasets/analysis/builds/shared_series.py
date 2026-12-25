"""What a derived build says of a step that counts the same amounts twice, or may.

The engine finds three faults (`Evaluation.counted_twice`, `added_over_years` and
`part_of_no_whole`): two series that share amounts, the years of an amount at one date added up, and
a share of a total that has nothing of its part. A certain one is refused before a file is written
(`refused`), with the words of `dfo_apis.datasets.wire.shared_amounts` and the step to change. One
that is not certain is a caution of the version (`cautions`), and so is a certain one where a rebuild
gives a version that is stored already.

Each of the three checks ends in a `Checked`: a finding, or a `Cut` where it could not be made to its
end. `cautions` has one sentence at most for each, and `open_again` says whether a later build may
settle one.

`unlisted_series` reads what the check needs of the statistical variables the code index does not
list. It fails open to a caution: what it cannot read is not known, which refuses nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Any, Literal, cast

from dfo_analysis_engine.kernel.memberships import (
    AddedOverYears,
    AtOneDate,
    Checked,
    CountedTwice,
    Cut,
    PartOfNoWhole,
    SeriesRelation,
    ShareFault,
)
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.reader_words import Sides, listed
from dfo_apis.datasets.analysis.builds.tree import step_names
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.wire.shared_amounts import (
    AMOUNTS_OVERLAP,
    AMOUNTS_OVERLAP_SEVERITY,
    Labels,
    SharedAmountsRefusal,
    added_over_years_message,
    amount_added_twice,
    amount_of,
    named_amounts,
    passed_on_message,
    series_counted_twice,
    series_overlap_message,
    series_unchecked_message,
    share_part_outside,
    share_unchecked_message,
    share_unsettled_message,
    stock_added_over_years,
    years_unchecked_message,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.series_relations import SeriesDefinition
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.materialise.reads.enrichment import INDIVIDUAL_PROBE_BUDGET
from dfo_data_tools.materialise.reads.graph import GraphReader

logger = logging.getLogger(__name__)

UNLISTED_READ_S = 3.0
"""The most seconds one try waits for the definitions of the variables a build's code index lacks."""
UNLISTED_TRIES = 3
"""How often a build asks the graph for them before its version says that it could not check."""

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
) -> dict[str, SeriesDefinition] | None:
    """The definition of each of `variables`, bare dcids, that `index` does not list, as the graph
    states it. One is left out where the graph has several values of an arc of its measure, or none
    of a constraint it declares. `None` where the graph fails each of `UNLISTED_TRIES`, of
    `UNLISTED_READ_S` at most, or has none left by `deadline`, so that a later build may know
    more."""
    refs = sorted(ref for ref in variables if index.statvar_by_dcid(ref) is None)
    if not refs:
        return {}
    for tried in range(1, UNLISTED_TRIES + 1):
        ends_at = monotonic() + UNLISTED_READ_S
        ends_at = ends_at if deadline is None else min(ends_at, deadline)
        try:
            return _definitions(refs, graph=graph, ends_at=ends_at)
        except Exception:
            logger.warning(
                "The definitions of %d statistical variables could not be read, try %d of %d",
                len(refs),
                tried,
                UNLISTED_TRIES,
                exc_info=True,
            )
            if deadline is not None and monotonic() >= deadline:
                break
    return None


def _definitions(
    refs: Sequence[str], *, graph: GraphReader, ends_at: float
) -> dict[str, SeriesDefinition]:
    """The definitions `unlisted_series` gives of `refs`, read by `ends_at`."""

    def read(dcids: Sequence[str], properties: Sequence[str]) -> Mapping[str, Any]:
        return graph.node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=INDIVIDUAL_PROBE_BUDGET,
            deadline=ends_at,
        )

    found = {
        ref: arcs
        for ref, arcs in read(refs, (_TYPE_OF, *_MEASURE_ARCS.values(), _CONSTRAINTS)).items()
        if arcs and _STATISTICAL_VARIABLE in arcs.get(_TYPE_OF, ())
    }
    stated = sorted({prop for arcs in found.values() for prop in arcs.get(_CONSTRAINTS, ())})
    bound = read(sorted(found), stated) if stated else {}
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


@dataclass(frozen=True, slots=True)
class Asked:
    """What a calculation does that a check is about, of its own steps or those of a calculation it
    reads: `years` where it may add values of several years, `share` where it takes a share."""

    years: bool
    share: bool


def _checks(evaluation: Evaluation, asked: Asked) -> list[tuple[Checked[Any], Callable[[], str]]]:
    """The checks of `evaluation` that say something of what the calculation does, each with the
    sentence of one that could not be made."""
    return [
        (evaluation.counted_twice, series_unchecked_message),
        *([(evaluation.added_over_years, years_unchecked_message)] if asked.years else []),
        *([(evaluation.part_of_no_whole, share_unchecked_message)] if asked.share else []),
    ]


def open_again(evaluation: Evaluation, *, asked: Asked, all_defined: bool) -> bool:
    """Whether a later build may settle what a check of `evaluation` left open: it ended for a cause
    that another run may not meet, or it is not sure and the read of the definitions it lacked
    failed, for which `all_defined` is false."""
    checks = [checked for checked, _ in _checks(evaluation, asked)]
    return any(each.cut is Cut.AGAIN for each in checks) or (
        not all_defined
        and any(
            each.cut is not None or (each.found is not None and not each.certain) for each in checks
        )
    )


def of_places(evaluation: Evaluation) -> CountedTwice | None:
    """The two places or parties that a value of `evaluation` counts twice, which are no fault of a
    series."""
    found = evaluation.counted_twice.found
    return found if found is not None and found not in series_faults(evaluation) else None


def series_faults(evaluation: Evaluation) -> list[Fault]:
    """What `evaluation` found of its series, the certain ones first, and of each kind series, then
    years, then a share. Two places or parties that overlap are no fault of a series."""
    twice = evaluation.counted_twice.found
    if twice is not None and twice.refs and not (twice.certain or twice.donors):
        twice = None
    found = (twice, evaluation.added_over_years.found, evaluation.part_of_no_whole.found)
    faults: list[Fault] = [each for each in found if each is not None]
    return sorted(faults, key=lambda each: not each.certain)


def certain_faults(evaluation: Evaluation) -> list[Fault]:
    """The faults of `evaluation` that refuse it, in the order of `series_faults`."""
    return [each for each in series_faults(evaluation) if each.certain]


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
        """The part and the whole, each with its place or party where those tell the two apart, as
        none that the whole lacks does. The two are the sides of the share where no name does."""
        labels = self.pair(*found.series, step=step)
        if not all(labels) or (found.lacking and labels[0] == labels[1]):
            labels = self._shared_sides(step)
        if found.lacking:
            return labels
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
    """The refusal of the first of the certain `faults`, whose `params` have the `others`: the run
    finds the first of each kind."""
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


def of_an_input(detail: str, measure: str | None) -> str:
    """The `detail` of the fault of a calculation of `measure`, or of none with a name, for one that
    reads it, directly or through others, and what to do there."""
    named = f' of "{measure}"' if measure else ""
    return (
        f"An input of this calculation is, or reads, a calculation{named} that has a fault. {detail} "
        "Read another dataset at this input, or derive that calculation again without the fault."
    )


def in_a_wrong_unit(detail: str, measure: str | None) -> str:
    """The `detail` of a dataset of `measure` that is not in the unit it asks for, for a
    calculation that reads it, directly or through others, and what to do there."""
    named = f' of "{measure}"' if measure else ""
    return (
        f"An input of this calculation is, or reads, a dataset{named} that is not in the unit "
        "it asks for. "
        f"{detail} Read that dataset with no unit, or another dataset at this input."
    )


def faulty_input(
    caution: Mapping[str, Any],
    *,
    dataset_id: str,
    input_name: str,
    measure: str | None,
    calculated: bool = True,
) -> SharedAmountsRefused:
    """The refusal to read, as the input `input_name`, a version that rests on one of `dataset_id`
    with the certain `caution`. A dataset that is not `calculated` has its figures in a wrong unit."""
    says = of_an_input if calculated else in_a_wrong_unit
    params = {
        key: each
        for key, each in caution["params"].items()
        if key not in ("inputs", "cause", "check")
    }
    return SharedAmountsRefused(
        {
            "status": 422,
            "code": "derive_step_invalid",
            "action": "fix",
            "cause": caution["params"]["cause"],
            "detail": says(str(caution["detail"]), measure),
            "pointer": f"/derive/inputs/{input_name}",
            "params": {"dataset": dataset_id, **params},
        }
    )


def cautions(
    evaluation: Evaluation, *, words: SeriesWords, asked: Asked
) -> list[dict[str, object]]:
    """The `AMOUNTS_OVERLAP` warning of each fault of a series in `evaluation`, then one without
    `params` for each check that could not be made and says something of what the calculation does
    (`asked`). Where one series is combined, its amounts can overlap by their place or party alone,
    which another warning says."""
    warnings: list[dict[str, object]] = []
    for fault in series_faults(evaluation):
        step = _step_of(fault, evaluation=evaluation, words=words)
        detail, amounts = _caution(fault, step=step, words=words)
        warnings.append(
            {
                "code": AMOUNTS_OVERLAP,
                "severity": AMOUNTS_OVERLAP_SEVERITY,
                "detail": detail,
                "params": {
                    **_params(fault, amounts, step=step, words=words),
                    "check": _check_of(fault),
                    **(
                        {"cause": str(_refusal(fault, step=step, words=words).cause)}
                        if fault.certain
                        else {}
                    ),
                },
            }
        )
    checks = _checks(evaluation, asked)
    if not several_series(words.held):
        checks = checks[1:]
    warnings += [
        {"code": AMOUNTS_OVERLAP, "severity": AMOUNTS_OVERLAP_SEVERITY, "detail": message()}
        for checked, message in checks
        if checked.found is None and checked.cut is not None
    ]
    return warnings


def _check_of(fault: Fault) -> Literal["series", "years", "share"]:
    """Which of the three checks found `fault`."""
    match fault:
        case CountedTwice():
            return "series"
        case AddedOverYears():
            return "years"
    return "share"


def not_checked_again(names: Sequence[str], *, sides: Sides) -> dict[str, object]:
    """The `AMOUNTS_OVERLAP` warning of the inputs `names`, whose amounts were checked under earlier
    rules and wait to be checked again (`InputVersion.unchecked`)."""
    data, one = sides.all_of(names)
    return {
        "code": AMOUNTS_OVERLAP,
        "severity": AMOUNTS_OVERLAP_SEVERITY,
        "detail": f"It could not be checked whether {data} {'counts' if one else 'count'} the same "
        "amounts twice, so the figure may count some amounts twice.",
        "inputs": sorted(names),
    }


def several_series(held: Mapping[str, Collection[str]]) -> bool:
    """Whether the inputs that have the variables `held` have two or more between them."""
    return len(frozenset().union(*held.values())) > 1


_NOT_NAMED = {"financingProvider": "one donor", "financingRecipient": "one recipient"}
"""What a sentence calls a donor or a recipient with no name. A place is one place."""


def _caution(fault: Fault, *, step: str, words: SeriesWords) -> tuple[str, tuple[str, ...]]:
    """The sentence of `fault` in a version that has it, and the amounts the sentence names."""
    match fault:
        case CountedTwice(periods=periods) if periods:
            refusal = _refusal(fault, step=step, words=words)
            return refusal.detail, refusal.amounts
        case CountedTwice(series=(one, other), donors=(giver, passer)):
            labels = words.pair(one, other, step=step)
            donors = words.names.get(giver, "one donor"), words.names.get(passer, "another donor")
            amounts = tuple(
                dict.fromkeys(
                    amount_of(label or "an amount", donor, role="financingProvider")
                    for label, donor in zip(labels, donors, strict=True)
                )
            )
            detail = passed_on_message(
                amounts, donors, period=fault.period, taken_away=fault.taken_away
            )
            return detail, amounts if all(labels) else ()
        case CountedTwice(series=(one, other)):
            labels = words.pair(one, other, step=step)
            detail = series_overlap_message(
                labels,
                fault.relation or SeriesRelation.NOT_KNOWN,
                period=fault.period,
                taken_away=fault.taken_away,
                certain=fault.certain,
            )
            return detail, named_amounts(*labels)
        case AddedOverYears():
            label = words.label(fault.series, step=step)
            counted = {AtOneDate.MONEY: "money", AtOneDate.PEOPLE: "people"}
            detail = added_over_years_message(
                label or "a series",
                cast(Any, counted.get(fault.at_one_date, "not_known")),
                certain=fault.certain,
            )
            return detail, named_amounts(label)
        case PartOfNoWhole() if fault.certain:
            refusal = _refusal(fault, step=step, words=words)
            return refusal.detail, refusal.amounts
        case PartOfNoWhole():
            part, whole = words.share_labels(fault, step=step)
            lacking = ""
            if fault.lacking:
                lacking = words.names.get(fault.refs[0]) if fault.refs else None
                lacking = lacking or _NOT_NAMED.get(fault.dimension, "one place")
            detail = share_unsettled_message(
                part,
                whole,
                partly=fault.fault is ShareFault.PARTLY,
                lacking=lacking,
                role=fault.dimension,
                period=fault.period,
            )
            return detail, (part, whole)
    raise ValueError(f"{fault} has no series")


def _step_of(fault: Fault, *, evaluation: Evaluation, words: SeriesWords) -> str:
    """The step at `fault`, the last where the engine does not know it."""
    if fault.node is None:
        return words.definition["steps"][-1]["as"]
    return step_names(words.definition, evaluation.tree)[fault.node]


def _params(
    fault: Fault, amounts: Sequence[str], *, step: str, words: SeriesWords
) -> dict[str, Any]:
    """The series of `fault`, the inputs that have them, the `amounts` its sentence names where it
    names any, and the period where it has one. A share has the series of its part and of its whole,
    which can be one series twice."""
    series: tuple[str, ...]
    match fault:
        case AddedOverYears():
            series = tuple(each for each in (fault.series, fault.part) if each)
        case PartOfNoWhole():
            series = fault.series
        case CountedTwice():
            series = tuple(dict.fromkeys(fault.series))
    period = "" if isinstance(fault, AddedOverYears) else fault.period
    return {
        "inputs": sorted({each for ref in series for each in words.inputs(ref, step=step)}),
        "members": [words.node(ref, step=step) for ref in series],
        **({"amounts": [*amounts]} if amounts else {}),
        **({"period": period} if period else {}),
        **(
            {}
            if isinstance(fault, PartOfNoWhole) or not fault.periods
            else {"periods": [*fault.periods]}
        ),
    }


def _told(fault: Fault, *, evaluation: Evaluation, words: SeriesWords) -> dict[str, Any]:
    """The members of a problem that say what `fault` is, and in which step."""
    name = _step_of(fault, evaluation=evaluation, words=words)
    refusal = _refusal(fault, step=name, words=words)
    params = {"step": name, **_params(fault, refusal.amounts, step=name, words=words)}
    where = "" if fault.node is None else f" The fault is in the step {name}"
    if where and params["inputs"]:
        where += f", which reads {listed(params['inputs'])}"
    steps = [step["as"] for step in words.definition["steps"]]
    return {
        "cause": refusal.cause.value,
        "detail": f"{refusal.detail}{where}{'.' if where else ''}",
        "pointer": f"/derive/steps/{steps.index(name)}",
        "params": params,
    }


def _refusal(fault: Fault, *, step: str, words: SeriesWords) -> SharedAmountsRefusal:
    """The refusal of the certain `fault`."""
    match fault:
        case CountedTwice(series=(one, _), periods=periods) if periods:
            name = words.names.get(fault.refs[0], "") if fault.refs else ""
            role = fault.dimension if name else ""
            return amount_added_twice(
                words.label(one, step=step),
                periods,
                in_every_period=fault.in_every_period,
                name=name,
                role=role,
            )
        case CountedTwice(series=(one, other), relation=relation) if relation is not None:
            inputs = words.inputs(one, step=step), words.inputs(other, step=step)
            return series_counted_twice(
                words.pair(one, other, step=step),
                relation,
                in_one_input=len(inputs[0]) == 1 and inputs[0] == inputs[1],
            )
        case AddedOverYears(series=one, part=part):
            if part:
                label, inside = words.pair(one, part, step=step)
            else:
                label, inside = words.label(one, step=step), ""
            return stock_added_over_years(label, part=inside)
        case PartOfNoWhole():
            part, whole = words.share_labels(fault, step=step)
            return share_part_outside(
                part,
                whole,
                whole_inside_part=fault.fault is ShareFault.REVERSED,
                coded_under_whole=words.coded_under_whole(fault),
            )
    raise ValueError(f"{fault} is no certain fault")


def _step(definition: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    return next(step for step in definition["steps"] if step["as"] == name)
