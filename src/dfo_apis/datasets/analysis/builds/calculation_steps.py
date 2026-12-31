"""The steps of a calculation and of every calculation under it, from their stored definitions.

`Calculation` puts them in one list, down to the base datasets, each once. A `CalculationStep` has
the `Step` that the names are made of (`variable_names`) and the members that its definition states.
From these, `described` makes the step of a description, with the parameters that a sentence reads,
by the names the engine records them under.

The two steps differ where a definition states what no name rests on. The `limit` of a rank and the
years of a total are in the sentence of the step alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN
from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1
from pydantic import MISSING

from dfo_analysis_engine.definition.lines import (
    PARTY_WORDS,
    by_items,
    by_words,
    engine_column,
    is_level,
    pairs_of,
)
from dfo_analysis_engine.definition.periods import PERIOD, bound_offset, years_operation
from dfo_apis.datasets.analysis.builds.calculation_details import bound_words
from dfo_apis.stores.database.v2_versions import Naming
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.runtime import bound_codes
from dfo_data_tools.description.records.steps import Step, VersionRef
from dfo_data_tools.description.text.steps_text import Lead, lead_of


@dataclass(frozen=True)
class Written:
    """A variable that a step writes: the step in `Calculation.steps` that names it, and its
    id in the rows, `None` where the version records none."""

    step: str
    ref: str | None


@dataclass(frozen=True)
class Output:
    """What a step or a version gives: the step it is named by, the variables that a step wrote
    and its rows can be under, the datasets whose own variables its rows can be under, each with
    what the steps over it make of its values (`lead_of`), the base datasets
    under it, and the one member that each column has in all of them, where a filter leaves one.
    `split` are the code columns, each with the level its codes are rolled up to, or `None` where
    each code is apart. `years` are the first and last year that its rows can have, `None` where
    they are not known or a step made one value of several."""

    step: str
    variables: tuple[Written, ...] = ()
    own: tuple[tuple[str, tuple[Lead, ...]], ...] = ()
    bases: frozenset[str] = frozenset()
    members: Mapping[str, str] = field(default_factory=dict)
    split: Mapping[str, int | None] = field(default_factory=dict)
    years: tuple[int, int] | None = None


@dataclass(frozen=True)
class CalculationStep:
    """A step of a definition, or the read of a base dataset: `step` as the names are made of it,
    and the members `stated` beside its inputs. For an `aggregate` that makes one value of several
    years, `years` are those it reads, where they are known."""

    step: Step
    stated: Mapping[str, Any] = MappingProxyType({})
    years: tuple[int, int] | None = None

    def described(self, *, in_words: bool = False) -> Step | None:
        """The step with the parameters its sentence reads, by the names the engine records them
        under. A step can state a year that only a build knows: with `in_words` it has that as
        a sentence says it, "the latest year". Without, a `growth` with such a year gives no step."""
        step, stated = self.step, self.stated
        if step.op == "filter":
            where = stated["where"]
            if in_words and bound_offset(where.get("value")) is not None:
                where = {**where, "value": bound_words(where["value"])}
                return step.model_copy(update={"params": {"predicates": [_predicate(where)]}})
            return step
        params: dict[str, Any] = {}
        if step.op == "growth":
            period = stated.get("period", {})
            start, end = period.get("from"), period.get("to")
            if any(each is None or bound_offset(each) is not None for each in (start, end)):
                if not in_words:
                    return None
                start = _MOST_HAVE if start is None else bound_words(start)
                end = bound_words("latest" if end is None else end)
            change = "absolute" if stated.get("operation") == "difference" else "relative"
            params = {"change": change, "start": str(start), "end": str(end)}
        elif step.op == "rank":
            params["order"] = "ascending" if stated.get("order") == "asc" else "descending"
            if stated.get("output") == "position":
                params["per_period"] = True
            if isinstance(stated.get("limit"), int):
                params["limit"] = stated["limit"]
            if "partition_by" in stated:
                params["partition_by"] = stated["partition_by"]
        elif step.op == "aggregate":
            apart = [] if years_operation({"op": step.op, **stated}) else [TIME_PERIOD_COLUMN]
            params = {"aggregation": stated["operation"], "group_by": [*by_words(stated), *apart]}
            if "leave_out" in stated:
                params["leave_out"] = left_out(stated)
            if self.years is not None:
                start, end = self.years
                params |= {"start": str(start), "end": str(end)}
        elif "by" in stated:
            params["by"] = [*pairs_of(stated["by"])]
            if "match" in stated:
                params["match"] = stated["match"]
        updated: dict[str, Any] = {"params": params or MISSING}
        if step.op == "compare" and step.inputs is not MISSING:
            # Each side of a comparison is stated, also where no filter narrows it to a party.
            held = {} if step.sides is MISSING else step.sides
            updated["sides"] = {role: held.get(role, {}) for role in step.inputs}
        return step.model_copy(update=updated)


@dataclass
class Calculation:
    """The steps of a version and of every calculation under it, in one list. `versions` and
    `definitions` are the rows of them all (`variable_names.ReadLineage`). Without `led`, no name
    says that its values are ranks, and none says its prices. None says that the values are changes
    unless a later step of two sides reads them."""

    versions: Mapping[str, Naming]
    definitions: Mapping[str, Mapping[str, Any]]
    led: bool = True
    steps: list[CalculationStep] = field(default_factory=list)
    written: list[Written] = field(default_factory=list)
    outputs: dict[str, Output] = field(default_factory=dict)
    made: dict[str, dict[str, str]] = field(default_factory=dict)
    """The step in `steps` that each step of a version's definition is, by version."""

    @property
    def named(self) -> list[Step]:
        """The steps as the names are made of them."""
        return [each.step for each in self.steps]

    def output(self, version_id: str) -> Output:
        if version_id not in self.outputs:
            self.outputs[version_id] = self._output(self.versions[version_id])
        return self.outputs[version_id]

    def _output(self, version: Naming) -> Output:
        own: tuple[tuple[str, tuple[Lead, ...]], ...] = ((version.dataset_id, ()),)
        if not version.inputs:
            ref = VersionRef(id=version.dataset_id, content_version=version.version_id)
            return Output(
                self._add({}, op="retrieve", input=ref),
                own=own,
                bases=frozenset({version.dataset_id}),
                split=_sets_of_codes(self.definitions[version.dataset_id]),
                years=version.years,
            )
        ids = {step: ref for ref, step in version.written_by.items()}
        outputs = {name: self.output(read) for name, read in version.inputs.items()}
        steps = self.definitions[version.dataset_id]["steps"]
        for step in steps:
            outputs[step["as"]] = self._step(step, outputs, ref=ids.get(step["as"]))
        self.made[version.version_id] = {step["as"]: outputs[step["as"]].step for step in steps}
        last = outputs[steps[-1]["as"]]
        return replace(last, own=(*last.own, *own))

    def _step(
        self, step: Mapping[str, Any], outputs: Mapping[str, Output], *, ref: str | None
    ) -> Output:
        read = outputs[step["input"]]
        stated = {key: each for key, each in step.items() if key not in _NOT_STATED}
        if "of" not in step:
            years = read.years if step["op"] == "aggregate" and years_operation(step) else None
            made = self._add(stated, op=step["op"], input=read.step, years=years)
            output = replace(
                read,
                step=made,
                members=_members(step, read),
                split=_split(step, read),
                years=_years(step, read.years),
            )
            lead = lead_of(self.steps[-1].step)
            if lead is None or not (self.led or step.get("leave_out")):
                return output
            return replace(
                output,
                variables=tuple(
                    replace(each, step=self._add(stated, op=step["op"], input=each.step))
                    for each in read.variables
                ),
                own=tuple((dataset, (*leads, lead)) for dataset, leads in read.own),
            )
        other = outputs[step["of"]]
        bases = read.bases | other.bases
        # The rows of a share have the codes of its input. A code can be a total on one side of
        # another step and a part on the other.
        split = {
            column: level
            for column, level in read.split.items()
            if step["op"] == "share" or other.split.get(column, -1) == level
        }
        years = _both(read.years, other.years)
        if step["op"] == "join":
            made = self._add(stated, op="join", inputs={"left": read.step, "right": other.step})
            return Output(
                made,
                tuple(dict.fromkeys((*read.variables, *other.variables))),
                tuple(dict.fromkeys((*read.own, *other.own))),
                bases,
                split=split,
                years=years,
            )
        if step["op"] == "share":
            made = self._add(
                stated,
                op=step["operation"],
                inputs={"numerator": read.step, "denominator": other.step},
            )
        else:
            # The stored form of a difference subtracts its left side from its right one.
            subtracts = step["operation"] == "difference"
            left, right = (other, read) if subtracts else (read, other)
            # Two datasets can have one title and differ in more than the parties.
            sides = {
                side: dict(output.members)
                for side, output in (("left", left), ("right", right))
                if output.members and left.bases == right.bases
            }
            made = self._add(
                stated,
                op="compare" if subtracts else "sum",
                inputs={"left": left.step, "right": right.step},
                sides=sides or MISSING,
            )
        variable = Written(made, ref)
        self.written.append(variable)
        return Output(made, (variable,), bases=bases, split=split, years=years)

    def _add(
        self,
        stated: Mapping[str, Any],
        *,
        op: str,
        years: tuple[int, int] | None = None,
        **members: Any,
    ) -> str:
        params: dict[str, Any] = {"stated": dict(stated)} if stated else {}
        if op == "filter":
            params = {"predicates": [_predicate(stated["where"])]}
        elif "leave_out" in stated:
            params["leave_out"] = left_out(stated)
        elif self.led and stated.get("output") == "position":
            params["per_period"] = True
        step = Step(id=f"s{len(self.steps)}", op=op, params=params or MISSING, **members)
        self.steps.append(CalculationStep(step, stated, years))
        return step.id


_MOST_HAVE = "the first year that at least half of its lines have"
"""The start of a `growth` that states none (`growth_starts`)."""

_NOT_STATED = ("as", "op", "input", "of")
"""The members of a step that say what it is and what it reads."""


def left_out(step: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The members that an `aggregate` leaves out, by the columns the engine records them under. A
    slot is named as itself, by which its words are found."""
    return [
        {"column": engine_column(entry["column"]), "values": list(entry["values"])}
        for entry in step["leave_out"]
    ]


_COMPARISONS = {">": "gt", ">=": "ge", "<": "lt", "<=": "le", "=": "eq", "!=": "ne"}


def _predicate(where: Mapping[str, Any]) -> dict[str, Any]:
    """The one predicate of a filter that keeps `where`, in the stored form."""
    if "in" in where:
        return {"column": where["column"], "kind": "category_match", "values": list(where["in"])}
    if "comparison" in where:
        operator = _COMPARISONS[where["comparison"]]
        return {"column": where["column"], "op": operator, "operand": where["value"]}
    return dict(where)


def _members(step: Mapping[str, Any], read: Output) -> Mapping[str, str]:
    if step["op"] == "aggregate":
        kept = by_words(step)
        return {column: ref for column, ref in read.members.items() if column in kept}
    if step["op"] == "filter":
        where = step["where"]
        if where["column"] in PARTY_WORDS and len(where.get("in", ())) == 1:
            return {**read.members, where["column"]: where["in"][0]}
    return read.members


def _both(one: tuple[int, int] | None, other: tuple[int, int] | None) -> tuple[int, int] | None:
    """The years in both of two spans, `None` where one is not known or they share none."""
    if one is None or other is None:
        return None
    first, last = max(one[0], other[0]), min(one[1], other[1])
    return (first, last) if first <= last else None


def _years(step: Mapping[str, Any], read: tuple[int, int] | None) -> tuple[int, int] | None:
    """The years that the rows of `step`, which reads rows of the years `read`, can have
    (`Output.years`)."""
    if step["op"] == "growth" or years_operation(step) is not None or read is None:
        return None
    if step["op"] == "rank":
        period = step.get("period", "latest")
        start, end = (
            (period.get("from"), period.get("to"))
            if isinstance(period, Mapping)
            else (period, period)
        )
        if period == "all":
            return read
        known = isinstance(start, int) and isinstance(end, int)
        return _both(read, (start, end)) if known else None
    if step["op"] != "filter" or step["where"]["column"] != PERIOD:
        return read
    first, last = read
    match step["where"]:
        case {"comparison": "=", "value": int(year)}:
            return _both(read, (year, year))
        case {"comparison": ">=", "value": int(year)}:
            return _both(read, (year, last))
        case {"comparison": ">", "value": int(year)}:
            return _both(read, (year + 1, last))
        case {"comparison": "<=", "value": int(year)}:
            return _both(read, (first, year))
        case {"comparison": "<", "value": int(year)}:
            return _both(read, (first, year - 1))
    return None


def _sets_of_codes(definition: Mapping[str, Any]) -> dict[str, int | None]:
    """The code columns that the base `definition` binds to several codes, each code apart."""
    if definition.get("identity_version") == SPEC1:
        definition = public_definition(dict(definition))
    return {slot: None for slot, codes in bound_codes(definition).items() if len(codes) > 1}


def _split(step: Mapping[str, Any], read: Output) -> Mapping[str, int | None]:
    if step["op"] != "aggregate":
        return read.split
    levels = {item["role"]: item["level"] for item in by_items(step) if is_level(item)}
    return {word: levels.get(word, read.split.get(word)) for word in by_words(step)}


def steps_under(
    last: str, steps: Sequence[CalculationStep], *, in_words: bool = False
) -> list[Step] | None:
    """The step `last` of `steps` and those it reads, directly or through others, in their order,
    each as its sentence reads it (`CalculationStep.described`). `None` where the sentence of a
    `growth` would lack its periods, which are never lacking `in_words`."""
    by_id = {each.step.id: each.step for each in steps}
    under: set[str] = set()
    unread = [last]
    while unread:
        step = by_id[unread.pop()]
        if step.id not in under:
            under.add(step.id)
            given = [step.input] if step.inputs is MISSING else list(step.inputs.values())
            unread += [each for each in given if isinstance(each, str)]
    described: list[Step] = []
    for each in steps:
        if each.step.id not in under:
            continue
        if (made := each.described(in_words=in_words)) is None:
            return None
        described.append(made)
    return described


__all__ = ["Calculation", "CalculationStep", "Output", "Written", "steps_under"]
