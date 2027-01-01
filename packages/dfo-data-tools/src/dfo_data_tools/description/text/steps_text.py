"""The sentence each step record reads as, and the name of a computed version.

Every noun comes from data: the vocabulary's label, then the one stored with the step or kept at
mint. Counts come only from `kept`, `left_out` and coverage members. A reference no label names is
served without one and named in `gaps`, as is an unknown operation or reason; neither raises. All
functions are pure.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

from dfo_frame_grammar import STAT_VAR_COLUMN, FrameError, parse_time_period
from pydantic import MISSING

from dfo_data_tools.description.records.facts import ComposedVariable, DescriptionRecord
from dfo_data_tools.description.records.steps import (
    ComposedUnit,
    LeftOut,
    SimpleUnit,
    Step,
    StepInput,
    StepRef,
    Unit,
    VariableSide,
    VersionRef,
)
from dfo_data_tools.description.records.stored import (
    LONG_TEXT_MAX_LENGTH,
    TEXT_MAX_LENGTH,
    clipped,
)
from dfo_data_tools.description.text.names import Name, Omission
from dfo_data_tools.description.words.number_words import exact_number
from dfo_data_tools.description.words.vocabulary import UNIT_PLURALS, Vocabulary, named_source
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS
from dfo_data_tools.platform.vocabulary.roles import (
    COUNTRY_NOUN,
    MEMBER_NOUN,
    FlowFamily,
    RoleNoun,
    attribute_members,
    attribute_noun,
    described_party,
    party_noun,
    residual_members_text,
    role_key_axis,
    unnamed_text,
)

type _Json = dict[str, Any]
type Join = Callable[[Name, str, Name], Name]
"""Joins two sides of a name: `(first, joiner, second)`."""

type PartyNouns = Mapping[str, Mapping[str, RoleNoun | None]]
"""By dataset content version, the noun of each role that several parties fill."""

type PartyCounts = Mapping[str, Mapping[str, tuple[int, RoleNoun]]]


def _spaced(first: Name, joiner: str, second: Name) -> Name:
    return first.joined(joiner, second)


@dataclass(frozen=True, slots=True)
class DescribedSteps:
    """Steps as a description serves them, `served` `None` when the record has none, and `gaps`."""

    served: list[dict[str, object]] | None
    gaps: list[str]


def describe_steps(
    steps: Sequence[Step] | None,
    vocabulary: Vocabulary,
    *,
    grain: str | None = None,
    family: FlowFamily | None = None,
    evidence: Mapping[str, str] | None = None,
    parties: PartyNouns | None = None,
    units: Mapping[str, Mapping[str, Any]] = MappingProxyType({}),
    zero_years: Collection[str] = (),
    counts: PartyCounts = MappingProxyType({}),
    families: Mapping[str, FlowFamily] | None = None,
) -> DescribedSteps:
    """Word each step and join its labels.

    `evidence` are mint-time labels, used where nothing else names a reference and marked `at_mint`.
    Giving `parties`, even empty, selects the `/v2` sentences. `units` are served units by step id
    and `zero_years` the steps that count a missing year as zero.
    """
    if steps is None:
        return DescribedSteps(served=None, gaps=["steps"])
    gaps: list[str] = []
    served: list[_Json] = []
    for words in _walk(
        steps,
        vocabulary,
        grain=grain,
        family=family,
        gaps=gaps,
        evidence=evidence or {},
        parties=parties,
        zero_years=zero_years,
        counts=counts,
        families=families,
    ):
        step = words.step
        record = step.model_dump(mode="json")
        _join_labels(step, record, words, unit=units.get(step.id))
        operation = _OPERATIONS.get(step.op)
        if operation is None:
            gaps.append(f"steps.{step.id}.op")
            text = f"Applied {step.op}, an operation this release does not describe."
        else:
            text = " ".join([operation.template(words), *_notes_before(words)])
        record["text"] = clipped(text, limit=LONG_TEXT_MAX_LENGTH)
        served.append(record)
    return DescribedSteps(served=served, gaps=gaps)


def name_computed(
    steps: Sequence[Step],
    vocabulary: Vocabulary,
    *,
    families: Mapping[str, FlowFamily] | None = None,
) -> str | None:
    """The name of what the last step produces, `None` when a step on its path has no name."""
    name: Name | None = None
    for words in _walk(steps, vocabulary, grain=None, family=None, gaps=[], families=families):
        name = _output_name(words)
    if name is None:
        return None
    return name.within(TEXT_MAX_LENGTH, mark="…") if name.omits else str(name)


_SPEC_PREFIX: Final = "spec_"
_VALUE: Final = "value"
_NARROWING: Final = frozenset({"filter", "rank"})
"""The operations a stored chain may follow its retrieve with."""


@dataclass(frozen=True, slots=True)
class StoredChain:
    """A computed version whose values are stored values of its one input.

    `cut` is true when a step dropped rows by rank or value. A filter on a column in `filtered_on`
    that does not identify a series can drop its latest row, so it counts as a cut.
    """

    cut: bool
    filtered_on: frozenset[str] = frozenset()


def stored_chain(steps: Sequence[Step], *, inputs: Collection[str]) -> StoredChain | None:
    """Whether `steps` keep stored values of one input, `None` when they compute any other value."""
    if not steps or any(step.reporters_summed is not MISSING for step in steps):
        return None
    first, *rest = steps
    version = first.input
    if (
        first.op != "retrieve"
        or not isinstance(version, VersionRef)
        or not version.id.startswith(_SPEC_PREFIX)
        or version.id not in inputs
        or first.summed is not MISSING
        or (first.options is not MISSING and first.options.get("groupby") is not None)
    ):
        return None
    cut = False
    filtered_on: set[str] = set()
    previous = first.id
    for step in rest:
        if step.op not in _NARROWING or step.input != previous or step.inputs is not MISSING:
            return None
        cuts = _cuts(step)
        if cuts is None:
            return None
        cut = cut or cuts
        filtered_on |= _filter_columns(step)
        previous = step.id
    return StoredChain(cut=cut, filtered_on=frozenset(filtered_on))


def _filter_columns(step: Step) -> set[str]:
    if step.op != "filter":
        return set()
    predicates = _params(step).get("predicates", [])
    if not isinstance(predicates, list):
        return set()
    columns = (p.get("column") if isinstance(p, dict) else None for p in predicates)
    return {column if isinstance(column, str) else "" for column in columns} - {_VALUE}


def _cuts(step: Step) -> bool | None:
    """Whether a step that keeps stored values drops rows. `None` for any other step."""
    params = _params(step)
    match step.op:
        case "rank":
            if params.get("aggregation") is not None:
                return None
            limit = params.get("limit")
            limited = isinstance(limit, int) and not isinstance(limit, bool)
            if params.get("per_period") is not True or not limited:
                return None
            return True
        case "filter":
            predicates = params.get("predicates", [])
            if not isinstance(predicates, list):
                return None
            columns = [p.get("column") if isinstance(p, dict) else None for p in predicates]
            return _VALUE in columns
        case _:
            return False


@dataclass(frozen=True, slots=True)
class StepLeftOut:
    """What one step left out, in the words of its sentence.

    On a rank, `unranked` counts unranked members of left-out party totals, `undeclared_totals`
    those whose members are unknown, and `unchecked_totals` those counted neither way.
    """

    operation: str
    singular: str
    plural: str
    reasons: list[tuple[int, str]]
    pooled: list[tuple[int, str]] = field(default_factory=list)
    unranked: tuple[int, str] | None = None
    undeclared_totals: int = 0
    unchecked_totals: int = 0


def left_out_of(
    steps: Sequence[Step],
    step_id: str,
    vocabulary: Vocabulary,
    *,
    grain: str | None = None,
    family: FlowFamily | None = None,
    parties: PartyNouns | None = None,
) -> StepLeftOut | None:
    """What step `step_id` left out, `None` when no step has that id."""
    for words in _walk(steps, vocabulary, grain=grain, family=family, gaps=[], parties=parties):
        step = words.step
        if step.id != step_id:
            continue
        left_out = step.left_out if step.left_out is not MISSING else []
        ranked_totals = ranked_party_totals(step, left_out)
        return StepLeftOut(
            operation=operation.noun
            if (operation := _OPERATIONS.get(step.op)) is not None
            else f"step {step.id}",
            singular=words.entities(1),
            plural=words.entities(),
            reasons=[
                (gap.count, _reason_phrase(words, index, gap))
                for index, gap in enumerate(left_out)
                if gap.of == "entities"
            ],
            pooled=[
                (gap.count, _pooled_parties_text(words, index, gap))
                for index, gap in enumerate(left_out)
                if gap.of == "pooled_entities" and gap.role is not MISSING
            ],
            unranked=_unranked_text(words, ranked_totals),
            undeclared_totals=sum(
                gap.undeclared_totals
                for gap in ranked_totals
                if gap.undeclared_totals is not MISSING
            ),
            unchecked_totals=sum(
                gap.count for gap in ranked_totals if gap.unranked_members is MISSING
            ),
        )
    return None


def ranked_party_totals(step: Step, left_out: Sequence[LeftOut]) -> list[LeftOut]:
    """The left-out party totals of a rank on a role it ranks."""
    if step.op != "rank":
        return []
    ranked = step.params.get("rank_by") if isinstance(step.params, dict) else None
    if not isinstance(ranked, list):
        return []
    return [
        gap
        for gap in left_out
        if gap.reason == _PARTY_TOTAL and gap.of == "pooled_entities" and gap.role in ranked
    ]


def _unranked_text(words: _Words, ranked_totals: Sequence[LeftOut]) -> tuple[int, str] | None:
    counts: dict[str, int] = {}
    for gap in ranked_totals:
        if gap.unranked_members is MISSING or not gap.unranked_members or gap.role is MISSING:
            continue
        counts[gap.role] = counts.get(gap.role, 0) + gap.unranked_members
    if not counts:
        return None
    return sum(counts.values()), series_text(
        [counted(count, *words.pooled_parties(role)) for role, count in counts.items()]
    )


_DCID_PREFIX: Final = "dcid:"
_PARTY_TOTAL: Final = "party_total"
_PARTY_RESIDUAL: Final = "party_residual"


def bound_entities(step: Step) -> list[str]:
    """The bare dcids on a step's sides, its narrowed sides and the members it leaves out, whose
    labels the vocabulary needs.
    """
    return [
        *(dcid for side in _sides(step).values() for dcid in side.values()),
        *(dcid for binding in _bindings(step).values() for dcid in binding.values()),
        *(member for _, members in _left_out_members(step) for member in members),
    ]


def _left_out_members(step: Step) -> list[tuple[str, list[str]]]:
    return _named_by_column(_params(step), "leave_out") if step.op == "aggregate" else []


def _named_by_column(params: Mapping[str, object], param: str) -> list[tuple[str, list[str]]]:
    entries = params.get(param)
    return [
        (entry["column"], [str(value).removeprefix(_DCID_PREFIX) for value in entry["values"]])
        for entry in (entries if isinstance(entries, list) else ())
        if isinstance(entry, dict)
        and isinstance(entry.get("column"), str)
        and isinstance(entry.get("values"), list)
    ]


def _sides(step: Step) -> dict[str, dict[str, str]]:
    if step.sides is MISSING:
        return {}
    return {
        role: {column: ref.removeprefix(_DCID_PREFIX) for column, ref in side.items()}
        for role, side in step.sides.items()
    }


_ENTITY_SUFFIX: Final = "_entity"


def _bindings(step: Step) -> dict[str, dict[str, str]]:
    """Each side narrowed with a `<role>_entity` parameter. An empty binding narrows nothing."""
    bindings: dict[str, dict[str, str]] = {}
    for name, binding in _params(step).items():
        if not name.endswith(_ENTITY_SUFFIX) or not isinstance(binding, dict) or not binding:
            continue
        entities = {
            str(column): ref.removeprefix(_DCID_PREFIX)
            for column, ref in sorted(binding.items())
            if isinstance(ref, str)
        }
        if len(entities) == len(binding):
            bindings[name.removesuffix(_ENTITY_SUFFIX)] = entities
    return bindings


def _walk(
    steps: Sequence[Step],
    vocabulary: Vocabulary,
    *,
    grain: str | None,
    family: FlowFamily | None,
    gaps: list[str],
    join: Join = _spaced,
    evidence: Mapping[str, str] | None = None,
    parties: PartyNouns | None = None,
    zero_years: Collection[str] = (),
    counts: PartyCounts = MappingProxyType({}),
    families: Mapping[str, FlowFamily] | None = None,
) -> Iterator[_Words]:
    """The words of each step in order, each naming earlier steps by what they produce."""
    names: dict[str, Name] = {}
    earlier: dict[str, Step] = {}
    for step in steps:
        words = _Words(
            step=step,
            vocabulary=vocabulary,
            names=names,
            steps=earlier,
            grain=grain,
            family=family,
            gaps=gaps,
            join=join,
            evidence=evidence or {},
            parties=parties,
            zero_years=step.id in zero_years,
            counts=counts,
            families=families or {},
        )
        yield words
        earlier[step.id] = step
        if (name := _output_name(words)) is not None:
            names[step.id] = name


_KEEPS_VARIABLE: Final = frozenset(
    {"retrieve", "select", "filter", "rank", "aggregate", "sum_variables"}
)
"""Operations whose output is the variable of their input and takes its name."""


def gives_positions(step: Step) -> bool:
    """Whether `step` is a per-period `rank` with no `limit`, whose values are rank positions."""
    params = _params(step)
    return step.op == "rank" and params.get("per_period") is True and params.get("limit") is None


type Without = tuple[tuple[str, tuple[str, ...]], ...]
type Lead = str | Without
"""What a step's output name adds to its input's: words before it, or the members left out."""


def lead_of(step: Step) -> Lead | None:
    if step.op == "growth":
        return "change in"
    if gives_positions(step):
        return "rank by"
    return tuple((column, tuple(members)) for column, members in _left_out_members(step)) or None


def led_name(
    name: Name | str,
    leads: Sequence[Lead],
    vocabulary: Vocabulary,
    *,
    family: FlowFamily | None,
) -> Name:
    """`name` with the `leads` of the steps over it, and the members left out after it."""
    led = Name.of(name) if isinstance(name, str) else name
    for lead in leads:
        if isinstance(lead, str):
            led = led.in_words(mid_sentence).led_by(f"{lead} ")
            continue
        for column, members in lead:
            axis = role_key_axis(column) if family is not None else None
            noun = vocabulary.roles(family).noun(axis) if axis is not None else None
            joiner = f"{noun.preposition} {noun.plural} other than" if noun else "excluding"
            led = led.without(_omission(joiner, members, vocabulary, noun_said=noun is not None))
    return led


def _omission(
    joiner: str, members: Sequence[str], vocabulary: Vocabulary, *, noun_said: bool
) -> Omission:
    noun = None if noun_said else MEMBER_NOUN

    def words(named: int) -> str:
        return f"{joiner} {_capped_labels(members, vocabulary, cap=named, noun=noun)}"

    return Omission(words=words, count=len(members))


def row_sources(steps: Sequence[Step]) -> list[tuple[Step, tuple[Lead, ...]]]:
    """The steps whose variables the rows of the last step can be under, each with its leads. A step
    appears twice when two sides of a join read it.
    """
    by_id = {step.id: step for step in steps}

    def under(step: Step, leads: tuple[Lead, ...]) -> Iterator[tuple[Step, tuple[Lead, ...]]]:
        above = leads if (lead := lead_of(step)) is None else (lead, *leads)
        reads = _inputs(step).values() if step.op == "join" else [_held(step.input)]
        read = [by_id[each] for each in reads if isinstance(each, str) and each in by_id]
        if step.stat_var is not MISSING or not read:
            yield step, leads if step.stat_var is not MISSING else above
            return
        for each in read:
            yield from under(each, above)

    return list(under(steps[-1], ())) if steps else []


def summed_family(
    step: Step, steps: Mapping[str, Step], families: Mapping[str, FlowFamily]
) -> FlowFamily | None:
    """The flow family of the version `step` reads through one-input steps, else `None`."""
    read = step.input
    while isinstance(read, str) and read in steps:
        read = steps[read].input
    return families.get(read.id) if isinstance(read, VersionRef) else None


@dataclass(slots=True)
class _Words:
    """One step and the words around it. With `parties` the sentence is a `/v2` one."""

    step: Step
    vocabulary: Vocabulary
    names: Mapping[str, Name]
    steps: Mapping[str, Step]
    grain: str | None
    family: FlowFamily | None
    gaps: list[str]
    join: Join = _spaced
    evidence: Mapping[str, str] = field(default_factory=dict)
    parties: PartyNouns | None = None
    zero_years: bool = False
    counts: PartyCounts = field(default_factory=dict)
    families: Mapping[str, FlowFamily] = field(default_factory=dict)

    def input_name(self, role: str | None = None) -> Name | None:
        step_input = self.step.input if role is None else _inputs(self.step).get(role)
        if step_input is None or step_input is MISSING:
            return None
        if isinstance(step_input, str):
            return self.names.get(step_input)
        label = version_label(step_input, self.vocabulary)
        return Name.of(mid_sentence(label)) if label is not None else None

    def summed_family(self) -> FlowFamily | None:
        return summed_family(self.step, self.steps, self.families) or self.family

    def variable(self, role: str) -> tuple[str, bool] | None:
        """The variable the input in `role` includes, and whether its values are ranks. A sum that
        leaves members out is a different variable.
        """
        step_input = _inputs(self.step).get(role)
        ranks = False
        while isinstance(step_input, str):
            earlier = self.steps.get(step_input)
            if earlier is None or earlier.op not in _KEEPS_VARIABLE:
                break
            if _left_out_members(earlier):
                break
            if earlier.input is MISSING or earlier.input is None:
                break
            ranks = ranks or gives_positions(earlier)
            step_input = earlier.input
        if isinstance(step_input, VersionRef):
            return step_input.id, ranks
        return (step_input, ranks) if isinstance(step_input, str) else None

    def same_variable(self, role: str, other: str) -> bool:
        variable = self.variable(role)
        return variable is not None and variable == self.variable(other)

    def entities_apart(self, role: str, other: str) -> tuple[str, str] | None:
        """The entity labels that tell two inputs apart, from the one side column that differs.

        `None` also when the steps under them differ in anything else, which entities would hide.
        """
        sides = _sides(self.step)
        first, second = sides.get(role, {}), sides.get(other, {})
        differing = {
            column
            for column in first.keys() | second.keys()
            if first.get(column) != second.get(column)
        }
        if len(differing) != 1:
            return None
        (column,) = differing
        if column not in first or column not in second:
            return None
        if not self._same_but(column, {role: first[column], other: second[column]}):
            return None
        first_label = self.vocabulary.label(first[column])
        second_label = self.vocabulary.label(second[column])
        if first_label is None or second_label is None:
            return None
        return first_label, second_label

    def _same_but(self, column: str, entities: Mapping[str, str]) -> bool:
        def under(step_input: StepInput | None, entity: str) -> object:
            if isinstance(step_input, VersionRef):
                return version_label(step_input, self.vocabulary)
            step = self.steps.get(step_input) if isinstance(step_input, str) else None
            if step is None:
                return step_input
            read = step.input if step.input is not MISSING else None
            below = (
                {name: under(each, entity) for name, each in sorted(_inputs(step).items())}
                if _inputs(step)
                else under(read, entity)
            )
            if step.op == "retrieve":
                return below
            if (kept := _predicates(step)) is None:
                return [step.op, _params(step), below]
            texts = {
                _json_text("own" if _kept_entity(each, column) == entity else each) for each in kept
            }
            # Filters in a row keep the same rows in any order.
            if isinstance(below, _Kept):
                return _Kept(below.predicates | texts, below.of)
            return _Kept(frozenset(texts), below)

        inputs = _inputs(self.step)
        texts = {repr(under(inputs.get(role), entity)) for role, entity in entities.items()}
        return len(texts) == 1

    def narrowed_to(self, role: str, name: str) -> str | None:
        """Labels of the entities the step narrowed its input in `role` to, where `name` does not
        state them.

        The step does not record whether the input's version already binds an entity, so the words
        decide.
        """
        binding = _bindings(self.step).get(role, {})
        labels = [self.vocabulary.label(dcid) for dcid in binding.values()]
        if any(label is None for label in labels):
            return None
        unstated = [
            _entity_words(label)
            for label in labels
            if label is not None and not _states(name, label)
        ]
        # A name can contain a filter's text without meaning it: "constant 2020 prices" is no year.
        filters = dict.fromkeys(self.side_filters().get(role, ()))
        unstated += [_entity_words(word) for word in filters if word not in labels]
        return ", ".join(unstated) or None

    def side_filters(self) -> dict[str, list[str]]:
        """What the filters under each input keep, in words, empty where they agree or one has no
        words, so that both sides are stated or neither.
        """
        inputs = _inputs(self.step)
        if len(inputs) != 2 or (
            self.step.op == "compare"
            and str(self.input_name("left")) == str(self.input_name("right"))
        ):
            return {}
        kept = {role: _kept_under(each, self.steps, through=False) for role, each in inputs.items()}
        if len({frozenset(each) for each in kept.values()}) == 1:
            return {}
        found: dict[str, list[str]] = {}
        for role, each in kept.items():
            if (words := _all_words(each, self.vocabulary)) is None:
                return {}
            found[role] = words
        return found

    def side(self, role: str, name: Name) -> Name:
        """`name` with the narrowed entities in brackets. Every sentence and name built from one
        side of a two-sided step must use this.
        """
        entity = self.narrowed_to(role, str(name))
        return name.followed_by(f" ({entity})") if entity is not None else name

    def same_series(self, role: str, other: str) -> bool:
        """Whether two inputs are one series: one variable, narrowed alike."""
        bindings = _bindings(self.step)
        return (
            self.same_variable(role, other)
            and bindings.get(role) == bindings.get(other)
            and not self.side_filters()
        )

    def input_words(self, role: str | None = None) -> Name:
        if (name := self.input_name(role)) is not None:
            return name
        step_input = self.step.input if role is None else _inputs(self.step).get(role)
        if isinstance(step_input, VersionRef):
            return Name.of(step_input.id)
        if isinstance(step_input, str):
            return Name.of(f"the result of step {step_input}")
        return Name.of("its input")

    def read_words(self) -> str:
        """The words for the one input. In `/v2` a change's years follow, which are no part of its
        name.
        """
        name = self.input_words()
        grown = self._change_read()
        years = "" if self.parties is None or grown is None else _span_words(grown)
        return f"{name}{years}"

    def _change_read(self) -> Step | None:
        read = self.step.input
        while isinstance(read, str) and (step := self.steps.get(read)) is not None:
            if step.op == "growth":
                return step
            if step.op not in _KEEPS_VARIABLE:
                return None
            read = step.input
        return None

    def counts_apart(self, role: str, other: str) -> tuple[str, str] | None:
        """How many parties each input has, where known and different."""
        inputs = _inputs(self.step)
        first, second = (self._counts_of(inputs.get(each)) for each in (role, other))
        apart = [each for each in first if each in second and first[each][0] != second[each][0]]
        if not apart:
            return None
        one, two = (
            ", ".join(
                counted(count, noun.singular, noun.plural)
                for count, noun in (held[each] for each in apart)
            )
            for held in (first, second)
        )
        return one, two

    def _counts_of(self, read: StepInput | MISSING | None) -> Mapping[str, tuple[int, RoleNoun]]:
        """Empty where a step between can leave some parties out."""
        while isinstance(read, str):
            step = self.steps.get(read)
            if step is None or step.op not in ("retrieve", "aggregate") or _left_out_members(step):
                return {}
            read = step.input
        return self.counts.get(read.content_version, {}) if isinstance(read, VersionRef) else {}

    def period(self, count: int = 1) -> str:
        noun = self.grain or "period"
        return noun if count == 1 else f"{noun}s"

    def entities(self, count: int = 2) -> str:
        if (noun := self._counted_noun()) is not None:
            return noun.singular if count == 1 else noun.plural
        axes = {role_key_axis(role) for role in _grouped_roles(self.step)}
        if len(axes) == 1 and (axis := axes.pop()) is not None:
            noun = self.vocabulary.roles(self.family).noun(axis)
            return noun.singular if count == 1 else noun.plural
        return "entity" if count == 1 else "entities"

    def _counted_noun(self) -> RoleNoun | None:
        """The noun of what the step counts, `None` for more than two roles or an unknown one."""
        step, keys = self.step, _key_columns(self.step)
        kept = {} if step.kept is MISSING else step.kept
        pooled = False
        if step.op in _SIDES:
            read = _inputs(step).get(_SIDES[step.op][0 if keys else 1])
        else:
            read = step.input
            pooled = step.op == "aggregate" and "entities" not in kept
        roles = self._roles_of(read)
        if roles is None:
            return None
        if pooled:
            roles = {role: noun for role, noun in roles.items() if role not in keys} or roles
        elif keys:
            roles = {role: noun for role, noun in roles.items() if role in keys}
        nouns = [
            roles[role] for role in sorted(roles, key=lambda role: role_key_axis(role) != _ORIGIN)
        ]
        match nouns:
            case [noun]:
                return noun
            case [RoleNoun() as first, RoleNoun() as second]:
                pair = f"of {first.singular} and {second.singular}"
                return RoleNoun(f"pair {pair}", f"pairs {pair}", first.preposition)
        return None

    def share_of(self, whole: str) -> str:
        party = self.entities(1)
        if " " in party:
            return f"the share of each {party} in {whole}"
        return f"each {party}'s share of {whole}"

    def _roles_of(self, read: StepInput | MISSING | None) -> Mapping[str, RoleNoun | None] | None:
        if self.parties is None or read is MISSING or read is None:
            return None
        if isinstance(read, VersionRef):
            return self.parties.get(read.content_version)
        step = self.steps.get(read)
        if step is None or step.op == "join":
            return None
        two_sided = step.op in _SIDES
        roles = self._roles_of(_inputs(step).get(_SIDES[step.op][0]) if two_sided else step.input)
        if roles is None:
            return None
        if two_sided or step.op == "aggregate":
            keys = _key_columns(step)
            kept = {role: noun for role, noun in roles.items() if role in keys}
            # An aggregate can break its input down by a code that the input gives no noun for.
            codes = {
                key: noun
                for key in keys
                if (noun := code_noun(self.vocabulary.index, key)) is not None
            }
            attributes = {
                key: attribute_noun(key, roles.get(word) or party_noun(word, self.family))
                for key in keys
                if (word := described_party(key)) is not None
            }
            return kept | codes | attributes
        one = {
            role for each in _predicates(step) or () for role in roles if _kept_entity(each, role)
        }
        countries = {
            each.get("column")
            for each in _predicates(step) or ()
            if isinstance(each, dict)
            and _COUNTRY_LEVEL in (each.get("place_level"), each.get("level"))
        }
        return {
            role: COUNTRY_NOUN if role in countries and role_key_axis(role) is None else noun
            for role, noun in roles.items()
            if role not in one
        }

    def ranked(self) -> str:
        within = _params(self.step).get("partition_by")
        roles = self._roles_of(self.step.input) or {}
        if not isinstance(within, list) or not within:
            return self.entities()
        left = [noun for role, noun in roles.items() if role not in within]
        [noun] = left if len(left) == 1 else [None]
        return "entities" if noun is None else noun.plural

    def role_noun(self, role: str) -> RoleNoun | None:
        axis = role_key_axis(role)
        return self.vocabulary.roles(self.family).noun(axis) if axis is not None else None

    def pooled_parties(self, role: str) -> tuple[str, str]:
        noun = self.role_noun(role)
        return (noun.singular, noun.plural) if noun is not None else ("party", "parties")


_COUNTRY_LEVEL: Final = "Country"
_CODE_PREFIX: Final = "stat_var_"


def code_noun(index: CodeIndex, column: str) -> RoleNoun | None:
    prop = column.removeprefix(_CODE_PREFIX)
    declared = index.declarations.get(prop)
    name = index.slot_plain_names.get(prop) if declared is None else declared.plain_name
    return RoleNoun(name, _plural_noun(name), preposition="") if name else None


def _plural_noun(name: str) -> str:
    noun, of, rest = name.partition(" of ")
    if noun.endswith("y"):
        return f"{noun[:-1]}ies{of}{rest}"
    return f"{noun}{'es' if noun.endswith('s') else 's'}{of}{rest}"


def _span_words(step: Step) -> str:
    start, end = _params(step).get("start"), _params(step).get("end")
    if not isinstance(start, str) or not isinstance(end, str):
        return ""
    return f" in {start}" if start == end else f" from {start} to {end}"


@dataclass(frozen=True, slots=True)
class _Kept:
    predicates: frozenset[str]
    of: object

    def __repr__(self) -> str:
        return repr((sorted(self.predicates), self.of))


def _grouped_roles(step: Step) -> set[str]:
    return {
        role
        for key, value in _params(step).items()
        if (key == "by" or key.endswith("_by")) and isinstance(value, list)
        for role in value
        if isinstance(role, str)
    }


def _key_columns(step: Step) -> set[str]:
    paired = _params(step).get("on")
    pairs = paired if isinstance(paired, dict) else {}
    return {*_grouped_roles(step), *pairs} - set(_PERIOD_COLUMNS)


def _json_text(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _predicates(step: Step) -> list[object] | None:
    held = _params(step).get("predicates") if step.op == "filter" else None
    return held if isinstance(held, list) else None


def _kept_entity(predicate: object, column: str) -> str | None:
    if not isinstance(predicate, dict) or predicate.get("column") != column:
        return None
    values = predicate.get("values")
    if isinstance(values, list) and len(values) == 1 and isinstance(values[0], str):
        return values[0].removeprefix(_DCID_PREFIX)
    return None


def _states(words: str, label: str) -> bool:
    """Whether `label` stands whole in `words`, so "DAC countries" is not found in "non-DAC
    countries".
    """
    return re.search(rf"(?<![\w-]){re.escape(label)}(?![\w-])", words, re.IGNORECASE) is not None


_NESTED_BRACKETS: Final = str.maketrans("()", "[]")


def _entity_words(label: str) -> str:
    """Round brackets become square, so brackets never nest."""
    return label.translate(_NESTED_BRACKETS)


def version_label(version: VersionRef, vocabulary: Vocabulary) -> str | None:
    return vocabulary.label(version.id) or _held(version.label)


def _inputs(step: Step) -> Mapping[str, StepInput]:
    return step.inputs if step.inputs is not MISSING else {}


def _params(step: Step) -> Mapping[str, object]:
    return step.params if step.params is not MISSING else {}


def _held[T](value: T | MISSING) -> T | None:
    return None if value is MISSING else value


def mid_sentence(label: str) -> str:
    """Lower the first word of plain Title Case, leaving acronyms and mixed case."""
    first, space, rest = label.partition(" ")
    if len(first) > 1 and first[0].isupper() and first[1:].islower():
        return f"{first.lower()}{space}{rest}"
    return label


_UNIT_SINGULARS: Final = {plural: singular for singular, plural in UNIT_PLURALS.items()}


def plural_label(label: str) -> str:
    plural = UNIT_PLURALS.get(label.lower())
    if plural is None:
        return label
    if label.isupper():
        return plural.upper()
    if label[0].isupper():
        return plural.capitalize()
    return plural


def singular_label(label: str) -> str:
    singular = _UNIT_SINGULARS.get(label.lower())
    if singular is None:
        return label
    if label.isupper():
        return singular.upper()
    if label[0].isupper():
        return singular.capitalize()
    return singular


def counted(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def series_text(items: Sequence[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _kept_and_left(words: _Words) -> list[str]:
    step = words.step
    kept = step.kept if step.kept is not MISSING else {}
    left_out = step.left_out if step.left_out is not MISSING else []
    clauses: list[str] = []

    entities_kept = kept.get("entities")
    left_entities = sum(gap.count for gap in left_out if gap.of == "entities")
    if entities_kept is not None:
        total = entities_kept + left_entities
        noun = words.entities(total)
        clause = (
            f"{entities_kept} of {total} {noun} kept"
            if left_entities
            else f"{entities_kept} {noun} kept"
        )
        if (fewer := _fewer_periods(words, kept)) is not None:
            clause += f", {fewer}"
        if words.parties is None or total != 1 or fewer is not None:
            clauses.append(clause)
    elif (coverage := _period_coverage(words)) is not None:
        clauses.append(coverage)

    for of in ("entities", "periods", "entity_periods"):
        gaps = [(index, gap) for index, gap in enumerate(left_out) if gap.of == of]
        if gaps:
            clauses.append(_left_out_clause(words, gaps, implicit=entities_kept is not None))
    pooled: dict[str, list[tuple[int, LeftOut]]] = {}
    for index, gap in enumerate(left_out):
        if gap.of == "pooled_entities" and gap.role is not MISSING:
            pooled.setdefault(gap.role, []).append((index, gap))
    clauses.extend(_pooled_clause(words, role, gaps) for role, gaps in pooled.items())
    return clauses


def _fewer_periods(words: _Words, kept: Mapping[str, int]) -> str | None:
    """How many kept entities have fewer periods than the window, from `kept` or rank coverage."""
    fewer = kept.get("entities_with_fewer_periods")
    periods = kept.get("periods")
    coverage = words.step.entity_coverage
    if fewer is None and coverage is not MISSING and coverage:
        periods = max(item.of for item in coverage)
        fewer = sum(1 for item in coverage if item.periods < item.of)
    if not fewer:
        return None
    if periods is None:
        return f"{fewer} of them missing some {words.period(2)}"
    return f"{fewer} of them with fewer than {periods} {words.period(periods)}"


def _period_coverage(words: _Words) -> str | None:
    coverage = words.step.period_coverage
    if coverage is MISSING or not coverage:
        return None
    low = min(item.entities for item in coverage)
    high = max(item.entities for item in coverage)
    if words.parties is not None and high == 1 and not _held(words.step.left_out):
        return None
    span = f"{low}" if low == high else f"{low} to {high}"
    return f"each {words.period()}'s total covers {span} {words.entities(high)}"


def _left_out_clause(words: _Words, gaps: Sequence[tuple[int, LeftOut]], *, implicit: bool) -> str:
    of = gaps[0][1].of
    total = sum(gap.count for _, gap in gaps)
    if of == "entities":
        subject = f"{total}" if implicit else f"{total} {words.entities(total)}"
    elif of == "periods":
        subject = f"{total} {words.period(total)}"
    else:
        subject = counted(total, "value", "values")
    phrases = [_reason_phrase(words, index, gap) for index, gap in gaps]
    if len(phrases) == 1:
        return f"{subject} left out {phrases[0]}"
    reasons = [f"{gap.count} {phrase}" for (_, gap), phrase in zip(gaps, phrases, strict=True)]
    return f"{subject} left out, {series_text(reasons)}"


def _pooled_clause(words: _Words, role: str, gaps: Sequence[tuple[int, LeftOut]]) -> str:
    if words.role_noun(role) is None:
        words.gaps.extend(
            f"steps.{words.step.id}.left_out.{index}.role"
            for index, gap in gaps
            if gap.reason != _PARTY_TOTAL
        )
    return (
        f"left out {series_text([_pooled_parties_text(words, index, gap) for index, gap in gaps])}"
    )


def _pooled_parties_text(words: _Words, index: int, gap: LeftOut) -> str:
    """A pooled count in words. Must match the words dfo-ai and Search give the same parties."""
    assert gap.role is not MISSING
    if gap.reason == _PARTY_TOTAL:
        return counted(gap.count, "group total", "group totals")
    noun = words.role_noun(gap.role)
    axis = role_key_axis(gap.role)
    if gap.reason == _PARTY_RESIDUAL and noun is not None and axis is not None:
        return residual_members_text(axis, gap.count, noun)
    singular, plural = words.pooled_parties(gap.role)
    return f"{counted(gap.count, singular, plural)} {_reason_phrase(words, index, gap)}"


def _reason_phrase(words: _Words, index: int, gap: LeftOut) -> str:
    other = words.input_name("denominator")
    if other is not None:
        other = words.side("denominator", other)
    period = words.period()
    periods = words.period(2)
    match gap.reason, gap.of:
        case "unmatched_key", "entities":
            return f"with no {other} figure" if other else "with no match on the other side"
        case "unmatched_key", _:
            return "with no match on the other side"
        case "period_unmatched", "entities":
            return f"sharing no {period} with {'it' if other else 'the other side'}"
        case "period_unmatched", "periods":
            return "that only one side reports"
        case "period_unmatched", _:
            return f"in {periods} the other side lacks"
        case "zero_denominator", "entities":
            return f"with zero {other}" if other else "with a zero denominator"
        case "zero_denominator", _:
            return f"where {other} is zero" if other else "where the denominator is zero"
        case "unit_unbound", _:
            return "that declare no unit"
        case "party_total", _:
            return f"that total other {words.entities()}"
        case "party_residual", _:
            return "that the source publishes for amounts no single party reports"
        case "endpoint_missing", _:
            start, end = _params(words.step).get("start"), _params(words.step).get("end")
            if isinstance(start, str) and isinstance(end, str):
                return f"with no value in {start} or {end}"
            return f"with no value in the first or last {period}"
        case "zero_or_sign_crossing_base", _:
            return "whose base is zero or changes sign"
        case "non_finite", _:
            return "whose change is not a finite number"
        case "currency_unmapped", _:
            return "that no single national currency names"
        case "deflator_missing", "entities":
            return "with no deflator in the base year"
        case "deflator_missing", _:
            return f"in {periods} the deflator table lacks"
        case _:
            words.gaps.append(f"steps.{words.step.id}.left_out.{index}.reason")
            return f"for {gap.reason}"


def _sentence(head: str, words: _Words) -> str:
    clauses = _kept_and_left(words)
    return f"{head}: {'; '.join(clauses)}." if clauses else f"{head}."


# One template per operation in `spec-kit`'s `operations.json`.


def _retrieve(words: _Words) -> str:
    return _sentence(f"Retrieved {words.input_words()}", words)


def _both_report(words: _Words) -> str:
    return f"for each {words.period()}{'' if words.zero_years else ' both report'}"


def _sum(words: _Words) -> str:
    left = words.side("left", words.input_words("left"))
    right = words.side("right", words.input_words("right"))
    head = f"Added {left} and {right}"
    return _sentence(f"{head} {_both_report(words)}", words)


def _quotient(words: _Words) -> str:
    numerator = words.side("numerator", words.input_words("numerator"))
    denominator = words.side("denominator", words.input_words("denominator"))
    head = f"Divided {numerator} by {denominator}"
    return _sentence(f"{head} {_both_report(words)}", words)


def _share(words: _Words) -> str:
    match = _params(words.step).get("match")
    numerator = words.side("numerator", words.input_words("numerator"))
    if words.same_series("numerator", "denominator"):
        total = "its own total" if match == "keyed" else "the total"
        head = f"Took {words.share_of(f'{total} of {numerator}')}"
        return _sentence(f"{head} for each {words.period()}", words)
    denominator = words.side("denominator", words.input_words("denominator"))
    if str(numerator) == str(denominator) and words.parties is not None:
        apart = words.counts_apart("numerator", "denominator")
        if apart is not None:
            numerator, denominator = (numerator.followed_by(f" ({each})") for each in apart)
    whole = f"the total of {denominator}" if match == "pooled" else denominator
    head = f"Took {numerator} as a share of {whole}"
    return _sentence(f"{head} {_both_report(words)}", words)


def _growth(words: _Words) -> str:
    params = _params(words.step)
    change = params.get("change")
    kind = f"{change} change" if isinstance(change, str) else "change"
    start, end = params.get("start"), params.get("end")
    window = (
        f" from {start} to {end}"
        if isinstance(start, str) and isinstance(end, str)
        else f" between the first and last {words.period()}"
    )
    return _sentence(f"Took the {kind} in {words.input_words()}{window}", words)


def _rank(words: _Words) -> str:
    params = _params(words.step)
    ranked = words.entities() if words.parties is None else words.ranked()
    head = f"Ranked {ranked} by {words.read_words()}"
    limit = params.get("limit")
    if isinstance(limit, int) and not isinstance(limit, bool):
        end = "bottom" if params.get("order") == "ascending" else "top"
        head += f", keeping the {end} {limit}"
    return _sentence(head, words)


_TAKEN: Final[Mapping[object, str]] = {
    "sum": "the total",
    "mean": "the average",
    "max": "the highest value",
    "min": "the lowest value",
}

NAMED_LEFT_OUT: Final = 8


def _aggregate(words: _Words) -> str:
    skipping = "" if words.zero_years else ", skipping absent values"
    without = _left_out_words(words)
    params = _params(words.step)
    taken = _TAKEN.get(str(params.get("aggregation")))
    if words.parties is None or taken is None:
        head = f"Aggregated {words.input_words()}{skipping}"
    else:
        read = words.read_words()
        groups = params.get("group_by")
        if isinstance(groups, list) and not {*_PERIOD_COLUMNS}.isdisjoint(groups):
            over = f" for each {words.period()}"
        elif read != str(words.input_words()):
            # A change has one value for its years, which its words state.
            over = ""
        else:
            over = _span_words(words.step) or f" over all its {words.period(2)}"
        head = f"Took {taken} of {read}{over}{skipping}"
    if without is None:
        return _sentence(head, words)
    joiner = " and " if skipping else ", "
    return " ".join([_sentence(f"{head}{joiner}leaving out {without}", words), *_own_notes(words)])


def _own_notes(words: _Words) -> list[str]:
    kept = words.step.kept if words.step.kept is not MISSING else {}
    return _left_out_notes(words, _params(words.step), kept, _without_figures(words.step))


def _notes_before(words: _Words) -> list[str]:
    """Notes on members an earlier step left out of a column this step drops."""
    entries = _params(words.step).get("left_out_before")
    texts: list[str] = []
    for entry in entries if isinstance(entries, list) else ():
        kept = entry.get("kept", {})
        left_out = _named_by_column(entry, "leave_out")
        members = [one for _, named in left_out for one in named]
        noun = _left_out_noun(words, [column for column, _ in left_out])
        names = _capped_labels(members, words.vocabulary, cap=NAMED_LEFT_OUT, noun=noun)
        texts.append(
            " ".join(
                [
                    f"Left out before this step: {names}.",
                    *_left_out_notes(words, entry, kept, [], own=False),
                ]
            )
        )
    return list(dict.fromkeys(texts))


def _left_out_words(words: _Words) -> str | None:
    members = _members_named(words.step)
    for place, member in enumerate(members):
        if words.vocabulary.label(member) is None:
            words.gaps.append(f"steps.{words.step.id}.params.leave_out.{place}.label")
    if not members:
        return None
    noun = _left_out_noun(words, [column for column, _ in _left_out_members(words.step)])
    return _capped_labels(members, words.vocabulary, cap=NAMED_LEFT_OUT, noun=noun)


def _left_out_noun(words: _Words, columns: Sequence[str | None]) -> RoleNoun:
    axis = role_key_axis(columns[0]) if len(columns) == 1 and columns[0] is not None else None
    if axis is None:
        return MEMBER_NOUN
    return words.vocabulary.roles(words.summed_family()).noun(axis)


def _members_named(step: Step) -> list[str]:
    return [member for _, named in _left_out_members(step) for member in named]


def _core_contributors(params: Mapping[str, object]) -> list[str]:
    """Left-out members whose core contributions stay in the multilaterals' figures."""
    stated = params.get("core_contributors")
    return [
        str(one).removeprefix(_DCID_PREFIX) for one in (stated if isinstance(stated, list) else ())
    ]


def _without_figures(step: Step) -> list[tuple[str | None, list[str]]]:
    """Left-out members the data has no row for. Older steps store names under no column."""
    param = "left_out_without_figures"
    stated = _params(step).get(param) if step.op == "aggregate" else None
    names = [
        one.removeprefix(_DCID_PREFIX)
        for one in (stated if isinstance(stated, list) else ())
        if isinstance(one, str)
    ]
    return [*([(None, names)] if names else []), *_named_by_column(_params(step), param)]


def without_figures_text(
    names: str, *, count: int, noun: str | None = None, named: bool = True
) -> str:
    """No figures for these members, which does not say they gave nothing."""
    if not named:
        return f"The data read here has no figures for {names}."
    under = " ".join([*([noun] if noun else []), "name" if count == 1 else "names"])
    return f"The data read here has no figures under the {under} {names}."


def _capped_labels(
    members: Sequence[str], vocabulary: Vocabulary, *, cap: int, noun: RoleNoun | None
) -> str:
    """Labels of the first `cap` members, the rest and unnamed ones counted. A definition can name
    any text, so no id is stated.
    """
    labels = [vocabulary.label(member) for member in members[:cap]]
    names = [label for label in labels if label]
    if unnamed := len(labels) - len(names):
        names.append(unnamed_text(unnamed, noun))
    if (others := len(members) - cap) > 0:
        names.append(counted(others, "other", "others"))
    return series_text(names)


def input_families(inputs: Sequence[DescriptionRecord]) -> dict[str, FlowFamily]:
    return {
        held.id: held.variables.family
        for held in inputs
        if held.variables is not None and held.variables.family is not None
    }


def core_contributions_text(named: str | None) -> str:
    if named is None:
        return (
            "Core contributions to multilateral organisations from what was left out stay in "
            "those organisations' figures."
        )
    return (
        "Core contributions to multilateral organisations stay in those organisations' figures "
        f"for these of the members left out: {named}."
    )


def _left_out_notes(
    words: _Words,
    params: Mapping[str, object],
    kept: Mapping[str, int],
    absent: Sequence[tuple[str | None, list[str]]],
    *,
    own: bool = True,
) -> list[str]:
    """What a reader must know of a sum without its left-out members, most important first.

    A fact of one flow family is stated only where the summed variable belongs to it. `own` is
    whether this step is the sum that leaves them out.
    """
    step, still = (
        ("the sum", "The sum still adds") if own else ("this step", "This step still reads")
    )
    left_out = _named_by_column(params, "leave_out")
    named = sum(len(members) for _, members in left_out)
    group_by = params.get("group_by")
    grouped = group_by if isinstance(group_by, list) else []
    columns = [column for column, _ in left_out if column not in grouped]
    axes = {axis for column in columns if (axis := role_key_axis(column)) is not None}
    family = words.summed_family()
    notes: list[str] = []
    if contributors := _core_contributors(params):
        noun = _left_out_noun(words, [column for column, _ in left_out])
        names = _capped_labels(contributors, words.vocabulary, cap=NAMED_LEFT_OUT, noun=noun)
        notes.append(core_contributions_text(None if len(contributors) == named else names))
    if residuals := kept.get("left_out_residuals"):
        axis = next(iter(axes)) if len(axes) == 1 and family is not None else None
        amounts = (
            residual_members_text(axis, residuals, words.vocabulary.roles(family).noun(axis))
            if axis is not None
            else counted(residuals, "unallocated amount", "unallocated amounts")
        )
        notes.append(f"{still} {amounts}, which may include figures of what was left out.")
    if kept.get("left_out_unstated"):
        kinds = [
            words.vocabulary.axis_name(column.removeprefix(_DCID_PREFIX).removeprefix(_CODE_PREFIX))
            or "code"
            for column in columns
            if role_key_axis(column) is None
        ]
        notes.append(
            f"{still} amounts with no stated {' or '.join(dict.fromkeys(kinds))}, "
            "which may include figures of what was left out."
        )
    if "origin" in axes and words.step.reporters_summed is not MISSING:
        notes.append(
            "The accounts of other reporting organisations may include money that came from what "
            "was left out."
        )
    # The column is said only where the sum leaves members of several out.
    several = len(left_out) > 1
    for column, members in absent:
        names = _capped_labels(
            members, words.vocabulary, cap=NAMED_LEFT_OUT, noun=_left_out_noun(words, [column])
        )
        noun = _column_noun(column, words, family) if several and column is not None else None
        named_any = any(map(words.vocabulary.label, members[:NAMED_LEFT_OUT]))
        notes.append(without_figures_text(names, count=len(members), noun=noun, named=named_any))
    if short := kept.get("periods_short_of_left_out"):
        notes.append(
            f"In {counted(short, words.period(), words.period(2))} {step} covers, a member left "
            "out has no figures."
        )
    if emptied := kept.get("groups_left_empty"):
        has = "group has" if emptied == 1 else "groups have"
        notes.append(f"{emptied} result {has} no row, since all figures there were left out.")
    if groups := kept.get("left_out_groups"):
        subject = "The group left out goes" if groups == 1 else "The groups left out go"
        notes.append(f"{subject} by current members in every {words.period()}.")
    if (refs := kept.get("left_out_refs")) and (
        groups or refs != named - sum(len(members) for _, members in absent)
    ):
        notes.append(
            f"What is left out has figures under {counted(refs, 'name', 'names')} in the data, "
            "counting the bodies, codes and members below those named."
        )
    return notes


def _column_noun(column: str, words: _Words, family: FlowFamily | None) -> str | None:
    if (axis := role_key_axis(column)) is not None:
        return words.vocabulary.roles(family).noun(axis).singular
    return words.vocabulary.axis_name(column.removeprefix(_DCID_PREFIX).removeprefix(_CODE_PREFIX))


_COMPARISONS: Final[Mapping[str, str]] = {
    "gt": "above",
    "ge": "at or above",
    "lt": "below",
    "le": "at or below",
    "eq": "equal to",
    "ne": "other than",
}


def _predicate(predicate: object, *, in_words: bool = False) -> str | None:
    if not isinstance(predicate, dict):
        return None
    column, op, operand = predicate.get("column"), predicate.get("op"), predicate.get("operand")
    comparison = _COMPARISONS.get(op) if isinstance(op, str) else None
    if not isinstance(column, str) or comparison is None or isinstance(operand, (dict, list)):
        return None
    if column == _VALUE:
        numeric = isinstance(operand, (int, float)) and not isinstance(operand, bool)
        return f"{comparison} {exact_number(operand) if in_words and numeric else operand}"
    return f"where {column} is {comparison} {operand}"


def _is_period(value: object) -> bool:
    """A stored filter can list any text."""
    try:
        parse_time_period(str(value))
    except FrameError:
        return False
    return True


def _condition(predicate: object, words: _Words) -> str | None:
    """What `predicate` keeps, `None` for one with no words."""
    if not isinstance(predicate, dict):
        return None
    column, values = predicate.get("column"), predicate.get("values")
    if column == _VALUE:
        return _predicate(predicate, in_words=True)
    if isinstance(column, str) and (word := described_party(column)) is not None:
        held = (words._roles_of(words.step.input) or {}).get(word)
        return f"for {_attribute_words(predicate, held or party_noun(word, words.family))}"
    named = _kept_words(predicate, words.vocabulary)
    if not isinstance(values, list):
        return f"for {named}" if named and predicate.get("op") == "eq" else named
    period = column in _PERIOD_COLUMNS
    if period and len(values) <= _NAMED_MEMBERS and all(_is_period(value) for value in values):
        named = series_text([str(value) for value in values])
    if named is not None:
        return f"for {named}"
    count = len(values)
    if period:
        return f"for {count} {words.period(count)}"
    if column == STAT_VAR_COLUMN:
        return f"for {counted(count, 'variable', 'variables')}"
    roles = words._roles_of(words.step.input) or {}
    noun = roles.get(column) if isinstance(column, str) else None
    if noun is None and isinstance(column, str):
        noun = words.role_noun(column)
    if noun is None:
        return f"for {counted(count, 'value', 'values')}"
    return f"for {counted(count, noun.singular, noun.plural)}"


def _attribute_words(predicate: Mapping[str, object], party: RoleNoun) -> str:
    column, values = predicate["column"], predicate.get("values")
    assert isinstance(column, str) and isinstance(values, list)
    return series_text([attribute_members(column, str(value), party) for value in values])


def _filter(words: _Words) -> str:
    predicates = _params(words.step).get("predicates")
    head = f"Kept the values of {words.read_words()}"
    if isinstance(predicates, list) and predicates:
        if words.parties is not None and len(predicates) <= _NAMED_MEMBERS:
            stated = [_condition(predicate, words) for predicate in predicates]
            known = [phrase for phrase in stated if phrase is not None]
            if len(known) == len(stated):
                return _sentence(f"{head} {series_text(known)}", words)
        in_words = words.parties is not None
        worded = [_predicate(predicate, in_words=in_words) for predicate in predicates]
        if all(phrase is not None for phrase in worded):
            head += " " + series_text([phrase for phrase in worded if phrase is not None])
        else:
            head += f" that meet {counted(len(predicates), 'condition', 'conditions')}"
    return _sentence(head, words)


def _compare(words: _Words) -> str:
    left, right = words.input_words("left"), words.input_words("right")
    difference = _difference(words, left, right)
    head = (
        f"Calculated {difference}"
        if difference is not None
        else f"Calculated the difference between two series of {left}"
    )
    return _sentence(f"{head} {_both_report(words)}", words)


def _join(words: _Words) -> str:
    left = words.side("left", words.input_words("left"))
    right = words.side("right", words.input_words("right"))
    head = f"Joined {left} and {right} on the {words.entities()} and {words.period(2)} both hold"
    return _sentence(head, words)


def _ref_words(ref: StepRef, words: _Words) -> str:
    return ref_label(ref, words.vocabulary) or _kept_label(ref, words) or ref.ref


def _kept_label(ref: StepRef, words: _Words) -> str | None:
    return words.evidence.get(ref.ref)


def _source_words(ref: StepRef, words: _Words) -> str:
    current, kept = _source_labels(ref, words)
    return current or kept or "an unnamed source"


def _source_labels(ref: StepRef, words: _Words) -> tuple[str | None, str | None]:
    return (
        named_source(ref.ref, words.vocabulary.label(ref.ref)),
        named_source(ref.ref, _held(ref.label), _kept_label(ref, words)),
    )


def _choose_source(words: _Words) -> str:
    choice = words.step.choice
    if choice is MISSING:
        return _sentence("Chose one source of several", words)
    head = f"Chose {_source_words(choice.chosen, words)}"
    if choice.others:
        others = list(dict.fromkeys(_source_words(ref, words) for ref in choice.others))
        head += f" over {series_text(others)}"
    ranking = ", then ".join(name.replace("_", " ") for name in choice.ranking)
    return _sentence(f"{head}, ranking by {ranking}", words)


_SUMMED_NAMED: Final = 3


def _sum_variables(words: _Words) -> str:
    summed = words.step.summed
    if summed is MISSING:
        return _sentence("Summed several variables into one series", words)
    head = f"Summed {counted(summed.count, 'variable', 'variables')}"
    named = [_ref_words(ref, words) for ref in summed.variables[:_SUMMED_NAMED]]
    if named:
        rest = summed.count - len(named)
        head += ": " + series_text([*named, f"{rest} more"] if rest > 0 else named)
    return _sentence(head, words)


def _convert(words: _Words) -> str:
    step = words.step
    into = _unit_words(_held(step.unit), words.vocabulary)
    source = _unit_words(_held(step.converted_from), words.vocabulary)
    if into is None:
        head = "Converted the values to another currency or price basis"
    elif source is None:
        head = f"Converted the values to {into}"
    else:
        head = f"Converted {source} to {into}"
    return _sentence(head, words)


# Keyed by the `statType` a unit was stated for in `stated_unit`.
_STAT_TYPE_WORDS: Final[Mapping[str, str]] = {"growthRate": "growth rate"}


def _state_unit(words: _Words) -> str:
    step = words.step
    held = _held(step.unit)
    # The words the mint stored read better than the graph's label of the unit.
    stored = _held(held.label) if isinstance(held, SimpleUnit) else None
    unit = stored or _unit_words(held, words.vocabulary)
    if unit is None:
        return _sentence("Stated a unit the source leaves unstated", words)
    stat_type = _params(step).get("stat_type")
    measure = _STAT_TYPE_WORDS.get(stat_type) if isinstance(stat_type, str) else None
    head = f"Stated the unit as {unit}, which the source leaves unstated"
    return _sentence(head if measure is None else f"{head} for this {measure}", words)


def _continue_series(words: _Words) -> str:
    """The operation continues only with a method classed as estimated, so say "estimated"."""
    periods = _params(words.step).get("periods")
    head = "Took the same source's estimated values"
    match periods:
        case [str(first), str(last)] if first == last:
            head += f" for {first}"
        case [str(first), str(last)]:
            head += f" for {first} to {last}"
        case _:
            head += f" for the later {words.period(2)}"
    return _sentence(f"{head}, after its reported series ends", words)


def _source_step(words: _Words) -> str:
    """A source step reads as its recorded description, else its title with a gap."""
    params = _params(words.step)
    description = params.get("description")
    if isinstance(description, str) and description.strip():
        return description
    words.gaps.append(f"steps.{words.step.id}.params.description")
    title = params.get("title")
    if isinstance(title, str) and title.strip():
        return f"{title}."
    return "Applied a step of the source's pipeline."


def _select(words: _Words) -> str:
    step = words.step
    kept = step.kept if step.kept is not MISSING else {}
    head = "Drew"
    if (series := kept.get("series")) is not None:
        head += f" {counted(series, 'series', 'series')} of"
    head += f" {words.input_words()}"
    window = _params(step).get("window")
    if isinstance(window, dict):
        start, end = window.get("start"), window.get("end")
        if isinstance(start, str) and isinstance(end, str):
            once = words.parties is not None and start == end
            head += f", {start}" if once else f", {start} to {end}"
    return _sentence(head, words)


_CHANGE_NOUNS: Final = {"difference": "difference", "percent_change": "percent change"}


def _change(words: _Words) -> str:
    params = _params(words.step)
    derivation = params.get("derivation")
    noun = _CHANGE_NOUNS.get(derivation, "change") if isinstance(derivation, str) else "change"
    head = f"Took the {noun} in {words.input_words()}"
    basis = params.get("basis")
    if isinstance(basis, list) and len(basis) == 2 and all(isinstance(p, str) for p in basis):
        head += f" from {basis[0]} to {basis[1]}"
    return _sentence(head, words)


@dataclass(frozen=True, slots=True)
class _Operation:
    template: Callable[[_Words], str]
    noun: str


_OPERATIONS: Final[Mapping[str, _Operation]] = {
    "retrieve": _Operation(_retrieve, "the retrieval"),
    "sum": _Operation(_sum, "the sum"),
    "quotient": _Operation(_quotient, "the division"),
    "share": _Operation(_share, "the share"),
    "growth": _Operation(_growth, "the change"),
    "rank": _Operation(_rank, "the ranking"),
    "aggregate": _Operation(_aggregate, "the aggregate"),
    "filter": _Operation(_filter, "the filter"),
    "compare": _Operation(_compare, "the comparison"),
    "join": _Operation(_join, "the join"),
    "source_step": _Operation(_source_step, "the source's pipeline"),
    "choose_source": _Operation(_choose_source, "the choice of source"),
    "sum_variables": _Operation(_sum_variables, "the sum of variables"),
    "convert": _Operation(_convert, "the conversion"),
    "continue_series": _Operation(_continue_series, "the continuation"),
    "state_unit": _Operation(_state_unit, "the stated unit"),
    "select": _Operation(_select, "the selection"),
    "change": _Operation(_change, "the change"),
}


def templated_operations() -> frozenset[str]:
    return frozenset(_OPERATIONS)


def _output_name(words: _Words) -> Name | None:
    match words.step.op:
        case op if op == "growth" or op in _KEEPS_VARIABLE:
            name, lead = words.input_name(), lead_of(words.step)
            if name is None or lead is None:
                return name
            return led_name(name, (lead,), words.vocabulary, family=words.summed_family())
        case "quotient" | "share":
            numerator = words.input_name("numerator")
            denominator = words.input_name("denominator")
            if numerator is None or denominator is None:
                return None
            numerator = words.side("numerator", numerator)
            if words.step.op == "share" and words.same_series("numerator", "denominator"):
                return numerator.led_by("share of ")
            joiner = "as a share of" if words.step.op == "share" else "per"
            return words.join(numerator, joiner, words.side("denominator", denominator))
        case "compare":
            return _difference_name(words)
        case "sum" | "join":
            left, right = words.input_name("left"), words.input_name("right")
            if left is None or right is None:
                return None
            joiner = {"sum": "plus", "join": "with"}[words.step.op]
            return words.join(words.side("left", left), joiner, words.side("right", right))
        case _:
            return None


def _difference_name(words: _Words) -> Name | None:
    left, right = words.input_name("left"), words.input_name("right")
    if left is None or right is None:
        return None
    return _difference(words, left, right) or left.led_by("difference in ")


def _difference(words: _Words, left: Name, right: Name) -> Name | None:
    """A comparison's name in subtraction order, `None` when nothing tells the sides apart."""
    left_side, right_side = words.side("left", left), words.side("right", right)
    if not words.same_variable("left", "right") and str(left_side) != str(right_side):
        return words.join(right_side, "minus", left_side)
    if (entities := words.entities_apart("left", "right")) is None:
        return None
    left_entity, right_entity = entities
    return left.followed_by(f", {right_entity} minus {left_entity}")


def ref_label(ref: StepRef, vocabulary: Vocabulary) -> str | None:
    return vocabulary.label(ref.ref) or _held(ref.label)


def _current_unit_label(side: SimpleUnit | VariableSide, vocabulary: Vocabulary) -> str | None:
    if isinstance(side, VariableSide):
        return vocabulary.label(side.stat_var)
    ref, currency = _held(side.ref), _held(side.currency)
    if ref is not None and (word := vocabulary.unit_noun(ref) or vocabulary.label(ref)):
        return word
    return CURRENCY_NOUNS.get(currency) if currency is not None else None


def unit_label(side: SimpleUnit | VariableSide, vocabulary: Vocabulary) -> str | None:
    return _current_unit_label(side, vocabulary) or _held(side.label)


def _unit_words(unit: Unit | None, vocabulary: Vocabulary) -> str | None:
    if isinstance(unit, ComposedUnit):
        numerator = unit_label(unit.numerator, vocabulary)
        denominator = unit_label(unit.denominator, vocabulary)
        return f"{numerator} per {denominator}" if numerator and denominator else None
    if unit is None or (label := unit_label(unit, vocabulary)) is None:
        return None
    basis = price_basis_words(unit)
    return label if basis is None else f"{label} in {basis}"


def price_basis_words(unit: SimpleUnit) -> str | None:
    prices = _held(unit.prices)
    if prices is None:
        return None
    year = _held(unit.base_year)
    deflated_by = _held(unit.deflation_basis)
    basis = " ".join(str(word) for word in (prices, year, deflated_by) if word is not None)
    return f"{basis} prices"


def _set_label(served: _Json, label: str | None, *, current: bool) -> bool:
    if label is None:
        return False
    served["label"] = label
    if current:
        served.pop("at_mint", None)
    return True


def _join_ref(ref: StepRef | VersionRef, served: _Json, words: _Words, path: str) -> None:
    key = ref.ref if isinstance(ref, StepRef) else ref.id
    current = words.vocabulary.label(key)
    stored = _held(ref.label)
    if _set_label(served, current or stored, current=current is not None):
        return
    if isinstance(ref, StepRef) and (kept := _kept_label(ref, words)) is not None:
        served["label"] = kept
        served["at_mint"] = True
        return
    words.gaps.append(f"{path}.label")


def _join_source(ref: StepRef, served: _Json, words: _Words, path: str) -> None:
    current, kept = _source_labels(ref, words)
    served.pop("label", None)
    served.pop("at_mint", None)
    if not _set_label(served, current or kept, current=current is not None):
        words.gaps.append(f"{path}.label")
    elif current is None:
        served["at_mint"] = True


def _join_unit(unit: Unit, served: _Json | None, words: _Words, path: str) -> None:
    if unit is None or served is None:
        return
    if isinstance(unit, ComposedUnit):
        for side_name, side in (("numerator", unit.numerator), ("denominator", unit.denominator)):
            _join_unit_side(side, served[side_name], words, f"{path}.{side_name}")
        return
    _join_unit_side(unit, served, words, path)


def _join_unit_side(
    side: SimpleUnit | VariableSide, served: _Json, words: _Words, path: str
) -> None:
    current = _current_unit_label(side, words.vocabulary)
    if not _set_label(served, current or _held(side.label), current=current is not None):
        words.gaps.append(f"{path}.label")


def _join_labels(
    step: Step, served: _Json, words: _Words, *, unit: Mapping[str, Any] | None
) -> None:
    """Join labels into every reference of a served step, naming unlabelled ones in `gaps`."""
    path = f"steps.{step.id}"
    if isinstance(step.input, VersionRef):
        _join_ref(step.input, served["input"], words, f"{path}.input")
    for role, step_input in _inputs(step).items():
        if isinstance(step_input, VersionRef):
            _join_ref(step_input, served["inputs"][role], words, f"{path}.inputs.{role}")
    if step.choice is not MISSING:
        choice = served["choice"]
        _join_source(step.choice.chosen, choice["chosen"], words, f"{path}.choice.chosen")
        for index, ref in enumerate(step.choice.others):
            _join_source(ref, choice["others"][index], words, f"{path}.choice.others.{index}")
    if step.summed is not MISSING:
        variables = served["summed"]["variables"]
        for index, ref in enumerate(step.summed.variables):
            _join_ref(ref, variables[index], words, f"{path}.summed.variables.{index}")
    if step.entity_coverage is not MISSING:
        for index, item in enumerate(step.entity_coverage):
            entity = served["entity_coverage"][index]["entity"]
            _join_ref(item.entity, entity, words, f"{path}.entity_coverage.{index}.entity")
    if unit is not None:
        served["unit"] = dict(unit)
    elif step.unit is not MISSING:
        _join_unit(step.unit, served["unit"], words, f"{path}.unit")
    if step.converted_from is not MISSING:
        _join_unit(step.converted_from, served["converted_from"], words, f"{path}.converted_from")


def step_output_names(
    steps: Sequence[Step],
    vocabulary: Vocabulary,
    *,
    join: Join = _spaced,
    families: Mapping[str, FlowFamily] | None = None,
) -> dict[str, Name]:
    """The name of what each step produces, by step id. Steps with no name are left out."""
    names: dict[str, Name] = {}
    for words in _walk(
        steps, vocabulary, grain=None, family=None, gaps=[], join=join, families=families
    ):
        if (name := _output_name(words)) is not None:
            names[words.step.id] = name
    return names


_NAMED_MEMBERS: Final = 3
_ORIGIN: Final = "origin"
_PERIOD_COLUMNS: Final = ("period", "time_period")

_TIME_WORDS: Final = {"eq": "", "ge": "from ", "le": "to ", "gt": "after ", "lt": "before "}


def names_apart(
    names: Mapping[str, str],
    *,
    steps: Sequence[Step],
    written: Mapping[str, str],
    vocabulary: Vocabulary,
    limit: int,
) -> dict[str, str]:
    """`names` with bracketed words after those that are alike, within `limit` characters."""
    by_id = {step.id: step for step in steps}
    apart = dict(names)
    alike: dict[str, list[str]] = {}
    for ref, name in names.items():
        alike.setdefault(name, []).append(ref)
    for name, refs in alike.items():
        if len(refs) < 2:
            continue
        others = {each for ref, each in apart.items() if ref not in refs}
        of = [_two_sided(written.get(ref), by_id) for ref in refs]
        for second in (False, True):
            words = _filter_words(of, by_id, vocabulary, second=second)
            made = _bracketed(name, words, limit=limit)
            if made is not None and not others & set(made):
                break
        else:
            made = []
            place = 0
            while len(made) < len(refs):
                place += 1
                [one] = _bracketed(name, [str(place)], limit=limit) or [name]
                if one not in others:
                    made.append(one)
        apart.update(zip(refs, made, strict=True))
    return apart


_ENDING: Final = re.compile(r" \([^()]*\)$|, [^,]* minus .*$")
"""What a name says at its end of the members it is narrowed to."""


def split_name(name: str) -> tuple[str, str]:
    found = _ENDING.search(name)
    return (name, "") if found is None else (name[: found.start()], name[found.start() :])


def closed_name(name: str) -> str:
    is_open = name.count("(") > name.count(")")
    return (name[: name.rindex("(")] if is_open else name).rstrip()


def cut_name(name: str, limit: int) -> str:
    """Shorten `name` before the members at its end, so no member is cut."""
    if len(name) <= limit:
        return name
    start, ending = split_name(name)
    if len(ending) > limit * 3 // 4:
        ending = ""
    return closed_name(start[: limit - len(ending)]) + ending


def _bracketed(name: str, words: Sequence[str | None], *, limit: int) -> list[str] | None:
    """`None` where a word is unknown or too long, or two names come out the same."""
    made: list[str] = []
    for word in words:
        if word is None or len(word) > limit // 2:
            return None
        end = f" ({_entity_words(word)})" if word else ""
        made.append(cut_name(name, limit - len(end)) + end)
    return made if len(set(made)) == len(made) else None


_SIDES: Final = {
    "share": ("numerator", "denominator"),
    "quotient": ("numerator", "denominator"),
    "compare": ("right", "left"),
    "sum": ("left", "right"),
}
_OTHER_SIDE_WORDS: Final = {"share": "of", "quotient": "per", "sum": "plus"}


def _two_sided(step_id: str | None, steps: Mapping[str, Step]) -> Step | None:
    step = steps.get(step_id or "")
    while step is not None and step.op not in _SIDES:
        step = steps.get(step.input) if isinstance(step.input, str) else None
    return step


def _filter_words(
    of: Sequence[Step | None], steps: Mapping[str, Step], vocabulary: Vocabulary, *, second: bool
) -> list[str | None]:
    held = [
        {} if step is None else _kept_under(_inputs(step).get(_SIDES[step.op][second]), steps)
        for step in of
    ]
    in_all = set.intersection(*(set(each) for each in held))
    words: list[str | None] = []
    for step, each in zip(of, held, strict=True):
        if step is not None and step.op == "compare":
            sides = [
                _all_words(_kept_under(_inputs(step).get(role), steps), vocabulary)
                for role in _SIDES[step.op]
            ]
            words.append(
                " minus ".join(", ".join(side or ()) for side in sides) if all(sides) else None
            )
            continue
        own = _all_words(
            {text: kept for text, kept in each.items() if text not in in_all}, vocabulary
        )
        lead = f"{_OTHER_SIDE_WORDS[step.op]} " if step is not None and second and own else ""
        words.append(None if own is None else lead + ", ".join(own))
    return words


def _kept_under(
    step_input: StepInput | None, steps: Mapping[str, Step], *, through: bool = True
) -> dict[str, object]:
    step = steps.get(step_input) if isinstance(step_input, str) else None
    if step is None:
        return {}
    if inputs := _inputs(step):
        first = inputs.get(_SIDES[step.op][0]) if through and step.op in _SIDES else None
        return _kept_under(first, steps)
    below = _kept_under(step.input if step.input is not MISSING else None, steps, through=through)
    return {**below, **{_json_text(each): each for each in _predicates(step) or ()}}


def _all_words(kept: Mapping[str, object], vocabulary: Vocabulary) -> list[str] | None:
    worded = [_kept_words(each, vocabulary) for each in kept.values()]
    known = [word for word in worded if word is not None]
    return known if len(known) == len(worded) else None


def _kept_words(predicate: object, vocabulary: Vocabulary) -> str | None:
    if not isinstance(predicate, dict):
        return None
    values, column = predicate.get("values"), predicate.get("column")
    if (
        isinstance(values, list)
        and isinstance(column, str)
        and (word := described_party(column)) is not None
    ):
        return _attribute_words(predicate, party_noun(word, None))
    if isinstance(values, list):
        labels = [
            vocabulary.label(value.removeprefix(_DCID_PREFIX)) if isinstance(value, str) else None
            for value in values
        ]
        named = [label for label in labels if label is not None]
        whole = len(named) == len(labels) and 0 < len(named) <= _NAMED_MEMBERS
        return series_text(named) if whole else None
    op, operand = predicate.get("op"), predicate.get("operand", predicate.get("value"))
    if predicate.get("column") not in _PERIOD_COLUMNS or not isinstance(op, str):
        return None
    if op not in _TIME_WORDS or not isinstance(operand, (str, int)):
        return None
    return f"{_TIME_WORDS[op]}{operand}"


_COMPOSED_JOINERS: Final = {
    "quotient": "per",
    "sum": "plus",
    "difference": "minus",
    "share": "as a share of",
}
_EQUAL_SIDES_PREFIXES: Final = {
    "quotient": "Ratio of ",
    "difference": "Difference in ",
    "share": "Share of ",
}


def composed_names(
    composed: Sequence[ComposedVariable], labels: Mapping[str, str], *, join: Join = _spaced
) -> dict[str, str]:
    """The name of each composed variable an `ops_` body stored, by bare dcid.

    A later entry reads an earlier one's joined name. Other relations have no name.
    """
    names: dict[str, str] = {}
    for entry in composed:
        joiner = _COMPOSED_JOINERS.get(entry.relation)
        if joiner is None:
            continue
        first = _side_name(entry.first, names=names, labels=labels)
        if entry.first == entry.second:
            names[entry.variable] = _EQUAL_SIDES_PREFIXES.get(entry.relation, "") + first
        else:
            second = _side_name(entry.second, names=names, labels=labels)
            names[entry.variable] = str(join(Name.of(first), joiner, Name.of(second)))
    return names


def _side_name(
    variables: Sequence[str], *, names: Mapping[str, str], labels: Mapping[str, str]
) -> str:
    return " and ".join(names.get(ref) or labels.get(ref) or ref for ref in variables)
