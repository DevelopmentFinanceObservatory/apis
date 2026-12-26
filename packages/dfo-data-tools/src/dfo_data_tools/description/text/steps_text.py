"""The sentence each step record reads as, and the name of a computed version.

`describe_steps` serves each stored step as its JSON plus `text`, one sentence worded by its
operation's template and clipped to `LONG_TEXT_MAX_LENGTH`, since a template copies posted
strings such as a source step's description. `name_computed` names what a step list computes, such as "gross ODA
disbursements per gross national income", `variable_names` names each variable its
steps write or keep, and `stored_chain` says whether its values are
stored values of its one input. `left_out_of` words what one step left out, for a
caveat that points at it. `bound_entities` lists the entities on a step's sides and those a sum
leaves out, whose labels the vocabulary must contain for a sentence to name them. All are pure and read only the
steps, the vocabulary, the stored input ids `stored_chain` is given and, for `describe_steps`,
the labels the record kept at mint.

Every noun comes from data. An input is named by the vocabulary's label of its version, then
the label stored with the step, and an earlier step by the name of what it produced. A
variable a step summed or chose, or an entity it covered, is named by the vocabulary's label,
then the label stored with the step, then the label the record kept at mint. The two
inputs of a comparison are told apart by the one role column of its `sides` (`{"left":
{"donor": "dcid:country/GBR"}, ...}`) whose entity differs between them, each named by the
vocabulary's label of its entity. A side the step itself narrows (`left_entity`,
`numerator_entity`) is named with the labels of the entities it narrows to that its words
do not state, in brackets (`_Words.side`), in every sentence and name built from that side.
Parties are named by the role wording of the roles a step's parameters group by (`numerator_by:
["recipient"]` reads "recipients"), else by what a count counts ("entities"). Periods are named
by the version's grain ("year"), else "period". Counts come from `kept`, `left_out` and the
coverage members only: "38 of 54" is the kept count plus the entities left out. A count of a
pooled role's parties stays out of that total: party totals read as group totals ("left out
1 group total"), residuals in Search's words ("25 unallocated amounts"), any other count by
the role's noun.

A reference no label names is served without one and named in `gaps`, as is an operation or a
reason the templates cannot describe. Neither raises.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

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
from dfo_data_tools.description.words.vocabulary import UNIT_PLURALS, Vocabulary, named_source
from dfo_data_tools.indexes.unit_words.currency_nouns import CURRENCY_NOUNS
from dfo_data_tools.platform.vocabulary.roles import (
    FlowFamily,
    RoleNoun,
    residual_members_text,
    role_key_axis,
)

type _Json = dict[str, Any]
"""A step record's JSON as `model_dump(mode="json")` writes it."""

type Join = Callable[[str, str, str], str]
"""Joins two sides of a name with the word between them: `(first, joiner, second)`, such as
`("gross ODA disbursements", "per", "population")`."""


def _spaced(first: str, joiner: str, second: str) -> str:
    """The two sides with the joiner between them, each separated by one space."""
    return f"{first} {joiner} {second}"


@dataclass(frozen=True, slots=True)
class DescribedSteps:
    """Steps as a description serves them.

    `served` has each step record's JSON with its labels joined and its sentence in `text`,
    or `None` when the record has no steps. `gaps` has the dotted description paths of what
    could not be worded: `steps` when there are none, `steps.<id>.op` for an operation the
    templates cannot describe, `steps.<id>.left_out.<n>.reason` for an unknown reason,
    `steps.<id>.left_out.<n>.role` for a pooled count other than a group total on a role no
    flow axis names,
    `steps.<id>.params.description` for a source pipeline step recorded without its
    description, and the `label` path of each reference no label names.
    """

    served: list[dict[str, object]] | None
    gaps: list[str]


def describe_steps(
    steps: Sequence[Step] | None,
    vocabulary: Vocabulary,
    *,
    grain: str | None = None,
    family: FlowFamily | None = None,
    evidence: Mapping[str, str] | None = None,
    families: Mapping[str, FlowFamily] | None = None,
) -> DescribedSteps:
    """Word each step and join its labels.

    Args:
        steps: the record's steps in order, or `None` when it has none.
        vocabulary: today's words.
        grain: the version's period grain ("year"), which names its periods. Without one
            they read "periods".
        family: the flow family whose role wording names the parties. Without one the
            generic wording ("providers", "recipients") applies.
        evidence: the labels the record kept at mint, by dcid, which word a step reference
            that has no label today and none stored with it, marked `at_mint`.
        families: the flow family of each version the steps retrieve, by id
            (`input_families`), which words the members a sum of its variable leaves out.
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
        families=families,
    ):
        step = words.step
        record = step.model_dump(mode="json")
        _join_labels(step, record, words)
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
    """The name of what the last step produces, worded from its inputs and operations ("gross
    ODA disbursements per gross national income"), or `None` when a step on its path has no
    name: an unknown operation, a choice at mint, or an input no label names. `families` is as
    `describe_steps`'s. A name that states members left out fits a title's length with them in
    it."""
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
    """A computed version whose values are stored values of its one input (`stored_chain`).

    `cut` is true when a step dropped rows by rank or by value, so a time series missing at a
    period still has data there. `filtered_on` lists the columns the predicates of its
    filters name other than `value`, with `""` for a predicate that names none; a filter
    on a column that does not identify a time series can drop a time series' latest row and keep its
    earlier ones, so the lead reads it as a cut (`lead_text.ComputedLead.cut`)."""

    cut: bool
    filtered_on: frozenset[str] = frozenset()


def stored_chain(steps: Sequence[Step], *, inputs: Collection[str]) -> StoredChain | None:
    """Whether `steps` keep stored values of one input, and whether they cut rows; `None`
    when they compute any other value.

    The steps qualify when the first is a `retrieve` of a `spec_` version whose record is
    stored (its id is in `inputs`), with no `summed` and no `groupby` option, and each later
    step reads the step before it and is a `filter` or a `rank` with no
    `aggregation` that is per period with a `limit`. A `rank` over the whole window states
    each value under the window's span, and one without a `limit` writes rank positions. No
    step may have `reporters_summed`. A `rank`, and a `filter` with a predicate on `value`,
    cut rows. The columns of the other predicates are `filtered_on`.
    """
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
    """The columns, other than `value`, the predicates of a `filter` name, with `""` for a
    predicate that names none. Empty for any other step."""
    if step.op != "filter":
        return set()
    predicates = _params(step).get("predicates", [])
    if not isinstance(predicates, list):
        return set()
    columns = (p.get("column") if isinstance(p, dict) else None for p in predicates)
    return {column if isinstance(column, str) else "" for column in columns} - {_VALUE}


def _cuts(step: Step) -> bool | None:
    """Whether a `filter` or `rank` that keeps stored values drops rows by rank or
    by value. `None` for a step that writes other values or a filter that cannot be read."""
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

    `operation` names the step ("the division"), `singular` and `plural` its parties
    ("recipient", "recipients"), and `reasons` each count of entities it left out with the
    phrase its sentence gives the reason ("with no gross national income figure"). `pooled`
    gives each count of a pooled role's parties it left out with its words in the step's
    sentence (14, "14 group totals"). On a rank, `unranked` counts the members of the party
    totals it left out of a role it ranks that have no rank, as a number and in words with
    their noun (5, "5 providers"), or is `None` where no total counts any;
    `undeclared_totals` counts those totals whose members are not known; and
    `unchecked_totals` counts those totals the rank left out without counting either
    (`LeftOut`).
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
) -> StepLeftOut | None:
    """What step `step_id` of `steps` left out, worded as `describe_steps` words it, or
    `None` when no step has that id."""
    for words in _walk(steps, vocabulary, grain=grain, family=family, gaps=[]):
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
    """The entries of `left_out` that count the party totals rank `step` left out of a role
    it ranks (`rank_by`): the totals whose members a ranking checks against what it ranks."""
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
    """The members of a rank's left-out totals that have no rank (`LeftOut.unranked_members`),
    as a number and counted with their role's noun (5, "5 providers"), or `None` where no
    total counts any."""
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
    """The bare dcids of the entities on `step`'s sides, in role order (`_sides`), then of
    those its `<role>_entity` parameters narrow a side to (`_bindings`), then of the members an
    aggregate leaves out (`_left_out_members`)."""
    return [
        *(dcid for side in _sides(step).values() for dcid in side.values()),
        *(dcid for binding in _bindings(step).values() for dcid in binding.values()),
        *(member for _, members in _left_out_members(step) for member in members),
    ]


def _left_out_members(step: Step) -> list[tuple[str, list[str]]]:
    """The members an aggregate leaves out by name (its `leave_out` parameter): each column, with
    the bare dcids named in it. Empty for a step that leaves none out."""
    return _named_by_column(_params(step), "leave_out") if step.op == "aggregate" else []


def _named_by_column(params: Mapping[str, object], param: str) -> list[tuple[str, list[str]]]:
    """The `{column, values}` entries of `param`: each column, with the bare dcids named in it."""
    entries = params.get(param)
    return [
        (entry["column"], [str(value).removeprefix(_DCID_PREFIX) for value in entry["values"]])
        for entry in (entries if isinstance(entries, list) else ())
        if isinstance(entry, dict)
        and isinstance(entry.get("column"), str)
        and isinstance(entry.get("values"), list)
    ]


def _core_contributors(params: Mapping[str, object]) -> list[str]:
    """The bare dcids of the members left out whose core contributions stay in the figures of the
    multilaterals a step adds, as the engine states them beside `leave_out`
    (`dfo_analysis_engine.spec.steps.CORE_CONTRIBUTORS_PARAM`)."""
    stated = params.get("core_contributors")
    return [
        str(one).removeprefix(_DCID_PREFIX) for one in (stated if isinstance(stated, list) else ())
    ]


def _without_figures(step: Step) -> list[tuple[str | None, list[str]]]:
    """The members an aggregate leaves out that its data has no row for, as the engine states them
    beside `leave_out` (`dfo_analysis_engine.run.call_steps.WITHOUT_FIGURES_PARAM`): each column,
    with the bare dcids named in it. A step stored with the names alone has them under no
    column."""
    param = "left_out_without_figures"
    stated = _params(step).get(param) if step.op == "aggregate" else None
    names = [
        one.removeprefix(_DCID_PREFIX)
        for one in (stated if isinstance(stated, list) else ())
        if isinstance(one, str)
    ]
    return [*([(None, names)] if names else []), *_named_by_column(_params(step), param)]


def _sides(step: Step) -> dict[str, dict[str, str]]:
    """`step`'s `sides` with each entity's bare dcid (`{"left": {"donor": "dcid:FRA"}}` reads
    `{"left": {"donor": "FRA"}}`). A step that records none has none."""
    if step.sides is MISSING:
        return {}
    return {
        role: {column: ref.removeprefix(_DCID_PREFIX) for column, ref in side.items()}
        for role, side in step.sides.items()
    }


_ENTITY_SUFFIX: Final = "_entity"


def _bindings(step: Step) -> dict[str, dict[str, str]]:
    """Each side `step` narrows with a `<role>_entity` parameter, by role, with each column's
    entity as a bare dcid (`{"numerator_entity": {"donor": "dcid:GBR"}}` reads `{"numerator":
    {"donor": "GBR"}}`). An empty binding narrows nothing and is left out."""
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
    evidence: Mapping[str, str] | None = None,
    families: Mapping[str, FlowFamily] | None = None,
) -> Iterator[_Words]:
    """The words of each step in order, each naming the earlier steps by what they produce,
    with step references worded from `evidence` where nothing else labels them."""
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
            evidence=evidence or {},
            families=families or {},
        )
        yield words
        earlier[step.id] = step
        if (name := _output_name(words)) is not None:
            names[step.id] = name


# Words a template reads

_KEEPS_VARIABLE: Final = frozenset({"retrieve", "select", "filter", "rank", "aggregate"})
"""The operations whose output is the variable of their input, so it carries its name."""


@dataclass(slots=True)
class _Words:
    """One step and the words around it: earlier steps' names, the period and party nouns,
    the labels the record kept at mint (`evidence`), by dcid, and the flow family of each
    version retrieved (`families`), by id."""

    step: Step
    vocabulary: Vocabulary
    names: Mapping[str, Name]
    steps: Mapping[str, Step]
    grain: str | None
    family: FlowFamily | None
    gaps: list[str]
    evidence: Mapping[str, str] = field(default_factory=dict)
    families: Mapping[str, FlowFamily] = field(default_factory=dict)

    def input_name(self, role: str | None = None) -> Name | None:
        """The name of the step's input, or of its input in `role`."""
        step_input = self.step.input if role is None else _inputs(self.step).get(role)
        if step_input is None or step_input is MISSING:
            return None
        if isinstance(step_input, str):
            return self.names.get(step_input)
        label = version_label(step_input, self.vocabulary)
        return Name.of(mid_sentence(label)) if label is not None else None

    def summed_family(self) -> FlowFamily | None:
        """The flow family of the variable the step reads, traced to the version retrieved
        through steps of one input, else the described version's own."""
        step_input = self.step.input
        while isinstance(step_input, str) and step_input in self.steps:
            step_input = self.steps[step_input].input
        if isinstance(step_input, VersionRef):
            return self.families.get(step_input.id, self.family)
        return self.family

    def variable(self, role: str) -> str | None:
        """The variable the step's input in `role` includes: the version it traces back to
        through the steps that keep a variable, else the step that made it. A sum that leaves
        members out makes another variable than the whole's. `None` when the role has no
        input."""
        step_input = _inputs(self.step).get(role)
        while isinstance(step_input, str):
            earlier = self.steps.get(step_input)
            if earlier is None or earlier.op not in _KEEPS_VARIABLE:
                break
            if _left_out_members(earlier):
                break
            if earlier.input is MISSING or earlier.input is None:
                break
            step_input = earlier.input
        if isinstance(step_input, VersionRef):
            return step_input.id
        return step_input if isinstance(step_input, str) else None

    def same_variable(self, role: str, other: str) -> bool:
        """Whether the step's inputs in two roles include one variable."""
        variable = self.variable(role)
        return variable is not None and variable == self.variable(other)

    def entities_apart(self, role: str, other: str) -> tuple[str, str] | None:
        """The labels of the entities that tell the step's inputs in two roles apart. They are
        the entities in the one role column of the two sides (`_sides`) that differs, such as
        `donor` in `{"donor": GBR, "recipient": KEN}` against `{"donor": FRA, "recipient":
        KEN}`. `None` when no column, or more than one, differs, or a value has no label."""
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
        first_label = self.vocabulary.label(first[column])
        second_label = self.vocabulary.label(second[column])
        if first_label is None or second_label is None:
            return None
        return first_label, second_label

    def narrowed_to(self, role: str, name: str) -> str | None:
        """The labels of the entities the step itself narrowed its input in `role` to that
        `name`, the words for that input, does not state (`_states`): the values of its
        `<role>_entity` parameter (`left_entity: {"donor": "dcid:FRA"}`) in column order, each
        as a bracket has it (`_entity_words`), joined by ", ". `None` when the parameter is
        absent or empty, a value has no label, or `name` states every value. An input
        retrieved for one entity has it in `sides` but binds none here.

        Whether the input's version already binds an entity is not recorded with the step, so
        the words decide: a version's label is composed from the entities it binds ("net
        disbursements from United Kingdom to Ghana"), and the step's narrowing to one of them
        adds nothing."""
        binding = _bindings(self.step).get(role)
        if binding is None:
            return None
        labels = [self.vocabulary.label(dcid) for dcid in binding.values()]
        if any(label is None for label in labels):
            return None
        unstated = [
            _entity_words(label)
            for label in labels
            if label is not None and not _states(name, label)
        ]
        return ", ".join(unstated) or None

    def side(self, role: str, name: Name) -> Name:
        """`name`, the words for the step's input in `role`, followed by the entities the step
        narrowed that input to and `name` does not state (`narrowed_to`) in brackets: "gross
        ODA disbursements (United Kingdom)". Two sides that read alike and are narrowed apart
        read apart by this, since neither states the entity that differs. Every sentence and
        name built from one side of a two-sided step reads that side by this."""
        entity = self.narrowed_to(role, str(name))
        return name.followed_by(f" ({entity})") if entity is not None else name

    def same_series(self, role: str, other: str) -> bool:
        """Whether the step's inputs in two roles are one observation group: one variable (`same_variable`)
        that the step narrows alike on both sides, or on neither."""
        bindings = _bindings(self.step)
        return self.same_variable(role, other) and bindings.get(role) == bindings.get(other)

    def input_words(self, role: str | None = None) -> Name:
        """The input's name, else the id it is stored under."""
        if (name := self.input_name(role)) is not None:
            return name
        step_input = self.step.input if role is None else _inputs(self.step).get(role)
        if isinstance(step_input, VersionRef):
            return Name.of(step_input.id)
        if isinstance(step_input, str):
            return Name.of(f"the result of step {step_input}")
        return Name.of("its input")

    def period(self, count: int = 1) -> str:
        noun = self.grain or "period"
        return noun if count == 1 else f"{noun}s"

    def entities(self, count: int = 2) -> str:
        """The noun for the step's parties: the plural of the one role its parameters group
        by, else "entities"."""
        params = _params(self.step)
        roles = {
            role
            for key, value in params.items()
            if (key == "by" or key.endswith("_by")) and isinstance(value, list)
            for role in value
            if isinstance(role, str)
        }
        axes = {role_key_axis(role) for role in roles}
        if len(axes) == 1 and (axis := axes.pop()) is not None:
            noun = self.vocabulary.roles(self.family).noun(axis)
            return noun.singular if count == 1 else noun.plural
        return "entity" if count == 1 else "entities"

    def role_noun(self, role: str) -> RoleNoun | None:
        """The wording of a graph role's parties ("providers"), or `None` for a role no flow
        axis names."""
        axis = role_key_axis(role)
        return self.vocabulary.roles(self.family).noun(axis) if axis is not None else None

    def pooled_parties(self, role: str) -> tuple[str, str]:
        """The singular and plural of a pooled role's parties: the role's noun, else
        "party"."""
        noun = self.role_noun(role)
        return (noun.singular, noun.plural) if noun is not None else ("party", "parties")


def _states(words: str, label: str) -> bool:
    """Whether `words` name the entity `label` labels: the label stands in them whole, in any
    case, between word boundaries, so "DAC countries" stands in "from DAC countries" and not
    in "from non-DAC countries"."""
    return re.search(rf"(?<![\w-]){re.escape(label)}(?![\w-])", words, re.IGNORECASE) is not None


_NESTED_BRACKETS: Final = str.maketrans("()", "[]")


def _entity_words(label: str) -> str:
    """An entity's label as a side's brackets name it: its words, with any round brackets
    replaced by square brackets, so one round bracket never sits in another ("non-DAC countries
    (DAC)" reads "non-DAC countries [DAC]")."""
    return label.translate(_NESTED_BRACKETS)


def version_label(version: VersionRef, vocabulary: Vocabulary) -> str | None:
    """A version's label: the vocabulary's, else the one stored with the step."""
    return vocabulary.label(version.id) or _held(version.label)


def _inputs(step: Step) -> Mapping[str, StepInput]:
    return step.inputs if step.inputs is not MISSING else {}


def _params(step: Step) -> Mapping[str, object]:
    return step.params if step.params is not MISSING else {}


def _held[T](value: T | MISSING) -> T | None:
    return None if value is MISSING else value


def mid_sentence(label: str) -> str:
    """`label` as it reads inside a sentence: its first word lowered when it is plain Title
    Case ("Gross ODA disbursements" reads "gross ODA disbursements"). An acronym or a
    mixed-case word stays."""
    first, space, rest = label.partition(" ")
    if len(first) > 1 and first[0].isupper() and first[1:].islower():
        return f"{first.lower()}{space}{rest}"
    return label


_UNIT_SINGULARS: Final = {plural: singular for singular, plural in UNIT_PLURALS.items()}


def plural_label(label: str) -> str:
    """A unit label's plural, for the number before it: a label whose whole text is a
    singular noun of `UNIT_PLURALS`, matched in any case, takes its plural in the label's
    case ("year" gives "years", "Year" "Years", "YEAR" "YEARS"). Any other label stays as
    written ("people", "kg", "tonnes CO2 equivalent")."""
    plural = UNIT_PLURALS.get(label.lower())
    if plural is None:
        return label
    if label.isupper():
        return plural.upper()
    if label[0].isupper():
        return plural.capitalize()
    return plural


def singular_label(label: str) -> str:
    """A unit label's singular, for the number 1 before it: a label whose whole text is a
    plural noun of `UNIT_PLURALS`, matched in any case, takes its singular in the label's
    case ("people" gives "person", "Years" "Year"). Any other label stays as written."""
    singular = _UNIT_SINGULARS.get(label.lower())
    if singular is None:
        return label
    if label.isupper():
        return singular.upper()
    if label[0].isupper():
        return singular.capitalize()
    return singular


def counted(count: int, singular: str, plural: str) -> str:
    """ "1 value", "2 values"."""
    return f"{count} {singular if count == 1 else plural}"


def series_text(items: Sequence[str]) -> str:
    """ "a", "a and b", "a, b and c"."""
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


# What a step kept and left out


def _kept_and_left(words: _Words) -> list[str]:
    """The clauses that say what a step kept and what data gaps it left out, by count."""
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
    """How many kept entities have fewer periods than the window: from `kept`, else from a
    rank's entity coverage. `None` when no count says so, or none falls short."""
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
    """How many entities each period's total covers, when the step records it."""
    coverage = words.step.period_coverage
    if coverage is MISSING or not coverage:
        return None
    low = min(item.entities for item in coverage)
    high = max(item.entities for item in coverage)
    span = f"{low}" if low == high else f"{low} to {high}"
    return f"each {words.period()}'s total covers {span} {words.entities(high)}"


def _left_out_clause(words: _Words, gaps: Sequence[tuple[int, LeftOut]], *, implicit: bool) -> str:
    """One kind of count left out: "16 left out, 9 with no ..., 5 ... and 2 ...", or with one
    reason "25 left out with no value in 2015 or 2024"."""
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
    """The parties of one pooled role left out, each count worded by `_pooled_parties_text`:
    "left out 14 group totals and 25 unallocated amounts". A count the role's noun words, on a
    role no flow axis names, reads "parties", with a gap."""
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
    """One count of a pooled role's parties left out: party totals as "14 group totals", the
    noun dfo-ai's get_data lead gives them, residuals in the words Search gives them, "25
    unallocated amounts" on the destination axis and "1 unspecified creditor" on the origin
    axis (`dfo_data_tools.platform.vocabulary.roles.residual_members_text`), and any other count by the role's noun
    with its reason."""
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
    """Why a count was left out, as a phrase that follows the count."""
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


# One template per operation in the `spec-kit` repository's `operations.json`


def _retrieve(words: _Words) -> str:
    return _sentence(f"Retrieved {words.input_words()}", words)


def _both_report(words: _Words) -> str:
    return f"for each {words.period()} both report"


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
    numerator = words.side("numerator", words.input_words("numerator"))
    if words.same_series("numerator", "denominator"):
        head = f"Took each {words.entities(1)}'s share of the total of {numerator}"
        return _sentence(f"{head} for each {words.period()}", words)
    denominator = words.side("denominator", words.input_words("denominator"))
    head = f"Took {numerator} as a share of {denominator}"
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
    head = f"Ranked {words.entities()} by {words.input_words()}"
    limit = params.get("limit")
    if isinstance(limit, int) and not isinstance(limit, bool):
        end = "bottom" if params.get("order") == "ascending" else "top"
        head += f", keeping the {end} {limit}"
    return _sentence(head, words)


_NAMED_LEFT_OUT: Final = 8
"""The most members a sentence on what a sum left out names, the others counted."""


_NAMED_IN_NOTES: Final = 3
"""The most members `left_out_texts` names, so its notes come within a short message."""


def _aggregate(words: _Words) -> str:
    members = [member for _, named in _left_out_members(words.step) for member in named]
    head = f"Aggregated {words.input_words()}, skipping absent values"
    if not members:
        return _sentence(head, words)
    for member in members:
        if words.vocabulary.label(member) is None:
            words.gaps.append(f"steps.{words.step.id}.params.leave_out.{member}.label")
    names = _capped_labels(members, words.vocabulary, cap=_NAMED_LEFT_OUT)
    head += f" and leaving out {names}"
    return " ".join([_sentence(head, words), *_own_notes(words)])


def _own_notes(words: _Words) -> list[str]:
    """The notes on the members the step's own `leave_out` names."""
    kept = words.step.kept if words.step.kept is not MISSING else {}
    return _left_out_notes(words, _params(words.step), kept, _without_figures(words.step))


def _notes_before(words: _Words) -> list[str]:
    """For each side of the step whose result drops a column an earlier step listed without
    named members, who they are and what the step still adds of them
    (`dfo_analysis_engine.spec.steps.LEFT_OUT_BEFORE_PARAM`)."""
    entries = _params(words.step).get("left_out_before")
    texts: list[str] = []
    for entry in entries if isinstance(entries, list) else ():
        kept = entry.get("kept", {})
        members = [one for _, named in _named_by_column(entry, "leave_out") for one in named]
        names = _capped_labels(members, words.vocabulary, cap=_NAMED_IN_NOTES)
        texts.append(
            " ".join(
                [
                    f"Left out before this step: {names}.",
                    *_left_out_notes(words, entry, kept, [], own=False),
                ]
            )
        )
    return list(dict.fromkeys(texts))


def _capped_labels(members: Sequence[str], vocabulary: Vocabulary, *, cap: int) -> str:
    """The labels of the first `cap` of `members`, each else its dcid, with the others
    counted."""
    names = [vocabulary.label(member) or member for member in members[:cap]]
    if (others := len(members) - cap) > 0:
        names.append(counted(others, "other", "others"))
    return series_text(names)


def _omissions(
    step: Step, vocabulary: Vocabulary, *, family: FlowFamily | None
) -> tuple[Omission, ...]:
    """The words for the members `step` leaves out of its sum, a column each: "from providers
    other than United Kingdom". On a column no flow axis names, and for a variable of no known
    `family`, they read "excluding health"."""
    omissions: list[Omission] = []
    for column, members in _left_out_members(step):
        axis = role_key_axis(column) if family is not None else None
        noun = vocabulary.roles(family).noun(axis) if axis is not None else None
        joiner = f"{noun.preposition} {noun.plural} other than" if noun else "excluding"

        def words(named: int, *, joiner: str = joiner, members: list[str] = members) -> str:
            return f"{joiner} {_capped_labels(members, vocabulary, cap=named)}"

        omissions.append(Omission(words=words, count=len(members)))
    return tuple(omissions)


def without_left_out(name: Name, omissions: Sequence[Omission]) -> Name:
    """`name` followed by each of `omissions`: "gross ODA disbursements from providers other than
    United Kingdom". The words hold whatever parties `name` already states."""
    for omission in omissions:
        name = name.without(omission)
    return name


def input_families(inputs: Sequence[DescriptionRecord]) -> dict[str, FlowFamily]:
    """The flow family of each version of `inputs` whose variables belong to one, by id."""
    return {
        held.id: held.variables.family
        for held in inputs
        if held.variables is not None and held.variables.family is not None
    }


def left_out_texts(
    steps: Sequence[Step],
    vocabulary: Vocabulary,
    *,
    grain: str | None,
    families: Mapping[str, FlowFamily],
) -> list[str]:
    """For each sum of `steps` that leaves members out, or reads a list an earlier one made and
    drops the column the list lacks them in, in order, who is left out and the notes
    its method text states (`_left_out_notes`), as text that stands without that sentence. It
    names up to three members of the sum and counts the others. A sum with no note has none.
    `grain` and `families` are as `describe_steps` takes them."""
    texts: list[str] = []
    for words in _walk(steps, vocabulary, grain=grain, family=None, gaps=[], families=families):
        members = [member for _, named in _left_out_members(words.step) for member in named]
        if members and (notes := _own_notes(words)):
            names = _capped_labels(members, vocabulary, cap=_NAMED_IN_NOTES)
            texts.append(" ".join([f"Left out of this sum: {names}.", *notes]))
        texts.extend(_notes_before(words))
    return texts


def _left_out_notes(
    words: _Words,
    params: Mapping[str, object],
    kept: Mapping[str, int],
    absent: Sequence[tuple[str | None, list[str]]],
    *,
    own: bool = True,
) -> list[str]:
    """What a reader must know of a sum without the members the `leave_out` of `params` names,
    `absent` of them with no figures, from the counts `kept` of its step
    (`dfo_analysis_engine.run.call_steps`), what changes how the figure reads first: the
    amounts that still are or may include a member's, the names with no figures in the data read,
    which is no statement that they gave nothing, the periods another has no figure in, the
    groups with no row, then groups read by their current members and the names the data has the
    members under. A noun or a fact of one flow family is stated only where the summed variable
    belongs to it (`_Words.summed_family`). On a column the sum groups by, each row that stays is
    its own member's figure, so what may include a left-out member's is said of the others alone.
    `own` is whether the step is the sum that leaves them out, and not a later one of any verb."""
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
        notes.append(
            "Core contributions to multilateral organisations from what was left out stay in "
            "those organisations' figures."
            if len(contributors) == named
            else "Core contributions to multilateral organisations stay in those organisations' "
            "figures for these of the members left out: "
            f"{_capped_labels(contributors, words.vocabulary, cap=_NAMED_IN_NOTES)}."
        )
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
            words.vocabulary.axis_name(column.removeprefix(_DCID_PREFIX)) or "code"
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
        names = _capped_labels(members, words.vocabulary, cap=_NAMED_IN_NOTES)
        noun = _column_noun(column, words, family) if several and column is not None else None
        under = " ".join([*([noun] if noun else []), "name" if len(members) == 1 else "names"])
        notes.append(f"The data read here has no figures under the {under} {names}.")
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
    """What a member of `column` is called: "recipient", "sector"."""
    if (axis := role_key_axis(column)) is not None:
        return words.vocabulary.roles(family).noun(axis).singular
    return words.vocabulary.axis_name(column.removeprefix(_DCID_PREFIX).removeprefix("stat_var_"))


_COMPARISONS: Final[Mapping[str, str]] = {
    "gt": "above",
    "ge": "at or above",
    "lt": "below",
    "le": "at or below",
    "eq": "equal to",
    "ne": "other than",
}


def _predicate(predicate: object) -> str | None:
    if not isinstance(predicate, dict):
        return None
    column, op, operand = predicate.get("column"), predicate.get("op"), predicate.get("operand")
    comparison = _COMPARISONS.get(op) if isinstance(op, str) else None
    if not isinstance(column, str) or comparison is None or isinstance(operand, (dict, list)):
        return None
    if column == "value":
        return f"{comparison} {operand}"
    return f"where {column} is {comparison} {operand}"


def _filter(words: _Words) -> str:
    predicates = _params(words.step).get("predicates")
    head = f"Kept the values of {words.input_words()}"
    if isinstance(predicates, list) and predicates:
        worded = [_predicate(predicate) for predicate in predicates]
        if all(phrase is not None for phrase in worded):
            head += " " + series_text([phrase for phrase in worded if phrase is not None])
        else:
            head += f" that meet {counted(len(predicates), 'condition', 'conditions')}"
    return _sentence(head, words)


def _compare(words: _Words) -> str:
    """A comparison reads as its name (`_difference`), from its inputs' names, else the ids
    they are stored under. One variable with nothing to tell its sides apart reads as the
    difference between two observation groups for that variable."""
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
    """The label the record kept at mint for a step reference, which words it when it has no
    label today and none stored with it."""
    return words.evidence.get(ref.ref)


def _source_words(ref: StepRef, words: _Words) -> str:
    """A source's label, or words saying it has none."""
    current, kept = _source_labels(ref, words)
    return current or kept or "an unnamed source"


def _source_labels(ref: StepRef, words: _Words) -> tuple[str | None, str | None]:
    """A source's label today, and the one stored with the step or kept by its record, each
    `None` where it does not name the source (`named_source`)."""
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
"""How many summed variables a sentence names before counting the rest."""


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


# The words a `state_unit` step names the measure by, keyed by the `statType` the unit was
# stated for (`dfo_data_tools.materialise.frames.stated_unit`).
_STAT_TYPE_WORDS: Final[Mapping[str, str]] = {"growthRate": "growth rate"}


def _state_unit(words: _Words) -> str:
    """The unit the mint stated where the source states none, and the kind of measure that
    fixes it: "Stated the unit as per cent, which the source leaves unstated for this growth
    rate"."""
    step = words.step
    held = _held(step.unit)
    # The mint stores the words it states the unit in (`dfo_data_tools.materialise.frames.stated_unit`), which read
    # better than the graph's label of the unit's dcid.
    stored = _held(held.label) if isinstance(held, SimpleUnit) else None
    unit = stored or _unit_words(held, words.vocabulary)
    if unit is None:
        return _sentence("Stated a unit the source leaves unstated", words)
    stat_type = _params(step).get("stat_type")
    measure = _STAT_TYPE_WORDS.get(stat_type) if isinstance(stat_type, str) else None
    head = f"Stated the unit as {unit}, which the source leaves unstated"
    return _sentence(head if measure is None else f"{head} for this {measure}", words)


def _continue_series(words: _Words) -> str:
    """The values read as estimated: the operation continues an observation group only with a method
    `dfo_data_tools.indexes.source_facts.method_status` classes as estimated, so the sentence takes the word from the
    operation and leaves the method's code in `params`."""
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
    """A source pipeline step reads as its description as recorded. Without one it reads as
    its title, with a gap."""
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
            head += f", {start} to {end}"
    return _sentence(head, words)


_CHANGE_NOUNS: Final = {"difference": "difference", "percent_change": "percent change"}


def _change(words: _Words) -> str:
    """A stat card's change: its derivation, in what it drew, between its two basis
    periods."""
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
    """How a step of one operation reads: its sentence, and how a caveat names it."""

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
"""The sentence template and noun of each operation `spec-kit` lists."""


def templated_operations() -> frozenset[str]:
    """The operations a sentence template words."""
    return frozenset(_OPERATIONS)


# What each step produces


def _output_name(words: _Words) -> Name | None:
    """The name of what a step produces, from its inputs' names and its operation."""
    match words.step.op:
        case op if op in _KEEPS_VARIABLE:
            name = words.input_name()
            if name is None:
                return None
            return without_left_out(
                name, _omissions(words.step, words.vocabulary, family=words.summed_family())
            )
        case "growth":
            name = words.input_name()
            return name.led_by("change in ") if name is not None else None
        case "quotient" | "share":
            numerator = words.input_name("numerator")
            denominator = words.input_name("denominator")
            if numerator is None or denominator is None:
                return None
            numerator = words.side("numerator", numerator)
            if words.step.op == "share" and words.same_series("numerator", "denominator"):
                return numerator.led_by("share of ")
            joiner = "as a share of" if words.step.op == "share" else "per"
            return numerator.joined(joiner, words.side("denominator", denominator))
        case "compare":
            return _difference_name(words)
        case "sum" | "join":
            left, right = words.input_name("left"), words.input_name("right")
            if left is None or right is None:
                return None
            joiner = {"sum": "plus", "join": "with"}[words.step.op]
            return words.side("left", left).joined(joiner, words.side("right", right))
        case _:
            return None


def _difference_name(words: _Words) -> Name | None:
    """A comparison's output (`_difference`), else "difference in <variable>". `None` when an
    input has no name."""
    left, right = words.input_name("left"), words.input_name("right")
    if left is None or right is None:
        return None
    return _difference(words, left, right) or left.led_by("difference in ")


def _difference(words: _Words, left: Name, right: Name) -> Name | None:
    """A comparison's output in the order it subtracts, from the words `left` and `right`
    for its inputs. Each side reads as its words, followed by the entity the step itself
    narrowed it to (`_Words.side`): "gross ODA disbursements (France)". Two
    versions whose sides read differently give "<right> minus <left>". One version, or two
    whose sides read alike, give "<variable>, <right entity> minus <left entity>" when one role
    column indicates the sides apart (`entities_apart`). `None` when nothing tells them apart."""
    left_side, right_side = words.side("left", left), words.side("right", right)
    if not words.same_variable("left", "right") and str(left_side) != str(right_side):
        return right_side.joined("minus", left_side)
    if (entities := words.entities_apart("left", "right")) is None:
        return None
    left_entity, right_entity = entities
    return left.followed_by(f", {right_entity} minus {left_entity}")


# Labels


def ref_label(ref: StepRef, vocabulary: Vocabulary) -> str | None:
    """A reference's label: the vocabulary's, else the one stored with the step."""
    return vocabulary.label(ref.ref) or _held(ref.label)


def _current_unit_label(side: SimpleUnit | VariableSide, vocabulary: Vocabulary) -> str | None:
    """Today's words for a unit side: a variable's label; for a unit, the currency noun of its
    dcid, then the vocabulary's label of its dcid, then the noun of its currency code."""
    if isinstance(side, VariableSide):
        return vocabulary.label(side.stat_var)
    ref, currency = _held(side.ref), _held(side.currency)
    if ref is not None and (word := vocabulary.unit_noun(ref) or vocabulary.label(ref)):
        return word
    return CURRENCY_NOUNS.get(currency) if currency is not None else None


def unit_label(side: SimpleUnit | VariableSide, vocabulary: Vocabulary) -> str | None:
    """A unit side's words: today's, else the label stored with the step."""
    return _current_unit_label(side, vocabulary) or _held(side.label)


def _unit_words(unit: Unit | None, vocabulary: Vocabulary) -> str | None:
    """A unit as a sentence names it: "US dollars in constant 2023 prices", or
    `"Nigerian naira in constant 2024 donor prices"` for a converted unit."""
    if isinstance(unit, ComposedUnit):
        numerator = unit_label(unit.numerator, vocabulary)
        denominator = unit_label(unit.denominator, vocabulary)
        return f"{numerator} per {denominator}" if numerator and denominator else None
    if unit is None or (label := unit_label(unit, vocabulary)) is None:
        return None
    basis = price_basis_words(unit)
    return label if basis is None else f"{label} in {basis}"


def price_basis_words(unit: SimpleUnit) -> str | None:
    """The price basis a unit states: "constant 2023 prices", `"constant 2024 donor prices"`
    for a conversion that names whose prices deflated it, or "current prices". `None` when
    the unit states none."""
    prices = _held(unit.prices)
    if prices is None:
        return None
    year = _held(unit.base_year)
    deflated_by = _held(unit.deflation_basis)
    basis = " ".join(str(word) for word in (prices, year, deflated_by) if word is not None)
    return f"{basis} prices"


def _set_label(served: _Json, label: str | None, *, current: bool) -> bool:
    """Write `label` into a served reference. A current label drops `at_mint`. A stored one
    keeps it. Returns whether a label was found."""
    if label is None:
        return False
    served["label"] = label
    if current:
        served.pop("at_mint", None)
    return True


def _join_ref(ref: StepRef | VersionRef, served: _Json, words: _Words, path: str) -> None:
    """Join today's label, else the one stored with `ref`, else for a step reference the label
    its record kept at mint (`_kept_label`), marked `at_mint`, into the served `ref`, or name
    its `label` path in `gaps`."""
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
    """As `_join_ref`, for a source, whose dcid is no label of it (`_source_labels`)."""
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


def _join_labels(step: Step, served: _Json, words: _Words) -> None:
    """Join today's label, else the stored one, into every reference a served step includes,
    and name each reference left without one in `gaps`."""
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
    if step.unit is not MISSING:
        _join_unit(step.unit, served["unit"], words, f"{path}.unit")
    if step.converted_from is not MISSING:
        _join_unit(step.converted_from, served["converted_from"], words, f"{path}.converted_from")


# Names of the variables a computed version writes


@dataclass(frozen=True, slots=True)
class VariableNames:
    """The variables a step list names (`variable_names`): the name of each one its steps `made`,
    by bare dcid, and each one the last step's rows have as it was `read` from a version, by
    bare dcid, with the omissions that follow its own label."""

    made: dict[str, Name]
    read: list[tuple[str, tuple[Omission, ...]]]


@dataclass(frozen=True, slots=True)
class _Held:
    """A variable a step's rows have: its bare dcid, whether a step made it, the flow family of
    the one version it comes from, and what the sums since then left out of it."""

    variable: str
    made: bool
    family: FlowFamily | None
    omissions: tuple[Omission, ...] = ()


def variable_names(
    steps: Sequence[Step], vocabulary: Vocabulary, *, inputs: Sequence[DescriptionRecord]
) -> VariableNames:
    """The names of the variables `steps` write and keep, in parts, for the caller to fit
    (`Name.within`).

    A step with a `stat_var` makes that variable, named by its output as `name_computed` words
    the last one. Any other step keeps the variables of what it reads, and an aggregate adds the
    members it leaves out, worded by the flow family of the version of `inputs` the variable
    comes from. A variable read from a version is the one that version resolved to, or the
    version's own id for one summed over several, whose cells name its definition. A made
    variable's name ends with what the last step's rows leave out of it. One whose output has no
    name is left out."""
    families = input_families(inputs)
    resolved = {
        held.id: held.variables.variable
        for held in inputs
        if held.variables is not None and held.variables.variable is not None
    }
    made: dict[str, Name] = {}
    held: dict[str, list[_Held]] = {}
    rows: list[_Held] = []
    for words in _walk(steps, vocabulary, grain=None, family=None, gaps=[], families=families):
        step = words.step
        if step.stat_var is not MISSING:
            if (name := _output_name(words)) is not None:
                made[step.stat_var] = name
            rows = [_Held(step.stat_var, made=True, family=words.summed_family())]
        else:
            rows = []
            for source in [step.input] if step.input is not MISSING else _inputs(step).values():
                if isinstance(source, VersionRef):
                    variable = resolved.get(source.id, source.id)
                    kept = [_Held(variable, made=False, family=families.get(source.id))]
                else:
                    kept = held.get(source, [])
                rows += [
                    replace(
                        one,
                        omissions=one.omissions + _omissions(step, vocabulary, family=one.family),
                    )
                    for one in kept
                ]
        held[step.id] = rows
    # Both sides of a join leave the same members out of a variable they share.
    ends = {one.variable: one.omissions for one in rows if one.made}
    return VariableNames(
        made={
            variable: without_left_out(name, ends.get(variable, ()))
            for variable, name in made.items()
        },
        read=[(one.variable, one.omissions) for one in rows if not one.made],
    )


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
    """The name of each composed variable an `ops_` body stored, by bare dcid, worded from its
    sides: `<first> per <second>` for a quotient, `<first> plus <second>` for a sum,
    `<first> minus <second>` for a difference, and `<first> as a share of <second>` for a
    share. With equal sides a quotient reads `Ratio of <side>`, a difference
    `Difference in <side>`, a share `Share of <side>` and a sum `<side>`.

    A side reads as its variables' names joined by " and ": an earlier entry's name, else its
    label in `labels` (by bare dcid), else its dcid. `join` joins two unequal sides, and a
    later entry reads an earlier entry's name as joined. A relation outside those four has no
    name."""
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
            names[entry.variable] = join(first, joiner, second)
    return names


def _side_name(
    variables: Sequence[str], *, names: Mapping[str, str], labels: Mapping[str, str]
) -> str:
    return " and ".join(names.get(ref) or labels.get(ref) or ref for ref in variables)
