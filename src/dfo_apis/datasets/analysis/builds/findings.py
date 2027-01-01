"""The cautions that a build of a derived version states to its reader, one class for each.

A `Finding` holds facts, the members its sentence names (`refs`), how it is worded (`stated`) and
what the version stores of it for a rule to read (`facts`). `OWN_CHECKS` says, for each kind, when
the check of a calculation covers the same caution of an input. The input's caution is then left
out. The build collects its findings in the order in which a reader gets them, reads the names of
all their members once, and words them once (`worded`). The version stores the warnings, and what
each states as data (`stored_facts.Caution`).

To add a caution, add a `FindingKind`, a class here and an entry in the list of `findings_of_run`.
The function that finds it in an evaluation stands beside its class.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal, cast

from dfo_frame_grammar.grammar import UnitCell, unit_cell_to_json

from dfo_analysis_engine.definition import lines as line_rules
from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.definition.periods import PERIOD, years_operation
from dfo_analysis_engine.kernel.memberships import CountedTwice, CoveringAmount
from dfo_analysis_engine.kernel.party_totals import TotalGap, widest_gap
from dfo_analysis_engine.run.amounts import covering_amount
from dfo_analysis_engine.run.evaluate import DropReason, EvaluatedStep, Evaluation, KeyPairs
from dfo_analysis_engine.run.one_year import OneYearGroup, OneYearMembers
from dfo_analysis_engine.verbs.leave_out import LeavingOut
from dfo_apis.datasets.analysis.builds import reader_words
from dfo_apis.datasets.analysis.builds.absent_codes import AbsentCodes
from dfo_apis.datasets.analysis.builds.measure_changes import (
    MEASURES_MIXED,
    MeasuresMixed,
    measures_params,
)
from dfo_apis.datasets.analysis.builds.reader_words import Sides, listed
from dfo_apis.datasets.analysis.builds.shared_series import (
    Asked,
    Fault,
    SeriesCheck,
    SeriesWords,
    cause_of,
    fault_stated,
    of_places,
    series_faults,
    several_series,
    step_of,
    unmade_checks,
)
from dfo_apis.datasets.analysis.builds.tree import step_names, steps_running
from dfo_apis.datasets.serving.builds.facts import CODES_WITHOUT_DATA, unit_text
from dfo_apis.datasets.serving.builds.native_units import NativeBasis, stated_unit
from dfo_apis.datasets.serving.operations.amounts_check import stored_fault
from dfo_apis.datasets.shared_amounts import (
    AMOUNTS_OVERLAP,
    AMOUNTS_OVERLAP_SEVERITY,
    base_year_unchecked_message,
    inputs_unchecked_message,
    own_figure_message,
    places_overlap_message,
    series_unchecked_message,
    share_unchecked_message,
    total_gap_message,
    years_unchecked_message,
)
from dfo_apis.datasets.versions.manifests.description_facts import unit_from_cell
from dfo_apis.datasets.versions.manifests.version_descriptions import release_vocabulary
from dfo_apis.datasets.wire.warnings import (
    CURRENCY_NOT_YET_SHARED,
    CURRENCY_NOT_YET_SHARED_SEVERITY,
    DATASETS_WARNING_CATALOGUE,
    PLACES_OR_DONORS_OVERLAP,
    REPORTERS_SUMMED,
    UNIT_NOT_AS_STATED,
    UNIT_NOT_AS_STATED_SEVERITY,
    currency_not_yet_shared_message,
    reporters_summed_message,
)
from dfo_apis.stores.database.stored_facts import Caution, FindingFacts, FindingKind, ZeroFacts
from dfo_data_tools.description.records.steps import SimpleUnit
from dfo_data_tools.description.text.lead_text import value_words
from dfo_data_tools.description.text.steps_text import mid_sentence
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import ANY_AXIS, PartyRow
from dfo_data_tools.materialise.vocabulary.named_members import (
    MAX_NAMED_MEMBERS,
    key_params,
    labelled,
    newer_period_warning,
)

type OwnCheck = Literal["never", "always", "codes", "measures"]
"""When a calculation's own check covers a caution of an input: `always`, `never`, `codes` where it
could check the codes that its sums over the input add up, or `measures` where it could check the
measures of the input's rows."""

type Stated = tuple[str, Mapping[str, object] | None]
"""The sentence of a finding, and the `params` of its warning."""


@dataclass(frozen=True, kw_only=True)
class Words:
    """What the sentences of a build call things: `fields` has the names that the graph gives, by
    id, and `series` what a reader calls the inputs and their series."""

    fields: Mapping[str, Mapping[str, str]]
    series: SeriesWords

    @property
    def sides(self) -> Sides:
        return self.series.sides

    @property
    def codes(self) -> CodeIndex:
        return self.series.codes

    def node(self, ref: str) -> dict[str, str]:
        return labelled(ref, self.fields)

    def member(self, ref: str) -> dict[str, str]:
        """`ref` by the label of the code it is, or as `node` names it."""
        row = self.codes.code_by_dcid(ref)
        return self.node(ref) if row is None else {"id": ref, "label": row.label}


@dataclass(frozen=True)
class Finding(ABC):
    """A finding, with the `code` and the `severity` of its warning."""

    code: ClassVar[str]
    kind: ClassVar[FindingKind]
    severity: ClassVar[str] = "warn"

    @property
    def refs(self) -> Sequence[str]:
        """The members whose names `stated` needs."""
        return ()

    @property
    def facts(self) -> FindingFacts:
        """The finding as the version stores it."""
        return FindingFacts(kind=self.kind)

    @abstractmethod
    def stated(self, words: Words) -> Stated: ...

    def caution(self, words: Words) -> Caution:
        detail, params = self.stated(words)
        warning = {"code": self.code, "severity": self.severity, "detail": detail}
        return Caution({**warning, **({"params": params} if params else {})}, self.facts)


@dataclass(frozen=True)
class StoredFault(Finding):
    """A stored version, built again, has the fault `cause` that refuses a new calculation."""

    cause: str
    code = UNIT_NOT_AS_STATED
    kind = FindingKind.STORED_FAULT
    severity = UNIT_NOT_AS_STATED_SEVERITY

    @property
    def facts(self) -> FindingFacts:
        return stored_fault(self.cause).finding

    def stated(self, words: Words) -> Stated:
        return stored_fault(self.cause).warning["detail"], None


@dataclass(frozen=True)
class NoRows(Finding):
    """The steps leave no row, as a filter on a name where the column has ids does."""

    code = "empty_result"
    kind = FindingKind.CODED

    def stated(self, words: Words) -> Stated:
        return "The calculation has no rows: no data meet the conditions of its steps.", None


@dataclass(frozen=True)
class BaseYearNotChecked(Finding):
    """The base year of the series combined at `places` cannot be checked
    (`base_years.places_unchecked`). `two_series` says whether the series are two or more than
    two."""

    places: tuple[str, ...]
    two_series: bool
    code = AMOUNTS_OVERLAP
    kind = FindingKind.BASE_YEAR_NOT_CHECKED
    severity = AMOUNTS_OVERLAP_SEVERITY

    @property
    def refs(self) -> Sequence[str]:
        return self.places

    @property
    def facts(self) -> FindingFacts:
        return FindingFacts(kind=self.kind, places=self.places)

    def stated(self, words: Words) -> Stated:
        names = sorted(words.node(place)["label"] for place in self.places)
        return base_year_unchecked_message(listed(names), two_series=self.two_series), None


@dataclass(frozen=True)
class BeforeTheEuro(Finding):
    """Euro amounts for years before a place used the euro are taken together with others. `until`
    has the last such year of each place (`currency_years.last_years_before`)."""

    until: Mapping[str, int]
    code = CURRENCY_NOT_YET_SHARED
    kind = FindingKind.CURRENCY_NOT_YET_SHARED
    severity = CURRENCY_NOT_YET_SHARED_SEVERITY

    @property
    def refs(self) -> Sequence[str]:
        return [*self.until]

    def stated(self, words: Words) -> Stated:
        places = [{**words.node(place), "until": year} for place, year in self.until.items()]
        named = sorted(f"{each['label']} (until {each['until']})" for each in places)
        return currency_not_yet_shared_message(listed(named)), {"places": places}


@dataclass(frozen=True)
class SeriesFault(Finding):
    """The step `step` counts, or may count, the amounts of its series twice. Its sentence needs the
    same names as a refusal of the same `fault` (`shared_series.named_refs`)."""

    fault: Fault
    step: str
    code = AMOUNTS_OVERLAP
    kind = FindingKind.SERIES_FAULT
    severity = AMOUNTS_OVERLAP_SEVERITY

    @property
    def facts(self) -> FindingFacts:
        cause = cause_of(self.fault).value if self.fault.certain else None
        return FindingFacts(kind=self.kind, cause=cause)

    def stated(self, words: Words) -> Stated:
        return fault_stated(self.fault, step=self.step, words=words.series)


@dataclass(frozen=True)
class SeriesNotChecked(Finding):
    """The check `check` of what the figures count twice could not be made."""

    check: SeriesCheck
    code = AMOUNTS_OVERLAP
    kind = FindingKind.SERIES_NOT_CHECKED
    severity = AMOUNTS_OVERLAP_SEVERITY

    def stated(self, words: Words) -> Stated:
        match self.check:
            case "series":
                return series_unchecked_message(), None
            case "years":
                return years_unchecked_message(), None
            case "share":
                return share_unchecked_message(), None


def series_findings(
    evaluation: Evaluation, *, definition: Mapping[str, Any], asked: Asked, several: bool
) -> list[Finding]:
    """Each fault of a series in `evaluation`, then each check that could not be made and says
    something of what the calculation does (`asked`). Where `several` is false, one series is
    combined, and its amounts can overlap by their place or party alone. `PlacesOverlap` says that,
    so an unmade `series` check is left out."""
    return [
        *(
            SeriesFault(fault, step_of(fault, evaluation=evaluation, definition=definition))
            for fault in series_faults(evaluation)
        ),
        *(
            SeriesNotChecked(check)
            for check in unmade_checks(evaluation, asked)
            if several or check != "series"
        ),
    ]


@dataclass(frozen=True, slots=True)
class TotalsCut:
    """The group totals a read of an input version left out: how many `rows`, the `parties` they
    name, sorted, and the `periods` in which a line had no other row
    (`party_totals.periods_without_rows`)."""

    rows: int
    parties: tuple[str, ...]
    periods: tuple[str, ...] = ()


@dataclass(frozen=True)
class TotalsLeftOut(Finding):
    """The read of the input `input` left out the group totals `cut`."""

    input: str
    cut: TotalsCut
    code = "members_left_out"
    kind = FindingKind.TOTALS_LEFT_OUT

    @property
    def refs(self) -> Sequence[str]:
        return self.cut.parties

    def stated(self, words: Words) -> Stated:
        params: dict[str, object] = {
            "members": [words.node(party) for party in self.cut.parties],
            "kind": "total",
            "rows": self.cut.rows,
            "input": self.input,
            **({"periods_without_rows": list(self.cut.periods)} if self.cut.periods else {}),
        }
        return reader_words.totals_cut_text(params, sides=words.sides), params


@dataclass(frozen=True)
class PartiesLeftOut(Finding):
    """The rows of flow parties one step of a tree left out: the engine verb it ran, the kind of
    the parties, the role they are on, how many rows, and each party, sorted. `gap` is where its
    sums fall furthest short of a total among them, and `basis` what is known of its money."""

    verb: str
    left_out: Literal["total", "residual"]
    role: str
    rows: int
    parties: tuple[str, ...]
    gap: TotalGap | None = None
    basis: NativeBasis | None = None

    code = "members_left_out"
    kind = FindingKind.PARTIES_LEFT_OUT

    @property
    def refs(self) -> Sequence[str]:
        if (gap := self.gap) is None:
            return self.parties
        return [*self.parties, *gap.beside, *([gap.unit] if isinstance(gap.unit, str) else [])]

    def stated(self, words: Words) -> Stated:
        """The `params` name the step where one step alone runs the verb."""
        names = steps_running(words.series.definition, self.verb)
        params: dict[str, object] = {
            "members": [words.node(party) for party in self.parties],
            "kind": self.left_out,
            "rows": self.rows,
            **({"step": names[0]} if len(names) == 1 else {}),
        }
        text = reader_words.parties_text(params)
        if (gap := self.gap) is None:
            return text, params
        unit = unit_text(unit_cell_to_json(gap.unit), words.fields, basis=self.basis)
        value, counted = (
            None if each is None else _figure(each, gap.unit, unit, basis=self.basis)
            for each in (gap.value, gap.counted)
        )
        short = total_gap_message(
            f"{words.node(gap.total)['label']} ({value})",
            counted,
            role=self.role,
            beside=[words.member(ref)["label"] for ref in gap.beside],
            period=gap.period,
        )
        return f"{text} {short}", params


_LEFT_OUT_KINDS: Mapping[str, Literal["total", "residual"]] = {
    "party_total": "total",
    "party_residual": "residual",
}


def parties_left_out(
    steps: Iterable[EvaluatedStep],
    basis_of: Callable[[object], NativeBasis | None] = lambda _series: None,
) -> list[PartiesLeftOut]:
    """What each of `steps` left out of its flow roles (`EvaluatedStep.exclusions`), each once: a
    step two others read is computed twice, and both sides of a share can leave out the same. Of
    their gaps, the one to state is kept (`widest_gap`)."""
    found: dict[PartiesLeftOut, list[TotalGap | None]] = {}
    for step in steps:
        rows: dict[PartiesLeftOut, int] = {}
        gaps: dict[PartiesLeftOut, list[TotalGap | None]] = {}
        for record in step.exclusions.records:
            if (kind := _LEFT_OUT_KINDS.get(record.reason)) is None or record.parties is None:
                continue
            (role,) = record.entities
            entry = PartiesLeftOut(
                verb=step.verb, left_out=kind, role=role, rows=0, parties=record.parties
            )
            rows[entry] = max(rows.get(entry, 0), record.row_count)
            gaps.setdefault(entry, []).append(record.gap)
        for entry, count in rows.items():
            found.setdefault(replace(entry, rows=count), []).extend(gaps[entry])
    stated = {entry: widest_gap(gaps) for entry, gaps in found.items()}
    return [
        replace(entry, gap=gap, basis=None if gap is None else basis_of(gap.series))
        for entry, gap in stated.items()
    ]


def left_out_totals(steps: Iterable[EvaluatedStep]) -> dict[str, frozenset[str]]:
    """The group totals that `steps` left out (`parties_left_out`), by role."""
    found: dict[str, frozenset[str]] = {}
    for each in parties_left_out(steps):
        if each.left_out == "total":
            found[each.role] = found.get(each.role, frozenset()) | {*each.parties}
    return found


# The `kind` a `members_left_out` warning states for each reason of the engine.
_KINDS: Mapping[DropReason, str] = {
    "unmatched_key": "unmatched",
    "period_unmatched": "period_unmatched",
    "zero_denominator": "zero_denominator",
    "some_periods_unmatched": "some_periods_unmatched",
    "some_zero_denominators": "some_zero_denominators",
    "first_year_missing": "first_year_missing",
    "last_year_missing": "last_year_missing",
    "no_rate": "no_rate",
    "no_figure_in_period": "no_figure_in_period",
    "unit_unbound": "unit_missing",
    "level_unknown": "level_unknown",
    "class_unknown": "class_unknown",
}


@dataclass(frozen=True)
class KeysLeftOut(Finding):
    """What the step `step` leaves out of its input `input` for `reason` (`evaluate.DroppedKeys`).
    `count` is how many keys, and `keys` has the first `MAX_NAMED_MEMBERS` of them. `members` are
    those a warning lists: the members of the keys or, for keys of several columns, those that no
    row of the step names. `rows` is given where the step keeps other rows of a key. `other` is the
    step's `of`, where it has one. `of_named` counts the keys by the member a reader names
    (`EvaluatedStep.of_named`)."""

    step: str
    input: str
    other: str | None
    count: int
    keys: tuple[tuple[str, ...], ...]
    members: tuple[str, ...]
    reason: DropReason
    rows: int | None = None
    of_named: tuple[tuple[str, int, int], ...] = ()

    code = "members_left_out"
    kind = FindingKind.KEYS_LEFT_OUT

    @property
    def refs(self) -> list[str]:
        """Every member a warning of these keys names."""
        named = (member for member, _, _ in self.of_named)
        return [*self.members, *named, *(member for key in self.keys for member in key)]

    def stated(self, words: Words) -> Stated:
        """Keys of several columns are stated as `combinations`, and `members` then names those with
        no row at all. A finding that names no member states its rows alone."""
        params = {
            **key_params(self.count, self.keys, self.members, words.fields),
            "kind": _KINDS[self.reason],
            "step": self.step,
            "input": self.input,
            **({} if self.rows is None else {"rows": self.rows}),
        }
        named = [(words.node(ref)["label"], out, of) for ref, out, of in self.of_named]
        return reader_words.keys_text(params, sides=words.sides, of_named=named), params


@dataclass(frozen=True)
class YearsLacking(Finding):
    """The step `step` makes one value of `asked` years, `present` of which have a figure. `count`
    keys of its input `input` have a figure in only some of those years, and `keys` has the first
    `MAX_NAMED_MEMBERS`. With `as_zero`, the years that the keys lack count as zero and are among
    the `present`. `zero_year` is a year that counts as zero for `keys`: the first or last of a
    change, or the one year a step reads. `again` says that an earlier finding, of the same figure
    of the same inputs, states that such years count as zero."""

    step: str
    input: str
    asked: int
    present: int
    count: int
    keys: tuple[tuple[str, ...], ...]
    as_zero: bool = False
    zero_year: int | None = None
    again: bool = False

    code = "date_coverage_partial"
    kind = FindingKind.YEARS_LACKING

    @property
    def refs(self) -> list[str]:
        """Every member a warning of these years names."""
        return [member for key in self.keys for member in key]

    @property
    def facts(self) -> FindingFacts:
        zero = ZeroFacts(step=self.step, one_year=self.zero_year is not None)
        return FindingFacts(kind=self.kind, as_zero=zero if self.as_zero else None)

    def stated(self, words: Words) -> Stated:
        alone = bool(self.keys) and len(self.keys[0]) == 1
        params = {
            **key_params(self.count, self.keys, self.refs if alone else (), words.fields),
            "step": self.step,
            "input": self.input,
            "years": self.asked,
            "years_present": self.present,
            **({"counted_as_zero": True} if self.as_zero else {}),
            **({} if self.zero_year is None else {"zero_year": self.zero_year}),
        }
        return reader_words.years_text(params, sides=words.sides, again=self.again), params

    def zeros_of(self, words: Words) -> tuple[str, frozenset[str]] | None:
        """The figure that counts years without aid as zero, such as an average, and the inputs it
        is made of. `None` where the finding is of no such figure."""
        if not self.as_zero or self.zero_year is not None:
            return None
        made = reader_words.made_of_years(words.sides.steps, self.step)
        return made, words.series.inputs_of(self.input)


_ALTERS_CHANGE = 0.10
_ALTERS_START = 0.01
"""The least share of a change, and of the total it starts from, that its one-year members add to it
or take from it where a caution states them. A small gap beside a change near zero is not stated."""


@dataclass(frozen=True)
class ChangeAltered(Finding):
    """Changes from the year `start` to `end` of the totals of `step`, `groups` of the `compared`
    ones, that members in the column `role` alter, since a total adds a member for the years it has
    a figure for alone. `members` are the largest of those members, each with the year it lacks.
    `more` says that there can be more such changes."""

    step: str
    role: str
    start: str
    end: str
    groups: tuple[OneYearGroup, ...]
    compared: int
    more: bool
    members: tuple[tuple[str, str], ...]

    code = "one_year_members"
    kind = FindingKind.ONE_YEAR_MEMBERS

    @property
    def refs(self) -> list[str]:
        """The members, and the entities of a change stated alone."""
        alone = self.groups[0].key.values() if self.compared_alone else ()
        return [*(ref for ref, _ in self.members), *alone]

    @property
    def facts(self) -> FindingFacts:
        changes = () if self.more else tuple(self._by_word(group) for group in self.groups)
        return FindingFacts(kind=self.kind, changes=changes)

    @staticmethod
    def _by_word(group: OneYearGroup) -> dict[str, str]:
        return {line_rules.column_word(column): ref for column, ref in group.key.items()}

    @property
    def compared_alone(self) -> bool:
        return len(self.groups) == 1 and not self.more

    def stated(self, words: Words) -> Stated:
        params = {
            "step": self.step,
            "from": self.start,
            "to": self.end,
            "changes": len(self.groups),
            "members": [{**words.node(ref), "lacks": year} for ref, year in self.members],
        }
        text = reader_words.change_altered_text(
            params,
            role=line_rules.party_word(self.role),
            group=self.groups[0] if self.compared_alone else None,
            entities=[words.node(ref)["label"] for ref in self.groups[0].key.values()],
            compared=self.compared,
            more=self.more,
        )
        return text, params


def changes_altered(entries: Iterable[tuple[str, OneYearMembers]]) -> list[ChangeAltered]:
    """The changes of `entries`, each with the step whose totals it compares, that members with a
    figure in one of the two years alone alter."""
    found: list[ChangeAltered] = []
    for step, entry in entries:
        groups = tuple(group for group in entry.groups if _alters(group))
        if not groups:
            continue
        named = [
            (one, lacked)
            for group in groups
            for figures, lacked in (
                (group.start_only, entry.window_end),
                (group.end_only, entry.window_start),
            )
            for one in figures.largest
        ]
        named.sort(key=lambda each: -abs(each[0].amount))
        members = dict.fromkeys((one.member, lacked) for one, lacked in named)
        found.append(
            ChangeAltered(
                step=step,
                role=entry.role,
                start=entry.window_start,
                end=entry.window_end,
                groups=groups,
                compared=entry.groups_compared,
                # The groups are in the order of their share of the change, so where the last one
                # listed has too small a share each one omitted has too.
                more=bool(entry.groups_omitted) and _alters_change(entry.groups[-1]),
                members=tuple(members)[:MAX_NAMED_MEMBERS],
            )
        )
    return found


def _alters(group: OneYearGroup) -> bool:
    return _alters_change(group) and _net(group) >= _ALTERS_START * abs(group.value_start)


def _alters_change(group: OneYearGroup) -> bool:
    return 0 < _net(group) >= _ALTERS_CHANGE * abs(group.value_end - group.value_start)


def _net(group: OneYearGroup) -> float:
    """What the one-year members of `group` add to its change or take from it."""
    return abs(group.end_only.amount - group.start_only.amount)


LEAVE_OUT_NOTES = "leave_out_notes"


@dataclass(frozen=True)
class LeaveOutNotes(Finding):
    """The sum of the step `step` leaves out `members` that its definition names, or, `before`, the
    step reads a list that an earlier sum left them out of and gives no column of it. `absent` are those
    of them with no row in what the sum reads, and `short` the periods the sum covers in which
    another has no figure. `contributors` are those of them whose
    core contributions stay in the figures of the multilaterals that the sum still adds
    (`EvaluatedStep.core_contributors`). `period` is what one period is called."""

    step: str
    members: tuple[str, ...]
    absent: tuple[str, ...]
    short: tuple[str, ...]
    contributors: tuple[str, ...]
    period: str
    before: bool = False

    code = LEAVE_OUT_NOTES
    kind = FindingKind.LEAVE_OUT_NOTES
    severity = "info"

    @property
    def refs(self) -> Sequence[str]:
        return self.members

    def stated(self, words: Words) -> Stated:
        params: dict[str, object] = {
            "step": self.step,
            "members": [words.member(ref) for ref in self.members],
            **(
                {"members_without_figures": [words.member(ref) for ref in self.absent]}
                if self.absent
                else {}
            ),
            **({"periods_without_figures": list(self.short)} if self.short else {}),
            **(
                {"core_contributors": [words.member(ref) for ref in self.contributors]}
                if self.contributors
                else {}
            ),
        }
        text = reader_words.leave_out_text(params, period=self.period, before=self.before)
        return text, params


def leave_out_notes(
    evaluation: Evaluation, *, definition: Mapping[str, Any]
) -> list[LeaveOutNotes]:
    """What a reader must know of each sum of `evaluation` that leaves members out, each once. A sum
    with nothing more to say than who is left out, as its definition does, has none. The years that
    a member of a listed column has no figure in are no year the others lack anything in. A step that
    adds up or reads such a list without the column has the same to say of it
    (`EvaluatedStep.left_out_before`), unless another note has said it."""
    found: dict[tuple[str, int], LeaveOutNotes] = {}
    for step, evaluated in _evaluated_steps(evaluation, definition):
        own = evaluated.leaving_out
        judged = [] if own is None else [(own, evaluated.core_contributors)]
        for at, (leaving_out, contributors) in enumerate((*judged, *evaluated.left_out_before)):
            before = at >= len(judged)
            note = _leave_out_note(step["as"], leaving_out, contributors, before=before)
            if note is not None:
                found[step["as"], at] = note
    said: list[LeaveOutNotes] = []
    for note in sorted(found.values(), key=lambda each: each.before):
        if not note.before or not any(
            replace(note, step=each.step, before=each.before) == each for each in said
        ):
            said.append(note)
    return said


def _leave_out_note(
    step: str, leaving_out: LeavingOut, contributors: Collection[str], *, before: bool
) -> LeaveOutNotes | None:
    """What is to be said of `leaving_out` at the step `step`, `None` for nothing."""
    periods = leaving_out.periods
    members = leaving_out.members
    # The step that listed the others has said who has no figure at all.
    absent = () if before else tuple(dict.fromkeys(one.member for one in members if not one.refs))
    in_every = set(periods).intersection(
        *(one.periods for one in members if one.refs and (before or not one.listed))
    )
    short = tuple(period for period in periods if period not in in_every)
    if not absent and not short and not contributors:
        return None
    return LeaveOutNotes(
        step=step,
        members=tuple(dict.fromkeys(one.member for one in members)),
        absent=absent,
        short=short,
        contributors=tuple(dict.fromkeys(contributors)),
        period=reader_words.period_word(periods),
        before=before,
    )


def _evaluated_steps(
    evaluation: Evaluation, definition: Mapping[str, Any]
) -> Iterator[tuple[Mapping[str, Any], EvaluatedStep]]:
    """Each step of `evaluation` with the step of `definition` it computes. A step two others read
    is computed twice."""
    names = step_names(definition, evaluation.tree)
    steps = {step["as"]: step for step in definition["steps"]}
    for evaluated in evaluation.steps:
        yield steps[names[evaluated.node]], evaluated


def _is_group(party: PartyRow | None) -> bool:
    """Whether every dataset that lists `party` has it as a total or a residual."""
    return party is not None and "party" not in (party.kinds_over(ANY_AXIS) or {party.kind})


def keys_left_out(
    evaluation: Evaluation,
    *,
    definition: Mapping[str, Any],
    parties: Mapping[str, PartyRow] | None = None,
) -> list[KeysLeftOut]:
    """What each step of `evaluation` left out of its inputs although no predicate, period or limit
    of the step asked for it (`EvaluatedStep.dropped_keys`), once for each step, side and reason. A
    group in `parties`, a total or a residual, sits at no level of place, so it is not named among
    those whose level is not known."""
    found: dict[tuple[str, str, str], KeysLeftOut] = {}
    for step, evaluated in _evaluated_steps(evaluation, definition):
        for dropped in evaluated.dropped_keys:
            if dropped.reason == "level_unknown":
                known = tuple(
                    key for key in dropped.keys if not _is_group((parties or {}).get(key[0]))
                )
                if not known:
                    continue
                dropped = replace(dropped, keys=known)
            side, other = ("input", "of") if dropped.slot == "data" else ("of", "input")
            keys = dropped.keys[:MAX_NAMED_MEMBERS]
            alone = bool(keys) and len(keys[0]) == 1
            found[step["as"], side, dropped.reason] = KeysLeftOut(
                step=step["as"],
                input=step[side],
                other=step.get(other),
                count=len(dropped.keys),
                keys=keys,
                members=tuple(member for (member,) in keys)
                if alone
                else dropped.without_rows[:MAX_NAMED_MEMBERS],
                reason=dropped.reason,
                rows=dropped.rows,
                of_named=evaluated.of_named if dropped.reason == "no_figure_in_period" else (),
            )
    return list(found.values())


def _member_keys(keys: Sequence[KeyPairs]) -> tuple[tuple[str, ...], ...]:
    """The members of the first `MAX_NAMED_MEMBERS` of `keys`, none for a key of no column."""
    return tuple(tuple(member for _, member in key) for key in keys[:MAX_NAMED_MEMBERS] if key)


def years_lacking(
    evaluation: Evaluation, *, definition: Mapping[str, Any], lines: Mapping[str, Lines]
) -> list[YearsLacking]:
    """The steps of `evaluation` that make one value of several years (`periods.years_operation`)
    and lack a figure in some of them (`EvaluatedStep.years_held`), each once. `lines` are those of
    each input. A step over values of several years each, such as a mean of every country's peak,
    asks for no years (`Lines.spans`). A mean that counts years without a row as zero
    (`absent_years`) has a separate entry for those years. A change between two years, and a step
    over the latest year alone, has one entry for each year that counts as zero."""
    over = line_rules.tree_lines(definition["steps"], lines)
    found: dict[tuple[str, bool | str], YearsLacking] = {}
    for step, evaluated in _evaluated_steps(evaluation, definition):
        for year, at_zero in evaluated.keys_at_zero.items():
            found[step["as"], year] = YearsLacking(
                step=step["as"],
                input=step["input"],
                asked=2 if step["op"] == "growth" else 1,
                present=2 if step["op"] == "growth" else 1,
                count=len(at_zero),
                keys=_member_keys(at_zero),
                as_zero=True,
                zero_year=int(year),
            )
        held = evaluated.years_held
        if held is None or years_operation(step) is None or over[step["input"]].spans:
            continue
        for keys, as_zero in ((held.zeros, True), (held.short, False)):
            if not keys and (as_zero or held.present == held.asked):
                continue
            found[step["as"], as_zero] = YearsLacking(
                step=step["as"],
                input=step["input"],
                asked=held.asked,
                present=held.present,
                count=len(keys),
                keys=_member_keys(keys),
                as_zero=as_zero,
            )
    return list(found.values())


@dataclass(frozen=True)
class CellsShort(Finding):
    """The step `step` was served though its input `input` has a figure in only `present` of the
    `expected` combinations of `columns`, which are the words of the step's columns that count.
    Where `years` is set, the combinations include years."""

    step: str
    input: str
    present: int
    expected: int
    columns: tuple[str, ...]
    years: bool

    code = "combinations_missing"
    kind = FindingKind.CELLS_SHORT

    def stated(self, words: Words) -> Stated:
        params = {
            "step": self.step,
            "input": self.input,
            "present": self.present,
            "expected": self.expected,
        }
        text = reader_words.cells_text(
            params, sides=words.sides, columns=self.columns, years=self.years
        )
        return text, params


def _counted_columns(step: Mapping[str, Any], source: Lines) -> tuple[str, ...]:
    """The columns whose combinations the coverage of `step` over `source` counts, sorted.
    A `rank` counts each column that names a line but the slots. Any other step counts the columns
    it groups by, without the period, the slots and, over a base version, the code columns
    (`stat_var_<axis>`)."""
    if step["op"] == "rank":
        return tuple(sorted(source.names - source.slots))
    left_out = {PERIOD} | source.slots | (source.codes if source.base else frozenset())
    items = line_rules.by_items(step)
    return tuple(sorted(item for item in items if isinstance(item, str) and item not in left_out))


def cells_short(
    evaluation: Evaluation, *, definition: Mapping[str, Any], lines: Mapping[str, Lines]
) -> list[CellsShort]:
    """The steps of `evaluation` served below the coverage floor (`EvaluatedStep.cells_short`),
    each once. `lines` are those of each input."""
    over = line_rules.tree_lines(definition["steps"], lines)
    return list(
        {
            step["as"]: CellsShort(
                step=step["as"],
                input=step["input"],
                present=grid.present,
                expected=grid.expected,
                columns=_counted_columns(step, over[step["input"]]),
                years=years_operation(step) is None,
            )
            for step, evaluated in _evaluated_steps(evaluation, definition)
            if (grid := evaluated.cells_short) is not None
        }.values()
    )


@dataclass(frozen=True)
class NewerPeriod(Finding):
    """The latest period of `resolved`, the resolved periods of the version, is before one that some
    of its members lack."""

    resolved: Mapping[str, Any]
    code = "date_coverage_partial"
    kind = FindingKind.NEWER_PERIOD

    @property
    def refs(self) -> Sequence[str]:
        return [member for key in self.resolved["newer"]["without"] for member in key]

    def stated(self, words: Words) -> Stated:
        warning = newer_period_warning(self.resolved, fields=words.fields)
        return str(warning["detail"]), cast("Mapping[str, object]", warning["params"])


MAX_ABSENT = 5
"""The most codes, and the most parties without them, that `CodesLacking` names."""


def _most[K](counts: Counter[K]) -> list[tuple[K, int]]:
    """The first `MAX_ABSENT` of `counts`, the most frequent first."""
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:MAX_ABSENT]


def _kind_of_codes(codes: Iterable[str], code_index: CodeIndex) -> str:
    """What a reader calls `codes`: types of aid where each is one."""
    rows = [code_index.code_by_dcid(code) for code in codes]
    kinds = {
        None if row is None else code_index.declarations[row.code_system].plain_name for row in rows
    }
    return "types of aid" if kinds == {"aid type"} else "categories"


@dataclass(frozen=True)
class CodesLacking(Finding):
    """A result adds codes up and lacks some of them (`absent`). Its warning lists the codes and the
    parties without them, the most frequent first, and says how many of each there are."""

    absent: AbsentCodes
    code = "coverage_below_scope"
    kind = FindingKind.CODES_LACKING

    @property
    def refs(self) -> Sequence[str]:
        return [party for key, _ in _most(self.absent.parties) for party in key]

    def stated(self, words: Words) -> Stated:
        absent, code_index = self.absent, words.codes

        def code_label(code: str) -> str:
            row = code_index.code_by_dcid(code)
            return code if row is None else row.label

        codes = [{"id": code, "label": code_label(code)} for code, _ in _most(absent.codes)]
        parties = absent.parties
        if len({len(key) for key in parties}) > 1:
            # Two sums name the parties of different roles, so each party stands alone.
            alone = Counter(member for key in parties for member in {*key})
            parties = Counter({(member,): count for member, count in alone.items()})
        keys = [[words.node(member) for member in key] for key, _ in _most(parties)]
        named: dict[str, object] = (
            {"places": [node for (node,) in keys]} if len(keys[0]) == 1 else {"combinations": keys}
        )
        whom = listed(
            [" with ".join(node["label"] for node in reversed(key)) for key in keys],
            total=len(parties),
        )
        what = listed([code["label"] for code in codes], total=len(absent.codes))
        several = _kind_of_codes(absent.codes, code_index)
        if len(absent.codes) == 1 or len(parties) == 1:
            have = "has" if len(absent.codes) == 1 else "have"
            lacking = f"{what} {have} no figure for {whom} in one or more years"
        else:
            # Which of the parties lacks which of the codes would be a list of pairs.
            lacking = (
                "some of them have no figure for some places or donors in one or more years. The "
                f"{several} are {what}. The places or donors are {whom}"
            )
        detail = (
            f"Some totals add up several {several}, and {lacking}. "
            "There may have been nothing to report, or an amount may be missing from the total."
        )
        return detail, {
            "reasons": [CODES_WITHOUT_DATA],
            "codes": codes,
            "code_count": len(absent.codes),
            **named,
            "count": len(parties),
        }


@dataclass(frozen=True)
class MeasuresInOne(Finding):
    """Figures of the version rest on two measures of one dataset (`mixed`)."""

    mixed: MeasuresMixed
    code = MEASURES_MIXED
    kind = FindingKind.MEASURES_MIXED

    @property
    def facts(self) -> FindingFacts:
        return FindingFacts(kind=self.kind, spans_known=bool(self.mixed.spans))

    def stated(self, words: Words) -> Stated:
        params, spans = measures_params(self.mixed), self.mixed.spans
        data, _ = words.sides.all_of(self.mixed.inputs)
        changes = bool(spans) and all(span.change for span in spans)
        return reader_words.measures_text(params, data=data, changes=changes), params


@dataclass(frozen=True)
class PlacesOverlap(Finding):
    """A value counts the two places or parties of `found` twice, or one member of theirs more than
    once. `found` is `None` where the check could not be made, and the warning then has no params.
    `covering` is the amount of the one that includes the other, where it is known, and `basis` is
    what is known of the money of its series."""

    found: CountedTwice | None
    covering: CoveringAmount | None = None
    basis: NativeBasis | None = None
    code = PLACES_OR_DONORS_OVERLAP
    kind = FindingKind.PLACES_OVERLAP
    severity = DATASETS_WARNING_CATALOGUE[PLACES_OR_DONORS_OVERLAP][2]

    @property
    def refs(self) -> Sequence[str]:
        found = self.found
        unit = None if self.covering is None else self.covering.unit
        return [
            *([] if found is None else [ref for ref in (*found.refs, found.member) if ref]),
            *([unit] if isinstance(unit, str) else []),
        ]

    def stated(self, words: Words) -> Stated:
        if (found := self.found) is None:
            return places_overlap_message(None), None
        params: dict[str, object] = {}
        if found.refs:
            params["members"] = [words.node(ref) for ref in dict.fromkeys(found.refs)]
        if found.member is not None:
            params["shared"] = words.node(found.member)
        if found.in_some_years is not None:
            params["in_some_years_of"] = found.in_some_years
        if found.period:
            params["period"] = found.period
        names = {
            ref: label
            for ref in self.refs
            if (label := words.fields.get(ref, {}).get("label")) and label != ref
        }
        detail = places_overlap_message(replace(found, names=names))
        if (covering := self.covering) is None:
            return detail, params
        member = words.node(covering.member)
        unit = unit_text(unit_cell_to_json(covering.unit), words.fields, basis=self.basis)
        params["covering"] = {
            "member": member,
            "value": covering.value,
            **({} if unit is None else {"unit": unit}),
        }
        figure = _figure(covering.value, covering.unit, unit, basis=self.basis)
        name = names.get(covering.member, "")
        own = own_figure_message(name, figure, period=found.period, role=found.dimension)
        return f"{own} {detail}", params


def _figure(
    value: float, of: UnitCell | None, unit: str | None, *, basis: NativeBasis | None
) -> str:
    """The `value` in words, with its unit `of`, which the version labels `unit`: money by its
    currency and prices (`stated_unit`)."""
    stated = stated_unit(of, basis)
    cell = stated if isinstance(stated, dict) else unit_cell_to_json(of)
    if isinstance(cell, dict) and cell.get("prices") == "constant" and "base_year" not in cell:
        cell = None
    known = None if isinstance(stated, str) else unit_from_cell(cell)
    if isinstance(cell, str) and isinstance(known, SimpleUnit):
        known = known.model_copy(update={"label": unit})
    said = value_words(value, known, release_vocabulary({})) or f"{value:g}"
    return said if known is not None or unit is None else f"{said} {mid_sentence(unit)}"


@dataclass(frozen=True)
class ReportersAdded(Finding):
    """A value adds what several organisations report."""

    code = REPORTERS_SUMMED
    kind = FindingKind.REPORTERS_SUMMED
    severity = DATASETS_WARNING_CATALOGUE[REPORTERS_SUMMED][2]

    def stated(self, words: Words) -> Stated:
        return reporters_summed_message(), None


def adds_reporters(evaluation: Evaluation) -> bool:
    """Whether a value of a step of `evaluation` adds the rows of two or more reporting
    organisations (`EvaluatedStep.reporters_summed`)."""
    return any(step.reporters_summed >= 2 for step in evaluation.steps)


@dataclass(frozen=True)
class InputsNotChecked(Finding):
    """The amounts of the inputs `names` were checked under earlier rules and wait to be checked
    again (`InputVersion.unchecked`)."""

    names: tuple[str, ...]
    code = AMOUNTS_OVERLAP
    kind = FindingKind.INPUTS_NOT_CHECKED
    severity = AMOUNTS_OVERLAP_SEVERITY

    def stated(self, words: Words) -> Stated:
        data, one = words.sides.all_of(self.names)
        return inputs_unchecked_message(data, one=one), None

    def caution(self, words: Words) -> Caution:
        caution = super().caution(words)
        return replace(caution, warning={**caution.warning, "inputs": sorted(self.names)})


OWN_CHECKS: Mapping[FindingKind, OwnCheck] = {
    FindingKind.BASE_YEAR_NOT_CHECKED: "always",
    FindingKind.CURRENCY_NOT_YET_SHARED: "always",
    FindingKind.CODES_LACKING: "codes",
    FindingKind.MEASURES_MIXED: "measures",
}
"""When the check of a calculation covers a caution of an input, by its kind, and `never` for any
other."""


def worded(findings: Iterable[Finding], words: Words) -> list[Caution]:
    """The caution of each of `findings`. It is said only once that the average, the lowest value or
    the total of an input counts a year without aid as zero. A later finding of the same figure
    names its members."""
    said: set[object] = set()
    cautions: list[Caution] = []
    for finding in findings:
        if isinstance(finding, YearsLacking) and (zeros := finding.zeros_of(words)) is not None:
            finding = replace(finding, again=zeros in said)
            said.add(zeros)
        cautions.append(finding.caution(words))
    return cautions


@dataclass(frozen=True, kw_only=True)
class Checked:
    """What the checks of a build found of its run beside the run's own evaluation, from which
    `findings_of_run` makes findings."""

    # What the steps of the definition ask of the checks of a series, and the statistical variables
    # that each input holds.
    asked: Asked
    held: Mapping[str, frozenset[str]]
    # The cause that refuses a new calculation of a stored version built again.
    stored_fault: str | None = None
    # The places whose base year cannot be checked (`base_years.places_unchecked`).
    unchecked_at: Sequence[str] = ()
    # The last year before the euro of each place (`currency_years.last_years_before`).
    before_the_euro: Mapping[str, int] = field(default_factory=dict)
    # The group totals that the read of each input left out.
    cuts: Sequence[TotalsLeftOut] = ()
    # The resolved periods of the version (`resolved_periods.resolution`).
    resolved: Mapping[str, Any] | None = None
    # The codes that the steps add up without (`added_codes.codes_lacking`).
    absent: AbsentCodes
    # The measures of one dataset that the values rest on (`measure_changes`).
    measures: Sequence[MeasuresMixed] = ()
    # Whether a read of an input added the rows of two or more reporting organisations.
    reporters_added: bool = False
    # The inputs that wait to be checked again (`InputVersion.unchecked`).
    unchecked_inputs: tuple[str, ...] = ()
    # What is known of the money of each series (`NativePrices.named_basis`).
    basis_of: Callable[[object], NativeBasis | None]


def findings_of_run(
    evaluation: Evaluation,
    checked: Checked,
    *,
    definition: Mapping[str, Any],
    lines: Mapping[str, Lines],
    parties: Mapping[str, PartyRow],
    one_year: Iterable[tuple[str, OneYearMembers]] = (),
) -> list[Finding]:
    """What a build says of the run that `evaluation` is of, in the order in which a reader gets it.

    The steps of `definition` read inputs of `lines`, whose parties are among `parties`. `one_year`
    are the one-year members behind its changes (`calculation_facts.one_year_entries`)."""
    several = several_series(checked.held)
    found: list[Finding] = []
    if checked.stored_fault is not None:
        found.append(StoredFault(checked.stored_fault))
    if evaluation.frame.table.num_rows == 0:
        found.append(NoRows())
    if checked.unchecked_at:
        two_series = len(frozenset().union(*checked.held.values())) == 2
        found.append(BaseYearNotChecked(tuple(checked.unchecked_at), two_series))
    if checked.before_the_euro:
        found.append(BeforeTheEuro(checked.before_the_euro))
    found += series_findings(
        evaluation, definition=definition, asked=checked.asked, several=several
    )
    found += leave_out_notes(evaluation, definition=definition)
    found += checked.cuts
    found += parties_left_out(evaluation.steps, checked.basis_of)
    found += keys_left_out(evaluation, definition=definition, parties=parties)
    if checked.resolved and checked.resolved.get("newer"):
        found.append(NewerPeriod(checked.resolved))
    found += years_lacking(evaluation, definition=definition, lines=lines)
    found += changes_altered(one_year)
    found += cells_short(evaluation, definition=definition, lines=lines)
    if checked.absent:
        found.append(CodesLacking(checked.absent))
    found += map(MeasuresInOne, checked.measures)
    found += _places_overlap(evaluation, several=several, basis_of=checked.basis_of)
    if checked.reporters_added or adds_reporters(evaluation):
        found.append(ReportersAdded())
    if checked.unchecked_inputs:
        found.append(InputsNotChecked(checked.unchecked_inputs))
    return found


def _places_overlap(
    evaluation: Evaluation, *, several: bool, basis_of: Callable[[object], NativeBasis | None]
) -> list[PlacesOverlap]:
    """The finding for the two places or parties that a value of `evaluation` counts twice. Where
    `several` is false and the check could not be made, the finding says so
    (`series_findings`)."""
    twice = evaluation.counted_twice
    if (places := of_places(evaluation)) is None:
        not_checked = twice.found is None and twice.cut is not None and not several
        return [PlacesOverlap(None)] if not_checked else []
    covering = covering_amount(evaluation.amounts, places)
    basis = None if covering is None else basis_of(covering.series)
    return [PlacesOverlap(places, covering, basis)]
