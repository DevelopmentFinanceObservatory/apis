"""The cautions that a build of a derived version states to its reader, one class for each.

To add one, add a `FindingKind`, a class here, an entry in `findings_of_run` and, if a calculation's
own check covers an input's caution, one in `OWN_CHECKS`.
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
"""When a calculation's own check covers a caution of an input: `codes` and `measures` where it
could check those of the input's rows.
"""

type Stated = tuple[str, Mapping[str, object] | None]
"""The sentence of a finding, and the `params` of its warning."""


@dataclass(frozen=True, kw_only=True)
class Words:
    """`fields` has the graph's names by id, and `series` what a reader calls the inputs and series."""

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
        row = self.codes.code_by_dcid(ref)
        return self.node(ref) if row is None else {"id": ref, "label": row.label}


@dataclass(frozen=True)
class Finding(ABC):
    code: ClassVar[str]
    kind: ClassVar[FindingKind]
    severity: ClassVar[str] = "warn"

    @property
    def refs(self) -> Sequence[str]:
        return ()

    @property
    def facts(self) -> FindingFacts:
        return FindingFacts(kind=self.kind)

    @abstractmethod
    def stated(self, words: Words) -> Stated: ...

    def caution(self, words: Words) -> Caution:
        detail, params = self.stated(words)
        warning = {"code": self.code, "severity": self.severity, "detail": detail}
        return Caution({**warning, **({"params": params} if params else {})}, self.facts)


@dataclass(frozen=True)
class StoredFault(Finding):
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
    code = "empty_result"
    kind = FindingKind.CODED

    def stated(self, words: Words) -> Stated:
        return "The calculation has no rows: no data meet the conditions of its steps.", None


@dataclass(frozen=True)
class BaseYearNotChecked(Finding):
    """`two_series` says whether the series are exactly two."""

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
    """Its sentence needs the same names as a refusal of the same `fault`."""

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
    """Where `several` is false, `PlacesOverlap` already says what an unmade `series` check would,
    so it is left out.
    """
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
    """The group totals left out of an input's read. `periods` are those in which a line had no
    other row.
    """

    rows: int
    parties: tuple[str, ...]
    periods: tuple[str, ...] = ()


@dataclass(frozen=True)
class TotalsLeftOut(Finding):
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
    """`gap` is where its sums fall furthest short of a total among the parties left out."""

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
    """Each exclusion once, since a step two others read is computed twice, keeping the widest gap."""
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
    found: dict[str, frozenset[str]] = {}
    for each in parties_left_out(steps):
        if each.left_out == "total":
            found[each.role] = found.get(each.role, frozenset()) | {*each.parties}
    return found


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
    """What a step leaves out of an input for `reason`. `count` is how many keys, and `keys` the
    first `MAX_NAMED_MEMBERS`. `rows` is given where the step keeps other rows of a key.
    """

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
        named = (member for member, _, _ in self.of_named)
        return [*self.members, *named, *(member for key in self.keys for member in key)]

    def stated(self, words: Words) -> Stated:
        """A finding that names no member states its rows alone."""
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
    """One value of `asked` years, of which `present` have a figure. With `as_zero`, the lacking
    years count as zero and are among `present`. `again` says an earlier finding already states
    that.
    """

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
        if not self.as_zero or self.zero_year is not None:
            return None
        made = reader_words.made_of_years(words.sides.steps, self.step)
        return made, words.series.inputs_of(self.input)


_ALTERS_CHANGE = 0.10
_ALTERS_START = 0.01
"""A smaller share of a change and of its start is not stated, since a small gap beside a change
near zero would otherwise count.
"""


@dataclass(frozen=True)
class ChangeAltered(Finding):
    """Changes that members present in only one of the two years alter. `more` says there can be
    more such changes.
    """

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
                # Groups are in the order of their share of the change, so if the last listed is too
                # small, so is every omitted one.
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
    return abs(group.end_only.amount - group.start_only.amount)


LEAVE_OUT_NOTES = "leave_out_notes"


@dataclass(frozen=True)
class LeaveOutNotes(Finding):
    """The sum of `step` leaves out `members` its definition names, or, with `before`, reads a list
    an earlier sum left them out of. `contributors` are those whose core contributions stay in
    the multilaterals still added.
    """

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
    """A sum with nothing to say beyond who is left out, as its definition states, has no note."""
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
    names = step_names(definition, evaluation.tree)
    steps = {step["as"]: step for step in definition["steps"]}
    for evaluated in evaluation.steps:
        yield steps[names[evaluated.node]], evaluated


def _is_group(party: PartyRow | None) -> bool:
    return party is not None and "party" not in (party.kinds_over(ANY_AXIS) or {party.kind})


def keys_left_out(
    evaluation: Evaluation,
    *,
    definition: Mapping[str, Any],
    parties: Mapping[str, PartyRow] | None = None,
) -> list[KeysLeftOut]:
    """What each step left out although nothing in it asked for that. A total or residual in
    `parties` sits at no level of place, so it is not named among those of unknown level.
    """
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
    return tuple(tuple(member for _, member in key) for key in keys[:MAX_NAMED_MEMBERS] if key)


def years_lacking(
    evaluation: Evaluation, *, definition: Mapping[str, Any], lines: Mapping[str, Lines]
) -> list[YearsLacking]:
    """The steps that make one value of several years and lack a figure in some of them. A step over
    values that each span years asks for none.
    """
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
    """Where `years` is set, the combinations include years."""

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
    if step["op"] == "rank":
        return tuple(sorted(source.names - source.slots))
    left_out = {PERIOD} | source.slots | (source.codes if source.base else frozenset())
    items = line_rules.by_items(step)
    return tuple(sorted(item for item in items if isinstance(item, str) and item not in left_out))


def cells_short(
    evaluation: Evaluation, *, definition: Mapping[str, Any], lines: Mapping[str, Lines]
) -> list[CellsShort]:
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


def _most[K](counts: Counter[K]) -> list[tuple[K, int]]:
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:MAX_ABSENT]


def _kind_of_codes(codes: Iterable[str], code_index: CodeIndex) -> str:
    rows = [code_index.code_by_dcid(code) for code in codes]
    kinds = {
        None if row is None else code_index.declarations[row.code_system].plain_name for row in rows
    }
    return "types of aid" if kinds == {"aid type"} else "categories"


@dataclass(frozen=True)
class CodesLacking(Finding):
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
    """`found` is `None` where the check could not be made, and the warning then has no params."""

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
    code = REPORTERS_SUMMED
    kind = FindingKind.REPORTERS_SUMMED
    severity = DATASETS_WARNING_CATALOGUE[REPORTERS_SUMMED][2]

    def stated(self, words: Words) -> Stated:
        return reporters_summed_message(), None


def adds_reporters(evaluation: Evaluation) -> bool:
    return any(step.reporters_summed >= 2 for step in evaluation.steps)


@dataclass(frozen=True)
class InputsNotChecked(Finding):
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
"""Any kind not listed is `never` covered."""


def worded(findings: Iterable[Finding], words: Words) -> list[Caution]:
    """That a year without aid counts as zero is said once. A later finding of the same figure only
    names its members.
    """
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
    """What a build's checks found beside the run's evaluation."""

    asked: Asked
    held: Mapping[str, frozenset[str]]
    stored_fault: str | None = None
    unchecked_at: Sequence[str] = ()
    before_the_euro: Mapping[str, int] = field(default_factory=dict)
    cuts: Sequence[TotalsLeftOut] = ()
    resolved: Mapping[str, Any] | None = None
    absent: AbsentCodes
    measures: Sequence[MeasuresMixed] = ()
    reporters_added: bool = False
    unchecked_inputs: tuple[str, ...] = ()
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
    """The findings of a run, in the order in which a reader gets them."""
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
    twice = evaluation.counted_twice
    if (places := of_places(evaluation)) is None:
        not_checked = twice.found is None and twice.cut is not None and not several
        return [PlacesOverlap(None)] if not_checked else []
    covering = covering_amount(evaluation.amounts, places)
    basis = None if covering is None else basis_of(covering.series)
    return [PlacesOverlap(places, covering, basis)]
