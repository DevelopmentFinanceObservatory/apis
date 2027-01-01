"""Write and read the stored form of a version's facts, the `facts` column of a
`datasets.v2_version` row.

`stored_facts` makes the document, and every writer goes through it: the build of a base version
(`facts.version_facts`), the build of a derived one (`derived_version.derived_facts`) and the import of a v1
pin (`pin_migration.pinned_facts`). Publication adds the one member that only its transaction
knows, `data_built_at`.

The document holds the members that routes 8 and 10 serve, and two that no route serves:
`facts_format`, the number of this form, and `build`, what a build records for later builds and
checks (`BuildFacts`). `public_facts` is the document without the two, and `build_facts` reads
`build`. Both refuse a document in another format. The periods that a version resolved are stored
only in a column of its row. `served_periods` gives a reader's periods from that column.

A new private member is a field of `BuildFacts`. Its writer sets the field and its reader takes it
from `build_facts`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import RateCurrency, SeriesAmount

FACTS_FORMAT = 2
"""The `facts_format` of every stored document."""

BUILD_RULES = 1
"""The version of the rules by which a build reads the rows of a base version. It is raised with a
change of code that can give such a dataset other rows from the same reads. Each version states the
number it was made under (`BuildFacts.rules`). A dataset whose latest version has a lower number
is built again (`staleness.StaleReason.RULES`)."""

CALCULATION_RULES = 3
"""The version of the rules by which a build computes the rows of a derived version, used as
`BUILD_RULES` is. A rebuild of a version by its id builds under the current number. The rules of
the check for a double count, which change no rows, have a number of their own
(`memberships.SHARED_AMOUNTS_RULES`)."""


def build_rules(inputs: Mapping[str, object] | None) -> int:
    """The number of the rules of today by which a version over `inputs` is made."""
    return CALCULATION_RULES if inputs else BUILD_RULES


AMOUNT_COLUMNS = ("part_value", "whole_value")
"""The names under which a version whose rows are shares holds the two amounts of each share, in its
preview and in the files that a reader gets. They are not dimensions of the rows."""

BUILD = "build"
"""The member of the document that holds `BuildFacts`."""

type YearRuns = tuple[tuple[int, int], ...]
"""Years as the first and last of each run of them."""

SERVED_PERIODS = "served"
"""The member of a base version's `resolved_periods` that holds what a reader gets of them. A
rebuild reads under the other members."""

_DERIVED_PERIODS = ("period", "rule", "left_out", "from")
"""The members of a calculation's `resolved_periods` that a reader gets."""


class StoredFactsError(ValueError):
    """Stored facts are not in the form `FACTS_FORMAT`."""


class _Member(BaseModel):
    """A part of `build`. An unknown member is ignored on read, so an instance that predates one
    reads the rows of an instance that writes it."""

    model_config = ConfigDict(frozen=True)

    @property
    def document(self) -> dict[str, object]:
        """The JSON form, without the members that are not stated."""
        return self.model_dump(mode="json", exclude_defaults=True)


class CheckFacts(_Member):
    """How the check that no value counts an amount twice ended (`amounts_check.AmountsCheck`).
    `rules` is the version of the rules it was made under. `tries` is how many builds left it open
    for a cause that a later one may not meet, 0 where the last one settled it. `tried_under` and
    `tried_at` are the rules and the time of the last try that failed, or that gave the stored version
    again and left the check open. Neither is stated of a build that wrote the row, whose time is
    its `built_at`."""

    rules: int
    tries: int = 0
    tried_under: int | None = None
    tried_at: datetime | None = None


class TriedFacts(_Member):
    """How many rebuilds of a calculation in a row did not state the cautions of its inputs, and
    when the last one ended (`amounts_check`)."""

    tries: int = 0
    tried_at: datetime | None = None


type Kind = Literal["amount", "ratio", "position"]
"""What a calculation makes of the values of a variable: amounts, a share, a quotient or a relative
change, or a position in a ranking, 1 being first."""


class VariableFacts(_Member):
    """A variable of the rows of a calculation: the `step` of this version's definition that wrote
    it, `None` where a version under it did or its source has it, the `kind` of its values, `None`
    where the steps do not tell, and the `amount` they are, `None` for one computed from amounts of
    several kinds, or of a kind not known."""

    step: str | None = None
    kind: Kind | None = None
    amount: SeriesAmount | None = None


type Prices = Literal["current", "constant"]


class SeriesFacts(_Member):
    """A series of money: its `name` (`price_basis.native_prices`), and the `sources` it is from."""

    name: str
    sources: tuple[str, ...]


class DeclaredFacts(_Member):
    """The `variables` for whose series `amount` is declared."""

    variables: tuple[str, ...]
    amount: SeriesAmount


class RateFacts(_Member):
    """A native `unit` of no money, and the currency that the exchange rate in it converts `into`."""

    unit: str | None = None
    into: RateCurrency | None = None


class DivisorFacts(_Member):
    """The `word` for what the values of the `variables` are divided by, `None` for amounts. The
    variable `None` is each one of a base version that no entry lists."""

    word: str | None = None
    variables: tuple[str | None, ...]


class StatedFacts(_Member):
    """The prices that the `measurementQualifier` of a base version's variables states: `prices`
    for every variable but those of `variables`, which has each one's own."""

    prices: Prices | None = None
    variables: Mapping[str, Prices | None] = {}


class AmountsFacts(_Member):
    """What is known of the native units of money of the rows, as `price_basis.NativePrices` has it.
    Each list is sorted. A series is known by its dataset where no variable is."""

    prices: tuple[Prices | None, ...] = ()
    series: tuple[SeriesFacts | str, ...] = ()
    amounts: tuple[SeriesAmount | None, ...] = ()
    in_dollars: tuple[str | None, ...] = ()
    in_constant_dollars: tuple[str | None, ...] = ()
    places: tuple[str | None, ...] = ()
    unnamed: bool = False
    in_percent: bool = False
    unsaid: tuple[SeriesFacts | str, ...] = ()
    rates: tuple[RateFacts, ...] = ()
    by_variable: tuple[DeclaredFacts, ...] = ()
    unsure_at: tuple[str, ...] = ()
    not_amounts: tuple[str, ...] = ()
    per: tuple[DivisorFacts, ...] = ()
    stated: StatedFacts | None = None


class UnitFacts(_Member):
    """The words for a `unit` of the rows of the variable `stat_var`, as the build made them from the
    names it read: the `label`, `None` for a unit with none, and the words of both `sides` of a
    quotient whose label names them. `unit` is the text that a file gives the cell, `None` for an
    empty one."""

    stat_var: str
    unit: str | None = None
    label: str | None = None
    sides: tuple[str, str] | None = None


class FindingKind(StrEnum):
    """What a finding is. A kind that has the name of a warning code is that of every warning with
    the code, whichever build or check states it."""

    # Named as the code of their warning.
    CURRENCY_NOT_YET_SHARED = "currency_not_yet_shared"
    FIGURES_DIFFER = "figures_differ_from_source"
    LEAVE_OUT_NOTES = "leave_out_notes"
    MEASURES_MIXED = "measures_mixed"
    ONE_YEAR_MEMBERS = "one_year_members"
    PLACES_OVERLAP = "places_or_donors_overlap"
    REPORTERS_SUMMED = "reporters_summed"
    # One of several kinds with a code.
    AMOUNTS_NOT_CHECKED = "amounts_not_checked"
    BASE_YEAR_NOT_CHECKED = "base_year_not_checked"
    CELLS_SHORT = "cells_short"
    CODES_LACKING = "codes_lacking"
    INPUTS_NOT_CHECKED = "inputs_not_checked"
    KEYS_LEFT_OUT = "keys_left_out"
    NEWER_PERIOD = "newer_period"
    PARTIES_LEFT_OUT = "parties_left_out"
    SERIES_FAULT = "series_fault"
    SERIES_NOT_CHECKED = "series_not_checked"
    STORED_FAULT = "stored_fault"
    TOTALS_LEFT_OUT = "totals_left_out"
    YEARS_LACKING = "years_lacking"
    CODED = "coded"
    """Any other, which the code of its warning tells."""


class ZeroFacts(_Member):
    """The `step` of the version that states it counts a year without a row as zero: any of the years
    it takes together, or with `one_year` the first or last of a change, or the one it reads."""

    step: str
    one_year: bool = False


class FindingFacts(_Member):
    """What a build or a check found that one warning of the version states (`Caution`).

    - `kind`: what it is.
    - `cause`: the refusal that a new calculation with the same steps meets, stated by every finding
      that is certain and by no other.
    - `passed_on`: whether an input of the version states it, and the version repeats it.
    - `as_zero`: the step that counts years without a row as zero.
    - `spans_known`: of two measures mixed, whether the years of the figures that mix them are known.
    - `places`: those that a warning names in words alone.
    - `changes`: whose changes a warning is about, each by column, where it is about no others.
    """

    kind: FindingKind
    cause: str | None = None
    passed_on: bool = False
    as_zero: ZeroFacts | None = None
    spans_known: bool = False
    places: tuple[str, ...] = ()
    changes: tuple[Mapping[str, str], ...] = ()


class YearsReported(_Member):
    """The years by which a calculation counts those without a row of a base version as zero
    (`absent_years.BaseYears`).

    - `donors`: the years in which any of some donors reported, by their ids in order with a space
      between them, an empty name for every donor. The ids after `but` are donors that a sum leaves
      out (`absent_years.Among`), and codes have the same form.
    - `codes`: the years in which any donor has an amount under some codes, by the ids of those
      (`absent_years.with_codes`).
    - `recipients`: the first and last year of aid to each recipient, by its id, or to some without
      those left out, by their name as for donors. `None` where the tables do not list one.
    """

    donors: Mapping[str, YearRuns] = {}
    codes: Mapping[str, YearRuns] = {}
    recipients: Mapping[str, tuple[int, int] | None] = {}


class LeftOutFacts(_Member):
    """What one `member` of `column` that a sum leaves out covered, for a sum over the input
    `versions` in id order: `refs`, the other cells whose rows went with it, whether it is a `group`
    of them, and `unstated`, the cells of rows that state no code
    (`dfo_analysis_engine.spec.op_spec.Coverage`). `column` is as the compiled step names it
    (`tree.calculation_plan`). `listed` is whether the sum groups by it, where `refs` has a group's
    own total too."""

    versions: tuple[str, ...]
    column: str
    member: str
    refs: tuple[str, ...] = ()
    group: bool = False
    unstated: tuple[str, ...] = ()
    listed: bool = False


class BuildFacts(_Member):
    """What a build records and no route serves. A base version records its `rules`, `declared`,
    `amounts` and `units` alone.

    - `rules`: the `BUILD_RULES` or, of a derived version, the `CALCULATION_RULES` it was
      made under, 0 for an import of a v1 version.
    - `declared`: the digest of what the declared tables of prices, wrong figures and exclusions had
      for the series under the version (`series_prices.declared_digest`).
    - `check`: how the check of its amounts ended.
    - `amounts`: what is known of the native units of money of its rows. A calculation over the
      version starts from it (`frame_facts`).
    - `units`: the words for the unit of each variable of its rows, which every reader prints
      (`version_units.version_units`). `None` where the build stored none. A quotient that names a
      variable of a calculation, or one of `names`, has no entry, since a chart and a file can call
      that variable otherwise.
    - `variables`: every variable of a calculation's rows, by id.
    - `names`: the label of each id that the rows and their units have and a calculation wrote, and
      of each other variable or code that the version calls otherwise than the graph, by id
      (`variable_names.written_labels`). Its files have them too, and another build of the same
      rows can word them otherwise.
    - `years_reported`: by base version, the years that a mean, a lowest value, a total over years
      or a growth counts as zero where a line has no row. A base of which no step counts such a year
      has no entry.
    - `left_out`: what each member that a sum leaves out covered, by which a rebuild sums the same
      rows, and by which a head is stale once a name covers something else (`builds.staleness`). The version's id depends on it (`version_id.derived_version_id`).
    - `findings`: what each of the version's `warnings` states, in their order. It is empty where
      the code of each tells its kind, as of a base version (`cautions_of`).
    - `input_cautions`: the digest of the cautions that each input version stated when the build
      read them (`cautions_digest`), by its id, without an input that stated none. `None` where it
      is not recorded. Once an input states others, the version is to be stated again
      (`amounts_check.inputs_restated`).
    - `cautions_tried`: the rebuilds since then that did not state the cautions of the inputs.
    """

    rules: int = 0
    declared: str = ""
    check: CheckFacts | None = None
    amounts: AmountsFacts | None = None
    units: tuple[UnitFacts, ...] | None = None
    variables: Mapping[str, VariableFacts] = {}
    names: Mapping[str, str] = {}
    years_reported: Mapping[str, YearsReported] = {}
    left_out: tuple[LeftOutFacts, ...] = ()
    findings: tuple[FindingFacts, ...] = ()
    input_cautions: Mapping[str, str] | None = None
    cautions_tried: TriedFacts = TriedFacts()

    @property
    def written_by(self) -> dict[str, str]:
        """The step that wrote each variable, by the variable's id."""
        return {ref: each.step for ref, each in self.variables.items() if each.step is not None}

    @property
    def written_amounts(self) -> dict[str, SeriesAmount]:
        """What the values of each variable are amounts in, by the variable's id."""
        return {ref: each.amount for ref, each in self.variables.items() if each.amount is not None}


def stored_facts(
    *,
    rows_sha256: str,
    coverage: Mapping[str, object],
    series: Sequence[Mapping[str, object]],
    unit: Mapping[str, object] | None,
    files: Mapping[str, object],
    release: str | None = None,
    title: str | None = None,
    sentence: str | None = None,
    preview: Sequence[Mapping[str, object]] | None = None,
    citation: Sequence[Mapping[str, object]] | None = None,
    dimensions: Sequence[Mapping[str, object]] | None = None,
    warnings: Sequence[Mapping[str, object]] = (),
    party_totals_left_out: Sequence[Mapping[str, object]] | None = None,
    one_year_members: Sequence[Mapping[str, object]] | None = None,
    has_one_year_members: bool = False,
    has_amounts: bool = False,
    amounts_unit: Mapping[str, object] | None = None,
    build: BuildFacts,
) -> dict[str, object]:
    """The document a version stores. A member given as `None` is left out, as are empty
    `warnings`. `unit` is always stated, and its `None` says that the rows are in several units or
    name none. `amounts_unit` is stated only where the version `has_amounts` (`AMOUNT_COLUMNS`), and
    `one_year_members` only where it `has_one_year_members`, `None` included."""
    members: dict[str, object] = {
        "release": release,
        "title": title or None,
        "sentence": sentence or None,
        "rows_sha256": rows_sha256,
        "coverage": coverage,
        "series": series,
        "series_total": len(series),
        "preview": preview,
        "citation": citation,
        "files": files,
        "dimensions": dimensions,
        "warnings": warnings or None,
        "party_totals_left_out": party_totals_left_out,
    }
    return {
        "facts_format": FACTS_FORMAT,
        **{name: value for name, value in members.items() if value is not None},
        "unit": unit,
        **({"amounts_unit": amounts_unit} if has_amounts else {}),
        **({ONE_YEAR_MEMBERS: one_year_members} if has_one_year_members else {}),
        BUILD: build.document,
    }


ONE_YEAR_MEMBERS = "one_year_members"
"""The stored member with the places and parties that a change over a sum adds in one of its two years
alone (`calculation_facts.one_year_facts`). It is `None` where they are not known."""

LABELS_UNREAD = "enrichment_unavailable"
"""The code of the one caution about a version's files alone: some of its labels are missing. No
calculation over the version states it."""

_OF_THE_STATEMENT = ("rules", "check", "findings", "input_cautions", "cautions_tried")
"""The members of `BuildFacts` that a `Statement` has."""

BOUND_MEMBERS = tuple(name for name in BuildFacts.model_fields if name not in _OF_THE_STATEMENT)
"""The members of `BuildFacts` that are bound to the rows or the files of a version."""


@dataclass(frozen=True, slots=True)
class Caution:
    """A caution of a version: the `warning` that a route serves, and the `finding` that the
    warning words. The warning's sentence is made from its `params`, so a rule on what was found
    reads the `finding` and the warning's `code`."""

    warning: Mapping[str, Any]
    finding: FindingFacts

    @classmethod
    def of(cls, warning: Mapping[str, Any]) -> Caution:
        """The caution of a `warning` whose code tells its kind."""
        code = warning["code"]
        kind = FindingKind(code) if code in FindingKind else FindingKind.CODED
        return cls(warning, FindingFacts(kind=kind))


def cautions_of(facts: Mapping[str, object]) -> list[Caution]:
    """The cautions of the version with the stored `facts`."""
    warnings = cast("Sequence[Mapping[str, Any]]", facts.get("warnings") or ())
    findings = build_facts(facts).findings
    if not findings:
        return [Caution.of(warning) for warning in warnings]
    return [Caution(*each) for each in zip(warnings, findings, strict=True)]


def cautions_digest(facts: Mapping[str, object]) -> str:
    """The digest of what a calculation takes from the cautions of an input with the stored `facts`:
    each warning, its sentence included, with its finding, in any order. It is empty where the input
    states none but `LABELS_UNREAD`. It is of the stored JSON, so a member that this instance does
    not know counts too."""
    build = cast("Mapping[str, object]", _in_format(facts).get(BUILD, {}))
    warnings = cast("Sequence[Mapping[str, Any]]", facts.get("warnings") or ())
    findings = cast("Sequence[object]", build.get("findings") or [None] * len(warnings))
    stated = sorted(
        json.dumps(each, sort_keys=True)
        for each in zip(warnings, findings, strict=True)
        if each[0]["code"] != LABELS_UNREAD
    )
    return hashlib.sha256(json.dumps(stated).encode()).hexdigest() if stated else ""


def findings_of(cautions: Sequence[Caution]) -> tuple[FindingFacts, ...]:
    """The `BuildFacts.findings` of a version whose `warnings` are those of `cautions`."""
    told = all(each == Caution.of(each.warning) for each in cautions)
    return () if told else tuple(each.finding for each in cautions)


@dataclass(frozen=True, slots=True)
class Statement:
    """What a version states of its figures that another build of the same rows can state
    otherwise: its `cautions`, the `rules` of its build, how the check of its amounts ended, the
    `input_cautions` that its own were taken from with the rebuilds that did not state them since
    (`cautions_tried`), and its `one_year_members`, by their name, empty where it states none. The
    rows do not tell those members, so a build that computes the sums under them again can say more.
    Every other member of the stored facts is bound to the rows or to the files, which print it."""

    cautions: Sequence[Caution] = ()
    rules: int = 0
    check: CheckFacts | None = None
    input_cautions: Mapping[str, str] | None = None
    cautions_tried: TriedFacts = field(default_factory=TriedFacts)
    one_year_members: Mapping[str, object] = field(default_factory=dict)

    @classmethod
    def of(cls, facts: Mapping[str, object]) -> Statement:
        """The statement of the stored `facts`."""
        build = build_facts(facts)
        return cls(
            cautions=cautions_of(facts),
            rules=build.rules,
            check=build.check,
            input_cautions=build.input_cautions,
            cautions_tried=build.cautions_tried,
            one_year_members={
                name: value for name, value in facts.items() if name == ONE_YEAR_MEMBERS
            },
        )

    def over(self, facts: Mapping[str, object]) -> dict[str, object]:
        """The stored `facts` with this statement in place of theirs. A member that this instance
        does not know stays."""
        of_build = BuildFacts(
            rules=self.rules,
            check=self.check,
            findings=findings_of(self.cautions),
            input_cautions=self.input_cautions,
            cautions_tried=self.cautions_tried,
        )
        build = cast("Mapping[str, object]", _in_format(facts).get(BUILD, {}))
        warnings = [each.warning for each in self.cautions]
        return {
            **{
                name: value
                for name, value in facts.items()
                if name not in ("warnings", ONE_YEAR_MEMBERS)
            },
            **self.one_year_members,
            **({"warnings": warnings} if warnings else {}),
            BUILD: {
                **{name: value for name, value in build.items() if name not in _OF_THE_STATEMENT},
                **of_build.document,
            },
        }


def bound_facts(facts: Mapping[str, object]) -> BuildFacts:
    """What the build with the stored `facts` recorded of its rows and files. The members of its
    `Statement`, the `names` and the `units` are left blank. The files of a version have the `names`
    and the `units` as its first build worded them."""
    blank = BuildFacts()
    return build_facts(facts).model_copy(
        update={name: getattr(blank, name) for name in (*_OF_THE_STATEMENT, "names", "units")}
    )


def _in_format(facts: Mapping[str, object]) -> Mapping[str, object]:
    if (found := facts.get("facts_format")) != FACTS_FORMAT:
        raise StoredFactsError(f"the stored facts have facts_format {found}, not {FACTS_FORMAT}")
    return facts


def public_facts(facts: Mapping[str, object]) -> dict[str, object]:
    """The members of the stored `facts` that a route may serve.

    Raises:
        StoredFactsError: `facts` are not in the form `FACTS_FORMAT`.
    """
    private = {"facts_format", BUILD}
    return {name: value for name, value in _in_format(facts).items() if name not in private}


def served_periods(resolved: Mapping[str, object] | None) -> Mapping[str, object] | None:
    """The `resolved_periods` that a reader gets of a version whose row has those `resolved`, or
    `None` where there are none to state. A base version's are those under `SERVED_PERIODS`. A
    reader gets the periods of a calculation without the newer period that a caution tells of."""
    if resolved is None:
        return None
    if SERVED_PERIODS in resolved:
        return cast("Mapping[str, object]", resolved[SERVED_PERIODS])
    return {name: resolved[name] for name in _DERIVED_PERIODS if name in resolved} or None


def build_facts(facts: Mapping[str, object]) -> BuildFacts:
    """What the build of the version with the stored `facts` recorded for later ones.

    Raises:
        StoredFactsError: `facts` are not in the form `FACTS_FORMAT`.
    """
    return BuildFacts.model_validate(_in_format(facts).get(BUILD, {}))


__all__ = [
    "AMOUNT_COLUMNS",
    "BOUND_MEMBERS",
    "BUILD",
    "BUILD_RULES",
    "CALCULATION_RULES",
    "FACTS_FORMAT",
    "LABELS_UNREAD",
    "ONE_YEAR_MEMBERS",
    "SERVED_PERIODS",
    "AmountsFacts",
    "BuildFacts",
    "Caution",
    "CheckFacts",
    "DeclaredFacts",
    "FindingFacts",
    "FindingKind",
    "Kind",
    "Prices",
    "RateFacts",
    "SeriesFacts",
    "StatedFacts",
    "Statement",
    "StoredFactsError",
    "TriedFacts",
    "UnitFacts",
    "VariableFacts",
    "YearRuns",
    "YearsReported",
    "ZeroFacts",
    "bound_facts",
    "build_facts",
    "build_rules",
    "cautions_digest",
    "cautions_of",
    "findings_of",
    "public_facts",
    "served_periods",
    "stored_facts",
]
