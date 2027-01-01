"""The years without a row that an average over years, or a change between two, counts as zero.

A donor's amounts have a row for each year it gave something, and mostly none for a year it gave
nothing, so an average over the rows alone is one over the years with aid. In a dataset declared so
(`declarations.ABSENT_YEARS_READ_ZERO`) a mean over years counts the years asked for in which the
donor reported (`counted_years`), and so does the lowest value. A change from one year to another
reads zero in either year by the same rule. A total over years has the same value with them. Its
period also covers those next to the years with a row, where every line it adds counts one
(`dfo_analysis_engine.run.missing_years`). All of these leave out:

- A year in which the donor reported nothing of the same measure to that dataset, which the
  release's coverage gives: it began later, stopped, or nobody has reported the year yet. A line
  that adds several donors counts a year in which any of them reported.
- A year in which no donor at all has an amount under the line's codes (`with_codes`): the code
  came into use later, or its figures for the year are not out.
- A year its source has only part of, such as the current one in IATI, which the source's import
  marks (`dfo_data_tools.indexes.source_facts.held_back`) and a coverage read leaves out.
- A year before the first or after the last in which a recipient has any amount in the tables of the
  same publisher (`publisher_variables`): South Sudan has none before 2010, and Chile none after
  2017. A line that adds several recipients counts from the first of them to the last.
- A year outside those the input asked for, which nobody read.
- A year in which a line has rows of group totals alone, which the read of an input left out.
- A year for which only a member that a sum below leaves out (`leave_out`) has any of these. The
  donors, recipients and codes are those still in the sum, as after a filter that keeps the others.
- A year after the last an input has, where its rows are not known to be those of the release that
  gives the coverage (`staleness.rows_of_release`).

An input counts by this rule where each step between it and the mean, total or change keeps rows or
adds them within a year. A value that a step chose, divided or compared can be missing for another
reason, as can an amount whose conversion has no deflator or rate.

A version records the years its donors reported and its codes were in use, and the first and last
year of aid of its recipients (`stored_facts.YearsReported`), so a rebuild of it repeats its
figures (`BaseYears`). A rebuild of a version made under earlier build rules reads the release's
coverage (`resolved_periods.Recorded`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, NamedTuple, Protocol, Self

from dfo_frame_grammar.grammar import STAT_VAR_COLUMN, TIME_PERIOD_COLUMN, VALUE_COLUMN

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_analysis_engine.run.missing_years import ZeroYears
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_analysis_engine.vocabulary.place_type import party_roles_on
from dfo_apis.datasets.analysis.builds.absent_codes import ComputedTree
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.stores.database.stored_facts import YearRuns, YearsReported
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.indexes.code_index.model.declarations import (
    ABSENT_YEARS_READ_ZERO,
    IATI,
    OECD_AID_TABLES,
)
from dfo_data_tools.indexes.code_index.model.five_tuples import row_five_tuple
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FIRST_YEAR_COLUMN, LAST_YEAR_COLUMN
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

_DONORS = frozenset(party_roles_on("origin"))
"""The columns that name a donor: the provider, and in IATI the agency that extends the money."""
_RECIPIENTS = frozenset(party_roles_on("destination"))
_BASIS = ("financialFlowType", "financialObligationType", "nettingBasis")
"""The properties that say on what basis an amount is measured, beside its five-tuple."""

type Codes = frozenset[tuple[str, frozenset[str]]]
"""The values that some columns of codes or variables keep (`with_codes`)."""


class UnderCodes(Protocol):
    """The variables of a base under the codes `kept` and none of `but`, and a name for those
    (`with_codes`)."""

    def __call__(
        self, kept: Codes, but: Codes = frozenset()
    ) -> tuple[frozenset[str], str] | None: ...


@dataclass(frozen=True, slots=True)
class Among:
    """The parties `refs`, or for none every party, without those of `but`."""

    refs: frozenset[str] = frozenset()
    but: frozenset[str] = frozenset()

    @property
    def key(self) -> str:
        """The name `YearsReported` has these parties by."""
        named = " ".join(sorted(self.refs))
        return f"{named} but {' '.join(sorted(self.but))}".lstrip() if self.but else named


@dataclass(frozen=True)
class BaseRead:
    """The base `version` that a result has the rows of, or their sums within a year, and the
    predicates those rows passed. `left_out` are the cells, by column, whose rows a sum leaves
    out."""

    version: Version
    predicates: tuple[Mapping[str, Any], ...]
    without: frozenset[str] = frozenset()
    left_out: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def gone(self, columns: Collection[str]) -> frozenset[str]:
        """The parties of `columns` left out."""
        return frozenset().union(
            *(map(bare_dcid, refs) for column, refs in self.left_out.items() if column in columns)
        )


def base_read(
    under: ComputedTree | None,
    node: Mapping[str, Any],
    *,
    version_of: Callable[[str], Version],
    stored: Callable[[str], ComputedTree | None],
    without: Callable[[str], Collection[str]],
) -> BaseRead | None:
    """What the result of `node` reads, `None` where a step above its base does more than keep rows
    or add them within a year. `under` is the calculation `node` is of, `None` for the one being
    computed. `version_of` finds the version of a root by its content version. `stored` gives the
    tree of a version that is itself a calculation, and `without` the periods in which a base has
    rows of group totals alone."""
    predicates: list[Mapping[str, Any]] = []
    left_out: dict[str, frozenset[str]] = {}
    while "root" not in node:
        verb, parameters = node["op_spec"]["verb"], node["op_spec"]["parameters"]
        if verb == Verb.FILTER:
            if any(each["column"] == VALUE_COLUMN for each in parameters["predicates"]):
                return None
            predicates += parameters["predicates"]
        elif (
            verb != Verb.AGGREGATE
            or parameters["aggregation"] != "sum"
            or TIME_PERIOD_COLUMN not in parameters["group_by"]
        ):
            return None
        else:
            for entry in parameters.get("leave_out") or ():
                refs = {
                    ref
                    for member, covered in entry["covered"].items()
                    for ref in (member, *covered["refs"])
                }
                left_out[entry["column"]] = left_out.get(entry["column"], frozenset()) | refs
        node = node["inputs"]["frame_ref"]
    version = version_of(
        node["frame"]["content_version"]
        if under is None
        else under.roots[node["root"]].dataset.content_version
    )
    if not version.inputs:
        periods = frozenset(without(version.version_id))
        return BaseRead(version, tuple(predicates), periods, left_out)
    if (again := stored(version.version_id)) is None:
        return None
    found = base_read(again, again.tree, version_of=version_of, stored=stored, without=without)
    if found is None:
        return None
    for column, refs in found.left_out.items():
        left_out[column] = left_out.get(column, frozenset()) | refs
    return BaseRead(found.version, (*predicates, *found.predicates), found.without, left_out)


def reported_with(refs: Collection[str], index: CodeIndex) -> tuple[str, ...]:
    """The variables that say in what years a donor reported the amounts `refs`: those of the same
    measure and basis in the same datasets, whatever their codes. Empty where a dataset of theirs is
    not declared to read a year without a row as zero, or one of them is no amount of a flow."""
    rows = [index.statvar_by_dcid(bare_dcid(ref)) for ref in refs]
    kinds: set[object] = set()
    datasets: set[str] = set()
    for row in rows:
        if (
            row is None
            or not row.datasets
            or not ABSENT_YEARS_READ_ZERO.issuperset(row.datasets)
            or _DONORS.isdisjoint(row.observation_properties)
            or row.measurement_denominator is not None
        ):
            return ()
        kinds.add(_measure(row))
        datasets.update(row.datasets)
    return tuple(
        row.dcid
        for row in index.statvars
        if not datasets.isdisjoint(row.datasets) and _measure(row) in kinds
    )


def publisher_variables(refs: Collection[str], index: CodeIndex) -> tuple[str, ...]:
    """Every variable of the tables that say when the recipients of the amounts `refs` had aid:
    their own and, where none of those is IATI's, all of the OECD's."""
    rows = [index.statvar_by_dcid(bare_dcid(ref)) for ref in refs]
    tables = {dataset for row in rows if row is not None for dataset in row.datasets}
    if IATI not in tables:
        tables |= OECD_AID_TABLES
    return tuple(row.dcid for row in index.statvars if not tables.isdisjoint(row.datasets))


def with_codes(refs: Collection[str], index: CodeIndex) -> UnderCodes:
    """A function of the values that some columns keep and of those that a sum leaves out. It gives
    the variables of `refs` whose amounts are still there, and a name for the values. A value is a variable, or a code or one
    above it. The function gives `None` where the values leave out none of `refs`. A column that
    says nothing of `refs`, such as the name of a sum of several, leaves out none.

    A base can have thousands of variables under a few hundred codes, and each line asks for its
    own, so the variables are put under their codes once, and a value is compared with the codes."""
    every = frozenset(map(bare_dcid, refs))
    of_axis: dict[str, dict[str, set[str]]] = {}
    for dcid in every:
        if (row := index.statvar_by_dcid(dcid)) is not None:
            for axis, code in row.constraint_properties.items():
                of_axis.setdefault(axis, {}).setdefault(code, set()).add(dcid)

    @functools.cache
    def under(axis: str, values: frozenset[str]) -> frozenset[str]:
        return frozenset().union(
            *(
                having
                for code, having in of_axis[axis].items()
                if code in values or any(index.code_within(code, value) for value in values)
            )
        )

    def of_codes(kept: Codes, but: Codes = frozenset()) -> tuple[frozenset[str], str] | None:
        found = every
        named: list[str] = []
        for column, values in kept:
            axis = column.removeprefix(STAT_VAR_PREFIX)
            if column == STAT_VAR_COLUMN:
                if of_base := values & every:
                    found &= of_base
                    named.append("|".join(sorted(of_base)))
            elif axis in of_axis:
                found &= under(axis, values)
                named.append("|".join(sorted(values)))
        gone: list[str] = []
        for column, values in but:
            # A sum leaves out the rows with one of these very cells, the codes below among them.
            having = of_axis.get(column.removeprefix(STAT_VAR_PREFIX), {})
            left = (
                values & every
                if column == STAT_VAR_COLUMN
                else frozenset().union(*(having[code] for code in values & having.keys()))
            )
            if left:
                found -= left
                gone.append("|".join(sorted(values)))
        if found == every:
            return None
        name = " ".join(sorted(named))
        return found, f"{name} but {' '.join(sorted(gone))}".lstrip() if gone else name

    return of_codes


class _Source(NamedTuple):
    """Where the years of a base version are read, each by the key that `YearsReported` has it by."""

    donors: Callable[[Among], YearRuns]
    """By `Among.key`."""
    codes: Callable[[str, frozenset[str]], YearRuns]
    """By the name of some codes, and the variables that have them."""
    recipient: Callable[[str], tuple[int, int] | None]
    recipients_but: Callable[[Among], tuple[int, int] | None]
    """Of some recipients without others, by `Among.key`."""


@dataclass(frozen=True, slots=True)
class BaseYears:
    """The years in which the donors of a base version reported, its codes were in use and its
    recipients had aid. They are read from one source: what the version being rebuilt recorded
    (`recorded`), or the release's coverage (`covered`). Each is read once, however many steps ask
    for it, and kept for the version to record (`stated`)."""

    _under: UnderCodes
    _source: _Source
    _donors: dict[str, YearRuns] = field(default_factory=dict)
    _codes: dict[str, YearRuns] = field(default_factory=dict)
    _recipients: dict[str, tuple[int, int] | None] = field(default_factory=dict)

    @classmethod
    def recorded(cls, refs: Collection[str], *, index: CodeIndex, record: YearsReported) -> Self:
        """Those of a base version of the variables `refs`, as `record` has them. A question that the
        recorded build did not ask raises `InputUnreadable`."""

        def held[T](what: str, years: Mapping[str, T], key: str) -> T:
            if key not in years:
                raise InputUnreadable(f"the recorded years of {what} lack {key!r}")
            return years[key]

        source = _Source(
            donors=lambda donors: held("donors", record.donors, donors.key),
            codes=lambda key, _: held("codes", record.codes, key),
            recipient=lambda ref: held("recipients", record.recipients, ref),
            recipients_but=lambda among: held("recipients", record.recipients, among.key),
        )
        return cls(with_codes(refs, index), source)

    @classmethod
    def covered(
        cls,
        refs: Collection[str],
        *,
        index: CodeIndex,
        coverage: Callable[[], CoverageIndex],
        newest: Callable[[], int | None] = lambda: None,
    ) -> Self | None:
        """Those of a base version of the variables `refs`, by the release's `coverage`, `None` where
        `refs` are not declared to read a year without a row as zero (`reported_with`). `newest`
        gives the last year of a donor that the coverage may say anything of, `None` for any."""
        variables = reported_with(refs, index)
        if not variables:
            return None

        rows = [index.statvar_by_dcid(bare_dcid(ref)) for ref in refs]
        datasets = {dataset for row in rows if row is not None for dataset in row.datasets}

        def left(among: Among, every: Callable[[], Iterable[str]], axis: RoleAxis) -> set[str]:
            """The parties of `among`, those of `every` where it names none, without the group
            totals, which include the amounts of a party left out."""
            return {
                ref
                for ref in (among.refs or frozenset(map(bare_dcid, every()))) - among.but
                if (row := index.parties.get(ref)) is None
                or row.kind_over(axis, datasets) != "total"
            }

        def every_donor() -> list[Any]:
            return coverage().grouped(by=("donor",), variables=variables)["donor"].to_pylist()

        def of_donors(among: Among) -> YearRuns:
            donors, last = among.refs, newest()
            if among.but and not (donors := frozenset(left(among, every_donor, "origin"))):
                return ()
            held = coverage().years_held(
                variables=variables, bound={"donor": donors} if donors else {}
            ) & coverage().years_held(variables=list(map(bare_dcid, refs)))
            return runs(year for year in held if last is None or year <= last)

        @functools.cache
        def spans() -> dict[str, tuple[int, int]]:
            held = coverage().grouped(by=("recipient",), variables=publisher_variables(refs, index))
            return {
                row["recipient"]: (row[FIRST_YEAR_COLUMN], row[LAST_YEAR_COLUMN])
                for row in held.to_pylist()
            }

        def of_recipients(among: Among) -> tuple[int, int] | None:
            return _span([spans().get(ref) for ref in left(among, spans, "destination")])

        source = _Source(
            donors=of_donors,
            codes=lambda _, under: runs(coverage().years_held(variables=under)),
            recipient=lambda ref: spans().get(ref),
            recipients_but=of_recipients,
        )
        return cls(with_codes(refs, index), source)

    @property
    def stated(self) -> YearsReported:
        """The years read so far."""
        return YearsReported(
            donors=dict(self._donors),
            codes=dict(self._codes),
            recipients=dict(self._recipients),
        )

    def reported(self, donors: Among) -> frozenset[int]:
        """The years in which any of `donors` reported."""
        if donors.key not in self._donors:
            self._donors[donors.key] = self._source.donors(donors)
        return years_in(self._donors[donors.key])

    def in_use(self, codes: Codes, but: Codes = frozenset()) -> frozenset[int] | None:
        """The years in which any donor has an amount under `codes` and none of `but`, `None` where
        they leave out no variable of the base."""
        if (under := self._under(codes, but)) is None:
            return None
        variables, key = under
        if key not in self._codes:
            self._codes[key] = self._source.codes(key, variables)
        return years_in(self._codes[key])

    def received(self, recipients: Among) -> tuple[int, int] | None:
        """The first and the last year in which any of `recipients` had aid, `None` for those of no
        name and where the tables do not list one of them."""
        if recipients.but:
            if recipients.key not in self._recipients:
                self._recipients[recipients.key] = self._source.recipients_but(recipients)
            return self._recipients[recipients.key]
        for ref in recipients.refs:
            if ref not in self._recipients:
                self._recipients[ref] = self._source.recipient(ref)
        return _span([self._recipients[ref] for ref in recipients.refs])


def _span(spans: Collection[tuple[int, int] | None]) -> tuple[int, int] | None:
    """The first and last year of `spans` together, `None` for none and where one is not known."""
    known = [span for span in spans if span is not None]
    if not known or len(known) < len(spans):
        return None
    return min(first for first, _ in known), max(last for _, last in known)


def _measure(row: StatVarRow) -> tuple[object, ...]:
    return row_five_tuple(row), *(row.constraint_properties.get(name) for name in _BASIS)


def counted_years(
    read: BaseRead,
    definition: Mapping[str, Any],
    *,
    reported: Callable[[Among], frozenset[int]],
    in_use: Callable[[Codes, Codes], frozenset[int] | None],
    received: Callable[[Among], tuple[int, int] | None],
) -> ZeroYears | None:
    """The years without a row that a step over years of `read` counts as zero. `None` where the
    input states one year, or its steps keep none of its donors.

    `definition` is that of its base, as either identity version writes it. `reported` gives the
    years in which any of some donors reported. `in_use` gives those in which any donor has an
    amount under some codes and none of others, `None` where they leave out no variable of the
    base. `received` gives the first and last year in which any of some recipients had aid,
    `None` where that is not known."""
    window = definition.get("requested_window") or definition.get("window") or {}
    first, last = (
        window.get("start_year", window.get("from")),
        window.get("end_year", window.get("to")),
    )
    if window.get("kind") == "latest":
        return None
    roles = definition.get("entities") or definition.get("roles") or {}
    named: frozenset[str] | None = None
    donor_keys = ("provider", "origin", *sorted(_DONORS))
    if bound := next((roles[key] for key in donor_keys if roles.get(key)), None):
        named = frozenset(map(bare_dcid, [bound] if isinstance(bound, str) else bound))
    to: frozenset[str] = frozenset()
    if bound := next(
        (roles[key] for key in ("recipient", "destination", *_RECIPIENTS) if roles.get(key)), None
    ):
        to = frozenset(map(bare_dcid, [bound] if isinstance(bound, str) else bound))
    periods = [each for each in read.predicates if each["column"] == TIME_PERIOD_COLUMN]
    for each in read.predicates:
        if each["kind"] == "category_match" and each["column"] in _RECIPIENTS:
            kept = frozenset(map(bare_dcid, each["values"]))
            to = to & kept or kept
    # A predicate on the kind or level of a donor names none, so only a line of one donor tells.
    told = True
    for each in read.predicates:
        column = each["column"]
        if not column.removeprefix(STAT_VAR_PREFIX).startswith(tuple(_DONORS)):
            continue
        if each["kind"] != "category_match" or column not in _DONORS:
            told = False
            continue
        kept = frozenset(map(bare_dcid, each["values"]))
        named = kept if named is None else named & kept
    no_donor, no_recipient = read.gone(_DONORS), read.gone(_RECIPIENTS)
    if named is not None and not (named := named - no_donor):
        return None
    pooled_donors = Among(named or frozenset(), but=no_donor)
    pooled_recipients = Among(to - no_recipient, but=no_recipient)
    no_code = frozenset(
        (column, frozenset(map(bare_dcid, refs)))
        for column, refs in read.left_out.items()
        if _is_code(column)
    )

    coded = [
        (each["column"], frozenset(map(bare_dcid, each["values"])))
        for each in read.predicates
        if each["kind"] == "category_match" and _is_code(each["column"])
    ]

    def of_line(cells: Mapping[str, str]) -> frozenset[int]:
        own = frozenset(bare_dcid(cell) for column, cell in cells.items() if column in _DONORS)
        described = any(
            column.removeprefix(STAT_VAR_PREFIX).startswith(tuple(_DONORS)) for column in cells
        )
        if not own and (described or not told):
            return frozenset()
        of_cells = [
            (column, frozenset({bare_dcid(cell)}))
            for column, cell in cells.items()
            if _is_code(column)
        ]
        recipients = frozenset(
            bare_dcid(cell) for column, cell in cells.items() if column in _RECIPIENTS
        )
        span = received(Among(recipients) if recipients else pooled_recipients)
        used = in_use(frozenset((*coded, *of_cells)), no_code)
        return frozenset(
            year
            for year in reported(Among(own) if own else pooled_donors)
            if (used is None or year in used)
            and (span is None or span[0] <= year <= span[1])
            and str(year) not in read.without
            and all(passes(year, each) for each in periods)
        )

    low, high = _bounds(periods)
    return ZeroYears(
        of_line=of_line,
        first=max((year for year in (first, low) if year is not None), default=None),
        last=min((year for year in (last, high) if year is not None), default=None),
    )


def _is_code(column: str) -> bool:
    """Whether `column` has the variable of an amount or one of its codes, and no party or place."""
    if column == STAT_VAR_COLUMN:
        return True
    return column.startswith(STAT_VAR_PREFIX) and not column.removeprefix(
        STAT_VAR_PREFIX
    ).startswith("financing")


def passes(year: int, predicate: Mapping[str, Any]) -> bool:
    """Whether a filter by the period `predicate` keeps `year`."""
    if predicate["kind"] == "category_match":
        return str(year) in predicate["values"]
    if predicate["kind"] != "ordered_threshold":
        return False
    value = int(str(predicate["value"])[:4])
    return {
        "gt": year > value,
        "gte": year >= value,
        "lt": year < value,
        "lte": year <= value,
        "eq": year == value,
        "ne": year != value,
    }[predicate["op"]]


def _bounds(periods: Iterable[Mapping[str, Any]]) -> tuple[int | None, int | None]:
    """The first and last years that the predicates `periods` ask for."""
    lows: list[int] = []
    highs: list[int] = []
    for each in periods:
        if each["kind"] == "category_match":
            years = [int(str(value)[:4]) for value in each["values"]]
            lows.append(min(years))
            highs.append(max(years))
        elif each["kind"] == "ordered_threshold":
            value, op = int(str(each["value"])[:4]), each["op"]
            if op in ("gt", "gte", "eq"):
                lows.append(value + (op == "gt"))
            if op in ("lt", "lte", "eq"):
                highs.append(value - (op == "lt"))
    return max(lows, default=None), min(highs, default=None)


def runs(years: Iterable[int]) -> YearRuns:
    """`years` as the first and last of each run of consecutive years."""
    ordered = sorted(years)
    starts = [now for before, now in pairwise(ordered) if now != before + 1]
    ends = [before for before, now in pairwise(ordered) if now != before + 1]
    return tuple(zip(ordered[:1] + starts, ends + ordered[-1:], strict=True))


def years_in(found: YearRuns) -> frozenset[int]:
    """The years of `found`, as `runs` states them."""
    return frozenset(year for first, last in found for year in range(first, last + 1))


__all__ = [
    "Among",
    "BaseRead",
    "BaseYears",
    "Codes",
    "base_read",
    "counted_years",
    "reported_with",
    "runs",
    "with_codes",
    "years_in",
]
