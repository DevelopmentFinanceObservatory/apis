"""The members a change between two years has a figure for in one of them alone.

A `growth` over a sum compares two totals. A donor that the first total adds and the second has
no row for moves the change by its whole amount, and neither total shows it. `growth` names an
entity of its own that lacks a year (`endpoint_missing`); the members a sum below it pooled are
gone from the rows it reads. This module reads them from the rows each sum added.

The sums read are those the change is made of: the `aggregate` with aggregation `sum` below the
`growth`, and below that sum the next one, through any `filter` between them (`carries_sums`). A
row counts only when it is part of a total the change compares, so a member left out of the sum,
or a row a filter or a later sum dropped, counts nowhere (`_rows_behind`). A root that is itself
a sum has the rows its caller gives for it (`policy.Policy.root_sums`). A change over any other
step's result, or over a root read already summed, has no such rows, and nothing is stated for it.

A role's members are its places or flow parties (`_members_only`). A party total and an
unallocated residual are none, and a place column with no type column may hold regions beside
their countries, so it is not read. Each role is stated apart, since a row has one member of
each and two roles' amounts count the same rows.

Given `Memberships`, a place is told from a region by them, and a sum may keep a party total in
one year alone. A member inside that total has its figure there, so a role is not stated where a
total that stays may include one of its one-year members.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, VALUE_COLUMN, UnitCell
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dfo_analysis_engine.kernel.columnar import distinct, group_rows, in_periods
from dfo_analysis_engine.kernel.common import party_classes
from dfo_analysis_engine.kernel.memberships import Memberships
from dfo_analysis_engine.kernel.party_totals import PartyCells, totals_over
from dfo_analysis_engine.run.summary import facts_json
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.verbs.growth import GrowthResult
from dfo_analysis_engine.vocabulary.place_type import (
    PARTY_ROLES,
    TOTAL_KIND,
    TYPED_ROLES,
    PartyKind,
    kind_column,
    type_column,
)
from dfo_analysis_engine.vocabulary.sums import summed_total

__all__ = [
    "MAX_GROUPS",
    "MAX_NAMED",
    "Change",
    "MemberFigure",
    "OneYearGroup",
    "OneYearMembers",
    "RootRead",
    "SummedRows",
    "YearFigures",
    "carries_sums",
    "change_of",
    "newest_known",
    "one_year_members",
    "reaches",
]

MAX_GROUPS = 100
"""The most groups one entry lists."""

MAX_NAMED = 3
"""The most members one group names for one year."""

_PARTY_KIND: PartyKind = "party"

type _Key = tuple[str, ...]


class MemberFigure(BaseModel):
    """One member and the sum of its rows in the one year it has any."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    member: str
    amount: float


class YearFigures(BaseModel):
    """The members with a figure in this year and none in the other."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int = Field(ge=0)
    amount: float = Field(description="the sum of every counted member's figures")
    largest: list[MemberFigure] = Field(
        description=f"the {MAX_NAMED} counted members of largest absolute amount, largest first"
    )


class OneYearGroup(BaseModel):
    """One change and the members behind it that have a figure in one of its two years."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: dict[str, str] = Field(
        description="the entity whose change it is, by role column; empty for the one change "
        "of an ungrouped total"
    )
    value_start: float = Field(description="the total of `window_start`")
    value_end: float = Field(description="the total of `window_end`")
    start_only: YearFigures
    end_only: YearFigures


class RootRead(BaseModel):
    """The dataset version a root reads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    spec_id: str
    content_version: str
    base_content_version: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="the version `content_version` was summed from, where it was",
    )


class OneYearMembers(BaseModel):
    """For one change and one role its sums pooled, the members with a figure in one of the two
    years alone. Two roles of one change count the same rows, so their amounts do not add."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    frame: FrameRef = Field(description="the frame of totals the change reads")
    roots: list[RootRead] = Field(
        description="the dataset versions the change's rows come from. In each group listed, "
        "every member of `role` whose rows of these the totals add, with a figure in one of the "
        "two years alone, is named or counted"
    )
    window_start: str
    window_end: str
    end_is_latest: bool = Field(
        description="whether `window_end` is the newest year the sources of `roots` report for "
        "the variables read, whatever years were asked for, so a missing figure may be one not "
        "yet published. A year reported in part counts and a projected one does not. False when "
        "a later year is reported, and when the newest year is not known"
    )
    role: str = Field(description="the role column whose members these are")
    groups_compared: int = Field(
        ge=0,
        description="how many groups the change compares that the answer's frame holds, with "
        "such a member or without; those with one are `groups` and `groups_omitted`",
    )
    unit: str | dict[str, JsonValue] | None = Field(description="the unit of every amount")
    groups: list[OneYearGroup] = Field(
        description=f"at most {MAX_GROUPS} of the groups with such a member that the answer's "
        "frame holds, those whose `end_only` amount less their `start_only` amount is the "
        "largest share of their absolute change first"
    )
    groups_omitted: int = Field(
        ge=0,
        description="how many more groups have such a member; each has a share no larger than "
        "that of the last group listed",
    )


@dataclass(frozen=True, kw_only=True)
class SummedRows:
    """The rows one sum added, after its totals, units and left-out members, and the columns it
    grouped them by."""

    rows: pa.Table = field(repr=False)
    group_by: tuple[str, ...]


def carries_sums(verb: object, *, wanted: bool) -> bool:
    """Whether the sums below a step of `verb` are read: a `growth`'s are, and a `filter`'s and
    an `aggregate`'s where the step above reads its own (`wanted`)."""
    return verb == "growth" or (wanted and verb in ("filter", "aggregate"))


@dataclass(frozen=True, kw_only=True)
class _Group:
    value_start: float
    value_end: float
    # Each one-year member's amount, by the year it has.
    start_only: dict[str, float] = field(default_factory=dict)
    end_only: dict[str, float] = field(default_factory=dict)

    def share(self) -> float:
        """How large the one-year amounts are beside the change."""
        net = abs(summed_total([*self.end_only.values(), *(-v for v in self.start_only.values())]))
        change = abs(self.value_end - self.value_start)
        if change:
            return net / change
        return float("inf") if net else 0.0


@dataclass(frozen=True, kw_only=True)
class Change:
    """One `growth`'s totals and, per role its sums pooled, the groups with a one-year member."""

    frame: FrameRef
    window_start: str
    window_end: str
    columns: tuple[str, ...]
    unit: UnitCell | None
    end_is_latest: bool
    roots: tuple[RootRead, ...]
    # The key of every group compared, those with a one-year member among them.
    compared: tuple[_Key, ...] = field(repr=False)
    roles: Mapping[str, Mapping[_Key, _Group]] = field(repr=False)


def change_of(
    growth: GrowthResult,
    *,
    totals: Frame,
    ref: FrameRef,
    sums: Sequence[SummedRows],
    roots: tuple[RootRead, ...],
    newest_year: int | None,
    memberships: Memberships | None = None,
) -> Change:
    """The one-year members behind `growth`, which read the frame `totals` named `ref`, whose
    rows are the totals of the first of `sums`, each sum reading the totals of the next.
    `newest_year` is the newest year the sources of `roots` report, None when it is unknown."""
    start, end = growth.window_start, growth.window_end
    keyed = [
        (tuple(value for _, value in one.entity_key), one.value_start, one.value_end)
        for one in growth.entity_growths
    ]
    columns = tuple(column for column, _ in growth.entity_growths[0].entity_key)
    behind = _rows_behind(
        totals.table.filter(in_periods(totals.table, (start, end))),
        pa.table(
            {
                column: pa.array([key[at] for key, _, _ in keyed], pa.string())
                for at, column in enumerate(columns)
            }
        ),
        columns,
    )
    roles: dict[str, dict[_Key, _Group]] = {}
    for summed in sums:
        # A column that describes a grouped one, such as a party's kind, can read otherwise in the
        # total than in the rows, so entities are told apart by the grouped columns alone.
        places = [at for at, column in enumerate(columns) if column in summed.group_by]
        entities = {tuple(key[at] for at in places): key for key, _, _ in keyed}
        if len(entities) < len(keyed):
            break
        by = tuple(columns[at] for at in places)
        rows = summed.rows.filter(in_periods(summed.rows, (start, end)))
        behind = _rows_behind(rows, behind, summed.group_by)
        for role in TYPED_ROLES:
            members = (
                _members_only(behind, role, memberships=memberships)
                if role not in summed.group_by
                else None
            )
            if members is None:
                continue
            alone = _one_year_amounts(members, (*by, role))
            if memberships is not None and _inside_a_total(
                {key[-1] for key, _, _ in alone}, behind, role, memberships=memberships
            ):
                continue
            groups = {key: _Group(value_start=first, value_end=last) for key, first, last in keyed}
            for (*key, member), period, amount in alone:
                group = groups[entities[tuple(key)]]
                held = group.start_only if period == start else group.end_only
                held[member] = amount
            roles[role] = {
                key: group for key, group in groups.items() if group.start_only or group.end_only
            }
    return Change(
        frame=ref,
        window_start=start,
        window_end=end,
        columns=columns,
        unit=growth.resolved_unit,
        end_is_latest=reaches(end, newest_year),
        roots=roots,
        compared=tuple(key for key, _, _ in keyed),
        roles=roles,
    )


def newest_known(years: Collection[int | None]) -> int | None:
    """The newest of `years`, those of several sources, `None` where one of them is not known."""
    known = [year for year in years if year is not None]
    return max(known) if known and len(known) == len(years) else None


def reaches(period: str, newest_year: int | None) -> bool:
    """Whether `period` is a year and `newest_year` is known and not after it. A shorter period
    of the newest year may have later ones, which a year does not tell."""
    return (
        newest_year is not None
        and len(period) == 4
        and period.isdecimal()
        and int(period) >= newest_year
    )


def _rows_behind(rows: pa.Table, totals: pa.Table, columns: Sequence[str]) -> pa.Table:
    """The `rows` whose `columns` name one of `totals`, with their value and string columns
    alone, since a join takes no struct column such as a unit."""
    keys = list(dict.fromkeys(columns))
    if not keys:
        return rows
    held = [
        name
        for name in rows.column_names
        if name == VALUE_COLUMN or pa.types.is_string(rows.schema.field(name).type)
    ]
    return rows.select(held).join(totals.select(keys), keys=keys, join_type="left semi")


def _members_only(rows: pa.Table, role: str, *, memberships: Memberships | None) -> pa.Table | None:
    """The rows of `role`'s members, None where `rows` cannot tell a member from a group of
    them."""
    if memberships is not None and role not in PARTY_ROLES and role in rows.column_names:
        told = all(memberships.single(role, place) for place in distinct(rows, role))
        return rows if told else None
    described = kind_column(role) if role in PARTY_ROLES else type_column(role)
    if role not in rows.column_names or described not in rows.column_names:
        return None
    if role not in PARTY_ROLES:
        return rows
    return rows.filter(pc.equal(rows.column(described), pa.scalar(_PARTY_KIND, pa.string())))


def _inside_a_total(
    members: Collection[str], rows: pa.Table, role: str, *, memberships: Memberships
) -> bool:
    """Whether a party total of `rows` may include amounts of any of `members` of `role`."""
    if not members or role not in PARTY_ROLES:
        return False
    classes = party_classes(rows, role)
    kinds = rows.column(kind_column(role))
    totals = distinct(rows.filter(pc.equal(kinds, pa.scalar(TOTAL_KIND, pa.string()))), role)
    return bool(
        totals_over(
            {ref: PartyCells(TOTAL_KIND, classes.get(ref)) for ref in totals},
            {ref: PartyCells(_PARTY_KIND, classes.get(ref)) for ref in members},
            members=memberships.parties,
        )
    )


def _one_year_amounts(rows: pa.Table, columns: Sequence[str]) -> list[tuple[_Key, str, float]]:
    """Each combination of `columns` with rows in one period alone, that period, and the sum of
    those rows. `rows` has two periods at most."""
    bounds = rows.group_by(list(columns)).aggregate(
        [(TIME_PERIOD_COLUMN, "min"), (TIME_PERIOD_COLUMN, "max")]
    )
    alone = bounds.filter(
        pc.equal(
            bounds.column(f"{TIME_PERIOD_COLUMN}_min"), bounds.column(f"{TIME_PERIOD_COLUMN}_max")
        )
    )
    held = _rows_behind(rows, alone, columns)
    amounts: dict[tuple[_Key, str], list[float]] = {}
    for *key, period, value in zip(
        *(held.column(name).to_pylist() for name in (*columns, TIME_PERIOD_COLUMN, VALUE_COLUMN)),
        strict=True,
    ):
        amounts.setdefault((cast("_Key", tuple(key)), cast("str", period)), []).append(
            cast("float", value)
        )
    return [(key, period, summed_total(values)) for (key, period), values in amounts.items()]


def one_year_members(changes: Iterable[Change], frame: Frame) -> tuple[OneYearMembers, ...] | None:
    """The entries of `changes` with a one-year member, each cut to the groups `frame`, the
    answer's, names where it has every column of the group's key. None when no change pooled a
    role whose members its rows tell."""
    read = [change for change in changes if change.roles]
    if not read:
        return None
    entries: list[OneYearMembers] = []
    for change in read:
        answered = _keys_of(frame, change.columns)
        for role, groups in change.roles.items():
            entry = _entry(change, role, groups, answered=answered)
            # The relative and the absolute change of one total state the same entry.
            if entry is not None and entry not in entries:
                entries.append(entry)
    return tuple(entries)


def _keys_of(frame: Frame, columns: Sequence[str]) -> Collection[_Key] | None:
    """The distinct keys of `columns` in `frame`, None where it lacks one or none is asked."""
    if not columns or not set(columns) <= set(frame.columns):
        return None
    keys = group_rows(frame.table, columns).keys
    return set(
        zip(*(cast("list[str]", keys.column(name).to_pylist()) for name in columns), strict=True)
    )


def _entry(
    change: Change,
    role: str,
    groups: Mapping[_Key, _Group],
    *,
    answered: Collection[_Key] | None,
) -> OneYearMembers | None:
    held = [(key, group) for key, group in groups.items() if answered is None or key in answered]
    if not held:
        return None
    held.sort(key=lambda one: (-one[1].share(), one[0]))
    return OneYearMembers(
        frame=change.frame,
        roots=list(change.roots),
        window_start=change.window_start,
        window_end=change.window_end,
        end_is_latest=change.end_is_latest,
        role=role,
        groups_compared=sum(1 for key in change.compared if answered is None or key in answered),
        unit=cast("str | dict[str, JsonValue] | None", facts_json(change.unit)),
        groups=[
            OneYearGroup(
                key=dict(zip(change.columns, key, strict=True)),
                value_start=group.value_start,
                value_end=group.value_end,
                start_only=_figures(group.start_only),
                end_only=_figures(group.end_only),
            )
            for key, group in held[:MAX_GROUPS]
        ],
        groups_omitted=max(len(held) - MAX_GROUPS, 0),
    )


def _figures(amounts: Mapping[str, float]) -> YearFigures:
    largest = sorted(amounts.items(), key=lambda one: (-abs(one[1]), one[0]))[:MAX_NAMED]
    return YearFigures(
        count=len(amounts),
        amount=summed_total(list(amounts.values())),
        largest=[MemberFigure(member=member, amount=amount) for member, amount in largest],
    )
