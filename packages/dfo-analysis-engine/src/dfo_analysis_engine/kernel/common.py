"""Narrow a frame to the caller's scope and resolve its unit and facets before any verb computes.

Every verb refuses unit or facet heterogeneity, since summing dollars and percentages fails
silently. Exceptions map to refusals only in `run.engine_refusals`, never inside the engine.

Where two sides or endpoint years partly overlap, a verb proceeds when each output row is complete
in itself, leaves out and records the rest, and refuses when nothing is left (for `share_of`, also
when a key or period the result would have has no share). A zero denominator refuses `share_of`, but
`quotient_of` drops that cell.
"""

from __future__ import annotations

import bisect
import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal, cast, get_args

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, unit_cells, unit_codes
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
    cell_sort_key,
)

from dfo_analysis_engine.kernel.columnar import (
    constant,
    count_distinct,
    distinct,
    frame_from_columns,
    group_rows,
)
from dfo_analysis_engine.kernel.party_totals import (
    PartyMembers,
    TotalGap,
    largest_gap,
    totals_left_out,
)
from dfo_analysis_engine.vocabulary.place_type import (
    ATTRIBUTE_WORDS,
    PARTY_KINDS,
    PARTY_ROLES,
    PRIVATE_CLASS,
    TOTAL_KIND,
    UNTYPED,
    WHOLE_CELL,
    PartyClass,
    PartyKind,
    at_one_level,
    attribute_columns,
    class_column,
    described_role,
    enrichment_columns,
    kind_column,
    type_column,
    whole_column,
)
from dfo_analysis_engine.vocabulary.sums import summed_total

# Why a narrowing step drops rows. A heterogeneous facet always refuses, so there is none for it.
ExclusionReason = Literal[
    "unit_unbound",
    "unit_not_selected",
    "entity_not_selected",
    "outside_window",
    "endpoint_missing",
    "zero_or_sign_crossing_base",
    "non_finite",
    "predicate",
    "unmatched_key",
    "period_unmatched",
    "beyond_limit",
    "zero_denominator",
    "party_total",
    "party_residual",
]

# None for a single-input verb.
ExclusionSide = Literal["numerator", "denominator", "left", "right"]

# Reasons for missing or unusable data, as against the caller's selection or choice. A record under
# one names each observation group it dropped.
DATA_GAP_REASONS: frozenset[ExclusionReason] = frozenset(
    {
        "unit_unbound",
        "endpoint_missing",
        "zero_or_sign_crossing_base",
        "non_finite",
        "unmatched_key",
        "period_unmatched",
        "zero_denominator",
    }
)

# `()` for a call with no key.
type KeyPairs = tuple[tuple[str, str], ...]

type GapReason = Literal[
    "first_year_missing", "last_year_missing", "no_rate", "no_figure_in_period"
]
type SeriesRows = tuple[tuple[tuple[str, str], ...], int]

# Field metadata that keeps a field out of an engine result's JSON facts (`run.facts_json`).
NOT_A_FACT = "not_a_fact"

# Field metadata that leaves a field out of the facts while it has its empty default.
FACT_WHEN_SET = "fact_when_set"

# Field metadata that leaves a field out of the facts while None, so False is still stated.
FACT_WHEN_KNOWN = "fact_when_known"

# Must match `run.artifact.ENTITY_CAP`; the engine does not import the pydantic model layer.
_ENTITY_CAP = 20

# Every column but the roles. A `reporting_organisation` column is a row attribute, no entity.
_FIXED_COLUMNS = frozenset(
    {
        STAT_VAR_COLUMN,
        TIME_PERIOD_COLUMN,
        VALUE_COLUMN,
        UNIT_COLUMN,
        STATUS_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    }
) | frozenset(FACET_IDENTITY_COLUMNS)


_ISO_SUFFIXES = ("_iso2", "_iso3")

_PLACE_TYPE_CAP = 10

_EXAMPLE_MEMBER_CAP = 3

# Rankings keep members of this kind and leave out the unallocated residuals beside them.
_MEMBER_KIND: PartyKind = "party"
_RESIDUAL_KIND: PartyKind = "residual"

# Any other `{role}_party_class` cell, such as `untyped`, names no class.
_PARTY_CLASSES: frozenset[str] = frozenset(get_args(PartyClass))

_NOT_WHOLE_CELL = "false"


class PlaceLevelsMixedError(Exception):
    """Places or parties that cannot be set side by side (refusal `place_levels_mixed`).

    `column` is the type or kind column and `types` its distinct cells, empty when there is none.
    With `whole_total`, `member_count` members may lie inside that total and `members` names
    examples. Without it, `members` names the first parties with no kind.
    """

    def __init__(
        self,
        *,
        column: str,
        types: Sequence[str],
        whole_total: str | None = None,
        whole_class: str | None = None,
        member_count: int = 0,
        members: Sequence[str] = (),
    ) -> None:
        self.column = column
        self.types = tuple(types)
        self.whole_total = whole_total
        self.whole_class = whole_class
        self.member_count = member_count
        self.members = tuple(members)
        if whole_total is not None:
            message = (
                f"the whole total {whole_total!r} is pooled beside {member_count} members "
                f"it may hold, such as {self.members!r}"
            )
        else:
            message = (
                f"the places typed in {column!r} share no level a filter can keep: {self.types!r}"
            )
        super().__init__(message)


def pooled_roles(frame: Frame, keys: Iterable[str]) -> tuple[str, ...]:
    """The role columns a verb keyed by `keys` sums or averages across.

    A place role whose type column is a key is left out, since grouping by type keeps levels apart.
    A flow party role outside `keys` is always pooled, since parties of one type can total one
    another.
    """
    return _pooled(frame.columns, keys)


def _pooled(columns: Iterable[str], keys: Iterable[str]) -> tuple[str, ...]:
    kept = {*keys, *_FIXED_COLUMNS}
    return tuple(
        column
        for column in columns
        if column not in kept and (column in PARTY_ROLES or type_column(column) not in kept)
    )


def require_one_place_level(frame: Frame, columns: Iterable[str]) -> None:
    """Refuse places at different levels in a role with a place-type column.

    A flow party role passes, since `without_party_totals` reads it.
    """
    _require_one_place_level_in(frame.table, columns)


def require_one_place_level_within(
    frame: Frame, columns: Sequence[str], *, partition_by: Sequence[str]
) -> None:
    """`require_one_place_level` on each partition apart, so places need share a level only within
    one.
    """
    if not partition_by:
        require_one_place_level(frame, columns)
        return
    for rows in partitions_holding_several(frame.table, partition_by, columns):
        _require_one_place_level_in(frame.table.take(rows), columns)


def _require_one_place_level_in(table: pa.Table, columns: Iterable[str]) -> None:
    for column in columns:
        types = type_column(column)
        if column in PARTY_ROLES or types not in table.column_names:
            continue
        cells = distinct(table, types)
        if not at_one_level(cells, place_count=partial(count_distinct, table, column)):
            raise PlaceLevelsMixedError(column=types, types=cells[:_PLACE_TYPE_CAP])


def partitions_holding_several(
    table: pa.Table, partition_by: Sequence[str], columns: Iterable[str]
) -> list[pa.Array]:
    """Rows of each partition with two or more values in one of `columns`, in first-row order.

    A partition with one value in each passes every per-partition check, so is not read.
    """
    present = [column for column in dict.fromkeys(columns) if column in table.column_names]
    if not present or not table.num_rows:
        return []
    groups = group_rows(table, partition_by)
    # `group_rows` numbers its groups as `unit_codes` numbers the partition values.
    codes = unit_codes(
        pa.StructArray.from_arrays(
            [table.column(key).combine_chunks() for key in partition_by], names=list(partition_by)
        )
    ).codes
    counted = (
        pa.table(
            {"partition": codes, **{f"c{at}": table.column(c) for at, c in enumerate(present)}}
        )
        .group_by("partition", use_threads=False)
        .aggregate([(f"c{at}", "count_distinct") for at in range(len(present))])
        .combine_chunks()
    )
    several = pa.array([False] * counted.num_rows)
    for at in range(len(present)):
        several = array_kernel(
            "or",
            several,
            array_kernel("greater", counted.column(f"c{at}_count_distinct").chunk(0), 1),
        )
    held = sorted(
        cast("list[int]", counted.column("partition").chunk(0).filter(several).to_pylist())
    )
    return [
        groups.indices.slice(
            groups.offsets[group], groups.offsets[group + 1] - groups.offsets[group]
        )
        for group in held
    ]


# A summable groupby keeps each code axis it does not sum as a role column `stat_var_<axis>`.
BREAKDOWN_PREFIX = f"{STAT_VAR_COLUMN}_"


@dataclass(frozen=True, kw_only=True)
class FloorGrid:
    """The coverage floor's grid. Published counts still describe all cells when breakdowns are left
    out of it.
    """

    present: int
    expected: int

    @property
    def fraction(self) -> float:
        return self.present / self.expected if self.expected else 1.0

    @property
    def skipped_cell_count(self) -> int:
        return max(self.expected - self.present, 0)


def breakdown_columns(columns: Iterable[str]) -> tuple[str, ...]:
    return tuple(column for column in columns if column.startswith(BREAKDOWN_PREFIX))


def grid_columns(columns: Sequence[str], *, allow_sparse_breakdowns: bool) -> tuple[str, ...]:
    """With `allow_sparse_breakdowns`, `stat_var_<axis>` columns are left out, so an unfilled
    breakdown cell is not a missing one.
    """
    breakdowns = set(breakdown_columns(columns)) if allow_sparse_breakdowns else set()
    return tuple(column for column in columns if column not in breakdowns)


def split_party_totals(
    frame: Frame,
    columns: Iterable[str],
    *,
    ranked: Collection[str] = (),
    keyed: Collection[str] = (),
    told_apart: Collection[str] = (),
    side: ExclusionSide | None = None,
    members: PartyMembers | None = None,
) -> tuple[Frame, Exclusions, dict[str, pa.Table]]:
    """`frame` less the total rows of each flow party in `columns`, with exclusions and those rows.

    Residuals add to a sum but are left out of a ranking with parties. Totals stay where nothing is
    counted twice: a ranked role of totals alone, or a role whose parties are all whole totals.
    Raises `PlaceLevelsMixedError` when a party has no kind, when a summed role has only totals not
    all whole, or when a pooled whole total may include members. With `members`, totals are judged
    per cell by what may overlap (`kernel.party_totals`); `keyed` are all grouping columns and
    `told_apart` those grouped by class or type.
    """
    kept, exclusions, left_out = _party_rows_kept(
        frame,
        frame.table,
        columns,
        ranked=ranked,
        keyed=keyed,
        told_apart=told_apart,
        side=side,
        members=members,
    )
    if kept is None:
        return frame, exclusions, left_out
    kept_frame = Frame.from_table(columns=frame.columns, table=frame.table.take(kept))
    return kept_frame, exclusions, left_out


def without_party_totals(
    frame: Frame,
    columns: Iterable[str],
    *,
    ranked: Collection[str] = (),
    keyed: Collection[str] = (),
    side: ExclusionSide | None = None,
    members: PartyMembers | None = None,
) -> tuple[Frame, Exclusions]:
    kept, exclusions, _ = split_party_totals(
        frame, columns, ranked=ranked, keyed=keyed, side=side, members=members
    )
    return kept, exclusions


def with_gaps(
    exclusions: Exclusions,
    left_out: Mapping[str, pa.Table],
    added: pa.Table,
    *,
    members: PartyMembers | None,
    stays: pa.Array | None = None,
) -> Exclusions:
    if members is None or not left_out:
        return exclusions
    return Exclusions(
        records=tuple(
            replace(
                record,
                gap=largest_gap(left_out[role], added, role=role, members=members, stays=stays),
            )
            if record.reason == "party_total" and (role := next(iter(record.entities))) in left_out
            else record
            for record in exclusions.records
        )
    )


def without_party_totals_within(
    frame: Frame,
    columns: Iterable[str],
    *,
    partition_by: Sequence[str],
    ranked: Collection[str] = (),
    members: PartyMembers | None = None,
) -> tuple[Frame, Exclusions]:
    """`without_party_totals` per partition, so one partition's parties never decide another's.

    A class or type of a role in `columns` does not partition, since a total and its members can
    differ in it.
    """
    columns = tuple(columns)
    partition_by = [
        column
        for column in partition_by
        if column not in ATTRIBUTE_WORDS or described_role(column, columns=columns) is None
    ]
    if not partition_by:
        return without_party_totals(frame, columns, ranked=ranked, members=members)
    table = frame.table
    dropped_rows: list[pa.Array] = []
    records: list[ExclusionRecord] = []
    parties = [column for column in columns if column in PARTY_ROLES]
    for rows in partitions_holding_several(table, partition_by, parties):
        held, dropped, _ = _party_rows_kept(
            frame,
            table.take(rows),
            columns,
            ranked=ranked,
            keyed=partition_by,
            told_apart=(),
            side=None,
            members=members,
        )
        if held is not None:
            is_held = array_kernel("is_in", pa.array(range(len(rows)), type=pa.int64()), held)
            dropped_rows.append(rows.filter(array_kernel("invert", is_held)))
        records.extend(dropped.records)
    if not any(len(rows) for rows in dropped_rows):
        return frame, _merged_records(records)
    keep = array_kernel(
        "invert",
        array_kernel(
            "is_in",
            pa.array(range(table.num_rows), type=pa.int64()),
            pa.concat_arrays(dropped_rows),
        ),
    )
    return Frame.from_table(columns=frame.columns, table=table.filter(keep)), _merged_records(
        records
    )


def _merged_records(records: Sequence[ExclusionRecord]) -> Exclusions:
    merged: dict[
        tuple[ExclusionReason, ExclusionSide | None, tuple[str, ...]], list[ExclusionRecord]
    ] = {}
    for record in records:
        key = (record.reason, record.side, tuple(record.entities))
        merged.setdefault(key, []).append(record)
    out: list[ExclusionRecord] = []
    for (reason, side, roles), group in merged.items():
        named = {
            role: smallest_distinct(value for record in group for value in record.entities[role])
            for role in roles
        }
        # Every party left out is named; only entities are capped.
        parties = (
            None
            if all(record.parties is None for record in group)
            else tuple(sorted({party for record in group for party in record.parties or ()}))
        )
        out.append(
            ExclusionRecord(
                reason=reason,
                row_count=sum(record.row_count for record in group),
                entities={role: values for role, (values, _) in named.items()},
                entities_truncated=any(record.entities_truncated for record in group)
                or any(truncated for _, truncated in named.values()),
                side=side,
                parties=parties,
            )
        )
    return Exclusions(records=tuple(out))


def _party_rows_kept(
    frame: Frame,
    table: pa.Table,
    columns: Iterable[str],
    *,
    ranked: Collection[str],
    keyed: Collection[str],
    told_apart: Collection[str],
    side: ExclusionSide | None,
    members: PartyMembers | None,
) -> tuple[pa.Array | None, Exclusions, dict[str, pa.Table]]:
    """The kept positions (None when all), exclusions and totals left out per role.

    `told_apart` roles are judged first on all rows, since another role's rule can drop the row that
    shows which line has the same amounts.
    """
    positions = pa.array(range(table.num_rows), type=pa.int64())
    exclusions = Exclusions()
    totals: dict[str, pa.Table] = {}
    original = table
    for column in sorted(dict.fromkeys(columns), key=lambda column: column not in told_apart):
        judged = original if column in told_apart else table
        if column not in PARTY_ROLES or count_distinct(judged, column) < 2:
            continue
        kinds = kind_column(column)
        if kinds not in frame.columns:
            raise PlaceLevelsMixedError(column=kinds, types=())
        cells = distinct(judged, kinds)
        if not PARTY_KINDS.issuperset(cells):
            raise PlaceLevelsMixedError(
                column=kinds,
                types=cells[:_PLACE_TYPE_CAP],
                members=_parties_without_kind(judged, column),
            )
        if cells == [TOTAL_KIND] and (column in ranked or members is None):
            if column in ranked or _all_whole(judged, column):
                continue
            raise PlaceLevelsMixedError(column=kinds, types=cells)
        left_out: list[tuple[ExclusionReason, PartyKind]] = [("party_total", TOTAL_KIND)]
        if column in ranked and _MEMBER_KIND in cells:
            left_out.append(("party_residual", _RESIDUAL_KIND))
        for reason, kind in left_out:
            judged = original if column in told_apart else table
            is_dropped = array_kernel(
                "equal", judged.column(kinds).combine_chunks(), pa.scalar(kind, pa.string())
            )
            if kind == TOTAL_KIND and column not in ranked:
                is_dropped = (
                    _totals_left_out(
                        judged, role=column, is_total=is_dropped, keyed=column in keyed
                    )
                    if members is None
                    else totals_left_out(
                        judged,
                        role=column,
                        members=members,
                        keyed_by=(*keyed, TIME_PERIOD_COLUMN) if column in keyed else None,
                    )
                )
            if judged is not table:
                is_dropped = is_dropped.take(positions)
            dropped = table.filter(is_dropped)
            if not dropped.num_rows:
                continue
            parties = distinct(dropped, column)
            exclusions = record_counted_exclusion(
                exclusions,
                reason=reason,
                row_count=dropped.num_rows,
                entities={column: parties},
                parties=tuple(parties),
                side=side,
            )
            if kind == TOTAL_KIND:
                totals[column] = dropped
            keep = array_kernel("invert", is_dropped)
            table = table.filter(keep)
            positions = positions.filter(keep)
    if table is original:
        return None, exclusions, totals
    return positions, exclusions, totals


def _parties_without_kind(table: pa.Table, role: str) -> list[str]:
    kinds = table.column(kind_column(role)).combine_chunks()
    known = array_kernel("is_in", kinds, value_set=pa.array(sorted(PARTY_KINDS), type=pa.string()))
    return distinct(table.filter(array_kernel("invert", known)), role)[:_EXAMPLE_MEMBER_CAP]


def _totals_left_out(table: pa.Table, *, role: str, is_total: pa.Array, keyed: bool) -> pa.Array:
    """The total rows of `role` to leave out beside its members.

    A total not whole on every row is left out. A whole total of a class no member has stays: no
    member lies inside it. One that may have a member is left out on a `keyed` role, and refused
    (`PlaceLevelsMixedError`) on a pooled one, which would count that member twice.
    """
    if whole_column(role) not in table.column_names:
        return is_total
    totals = table.filter(is_total)
    names = totals.column(role).unique()
    whole_cells = _agreed_cells(
        totals,
        role=role,
        column=whole_column(role),
        places=names,  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
        disagreed=_NOT_WHOLE_CELL,
    )
    whole = names.filter(array_kernel("equal", whole_cells, pa.scalar(WHOLE_CELL)))
    if not len(whole):
        return is_total
    members = table.filter(array_kernel("invert", is_total))
    member_classes = party_classes(members, role)
    total_classes = party_classes(totals, role)
    member_names = distinct(members, role)
    kept = []
    for total in whole.to_pylist():
        total_class = total_classes.get(total)
        overlapping = [
            member for member in member_names if may_hold(total_class, member_classes.get(member))
        ]
        if not overlapping:
            kept.append(total)
        elif not keyed:
            raise PlaceLevelsMixedError(
                column=kind_column(role),
                types=distinct(table, kind_column(role))[:_PLACE_TYPE_CAP],
                whole_total=total,
                whole_class=total_class,
                member_count=len(overlapping),
                members=overlapping[:_EXAMPLE_MEMBER_CAP],
            )
    return array_kernel(
        "and_not",
        is_total,
        array_kernel(
            "is_in",
            table.column(role).combine_chunks(),
            value_set=pa.array(kept, type=whole.type),
        ),
    )


def may_hold(total_class: str | None, member_class: str | None) -> bool:
    """A total of one class has no party of another; None means no one class."""
    return total_class is None or member_class in (None, total_class)


def party_classes(table: pa.Table, role: str) -> dict[str, str | None]:
    """A party's class is the cell all its rows agree on, else None. Empty with no class column."""
    classes = class_column(role)
    if classes not in table.column_names:
        return {}
    parties = table.column(role).unique()
    cells = _agreed_cells(table, role=role, column=classes, places=parties)  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
    return {  # ty: ignore[invalid-explicit-return]  # pyarrow-stubs
        party: cell if cell in _PARTY_CLASSES else None
        for party, cell in zip(parties.to_pylist(), cells.to_pylist(), strict=True)
    }


def _all_whole(table: pa.Table, role: str) -> bool:
    whole = whole_column(role)
    return whole in table.column_names and distinct(table, whole) == [WHOLE_CELL]


@dataclass(frozen=True, kw_only=True)
class PooledParties:
    """The parties of one flow role a sum pooled.

    Private parties sum like any other, so the total includes them. The private counts and value are
    None when there is no class column, and the value also when it sums past the float range.
    """

    role: str
    count: int
    total_count: int
    periods: int
    private_count: int | None
    private_total_count: int | None
    private_value: float | None


def _private_rows(table: pa.Table, role: str) -> pa.Table | None:
    """A total takes its constituents' class, so a private whole total's rows are among these."""
    classes = class_column(role)
    if classes not in table.column_names:
        return None
    return table.filter(
        array_kernel(
            "equal",
            table.column(classes).combine_chunks(),
            pa.scalar(PRIVATE_CLASS, pa.string()),
        )
    )


def pooled_parties(table: pa.Table, roles: Iterable[str]) -> tuple[PooledParties, ...]:
    """Per pooled flow party role with several parties.

    The private value pools all groups and periods, so it can overflow where the verb's sums do not;
    it is then None and the results still return.
    """
    pooled = []
    for role in dict.fromkeys(roles):
        if role not in PARTY_ROLES:
            continue
        count = count_distinct(table, role)
        if count < 2:
            continue
        private = _private_rows(table, role)
        private_count: int | None = None
        private_total_count: int | None = None
        private_value: float | None = None
        if private is not None:
            private_count = count_distinct(private, role) if private.num_rows else 0
            private_total_count = _total_count(private, role)
            total = float(summed_total(private.column(VALUE_COLUMN).to_pylist()))  # ty: ignore[invalid-argument-type]  # pyarrow-stubs
            private_value = total if math.isfinite(total) else None
        pooled.append(
            PooledParties(
                role=role,
                count=count,
                total_count=_total_count(table, role),
                periods=count_distinct(table, TIME_PERIOD_COLUMN),
                private_count=private_count,
                private_total_count=private_total_count,
                private_value=private_value,
            )
        )
    return tuple(pooled)


def _total_count(table: pa.Table, role: str) -> int:
    kinds = kind_column(role)
    if kinds not in table.column_names or not table.num_rows:
        return 0
    return count_distinct(
        table.filter(
            array_kernel(
                "equal", table.column(kinds).combine_chunks(), pa.scalar(TOTAL_KIND, pa.string())
            )
        ),
        role,
    )


def private_parties(table: pa.Table, roles: Iterable[str]) -> tuple[tuple[str, str], ...]:
    """Sorted `(role, party)` pairs of private-class parties, none without a class column."""
    held: set[tuple[str, str]] = set()
    for role in dict.fromkeys(roles):
        if role not in PARTY_ROLES:
            continue
        private = _private_rows(table, role)
        if private is not None and private.num_rows:
            held.update((role, party) for party in distinct(private, role))
    return tuple(sorted(held))


def role_columns(frame: Frame) -> tuple[str, ...]:
    return tuple(column for column in frame.columns if column not in _FIXED_COLUMNS)


def entity_roles(frame: Frame) -> tuple[str, ...]:
    """Role columns that identify an entity, leaving out those that only describe a place or party."""
    return tuple(
        column
        for column in role_columns(frame)
        if described_role(column, columns=frame.columns) is None
    )


def iso_role(column: str, columns: Collection[str]) -> str | None:
    return next(
        (
            role
            for suffix in _ISO_SUFFIXES
            if column.endswith(suffix) and (role := column.removesuffix(suffix)) in columns
        ),
        None,
    )


def member_columns(columns: Collection[str], keys: Collection[str]) -> tuple[str, ...]:
    """The entity columns a `leave_out` may name: those keyed or pooled. An ISO code column names
    the members of another, so it is none.
    """
    read = {*_pooled(columns, keys), *keys}.difference(_FIXED_COLUMNS)
    return tuple(
        column
        for column in columns
        if column in read
        and described_role(column, columns=columns) is None
        and iso_role(column, columns) is None
    )


def frame_keeping_role_types(
    columns: Mapping[str, pa.Array | pa.ChunkedArray],
    *,
    role_keys: Sequence[str],
    source: Frame,
) -> Frame:
    """An output frame that keeps the place-type and party attribute columns of each kept role, so
    that a later verb still finds totals, private parties and mixed levels.

    A place keeps a cell only when all its `source` rows agree. Disagreement reads `false` for
    whole, so a partly whole total is summed beside no other, and `UNTYPED` otherwise, which is
    pooled beside none. The harness predicts the same columns
    (`compiler.frame_columns.bound_role_keys`).
    """
    described: dict[str, pa.Array] = {}
    for role in role_keys:
        cells = columns[role]
        places = cells.combine_chunks() if isinstance(cells, pa.ChunkedArray) else cells
        for enrichment in (*enrichment_columns(role), *attribute_columns(role)):
            if enrichment in role_keys or enrichment not in source.columns:
                continue
            described[enrichment] = _agreed_cells(
                source.table,
                role=role,
                column=enrichment,
                places=places,
                disagreed=_NOT_WHOLE_CELL if enrichment == whole_column(role) else UNTYPED,
            )
    return frame_from_columns({**columns, **described}, role_keys=(*role_keys, *described))


def _agreed_cells(
    table: pa.Table, *, role: str, column: str, places: pa.Array, disagreed: str = UNTYPED
) -> pa.Array:
    pairs = group_rows(table, (role, column)).keys
    names = pairs.column(role).combine_chunks()
    counts = array_kernel("value_counts", names)
    disputed = counts.field("values").filter(  # ty: ignore[missing-attribute]  # pyarrow-stubs
        array_kernel("greater", counts.field("counts"), pa.scalar(1, pa.int64()))  # ty: ignore[missing-attribute]  # pyarrow-stubs
    )
    agreed = (
        pairs.column(column)
        .combine_chunks()
        .take(array_kernel("index_in", places, value_set=names))
        .fill_null(UNTYPED)
    )
    return array_kernel(
        "if_else",
        array_kernel("is_in", places, value_set=disputed),
        pa.scalar(disagreed, pa.string()),
        agreed,
    )


@dataclass(frozen=True, kw_only=True)
class ExclusionRecord:
    """Rows one narrowing step dropped and why, as a dataclass so the engine has no pydantic.

    `parties` is every party left out by `without_party_totals`, uncapped. `series` is every group
    dropped under a `DATA_GAP_REASONS` reason, uncapped and left out of the facts, as is `gap`, the
    largest hole the left-out parties leave in a sum.
    """

    reason: ExclusionReason
    row_count: int
    entities: dict[str, tuple[str, ...]]
    entities_truncated: bool
    side: ExclusionSide | None = None
    parties: tuple[str, ...] | None = None
    series: tuple[SeriesRows, ...] | None = field(default=None, metadata={NOT_A_FACT: True})
    gap: TotalGap | None = field(default=None, metadata={NOT_A_FACT: True})


@dataclass(frozen=True, kw_only=True)
class Exclusions:
    records: tuple[ExclusionRecord, ...] = ()


def combine_exclusions(*groups: Exclusions) -> Exclusions:
    records: list[ExclusionRecord] = []
    for group in groups:
        records.extend(group.records)
    return Exclusions(records=tuple(records))


@dataclass(frozen=True, kw_only=True)
class FacetSelection:
    axis: str
    ref: str


@dataclass(frozen=True, kw_only=True)
class ResolvedUnitAndFacets:
    unit: UnitCell | None
    facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]


class UnitHeterogeneousError(Exception):
    """No `pinned_unit` narrowed several units to one. `units` is the candidate set the refusal
    offers.
    """

    def __init__(self, units: Sequence[UnitCell]) -> None:
        self.units = tuple(units)
        super().__init__(f"heterogeneous units: {self.units!r}")


class UnitNotPresentError(Exception):
    """A caller mistake: `pinned_unit` is declared by no row of the slice. `units` must be listed
    before narrowing, or it would be empty.
    """

    def __init__(self, pinned_unit: UnitCell, units: Sequence[UnitCell]) -> None:
        self.pinned_unit = pinned_unit
        self.units = tuple(units)
        super().__init__(f"unit {pinned_unit!r} not present; frame declares {self.units!r}")


class FacetHeterogeneousError(Exception):
    """A facet axis has several values. No op-spec field pins a facet, so the fix is a facet-scoped
    `frame_ref`.
    """

    def __init__(self, axis: str, values: Sequence[str]) -> None:
        self.axis = axis
        self.values = tuple(values)
        super().__init__(f"heterogeneous facet {axis!r}: {self.values!r}")


def smallest_distinct(values: Iterable[str]) -> tuple[tuple[str, ...], bool]:
    """The smallest distinct `values`, capped, and whether there are more, in bounded memory."""
    smallest: list[str] = []
    for value in values:
        if len(smallest) > _ENTITY_CAP and value >= smallest[-1]:
            continue
        position = bisect.bisect_left(smallest, value)
        if position < len(smallest) and smallest[position] == value:
            continue
        smallest.insert(position, value)
        if len(smallest) > _ENTITY_CAP + 1:
            smallest.pop()
    return tuple(smallest[:_ENTITY_CAP]), len(smallest) > _ENTITY_CAP


def record_exclusion(
    exclusions: Exclusions,
    *,
    frame: Frame,
    reason: ExclusionReason,
    dropped: pa.Table,
    side: ExclusionSide | None = None,
) -> Exclusions:
    if not dropped.num_rows:
        return exclusions
    series = None
    if reason in DATA_GAP_REASONS:
        columns = (STAT_VAR_COLUMN, *entity_roles(frame))
        keys = zip(*(dropped.column(column).to_pylist() for column in columns), strict=True)
        series = series_rows(columns, ((key, 1) for key in keys))
    return record_counted_exclusion(
        exclusions,
        reason=reason,
        row_count=dropped.num_rows,
        entities={column: distinct(dropped, column) for column in role_columns(frame)},
        side=side,
        series=series,
    )


def series_rows(
    columns: Sequence[str], counted: Iterable[tuple[Sequence[object], int]]
) -> tuple[SeriesRows, ...]:
    counts: Counter[tuple[str, ...]] = Counter()
    for key, count in counted:
        counts[tuple(str(value) for value in key)] += count
    return tuple(
        (tuple(zip(columns, key, strict=True)), count) for key, count in sorted(counts.items())
    )


def record_counted_exclusion(
    exclusions: Exclusions,
    *,
    reason: ExclusionReason,
    row_count: int,
    entities: Mapping[str, Iterable[str]],
    side: ExclusionSide | None = None,
    parties: tuple[str, ...] | None = None,
    series: tuple[SeriesRows, ...] | None = None,
) -> Exclusions:
    """For a step that counts its dropped rows without having them. `entities` may repeat values and
    is cut to `smallest_distinct`. Unchanged when `row_count` is zero.
    """
    if not row_count:
        return exclusions
    named = {column: smallest_distinct(values) for column, values in entities.items()}
    record = ExclusionRecord(
        reason=reason,
        row_count=row_count,
        entities={column: values for column, (values, _) in named.items()},
        entities_truncated=any(truncated for _, truncated in named.values()),
        side=side,
        parties=parties,
        series=series,
    )
    return Exclusions(records=(*exclusions.records, record))


@dataclass(frozen=True, slots=True)
class Units:
    codes: pa.Array
    cells: list[UnitCell | None]

    @classmethod
    def of(cls, table: pa.Table) -> Units:
        column = table.column(UNIT_COLUMN)
        codes = unit_codes(column)
        return cls(codes=codes.codes, cells=unit_cells(column, codes))

    def declared(self) -> list[UnitCell]:
        """Grammar collation order, which sorts mixed unit types where `sorted` raises `TypeError`."""
        return sorted((cell for cell in self.cells if cell is not None), key=cell_sort_key)

    def mask(self, *units: UnitCell | None) -> pa.Array:
        wanted = [code for code, cell in enumerate(self.cells) if cell in units]
        return array_kernel("is_in", self.codes, value_set=pa.array(wanted, type=pa.int64()))


def resolve_facets(table: pa.Table, *, unit: UnitCell | None) -> ResolvedUnitAndFacets:
    warnings: list[str] = []
    facet_selections: list[FacetSelection] = []
    for axis in FACET_IDENTITY_COLUMNS:
        column = table.column(axis)
        values = array_kernel("unique", column).to_pylist()
        declared = sorted(cast(str, value) for value in values if value is not None)
        if len(declared) > 1:
            raise FacetHeterogeneousError(axis, declared)
        if not declared:
            continue
        selected = declared[0]
        if column.null_count:
            warnings.append(
                f"facet {axis!r} was left unbound on some rows; the sole declared value "
                f"{selected!r} was selected for the whole aggregate."
            )
        facet_selections.append(FacetSelection(axis=axis, ref=selected))
    return ResolvedUnitAndFacets(
        unit=unit, facet_selections=tuple(facet_selections), warnings=tuple(warnings)
    )


def narrow_and_resolve(
    frame: Frame,
    *,
    entity: Mapping[str, str] | None = None,
    pinned_unit: UnitCell | None = None,
    exclude_unitless: bool = False,
    side: ExclusionSide | None = None,
) -> tuple[pa.Table, ResolvedUnitAndFacets, Exclusions]:
    """Narrow to `entity` then `pinned_unit`, and only then resolve unit and facets over that slice.

    A row leaving `unit` unbound is excluded by a pin, and by `exclude_unitless` once the slice
    resolves to a unit. A slice with no rows resolves to nothing without checking the pin, so the
    caller's empty-slice refusal names the problem. Facets resolve before and again after that last
    exclusion when there is no pin.

    Raises `UnitNotPresentError`, `UnitHeterogeneousError` or `FacetHeterogeneousError`.
    """
    exclusions = Exclusions()
    table = frame.table
    for column, value in (entity or {}).items():
        matched = array_kernel(
            "fill_null",
            array_kernel(
                "equal",
                table.column(column).combine_chunks(),
                pa.scalar(value, type=pa.string()),
            ),
            False,
        )
        exclusions = record_exclusion(
            exclusions,
            frame=frame,
            reason="entity_not_selected",
            dropped=table.filter(array_kernel("invert", matched)),
            side=side,
        )
        table = table.filter(matched)

    if not table.num_rows:
        return (
            table,
            ResolvedUnitAndFacets(unit=None, facet_selections=(), warnings=()),
            exclusions,
        )

    units = Units.of(table)
    declared = units.declared()

    if pinned_unit is not None:
        if pinned_unit not in declared:
            raise UnitNotPresentError(pinned_unit, declared)
        unbound = units.mask(None)
        selected = units.mask(pinned_unit)
        exclusions = record_exclusion(
            exclusions, frame=frame, reason="unit_unbound", dropped=table.filter(unbound), side=side
        )
        exclusions = record_exclusion(
            exclusions,
            frame=frame,
            reason="unit_not_selected",
            dropped=table.filter(array_kernel("invert", array_kernel("or", unbound, selected))),
            side=side,
        )
        table = table.filter(selected)
        return table, resolve_facets(table, unit=pinned_unit), exclusions

    if len(declared) > 1:
        raise UnitHeterogeneousError(declared)
    unit = declared[0] if declared else None
    resolved = resolve_facets(table, unit=unit)
    if exclude_unitless and unit is not None and None in units.cells:
        unbound = units.mask(None)
        exclusions = record_exclusion(
            exclusions, frame=frame, reason="unit_unbound", dropped=table.filter(unbound), side=side
        )
        table = table.filter(array_kernel("invert", unbound))
        resolved = resolve_facets(table, unit=unit)

    return table, resolved, exclusions


def table_before_unitless_exclusion(frame: Frame, *, pinned_unit: UnitCell | None) -> pa.Table:
    """For a coverage grid: as `narrow_and_resolve` narrows, but unitless rows are kept, so a row
    that `exclude_unitless` drops still counts as a missing cell.
    """
    if pinned_unit is None:
        return frame.table
    return frame.table.filter(Units.of(frame.table).mask(pinned_unit, None))


def facet_columns(facet_selections: Sequence[FacetSelection], *, count: int) -> dict[str, pa.Array]:
    return {selection.axis: constant(selection.ref, count) for selection in facet_selections}


def agreed_facets(
    first: Sequence[FacetSelection],
    second: Sequence[FacetSelection],
    *,
    sides: tuple[str, str],
    result: str,
) -> tuple[tuple[FacetSelection, ...], tuple[str, ...]]:
    """Facets both sides declare alike, and a warning for each axis the result leaves unbound."""
    first_side, second_side = sides
    first_map = {selection.axis: selection.ref for selection in first}
    second_map = {selection.axis: selection.ref for selection in second}
    shared: list[FacetSelection] = []
    warnings: list[str] = []
    for axis in dict.fromkeys((*first_map, *second_map)):
        first_ref, second_ref = first_map.get(axis), second_map.get(axis)
        if first_ref == second_ref:
            shared.append(FacetSelection(axis=axis, ref=cast("str", first_ref)))
        elif first_ref is not None and second_ref is not None:
            warnings.append(
                f"facet {axis!r} differs between the sides ({first_side} {first_ref!r}, "
                f"{second_side} {second_ref!r}); the {result} carries no value for this axis."
            )
        else:
            side, ref = (
                (first_side, first_ref) if first_ref is not None else (second_side, second_ref)
            )
            warnings.append(
                f"facet {axis!r} is declared only on the {side} side ({ref!r}); the {result} "
                "carries no value for this axis."
            )
    return tuple(shared), tuple(warnings)


def cross_side_differing_facet_axes(
    left: Sequence[FacetSelection], right: Sequence[FacetSelection]
) -> tuple[tuple[str, str, str], ...]:
    """Axes both sides declare with different values, as `(axis, left_ref, right_ref)`."""
    left_map = {selection.axis: selection.ref for selection in left}
    right_map = {selection.axis: selection.ref for selection in right}
    found: list[tuple[str, str, str]] = []
    for axis in FACET_IDENTITY_COLUMNS:
        left_ref = left_map.get(axis)
        right_ref = right_map.get(axis)
        if left_ref is not None and right_ref is not None and left_ref != right_ref:
            found.append((axis, left_ref, right_ref))
    return tuple(found)


def first_cross_side_facet_mismatch(
    left: Sequence[FacetSelection],
    right: Sequence[FacetSelection],
    *,
    left_stat_vars: Iterable[str],
    right_stat_vars: Iterable[str],
) -> tuple[str, str, str] | None:
    """The first differing facet axis when the sides share a `stat_var`, else None.

    Each side resolves its facets alone, so nothing else catches one measure paired across two
    sources. Different measures usually have different sources, so there a difference only warns.
    """
    if set(left_stat_vars).isdisjoint(right_stat_vars):
        return None
    differing = cross_side_differing_facet_axes(left, right)
    return differing[0] if differing else None


def cross_side_one_sided_facet_axes(
    left: Sequence[FacetSelection], right: Sequence[FacetSelection]
) -> tuple[tuple[str, str | None, str | None], ...]:
    """Axes that only one side declares. These warn and do not refuse."""
    left_map = {selection.axis: selection.ref for selection in left}
    right_map = {selection.axis: selection.ref for selection in right}
    found: list[tuple[str, str | None, str | None]] = []
    for axis in FACET_IDENTITY_COLUMNS:
        left_ref = left_map.get(axis)
        right_ref = right_map.get(axis)
        if (left_ref is None) != (right_ref is None):
            found.append((axis, left_ref, right_ref))
    return tuple(found)


# Reserved names that `growth` and `rank` would collide with as `role_keys`, and that name no entity
# in `compare` and `share_of`. `join` checks its set, which must have the same members.
_DISALLOWED_ENTITY_COLUMNS = frozenset(
    {
        VALUE_COLUMN,
        STATUS_COLUMN,
        UNIT_COLUMN,
        STAT_VAR_COLUMN,
        TIME_PERIOD_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    }
    | set(FACET_IDENTITY_COLUMNS)
)


def available_entity_columns(frame: Frame) -> list[str]:
    """A refusal's `fix["available"]` uses this, not `frame.columns`, which has names that would
    fail.
    """
    return [column for column in frame.columns if column not in _DISALLOWED_ENTITY_COLUMNS]


class UnknownEntityColumnError(Exception):
    """An entity column that the frame lacks or that is reserved. Maps to `role_ambiguous`."""

    def __init__(self, columns: Sequence[str], *, available: Sequence[str]) -> None:
        self.columns = tuple(columns)
        self.available = tuple(available)
        super().__init__(f"names unknown/disallowed column(s): {self.columns!r}")


def validate_entity_columns(frame: Frame, columns: Sequence[str]) -> tuple[str, ...]:
    """Raises `UnknownEntityColumnError` naming every offending column at once."""
    columns = tuple(columns)
    disallowed = [
        column
        for column in columns
        if column not in frame.columns or column in _DISALLOWED_ENTITY_COLUMNS
    ]
    if disallowed:
        raise UnknownEntityColumnError(disallowed, available=available_entity_columns(frame))
    return columns


class StatVarUnresolvedError(Exception):
    """No rows, or several `stat_var` with nothing telling them apart (`stat_var_unresolved`)."""

    def __init__(self, *, reason: str, distinct_stat_vars: Sequence[str] = ()) -> None:
        self.reason = reason
        self.distinct_stat_vars = tuple(distinct_stat_vars)
        super().__init__(reason)


def require_single_stat_var(frame: Frame) -> str:
    """No verb using this groups by `stat_var`, so several always refuse."""
    if not frame.num_rows:
        raise StatVarUnresolvedError(reason="the input frame carries no rows")
    stat_vars = distinct(frame.table, STAT_VAR_COLUMN)
    if len(stat_vars) > 1:
        raise StatVarUnresolvedError(
            reason=(
                "the input frame carries more than one StatVar; read it summed, or narrow "
                "the input to a frame_ref that carries only one"
            ),
            distinct_stat_vars=stat_vars,
        )
    return stat_vars[0]
