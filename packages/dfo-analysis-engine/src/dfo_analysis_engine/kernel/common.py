"""Shared engine helpers: a frame's role columns, the exclusions a
narrowing step records, and narrowing then resolving unit/facet
heterogeneity before any verb computes over a frame.

Unit safety is load-bearing: every verb refuses on unit/facet heterogeneity,
because summing dollars and a percentage together fails silently.
`narrow_and_resolve` narrows a frame's table to the caller's scope (an
`entity` binding, a `pinned_unit`) and resolves unit and facets over
exactly that slice, so a row outside the caller's scope never participates
in deciding what unit or facet value the computation runs under. Facet
heterogeneity (`measurementMethod`, `provenance`) gets a softer rule (see
`narrow_and_resolve`) because a facet axis left unbound on some rows is
common and usually resolvable without a caller's help, unlike a unit
mismatch, which always is.

Every exception raised here is mapped to its verb's refusal only by
`dfo_analysis_engine.run.engine_refusals.refusal_for_engine_error`, never inside the engine
itself.

Partial-overlap policy: `compare`, `sum_of`, `share_of`, `quotient_of` and
`join` each combine two independently-sourced inputs and eventually meet a
period or key where the two sides differ. `growth` takes one input but meets
the analogous gap inside its single observation group. One framework produces the
answer for all six:

    Proceed when each output row is independently complete. Refuse when
    nothing is left to return, or, for `share_of`, when a key or a period
    the result would carry has no share.

`compare` intersects periods and proceeds, reporting both sides' coverage:
one output row is one period's delta, complete from the two values
present, and `delta` claims no total. `sum_of` proceeds the same way: one
output row is one period's sum of two values both present, a total over
exactly two observation groups for that period, and a period one side lacks is left
out rather than summed with a zero. `share_of` and `quotient_of` intersect
periods per key and proceed, recording every period they leave out: one
output row is one key's sum over its denominator's sum for one period,
complete from the two sums present. A period one side lacks leaves the
other side's sums for the remaining periods unchanged, so dropping it
changes no total that is kept. Both leave out a key sharing no period with
its denominator group, name it, and refuse only when no key shares a
period. A matched cell whose denominator sums to
exactly zero refuses the whole `share_of` call. `quotient_of` leaves it out
and records it, and refuses only when every matched cell is one. `growth` proceeds for every entity
with both endpoint years. A growth row reads only `value_start` and
`value_end`, so it is complete whatever interior years the entity lacks. An
entity missing an endpoint has no complete row and is excluded, and the call
refuses only when no entity has both.
`join` proceeds, dropping unmatched keys with counts reported: a joined row
is one matched key, complete independently, claiming no total over either side.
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

# The closed set of reasons a narrowing step drops rows: `narrow_and_resolve`'s
# unit narrowing (`unit_unbound`, `unit_not_selected`) and entity narrowing
# (`entity_not_selected`), `engine.growth`'s and `engine.rank`'s window
# filters (`outside_window`), `engine.growth`'s entities lacking a row in
# either endpoint year (`endpoint_missing`), with a zero or sign-crossing base
# under a relative change (`zero_or_sign_crossing_base`), or overflowing to a
# non-finite value (`non_finite`), `engine.filter`'s predicate loop
# (`predicate`), `engine.join`'s unmatched-key sets (`unmatched_key`),
# `engine.compare`'s unintersected periods (`period_unmatched`),
# `engine.rank`'s limit (`beyond_limit`), `engine.quotient_of`'s matched
# cells whose denominator sums to zero (`zero_denominator`), and the flow
# parties `without_party_totals` leaves out of a sum or a rank because they
# total other parties (`party_total`) or, on a ranked role, because they are
# unallocated residuals (`party_residual`). A heterogeneous facet always refuses
# with `FacetHeterogeneousError`, so this set has no facet reason.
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

# Which of a two-input verb's two sides a dropped row came from. `None` for
# a single-input verb (`aggregate`, `growth`, `rank`, `filter`). `compare`/
# `join` tag `left`/`right`. `share_of` and `quotient_of` tag
# `numerator`/`denominator` for the identical two-slice shape. For `share_of`,
# knowing the side tells a reader whether the reported share is inflated or
# deflated.
ExclusionSide = Literal["numerator", "denominator", "left", "right"]

# The reasons that leave rows out for missing or unusable data, as against the
# caller's selection (`entity_not_selected`, `unit_not_selected`,
# `outside_window`, `predicate`, `beyond_limit`) and the flow parties
# `without_party_totals` leaves out by choice (`party_total`, `party_residual`).
# A record under one of these names each observation group it dropped (`ExclusionRecord.series`).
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

# One key as its `(column, value)` pairs, in the key columns' order; `()` for an un-keyed call.
type KeyPairs = tuple[tuple[str, str], ...]

type GapReason = Literal[
    "first_year_missing", "last_year_missing", "no_rate", "no_figure_in_period"
]
"""Why a verb over one input has no row for a key: no figure in the first year or in the last year
of a growth, a change that cannot be computed, or no figure in the period of a rank."""

# One observation group a record dropped: its `(column, value)` coordinates and its row count.
type SeriesRows = tuple[tuple[tuple[str, str], ...], int]

# The `dataclasses.field` metadata key that keeps a field out of an engine
# result's JSON facts (`dfo_analysis_engine.run.calls.VerbCall.summary`).
NOT_A_FACT = "not_a_fact"

# The `dataclasses.field` metadata key that keeps a field out of an engine
# result's JSON facts while it has its empty default, so a result that adds
# one states it only where it says something.
FACT_WHEN_SET = "fact_when_set"

# The `dataclasses.field` metadata key that keeps a field out of an engine
# result's JSON facts while it is None, so a fact the engine cannot decide is not
# stated, and a False one is.
FACT_WHEN_KNOWN = "fact_when_known"

# Per-role-column cap `smallest_distinct` applies, mirroring
# `dfo_analysis_engine.run.artifact.ENTITY_CAP` (the engine layer does not import the
# pydantic model layer).
_ENTITY_CAP = 20

# The columns `grammar.derive_columns` places itself, every one but the roles. A
# `reporting_organisation` column, the member provenance of a declared dataset's row, is an
# attribute of the row: it names no entity, and each verb includes it as
# `engine.columnar.group_cells` and `engine.columnar.agreed_cells` read it.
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

# How many of a place-type column's distinct cells a `PlaceLevelsMixedError` names.
_PLACE_TYPE_CAP = 10

# How many of the members a whole total may have a `PlaceLevelsMixedError` names as examples.
_EXAMPLE_MEMBER_CAP = 3

# The kind of a flow role's members, which a ranking keeps, and of the unallocated residuals
# it leaves out beside them.
_MEMBER_KIND: PartyKind = "party"
_RESIDUAL_KIND: PartyKind = "residual"

# The `{role}_party_class` cells a party can include; any other cell, such as `untyped`, names
# no class.
_PARTY_CLASSES: frozenset[str] = frozenset(get_args(PartyClass))

# The `{role}_party_whole` cell of a row whose party has no whole population.
_NOT_WHOLE_CELL = "false"


class PlaceLevelsMixedError(Exception):
    """A verb would set places that do not share any level side by side: a role it
    ranks or pools includes a `{role}_type` column and has several places
    with no level of `dfo_analysis_engine.vocabulary.place_type.PLACE_LEVELS` among every one's
    levels. For a flow party role (`without_party_totals`), several parties
    of which one has no kind, every one a total on a pooled role (whole
    totals alone aside), a whole total pooled beside members it may include, or
    several parties with no `{role}_party_kind` column at all. `column` is the
    type or kind column, and `types` its distinct cells, sorted and capped at
    `_PLACE_TYPE_CAP`, empty when the frame has no such column.
    `whole_total` names the whole total pooled beside members it may include, and
    `whole_class` its class, None when it has none. The members it may include are
    those of its class or of none, or every member when it has no class:
    `member_count` of them, of which `members` names the first
    `_EXAMPLE_MEMBER_CAP`, sorted, as examples. With no `whole_total`, `members` names the
    first parties with no kind.
    Maps to the `place_levels_mixed` refusal.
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
    """The role columns a verb keyed by `keys` sums or averages across: every
    role column outside `keys`, less a place role whose type column is in
    `keys`, since grouping by a place's type keeps its levels apart. A flow
    party role (`dfo_analysis_engine.vocabulary.place_type.PARTY_ROLES`) outside `keys` is always
    pooled, whatever its type or kind column: the parties of one kind or
    type can total one another, and `without_party_totals` reads the role."""
    return _pooled(frame.columns, keys)


def _pooled(columns: Iterable[str], keys: Iterable[str]) -> tuple[str, ...]:
    kept = {*keys, *_FIXED_COLUMNS}
    return tuple(
        column
        for column in columns
        if column not in kept and (column in PARTY_ROLES or type_column(column) not in kept)
    )


def require_one_place_level(frame: Frame, columns: Iterable[str]) -> None:
    """Refuse when a role in `columns` includes a place-type column and its
    places are not at one level (`dfo_analysis_engine.vocabulary.place_type.at_one_level`,
    `PlaceLevelsMixedError`). A role with no such column, a role with one
    place, and a frame with no rows pass, and so does a flow party role,
    which `without_party_totals` reads instead."""
    _require_one_place_level_in(frame.table, columns)


def require_one_place_level_within(
    frame: Frame, columns: Sequence[str], *, partition_by: Sequence[str]
) -> None:
    """`require_one_place_level` on `columns` over each partition's rows apart,
    the rows sharing their `partition_by` values, so places ranked in one
    partition need share a level only with each other. A partition with
    one place in each of `columns` passes unread (`partitions_holding_several`)."""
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
    """The row positions of each partition of `table`, the rows sharing their
    `partition_by` values, that has two or more distinct values in one of
    `columns`, in first-row order. A partition with one value in each
    passes every per-partition check on them, so a frame of many partitions
    is read apart only where a check can refuse or cut rows."""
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


# A summable groupby keeps each code axis it does not sum as a role column
# `stat_var_<axis>`, a breakdown of the statistical variables it summed.
BREAKDOWN_PREFIX = f"{STAT_VAR_COLUMN}_"


@dataclass(frozen=True, kw_only=True)
class FloorGrid:
    """The grid the coverage floor reads: how many of its `expected` cells are `present`. When
    `allow_sparse_breakdowns` leaves the `stat_var_<axis>` columns out of it (`grid_columns`),
    a result's published counts still describe all its cells."""

    present: int
    expected: int

    @property
    def fraction(self) -> float:
        return self.present / self.expected if self.expected else 1.0

    @property
    def skipped_cell_count(self) -> int:
        return max(self.expected - self.present, 0)


def breakdown_columns(columns: Iterable[str]) -> tuple[str, ...]:
    """The `stat_var_<axis>` columns among `columns`, in order."""
    return tuple(column for column in columns if column.startswith(BREAKDOWN_PREFIX))


def grid_columns(columns: Sequence[str], *, allow_sparse_breakdowns: bool) -> tuple[str, ...]:
    """The columns of `columns` a coverage grid counts: all of them, or, with
    `allow_sparse_breakdowns`, all but the `stat_var_<axis>` columns, so a
    breakdown cell no row fills is no missing cell. `stat_var` and every other
    role always count."""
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
    """`frame` less the rows of every flow party in `columns` whose
    `{role}_party_kind` cell is `total`, with one `party_total` exclusion per role
    that lost rows, naming the totals left out and tagged `side`, and those rows
    by role. Parties of kind `party` and `residual` stay, except that a role in `ranked`
    with parties of kind `party` keeps only those, since a residual contains unallocated amounts: it
    adds to a sum but is no member to rank. Its residuals are one `party_residual`
    exclusion.

    A role outside `dfo_analysis_engine.vocabulary.place_type.PARTY_ROLES` and a role with one
    party keep every row, and so does a role in `ranked` whose parties are
    all totals: ranking totals beside each other sums nothing across them. So
    does a role whose parties are all totals with a `{role}_party_whole` cell of
    `true` on every row: whole totals on one axis include disjoint classes of
    party, so a sum across them counts nothing twice. Which totals beside
    members stay on a role outside `ranked` is `_totals_left_out`'s rule, the
    same whether the role is pooled or in `keyed`, one a verb groups by,
    except for a whole total that may have a member.
    Refuses (`PlaceLevelsMixedError`) when a role's several parties include no
    kind column or include one with no kind, since no sum or rank across
    them is known to keep a total apart from its constituent parties, when
    a role outside `ranked` has only totals, unless every one is whole, and
    when a whole total beside members on a pooled role may have some of them.

    Given the `members` of each total, a role outside `ranked` follows the rule of
    `dfo_analysis_engine.kernel.party_totals` in place of the paragraphs above that read whole
    and class columns: each cell keeps its totals or leaves them out by what its own parties
    may overlap, and `keyed` are all the columns the verb groups by. `told_apart` are the roles it
    groups by a class or type of.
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
    """`split_party_totals` for a caller that reads no row left out."""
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
    """`exclusions` with what a sum of the rows `added` lacks of the totals `left_out` of each
    role it pools (`party_totals.largest_gap`)."""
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
    """`without_party_totals` run apart on each partition of `frame`, the rows
    sharing their `partition_by` values, with the partition roles `keyed`: a
    partition keeps or leaves out its totals as a frame of its rows alone
    would, so one partition's parties never decide another's. The rows kept
    stay in `frame`'s order. Each partition's exclusions are merged into one
    record per reason and role. No `partition_by` is `without_party_totals`. A class or type
    of a role in `columns` (`ATTRIBUTE_WORDS`) parts no rows, since a total and its members can
    be of different ones."""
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
    """`records` with those of one reason, side and named roles made one: their rows
    summed, their entities the smallest distinct of all of them, and their parties every one
    of them, sorted."""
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
        # Every party left out is named, as `without_party_totals` names them; only the
        # entities are capped.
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
    """The positions of `table`, rows of `frame`, that `split_party_totals`
    keeps, `None` when it keeps all of them, its exclusions, and the totals left out of each
    role. The totals of each role `told_apart` are judged first, on all of `table`, since a row
    another role's rule leaves out can be the one that shows which line holds the same amounts."""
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
    """The first few parties of `role` in `table` whose kind cell names no kind, sorted."""
    kinds = table.column(kind_column(role)).combine_chunks()
    known = array_kernel("is_in", kinds, value_set=pa.array(sorted(PARTY_KINDS), type=pa.string()))
    return distinct(table.filter(array_kernel("invert", known)), role)[:_EXAMPLE_MEMBER_CAP]


def _totals_left_out(table: pa.Table, *, role: str, is_total: pa.Array, keyed: bool) -> pa.Array:
    """The rows of `is_total`, the totals of `role`, that a verb leaves out beside the role's
    members, `table`'s other rows. A total not whole on every row (`_agreed_cells`) is left
    out. A whole total whose class no member has stays, summed with the members on a pooled
    role and its key on a `keyed` one: it has its class's whole population, and no
    member lies inside it, such as `Official Donors, Total` beside a private foundation.
    A whole total that may have a member, one with no class or one beside a member of its
    class or of none, is left out on a `keyed` role, where each member keeps its row, and
    refused (`PlaceLevelsMixedError`) on a pooled one, since a sum across them would count
    that member twice."""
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
    """Whether a party total of `total_class` may have the figures of a party of
    `member_class`, each None when it names no one class. A total of one class has no party of
    another."""
    return total_class is None or member_class in (None, total_class)


def party_classes(table: pa.Table, role: str) -> dict[str, str | None]:
    """The class of each `role` party in `table`: the `{role}_party_class` cell every one of
    its rows agrees on (`_agreed_cells`), or None when its rows disagree or agree on a cell
    outside `dfo_analysis_engine.vocabulary.place_type.PartyClass`, such as `untyped`. Empty when `table` includes no
    class column."""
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
    """Whether every row of `table` marks its `role` party whole: a `{role}_party_whole`
    column with `true` alone. A frame with no such column has no whole total."""
    whole = whole_column(role)
    return whole in table.column_names and distinct(table, whole) == [WHOLE_CELL]


@dataclass(frozen=True, kw_only=True)
class PooledParties:
    """The parties of one flow role a sum pooled: `count` distinct parties over
    `periods` periods, of which `private_count` are of the `private` class
    (`dfo_analysis_engine.vocabulary.place_type.PRIVATE_CLASS`), with `private_value` of the summed
    rows' value. A private party sums like any other, so a total over the role
    includes this value and the digest says so.

    `total_count` of the `count` parties are whole totals, such as `Official Donors, Total` beside `Private Donors, Total` or beside a private foundation,
    and `private_total_count` of the `private_count` private parties are.
    `private_count` and `private_total_count` are None when the frame includes no
    `{role}_party_class` column, so nothing is known about private parties, and
    `private_value` is None then too, or when the value sums past the finite
    double range."""

    role: str
    count: int
    total_count: int
    periods: int
    private_count: int | None
    private_total_count: int | None
    private_value: float | None


def _private_rows(table: pa.Table, role: str) -> pa.Table | None:
    """The rows of `table` whose `role` party is of the `private` class, or None
    when `table` has no class column for `role`. A total takes the class of
    its constituent parties, so a private whole total's rows are among them."""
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
    """What a sum over `table`, a verb's narrowed rows, pooled in each flow party
    role among `roles` that has several parties (`without_party_totals` has
    left its totals out, or kept whole totals alone).

    The private value pools every group and period the sum covers, so it can
    pass the finite double range where each of the verb's sums stays
    within it. It is then None, and the verb's results still return.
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
    """How many distinct `role` parties of `table` are of kind `total`, none when
    `table` has no kind column for `role`."""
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
    """The `(role, party)` pairs of `table` whose party is of the `private` class
    in a role among `roles`, sorted, for a ranking to tag. None are tagged where
    the frame has no class column."""
    held: set[tuple[str, str]] = set()
    for role in dict.fromkeys(roles):
        if role not in PARTY_ROLES:
            continue
        private = _private_rows(table, role)
        if private is not None and private.num_rows:
            held.update((role, party) for party in distinct(private, role))
    return tuple(sorted(held))


def role_columns(frame: Frame) -> tuple[str, ...]:
    """Every column `frame` declares outside the fixed positions
    `grammar.derive_columns` always emits: the columns an
    `dfo_analysis_engine.run.artifact.Exclusion`'s `entities` mapping reports one entry
    for."""
    return tuple(column for column in frame.columns if column not in _FIXED_COLUMNS)


def entity_roles(frame: Frame) -> tuple[str, ...]:
    """The role columns of `frame` that identify an entity: every role
    column less the `{role}_type` column and the `{role}_party_kind`,
    `{role}_party_class` and `{role}_party_whole` columns
    (`dfo_analysis_engine.vocabulary.place_type.described_role`), which describe a place or party
    another column names. A verb counts entities over these alone."""
    return tuple(
        column
        for column in role_columns(frame)
        if described_role(column, columns=frame.columns) is None
    )


def iso_role(column: str, columns: Collection[str]) -> str | None:
    """The role among `columns` whose ISO code column `column` is, else `None`."""
    return next(
        (
            role
            for suffix in _ISO_SUFFIXES
            if column.endswith(suffix) and (role := column.removesuffix(suffix)) in columns
        ),
        None,
    )


def member_columns(columns: Collection[str], keys: Collection[str]) -> tuple[str, ...]:
    """Those of a frame's `columns` that a sum grouped by `keys` reads by the members they name,
    which a `leave_out` may name: every column of an entity that is one of `keys`, whose members the
    sum lists, or that `pooled_roles` has, whose members it adds up. An ISO code column names the
    members of another, so it is none."""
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
    """An output frame of `columns` declaring `role_keys`, plus the
    enrichment columns (`dfo_analysis_engine.vocabulary.place_type.enrichment_columns`: a place's type,
    a party's kind, class and whole cell) of every role in `role_keys` that
    `source`, the verb's `frame_ref` input, includes and `role_keys` leaves out.

    A place's type and a party's attributes belong to it, so a verb that keeps
    a role column keeps them, and a later sum or rank over the output still
    finds the parties that total others and the whole totals that add
    (`without_party_totals`), the private parties (`pooled_parties`), and the
    places at different levels (`require_one_place_level`). The harness
    predicts the same columns from the input's role keys
    (`compiler.frame_columns.bound_role_keys`). Each output row's cell is
    read off `source` for its place by one rule (`_agreed_cells`): a place
    keeps a cell only when every one of its `source` rows includes it. A place
    whose rows disagree reads `false` in the whole column, so a total whole in
    some years is summed beside no other total, and `UNTYPED` in the others,
    so a party that is a total in some years or of no one class is pooled
    beside no other party. A place `source` lacks takes `UNTYPED` too, which
    both checks refuse to pool beside other places and which no whole or
    private cell reads as."""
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
    """The `column` cell of each of `places`, read off `table`'s rows: the one cell every row
    naming the place includes, `disagreed` where those rows include several cells (a null among
    them), and `UNTYPED` where no row identifies the place or its one cell is null."""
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
    """Rows one narrowing step dropped, and why. The raw material an
    `dfo_analysis_engine.run.artifact.Exclusion` is built from, once the tool layer
    wraps it in that pydantic model
    (`dfo_analysis_engine.run.checked_calls.call_verb`). A plain dataclass,
    not the pydantic model itself, keeping every engine function free of a
    pydantic dependency.

    `side` names which of a two-input verb's two sides these rows came from
    (see `ExclusionSide`), or `None` for a single-input verb.

    `parties` is every distinct party the dropped rows name in their one
    role column, uncapped, for the flow parties `without_party_totals` leaves
    out, and `None` where the step keeps only the capped `entities`.

    `series` is every observation group a record under a `DATA_GAP_REASONS` reason
    dropped, uncapped and sorted, each its coordinates (`stat_var` and the
    entity roles of a frame's rows, or the keys of a two-sided verb's cells)
    and the rows it lost. `None` for any other reason. It is left out of the
    verb's JSON facts (`NOT_A_FACT`), which name dropped rows by `entities`.

    `gap` is the largest that the flow parties left out leave in a sum, and no fact either.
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
    """The exclusion records a chain of narrowing steps produced, in the
    order each step ran. Every engine function that narrows rows returns one
    of these alongside its result; `record_exclusion`,
    `record_counted_exclusion` and `combine_exclusions` are the only ways
    to build one."""

    records: tuple[ExclusionRecord, ...] = ()


def combine_exclusions(*groups: Exclusions) -> Exclusions:
    """Every `ExclusionRecord` from `groups`, concatenated in order. How a
    two-input verb (`compare`, `share_of`, `join`) merges each side's
    accumulator into the one `Exclusions` its result includes."""
    records: list[ExclusionRecord] = []
    for group in groups:
        records.extend(group.records)
    return Exclusions(records=tuple(records))


@dataclass(frozen=True, kw_only=True)
class FacetSelection:
    """One facet axis selected during resolution: the sole declared value
    found across the narrowed slice `narrow_and_resolve` resolved over."""

    axis: str
    ref: str


@dataclass(frozen=True, kw_only=True)
class ResolvedUnitAndFacets:
    """What `narrow_and_resolve` decided, before any reduction runs."""

    unit: UnitCell | None
    facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]


class UnitHeterogeneousError(Exception):
    """The frame includes more than one declared `unit`, and no `pinned_unit`
    (a unit ref or converted unit, such as an `AggregateOpSpec.unit`
    disambiguation retry) narrowed it to one.

    `units` is every distinct declared unit found, sorted. It is the candidate
    set a `unit_heterogeneous` refusal's disambiguation payload offers.
    """

    def __init__(self, units: Sequence[UnitCell]) -> None:
        self.units = tuple(units)
        super().__init__(f"heterogeneous units: {self.units!r}")


class UnitNotPresentError(Exception):
    """`pinned_unit` was supplied, but no row in the narrowed slice (see
    `narrow_and_resolve`) declares it.

    Distinct from `UnitHeterogeneousError`: this is a caller mistake (a
    disambiguation retry naming a unit that was never a candidate for this
    slice), and the slice itself is unambiguous. `units` is what the slice
    offers, for the refusal's `fix` payload to list.
    `narrow_and_resolve` checks `pinned_unit` against the slice's rows
    before narrowing to the pinned unit's rows, so `units` lists the slice's
    candidates. A check after that narrowing would always see an empty list.
    """

    def __init__(self, pinned_unit: UnitCell, units: Sequence[UnitCell]) -> None:
        self.pinned_unit = pinned_unit
        self.units = tuple(units)
        super().__init__(f"unit {pinned_unit!r} not present; frame declares {self.units!r}")


class FacetHeterogeneousError(Exception):
    """One facet axis includes more than one distinct declared value.

    Unlike unit heterogeneity, there is no op-spec field to pin a facet
    choice -- the fix is a different, already facet-scoped `frame_ref`,
    named in the refusal's `fix` payload.
    """

    def __init__(self, axis: str, values: Sequence[str]) -> None:
        self.axis = axis
        self.values = tuple(values)
        super().__init__(f"heterogeneous facet {axis!r}: {self.values!r}")


def smallest_distinct(values: Iterable[str]) -> tuple[tuple[str, ...], bool]:
    """The `_ENTITY_CAP` smallest distinct `values`, sorted, and whether
    `values` has more. Has at most `_ENTITY_CAP + 1` values at a time,
    so it reads an iterable as long as a ranked population in bounded
    memory."""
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
    """`exclusions`, plus one more `ExclusionRecord` for `dropped`, rows
    taken from `frame.table`, under `reason` (tagged `side`, when this
    narrowing step belongs to one side of a two-input verb), naming each
    role column's distinct values across `dropped`. `exclusions` unchanged
    when `dropped` is empty."""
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
    """Each distinct key of `counted`, a value per column of `columns` with a
    row count, as observation-group coordinates with the summed count, sorted."""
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
    """`exclusions`, plus one more `ExclusionRecord` for `row_count`
    dropped rows under `reason`, for a step that counts its dropped rows
    when the rows are unavailable. `entities` maps each role column the record
    names to the values its dropped rows include there, in any order and
    with repeats. Each is cut to `smallest_distinct`. `parties` and
    `series` are as in `ExclusionRecord`.
    `exclusions` unchanged when `row_count` is zero."""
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
    """A table's `unit` column as one code per row and one cell per code."""

    codes: pa.Array
    cells: list[UnitCell | None]

    @classmethod
    def of(cls, table: pa.Table) -> Units:
        column = table.column(UNIT_COLUMN)
        codes = unit_codes(column)
        return cls(codes=codes.codes, cells=unit_cells(column, codes))

    def declared(self) -> list[UnitCell]:
        """Every distinct non-null unit in grammar collation order. The order
        is total, so it sorts a ref, a `UnitRequest` and a `ComposedUnit`
        together where Python's `sorted` raises `TypeError`."""
        return sorted((cell for cell in self.cells if cell is not None), key=cell_sort_key)

    def mask(self, *units: UnitCell | None) -> pa.Array:
        """Whether each row's unit is one of `units`."""
        wanted = [code for code, cell in enumerate(self.cells) if cell in units]
        return array_kernel("is_in", self.codes, value_set=pa.array(wanted, type=pa.int64()))


def resolve_facets(table: pa.Table, *, unit: UnitCell | None) -> ResolvedUnitAndFacets:
    """The facet resolution `narrow_and_resolve` describes, over `table`,
    whose unit is already resolved to `unit`."""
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
    """Narrow `frame.table` to the caller's scope, then resolve unit and
    facets over that narrowed slice, never the other way around: a row
    outside the caller's scope (a different entity, a different unit) never
    takes part in deciding what unit or facet value the computation runs
    under. Returns the narrowed rows as a filter of `frame.table` in its
    canonical order, the resolution, and the exclusions.

    Narrowing happens in two steps, both optional: to `entity`'s rows (a
    `{role_column: value}` binding), then to `pinned_unit`'s rows (a row
    that leaves `unit` unbound is excluded rather than assumed to match).
    `pinned_unit` is a unit ref or a converted unit, matched against each
    row's `unit` cell by equality.

    A slice with no rows resolves to `unit=None` with no facet selections
    and no warnings, without checking `pinned_unit`: checking a pin against
    no rows would misreport that the frame declares nothing. The caller's
    refusal (`ComparisonPeriodsDisjointError`,
    `ShareOfGrainMismatchError`) names that problem once it sees zero rows.

    Unit: a row leaving `unit` unbound does not take any part in the check. Units are
    read once per distinct value (`unit_codes`), and candidate units are
    ordered by grammar collation, so a ref, a converted `UnitRequest` and a
    `ComposedUnit` order like any two refs. `pinned_unit` must be one of the
    entity-narrowed slice's declared units, or this raises
    `UnitNotPresentError` listing them, and the slice narrows to its rows.
    With no pin, more than one declared unit raises
    `UnitHeterogeneousError`, and zero or one resolves. `exclude_unitless`,
    when set and the slice resolves to a real unit, then drops the rows
    leaving `unit` unbound, as a pin already does. A slice where no row
    declares a unit resolves to `unit=None` and keeps every row.

    Facets (`measurementMethod`, `provenance`): more than one distinct
    declared value on one axis raises `FacetHeterogeneousError`. There is no
    pin for this, only a differently scoped `frame_ref`. Exactly one
    declared value is selected as a `FacetSelection`, with a warning when
    some rows leave the axis unbound. An axis every row leaves unbound
    resolves to nothing. With no pin, facets resolve over the slice before
    `exclude_unitless` drops rows, and again after.

    The exclusions name every row this call dropped: on an entity basis
    first (`entity_not_selected`, one record per `entity` column), then on
    a unit basis (`unit_unbound` for a row leaving `unit` unbound,
    `unit_not_selected` for a row declaring another unit), each tagged
    `side`: which of a two-input verb's sides this call narrows
    (`compare`/`join`'s `left`/`right`, `share_of`'s
    `numerator`/`denominator`), or `None` for a single-input verb.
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
    """`frame.table` narrowed by `pinned_unit` as `narrow_and_resolve`
    narrows it, except that a row leaving `unit` unbound is kept: the rows
    declaring `pinned_unit` or no unit, or every row when `pinned_unit` is
    `None`.

    For a coverage grid (`aggregate`'s and `rank`'s `expected_cell_count`):
    a row `exclude_unitless` drops still counts as an expected but missing
    cell in the grid, and stays in the grid's denominator.
    """
    if pinned_unit is None:
        return frame.table
    return frame.table.filter(Units.of(frame.table).mask(pinned_unit, None))


def facet_columns(facet_selections: Sequence[FacetSelection], *, count: int) -> dict[str, pa.Array]:
    """Each selected facet's ref on `count` output rows, by axis, as `constant`
    columns."""
    return {selection.axis: constant(selection.ref, count) for selection in facet_selections}


def agreed_facets(
    first: Sequence[FacetSelection],
    second: Sequence[FacetSelection],
    *,
    sides: tuple[str, str],
    result: str,
) -> tuple[tuple[FacetSelection, ...], tuple[str, ...]]:
    """The facet selections both sides declare with the same value, and a
    warning for every axis the result leaves unbound because the sides
    disagree on it or only one side declares it. `sides` names `first` and
    `second` in those warnings, and `result` names what the verb computes
    (`sum`, `quotient`)."""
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
    """Every facet axis, in `FACET_IDENTITY_COLUMNS`'s fixed order,
    that both sides declare to different values, as `(axis, left_ref,
    right_ref)`. An axis one side left wholly unbound is not here.
    `cross_side_one_sided_facet_axes` below reports it.
    """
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
    """The first of `cross_side_differing_facet_axes` when the two sides
    share a `stat_var`. `None` when they share none or agree on every axis.

    `compare` and `share_of` each resolve their two sides' facets
    independently through `narrow_and_resolve`. `FacetHeterogeneousError`
    fires only within one side's slice. Nothing else catches one measure
    resolved to `provenance=dcid:P1` on the left paired against the same
    measure resolved to `provenance=dcid:P2` on the right, even though each
    side is internally uniform and resolves cleanly independently. Two
    different measures, such as debt service over GDP, usually come from
    different sources and methods, and each side's selection is the
    right one for its measure, so a differing axis there refuses
    nothing and each verb words it as a warning. One concept published
    under two `stat_var` dcids passes that way too, with the warning naming
    both selections.
    """
    if set(left_stat_vars).isdisjoint(right_stat_vars):
        return None
    differing = cross_side_differing_facet_axes(left, right)
    return differing[0] if differing else None


def cross_side_one_sided_facet_axes(
    left: Sequence[FacetSelection], right: Sequence[FacetSelection]
) -> tuple[tuple[str, str | None, str | None], ...]:
    """Every facet axis where exactly one side declares a value and the
    other left it wholly unbound, as `(axis, left_ref, right_ref)` -- exactly
    one of the two always `None`. One-sided axes do not refuse (unlike axes
    both sides declare to different values). Each caller (`compare`, `share_of`)
    turns findings here into its warning, using its vocabulary
    (left/right or numerator/denominator) and naming which side's value the
    result includes.
    """
    left_map = {selection.axis: selection.ref for selection in left}
    right_map = {selection.axis: selection.ref for selection in right}
    found: list[tuple[str, str | None, str | None]] = []
    for axis in FACET_IDENTITY_COLUMNS:
        left_ref = left_map.get(axis)
        right_ref = right_map.get(axis)
        if (left_ref is None) != (right_ref is None):
            found.append((axis, left_ref, right_ref))
    return tuple(found)


# Backs `validate_entity_columns`, called at four sites: `growth`'s
# `entity_by`, `rank`'s `rank_by`, `compare`'s `left_entity`/`right_entity`,
# and `share_of`'s `numerator_entity`/`denominator_entity`. `growth`/`rank`
# pass these columns into `frame_from_columns(role_keys=...)`, where `stat_var`/
# `time_period` would collide with reserved column names; `compare`/
# `share_of` use their `entity` binding only as a row selector, where
# neither is a legitimate entity-identifying column at all.
#
# `join` is not among the four: `join_keys` is checked against its
# private `_DISALLOWED_JOIN_KEY_COLUMNS` (same membership, same
# role-key-collision reason). `join` does reuse `available_entity_columns`
# below to shape its refusal's retry candidates.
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
    """The columns a retry could use for an entity-identifying
    parameter (`entity_by`, `rank_by`, `join_keys`) against `frame`: every
    declared column outside `_DISALLOWED_ENTITY_COLUMNS`. Every such
    refusal's `fix["available"]` should include this filtered list, not the
    raw `list(frame.columns)`, which would offer many columns that would
    fail if retried.
    """
    return [column for column in frame.columns if column not in _DISALLOWED_ENTITY_COLUMNS]


class UnknownEntityColumnError(Exception):
    """One or more entity-identifying columns (a verb's `entity_by`,
    `rank_by`, or similar) name a column this frame lacks the grain for --
    either the column does not appear in `frame.columns`, or it is a
    disallowed reduction/reserved column (`value`, `status`, `unit`,
    `stat_var`, `time_period`, a facet axis, or `reporting_organisation`). Same shape as
    `dfo_analysis_engine.verbs.aggregate.UnknownGroupByColumnError` -- both map to
    the `role_ambiguous` refusal.
    """

    def __init__(self, columns: Sequence[str], *, available: Sequence[str]) -> None:
        self.columns = tuple(columns)
        self.available = tuple(available)
        super().__init__(f"names unknown/disallowed column(s): {self.columns!r}")


def validate_entity_columns(frame: Frame, columns: Sequence[str]) -> tuple[str, ...]:
    """Validate `columns` are legitimate entity-identifying columns for
    `frame`: each must appear in `frame.columns` and not be a member of
    `_DISALLOWED_ENTITY_COLUMNS`. Returns `columns` as a tuple; raises
    `UnknownEntityColumnError` naming every offending column at once,
    together with the columns a retry could use.
    """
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
    """The input frame has no rows, or more than one distinct
    `stat_var` with nothing telling them apart. Same shape as
    `dfo_analysis_engine.verbs.aggregate.StatVarUnresolvedError` -- both map to
    the `stat_var_unresolved` refusal.
    """

    def __init__(self, *, reason: str, distinct_stat_vars: Sequence[str] = ()) -> None:
        self.reason = reason
        self.distinct_stat_vars = tuple(distinct_stat_vars)
        super().__init__(reason)


def require_single_stat_var(frame: Frame) -> str:
    """The frame's sole `stat_var`, or raise `StatVarUnresolvedError`.

    Unlike `run_aggregate`'s resolution, there is no "unless `stat_var`
    is itself a grouping column" escape hatch here -- no verb using this
    helper groups by `stat_var`, so a frame including more than one always
    refuses rather than silently picking one arbitrarily.
    """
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
