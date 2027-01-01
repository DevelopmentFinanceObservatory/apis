"""The `join` engine: inner join of two frames on role columns plus `time_period`.

A frame has one `value` column, so the output is long format, one row per matched key per side, told
apart by `stat_var`. Dropped keys are counted on both sides. A key repeated within one side is
refused, since a join never reduces values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import pyarrow as pa
from dfo_frame_grammar import Frame, array_kernel, widen_frame_table
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    STATUS_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitCell,
)

from dfo_analysis_engine.kernel.columnar import (
    attribute_column,
    keys_unique,
    repeated,
    reported,
    row_cells,
)
from dfo_analysis_engine.kernel.common import (
    NOT_A_FACT,
    Exclusions,
    FacetSelection,
    KeyPairs,
    SeriesRows,
    available_entity_columns,
    combine_exclusions,
    frame_keeping_role_types,
    narrow_and_resolve,
    record_exclusion,
    require_single_stat_var,
    role_columns,
    series_rows,
)
from dfo_analysis_engine.verbs.aggregate import (
    refuse_untyped_code_groups,
    refuse_untyped_code_matches,
)
from dfo_analysis_engine.verbs.side_read import SideRead, described, same_names

# Never a join key: these are reduced, reserved, resolved first or outside the grain, and
# `time_period` is always matched implicitly. `stat_var` would only match rows of one `StatVar`.
_DISALLOWED_JOIN_KEY_COLUMNS = frozenset(
    {
        STAT_VAR_COLUMN,
        TIME_PERIOD_COLUMN,
        VALUE_COLUMN,
        STATUS_COLUMN,
        UNIT_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    }
    | set(FACET_IDENTITY_COLUMNS)
)

_LEFT_ROW = "left_row"
_RIGHT_ROW = "right_row"


class JoinUnknownKeyError(Exception):
    """A join key the frame it keys does not have, or may not be keyed on."""

    def __init__(
        self, columns: Sequence[str], *, available: Sequence[str], parameter: str = "join_keys"
    ) -> None:
        self.columns = tuple(columns)
        self.available = tuple(available)
        self.parameter = parameter
        super().__init__(f"{parameter} names unknown/disallowed column(s): {self.columns!r}")


class JoinRightKeysPartialError(Exception):
    def __init__(self, *, columns: Sequence[str]) -> None:
        self.columns = tuple(columns)
        super().__init__(f"right_keys leaves out join_keys column(s): {self.columns!r}")


class JoinAmbiguousKeyError(Exception):
    """More than one row on one side has the same join key."""

    def __init__(self, *, side: str, key_columns: Sequence[str], available: Sequence[str]) -> None:
        self.side = side
        self.key_columns = tuple(key_columns)
        self.available = tuple(available)
        super().__init__(f"{side} side carries more than one row for one join key")


class JoinNoCommonKeyColumnsError(Exception):
    """Auto-detection found no shared role column while both sides declare one, so joining on
    `time_period` alone would pair unrelated rows.
    """

    def __init__(self, *, left_columns: Sequence[str], right_columns: Sequence[str]) -> None:
        self.left_columns = tuple(left_columns)
        self.right_columns = tuple(right_columns)
        super().__init__(
            f"auto-detected no role column in common (left declares {self.left_columns!r}, "
            f"right declares {self.right_columns!r}); joining on time_period alone would "
            "pair unrelated rows"
        )


class JoinResultTooLargeError(Exception):
    """The output, two rows per matched key, would exceed `max_output_rows`."""

    def __init__(self, *, row_count: int, ceiling: int) -> None:
        self.row_count = row_count
        self.ceiling = ceiling
        super().__init__(f"the joined output would have {row_count} rows, over {ceiling}")


class JoinOutputCollisionError(Exception):
    """Both sides have one `stat_var`, unit and facets, so a key's two rows would share a grain."""

    def __init__(self, *, left_stat_var: str, right_stat_var: str) -> None:
        self.left_stat_var = left_stat_var
        self.right_stat_var = right_stat_var
        super().__init__(
            f"both sides resolved to stat_var {left_stat_var!r} with the same unit and "
            "facets; the joined output would collide"
        )


@dataclass(frozen=True, kw_only=True)
class MatchedKey:
    key: tuple[tuple[str, str], ...]
    time_period: str
    left_value: float
    right_value: float


@dataclass(frozen=True, kw_only=True)
class MatchedKeys:
    """Matched keys as Arrow arrays. No `MatchedKey` is built until `rows` is called."""

    role_cells: Mapping[str, pa.Array]
    time_periods: pa.Array
    left_values: pa.Array
    right_values: pa.Array

    def __len__(self) -> int:
        return len(self.time_periods)

    def rows(self) -> tuple[MatchedKey, ...]:
        role_values = [values.to_pylist() for values in self.role_cells.values()]
        return tuple(
            MatchedKey(
                key=tuple(zip(self.role_cells, key_values, strict=True)),
                time_period=time_period,
                left_value=left_value,
                right_value=right_value,
            )
            for *key_values, time_period, left_value, right_value in zip(
                *role_values,
                self.time_periods.to_pylist(),
                self.left_values.to_pylist(),
                self.right_values.to_pylist(),
                strict=True,
            )
        )


@dataclass(frozen=True, kw_only=True)
class JoinResult:
    """What `call_verb` needs of a `join`."""

    frame: Frame
    left_resolved_unit: UnitCell | None
    right_resolved_unit: UnitCell | None
    left_facet_selections: tuple[FacetSelection, ...]
    right_facet_selections: tuple[FacetSelection, ...]
    warnings: tuple[str, ...]
    join_keys: tuple[str, ...]
    right_key_columns: tuple[str, ...]
    matched_keys: MatchedKeys
    left_dropped_key_count: int
    right_dropped_key_count: int
    left_unmatched_entity_count: int
    right_unmatched_entity_count: int
    exclusions: Exclusions = field(default_factory=Exclusions)
    left_unmatched_keys: tuple[KeyPairs, ...] = field(default=(), metadata={NOT_A_FACT: True})
    right_unmatched_keys: tuple[KeyPairs, ...] = field(default=(), metadata={NOT_A_FACT: True})
    keys_without_shared_period: tuple[KeyPairs, ...] = field(
        default=(), metadata={NOT_A_FACT: True}
    )
    left_only_rows: tuple[SeriesRows, ...] = field(default=(), metadata={NOT_A_FACT: True})
    right_only_rows: tuple[SeriesRows, ...] = field(default=(), metadata={NOT_A_FACT: True})
    reporter_cells: pa.Array | None = field(default=None, repr=False, metadata={NOT_A_FACT: True})
    reads: tuple[SideRead, ...] = field(repr=False, metadata={NOT_A_FACT: True})


def _resolve_join_keys(
    left_frame: Frame,
    right_frame: Frame,
    *,
    join_keys: Sequence[str],
    right_keys: Mapping[str, str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The left and right columns to join on, beyond `time_period`.

    Raises:
        JoinNoCommonKeyColumnsError: Auto-detection finds none and both sides declare a role.
    """
    left_role_columns = set(role_columns(left_frame)) - _DISALLOWED_JOIN_KEY_COLUMNS
    right_role_columns = set(role_columns(right_frame)) - _DISALLOWED_JOIN_KEY_COLUMNS
    if right_keys:
        missing = sorted(set(join_keys) - set(right_keys))
        if missing:
            raise JoinRightKeysPartialError(columns=missing)
        right = tuple(right_keys[column] for column in join_keys)
        for parameter, columns, held in (
            ("join_keys", join_keys, left_role_columns),
            ("right_keys", right, right_role_columns),
        ):
            invalid = [column for column in columns if column not in held]
            if invalid:
                raise JoinUnknownKeyError(invalid, available=sorted(held), parameter=parameter)
        return tuple(join_keys), right
    if join_keys:
        invalid = [
            column
            for column in join_keys
            if column not in left_role_columns or column not in right_role_columns
        ]
        if invalid:
            available = sorted(left_role_columns & right_role_columns)
            raise JoinUnknownKeyError(invalid, available=available)
        return tuple(join_keys), tuple(join_keys)
    common = left_role_columns & right_role_columns
    # `and`: a side with no role column has nothing to conflict, and a repeated key there is caught
    # as ambiguous.
    if not common and (left_role_columns and right_role_columns):
        raise JoinNoCommonKeyColumnsError(
            left_columns=sorted(left_role_columns), right_columns=sorted(right_role_columns)
        )
    return tuple(sorted(common)), tuple(sorted(common))


def _keyed_table(
    frame: Frame,
    *,
    side: Literal["left", "right"],
    key_columns: Sequence[str],
    keyed: Mapping[str, str],
    pinned_unit: UnitCell | None,
) -> tuple[pa.Table, UnitCell | None, tuple[FacetSelection, ...], Exclusions]:
    """Resolve a side's unit and facets and narrow it to the rows that take part.

    Raises:
        UntypedCodeGroupError, JoinAmbiguousKeyError
    """
    # `exclude_unitless=True` so that no matched value is labelled with a unit its row never
    # declared.
    table, resolved, exclusions = narrow_and_resolve(
        frame, pinned_unit=pinned_unit, exclude_unitless=True, side=side
    )
    refuse_untyped_code_groups(frame, keyed, table=table)
    if not keys_unique(table, [*key_columns, TIME_PERIOD_COLUMN]):
        raise JoinAmbiguousKeyError(
            side=side, key_columns=key_columns, available=available_entity_columns(frame)
        )
    return table, resolved.unit, resolved.facet_selections, exclusions


def _match_key_names(count: int) -> list[str]:
    return [f"key_{position}" for position in range(count)]


def _match_table(table: pa.Table, key: Sequence[str], *, row: str) -> pa.Table:
    return pa.Table.from_arrays(
        [*table.select(key).columns, pa.array(range(table.num_rows), type=pa.int64())],
        names=[*_match_key_names(len(key)), row],
    )


def _unmatched(table: pa.Table, matched_rows: pa.Array) -> pa.Table:
    positions = pa.array(range(table.num_rows), type=pa.int64())
    return table.filter(
        array_kernel("invert", array_kernel("is_in", positions, value_set=matched_rows))
    )


def _unmatched_entities(
    table: pa.Table, columns: Sequence[str], matched: pa.Table
) -> list[tuple[str, ...]]:
    names = _match_key_names(len(columns))
    held = pa.table([table.column(column) for column in columns], names=names)
    missing = (
        held.group_by(names)
        .aggregate([])
        .join(matched.select(names), keys=names, join_type="left anti")
    )
    keys = zip(*(missing.column(name).to_pylist() for name in names), strict=True)
    return sorted(keys)


def _rows_of_matched(
    dropped: pa.Table, columns: Sequence[str], *, unmatched: Iterable[tuple[str, ...]]
) -> tuple[SeriesRows, ...]:
    if not columns:
        return ()
    absent = frozenset(unmatched)
    keys = zip(*(dropped.column(column).to_pylist() for column in columns), strict=True)
    return series_rows(columns, ((key, 1) for key in keys if key not in absent))


def _named(keys: Iterable[tuple[str, ...]], columns: Sequence[str]) -> tuple[KeyPairs, ...]:
    return tuple(tuple(zip(columns, key, strict=True)) for key in keys)


def run_join(
    left_frame: Frame,
    right_frame: Frame,
    *,
    join_keys: Sequence[str] = (),
    right_keys: Mapping[str, str] | None = None,
    left_pinned_unit: UnitCell | None = None,
    right_pinned_unit: UnitCell | None = None,
    max_output_rows: int | None = None,
) -> JoinResult:
    """Inner-join the two frames on their shared role columns, or `join_keys`, plus `time_period`."""
    left_stat_var = require_single_stat_var(left_frame)
    right_stat_var = require_single_stat_var(right_frame)
    key_columns, right_key_columns = _resolve_join_keys(
        left_frame, right_frame, join_keys=join_keys, right_keys=right_keys or {}
    )
    key = [*key_columns, TIME_PERIOD_COLUMN]
    right_key = [*right_key_columns, TIME_PERIOD_COLUMN]

    right_parameter = "right_keys" if right_keys else "join_keys"
    left_table, left_unit, left_facets, left_exclusions = _keyed_table(
        left_frame,
        side="left",
        key_columns=key_columns,
        keyed=dict.fromkeys(key_columns, "join_keys"),
        pinned_unit=left_pinned_unit,
    )
    right_table, right_unit, right_facets, right_exclusions = _keyed_table(
        right_frame,
        side="right",
        key_columns=right_key_columns,
        keyed=dict.fromkeys(right_key_columns, right_parameter),
        pinned_unit=right_pinned_unit,
    )
    refuse_untyped_code_matches(
        left_frame,
        right_frame,
        [
            ((left, "join_keys"), (right, right_parameter))
            for left, right in zip(key_columns, right_key_columns, strict=True)
        ],
        left_table=left_table,
        right_table=right_table,
    )

    # Every key is unique on its side, so the key columns order the matches.
    match_key = _match_key_names(len(key))
    matched = _match_table(left_table, key, row=_LEFT_ROW).join(
        _match_table(right_table, right_key, row=_RIGHT_ROW), keys=match_key, join_type="inner"
    )
    count = matched.num_rows
    if max_output_rows is not None and 2 * count > max_output_rows:
        raise JoinResultTooLargeError(row_count=2 * count, ceiling=max_output_rows)
    matched = matched.take(
        array_kernel(
            "sort_indices", matched, sort_keys=[(column, "ascending") for column in match_key]
        )
    )
    left_rows = matched.column(_LEFT_ROW).combine_chunks()
    right_rows = matched.column(_RIGHT_ROW).combine_chunks()

    left_dropped = _unmatched(left_table, left_rows)
    right_dropped = _unmatched(right_table, right_rows)
    left_unmatched: list[tuple[str, ...]] = []
    right_unmatched: list[tuple[str, ...]] = []
    if key_columns:
        left_unmatched = _unmatched_entities(left_table, key_columns, matched)
        right_unmatched = _unmatched_entities(right_table, right_key_columns, matched)
    in_both = frozenset(left_unmatched).intersection(right_unmatched)
    exclusions = combine_exclusions(left_exclusions, right_exclusions)
    exclusions = record_exclusion(
        exclusions, frame=left_frame, reason="unmatched_key", dropped=left_dropped, side="left"
    )
    exclusions = record_exclusion(
        exclusions, frame=right_frame, reason="unmatched_key", dropped=right_dropped, side="right"
    )

    if count:
        left_facet_set = {(selection.axis, selection.ref) for selection in left_facets}
        right_facet_set = {(selection.axis, selection.ref) for selection in right_facets}
        if (
            left_stat_var == right_stat_var
            and left_unit == right_unit
            and left_facet_set == right_facet_set
        ):
            raise JoinOutputCollisionError(
                left_stat_var=left_stat_var, right_stat_var=right_stat_var
            )

    if left_table.schema.field(UNIT_COLUMN) != right_table.schema.field(UNIT_COLUMN):
        left_table = widen_frame_table(left_table, recipe=True)
        right_table = widen_frame_table(right_table, recipe=True)
    left_values = left_table.column(VALUE_COLUMN).take(left_rows).combine_chunks()
    right_values = right_table.column(VALUE_COLUMN).take(right_rows).combine_chunks()
    key_cells = {
        column: matched.column(match_column).combine_chunks()
        for column, match_column in zip(key, match_key, strict=True)
    }
    left_facet_refs = {selection.axis: selection.ref for selection in left_facets}
    right_facet_refs = {selection.axis: selection.ref for selection in right_facets}
    output_frame, reporter_cells = reported(
        frame_keeping_role_types(
            {
                STAT_VAR_COLUMN: pa.concat_arrays(
                    [repeated(left_stat_var, count), repeated(right_stat_var, count)]
                ),
                **{column: pa.concat_arrays([cells, cells]) for column, cells in key_cells.items()},
                VALUE_COLUMN: pa.concat_arrays([left_values, right_values]),
                UNIT_COLUMN: pa.concat_arrays(
                    [
                        left_table.column(UNIT_COLUMN).take(left_rows).combine_chunks(),
                        right_table.column(UNIT_COLUMN).take(right_rows).combine_chunks(),
                    ]
                ),
                **{
                    axis: pa.concat_arrays(
                        [
                            repeated(left_facet_refs.get(axis), count),
                            repeated(right_facet_refs.get(axis), count),
                        ]
                    )
                    for axis in FACET_IDENTITY_COLUMNS
                },
                **attribute_column(_side_members(left_table, left_rows, right_table, right_rows)),
            },
            role_keys=key_columns,
            source=left_frame,
        )
    )

    warnings: list[str] = []
    if left_dropped.num_rows or right_dropped.num_rows:
        warnings.append(
            f"{left_dropped.num_rows} left-side and {right_dropped.num_rows} right-side key(s) "
            "had no match on the other side and were dropped (inner join)."
        )

    return JoinResult(
        frame=output_frame,
        left_resolved_unit=left_unit,
        right_resolved_unit=right_unit,
        left_facet_selections=left_facets,
        right_facet_selections=right_facets,
        warnings=tuple(warnings),
        join_keys=key_columns,
        right_key_columns=right_key_columns,
        matched_keys=MatchedKeys(
            role_cells={column: key_cells[column] for column in key_columns},
            time_periods=key_cells[TIME_PERIOD_COLUMN],
            left_values=left_values,
            right_values=right_values,
        ),
        left_dropped_key_count=left_dropped.num_rows,
        right_dropped_key_count=right_dropped.num_rows,
        left_unmatched_entity_count=len(left_unmatched),
        right_unmatched_entity_count=len(right_unmatched),
        exclusions=exclusions,
        left_unmatched_keys=_named((k for k in left_unmatched if k not in in_both), key_columns),
        right_unmatched_keys=_named(
            (k for k in right_unmatched if k not in in_both), right_key_columns
        ),
        keys_without_shared_period=_named(sorted(in_both), key_columns),
        left_only_rows=_rows_of_matched(left_dropped, key_columns, unmatched=left_unmatched),
        right_only_rows=_rows_of_matched(
            right_dropped, right_key_columns, unmatched=right_unmatched
        ),
        reporter_cells=reporter_cells,
        reads=(
            SideRead(
                slot="frame_ref",
                rows=_matched(left_frame, left_table, left_rows),
                names=same_names(key_columns),
            ),
            SideRead(
                slot="right_frame_ref",
                rows=_matched(right_frame, right_table, right_rows),
                names={
                    **dict(zip(right_key_columns, key_columns, strict=True)),
                    STAT_VAR_COLUMN: STAT_VAR_COLUMN,
                },
            ),
        ),
    )


def _matched(frame: Frame, table: pa.Table, rows: pa.Array) -> pa.Table:
    held = described(frame, table)
    return held if len(rows) == table.num_rows else held.take(rows)


def _side_members(
    left_table: pa.Table, left_rows: pa.Array, right_table: pa.Table, right_rows: pa.Array
) -> pa.Array | None:
    """The reporter cells of the output, left rows then right rows, `None` when neither side has the
    column.
    """
    left, right = row_cells(left_table, left_rows), row_cells(right_table, right_rows)
    if left is None and right is None:
        return None
    return pa.concat_arrays(
        [
            cells if cells is not None else repeated(None, len(rows))
            for cells, rows in ((left, left_rows), (right, right_rows))
        ]
    )
