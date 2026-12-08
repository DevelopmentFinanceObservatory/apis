"""Checks streamed pivot results against the whole-table implementation."""

from __future__ import annotations

from collections.abc import Iterator
from typing import ClassVar

import pytest

from dfo_data_tools.materialise.output.pivot import (
    analyse_pivot,
    fold_pivot_chunks,
    pivot,
    pivot_chunks,
)
from dfo_data_tools.materialise.output.profile import PivotFeasibility
from dfo_data_tools.materialise.output.reshape import (
    ColumnClassification,
    PivotNotUniqueError,
    PivotOverCellCapError,
    PivotOverColumnCapError,
    Table,
)
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError

_GROUPBY_COLUMNS = (
    "stat_var",
    "recipient",
    "time_period",
    "value",
    "unit",
    "measurementMethod",
    "provenance",
    "status",
)


def _groupby_row(
    stat_var: str, recipient: str, year: str, value: float, *, unit: str = "USD"
) -> tuple[object, ...]:
    return (stat_var, recipient, year, value, unit, "GrantEquivalent", "OECD_DAC2A", None)


def _chunks(
    columns: tuple[str, ...], rows: list[tuple[object, ...]], bounds: list[int]
) -> list[Table]:
    return [
        Table(columns=columns, rows=tuple(rows[bounds[i] : bounds[i + 1]]))
        for i in range(len(bounds) - 1)
    ]


_PIVOT_CLASSIFICATION = ColumnClassification(
    facet_axis_columns=frozenset({"unit", "measurementMethod", "provenance"}),
    non_droppable_columns=frozenset({"stat_var", "recipient", "time_period", "unit", "provenance"}),
    attribute_columns=frozenset(),
)


class TestPivotChunksDigest:
    """Checks streamed pivots against whole-table pivots."""

    def test_a_wide_pivot_split_across_three_chunks_matches_the_whole_table_result(self):
        rows = [
            _groupby_row("dcid:SV_A", "country/KEN", "2015", 10.0),
            _groupby_row("dcid:SV_A", "country/KEN", "2016", 20.0),
            _groupby_row("dcid:SV_A", "country/TZA", "2015", 5.0),
            _groupby_row("dcid:SV_A", "country/TZA", "2016", 7.0),
        ]
        whole = Table(columns=_GROUPBY_COLUMNS, rows=tuple(rows))
        expected = pivot(
            whole,
            index="recipient",
            columns="time_period",
            column_cap=100,
            cell_cap=1000,
            classification=_PIVOT_CLASSIFICATION,
        )

        streamed = pivot_chunks(
            iter(_chunks(_GROUPBY_COLUMNS, rows, [0, 1, 3, len(rows)])),
            index="recipient",
            columns="time_period",
            column_cap=100,
            cell_cap=1000,
            classification=_PIVOT_CLASSIFICATION,
        )

        assert streamed == expected
        assert streamed.columns == ("recipient", "2015", "2016")

    def test_a_duplicate_key_across_chunks_still_refuses_pivot_not_unique(self):
        rows = [
            _groupby_row("dcid:SV_A", "country/KEN", "2015", 10.0),
            _groupby_row("dcid:SV_A", "country/KEN", "2015", 999.0),
        ]
        with pytest.raises(PivotNotUniqueError):
            pivot_chunks(
                iter(_chunks(_GROUPBY_COLUMNS, rows, [0, 1, 2])),
                index="recipient",
                columns="time_period",
                column_cap=100,
                cell_cap=1000,
                classification=_PIVOT_CLASSIFICATION,
            )

    def test_requires_at_least_one_chunk(self):
        with pytest.raises(MaterialisationUsageError):
            pivot_chunks(
                iter([]),
                index="recipient",
                columns="time_period",
                column_cap=100,
                cell_cap=1000,
                classification=_PIVOT_CLASSIFICATION,
            )

    @pytest.mark.parametrize("bounds", [[0, 3], [0, 1, 3], [0, 1, 2, 3]])
    def test_duplicate_key_detail_matches_pivot_across_chunk_splits(self, bounds):
        # Three duplicates verify detail is stable across chunk boundaries.
        rows = [
            _groupby_row("dcid:SV_A", "country/KEN", "2015", 10.0),
            _groupby_row("dcid:SV_A", "country/KEN", "2015", 20.0),
            _groupby_row("dcid:SV_A", "country/KEN", "2015", 30.0),
        ]
        whole = Table(columns=_GROUPBY_COLUMNS, rows=tuple(rows))
        with pytest.raises(PivotNotUniqueError) as whole_exc:
            pivot(
                whole,
                index="recipient",
                columns="time_period",
                column_cap=100,
                cell_cap=1000,
                classification=_PIVOT_CLASSIFICATION,
            )
        with pytest.raises(PivotNotUniqueError) as streamed_exc:
            pivot_chunks(
                iter(_chunks(_GROUPBY_COLUMNS, rows, bounds)),
                index="recipient",
                columns="time_period",
                column_cap=100,
                cell_cap=1000,
                classification=_PIVOT_CLASSIFICATION,
            )
        assert streamed_exc.value.duplicate_keys == whole_exc.value.duplicate_keys
        assert streamed_exc.value.truncated == whole_exc.value.truncated


def _known(*, duplicate_keys: bool, width: int, cells: int) -> PivotFeasibility:
    return PivotFeasibility(
        index="recipient",
        columns="time_period",
        duplicate_keys=duplicate_keys,
        homogeneous=True,
        unique=not duplicate_keys,
        width=width,
        cells=cells,
        varying=(("stat_var", 2),) if duplicate_keys else (),
    )


class TestPivotFoldKnownShape:
    """A stored shape lets the fold refuse a cap before it stores any key."""

    _ROWS = (
        _groupby_row("dcid:SV_A", "country/KEN", "2015", 10.0),
        _groupby_row("dcid:SV_B", "country/KEN", "2015", 20.0),
    )

    def _chunks_stopping_after_the_first(self) -> Iterator[Table]:
        yield Table(columns=_GROUPBY_COLUMNS, rows=self._ROWS[:1])
        raise AssertionError("the fold read past the first chunk")

    @pytest.mark.parametrize(
        ("width", "cells", "expected"),
        [(101, 101, PivotOverColumnCapError), (3, 1001, PivotOverCellCapError)],
        ids=["column_cap", "cell_cap"],
    )
    def test_a_known_shape_over_a_cap_refuses_before_reading_further(self, width, cells, expected):
        outcome = fold_pivot_chunks(
            self._chunks_stopping_after_the_first(),
            index="recipient",
            columns="time_period",
            column_cap=100,
            cell_cap=1000,
            classification=_PIVOT_CLASSIFICATION,
            known=_known(duplicate_keys=False, width=width, cells=cells),
        )

        assert isinstance(outcome.violation, expected)
        assert (outcome.violation.count, outcome.table) == (max(width, cells), None)

    def test_known_duplicate_keys_keep_the_scan_and_name_the_varying_columns(self):
        # Duplicate keys refuse ahead of the caps, so the fold scans to find them.
        outcome = fold_pivot_chunks(
            iter([Table(columns=_GROUPBY_COLUMNS, rows=self._ROWS)]),
            index="recipient",
            columns="time_period",
            column_cap=100,
            cell_cap=1000,
            classification=_PIVOT_CLASSIFICATION,
            known=_known(duplicate_keys=True, width=10_000, cells=10_000),
        )

        assert isinstance(outcome.violation, PivotNotUniqueError)
        assert outcome.violation.duplicate_keys == (("country/KEN", "2015"),)
        assert outcome.violation.varying == (("stat_var", 2),)


class TestPivotFoldVaryingWithoutKnown:
    """Without stored facts the fold names the varying columns as `analyse_pivot` does."""

    _ROWS: ClassVar[list[tuple[object, ...]]] = [
        _groupby_row("dcid:SV_A", "country/KEN", "2015", 10.0, unit="USD"),
        _groupby_row("dcid:SV_A", "country/KEN", "2015", 11.0, unit="EUR"),
        _groupby_row("dcid:SV_B", "country/TZA", "2015", 12.0, unit="GBP"),
        _groupby_row("dcid:SV_A", "country/TZA", "2016", 13.0, unit="USD"),
        _groupby_row("dcid:SV_B", "country/TZA", "2016", 14.0, unit="USD"),
    ]

    @pytest.mark.parametrize("bounds", [[0, 5], [0, 1, 2, 5]], ids=["one_chunk", "split_chunks"])
    def test_varying_matches_the_whole_table_analysis(self, bounds):
        outcome = fold_pivot_chunks(
            iter(_chunks(_GROUPBY_COLUMNS, self._ROWS, bounds)),
            index="recipient",
            columns="time_period",
            column_cap=100,
            cell_cap=1000,
            classification=_PIVOT_CLASSIFICATION,
        )
        analysis = analyse_pivot(
            Table(columns=_GROUPBY_COLUMNS, rows=tuple(self._ROWS)),
            index="recipient",
            columns="time_period",
            classification=_PIVOT_CLASSIFICATION,
        )

        assert isinstance(outcome.violation, PivotNotUniqueError)
        assert analysis.varying == (("stat_var", 2), ("unit", 3))
        assert outcome.violation.varying == analysis.varying
