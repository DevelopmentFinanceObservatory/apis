"""`run_rank`: competition ranking, tie-break-by-total-ordering, the
coverage grid, and every refusal condition.
"""

from __future__ import annotations

import json
import math
import tracemalloc
from collections.abc import Callable
from itertools import permutations
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame, build_frame_from_arrow
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart
from frame_fixtures import (
    multi_unit_frame,
    plain_single_unit_frame,
    unit_and_unitless_row_frame,
)

from dfo_analysis_engine.kernel.common import (
    Exclusions,
    PooledParties,
    StatVarUnresolvedError,
    UnitHeterogeneousError,
    UnknownEntityColumnError,
)
from dfo_analysis_engine.run.facts_json import facts_json
from dfo_analysis_engine.spec.op_spec import CategoryMatchPredicate
from dfo_analysis_engine.verbs import rank as rank_module
from dfo_analysis_engine.verbs.aggregate import (
    ComposedUnitSumError,
    NonFiniteAggregateResultError,
    UnsupportedAggregationError,
    run_aggregate,
)
from dfo_analysis_engine.verbs.filter import run_filter
from dfo_analysis_engine.verbs.rank import (
    RankAmbiguousEntityError,
    RankNoRowsInWindowError,
    RankResult,
    run_rank,
)

_FIXTURES = Path(__file__).parents[1] / "fixtures"


def _frame(rows: list[dict[str, object]], *, role_keys: list[str] | None = None) -> Frame:
    return Frame.build(role_keys=role_keys or ["reporter"], rows=rows)


def _row(
    *, reporter: str = "dcid:USA", year: str = "2020", value: float = 1.0, **extra: object
) -> dict:
    return {
        "stat_var": "dcid:X",
        "reporter": reporter,
        "time_period": year,
        "value": value,
        **extra,
    }


_PER_HEAD_JSON = {"numerator": "dcid:USDollar", "denominator": {"stat_var": "dcid:Count_Person"}}
_PER_HEAD = ComposedUnit(numerator="dcid:USDollar", denominator=StatVarPart("dcid:Count_Person"))


# Golden file -----------------------------------------------------------------


def test_golden_worked_rank_matches_the_committed_fixture() -> None:
    golden = json.loads((_FIXTURES / "rank_golden.json").read_text())
    frame = plain_single_unit_frame()

    result = run_rank(
        frame,
        rank_by=tuple(golden["rank_by"]),
        aggregation=golden["aggregation"],
        window_start=golden["window_start"],
        window_end=golden["window_end"],
        ascending=False,
    )

    assert result.overall_coverage_fraction == golden["expected_overall_coverage_fraction"]
    actual = [
        {
            "entity_key": [list(pair) for pair in er.entity_key],
            "value": er.value,
            "rank": er.rank,
            "row_count": er.row_count,
            "coverage_fraction": er.coverage_fraction,
        }
        for er in result.entity_ranks
    ]
    assert actual == golden["expected_entity_ranks"]


def test_collapse_mode_output_frame_is_unchanged_byte_for_byte() -> None:
    """`per_period`'s default (`False`) must build the identical output
    frame the collapsing path always has -- `value` the measured value,
    `unit` the resolved unit, one row per entity labelled with the window's
    observed extent. This is the regression bar
    the per-period grouping added in this PR must clear, the same discipline
    `test_numerator_by_empty_reproduces_the_output_frame_byte_for_byte`
    applies to keyed share_of's `numerator_by=()` default."""
    golden = json.loads((_FIXTURES / "rank_golden.json").read_text())
    frame = plain_single_unit_frame()

    result = run_rank(
        frame,
        rank_by=tuple(golden["rank_by"]),
        aggregation=golden["aggregation"],
        window_start=golden["window_start"],
        window_end=golden["window_end"],
        ascending=False,
    )

    assert result.per_period is False
    assert result.frame.columns == (
        "stat_var",
        "reporter",
        "time_period",
        "value",
        "unit",
        "measurementMethod",
        "provenance",
        "status",
    )
    expected_rows = [
        {
            "stat_var": "dcid:OfficialDevelopmentAssistanceNet_Disbursement",
            "reporter": entry["entity_key"][0][1],
            "time_period": "2021/2023",
            "value": entry["value"],
            "unit": "dcid:USDollar",
            "measurementMethod": None,
            "provenance": None,
            "status": None,
        }
        for entry in golden["expected_entity_ranks"]
    ]
    # `Frame.build` sorts its rows (by role key, not by rank), so the
    # comparison is order-insensitive -- the row *content*, not the row
    # *order*, is this test's regression bar; `entity_ranks` order
    # is already covered by the golden test above.
    actual_rows = [dict(zip(result.frame.columns, row, strict=True)) for row in result.frame.rows]
    assert sorted(actual_rows, key=lambda row: row["reporter"]) == sorted(
        expected_rows, key=lambda row: row["reporter"]
    )


# Declared tie policy: competition ranking, tie-break by total ordering ---------


def test_policy_tied_values_share_a_competition_rank_number() -> None:
    """The declared policy: competition ranking ("1224") --
    tied entities share a rank number, and the next distinct value's rank
    skips ahead by the tie's size. Pinned so a switch to dense ("1223")
    or ordinal ("1234") ranking fails this test."""
    frame = _frame(
        [
            _row(reporter="dcid:AAA", year="2020", value=100.0),
            _row(reporter="dcid:BBB", year="2020", value=100.0),
            _row(reporter="dcid:CCC", year="2020", value=50.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
    )
    ranks = {dict(er.entity_key)["reporter"]: er.rank for er in result.entity_ranks}
    assert ranks == {"dcid:AAA": 1, "dcid:BBB": 1, "dcid:CCC": 3}


def test_policy_tie_order_is_broken_by_the_frame_grammars_total_ordering() -> None:
    """A genuine tie: two entities share a value. The rank NUMBER ties, but
    the ORDER they're listed in is deterministic -- the frame grammar's
    total ordering over `rank_by`'s values (Unicode code point of the NFC
    form), not insertion order or a hash."""
    frame = _frame(
        [
            _row(reporter="dcid:ZZZ", year="2020", value=100.0),
            _row(reporter="dcid:AAA", year="2020", value=100.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
    )
    ordered_reporters = [dict(er.entity_key)["reporter"] for er in result.entity_ranks]
    assert ordered_reporters == ["dcid:AAA", "dcid:ZZZ"]
    assert result.entity_ranks[0].rank == result.entity_ranks[1].rank == 1


def test_ascending_reverses_the_primary_order_but_not_the_tie_break() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:AAA", year="2020", value=10.0),
            _row(reporter="dcid:BBB", year="2020", value=20.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=True,
    )
    assert [dict(er.entity_key)["reporter"] for er in result.entity_ranks] == [
        "dcid:AAA",
        "dcid:BBB",
    ]


# Optional aggregation over a window (reuses aggregate's reduction) ---------


def test_aggregation_reduces_each_entitys_rows_before_ranking() -> None:
    frame = plain_single_unit_frame()
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="sum",
        window_start="2021",
        window_end="2023",
        ascending=False,
    )
    assert result.entity_ranks[0].value == pytest.approx(166_683_000_000.0)  # USA


def test_no_aggregation_requires_exactly_one_row_per_entity() -> None:
    frame = _frame([_row(reporter="dcid:USA", year="2020", value=42.0)])
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
    )
    assert result.entity_ranks[0].value == 42.0


def test_a_one_year_window_ranks_that_years_rows_without_an_aggregation() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2019", value=9.0),
            _row(reporter="dcid:USA", year="2020", value=1.0),
            _row(reporter="dcid:GBR", year="2019", value=1.0),
            _row(reporter="dcid:GBR", year="2020", value=2.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start="2020",
        window_end="2020",
        ascending=False,
    )
    assert [(rank.entity_key, rank.value) for rank in result.entity_ranks] == [
        ((("reporter", "dcid:GBR"),), 2.0),
        ((("reporter", "dcid:USA"),), 1.0),
    ]
    (outside,) = [r for r in result.exclusions.records if r.reason == "outside_window"]
    assert outside.row_count == 2


def test_entity_value_normalises_negative_zero() -> None:
    """A raw single-row value of IEEE-754 negative zero reaches `run_rank`
    unnormalised (`aggregation=None` takes it as-is) -- `value = entity_
    values[key] + 0.0` normalises it at the engine boundary, not left to
    the digest's render-time `_format_number`, so `EntityRank.value`
    and `run_rank`'s output frame store positive zero, not only what
    the digest renders."""
    frame = _frame([_row(reporter="dcid:USA", year="2020", value=-0.0)])
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
    )
    assert repr(result.entity_ranks[0].value) == "0.0"


# max / min -----------------------------------------------------------------------


def test_max_aggregation_reduces_to_the_largest_value_before_ranking() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=10.0),
            _row(reporter="dcid:USA", year="2021", value=30.0),
            _row(reporter="dcid:GBR", year="2020", value=50.0),
            _row(reporter="dcid:GBR", year="2021", value=5.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="max",
        window_start="2020",
        window_end="2021",
        ascending=False,
    )
    by_reporter = {dict(er.entity_key)["reporter"]: er.value for er in result.entity_ranks}
    assert by_reporter == {"dcid:USA": 30.0, "dcid:GBR": 50.0}


def test_max_aggregation_labels_the_entity_row_by_the_window_not_the_winning_period() -> None:
    """`run_rank` discards the winning member's period under `max`/`min`
    -- the output row includes the window's extent, the same as it does
    under `sum`/`mean`, not the period that supplied the extremum -- the
    deliberate asymmetry with `aggregate`."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=30.0),
            _row(reporter="dcid:USA", year="2021", value=10.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="max",
        window_start="2020",
        window_end="2021",
        ascending=False,
    )
    entity = result.entity_ranks[0]
    assert entity.value == 30.0
    assert entity.time_period == "2020/2021"


_GBR_2020_ONLY = (("dcid:GBR", "2020"),)
_USA_2018_TO_2022_GBR_2020 = [
    *(("dcid:USA", str(year)) for year in range(2018, 2023)),
    *_GBR_2020_ONLY,
]


@pytest.mark.parametrize(
    ("observations", "window", "limit", "label"),
    [
        pytest.param(
            _USA_2018_TO_2022_GBR_2020,
            ("2018", "2022"),
            None,
            "2018/2022",
            id="points-collapse-to-their-extent",
        ),
        pytest.param(
            _USA_2018_TO_2022_GBR_2020,
            ("2018", "2024"),
            None,
            "2018/2022",
            id="window-past-the-data-stops-at-the-data",
        ),
        pytest.param(_USA_2018_TO_2022_GBR_2020, None, None, "2018/2022", id="no-window"),
        pytest.param(
            _USA_2018_TO_2022_GBR_2020,
            ("2020", "2020"),
            None,
            "2020",
            id="one-period-window-gives-the-point",
        ),
        pytest.param(
            [("dcid:USA", "2018/2022"), ("dcid:GBR", "2018/2022")],
            ("2018", "2022"),
            None,
            "2018/2022",
            id="span-input-passes-through",
        ),
        pytest.param(
            [("dcid:USA", "2018/2022"), ("dcid:GBR", "2018/2022")],
            ("2015", "2024"),
            None,
            "2018/2022",
            id="span-input-inside-a-wider-window-passes-through",
        ),
        pytest.param(
            # USA's four rows outrank GBR's one, so the limit keeps USA, whose
            # rows span 2019/2022. The label is the population's extent.
            [("dcid:GBR", "2018"), *(("dcid:USA", str(year)) for year in range(2019, 2023))],
            ("2018", "2022"),
            1,
            "2018/2022",
            id="limited-labels-like-unlimited",
        ),
    ],
)
def test_collapsing_labels_every_row_with_the_windows_observed_extent(
    observations: list[tuple[str, str]],
    window: tuple[str, str] | None,
    limit: int | None,
    label: str,
) -> None:
    """GBR's one 2020 row includes the same label as USA's five years: the
    label is the window's observed extent across every ranked entity,
    shared by every kept row, including when a limit keeps fewer."""
    frame = _frame(
        [_row(reporter=reporter, year=year, value=1.0) for reporter, year in observations]
    )
    window_start, window_end = window or (None, None)
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="sum",
        window_start=window_start,
        window_end=window_end,
        ascending=False,
        limit=limit,
    )
    time_periods = result.frame.columns.index("time_period")
    assert [row[time_periods] for row in result.frame.rows] == [label] * len(result.kept_ranks)
    expected_kept = 1 if limit else len({reporter for reporter, _ in observations})
    assert len(result.kept_ranks) == expected_kept


def test_run_rank_under_max_agrees_with_run_aggregate() -> None:
    frame = plain_single_unit_frame()
    rank_result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="max",
        window_start=None,
        window_end=None,
        ascending=False,
    )
    aggregate_result = run_aggregate(frame, group_by=("reporter",), aggregation="max")
    rank_values = {dict(er.entity_key)["reporter"]: er.value for er in rank_result.entity_ranks}
    aggregate_values = {
        dict(summary.group_key)["reporter"]: summary.value
        for summary in aggregate_result.group_summaries
    }
    assert rank_values == aggregate_values


# Coverage ------------------------------------------------------------------------


def test_unequal_coverage_across_entities_warns_in_the_digest_facing_warnings() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=1.0),
            _row(reporter="dcid:USA", year="2021", value=2.0),
            _row(reporter="dcid:GBR", year="2020", value=3.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="sum",
        window_start="2020",
        window_end="2021",
        ascending=False,
    )
    assert any("unequal coverage" in warning for warning in result.warnings)


# Determinism -------------------------------------------------------------------


def _row_mapping_with_reversed_key_order(
    frame: Frame, row: tuple[object, ...]
) -> dict[str, object]:
    """`row`'s cells, keyed by `frame.columns` but inserted in the
    opposite order (`status` dropped -- reserved, never caller-supplied).
    `Frame.build` sorts the *list* of rows it's given, which absorbs any
    perturbation to row order. It says nothing about a perturbation to one
    row *mapping's* key insertion order, which this builds instead."""
    pairs = [(key, value) for key, value in zip(frame.columns, row, strict=True) if key != "status"]
    return dict(reversed(pairs))


def _entity_key(entity) -> tuple[object, ...]:
    """`EntityRank` equality with `entity_key` order-insensitive --
    `entity_key`'s tuple order mirrors whatever order `rank_by` was
    called with (`run_rank`'s `entity_key_map = dict(zip(rank_by, key,
    ...))`), so two calls differing only in `rank_by`'s column order
    produce different `entity_key` tuples describing the
    identical entity. `rank` (this entity's assigned position) is kept
    outside the frozenset since it stays an ordinary int either way."""
    return (
        frozenset(entity.entity_key),
        entity.value,
        entity.rank,
        entity.row_count,
        entity.coverage_fraction,
        entity.time_period,
    )


def test_row_key_order_and_rank_by_order_perturbation_produce_an_equivalent_result() -> None:
    """The two perturbations that reach this engine (row order
    itself is absorbed by `Frame.build`'s sort, so shuffling it proves
    nothing): each row mapping's key insertion order, and `rank_by`'s
    column order. `rank_by` needs two role columns -- `time_period` is
    disallowed as an entity column (`engine.common._DISALLOWED_ENTITY_
    COLUMNS`), so unlike `aggregate`'s `group_by` this can't reuse
    `plain_single_unit_frame`'s single role and borrow `time_period` as the
    second dimension. A fresh two-role frame is built here instead.
    `run_rank` never canonicalises `rank_by` itself (`calls.call_verb`
    does, before this function ever runs), so `entity_key`'s tuple
    order does move with the perturbation. `_entity_key` is what makes the
    comparison honest about that instead of hiding it."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", recipient="dcid:KEN", year=year, value=value)
            for year, value in (("2021", 10.0), ("2022", 20.0), ("2023", 30.0))
        ]
        + [
            _row(reporter="dcid:GBR", recipient="dcid:TZA", year=year, value=value)
            for year, value in (("2021", 5.0), ("2022", 8.0), ("2023", 9.0))
        ],
        role_keys=["reporter", "recipient"],
    )
    original = run_rank(
        frame,
        rank_by=("reporter", "recipient"),
        aggregation="sum",
        window_start="2021",
        window_end="2023",
        ascending=False,
    )

    reordered_rows = [_row_mapping_with_reversed_key_order(frame, row) for row in frame.rows]
    reordered_frame = Frame.build(role_keys=["reporter", "recipient"], rows=reordered_rows)
    perturbed = run_rank(
        reordered_frame,
        rank_by=("recipient", "reporter"),
        aggregation="sum",
        window_start="2021",
        window_end="2023",
        ascending=False,
    )

    assert perturbed.frame == original.frame
    assert {_entity_key(e) for e in perturbed.entity_ranks} == {
        _entity_key(e) for e in original.entity_ranks
    }


# Refusals ------------------------------------------------------------------------


def test_unsupported_aggregation_refuses() -> None:
    frame = plain_single_unit_frame()
    with pytest.raises(UnsupportedAggregationError):
        run_rank(
            frame,
            rank_by=("reporter",),
            aggregation="median",
            window_start=None,
            window_end=None,
            ascending=False,
        )


def test_unknown_rank_by_column_refuses() -> None:
    frame = plain_single_unit_frame()
    with pytest.raises(UnknownEntityColumnError):
        run_rank(
            frame,
            rank_by=("donor",),
            aggregation=None,
            window_start=None,
            window_end=None,
            ascending=False,
        )


def test_ambiguous_entity_without_aggregation_refuses() -> None:
    frame = plain_single_unit_frame()  # 5 reporters x 3 years, each reporter has 3 rows
    with pytest.raises(RankAmbiguousEntityError):
        run_rank(
            frame,
            rank_by=("reporter",),
            aggregation=None,
            window_start=None,
            window_end=None,
            ascending=False,
        )


def test_no_rows_in_window_refuses() -> None:
    frame = plain_single_unit_frame()
    with pytest.raises(RankNoRowsInWindowError):
        run_rank(
            frame,
            rank_by=("reporter",),
            aggregation="sum",
            window_start="2099",
            window_end="2100",
            ascending=False,
        )


def test_multiple_stat_vars_refuse_stat_var_unresolved() -> None:
    frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            {"stat_var": "dcid:A", "reporter": "dcid:USA", "time_period": "2020", "value": 1.0},
            {"stat_var": "dcid:B", "reporter": "dcid:GBR", "time_period": "2020", "value": 2.0},
        ],
    )
    with pytest.raises(StatVarUnresolvedError):
        run_rank(
            frame,
            rank_by=("reporter",),
            aggregation=None,
            window_start=None,
            window_end=None,
            ascending=False,
        )


def test_heterogeneous_unit_frame_refuses() -> None:
    frame = multi_unit_frame()
    with pytest.raises(UnitHeterogeneousError):
        run_rank(
            frame,
            rank_by=("reporter",),
            aggregation="sum",
            window_start=None,
            window_end=None,
            ascending=False,
        )


def test_aggregated_ranking_excludes_unitless_rows_like_aggregate_does() -> None:
    """The same `sums.summed_total` reduction `aggregate` already applies this
    policy to: ETH's unitless row must not be silently ranked inside a
    result the output frame labels `dcid:USDollar`."""
    frame = unit_and_unitless_row_frame()
    result = run_rank(
        frame,
        rank_by=("recipient",),
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
    )
    assert len(result.entity_ranks) == 1
    assert dict(result.entity_ranks[0].entity_key) == {"recipient": "dcid:KEN"}
    assert result.entity_ranks[0].value == 100.0
    assert result.resolved_unit == "dcid:USDollar"
    assert any(record.reason == "unit_unbound" for record in result.exclusions.records)


def test_coverage_counts_a_wholly_unitless_entity_as_missing_not_absent() -> None:
    """The same coverage invariant `aggregate.py`'s `expected_cell_count`
    enforces: USA declares USD across both window years, GBR leaves `unit`
    unbound fully across both -- GBR is excluded from the ranking, but
    it must still count as two expected-but-missing cells, not vanish from
    the coverage denominator right along with the rows that populated it
    (which would otherwise read as 100% coverage of a grid that quietly
    shrank to fit)."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=10.0, unit="dcid:USDollar"),
            _row(reporter="dcid:USA", year="2021", value=20.0, unit="dcid:USDollar"),
            _row(reporter="dcid:GBR", year="2020", value=5.0),
            _row(reporter="dcid:GBR", year="2021", value=6.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="sum",
        window_start="2020",
        window_end="2021",
        ascending=False,
    )
    assert len(result.entity_ranks) == 1
    assert dict(result.entity_ranks[0].entity_key) == {"reporter": "dcid:USA"}
    assert result.expected_cell_count == 4
    assert result.present_cell_count == 2
    assert result.overall_coverage_fraction == pytest.approx(0.5)


def test_per_entity_coverage_fraction_uses_the_same_denominator_as_the_overall_figure() -> None:
    """The same shrunken-grid risk as the previous test, but for
    `EntityRank.coverage_fraction` specifically: USA has a row in both of
    the window's two years, GBR's rows are both excluded (wholly
    unitless), and GBR's exclusion must not silently narrow the grid USA's
    coverage is measured against. USA's two present periods over
    the *pre-exclusion* two-period grid is 1.0 either way here, so this
    fixture adds a third window year with no rows for anyone at all --
    present only in the frame's pinned_unit-free declared-unit
    universe -- so that a denominator still built from `periods_in_window`
    (post-exclusion) would read a different, wrong fraction than one built
    from the full pre-exclusion grid."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=10.0, unit="dcid:USDollar"),
            _row(reporter="dcid:USA", year="2021", value=20.0, unit="dcid:USDollar"),
            _row(reporter="dcid:GBR", year="2020", value=5.0),
            _row(reporter="dcid:GBR", year="2021", value=6.0),
            _row(reporter="dcid:GBR", year="2022", value=7.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="sum",
        window_start="2020",
        window_end="2022",
        ascending=False,
    )
    assert len(result.entity_ranks) == 1
    assert result.entity_ranks[0].coverage_fraction == pytest.approx(2 / 3)


def test_non_finite_aggregated_result_refuses() -> None:
    near_max = 1.0e308
    frame = _frame(
        [
            _row(year="2020", value=near_max),
            _row(year="2021", value=near_max),
        ]
    )
    with pytest.raises(NonFiniteAggregateResultError):
        run_rank(
            frame,
            rank_by=("reporter",),
            aggregation="sum",
            window_start=None,
            window_end=None,
            ascending=False,
        )


def _stored_frame(rows: list[dict[str, object]], *, value: float, at: int) -> Frame:
    """`rows` as a stored frame (`Frame.from_table`) whose row `at` has `value`, which no
    built frame may have. `Frame.build` sorts rows by reporter and then period, and `at`
    indexes that sorted order."""
    built = _frame(rows)
    position = built.table.schema.get_field_index("value")
    values = built.table.column("value").to_pylist()
    values[at] = value
    table = built.table.set_column(position, "value", pa.array(values, pa.float64()))
    return Frame.from_table(columns=built.columns, table=table)


@pytest.mark.parametrize("value", [math.inf, math.nan])
@pytest.mark.parametrize("at", [1, 2], ids=["usa_2020", "usa_2021"])
@pytest.mark.parametrize("aggregation", ["sum", "mean", "max", "min"])
@pytest.mark.parametrize("per_period", [True, False])
def test_a_reduced_cell_holding_a_value_that_is_not_finite_refuses(
    value: float, at: int, aggregation: str, *, per_period: bool
) -> None:
    """The bad value is in a dcid:USA row, the first (2020) or the last (2021), after a
    finite 2020 value. A cell reduced by `aggregation` that has `inf` or NaN refuses: per
    period a one-row cell, over the window a two-row one."""
    if aggregation == "min" and value == math.inf:
        value = -math.inf  # `min` over a finite member and `inf` is that finite member
    frame = _stored_frame(
        [_row(year="2020"), _row(year="2021"), _row(reporter="dcid:GBR")], value=value, at=at
    )

    with pytest.raises(NonFiniteAggregateResultError):
        run_rank(
            frame,
            rank_by=("reporter",),
            aggregation=aggregation,
            per_period=per_period,
            window_start=None,
            window_end=None,
            ascending=False,
        )


# Monthly-grain rows inside an annual window ------------------------------------


def test_monthly_grain_rows_inside_an_annual_window_are_counted_not_dropped() -> None:
    """A monthly row counts in the calendar year it falls in, so an annual
    2020-2021 window keeps `2020-03` and `2021-06` and drops `2022-01`. A
    comparison on exact 4-digit strings would drop every monthly row.

    The coverage grid moves with the same comparison: three distinct months
    fall inside the window across two entities, so `expected_cell_count` is
    `2 entities * 3 periods = 6`, and the row label is the months' extent.
    """
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020-03", value=10.0),
            _row(reporter="dcid:USA", year="2021-06", value=20.0),
            _row(reporter="dcid:USA", year="2022-01", value=100.0),
            _row(reporter="dcid:GBR", year="2020-01", value=5.0),
            _row(reporter="dcid:GBR", year="2021-06", value=7.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="sum",
        window_start="2020",
        window_end="2021",
        ascending=False,
    )
    by_reporter = {dict(er.entity_key)["reporter"]: er for er in result.entity_ranks}
    assert len(result.entity_ranks) == 2
    assert by_reporter["dcid:USA"].value == pytest.approx(30.0)
    assert by_reporter["dcid:USA"].row_count == 2
    assert result.expected_cell_count == 6
    assert result.present_cell_count == 4
    assert {er.time_period for er in result.entity_ranks} == {"2020-01/2021-06"}
    assert result.overall_coverage_fraction == pytest.approx(4 / 6)


@pytest.mark.parametrize(
    ("time_period", "start_year", "end_year", "inside"),
    [
        ("2020", 2020, 2021, True),
        ("2019", 2020, 2021, False),
        ("2020-03", 2020, 2020, True),
        ("2021-12-31", 2020, 2020, False),
        ("2018/2022", 2018, 2022, True),
        ("2018/2022", 2015, 2024, True),
        ("2018/2022", 2022, 2022, False),
        ("2018/2022", 2020, 2024, False),
        ("2018/2022", 2015, 2021, False),
        ("2018-01/2022-12", 2018, 2022, True),
        ("2018-01/2022-12", 2020, 2022, False),
    ],
)
def test_a_period_is_in_a_year_window_when_every_year_it_covers_is(
    time_period: str, start_year: int, end_year: int, inside: bool
) -> None:
    """A span is inside only a window with both its start and end years,
    so a growth result labelled `2018/2022` survives a 2018-2022 rank
    window and a window that cuts it drops it."""
    assert (
        rank_module.year_in_window(time_period, start_year=start_year, end_year=end_year) is inside
    )


# Per-period mode -----------------------------------------------------------------


def test_per_period_emits_one_row_per_entity_per_period() -> None:
    """Three entities across three periods, every cell present: 9 rows, one
    per (entity, period)."""
    frame = _frame(
        [
            _row(reporter=reporter, year=year, value=value)
            for reporter, values in (
                ("dcid:AAA", (10.0, 20.0, 30.0)),
                ("dcid:BBB", (5.0, 25.0, 15.0)),
                ("dcid:CCC", (1.0, 2.0, 3.0)),
            )
            for year, value in zip(("2020", "2021", "2022"), values, strict=True)
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        per_period=True,
    )
    assert result.per_period is True
    assert len(result.entity_ranks) == 9
    assert {er.time_period for er in result.entity_ranks} == {"2020", "2021", "2022"}


def test_per_period_frame_carries_the_position_as_its_value() -> None:
    """The output *frame*'s `value` column has the rank position, with
    `unit=None` -- `EntityRank.value` itself stays the measured value (read
    off `result.entity_ranks`), only the frame's column changes
    meaning."""
    frame = _frame(
        [
            _row(reporter="dcid:AAA", year="2020", value=100.0, unit="dcid:USDollar"),
            _row(reporter="dcid:BBB", year="2020", value=50.0, unit="dcid:USDollar"),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        per_period=True,
    )
    by_reporter = {dict(er.entity_key)["reporter"]: er for er in result.entity_ranks}
    assert by_reporter["dcid:AAA"].value == 100.0  # EntityRank.value: the measured value
    assert by_reporter["dcid:AAA"].rank == 1

    frame_rows = {
        dict(zip(result.frame.columns, row, strict=True))["reporter"]: dict(
            zip(result.frame.columns, row, strict=True)
        )
        for row in result.frame.rows
    }
    assert frame_rows["dcid:AAA"]["value"] == 1.0  # the frame: the rank position
    assert frame_rows["dcid:AAA"]["unit"] is None
    assert frame_rows["dcid:BBB"]["value"] == 2.0
    assert frame_rows["dcid:BBB"]["unit"] is None


def test_per_period_ties_are_independent_per_period() -> None:
    """Two periods with different tie structures: 2020 ties AAA/BBB at the
    top. 2021 has no tie at all. Neither period's tie contaminates the
    other's rank numbers."""
    frame = _frame(
        [
            _row(reporter="dcid:AAA", year="2020", value=100.0),
            _row(reporter="dcid:BBB", year="2020", value=100.0),
            _row(reporter="dcid:CCC", year="2020", value=50.0),
            _row(reporter="dcid:AAA", year="2021", value=10.0),
            _row(reporter="dcid:BBB", year="2021", value=20.0),
            _row(reporter="dcid:CCC", year="2021", value=30.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        per_period=True,
    )
    ranks_2020 = {
        dict(er.entity_key)["reporter"]: er.rank
        for er in result.entity_ranks
        if er.time_period == "2020"
    }
    ranks_2021 = {
        dict(er.entity_key)["reporter"]: er.rank
        for er in result.entity_ranks
        if er.time_period == "2021"
    }
    assert ranks_2020 == {"dcid:AAA": 1, "dcid:BBB": 1, "dcid:CCC": 3}
    assert ranks_2021 == {"dcid:AAA": 3, "dcid:BBB": 2, "dcid:CCC": 1}


def test_per_period_entity_absent_in_one_period_is_ranked_in_the_others_only() -> None:
    """USA has rows in both periods. GBR only in 2021 -- GBR is ranked
    alongside USA in 2021 and has no row at all in 2020, not a
    refusal and not a zero."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=10.0),
            _row(reporter="dcid:USA", year="2021", value=20.0),
            _row(reporter="dcid:GBR", year="2021", value=30.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        per_period=True,
    )
    reporters_2020 = {
        dict(er.entity_key)["reporter"] for er in result.entity_ranks if er.time_period == "2020"
    }
    reporters_2021 = {
        dict(er.entity_key)["reporter"] for er in result.entity_ranks if er.time_period == "2021"
    }
    assert reporters_2020 == {"dcid:USA"}
    assert reporters_2021 == {"dcid:USA", "dcid:GBR"}


def test_per_period_no_aggregation_and_two_rows_in_one_cell_raises_ambiguous() -> None:
    """`aggregation=None` and more than one row for the identical (entity,
    period) cell -- the identical `RankAmbiguousEntityError` the collapsing
    path raises, now checked per cell."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", recipient="dcid:KEN", year="2020", value=10.0),
            _row(reporter="dcid:USA", recipient="dcid:TZA", year="2020", value=20.0),
        ],
        role_keys=["reporter", "recipient"],
    )
    with pytest.raises(RankAmbiguousEntityError):
        run_rank(
            frame,
            rank_by=("reporter",),
            aggregation=None,
            window_start=None,
            window_end=None,
            ascending=False,
            per_period=True,
        )


def test_per_period_aggregation_reduces_the_cell_and_periods_stay_apart() -> None:
    """A frame with a second role (creditor x debtor, ranked by creditor)
    includes more than one row per (entity, period) cell -- `aggregation`
    reduces each cell, and the periods themselves stay separate rankings."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", recipient="dcid:KEN", year="2020", value=10.0),
            _row(reporter="dcid:USA", recipient="dcid:TZA", year="2020", value=20.0),
            _row(reporter="dcid:USA", recipient="dcid:KEN", year="2021", value=5.0),
            _row(reporter="dcid:USA", recipient="dcid:TZA", year="2021", value=5.0),
            _row(reporter="dcid:GBR", recipient="dcid:KEN", year="2020", value=100.0),
            _row(reporter="dcid:GBR", recipient="dcid:KEN", year="2021", value=1.0),
        ],
        role_keys=["reporter", "recipient"],
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
        per_period=True,
    )
    by_period = {
        (dict(er.entity_key)["reporter"], er.time_period): er.value for er in result.entity_ranks
    }
    assert by_period[("dcid:USA", "2020")] == 30.0
    assert by_period[("dcid:USA", "2021")] == 10.0
    assert by_period[("dcid:GBR", "2020")] == 100.0
    assert by_period[("dcid:GBR", "2021")] == 1.0


@pytest.mark.parametrize(
    ("years", "labels"),
    [
        (("2020", "2021"), {"2020", "2021"}),
        (("2018/2022",), {"2018/2022"}),
    ],
)
def test_per_period_labels_each_row_with_the_period_it_was_ranked_in(
    years: tuple[str, ...], labels: set[str]
) -> None:
    """Every row's `time_period` is the one period its rows came from.
    over a span frame that is the span itself."""
    frame = _frame(
        [
            _row(reporter=reporter, year=year, value=value)
            for year in years
            for reporter, value in (("dcid:USA", 10.0), ("dcid:GBR", 20.0))
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        per_period=True,
    )
    time_periods = result.frame.columns.index("time_period")
    assert {row[time_periods] for row in result.frame.rows} == labels
    assert len(result.frame.rows) == 2 * len(years)


def test_per_period_overall_coverage_fraction_still_measures_the_entities_by_periods_grid() -> None:
    """The coverage grid is unaffected by `per_period` -- built from the
    same pre-exclusion entities x periods count either mode uses."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=10.0, unit="dcid:USDollar"),
            _row(reporter="dcid:USA", year="2021", value=20.0, unit="dcid:USDollar"),
            _row(reporter="dcid:GBR", year="2020", value=5.0, unit="dcid:USDollar"),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        per_period=True,
    )
    assert result.expected_cell_count == 4
    assert result.present_cell_count == 3
    assert result.overall_coverage_fraction == pytest.approx(0.75)


# Limit ---------------------------------------------------------------------------


def _six_reporter_frame() -> Frame:
    """Six reporters in one period. CCC and DDD share third place."""
    return _frame(
        [
            _row(reporter=reporter, year="2020", value=value, unit="dcid:USDollar")
            for reporter, value in (
                ("dcid:AAA", 60.0),
                ("dcid:BBB", 50.0),
                ("dcid:CCC", 40.0),
                ("dcid:DDD", 40.0),
                ("dcid:EEE", 20.0),
                ("dcid:FFF", 10.0),
            )
        ]
    )


def _frame_reporters(result: RankResult) -> list[str]:
    column = result.frame.columns.index("reporter")
    return sorted(row[column] for row in result.frame.rows)


def _rank_six(*, limit: int | None = None, ascending: bool = False) -> RankResult:
    return run_rank(
        _six_reporter_frame(),
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=ascending,
        limit=limit,
    )


def test_limit_keeps_every_entity_ranked_within_it() -> None:
    result = _rank_six(limit=2)

    assert _frame_reporters(result) == ["dcid:AAA", "dcid:BBB"]
    assert [dict(er.entity_key)["reporter"] for er in result.kept_ranks] == [
        "dcid:AAA",
        "dcid:BBB",
    ]
    assert result.limit == 2


def test_limit_keeps_every_entity_sharing_the_boundary_value() -> None:
    """CCC and DDD share rank 3, so a limit of 3 keeps four entities: the
    tie-break decides their listing order, never their membership."""
    result = _rank_six(limit=3)

    assert _frame_reporters(result) == ["dcid:AAA", "dcid:BBB", "dcid:CCC", "dcid:DDD"]


def test_limit_inside_a_shared_rank_keeps_only_the_better_ranks() -> None:
    """No entity has rank 4 when two share rank 3, so a limit of 4 keeps
    the same four entities as a limit of 3."""
    assert _frame_reporters(_rank_six(limit=4)) == _frame_reporters(_rank_six(limit=3))


def test_ascending_with_a_limit_keeps_the_lowest() -> None:
    result = _rank_six(limit=2, ascending=True)

    assert _frame_reporters(result) == ["dcid:EEE", "dcid:FFF"]


def test_limit_larger_than_the_population_keeps_everyone_and_records_nothing() -> None:
    limited = _rank_six(limit=50)
    unlimited = _rank_six()

    assert limited.frame == unlimited.frame
    assert not any(record.reason == "beyond_limit" for record in limited.exclusions.records)


def test_no_limit_records_no_beyond_limit_exclusion() -> None:
    result = _rank_six()

    assert result.limit is None
    assert result.kept_ranks == result.entity_ranks
    assert not any(record.reason == "beyond_limit" for record in result.exclusions.records)


def test_limit_leaves_coverage_and_the_full_ranking_unchanged() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:AAA", year="2020", value=30.0),
            _row(reporter="dcid:AAA", year="2021", value=30.0),
            _row(reporter="dcid:BBB", year="2020", value=20.0),
            _row(reporter="dcid:CCC", year="2021", value=10.0),
        ]
    )

    def ranked(limit: int | None) -> RankResult:
        return run_rank(
            frame,
            rank_by=("reporter",),
            aggregation="sum",
            window_start=None,
            window_end=None,
            ascending=False,
            limit=limit,
        )

    limited, unlimited = ranked(1), ranked(None)

    assert limited.expected_cell_count == unlimited.expected_cell_count == 6
    assert limited.present_cell_count == unlimited.present_cell_count == 4
    assert limited.overall_coverage_fraction == unlimited.overall_coverage_fraction
    assert limited.entity_ranks == unlimited.entity_ranks
    assert limited.warnings == unlimited.warnings


def test_limit_records_the_dropped_entities_input_rows_as_beyond_limit() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:AAA", year="2020", value=30.0),
            _row(reporter="dcid:AAA", year="2021", value=30.0),
            _row(reporter="dcid:BBB", year="2020", value=20.0),
            _row(reporter="dcid:BBB", year="2021", value=5.0),
            _row(reporter="dcid:CCC", year="2021", value=10.0),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
        limit=1,
    )

    (record,) = [record for record in result.exclusions.records if record.reason == "beyond_limit"]
    assert record.row_count == 3
    assert record.entities == {"reporter": ("dcid:BBB", "dcid:CCC")}
    assert len(result.entity_ranks) == 3


def test_per_period_limit_cuts_each_period_on_its_own() -> None:
    """AAA leads 2020 and trails 2021: a limit of 1 keeps AAA in 2020 only
    and CCC in 2021 only, at their measured values and in their unit. The
    exclusion counts every other cell's row and names only BBB, the one
    entity the frame has in no period."""
    frame = _frame(
        [
            _row(reporter="dcid:AAA", year="2020", value=100.0, unit="dcid:USDollar"),
            _row(reporter="dcid:BBB", year="2020", value=50.0, unit="dcid:USDollar"),
            _row(reporter="dcid:CCC", year="2020", value=10.0, unit="dcid:USDollar"),
            _row(reporter="dcid:AAA", year="2021", value=10.0, unit="dcid:USDollar"),
            _row(reporter="dcid:BBB", year="2021", value=20.0, unit="dcid:USDollar"),
            _row(reporter="dcid:CCC", year="2021", value=30.0, unit="dcid:USDollar"),
        ]
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        per_period=True,
        limit=1,
    )

    columns = result.frame.columns
    kept_cells = sorted(
        (
            row[columns.index("reporter")],
            row[columns.index("time_period")],
            row[columns.index("value")],
        )
        for row in result.frame.rows
    )
    assert kept_cells == [("dcid:AAA", "2020", 100.0), ("dcid:CCC", "2021", 30.0)]
    assert {row[columns.index("unit")] for row in result.frame.rows} == {"dcid:USDollar"}
    assert result.ordinal is False
    (record,) = [record for record in result.exclusions.records if record.reason == "beyond_limit"]
    assert record.row_count == 4
    assert record.entities == {"reporter": ("dcid:BBB",)}
    assert len(result.entity_ranks) == 6


def test_beyond_limit_names_only_the_rank_by_columns() -> None:
    """The output frame declares `reporter` alone, so the record identifies the
    reporters cut and leaves the sectors their rows were summed over out."""
    frame = _frame(
        [
            _row(reporter="dcid:AAA", value=30.0, sector="dcid:Health"),
            _row(reporter="dcid:AAA", value=30.0, sector="dcid:Water"),
            _row(reporter="dcid:BBB", value=20.0, sector="dcid:Health"),
            _row(reporter="dcid:CCC", value=10.0, sector="dcid:Water"),
        ],
        role_keys=["reporter", "sector"],
    )
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
        limit=1,
    )

    (record,) = [record for record in result.exclusions.records if record.reason == "beyond_limit"]
    assert record.row_count == 2
    assert record.entities == {"reporter": ("dcid:BBB", "dcid:CCC")}


def test_beyond_limit_names_the_twenty_smallest_entities_cut() -> None:
    frame = _frame([_row(reporter=f"dcid:R{i:02d}", value=float(i)) for i in range(25)])
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        limit=1,
    )

    (record,) = [record for record in result.exclusions.records if record.reason == "beyond_limit"]
    assert record.row_count == 24
    assert record.entities == {"reporter": tuple(f"dcid:R{i:02d}" for i in range(20))}
    assert record.entities_truncated is True


# Arrow's threads can free a buffer after the call that made it returns, and freeing one whose
# pool is gone crashes the process. The module keeps the pool.
_MEASURED = pa.proxy_memory_pool(pa.default_memory_pool())


def test_beyond_limit_accounting_copies_no_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """A top-1 rank over 20,000 entities counts the 19,999 it cuts with no
    Arrow allocation and a Python heap peak far below one machine word per
    row, so no copy or index list of the cut rows is ever built."""
    entities = 20_000
    frame = build_frame_from_arrow(
        pa.table(
            {
                "stat_var": pa.repeat(pa.scalar("dcid:X"), entities),
                "reporter": pa.array([f"dcid:E{i:05d}" for i in range(entities)]),
                "time_period": pa.repeat(pa.scalar("2020"), entities),
                "value": pa.array([float(i) for i in range(entities)]),
            }
        ),
        role_keys=["reporter"],
    )
    account = rank_module.beyond_limit_exclusion
    peaks: dict[str, int] = {}

    def measured(*args: object, **kwargs: object) -> Exclusions:
        default = pa.default_memory_pool()
        pa.set_memory_pool(_MEASURED)
        tracemalloc.start()
        try:
            return account(*args, **kwargs)
        finally:
            peaks["python"] = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            pa.set_memory_pool(default)

    monkeypatch.setattr(rank_module, "beyond_limit_exclusion", measured)
    result = run_rank(
        frame,
        rank_by=("reporter",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        limit=1,
    )

    (record,) = [record for record in result.exclusions.records if record.reason == "beyond_limit"]
    assert record.row_count == entities - 1
    assert _MEASURED.max_memory() == 0
    assert peaks["python"] < entities


# A composed unit ---------------------------------------------------------------


@pytest.mark.parametrize("aggregation", ["mean", "max", "min", None])
def test_a_rank_over_a_composed_unit_reduces_by_anything_but_a_sum(
    aggregation: str | None,
) -> None:
    """One row per reporter does not need any reduction, so `None` ranks it too; a
    `sum` refuses whether or not any entity has two rows to add."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", value=2.0, unit=_PER_HEAD_JSON),
            _row(reporter="dcid:GBR", value=6.0, unit=_PER_HEAD_JSON),
        ]
    )
    window = {"window_start": None, "window_end": None, "ascending": False}

    with pytest.raises(ComposedUnitSumError) as exc_info:
        run_rank(frame, rank_by=["reporter"], aggregation="sum", **window)

    assert exc_info.value.unit == _PER_HEAD
    result = run_rank(frame, rank_by=["reporter"], aggregation=aggregation, **window)
    assert _frame_reporters(result) == ["dcid:GBR", "dcid:USA"]
    assert result.resolved_unit == _PER_HEAD


# Partitions ----------------------------------------------------------------------


def _partitioned_frame() -> Frame:
    """Two recipients' reporters in 2020: R1's BBB and CCC tie at 40, R2 has
    no DDD, and AAA leads R1 and trails R2."""
    return _frame(
        [
            _row(recipient=recipient, reporter=reporter, value=value)
            for recipient, reporter, value in (
                ("dcid:R1", "dcid:AAA", 50.0),
                ("dcid:R1", "dcid:BBB", 40.0),
                ("dcid:R1", "dcid:CCC", 40.0),
                ("dcid:R1", "dcid:DDD", 10.0),
                ("dcid:R2", "dcid:AAA", 5.0),
                ("dcid:R2", "dcid:BBB", 30.0),
                ("dcid:R2", "dcid:CCC", 20.0),
            )
        ],
        role_keys=["recipient", "reporter"],
    )


def _cells(result: RankResult, *columns: str) -> list[tuple[object, ...]]:
    positions = [result.frame.columns.index(column) for column in columns]
    return sorted(tuple(row[position] for position in positions) for row in result.frame.rows)


def test_a_partitioned_limit_keeps_the_top_of_each_partition_with_its_ties() -> None:
    """Each recipient ranks its reporters, so rank numbers restart per
    recipient, the tie at R1's second place keeps both, and the limit cuts
    AAA from R2 while R1 keeps it. The record identifies both recipients, each of
    which lost a reporter, and DDD alone, the reporter no recipient keeps."""
    result = run_rank(
        _partitioned_frame(),
        rank_by=("reporter",),
        partition_by=("recipient",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        limit=2,
    )

    assert [(dict(er.entity_key), er.rank) for er in result.entity_ranks] == [
        ({"recipient": "dcid:R1", "reporter": "dcid:AAA"}, 1),
        ({"recipient": "dcid:R1", "reporter": "dcid:BBB"}, 2),
        ({"recipient": "dcid:R1", "reporter": "dcid:CCC"}, 2),
        ({"recipient": "dcid:R1", "reporter": "dcid:DDD"}, 4),
        ({"recipient": "dcid:R2", "reporter": "dcid:BBB"}, 1),
        ({"recipient": "dcid:R2", "reporter": "dcid:CCC"}, 2),
        ({"recipient": "dcid:R2", "reporter": "dcid:AAA"}, 3),
    ]
    assert _cells(result, "recipient", "reporter", "value") == [
        ("dcid:R1", "dcid:AAA", 50.0),
        ("dcid:R1", "dcid:BBB", 40.0),
        ("dcid:R1", "dcid:CCC", 40.0),
        ("dcid:R2", "dcid:BBB", 30.0),
        ("dcid:R2", "dcid:CCC", 20.0),
    ]
    (record,) = [record for record in result.exclusions.records if record.reason == "beyond_limit"]
    assert record.row_count == 2
    assert record.entities == {"recipient": ("dcid:R1", "dcid:R2"), "reporter": ("dcid:DDD",)}


def test_a_partitioned_rank_counts_coverage_over_each_partitions_own_entities() -> None:
    """R2 has no DDD row, so its ranking expects three cells, not four."""
    result = run_rank(
        _partitioned_frame(),
        rank_by=("reporter",),
        partition_by=("recipient",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
    )

    assert result.expected_cell_count == result.present_cell_count == 7
    assert result.overall_coverage_fraction == 1.0


def test_a_partitioned_per_period_rank_cuts_each_partition_in_each_period() -> None:
    rows = [
        _row(recipient=recipient, reporter=reporter, year=year, value=value)
        for recipient, reporter, year, value in (
            ("dcid:R1", "dcid:AAA", "2020", 50.0),
            ("dcid:R1", "dcid:BBB", "2020", 40.0),
            ("dcid:R1", "dcid:AAA", "2021", 10.0),
            ("dcid:R1", "dcid:BBB", "2021", 20.0),
            ("dcid:R2", "dcid:AAA", "2020", 1.0),
            ("dcid:R2", "dcid:BBB", "2020", 2.0),
            ("dcid:R2", "dcid:AAA", "2021", 4.0),
            ("dcid:R2", "dcid:BBB", "2021", 3.0),
        )
    ]
    result = run_rank(
        _frame(rows, role_keys=["recipient", "reporter"]),
        rank_by=("reporter",),
        partition_by=("recipient",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        per_period=True,
        limit=1,
    )

    assert _cells(result, "recipient", "time_period", "reporter", "value") == [
        ("dcid:R1", "2020", "dcid:AAA", 50.0),
        ("dcid:R1", "2021", "dcid:BBB", 20.0),
        ("dcid:R2", "2020", "dcid:BBB", 2.0),
        ("dcid:R2", "2021", "dcid:AAA", 4.0),
    ]


def test_allow_sparse_breakdowns_relaxes_the_floor_and_keeps_the_held_periods() -> None:
    """Each purpose has one of two years. Without the breakdown its reporter has both,
    so the floor reads a whole grid, while each purpose still reports its one year."""
    frame = _frame(
        [
            _row(reporter="dcid:AAA", year=year, value=1.0, stat_var_crsPurpose=purpose)
            for year, purpose in (("2020", "P1"), ("2021", "P2"))
        ],
        role_keys=["reporter", "stat_var_crsPurpose"],
    )

    def ranked(allow_sparse_breakdowns: bool) -> RankResult:
        return run_rank(
            frame,
            rank_by=("reporter", "stat_var_crsPurpose"),
            aggregation="sum",
            window_start=None,
            window_end=None,
            ascending=False,
            allow_sparse_breakdowns=allow_sparse_breakdowns,
        )

    sparse, strict = ranked(True), ranked(False)

    assert sparse.floor_grid is not None and sparse.floor_grid.fraction == 1.0
    assert strict.floor_grid is None
    assert [er.period_count for er in sparse.entity_ranks] == [1, 1]
    assert sparse.entity_ranks == strict.entity_ranks
    assert sparse.overall_coverage_fraction == strict.overall_coverage_fraction == 0.5


_PARTY_ROLES = ["financingRecipient", "financingProvider", "financingProvider_party_kind"]
_DONORS = (
    ("country/AFG", "dcid:DAC", "total", 100.0),
    ("country/AFG", "dcid:EU", "total", 50.0),
    ("country/KEN", "country/DEU", "party", 30.0),
    ("country/KEN", "dcid:DAC", "total", 90.0),
)


def _donor_frame(recipients: set[str]) -> Frame:
    return _frame(
        [
            {
                "stat_var": "dcid:X",
                "financingRecipient": recipient,
                "financingProvider": provider,
                "financingProvider_party_kind": kind,
                "time_period": "2024",
                "value": value,
            }
            for recipient, provider, kind, value in _DONORS
            if recipient in recipients
        ],
        role_keys=_PARTY_ROLES,
    )


def _top_donor(frame: Frame) -> list[tuple[str, str]]:
    result = run_rank(
        frame,
        rank_by=("financingProvider",),
        partition_by=("financingRecipient",),
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
        limit=1,
    )
    return [
        (dict(er.entity_key)["financingRecipient"], dict(er.entity_key)["financingProvider"])
        for er in result.kept_ranks
    ]


def test_each_partition_keeps_its_party_totals_as_a_ranking_of_it_alone_does() -> None:
    """AFG's providers are all totals, so ranked alone they rank as totals, while KEN's
    individual provider leaves KEN's total out. Ranked together, each recipient keeps the
    winner it has alone."""
    both = _top_donor(_donor_frame({"country/AFG", "country/KEN"}))

    assert both == [
        *_top_donor(_donor_frame({"country/AFG"})),
        *_top_donor(_donor_frame({"country/KEN"})),
    ]
    assert both == [("country/AFG", "dcid:DAC"), ("country/KEN", "country/DEU")]


@pytest.mark.parametrize("per_period", [False, True], ids=["window", "per-period"])
def test_a_rank_with_one_partition_per_row_ranks_each_row_first(per_period: bool) -> None:
    """Each recipient has one reporter, so every entity ranks first in its partition,
    and the limit keeps every row, in partition order, whatever the values."""
    rows = [
        _row(reporter=f"dcid:P{at % 3}", recipient=f"dcid:R{at:02d}", value=float(at % 4))
        for at in range(12)
    ]
    result = run_rank(
        _frame(rows, role_keys=["reporter", "recipient"]),
        rank_by=("reporter",),
        partition_by=("recipient",),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
        limit=1,
        per_period=per_period,
    )

    assert [(dict(er.entity_key)["recipient"], er.rank) for er in result.entity_ranks] == [
        (f"dcid:R{at:02d}", 1) for at in range(12)
    ]
    assert result.frame.num_rows == 12
    assert not [record for record in result.exclusions.records if record.reason == "beyond_limit"]


def test_a_partitioned_rank_names_every_party_total_it_left_out() -> None:
    """Each of 25 recipients leaves out its provider total beside a provider. The merged record
    lists all 25 totals, as a ranking without partitions names every total it leaves out."""
    rows = [
        {
            "stat_var": "dcid:X",
            "financingRecipient": f"dcid:R{at:02d}",
            "financingProvider": provider,
            "financingProvider_party_kind": kind,
            "time_period": "2024",
            "value": 1.0,
        }
        for at in range(25)
        for provider, kind in (("country/DEU", "party"), (f"dcid:T{at:02d}", "total"))
    ]
    result = run_rank(
        _frame(rows, role_keys=_PARTY_ROLES),
        rank_by=("financingProvider",),
        partition_by=("financingRecipient",),
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
    )

    (record,) = [record for record in result.exclusions.records if record.reason == "party_total"]
    assert record.row_count == 25
    assert record.parties == tuple(f"dcid:T{at:02d}" for at in range(25))


@pytest.mark.parametrize("kinds", list(permutations(("party", "residual", "total"))))
def test_a_rank_of_both_parties_leaves_out_the_totals_and_residuals_of_each(
    kinds: tuple[str, ...],
) -> None:
    """A frame holds its rows in the order of their parties, so each order of the kinds puts the
    rows to leave out at other positions."""
    names = {kind: f"{at}_{kind}" for at, kind in enumerate(kinds)}
    rows = [
        {
            "stat_var": "dcid:X",
            "financingProvider": f"dcid:P{names[provider]}",
            "financingProvider_party_kind": provider,
            "financingRecipient": f"dcid:R{names[recipient]}",
            "financingRecipient_party_kind": recipient,
            "time_period": "2024",
            "value": 1.0,
        }
        for provider in kinds
        for recipient in kinds
    ]
    result = run_rank(
        _frame(rows, role_keys=[*_PARTY_ROLES, "financingRecipient_party_kind"]),
        rank_by=("financingProvider", "financingRecipient"),
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
    )

    assert [dict(ranked.entity_key) for ranked in result.entity_ranks] == [
        {
            "financingProvider": f"dcid:P{names['party']}",
            "financingRecipient": f"dcid:R{names['party']}",
        }
    ]
    assert {
        (record.reason, party) for record in result.exclusions.records for party in record.parties
    } == {
        ("party_total", f"dcid:P{names['total']}"),
        ("party_residual", f"dcid:P{names['residual']}"),
        ("party_total", f"dcid:R{names['total']}"),
        ("party_residual", f"dcid:R{names['residual']}"),
    }


def test_a_rank_summed_over_donors_leaves_out_the_residual_recipient() -> None:
    """The total donor is the first row, so every later row moves up when it is left out."""
    rows = [
        {
            "stat_var": "dcid:X",
            "financingProvider": provider,
            "financingProvider_party_kind": provider_kind,
            "financingRecipient": recipient,
            "financingRecipient_party_kind": recipient_kind,
            "time_period": "2024",
            "value": value,
        }
        for provider, provider_kind, recipient, recipient_kind, value in (
            ("dcid:A", "total", "dcid:C", "party", 10.0),
            ("dcid:B", "party", "dcid:C", "party", 10.0),
            ("dcid:B", "party", "dcid:D", "party", 20.0),
            ("dcid:B", "party", "dcid:E", "residual", 99.0),
            ("dcid:B", "party", "dcid:F", "total", 129.0),
        )
    ]
    result = run_rank(
        _frame(rows, role_keys=[*_PARTY_ROLES, "financingRecipient_party_kind"]),
        rank_by=("financingRecipient",),
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
    )

    assert [
        (dict(ranked.entity_key)["financingRecipient"], ranked.value)
        for ranked in result.entity_ranks
    ] == [("dcid:D", 20.0), ("dcid:C", 10.0)]


# Entities summable -----------------------------------------------------------------


def _provider_frame(*kinds: str) -> Frame:
    return _frame(
        [
            {
                "stat_var": "dcid:X",
                "financingProvider": f"dcid:P{at}",
                "financingProvider_party_kind": kind,
                "time_period": "2024",
                "value": float(at + 1),
            }
            for at, kind in enumerate(kinds)
        ],
        role_keys=["financingProvider", "financingProvider_party_kind"],
    )


def _place_frame(*types: str | None) -> Frame:
    """One place per cell of `types`, typed by it, with no type column when every cell is
    None."""
    typed = any(types)
    return _frame(
        [
            {
                "stat_var": "dcid:X",
                "observationAbout": f"geoId/{at}",
                **({"observationAbout_type": cell} if typed else {}),
                "time_period": "2024",
                "value": float(at + 1),
            }
            for at, cell in enumerate(types)
        ],
        role_keys=["observationAbout", *(["observationAbout_type"] if typed else [])],
    )


def _levels_by_provider(second_kind: str = "party") -> Frame:
    """Two providers, one giving to two countries and one, of `second_kind`, to two
    continents, so each partition ranks places at one level and the two partitions rank
    them at two."""
    return _frame(
        [
            {
                "stat_var": "dcid:X",
                "financingProvider": provider,
                "financingProvider_party_kind": kind,
                "observationAbout": place,
                "observationAbout_type": cell,
                "time_period": "2024",
                "value": 1.0,
            }
            for provider, kind, cell, places in (
                ("dcid:P0", "party", "Country", ("country/KEN", "country/TZA")),
                ("dcid:P1", second_kind, "Continent", ("africa", "europe")),
            )
            for place in places
        ],
        role_keys=[
            "financingProvider",
            "financingProvider_party_kind",
            "observationAbout",
            "observationAbout_type",
        ],
    )


def _one_provider_without_kinds() -> Frame:
    """One provider, with no `financingProvider_party_kind` column, giving to two countries."""
    return _frame(
        [
            {
                "stat_var": "dcid:X",
                "financingProvider": "dcid:P0",
                "observationAbout": place,
                "observationAbout_type": "Country",
                "time_period": "2024",
                "value": 1.0,
            }
            for place in ("country/KEN", "country/TZA")
        ],
        role_keys=["financingProvider", "observationAbout", "observationAbout_type"],
    )


_PARTY = ("financingProvider",)
_PLACE = ("observationAbout",)


@pytest.mark.parametrize(
    ("frame", "rank_by", "partition_by", "additive", "summable"),
    [
        (_provider_frame("party", "party", "residual"), _PARTY, (), True, True),
        (_provider_frame("party", "party"), _PARTY, (), False, False),
        (_provider_frame("party", "party"), _PARTY, (), None, None),
        (_provider_frame("total", "total", "total"), _PARTY, (), True, False),
        (_provider_frame("total"), _PARTY, (), True, True),
        (_one_provider_without_kinds(), _PLACE, _PARTY, True, True),
        (
            _frame([_row(reporter="dcid:A"), _row(reporter="dcid:B")]),
            ("reporter",),
            (),
            True,
            False,
        ),
        (_frame([_row(reporter="dcid:A")]), ("reporter",), (), True, True),
        (_place_frame("Country", "Country"), _PLACE, (), True, True),
        (_levels_by_provider(), _PLACE, _PARTY, True, True),
        (_levels_by_provider("total"), _PLACE, _PARTY, True, False),
        (_place_frame(None, None), _PLACE, (), True, False),
        (
            _donor_frame({"country/AFG", "country/KEN"}),
            _PARTY,
            ("financingRecipient",),
            True,
            False,
        ),
    ],
    ids=[
        "parties-and-a-residual",
        "measure-not-additive",
        "additivity-unknown",
        "party-totals",
        "one-party-total",
        "one-party-without-kinds",
        "untyped-column",
        "one-untyped-value",
        "places-at-one-level",
        "partitions-ranking-places-at-two-levels",
        "partitions-overlapping-each-other",
        "places-without-types",
        "a-partition-ranking-totals",
    ],
)
def test_a_rank_states_whether_its_values_add_up(
    frame: Frame,
    rank_by: tuple[str, ...],
    partition_by: tuple[str, ...],
    additive: bool | None,
    summable: bool | None,
) -> None:
    """The ranked values add up when the measure is additive and no two ranked entities
    overlap: the partitions keep apart, and within each one no party total is ranked beside
    another party, a column with one value keeps nothing apart, and places sit at one
    level. One partition may rank countries and another continents. An unknown measure
    leaves the fact unstated."""
    result = run_rank(
        frame,
        rank_by=rank_by,
        partition_by=partition_by,
        aggregation="sum",
        window_start=None,
        window_end=None,
        ascending=False,
        measure_additive=additive,
    )

    assert result.entities_summable is summable
    assert facts_json(result, top=True).get("entities_summable") is summable


def test_a_rank_judges_each_partition_on_one_gather_of_the_columns_it_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whether a partition's ranked values overlap reads each ranked column and its kind or
    type column alone. Each partition gathers those columns once, and every ranked column
    reads that one gather, so the frame's other columns are never gathered."""
    rows = [
        {
            "financingProvider": provider,
            "financingProvider_party_kind": "party",
            "observationAbout": place,
            "observationAbout_type": "Country",
            "financingRecipient": recipient,
            "financingRecipient_party_kind": "party",
            "time_period": "2024",
            "value": 1.0,
            "unit": "dcid:USDollar",
        }
        for provider in ("dcid:P0", "dcid:P1", "dcid:P2")
        for place, recipient in (("country/KEN", "dcid:R0"), ("country/TZA", "dcid:R1"))
    ]
    table = pa.Table.from_pylist(rows)
    seen: list[tuple[pa.Table, str]] = []
    values_apart = rank_module.values_apart

    def spy(gathered: pa.Table, column: str) -> bool:
        seen.append((gathered, column))
        return values_apart(gathered, column)

    monkeypatch.setattr(rank_module, "values_apart", spy)

    summable = rank_module.entities_summable(
        table,
        partition_by=["financingProvider"],
        rank_by=["observationAbout", "financingRecipient"],
        measure_additive=True,
    )

    assert summable is True
    ranked = [gather for gather, column in seen if column != "financingProvider"]
    assert [column for _, column in seen[1:]] == ["observationAbout", "financingRecipient"] * 3
    assert {tuple(gather.column_names) for gather in ranked} == {
        (
            "observationAbout",
            "observationAbout_type",
            "financingRecipient",
            "financingRecipient_party_kind",
        )
    }
    assert all(
        place is recipient for place, recipient in zip(ranked[0::2], ranked[1::2], strict=True)
    )
    assert len({id(gather) for gather in ranked}) == 3


# Pooled parties --------------------------------------------------------------------


def _pooled_row(provider: str, recipient: str, year: str, value: float, **extra: str) -> dict:
    return {
        "stat_var": "dcid:X",
        "financingProvider": provider,
        "financingProvider_party_kind": "party",
        "financingRecipient": recipient,
        "financingRecipient_party_kind": "party",
        "time_period": year,
        "value": value,
        "unit": "dcid:USDollar",
        **extra,
    }


_POOLED_ROLES = [
    "financingProvider",
    "financingProvider_party_kind",
    "financingRecipient",
    "financingRecipient_party_kind",
]


def _three_recipients() -> Frame:
    """Three providers to Afghanistan, Somalia and Haiti in 2022 and 2023."""
    return _frame(
        [
            _pooled_row(f"country/P{donor}", recipient, year, float(10 * donor + place + 1))
            for donor in range(3)
            for place, recipient in enumerate(("country/AFG", "country/SOM", "country/HTI"))
            for year in ("2022", "2023")
        ],
        role_keys=_POOLED_ROLES,
    )


def _afghanistan_only() -> Frame:
    """`_three_recipients` after a filter keeping Afghanistan's rows."""
    predicate = CategoryMatchPredicate(column="financingRecipient", values=("country/AFG",))
    return run_filter(_three_recipients(), predicates=(predicate,)).frame


def _sectors_over_providers() -> Frame:
    """80 providers' rows to one recipient across four sectors in 2023."""
    return _frame(
        [
            _pooled_row(f"country/P{provider:02d}", "country/KEN", "2023", 1.0, sector=sector)
            for provider in range(80)
            for sector in ("dcid:Health", "dcid:Education", "dcid:Water", "dcid:Energy")
        ],
        role_keys=[*_POOLED_ROLES, "sector"],
    )


def _one_recipient_each() -> Frame:
    """Three providers in 2022 and 2023, each to one of Afghanistan, Somalia and Haiti."""
    return _frame(
        [
            _pooled_row(f"country/P{donor}", recipient, year, float(donor + 1))
            for donor, recipient in enumerate(("country/AFG", "country/SOM", "country/HTI"))
            for year in ("2022", "2023")
        ],
        role_keys=_POOLED_ROLES,
    )


def _one_pooling_donor() -> Frame:
    """P0 gives 1 to each of three recipients in 2023. P1 and P2 give more, to one each."""
    return _frame(
        [
            *(
                _pooled_row("country/P0", recipient, "2023", 1.0)
                for recipient in ("country/AFG", "country/SOM", "country/HTI")
            ),
            _pooled_row("country/P1", "country/AFG", "2023", 100.0),
            _pooled_row("country/P2", "country/SOM", "2023", 90.0),
        ],
        role_keys=_POOLED_ROLES,
    )


def _total_beside_members() -> Frame:
    """Two recipients in 2023 by sector. In Health one whole provider total gives to each, in
    Education two providers do."""
    return _frame(
        [
            *(
                _pooled_row(
                    "dcid:DAC",
                    recipient,
                    "2023",
                    50.0,
                    sector="dcid:Health",
                    financingProvider_party_kind="total",
                )
                for recipient in ("country/AFG", "country/SOM")
            ),
            *(
                _pooled_row(donor, recipient, "2023", 10.0, sector="dcid:Education")
                for donor in ("country/P0", "country/P1")
                for recipient in ("country/AFG", "country/SOM")
            ),
        ],
        role_keys=[*_POOLED_ROLES, "sector"],
    )


def _tied_values() -> Frame:
    """Two providers to Afghanistan and Somalia. P9 gives 50 to each in 2023 and ranks first.
    P1, whose rows come first, gives 10 to each in 2022 and 2023."""
    return _frame(
        [
            *(
                _pooled_row("country/P1", recipient, year, 10.0)
                for recipient in ("country/AFG", "country/SOM")
                for year in ("2022", "2023")
            ),
            *(
                _pooled_row("country/P9", recipient, "2023", 50.0)
                for recipient in ("country/AFG", "country/SOM")
            ),
        ],
        role_keys=_POOLED_ROLES,
    )


def _private_recipients() -> Frame:
    """Two providers in 2023 to recipients classed official or private. P0 gives 30 to
    Afghanistan and 20 to private Somalia. P1 gives 5 to Afghanistan, 7 to private Haiti and
    3 to private Somalia."""
    classes = {"country/AFG": "official", "country/SOM": "private", "country/HTI": "private"}
    return _frame(
        [
            _pooled_row(
                donor,
                recipient,
                "2023",
                value,
                financingRecipient_party_class=classes[recipient],
            )
            for donor, recipient, value in (
                ("country/P0", "country/AFG", 30.0),
                ("country/P0", "country/SOM", 20.0),
                ("country/P1", "country/AFG", 5.0),
                ("country/P1", "country/HTI", 7.0),
                ("country/P1", "country/SOM", 3.0),
            )
        ],
        role_keys=[*_POOLED_ROLES, "financingRecipient_party_class"],
    )


def _pooled(
    role: str,
    count: int,
    periods: int,
    *,
    total_count: int = 0,
    private: tuple[int, int, float] | None = None,
) -> PooledParties:
    """The `PooledParties` a test expects. `private` is `(private_count, private_total_count,
    private_value)`, None where the frame classes no party."""
    private_count, private_total_count, private_value = private or (None, None, None)
    return PooledParties(
        role=role,
        count=count,
        total_count=total_count,
        periods=periods,
        private_count=private_count,
        private_total_count=private_total_count,
        private_value=private_value,
    )


_RECIPIENTS = "financingRecipient"
_PROVIDERS = "financingProvider"


@pytest.mark.parametrize(
    ("frame", "rank_by", "options", "pooled"),
    [
        pytest.param(
            _three_recipients,
            (_PROVIDERS,),
            {},
            [_pooled(_RECIPIENTS, 3, 2)],
            id="donors-over-three-recipients",
        ),
        pytest.param(
            _three_recipients,
            (_PROVIDERS,),
            {"window_start": "2023", "window_end": "2023"},
            [_pooled(_RECIPIENTS, 3, 1)],
            id="counted-inside-the-window",
        ),
        pytest.param(
            _three_recipients,
            (_PROVIDERS,),
            {"per_period": True},
            [_pooled(_RECIPIENTS, 3, 1)],
            id="per-period-values-hold-one-period",
        ),
        pytest.param(
            _three_recipients,
            (_PROVIDERS,),
            {"aggregation": "mean"},
            [],
            id="a-mean-sums-nothing",
        ),
        pytest.param(_afghanistan_only, (_PROVIDERS,), {}, [], id="after-a-recipient-filter"),
        pytest.param(_one_recipient_each, (_PROVIDERS,), {}, [], id="each-donor-to-one-recipient"),
        pytest.param(
            _one_pooling_donor,
            (_PROVIDERS,),
            {},
            [_pooled(_RECIPIENTS, 3, 1)],
            id="the-pooling-donor-ranked",
        ),
        pytest.param(
            _one_pooling_donor,
            (_PROVIDERS,),
            {"limit": 2},
            [],
            id="a-limit-cutting-the-pooling-donor",
        ),
        pytest.param(
            _tied_values,
            (_PROVIDERS,),
            {},
            [_pooled(_RECIPIENTS, 2, 1)],
            id="a-tie-states-the-first-ranked-value",
        ),
        pytest.param(
            _private_recipients,
            (_PROVIDERS,),
            {},
            [_pooled(_RECIPIENTS, 3, 1, private=(2, 0, 10.0))],
            id="private-parties-of-the-chosen-value",
        ),
        pytest.param(
            _total_beside_members,
            (_RECIPIENTS,),
            {"partition_by": ("sector",)},
            [_pooled(_PROVIDERS, 2, 1)],
            id="a-partition-of-totals-beside-one-of-members",
        ),
        pytest.param(
            _sectors_over_providers,
            ("sector",),
            {},
            [_pooled(_PROVIDERS, 80, 1)],
            id="sectors-over-80-providers",
        ),
    ],
)
def test_a_summed_rank_states_the_parties_its_values_pool_on_roles_it_does_not_rank(
    frame: Callable[[], Frame],
    rank_by: tuple[str, ...],
    options: dict[str, Any],
    pooled: list[PooledParties],
) -> None:
    """A sum over a party role the rank neither ranks nor partitions by states the parties
    the kept value summing the most of them pooled, over that value's rows: its
    partition's, and its period's under `per_period`. Of values tying on that count, the
    first ranked is stated. A rank states nothing when no kept value sums two parties of the
    role, or when it reduces by other than a sum."""
    result = run_rank(
        frame(),
        rank_by=rank_by,
        ascending=False,
        **{"aggregation": "sum", "window_start": None, "window_end": None, **options},
    )

    assert list(result.pooled_parties) == pooled
    assert ("pooled_parties" in facts_json(result, top=True)) == bool(pooled)
