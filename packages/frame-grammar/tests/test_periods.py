"""Pin `count_periods` and `period_sequence`: the periods a window spans at a
frame's grain, counted and listed, and the count always equal to the
listing's length.
"""

from __future__ import annotations

import datetime

import pytest

from dfo_frame_grammar import count_periods, period_sequence

_FEB_2024_INVALID = frozenset({"2024-02-30"})


@pytest.mark.parametrize(
    ("start", "end", "observed", "expected"),
    [
        # A calendar-invalid end clamps to 29 February in a leap year.
        ("2024-02-01", "2024-02-30", frozenset(), 29),
        # And to 28 February in a non-leap year.
        ("2023-02-01", "2023-02-30", frozenset(), 28),
        # An observed non-calendar day inside the window adds one period.
        (
            "2024-02-28",
            "2024-03-01",
            frozenset({"2024-02-28", "2024-02-30", "2024-03-01"}),
            4,
        ),
        # A one-day window on an invalid day contains that day alone. The clamped
        # 29 February sorts before the window and stays out.
        ("2024-02-30", "2024-02-30", _FEB_2024_INVALID, 1),
        # An observed non-calendar day outside the window adds nothing.
        ("2024-02-14", "2024-02-16", frozenset({"2024-02-15", "2024-02-30"}), 3),
        # An invalid end clamps for arithmetic and its observed day adds one.
        ("2024-02-27", "2024-02-30", frozenset({"2024-02-27", "2024-02-30"}), 4),
        # Both ends invalid: 61 real days from 1 March to 30 April, plus both ends.
        ("2024-02-30", "2024-04-31", frozenset({"2024-02-30", "2024-04-31"}), 63),
        # Observed invalid days inside and outside the window.
        (
            "2024-02-28",
            "2024-03-02",
            frozenset({"2024-02-30", "2024-03-01", "2024-04-31"}),
            5,
        ),
    ],
)
def test_count_periods_day_grain(start, end, observed, expected):
    assert (
        count_periods(start=start, end=end, grain="day", observed=observed) == expected
    )


def test_count_periods_day_grain_counts_a_multi_millennium_window_in_closed_form():
    # Listing each day of this window would take seconds. Counting must not.
    start, end = "0001-01-01", "9999-12-31"
    expected = (datetime.date(9999, 12, 31) - datetime.date(1, 1, 1)).days + 1
    assert count_periods(start=start, end=end, grain="day") == expected


@pytest.mark.parametrize(
    ("start", "end", "observed", "expected"),
    [
        (
            "2024-02-28",
            "2024-03-01",
            frozenset({"2024-02-28", "2024-02-30", "2024-03-01"}),
            ("2024-02-28", "2024-02-29", "2024-02-30", "2024-03-01"),
        ),
        ("2024-02-30", "2024-02-30", _FEB_2024_INVALID, ("2024-02-30",)),
        (
            "2024-02-14",
            "2024-02-16",
            frozenset({"2024-02-15", "2024-02-30"}),
            ("2024-02-14", "2024-02-15", "2024-02-16"),
        ),
        (
            "2024-02-27",
            "2024-02-30",
            frozenset({"2024-02-27", "2024-02-30"}),
            ("2024-02-27", "2024-02-28", "2024-02-29", "2024-02-30"),
        ),
        (
            "2024-02-28",
            "2024-03-02",
            frozenset({"2024-02-30", "2024-03-01", "2024-04-31"}),
            ("2024-02-28", "2024-02-29", "2024-02-30", "2024-03-01", "2024-03-02"),
        ),
    ],
)
def test_period_sequence_day_grain_lists_observed_days_inside_the_window(
    start, end, observed, expected
):
    assert (
        period_sequence(start=start, end=end, grain="day", observed=observed)
        == expected
    )


def test_period_sequence_day_grain_with_both_ends_invalid():
    periods = period_sequence(
        start="2024-02-30",
        end="2024-04-31",
        grain="day",
        observed=frozenset({"2024-02-30", "2024-04-31"}),
    )
    assert periods[:2] == ("2024-02-30", "2024-03-01")
    assert periods[-2:] == ("2024-04-30", "2024-04-31")
    assert len(periods) == 63


def test_period_sequence_year_window_lists_zero_padded_cells():
    assert period_sequence(start="0998", end="1001", grain="year") == (
        "0998",
        "0999",
        "1000",
        "1001",
    )


def test_period_sequence_month_window_across_a_year_boundary():
    assert period_sequence(start="2020-11", end="2021-02", grain="month") == (
        "2020-11",
        "2020-12",
        "2021-01",
        "2021-02",
    )


@pytest.mark.parametrize(
    ("start", "end", "grain", "span"),
    [
        ("2018/2022", "2018/2022", "year", "2018/2022"),
        ("2018", "2022", "year", "2018/2022"),
        ("2015", "2024", "year", "2018/2022"),
        ("2020-01", "2020-12", "month", "2020-03/2020-06"),
    ],
)
def test_a_span_frame_binds_its_span_as_one_period(start, end, grain, span):
    assert period_sequence(start=start, end=end, grain=grain, span=span) == (span,)
    assert count_periods(start=start, end=end, grain=grain, span=span) == 1


_OBSERVED_DAYS = frozenset(
    {
        "2023-02-29",
        "2024-01-31",
        "2024-02-29",
        "2024-02-30",
        "2024-02-31",
        "2024-04-31",
        "2024-12-31",
        "2025-01-01",
    }
)

_NONE: frozenset[str] = frozenset()

# Windows the functions refuse.
_REFUSED = [
    # A window bound at another grain than the span's.
    ("2018-01", "2022-12", "year", _NONE, "2018/2022"),
    # A span at another grain than the frame's.
    ("2018-01", "2022-12", "month", _NONE, "2018/2022"),
    # A window that does not cover the span.
    ("2019", "2022", "year", _NONE, "2018/2022"),
    ("2018", "2021", "year", _NONE, "2018/2022"),
    # A window bound at another grain than the frame's.
    ("2018-01", "2022", "year", _NONE, None),
    ("2018", "2022", "month", _NONE, None),
    ("2024-01", "2024-02-01", "day", _NONE, None),
    # A window bound that is a span on a point frame.
    ("2018/2019", "2022", "year", _NONE, None),
    # A window bound that is no period.
    ("2018", "next year", "year", _NONE, None),
    # A reversed window, at each grain.
    ("2022", "2018", "year", _NONE, None),
    ("2021-01", "2020-12", "month", _NONE, None),
    ("2024-03-01", "2024-02-28", "day", _NONE, None),
    ("2024-02-31", "2024-02-30", "day", _FEB_2024_INVALID, None),
    # An observed entry that is not a point at the frame's grain.
    ("2024-02-28", "2024-03-31", "day", frozenset({"2024-03"}), None),
    ("2024-02-28", "2024-03-31", "day", frozenset({"2024-03-01/2024-03-05"}), None),
    ("2018", "2022", "year", frozenset({"2020-01"}), None),
    ("2018-01", "2018-12", "month", frozenset({"2018-06-01"}), None),
    # A grain outside year, month and day.
    ("2018", "2022", "quarter", _NONE, None),
    ("2018", "2022", "quarter", _NONE, "2018/2022"),
    # A day in year 0000 as a bound.
    ("0000-12-31", "0001-01-02", "day", _NONE, None),
]


@pytest.mark.parametrize(("start", "end", "grain", "observed", "span"), _REFUSED)
def test_a_window_the_frame_cannot_bind_raises_value_error(
    start, end, grain, observed, span
):
    with pytest.raises(ValueError):
        count_periods(start=start, end=end, grain=grain, observed=observed, span=span)
    with pytest.raises(ValueError):
        period_sequence(start=start, end=end, grain=grain, observed=observed, span=span)


@pytest.mark.parametrize(
    ("start", "observed", "named"),
    [
        ("2024-01-01", frozenset({"2024-01-01/2024-01-05"}), "2024-01-01/2024-01-05"),
        ("0000-12-31", _NONE, "0000-12-31"),
    ],
)
def test_a_refused_period_is_named(start, observed, named):
    for function in (count_periods, period_sequence):
        with pytest.raises(ValueError, match=named):
            function(start=start, end="2024-01-02", grain="day", observed=observed)


# Observed entries outside the window are never read, however malformed.
@pytest.mark.parametrize(
    ("start", "end", "grain", "observed", "expected"),
    [
        ("0001-01-01", "0001-01-02", "day", frozenset({"0000-06-01"}), 2),
        ("2024-02-28", "2024-03-01", "day", frozenset({"2024-02"}), 3),
        ("2024-02-28", "2024-03-01", "day", frozenset({"2024-02-01/2024-02-05"}), 3),
        ("2018-01", "2018-12", "month", frozenset({"not a period"}), 12),
        ("2018", "2022", "year", frozenset({"2023-01"}), 5),
    ],
)
def test_a_malformed_observed_entry_outside_the_window_is_ignored(
    start, end, grain, observed, expected
):
    window = {"start": start, "end": end, "grain": grain, "observed": observed}
    assert count_periods(**window) == expected
    assert len(period_sequence(**window)) == expected


def test_a_day_window_lists_up_to_the_last_day_period():
    assert period_sequence(start="9999-12-30", end="9999-12-31", grain="day") == (
        "9999-12-30",
        "9999-12-31",
    )


@pytest.mark.parametrize(
    ("start", "end", "grain", "expected"),
    [
        ("2020", "2020", "year", 1),
        ("1999", "2001", "year", 3),
        ("2020-01", "2020-12", "month", 12),
        ("2020-11", "2021-02", "month", 4),
        ("2019-06", "2021-05", "month", 24),
    ],
)
def test_count_periods_point_grains(start, end, grain, expected):
    assert count_periods(start=start, end=end, grain=grain) == expected


# Windows the functions accept: every grain, windows inside one unit, across
# a year boundary, on invalid calendar days, at the ends of the calendar, and
# with observed days inside and outside them.
_GRID = [
    ("2020", "2020", "year", _NONE, None),
    ("1999", "2001", "year", _NONE, None),
    ("0000", "9999", "year", _NONE, None),
    ("0998", "1001", "year", frozenset({"0999", "2050"}), None),
    ("2020-01", "2020-01", "month", _NONE, None),
    ("2020-01", "2020-12", "month", _NONE, None),
    ("2020-11", "2021-02", "month", _NONE, None),
    ("2020-12", "2023-01", "month", _NONE, None),
    ("2019-06", "2021-05", "month", _NONE, None),
    ("0000-01", "0001-12", "month", frozenset({"0000-06"}), None),
    ("2024-02-28", "2024-03-01", "day", _NONE, None),
    ("2023-12-30", "2024-01-02", "day", _NONE, None),
    ("2024-02-01", "2024-02-30", "day", _NONE, None),
    ("2023-02-01", "2023-02-31", "day", _NONE, None),
    ("2024-02-30", "2024-02-30", "day", _NONE, None),
    ("2024-02-30", "2024-02-31", "day", _NONE, None),
    ("2024-02-30", "2024-04-31", "day", _NONE, None),
    ("2024-02-28", "2024-03-01", "day", _OBSERVED_DAYS, None),
    ("2024-02-30", "2024-02-30", "day", _OBSERVED_DAYS, None),
    ("2024-02-30", "2024-02-31", "day", _OBSERVED_DAYS, None),
    ("2024-02-30", "2024-04-31", "day", _OBSERVED_DAYS, None),
    ("2023-01-01", "2025-12-31", "day", _OBSERVED_DAYS, None),
    ("2024-03-01", "2024-03-31", "day", _OBSERVED_DAYS, None),
    ("0001-01-01", "0001-01-31", "day", _NONE, None),
    ("9999-11-31", "9999-12-31", "day", frozenset({"9999-11-31"}), None),
    ("2018", "2022", "year", _NONE, "2018/2022"),
    ("2020-01", "2020-12", "month", _NONE, "2020-03/2020-06"),
    ("2024-01-01", "2024-01-31", "day", _NONE, "2024-01-05/2024-01-09"),
    (
        "2024-01-01",
        "2024-01-31",
        "day",
        frozenset({"2024-01-05/2024-01-09"}),
        "2024-01-05/2024-01-09",
    ),
]


@pytest.mark.parametrize(("start", "end", "grain", "observed", "span"), _GRID)
def test_count_periods_equals_the_length_of_period_sequence(
    start, end, grain, observed, span
):
    periods = period_sequence(
        start=start, end=end, grain=grain, observed=observed, span=span
    )
    assert count_periods(
        start=start, end=end, grain=grain, observed=observed, span=span
    ) == len(periods)
    assert list(periods) == sorted(set(periods))
    assert all(start <= period <= end for period in periods if span is None)
