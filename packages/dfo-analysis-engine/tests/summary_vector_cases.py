"""The verb calls the client contract's bounded-summary vectors were recorded from
(`dfo_client_contract` rule `analysis-summary`), by vector name, and `expand`, which
builds the `$expand` objects a vector's full summary includes in place of long values.

The recorded cases (`bounded_summary_cases`) are named with dashes for underscores. The
other cases include ties at the cut, period axes past `PERIOD_CAP`, the reviewer's 20 keys by
10,957 days, a rank leaving out 1,000 party totals, keys long enough to pass
`SUMMARY_MAX_BYTES`, two-sided calls whose cells pair one `StatVar` with itself in
every cell, in none, or in some (`same_stat_var_cell_count`), a join whose matched keys
tie at the cut, a rank of providers whose sums pool three recipients (`pooled_parties`),
and ranks stating their totals over an additive measure (`VECTOR_CARRIED`).
"""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from bounded_summary_cases import (
    AID,
    CASES,
    GDP,
    GNI,
    ODA,
    PAIRED_CASES,
    PAIRED_RECIPIENT,
    PLACE,
    USD,
    paired_frame,
)
from dfo_frame_grammar import Frame

from dfo_analysis_engine.calls import CarriedFacts

type Case = Callable[[], tuple[dict[str, Frame], dict[str, Any]]]

_PROVIDER = "financingProvider"
_RECIPIENT = "financingRecipient"
_KIND = f"{_PROVIDER}_party_kind"
_RECIPIENT_KIND = f"{_RECIPIENT}_party_kind"
_POPULATION = "dcid:Count_Person"
_UNEMPLOYMENT_RATE = "dcid:UnemploymentRate_Person"
_KEYED = {"numerator_by": ["reporter"], "denominator_by": {"reporter": "reporter"}}


def _row(key: Mapping[str, str], period: str, value: float, *, stat_var: str = ODA) -> dict:
    return {"stat_var": stat_var, **key, "time_period": period, "value": value, "unit": USD}


def _frame(rows: list[dict], *roles: str) -> Frame:
    return Frame.build(role_keys=list(roles or ("reporter",)), rows=rows)


def _reporter(index: int) -> dict[str, str]:
    return {"reporter": f"dcid:R{index:02d}"}


def days(start: str, count: int) -> list[str]:
    first = dt.date.fromisoformat(start)
    return [(first + dt.timedelta(days=at)).isoformat() for at in range(count)]


def _months(start_year: int, count: int) -> list[str]:
    return [f"{start_year + at // 12}-{at % 12 + 1:02d}" for at in range(count)]


def _aggregate_ties() -> tuple[dict[str, Frame], dict[str, Any]]:
    rng = random.Random(87)
    rows = [
        _row(_reporter(i), year, rng.choice((-3.0, -2.0, 0.0, 2.0, 3.0, 7.0)))
        for i in range(60)
        for year in ("2020", "2021")
    ]
    return {"frame_ref": _frame(rows)}, {"group_by": ["reporter"], "aggregation": "sum"}


def _share_of_keyed_ties() -> tuple[dict[str, Frame], dict[str, Any]]:
    rng = random.Random(88)
    numerator, denominator = [], []
    for i in range(30):
        for year in ("2019", "2020", "2021"):
            numerator.append(_row(_reporter(i), year, rng.choice((1.0, 2.0, 5.0))))
            denominator.append(_row(_reporter(i), year, 10.0, stat_var=GNI))
    return {"frame_ref": _frame(numerator), "denominator_frame_ref": _frame(denominator)}, _KEYED


def _rank_per_period_daily() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [
        _row(_reporter(0), day, float(at % 5)) for at, day in enumerate(days("2020-01-01", 105))
    ]
    return {"frame_ref": _frame(rows)}, {"rank_by": ["reporter"], "per_period": True}


def _rank_partitioned_per_period_monthly() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [
        _row({"destination": f"dcid:D{p}", "reporter": f"dcid:R{p}"}, month, float((p + at) % 4))
        for at, month in enumerate(_months(2010, 101))
        for p in range(2)
    ]
    return {"frame_ref": _frame(rows, "destination", "reporter")}, {
        "rank_by": ["reporter"],
        "partition_by": ["destination"],
        "per_period": True,
    }


def _rank_daily_window() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [
        _row(_reporter(i), day, float(i + 1)) for day in days("2021-01-01", 120) for i in range(3)
    ]
    return {"frame_ref": _frame(rows)}, {"rank_by": ["reporter"], "aggregation": "sum"}


def _share_of_keyed_monthly() -> tuple[dict[str, Frame], dict[str, Any]]:
    numerator, denominator = [], []
    for i in range(2):
        for at, month in enumerate(_months(2000, 104)):
            # Each key's largest share falls in its fourth or fifth month, outside its
            # latest 98.
            value = 90.0 if at == 3 + i else float(10 + (at + i) % 7)
            numerator.append(_row(_reporter(i), month, value))
            # Key 1's denominator skips months 50 to 56, which key 0 reports.
            if i != 1 or not 50 <= at <= 56:
                denominator.append(_row(_reporter(i), month, 100.0, stat_var=GNI))
    # Fourteen months only the numerator reports.
    numerator.extend(_row(_reporter(0), month, 1.0) for month in _months(2011, 7))
    numerator.extend(_row(_reporter(1), month, 1.0) for month in _months(2012, 7))
    return {"frame_ref": _frame(numerator), "denominator_frame_ref": _frame(denominator)}, _KEYED


def _quotient_of_keyed_daily() -> tuple[dict[str, Frame], dict[str, Any]]:
    numerator, denominator = [], []
    for at, day in enumerate(days("2022-01-01", 110)):
        numerator.append(_row(_reporter(0), day, float(at % 9)))
        if at >= 8:
            denominator.append(_row(_reporter(0), day, 4.0, stat_var=GNI))
    return {"frame_ref": _frame(numerator), "denominator_frame_ref": _frame(denominator)}, _KEYED


def _compare_daily() -> tuple[dict[str, Frame], dict[str, Any]]:
    left = _frame([_row(_reporter(0), day, 100.0) for day in days("2020-01-01", 130)])
    right = _frame(
        [
            _row(_reporter(1), day, 100.0 + (at % 6))
            for at, day in enumerate(days("2020-01-11", 130))
        ]
    )
    return {"frame_ref": left, "right_frame_ref": right}, {}


def _sum_of_monthly() -> tuple[dict[str, Frame], dict[str, Any]]:
    left = _frame([_row(_reporter(0), month, 10.0) for month in _months(2000, 130)])
    right = _frame(
        [
            _row(_reporter(0), month, float(at % 3), stat_var=GNI)
            for at, month in enumerate(_months(2003, 110))
        ]
    )
    return {"frame_ref": left, "right_frame_ref": right}, {}


def _aggregate_daily() -> tuple[dict[str, Frame], dict[str, Any]]:
    rows = [
        _row(_reporter(i), day, float(i + at % 3))
        for at, day in enumerate(days("2019-06-01", 140))
        for i in range(3)
    ]
    return {"frame_ref": _frame(rows)}, {"group_by": ["reporter"], "aggregation": "sum"}


def _growth_annual() -> tuple[dict[str, Frame], dict[str, Any]]:
    axis = [str(1800 + at) for at in range(130)]
    rows = [
        _row(_reporter(i), year, 10.0 + i + at) for at, year in enumerate(axis) for i in range(3)
    ]
    return {"frame_ref": _frame(rows)}, {
        "window_start": axis[0],
        "window_end": axis[-1],
        "entity_by": ["reporter"],
    }


def _growth_unitless(stat_var: str) -> Case:
    """A relative growth of `stat_var` over three reporters from 1991 to 2025, every row with
    no unit, as Data Commons serves `Count_Person`."""

    def case() -> tuple[dict[str, Frame], dict[str, Any]]:
        axis = _years(1991, 35)
        rows = [
            {
                **_row(_reporter(i), year, 1000.0 * (i + 1) + 10.0 * at, stat_var=stat_var),
                "unit": None,
            }
            for at, year in enumerate(axis)
            for i in range(3)
        ]
        return {"frame_ref": _frame(rows)}, {
            "window_start": axis[0],
            "window_end": axis[-1],
            "entity_by": ["reporter"],
        }

    return case


def _share_of_keyed_review() -> tuple[dict[str, Frame], dict[str, Any]]:
    """20 keys over 10,957 days, the reviewer's input: 219,140 shares."""
    axis = days("1990-01-01", 10957)
    numerator = [
        _row(_reporter(k), day, float((7 * k + 3 * at) % 101 + 1))
        for k in range(20)
        for at, day in enumerate(axis)
    ]
    denominator = [_row(_reporter(k), day, 1000.0, stat_var=GNI) for k in range(20) for day in axis]
    return {"frame_ref": _frame(numerator), "denominator_frame_ref": _frame(denominator)}, _KEYED


def _provider_totals(totals: int, name: Callable[[int], str]) -> Case:
    """A rank of three providers over rows that also have `totals` party totals."""

    def case() -> tuple[dict[str, Frame], dict[str, Any]]:
        rows = [
            {
                "stat_var": ODA,
                _RECIPIENT: "country/KEN",
                _PROVIDER: provider,
                _KIND: kind,
                "time_period": "2024",
                "value": value,
                "unit": USD,
            }
            for provider, kind, value in (
                *((f"country/P{i}", "party", float(10 + i)) for i in range(3)),
                *((name(i), "total", 1.0) for i in range(totals)),
            )
        ]
        return {"frame_ref": _frame(rows, _RECIPIENT, _PROVIDER, _KIND)}, {
            "rank_by": [_PROVIDER],
            "aggregation": "sum",
        }

    return case


def _aggregate_over_budget() -> tuple[dict[str, Frame], dict[str, Any]]:
    """21 groups whose keys run to 210,000 characters."""
    rows = [
        _row({"reporter": f"dcid:G{i:02d}" + "x" * 210_000}, "2021", float(i + 1))
        for i in range(21)
    ]
    return {"frame_ref": _frame(rows)}, {"group_by": ["reporter"], "aggregation": "sum"}


def _donor_frame(cells: Mapping[tuple[str, str], str], years: Sequence[str]) -> Frame:
    """A frame by provider and recipient: each (provider, recipient) of `cells` reports its
    `StatVar` in each of `years`."""
    rows = [
        {
            "stat_var": stat_var,
            _PROVIDER: f"country/{donor}",
            _RECIPIENT: f"country/{recipient}",
            "time_period": year,
            "value": float(10 * at + len(recipient) + ord(donor[0])),
            "unit": USD,
        }
        for (donor, recipient), stat_var in cells.items()
        for at, year in enumerate(years)
    ]
    return _frame(rows, _PROVIDER, _RECIPIENT)


def _donor_pair(
    left: Mapping[str, str], right: Mapping[str, str], years: Sequence[str]
) -> tuple[dict[str, Frame], dict[str, Any]]:
    """GBR's `StatVar` by recipient (`left`) against FRA's (`right`), both sides read from
    one frame and paired by recipient."""
    cells = {
        **{("GBR", recipient): stat_var for recipient, stat_var in left.items()},
        **{("FRA", recipient): stat_var for recipient, stat_var in right.items()},
    }
    both = _donor_frame(cells, years)
    return {"frame_ref": both, "right_frame_ref": both}, {
        "on": {_RECIPIENT: _RECIPIENT},
        "left_entity": {_PROVIDER: "country/GBR"},
        "right_entity": {_PROVIDER: "country/FRA"},
    }


def _paired_compare_same_stat_vars() -> tuple[dict[str, Frame], dict[str, Any]]:
    """25 recipients, each with its `StatVar` on both sides, over three years."""
    stat_vars = {f"C{i:02d}": f"dcid:Sv{i:02d}" for i in range(25)}
    return _donor_pair(stat_vars, stat_vars, ("2020", "2021", "2022"))


def _paired_compare_crossed_stat_vars() -> tuple[dict[str, Frame], dict[str, Any]]:
    """Both sides contain statistical variables A and B, KEN's and TZA's crossed."""
    return _donor_pair(
        {"KEN": "dcid:SvA", "TZA": "dcid:SvB"},
        {"KEN": "dcid:SvB", "TZA": "dcid:SvA"},
        ("2021", "2022"),
    )


def _paired_sum_of_some_stat_vars() -> tuple[dict[str, Frame], dict[str, Any]]:
    """Three recipients over two years, UGA's `StatVar` differing between the sides."""
    return _donor_pair(
        {"KEN": "dcid:SvA", "TZA": "dcid:SvA", "UGA": "dcid:SvA"},
        {"KEN": "dcid:SvA", "TZA": "dcid:SvA", "UGA": "dcid:SvB"},
        ("2021", "2022"),
    )


def _compare_stat_var_changes() -> tuple[dict[str, Frame], dict[str, Any]]:
    """Ten years, the right side's `StatVar` changing from `ODA` to `GNI` after five."""
    axis = [str(2000 + at) for at in range(10)]
    left = _frame([_row(_reporter(0), year, 100.0 + at) for at, year in enumerate(axis)])
    right = _frame(
        [
            _row(_reporter(1), year, 90.0 + at, stat_var=ODA if at < 5 else GNI)
            for at, year in enumerate(axis)
        ]
    )
    return {"frame_ref": left, "right_frame_ref": right}, {}


def _sum_of_two_donors() -> tuple[dict[str, Frame], dict[str, Any]]:
    """GBR's and FRA's one observation group each in one frame, summed over four years."""
    both = _donor_frame(
        {("GBR", "KEN"): ODA, ("FRA", "KEN"): ODA}, ("2019", "2020", "2021", "2022")
    )
    return {"frame_ref": both, "right_frame_ref": both}, {
        "left_entity": {_PROVIDER: "country/GBR"},
        "right_entity": {_PROVIDER: "country/FRA"},
    }


def _join_ties() -> tuple[dict[str, Frame], dict[str, Any]]:
    """A join of 30 matched keys, R02 to R31, with R00 and R01 only on the left and R32 and R33
    only on the right: an even key's larger side is 10 in magnitude, an odd key's 7, so the
    cut keeps the 15 tens and the 5 earliest sevens."""
    sides = {
        0: (-10.0, 3.0),
        1: (7.0, -1.0),
        2: (2.0, 10.0),
        3: (-3.0, -7.0),
    }
    left, right = [], []
    for index in range(34):
        if index < 2:
            left.append(_row(_reporter(index), "2021", 1.0))
        elif index >= 32:
            right.append(_row(_reporter(index), "2021", 1.0, stat_var=GNI))
        else:
            left_value, right_value = sides[(index - 2) % 4]
            left.append(_row(_reporter(index), "2021", left_value))
            right.append(_row(_reporter(index), "2021", right_value, stat_var=GNI))
    return {"frame_ref": _frame(left), "right_frame_ref": _frame(right)}, {
        "join_keys": ["reporter"]
    }


def _rank_pooled_recipients() -> tuple[dict[str, Frame], dict[str, Any]]:
    """A rank of three providers by their sum over a frame of three recipients, so each provider's
    value pools its rows to Afghanistan, Somalia and Haiti."""
    recipients = ("country/AFG", "country/SOM", "country/HTI")
    rows = [
        {
            "stat_var": ODA,
            _PROVIDER: f"country/P{donor}",
            _KIND: "party",
            _RECIPIENT: recipient,
            _RECIPIENT_KIND: "party",
            "time_period": year,
            "value": float(10 * donor + place + 1),
            "unit": USD,
        }
        for donor in range(3)
        for place, recipient in enumerate(recipients)
        for year in ("2022", "2023")
    ]
    return {"frame_ref": _frame(rows, _PROVIDER, _KIND, _RECIPIENT, _RECIPIENT_KIND)}, {
        "rank_by": [_PROVIDER],
        "aggregation": "sum",
    }


def _provider_row(provider: str, kind: str, period: str, value: float, **key: str) -> dict:
    return {
        "stat_var": ODA,
        _PROVIDER: provider,
        _KIND: kind,
        **key,
        "time_period": period,
        "value": value,
        "unit": USD,
    }


def _rank_totals_limit() -> tuple[dict[str, Frame], dict[str, Any]]:
    """32 providers summed over two years, cut to the top 25, the last ranked at -12.5."""
    rows = [
        _provider_row(
            f"country/P{i:02d}", "party", year, -12.5 / 2 if i == 31 else float(500 - 15 * i)
        )
        for i in range(32)
        for year in ("2020", "2021")
    ]
    return {"frame_ref": _frame(rows, _PROVIDER, _KIND)}, {
        "rank_by": [_PROVIDER],
        "aggregation": "sum",
        "limit": 25,
    }


def _rank_totals_partitioned_per_period() -> tuple[dict[str, Frame], dict[str, Any]]:
    """Two providers ranked within each of 24 recipients in each of two years, cut to the
    top one, each recipient's second provider negative in 2020."""
    rows = [
        _provider_row(
            f"country/P{p}",
            "party",
            year,
            float((r * 7 + p * 3 + int(year)) % 19 + 1) * (-1.0 if p and year == "2020" else 1.0),
            **{_RECIPIENT: f"country/R{r:02d}", _RECIPIENT_KIND: "party"},
        )
        for r in range(24)
        for p in range(2)
        for year in ("2020", "2021")
    ]
    frame = _frame(rows, _RECIPIENT, _RECIPIENT_KIND, _PROVIDER, _KIND)
    return {"frame_ref": frame}, {
        "rank_by": [_PROVIDER],
        "partition_by": [_RECIPIENT],
        "per_period": True,
        "limit": 1,
    }


def _rank_totals_not_summable() -> tuple[dict[str, Frame], dict[str, Any]]:
    """Three party totals ranked beside each other, which may contain one another."""
    rows = [
        _provider_row(f"dcid:T{i}", "total", year, float(10 * (i + 1)))
        for i in range(3)
        for year in ("2022", "2023")
    ]
    return {"frame_ref": _frame(rows, _PROVIDER, _KIND)}, {
        "rank_by": [_PROVIDER],
        "aggregation": "sum",
    }


def _rank_totals_all_zero() -> tuple[dict[str, Frame], dict[str, Any]]:
    """Four providers summed over two years, every value 0, so the ranked total is 0."""
    rows = [
        _provider_row(f"country/P{i}", "party", year, 0.0)
        for i in range(4)
        for year in ("2022", "2023")
    ]
    return {"frame_ref": _frame(rows, _PROVIDER, _KIND)}, {
        "rank_by": [_PROVIDER],
        "aggregation": "sum",
    }


def _years(first: int, count: int) -> list[str]:
    return [str(first + at) for at in range(count)]


def _wave(at: int, count: int) -> float:
    """A tilted saw over `count` periods, whose lowest and highest entries sit mid-list,
    away from the largest in magnitude."""
    return float(1000 + (at * 37) % count * 10 - at * 3)


def _aggregate_by_year_series(values: Sequence[float], first: int) -> Case:
    """One reporter's `values`, one a year from `first`, averaged by year."""

    def case() -> tuple[dict[str, Frame], dict[str, Any]]:
        periods = _years(first, len(values))
        rows = [
            _row(_reporter(0), year, value) for year, value in zip(periods, values, strict=True)
        ]
        return {"frame_ref": _frame(rows)}, {"group_by": ["time_period"], "aggregation": "mean"}

    return case


_TIED_SERIES = (120.0, 150.0, 200.0, 90.0, 130.0, 50.0, 140.0, 200.0, 110.0, 50.0) * 3


def _aggregate_by_reporter_and_year(
    reporters: int, periods: Sequence[str], value: Callable[[int, int], float]
) -> Case:
    """`reporters` reporters' `value(reporter, period index)`, summed by reporter and year."""

    def case() -> tuple[dict[str, Frame], dict[str, Any]]:
        rows = [
            _row(_reporter(k), year, value(k, at))
            for k in range(reporters)
            for at, year in enumerate(periods)
        ]
        return {"frame_ref": _frame(rows)}, {
            "group_by": ["reporter", "time_period"],
            "aggregation": "sum",
        }

    return case


def _compare_one_period() -> tuple[dict[str, Frame], dict[str, Any]]:
    left = _frame([_row(_reporter(0), "2020", 1000.0)])
    right = _frame([_row(_reporter(1), "2020", 975.0)])
    return {"frame_ref": left, "right_frame_ref": right}, {}


def _sum_of_long() -> tuple[dict[str, Frame], dict[str, Any]]:
    periods = _years(1900, 120)
    left = _frame(
        [_row(_reporter(0), year, _wave(at, 120) - 100.0) for at, year in enumerate(periods)]
    )
    right = _frame([_row(_reporter(0), year, 100.0, stat_var=GNI) for year in periods])
    return {"frame_ref": left, "right_frame_ref": right}, {}


def _two_sided_series(
    keys: int, periods: Sequence[str], value: Callable[[int, int], float], denominator: float
) -> tuple[dict[str, Frame], dict[str, Any]]:
    """`keys` reporters' numerators `value(key, period index)` over a constant `denominator`,
    keyed by reporter when there is more than one."""
    numerator = [
        _row(_reporter(k), year, value(k, at))
        for k in range(keys)
        for at, year in enumerate(periods)
    ]
    denominators = [
        _row(_reporter(k), year, denominator, stat_var=GNI) for k in range(keys) for year in periods
    ]
    frames = {"frame_ref": _frame(numerator), "denominator_frame_ref": _frame(denominators)}
    return frames, _KEYED if keys > 1 else {}


def _paired_compare_series() -> tuple[dict[str, Frame], dict[str, Any]]:
    """Three recipients over 30 years: GDP 1000 throughout, aid 1000 more than each cell's
    value, so the cells' values run `_wave` from each member's offset."""
    members = [f"country/C{m:02d}" for m in range(3)]
    periods = _years(1990, 30)
    aid = {
        member: {year: 1000.0 + _wave(at + 5 * m, 30) - 1000.0 for at, year in enumerate(periods)}
        for m, member in enumerate(members)
    }
    gdp = {member: dict.fromkeys(periods, 1000.0) for member in members}
    left = paired_frame(GDP, PLACE, gdp)
    right = paired_frame(AID, PAIRED_RECIPIENT, aid)
    return {"frame_ref": left, "right_frame_ref": right}, {"on": {PAIRED_RECIPIENT: PLACE}}


VECTOR_CASES: Mapping[str, tuple[str, Case]] = {
    **{name.replace("_", "-"): case for name, case in {**CASES, **PAIRED_CASES}.items()},
    "aggregate-ties": ("aggregate", _aggregate_ties),
    "share-of-keyed-ties": ("share_of", _share_of_keyed_ties),
    "rank-per-period-daily": ("rank", _rank_per_period_daily),
    "rank-partitioned-per-period-monthly": ("rank", _rank_partitioned_per_period_monthly),
    "rank-daily-window": ("rank", _rank_daily_window),
    "share-of-keyed-monthly": ("share_of", _share_of_keyed_monthly),
    "quotient-of-keyed-daily": ("quotient_of", _quotient_of_keyed_daily),
    "compare-daily": ("compare", _compare_daily),
    "sum-of-monthly": ("sum_of", _sum_of_monthly),
    "aggregate-daily": ("aggregate", _aggregate_daily),
    "growth-annual": ("growth", _growth_annual),
    "growth-count-measure": ("growth", _growth_unitless(_POPULATION)),
    "growth-rate-measure": ("growth", _growth_unitless(_UNEMPLOYMENT_RATE)),
    "share-of-keyed-review": ("share_of", _share_of_keyed_review),
    "rank-party-totals": ("rank", _provider_totals(1000, lambda i: f"dcid:T{i:04d}")),
    "aggregate-over-budget": ("aggregate", _aggregate_over_budget),
    "rank-party-totals-long-keys": (
        "rank",
        _provider_totals(21, lambda i: f"dcid:T{i:02d}" + "x" * 220_000),
    ),
    "paired-compare-same-stat-vars": ("compare", _paired_compare_same_stat_vars),
    "paired-compare-crossed-stat-vars": ("compare", _paired_compare_crossed_stat_vars),
    "paired-sum-of-some-stat-vars": ("sum_of", _paired_sum_of_some_stat_vars),
    "compare-stat-var-changes": ("compare", _compare_stat_var_changes),
    "sum-of-two-donors": ("sum_of", _sum_of_two_donors),
    "join-ties": ("join", _join_ties),
    "rank-pooled-recipients": ("rank", _rank_pooled_recipients),
    "rank-totals-limit": ("rank", _rank_totals_limit),
    "rank-totals-partitioned-per-period": ("rank", _rank_totals_partitioned_per_period),
    "rank-totals-not-summable": ("rank", _rank_totals_not_summable),
    "rank-totals-all-zero": ("rank", _rank_totals_all_zero),
    "aggregate-by-year-long": (
        "aggregate",
        _aggregate_by_year_series([_wave(at, 120) for at in range(120)], 1900),
    ),
    "aggregate-by-year-ties": ("aggregate", _aggregate_by_year_series(_TIED_SERIES, 1990)),
    "aggregate-by-reporter-and-year": (
        "aggregate",
        _aggregate_by_reporter_and_year(
            3, _years(1990, 30), lambda k, at: _wave(at + 7 * k, 30) * (k + 1)
        ),
    ),
    "aggregate-by-reporter-and-year-wide": (
        "aggregate",
        _aggregate_by_reporter_and_year(21, _years(2019, 2), lambda k, at: 100.0 + k + at),
    ),
    "compare-one-period": ("compare", _compare_one_period),
    "sum-of-long": ("sum_of", _sum_of_long),
    "quotient-of-unkeyed-long": (
        "quotient_of",
        lambda: _two_sided_series(1, _years(1900, 120), lambda _, at: _wave(at, 120), 4.0),
    ),
    "quotient-of-keyed-series": (
        "quotient_of",
        lambda: _two_sided_series(3, _years(1990, 30), lambda k, at: _wave(at + 11 * k, 30), 4.0),
    ),
    "share-of-unkeyed-long": (
        "share_of",
        lambda: _two_sided_series(
            1, _years(1900, 120), lambda _, at: _wave(at, 120) / 10.0, 1000.0
        ),
    ),
    "paired-compare-series": ("compare", _paired_compare_series),
}

# The facts each case's frames are admitted with (`calls.admit`), by vector name: an
# additive measure for the cases whose ranks state their totals, and a measure that is a count
# or no count for the growths stating `measure_is_count`. Every other case's frames state
# none, so its rank states no `entities_summable` and its growth a null `measure_is_count`.
_ADDITIVE = CarriedFacts(additive_across_entities=True)
VECTOR_CARRIED: Mapping[str, CarriedFacts] = {
    "rank-totals-limit": _ADDITIVE,
    "rank-totals-partitioned-per-period": _ADDITIVE,
    "rank-totals-not-summable": _ADDITIVE,
    "rank-totals-all-zero": _ADDITIVE,
    "growth-count-measure": CarriedFacts(measure_is_count=True),
    "growth-rate-measure": CarriedFacts(measure_is_count=False),
}


def _share_grid(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every share of `keys` keys over `days` days, key by key: the numerator
    `(key * k + day * d) % modulus + offset`, over a constant denominator."""
    numerator = spec["numerator"]
    shares = []
    for key in range(spec["keys"]):
        pairs = [[spec["column"], spec["key_format"].format(key)]]
        for day, period in enumerate(days(spec["start"], spec["days"])):
            value = float(
                (numerator["key"] * key + numerator["day"] * day) % numerator["modulus"]
                + numerator["offset"]
            )
            shares.append(
                {
                    "time_period": period,
                    "numerator_value": value,
                    "denominator_value": spec["denominator"],
                    "percent": (value / spec["denominator"] + 0.0) * 100.0,
                    "key": pairs,
                }
            )
    return shares


_EXPANSIONS: Mapping[str, Callable[[Mapping[str, Any]], Any]] = {
    "days": lambda spec: days(spec["start"], spec["count"]),
    "day_counts": lambda spec: [[day, spec["value"]] for day in days(spec["start"], spec["count"])],
    "share_grid": _share_grid,
    "text": lambda spec: spec["prefix"] + spec["repeat"] * spec["count"],
}


def expand(value: Any) -> Any:
    """`value` with each `$expand` object built by the contract's expansion of that
    name."""
    if isinstance(value, list):
        return [expand(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "$expand" in value:
        return _EXPANSIONS[value["$expand"]](value)
    return {name: expand(item) for name, item in value.items()}
