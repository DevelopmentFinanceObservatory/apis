from __future__ import annotations

import json
from pathlib import Path

import pytest
from dfo_frame_grammar import Frame
from frame_fixtures import (
    multi_unit_frame,
    time_series_with_gap_year_frame,
    unit_disjoint_facet_leak_frame,
)

from dfo_analysis_engine.kernel.common import (
    FacetSelection,
    StatVarUnresolvedError,
    UnitHeterogeneousError,
    UnknownEntityColumnError,
)
from dfo_analysis_engine.verbs.growth import (
    GrowthAmbiguousEntityError,
    GrowthChange,
    GrowthEndpointsMissingError,
    GrowthNonFiniteResultError,
    run_growth,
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


def test_golden_worked_growth_matches_the_committed_fixture() -> None:
    golden = json.loads((_FIXTURES / "growth_golden.json").read_text())
    frame = time_series_with_gap_year_frame()

    result = run_growth(
        frame,
        window_start=golden["window_start"],
        window_end=golden["window_end"],
        entity_by=tuple(golden["entity_by"]),
    )

    actual = [
        {
            "entity_key": [list(pair) for pair in eg.entity_key],
            "value_start": eg.value_start,
            "value_end": eg.value_end,
            "growth_rate": eg.growth_rate,
            "realised_coverage_fraction": eg.realised_coverage_fraction,
        }
        for eg in result.entity_growths
    ]
    assert actual == golden["expected_entity_growths"]


def test_policy_gap_year_inside_the_window_computes_and_warns() -> None:
    frame = time_series_with_gap_year_frame()

    result = run_growth(frame, window_start="2017", window_end="2022", entity_by=("reporter",))

    (growth,) = result.entity_growths
    assert (growth.value_start, growth.value_end) == (34_990_000_000.0, 55_303_000_000.0)
    assert growth.realised_coverage_fraction == pytest.approx(5 / 6)
    assert result.observed_periods == ("2017", "2018", "2019", "2020", "2022")
    assert any(warning.startswith("1 of 1 entit(y/ies)") for warning in result.warnings)
    assert all(record.reason != "endpoint_missing" for record in result.exclusions.records)


_DONORS = tuple(f"dcid:Donor{index:02d}" for index in range(77))
_YEARS = tuple(str(year) for year in range(2016, 2024))


def _donor_frame(missing: dict[str, set[str]]) -> Frame:
    return _frame(
        [
            _row(reporter=donor, year=year, value=float(index + 1) * (1 + int(year) - 2016))
            for index, donor in enumerate(_DONORS)
            for year in _YEARS
            if year not in missing.get(donor, set())
        ]
    )


def test_many_entities_compute_where_both_endpoints_exist_and_exclude_the_rest() -> None:
    """Ten providers lack interior years, four lack 2016 and three lack 2023."""
    missing = {donor: {"2018", "2020"} for donor in _DONORS[:10]}
    missing |= {donor: {"2016"} for donor in _DONORS[70:74]}
    missing |= {donor: {"2023", "2019"} for donor in _DONORS[74:]}

    result = run_growth(
        _donor_frame(missing), window_start="2016", window_end="2023", entity_by=("reporter",)
    )

    computed = {dict(growth.entity_key)["reporter"] for growth in result.entity_growths}
    assert computed == set(_DONORS[:70])
    assert result.frame.num_rows == 70
    reporter = result.frame.columns.index("reporter")
    assert {row[reporter] for row in result.frame.rows} == set(_DONORS[:70])
    (record,) = result.exclusions.records
    assert record.reason == "endpoint_missing"
    assert record.entities == {"reporter": _DONORS[70:]}
    assert record.row_count == 4 * 7 + 3 * 6
    assert any(warning.startswith("10 of 70 entit(y/ies)") for warning in result.warnings)
    gapped = {
        dict(growth.entity_key)["reporter"]: growth.realised_coverage_fraction
        for growth in result.entity_growths
        if growth.realised_coverage_fraction < 1.0
    }
    assert gapped == dict.fromkeys(_DONORS[:10], 6 / 8)


def _holding(years_by_donor: dict[str, set[str]]) -> dict[str, set[str]]:
    return {donor: set(_YEARS) - years for donor, years in years_by_donor.items()}


_EARLY = {"2017", "2018", "2019"}
_LATE = {"2020", "2021", "2022"}


@pytest.mark.parametrize(
    ("window_start", "missing", "expected"),
    [
        pytest.param(
            "2016",
            {
                **{donor: {"2016"} for donor in _DONORS[:40]},
                **{donor: {"2023", "2017"} for donor in _DONORS[40:]},
            },
            (77, 40, 37, ("2018", "2022"), 77),
            id="years-every-entity-holds",
        ),
        pytest.param(
            "2017",
            {
                **{donor: {"2017"} for donor in _DONORS[:76]},
                _DONORS[76]: set(_YEARS[1:]),
            },
            (77, 77, 1, ("2018", "2023"), 76),
            id="an-entity-with-no-row-in-the-window-is-left-out-of-the-suggestion",
        ),
        pytest.param(
            "2016",
            _holding(
                {
                    **dict.fromkeys(_DONORS[:40], _EARLY),
                    **dict.fromkeys(_DONORS[40:76], _LATE),
                    _DONORS[76]: {"2019", *_LATE},
                }
            ),
            (77, 77, 77, ("2019", "2022"), 1),
            id="no-shared-years-falls-back-to-the-widest-span",
        ),
        pytest.param(
            "2016",
            _holding({**dict.fromkeys(_DONORS[:40], _EARLY), **dict.fromkeys(_DONORS[40:], _LATE)}),
            (77, 77, 77, ("2017", "2019"), 40),
            id="equally-wide-spans-take-the-first-entity",
        ),
    ],
)
def test_no_entity_with_both_endpoints_refuses_counting_every_entity(
    window_start: str, missing: dict[str, set[str]], expected: tuple[object, ...]
) -> None:
    """The suggested window is one at least one entity has both ends of."""
    with pytest.raises(GrowthEndpointsMissingError) as exc_info:
        run_growth(
            _donor_frame(missing),
            window_start=window_start,
            window_end="2023",
            entity_by=("reporter",),
        )

    error = exc_info.value
    assert (
        error.entity_count,
        error.missing_start,
        error.missing_end,
        error.suggested_window,
        error.suggested_window_entities,
    ) == expected


def test_policy_growth_rate_is_total_percent_change_not_cagr() -> None:
    """Total change, not a compound annual rate."""
    frame = _frame(
        [
            _row(year="2020", value=100.0),
            _row(year="2021", value=150.0),
            _row(year="2022", value=200.0),
        ]
    )
    result = run_growth(frame, window_start="2020", window_end="2022", entity_by=("reporter",))
    assert result.entity_growths[0].growth_rate == pytest.approx(1.0)  # (200-100)/100


def test_every_output_row_carries_the_window_as_a_span() -> None:
    frame = _frame(
        [
            _row(reporter=reporter, year=str(year), value=float(year))
            for reporter in ("dcid:USA", "dcid:GBR")
            for year in range(2018, 2023)
        ]
    )
    result = run_growth(frame, window_start="2018", window_end="2022", entity_by=("reporter",))
    periods = {
        dict(zip(result.frame.columns, row, strict=True))["time_period"]
        for row in result.frame.rows
    }
    assert periods == {"2018/2022"}
    assert result.frame.num_rows == 2


def _row_mapping_with_reversed_key_order(
    frame: Frame, row: tuple[object, ...]
) -> dict[str, object]:
    """`Frame.build` sorts rows, which absorbs row order but not one row mapping's key order."""
    pairs = [(key, value) for key, value in zip(frame.columns, row, strict=True) if key != "status"]
    return dict(reversed(pairs))


def _entity_key(entity) -> tuple[object, ...]:
    """`entity_key` follows the order of `entity_by`, which `run_growth` does not canonicalise
    (`calls.call_verb` does).
    """
    return (
        frozenset(entity.entity_key),
        entity.value_start,
        entity.value_end,
        entity.growth_rate,
        entity.realised_coverage_fraction,
    )


def test_row_key_order_and_entity_by_order_perturbation_produce_an_equivalent_result() -> None:
    """Facet columns cannot be entity columns, so this frame has two role columns."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", recipient="dcid:KEN", year=year, value=value)
            for year, value in (("2020", 10.0), ("2021", 20.0), ("2022", 30.0))
        ]
        + [
            _row(reporter="dcid:GBR", recipient="dcid:TZA", year=year, value=value)
            for year, value in (("2020", 5.0), ("2021", 8.0), ("2022", 9.0))
        ],
        role_keys=["reporter", "recipient"],
    )
    original = run_growth(
        frame, window_start="2020", window_end="2022", entity_by=("reporter", "recipient")
    )

    reordered_rows = [_row_mapping_with_reversed_key_order(frame, row) for row in frame.rows]
    reordered_frame = Frame.build(role_keys=["reporter", "recipient"], rows=reordered_rows)
    perturbed = run_growth(
        reordered_frame,
        window_start="2020",
        window_end="2022",
        entity_by=("recipient", "reporter"),
    )

    assert perturbed.frame == original.frame
    assert {_entity_key(e) for e in perturbed.entity_growths} == {
        _entity_key(e) for e in original.entity_growths
    }


def test_multiple_entities_each_get_their_own_growth_rate() -> None:
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=100.0),
            _row(reporter="dcid:USA", year="2021", value=200.0),
            _row(reporter="dcid:GBR", year="2020", value=50.0),
            _row(reporter="dcid:GBR", year="2021", value=25.0),
        ]
    )
    result = run_growth(frame, window_start="2020", window_end="2021", entity_by=("reporter",))
    rates = {dict(eg.entity_key)["reporter"]: eg.growth_rate for eg in result.entity_growths}
    assert rates["dcid:USA"] == pytest.approx(1.0)
    assert rates["dcid:GBR"] == pytest.approx(-0.5)


def test_empty_entity_by_treats_the_whole_frame_as_one_entity() -> None:
    frame = time_series_with_gap_year_frame()
    result = run_growth(frame, window_start="2017", window_end="2020", entity_by=())
    assert len(result.entity_growths) == 1
    assert result.entity_growths[0].entity_key == ()


def test_rows_outside_the_window_are_reported_as_an_outside_window_exclusion() -> None:
    """The window 2022 to 2024 drops the four years 2017 to 2020."""
    frame = time_series_with_gap_year_frame()
    result = run_growth(frame, window_start="2022", window_end="2024", entity_by=("reporter",))
    assert len(result.entity_growths) == 1
    assert len(result.exclusions.records) == 1
    record = result.exclusions.records[0]
    assert record.reason == "outside_window"
    assert record.row_count == 4
    assert record.entities == {"reporter": ("dcid:USA",)}


def test_unknown_entity_by_column_refuses() -> None:
    frame = time_series_with_gap_year_frame()
    with pytest.raises(UnknownEntityColumnError) as exc_info:
        run_growth(frame, window_start="2017", window_end="2020", entity_by=("donor",))
    assert exc_info.value.columns == ("donor",)


def test_ambiguous_entity_refuses_when_entity_by_does_not_disambiguate() -> None:
    """Five reporters and an empty `entity_by` put several rows on one period."""
    frame = _frame(
        [
            _row(reporter="dcid:USA", year="2020", value=1.0),
            _row(reporter="dcid:GBR", year="2020", value=2.0),
        ]
    )
    with pytest.raises(GrowthAmbiguousEntityError):
        run_growth(frame, window_start="2020", window_end="2020", entity_by=())


@pytest.mark.parametrize("start", [0.0, -100.0], ids=["zero-base", "sign-crossing-base"])
def test_an_undefined_base_on_the_only_entity_refuses_non_finite(start: float) -> None:
    frame = _frame([_row(year="2020", value=start), _row(year="2021", value=100.0)])
    with pytest.raises(GrowthNonFiniteResultError) as exc_info:
        run_growth(frame, window_start="2020", window_end="2021", entity_by=("reporter",))
    error = exc_info.value
    assert (error.entity_count, error.zero_or_sign_crossing_base, error.non_finite) == (1, 1, 0)


_HUGE = 1.7e308


@pytest.mark.parametrize(
    ("change", "bad_values", "reason"),
    [
        pytest.param("relative", (0.0, 5.0), "zero_or_sign_crossing_base", id="zero-base"),
        pytest.param("relative", (-1.0, 5.0), "zero_or_sign_crossing_base", id="sign-crossing"),
        pytest.param("absolute", (-_HUGE, _HUGE), "non_finite", id="overflow"),
    ],
)
def test_an_entity_with_no_finite_growth_is_excluded_and_the_rest_compute(
    change: GrowthChange, bad_values: tuple[float, float], reason: str
) -> None:
    frame = _frame(
        [
            _row(reporter="dcid:GBR", year="2020", value=bad_values[0]),
            _row(reporter="dcid:GBR", year="2021", value=bad_values[1]),
            _row(reporter="dcid:USA", year="2020", value=10.0),
            _row(reporter="dcid:USA", year="2021", value=15.0),
        ]
    )
    result = run_growth(
        frame,
        window_start="2020",
        window_end="2021",
        entity_by=("reporter",),
        change=change,
    )
    assert [dict(growth.entity_key) for growth in result.entity_growths] == [
        {"reporter": "dcid:USA"}
    ]
    assert result.frame.num_rows == 1
    assert [
        (record.reason, record.row_count, record.entities) for record in result.exclusions.records
    ] == [(reason, 2, {"reporter": ("dcid:GBR",)})]


def test_no_rows_at_all_in_window_refuses_endpoints_missing() -> None:
    frame = time_series_with_gap_year_frame()
    with pytest.raises(GrowthEndpointsMissingError) as exc_info:
        run_growth(frame, window_start="2099", window_end="2100", entity_by=("reporter",))
    error = exc_info.value
    assert (error.entity_count, error.missing_start, error.missing_end) == (1, 1, 1)
    assert (error.suggested_window, error.suggested_window_entities) == ((), 0)


def test_multiple_stat_vars_refuse_stat_var_unresolved() -> None:
    frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            {"stat_var": "dcid:A", "reporter": "dcid:USA", "time_period": "2020", "value": 1.0},
            {"stat_var": "dcid:B", "reporter": "dcid:USA", "time_period": "2021", "value": 2.0},
        ],
    )
    with pytest.raises(StatVarUnresolvedError):
        run_growth(frame, window_start="2020", window_end="2021", entity_by=("reporter",))


def test_heterogeneous_unit_frame_refuses() -> None:
    frame = multi_unit_frame()
    with pytest.raises(UnitHeterogeneousError):
        run_growth(frame, window_start="2022", window_end="2023", entity_by=("reporter",))


def test_an_absolute_change_over_a_share_reads_in_points() -> None:
    """A share moving 0.10 to 0.15 is `0.05` absolute and `0.5` relative."""
    frame = Frame.build(
        role_keys=[],
        rows=[
            {"stat_var": "dcid:X", "time_period": "2020", "value": 0.10},
            {"stat_var": "dcid:X", "time_period": "2021", "value": 0.15},
        ],
    )
    absolute = run_growth(
        frame, window_start="2020", window_end="2021", entity_by=(), change="absolute"
    )
    relative = run_growth(frame, window_start="2020", window_end="2021", entity_by=())
    assert absolute.entity_growths[0].growth_rate == pytest.approx(0.05)
    assert relative.entity_growths[0].growth_rate == pytest.approx(0.5)
    unit_idx = absolute.frame.columns.index("unit")
    assert all(row[unit_idx] is None for row in absolute.frame.rows)


def test_ten_to_fifteen_reads_plus_five_absolute_and_plus_half_relative() -> None:
    frame = _frame([_row(year="2020", value=10.0), _row(year="2021", value=15.0)])
    relative = run_growth(frame, window_start="2020", window_end="2021", entity_by=("reporter",))
    absolute = run_growth(
        frame, window_start="2020", window_end="2021", entity_by=("reporter",), change="absolute"
    )
    assert relative.entity_growths[0].growth_rate == pytest.approx(0.5)
    assert absolute.entity_growths[0].growth_rate == pytest.approx(5.0)


def test_zero_base_refuses_relative_and_succeeds_absolute() -> None:
    frame = _frame([_row(year="2020", value=0.0), _row(year="2021", value=100.0)])
    with pytest.raises(GrowthNonFiniteResultError):
        run_growth(frame, window_start="2020", window_end="2021", entity_by=("reporter",))
    absolute = run_growth(
        frame, window_start="2020", window_end="2021", entity_by=("reporter",), change="absolute"
    )
    assert absolute.entity_growths[0].growth_rate == pytest.approx(100.0)


def test_sign_crossing_base_refuses_relative_and_succeeds_absolute() -> None:
    frame = _frame([_row(year="2020", value=-100.0), _row(year="2021", value=100.0)])
    with pytest.raises(GrowthNonFiniteResultError):
        run_growth(frame, window_start="2020", window_end="2021", entity_by=("reporter",))
    absolute = run_growth(
        frame, window_start="2020", window_end="2021", entity_by=("reporter",), change="absolute"
    )
    assert absolute.entity_growths[0].growth_rate == pytest.approx(200.0)


def test_absolute_row_keeps_the_input_unit_and_the_relative_one_is_relative_change() -> None:
    rows = [
        _row(year="2020", value=100.0, unit="dcid:USDollar"),
        _row(year="2021", value=131.58, unit="dcid:USDollar"),
    ]
    frame = _frame(rows)
    relative = run_growth(frame, window_start="2020", window_end="2021", entity_by=("reporter",))
    absolute = run_growth(
        frame, window_start="2020", window_end="2021", entity_by=("reporter",), change="absolute"
    )
    unit_idx = relative.frame.columns.index("unit")
    value_idx = relative.frame.columns.index("value")
    assert [(row[value_idx], row[unit_idx]) for row in relative.frame.rows] == [
        (pytest.approx(0.3158), "RelativeChange")
    ]
    assert relative.entity_growths[0].growth_rate == pytest.approx(0.3158)
    assert [(row[value_idx], row[unit_idx]) for row in absolute.frame.rows] == [
        (pytest.approx(31.58), "dcid:USDollar")
    ]
    assert relative.resolved_unit == absolute.resolved_unit == "dcid:USDollar"


@pytest.mark.parametrize(
    ("change", "unit", "output_unit"),
    [
        ("absolute", "Percent", "Percent"),
        ("absolute", "RelativeChange", "RelativeChange"),
        ("relative", "Percent", "RelativeChange"),
        ("relative", "RelativeChange", "RelativeChange"),
    ],
)
def test_an_absolute_change_keeps_its_input_unit_and_a_relative_one_is_relative_change(
    change: GrowthChange, unit: str, output_unit: str
) -> None:
    frame = _frame(
        [_row(year="2020", value=10.0, unit=unit), _row(year="2021", value=15.0, unit=unit)]
    )

    result = run_growth(
        frame, window_start="2020", window_end="2021", entity_by=("reporter",), change=change
    )

    assert [cell["ref"] for cell in result.frame.table.column("unit").to_pylist()] == [output_unit]


def test_absolute_change_result_records_its_own_mode() -> None:
    frame = _frame([_row(year="2020", value=10.0), _row(year="2021", value=15.0)])
    absolute = run_growth(
        frame, window_start="2020", window_end="2021", entity_by=("reporter",), change="absolute"
    )
    relative = run_growth(frame, window_start="2020", window_end="2021", entity_by=("reporter",))
    assert absolute.change == "absolute"
    assert relative.change == "relative"


def test_absolute_overflow_still_refuses_non_finite() -> None:
    """Two extreme opposite-signed floats overflow their difference."""
    frame = _frame([_row(year="2020", value=-_HUGE), _row(year="2021", value=_HUGE)])
    with pytest.raises(GrowthNonFiniteResultError) as exc_info:
        run_growth(
            frame,
            window_start="2020",
            window_end="2021",
            entity_by=("reporter",),
            change="absolute",
        )
    error = exc_info.value
    assert (error.entity_count, error.zero_or_sign_crossing_base, error.non_finite) == (1, 0, 1)


def test_pinned_unit_narrows_before_resolving_facets() -> None:
    """Pinning must exclude GBR's rows from facet resolution too: the fixture differs in M1 and M2,
    so a leak would refuse `FacetHeterogeneousError`.
    """
    frame = unit_disjoint_facet_leak_frame()
    result = run_growth(
        frame,
        window_start="2021",
        window_end="2022",
        entity_by=("reporter",),
        pinned_unit="dcid:USDollar",
    )
    assert result.facet_selections == (FacetSelection(axis="measurementMethod", ref="dcid:M1"),)
    assert not any("measurementMethod" in warning for warning in result.warnings)
    measurement_method_idx = result.frame.columns.index("measurementMethod")
    assert all(row[measurement_method_idx] == "dcid:M1" for row in result.frame.rows)
