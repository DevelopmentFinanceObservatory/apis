"""Differential tests of the columnar rules against row-level reference functions, over a seeded
corpus.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import replace

import pyarrow as pa
import pytest

from dfo_data_tools.datacommons.sdmx.errors import SdmxResponseError
from dfo_data_tools.datacommons.sdmx.results import SdmxObservation
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from dfo_data_tools.materialise.facets.candidates import (
    CoverageAdmission,
    PlaceAdmission,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
)
from dfo_data_tools.materialise.frames import columnar
from dfo_data_tools.materialise.vocabulary.window import (
    AppliedWindow,
    Coverage,
    RequestedWindow,
    leading_year,
)
from tests.data_tools.materialise import _row_oracle
from tests.data_tools.materialise._table_support import table_from_cells, table_from_observations

_ROLES = ("recipient",)
_STAT_VAR = "dcid:MalariaGrantDisbursements"

# Values where `pc.cast` and `float()` disagree, plus ordinary decimals.
_VALUE_CORPUS = (
    "1",
    "1.5",
    "-2",
    "1e3",
    "1E3",
    " 5 ",
    "5 ",
    "1_000",
    "nan",
    "NaN",
    "-nan",
    "inf",
    "-inf",
    "Infinity",
    "",
    "NotApplicable",
    "1,000",
    "0x10",
    "+3",
    ".5",
    "5.",
    "1e400",
    "-0",
    "123.456",
    "-987.65",
    "42",
)


def _row(
    *,
    role_values: dict[str, str],
    time_period: str | None,
    value: str,
    unit: str | None = None,
    measurement_method: str | None = None,
    provenance: str | None = None,
    facet_id: str | None = None,
) -> SdmxObservation:
    return SdmxObservation(
        variable=_STAT_VAR,
        role_values=role_values,
        unit=unit,
        measurement_method=measurement_method,
        observation_period=None,
        provenance=provenance,
        time_period=time_period,
        value=value,
        scaling_factor=None,
        facet_id=facet_id,
    )


def _table(rows: tuple[SdmxObservation, ...]) -> pa.Table:
    return table_from_observations(rows, roles=_ROLES)


# Written independently of the production code.


def _reference_has_observed_value(row: SdmxObservation) -> bool:
    if row.value == "":
        return False
    try:
        float(row.value)
    except ValueError:
        return False
    return True


def _reference_leading_year(time_period: str | None) -> int | None:
    if time_period is None:
        return None
    try:
        return int(time_period[:4])
    except ValueError:
        return None


def _reference_row_in_window(row: SdmxObservation, window: RequestedWindow) -> bool:
    year = _reference_leading_year(row.time_period)
    if year is None:
        return True
    if window.start_year is not None and year < window.start_year:
        return False
    return not (window.end_year is not None and year > window.end_year)


_AXIS_FIELD = {
    "provenance": "provenance",
    "measurementMethod": "measurement_method",
    "unit": "unit",
}


def _reference_row_matches_selections(
    row: SdmxObservation, selections: Mapping[str, FacetSelection]
) -> bool:
    return all(
        getattr(row, _AXIS_FIELD[axis]) == selection.ref for axis, selection in selections.items()
    )


def _reference_coverage(
    rows: Sequence[SdmxObservation],
    *,
    declared_roles: Sequence[str],
    applied_window: AppliedWindow | None,
) -> Coverage:
    dimensions: list[dict[str, object]] = []
    entity_refs: dict[str, frozenset[str | int]] = {}
    for role in declared_roles:
        distinct_entities = {row.role_values[role] for row in rows if role in row.role_values}
        dimensions.append({"label": role, "count": len(distinct_entities)})
        entity_refs[role] = frozenset(distinct_entities)
    distinct_years = {
        year for row in rows if (year := _reference_leading_year(row.time_period)) is not None
    }
    dimensions.append({"label": "years", "count": len(distinct_years)})
    entity_refs["years"] = frozenset(distinct_years)
    window_entry = applied_window.as_trace_entry() if applied_window is not None else None
    return Coverage(
        rows=len(rows),
        dimensions=tuple(dimensions),
        window=window_entry,
        entity_refs=entity_refs,
    )


def _reference_served_entities_by_role(rows: Sequence[SdmxObservation]) -> dict[str, set[str]]:
    served: dict[str, set[str]] = {}
    for row in rows:
        for role, value in row.role_values.items():
            served.setdefault(role, set()).add(value)
    return served


def _reference_served_year_bounds(rows: Sequence[SdmxObservation]) -> tuple[int, int] | None:
    years = [year for row in rows if (year := leading_year(row.time_period)) is not None]
    if not years:
        return None
    return min(years), max(years)


def _float_or_none(raw: str) -> float | None:
    try:
        return float(raw)
    except ValueError:
        return None


def _assert_float_equal(actual: float | None, expected: float | None) -> None:
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    if math.isnan(expected):
        assert math.isnan(actual)
        return
    assert actual == expected


def test_observed_values_matches_float_over_the_full_corpus():
    values = pa.array(_VALUE_CORPUS, type=pa.string())
    result = columnar.observed_values(values).to_pylist()

    for raw, actual in zip(_VALUE_CORPUS, result, strict=True):
        _assert_float_equal(actual, _float_or_none(raw))


def test_observed_values_specific_edge_cases():
    cases = {
        " 5 ": 5.0,
        "1_000": 1000.0,
        "nan": math.nan,
        "inf": math.inf,
        "": None,
        "1,000": None,
    }
    values = pa.array(list(cases.keys()), type=pa.string())
    result = columnar.observed_values(values).to_pylist()

    for expected, actual in zip(cases.values(), result, strict=True):
        _assert_float_equal(actual, expected)


def test_observed_mask_matches_the_observed_value_rule():
    rows = tuple(
        _row(role_values={"recipient": "country/TGO"}, time_period="2015", value=raw)
        for raw in _VALUE_CORPUS
    )
    table = _table(rows)

    mask = columnar.observed_mask(table).to_pylist()
    expected = [_reference_has_observed_value(row) for row in rows]

    assert mask == expected


def test_leading_years_matches_leading_year_on_odd_strings():
    periods = ("2015", "2015-12", "2015-12-25", "20a5", "", "0001", "9999", "abcd", "2015x")
    table = _table(
        tuple(
            _row(role_values={"recipient": "country/TGO"}, time_period=p, value="1")
            for p in periods
        )
    )

    years = columnar.leading_years(table).to_pylist()
    expected = [leading_year(p) for p in periods]

    assert years == expected


def test_latest_rows_keeps_every_row_tied_at_the_latest_period():
    tied_a = _row(role_values={"recipient": "country/TGO"}, time_period="2020", value="1")
    tied_b = _row(role_values={"recipient": "country/USA"}, time_period="2020", value="2")
    earlier = _row(role_values={"recipient": "country/KEN"}, time_period="2019", value="3")
    rows = (earlier, tied_a, tied_b)

    result = columnar.latest_rows(_table(rows))
    oracle = _row_oracle.latest_rows(rows)

    assert result.equals(_table(oracle))
    assert result.num_rows == 2


@pytest.mark.parametrize(
    ("year", "kept", "served"),
    [
        pytest.param(None, ["2020", "2020"], ["2020", "2020"], id="no-year-elected"),
        pytest.param(2019, ["2019", "2020", "2020"], ["2019"], id="an-earlier-year"),
        pytest.param(2020, ["2020", "2020"], ["2020", "2020"], id="the-newest-year"),
        pytest.param(2018, ["2020", "2020"], ["2020", "2020"], id="a-year-no-row-holds"),
    ],
)
def test_latest_rows_keep_the_elected_year_beside_the_latest_period(
    year: int | None, kept: list[str], served: list[str]
):
    """A StatVar that elected 2019 keeps that row beside the newest ones, and serves it alone."""
    rows = (
        _row(role_values={"recipient": "country/KEN"}, time_period="2019", value="3"),
        _row(role_values={"recipient": "country/TGO"}, time_period="2020", value="1"),
        _row(role_values={"recipient": "country/USA"}, time_period="2020", value="2"),
    )

    beside = columnar.latest_rows(_table(rows), year=year)

    assert beside["TIME_PERIOD"].to_pylist() == kept
    assert columnar.elected_rows(beside, year=year)["TIME_PERIOD"].to_pylist() == served


@pytest.mark.parametrize(
    ("pinned", "served"), [(None, ["2020-02"]), ("2020-01", ["2020-01"])], ids=["newest", "pinned"]
)
def test_each_latest_reducer_serves_a_pinned_period_of_its_year(
    pinned: str | None, served: list[str]
):
    rows = tuple(
        _row(role_values={"recipient": "country/TGO"}, time_period=period, value="1")
        for period in ("2019-12", "2020-01", "2020-02")
    )

    beside = columnar.latest_rows(_table(rows), year=2020, pinned=pinned)

    assert (
        columnar.elected_rows(beside, year=2020, pinned=pinned)["TIME_PERIOD"].to_pylist() == served
    )
    assert (
        columnar.family_rows(_table(rows), year=2020, pinned=pinned)["TIME_PERIOD"].to_pylist()
        == served
    )


def test_year_mask_keeps_the_rows_of_one_year():
    rows = tuple(
        _row(role_values={"recipient": "country/TGO"}, time_period=period, value="1")
        for period in ("2019", "2020-06", None, "20a5", "2020")
    )

    assert columnar.year_mask(_table(rows), year=2020).to_pylist() == [
        False,
        True,
        False,
        False,
        True,
    ]


def test_latest_rows_all_unparseable_input_is_empty():
    rows = (
        _row(role_values={"recipient": "country/TGO"}, time_period="20a5", value="1"),
        _row(role_values={"recipient": "country/USA"}, time_period=None, value="2"),
        _row(role_values={"recipient": "country/KEN"}, time_period="", value="3"),
    )

    result = columnar.latest_rows(_table(rows))
    oracle = _row_oracle.latest_rows(rows)

    assert oracle == ()
    assert result.num_rows == 0
    assert result.schema == _table(rows).schema


def test_latest_rows_empty_table_is_empty():
    empty_table = _table(())
    result = columnar.latest_rows(empty_table)
    assert result.num_rows == 0
    assert result.schema == empty_table.schema


def _selection(*, axis: str, ref: str | None) -> FacetSelection:
    return FacetSelection(
        axis=axis,
        ref=ref,
        basis="bound",
        default_policy=None,
        default_policy_version=None,
        selection_reason=None,
        dispatch_facet_id="facet1",
    )


def test_selection_mask_none_ref_matches_a_null_cell_only():
    row_with_provenance = _row(
        role_values={"recipient": "country/TGO"},
        time_period="2015",
        value="1",
        provenance="dc/base",
    )
    row_without_provenance = _row(
        role_values={"recipient": "country/USA"},
        time_period="2015",
        value="1",
        provenance=None,
    )
    rows = (row_with_provenance, row_without_provenance)
    selections = {"provenance": _selection(axis="provenance", ref=None)}

    mask = columnar.selection_mask(_table(rows), selections=selections).to_pylist()
    expected = [_reference_row_matches_selections(row, selections) for row in rows]

    assert mask == [False, True]
    assert mask == expected


def test_selection_mask_no_axes_matches_every_row():
    rows = (
        _row(role_values={"recipient": "country/TGO"}, time_period="2015", value="1"),
        _row(role_values={"recipient": "country/USA"}, time_period="2016", value="2"),
    )

    mask = columnar.selection_mask(_table(rows), selections={}).to_pylist()

    assert mask == [True, True]


def _continued(**overrides: object) -> FacetSelection:
    return replace(
        _selection(axis="measurementMethod", ref=None), continued_by="Estimated", **overrides
    )


def _gdp(place: str, year: str, method: str | None) -> SdmxObservation:
    return _row(
        role_values={"recipient": place},
        time_period=year,
        value="1",
        measurement_method=method,
        provenance="provenance/IMFWorldEconomicOutlook",
    )


def test_selection_mask_admits_the_continuing_method_beside_the_ref():
    rows = (
        _gdp("country/KEN", "2024", None),
        _gdp("country/KEN", "2025", "Estimated"),
        _gdp("country/KEN", "2025", "Modelled"),
    )

    mask = columnar.selection_mask(_table(rows), selections={"measurementMethod": _continued()})

    assert mask.to_pylist() == [True, True, False]


@pytest.mark.parametrize(
    ("rows", "kept"),
    [
        # Each place's estimates serve only the years after its reported series ends.
        pytest.param(
            (
                _gdp("country/KEN", "2024", None),
                _gdp("country/KEN", "2025", "Estimated"),
                _gdp("country/FRA", "2025", None),
                _gdp("country/FRA", "2025", "Estimated"),
                _gdp("country/FRA", "2026", "Estimated"),
            ),
            [True, True, True, False, True],
            id="reported-wins-a-year-both-hold",
        ),
        # An estimate before the reported series' last year fills no gap in it.
        pytest.param(
            (
                _gdp("country/KEN", "2020", None),
                _gdp("country/KEN", "2021", "Estimated"),
                _gdp("country/KEN", "2022", None),
                _gdp("country/KEN", "2023", "Estimated"),
            ),
            [True, False, True, True],
            id="no-estimate-inside-the-reported-span",
        ),
        pytest.param(
            (_gdp("country/KEN", "2025", "Estimated"), _gdp("country/KEN", "2026", "Estimated")),
            [True, True],
            id="estimates-only",
        ),
    ],
)
def test_continuation_mask_keeps_estimates_past_each_series_reported_end(rows, kept):
    table = _table(rows)

    assert (
        columnar.continuation_mask(
            table, selections={"measurementMethod": _continued()}
        ).to_pylist()
        == kept
    )
    plain = {"measurementMethod": _selection(axis="measurementMethod", ref=None)}
    assert columnar.continuation_mask(table, selections=plain).to_pylist() == [True] * len(rows)


def test_split_by_variable_routes_prefixed_and_bare_forms_and_drops_unknown():
    batch = pa.RecordBatch.from_pydict(
        {"variableMeasured": ["dcid:Count_Person", "Count_Person", "Other_Var", "GDP"]}
    )

    result = columnar.split_by_variable(batch, index_by_bare_stat_var={"Count_Person": 0, "GDP": 1})

    assert result[0].to_pydict() == {"variableMeasured": ["dcid:Count_Person", "Count_Person"]}
    assert result[1].to_pydict() == {"variableMeasured": ["GDP"]}


def test_split_by_variable_empty_mapping_yields_no_entries():
    batch = pa.RecordBatch.from_pydict({"variableMeasured": ["Count_Person"]})

    assert columnar.split_by_variable(batch, index_by_bare_stat_var={}) == {}


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param((), id="empty-table"),
        pytest.param(
            (
                _row(role_values={"recipient": "country/TGO"}, time_period=None, value="1"),
                _row(role_values={"recipient": "country/USA"}, time_period="", value="2"),
                _row(role_values={"recipient": "country/KEN"}, time_period="n/a", value="3"),
            ),
            id="null-or-unparseable-periods",
        ),
    ],
)
def test_served_year_bounds_is_none_without_parseable_periods(
    rows: tuple[SdmxObservation, ...],
):
    assert columnar.served_year_bounds(_table(rows)) is None


def test_served_year_bounds_mixed_table_skips_nulls_and_unparseable():
    rows = (
        _row(role_values={"recipient": "country/TGO"}, time_period="2015", value="1"),
        _row(role_values={"recipient": "country/USA"}, time_period="2020-Q1", value="2"),
        _row(role_values={"recipient": "country/KEN"}, time_period="", value="3"),
        _row(role_values={"recipient": "country/TGO"}, time_period=None, value="4"),
        _row(role_values={"recipient": "country/USA"}, time_period="2018", value="5"),
    )

    assert columnar.served_year_bounds(_table(rows)) == (2015, 2020)


def test_coverage_carries_entity_ref_sets_alongside_the_counts():
    rows = (
        _row(role_values={"recipient": "country/TGO"}, time_period="2015", value="1"),
        _row(role_values={"recipient": "country/USA"}, time_period="2015", value="2"),
        _row(role_values={"recipient": "country/TGO"}, time_period="2016", value="3"),
    )

    result = columnar.coverage(_table(rows), declared_roles=_ROLES, applied_window=None)

    assert result.entity_refs["recipient"] == frozenset({"country/TGO", "country/USA"})
    assert result.entity_refs["years"] == frozenset({2015, 2016})
    dims_by_label = {dim["label"]: dim["count"] for dim in result.dimensions}
    assert dims_by_label["recipient"] == len(result.entity_refs["recipient"])
    assert dims_by_label["years"] == len(result.entity_refs["years"])


def test_coverage_uses_arrow_deduplication_at_the_row_ceiling():
    row_count = 250_000
    string_type = pa.string()
    table = pa.table(
        {
            "recipient": pa.concat_arrays(
                [
                    pa.repeat(pa.scalar("country/TGO", type=string_type), 125_000),
                    pa.repeat(pa.scalar("country/USA", type=string_type), 100_000),
                    pa.repeat(pa.scalar(None, type=string_type), 25_000),
                ]
            ),
            "TIME_PERIOD": pa.concat_arrays(
                [
                    pa.repeat(pa.scalar("2015", type=string_type), 100_000),
                    pa.repeat(pa.scalar("2016-06", type=string_type), 100_000),
                    pa.repeat(pa.scalar("unparseable", type=string_type), 25_000),
                    pa.repeat(pa.scalar(None, type=string_type), 25_000),
                ]
            ),
        }
    )

    result = columnar.coverage(table, declared_roles=_ROLES, applied_window=None)

    assert result == Coverage(
        rows=row_count,
        dimensions=(
            {"label": "recipient", "count": 2},
            {"label": "years", "count": 2},
        ),
        window=None,
        entity_refs={
            "recipient": frozenset({"country/TGO", "country/USA"}),
            "years": frozenset({2015, 2016}),
        },
    )


_ENTITIES = ("country/TGO", "country/USA", "country/KEN")
_PERIODS = (None, "", "20a5", "2015", "2015-12", "2015-12-25", "2016", "2016-06")
_UNITS: tuple[str | None, ...] = (None, "USD", "KES")
_METHODS: tuple[str | None, ...] = (None, "GrantEquivalent", "Census")
_PROVENANCES: tuple[str | None, ...] = (None, "OECD_DAC2A", "dc/base")


def _random_row(rng: random.Random) -> SdmxObservation:
    role_values = {}
    # A role cell is bound or omitted, as `_parse_row` leaves an absent column.
    if rng.random() < 0.85:
        role_values["recipient"] = rng.choice(_ENTITIES)
    if rng.random() < 0.3:
        # An undeclared role gets no table column; both paths must ignore it.
        role_values["donor"] = rng.choice(_ENTITIES)
    return _row(
        role_values=role_values,
        time_period=rng.choice(_PERIODS),
        value=rng.choice(_VALUE_CORPUS),
        unit=rng.choice(_UNITS),
        measurement_method=rng.choice(_METHODS),
        provenance=rng.choice(_PROVENANCES),
        facet_id=rng.choice((None, "f1", "f2")),
    )


def _random_selections(rng: random.Random, rows: tuple[SdmxObservation, ...]) -> dict:
    axis_by_field = {
        "provenance": "provenance",
        "measurementMethod": "measurement_method",
        "unit": "unit",
    }
    selections = {}
    for axis, field in axis_by_field.items():
        if rng.random() < 0.5:
            continue
        if rows and rng.random() < 0.5:
            ref = getattr(rng.choice(rows), field)
        else:
            ref = rng.choice((None, "no-such-value"))
        selections[axis] = _selection(axis=axis, ref=ref)
    return selections


def test_differential_against_reference_implementations():
    rng = random.Random(20260904)
    for _ in range(200):
        rows = tuple(_random_row(rng) for _ in range(rng.randint(0, 12)))
        table = _table(rows)

        observed = columnar.observed_mask(table).to_pylist()
        assert observed == [_reference_has_observed_value(row) for row in rows]

        start_year = rng.choice((None, 2014, 2015, 2016))
        end_year = rng.choice((None, 2015, 2016, 2017))
        window = RequestedWindow(kind="range", start_year=start_year, end_year=end_year)
        range_mask = columnar.range_window_mask(table, window=window).to_pylist()
        assert range_mask == [_reference_row_in_window(row, window) for row in rows]

        assert columnar.served_year_bounds(table) == _reference_served_year_bounds(rows)

        latest_table = columnar.latest_rows(table)
        latest_oracle = _row_oracle.latest_rows(rows)
        assert latest_table.equals(_table(latest_oracle))

        year = rng.choice((2014, 2015, 2016, 2017))
        beside = columnar.latest_rows(table, year=year)
        elected_oracle = _row_oracle.latest_rows(rows, year=year)
        assert columnar.elected_rows(beside, year=year).equals(_table(elected_oracle))
        assert columnar.elected_rows(beside, year=None).equals(beside)
        assert {*latest_table["TIME_PERIOD"].to_pylist()} <= {*beside["TIME_PERIOD"].to_pylist()}

        selections = _random_selections(rng, rows)
        selection_mask = columnar.selection_mask(table, selections=selections).to_pylist()
        assert selection_mask == [
            _reference_row_matches_selections(row, selections) for row in rows
        ]

        applied_window = AppliedWindow(
            kind="range", start_year=start_year, end_year=end_year, origin="query"
        )
        coverage = columnar.coverage(table, declared_roles=_ROLES, applied_window=applied_window)
        coverage_reference = _reference_coverage(
            rows, declared_roles=_ROLES, applied_window=applied_window
        )
        assert coverage == coverage_reference

        # The table has only declared-role columns, so the reference is narrowed to `_ROLES`.
        served = columnar.served_entities_by_role(table, roles=_ROLES)
        served_reference = _reference_served_entities_by_role(rows)
        served_reference = {
            role: served_reference[role] for role in _ROLES if role in served_reference
        }
        assert served == served_reference


def test_admission_mask_keeps_a_row_only_where_its_facet_was_admitted_at_its_place():
    cells = [
        {"observationAbout": "country/P1", "facetId": "fB"},
        {"observationAbout": "country/P2", "facetId": "fB"},
        {"observationAbout": "country/P2", "facetId": "fD"},
    ]
    table = table_from_cells(cells, roles=("observationAbout",))
    admission = PlaceAdmission(places_by_facet={"fB": frozenset({"country/P2"})})

    mask = columnar.admission_mask(table, admission=admission)

    assert mask.to_pylist() == [False, True, False]


class _CountedPairs(dict[str, frozenset[tuple[str, str]]]):
    lookups = 0

    def get(self, key, default=None):
        self.lookups += 1
        return super().get(key, default)


@pytest.mark.parametrize(
    ("role_names", "admitted_pair"),
    [
        pytest.param(
            RoleNames(donor="donor", recipient="recipient"),
            ("country/NOR", "country/KEN"),
            id="both",
        ),
        pytest.param(
            RoleNames(donor=None, recipient="recipient"), ("", "country/KEN"), id="recipient"
        ),
        pytest.param(RoleNames(donor="donor", recipient=None), ("country/NOR", ""), id="donor"),
    ],
)
def test_scoped_coverage_admission_keeps_only_its_facets_admitted_role_pairs(
    role_names, admitted_pair
):
    """A shared facet id must not let a source-scoped flow serve another source's pair."""
    cells = [
        {"facetId": "f-source-b", "donor": "country/NOR", "recipient": "country/KEN"},
        {"facetId": "f-source-b", "donor": "country/USA", "recipient": "country/UGA"},
        {"facetId": "f-source-a", "donor": "country/NOR", "recipient": "country/KEN"},
    ]
    table = table_from_cells(
        [{role: cell[role] for role in ("facetId", *role_names.declared)} for cell in cells * 3],
        roles=role_names.declared,
    )
    pairs = _CountedPairs({"f-source-b": frozenset({admitted_pair})})
    admission = CoverageAdmission(pairs_by_facet=pairs, role_names=role_names)

    mask = columnar.admission_mask(table, admission=admission)

    assert mask.to_pylist() == [True, False, False] * 3
    assert pairs.lookups == 3


def test_scoped_two_role_coverage_admission_refuses_a_missing_declared_role_column():
    """A stale two-role admission cannot treat a recipient-only SDMX response as admitted."""
    table = table_from_cells(
        [{"facetId": "f-source-b", "recipient": "country/KEN"}],
        roles=("recipient",),
    )
    admission = CoverageAdmission(
        pairs_by_facet={"f-source-b": frozenset({("country/NOR", "country/KEN")})},
        role_names=RoleNames(donor="donor", recipient="recipient"),
    )

    with pytest.raises(SdmxResponseError, match="without donor"):
        columnar.admission_mask(table, admission=admission)


@pytest.mark.parametrize(
    ("missing", "cell"),
    [
        # The parser fills an absent `facetId` column with nulls.
        ("facetId", {"observationAbout": "country/P2", "facetId": None}),
        # The parser maps a `NotApplicable` place to null.
        ("observationAbout", {"observationAbout": None, "facetId": "fB"}),
    ],
)
def test_admission_mask_refuses_a_row_it_cannot_check(missing: str, cell: Mapping[str, str | None]):
    cells = [{"observationAbout": "country/P2", "facetId": "fB"}, cell]
    table = table_from_cells(cells, roles=("observationAbout",))
    admission = PlaceAdmission(places_by_facet={"fB": frozenset({"country/P2"})})

    with pytest.raises(SdmxResponseError, match=f"1 of 2 SDMX rows carry no {missing}"):
        columnar.admission_mask(table, admission=admission)


@pytest.mark.parametrize(
    ("admission", "expected"),
    [
        # Place admission refuses a row naming no facet or no place.
        pytest.param(
            PlaceAdmission(places_by_facet={"fA": frozenset({"country/KEN"})}),
            ["2019", "2020", "2021", "2022"],
            id="place",
        ),
        # Coverage admission keeps a row naming no facet and drops one naming another facet.
        pytest.param(CoverageAdmission(), ["2019", "2020", "2021"], id="coverage"),
    ],
)
def test_dispatched_rows_keeps_a_members_own_facets_and_rows_its_mask_refuses(admission, expected):
    # A group chunk fetches the union of its members' facet ids, so another member's facet must not
    # serve.
    batch = pa.RecordBatch.from_pydict(
        {
            "facetId": ["fA", "fQ", None, "fA", "fQ"],
            "observationAbout": ["country/KEN", "country/KEN", "country/KEN", "country/KEN", None],
            "TIME_PERIOD": ["2019", "2019-01", "2020", "2021", "2022"],
        }
    )

    kept = columnar.dispatched_rows(batch, facet_ids=("fA",), admission=admission)

    assert kept.column("TIME_PERIOD").to_pylist() == expected
