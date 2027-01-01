from __future__ import annotations

import gc
import importlib
import logging
import pkgutil
import tracemalloc
import weakref
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

import dfo_data_tools.indexes.series_coverage.index as coverage_index_module
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.series_coverage.coverage_types import (
    BoundRoles,
    Estimate,
    MissingYear,
    SeriesSelection,
    ServedExtent,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex, ProvenanceShape
from dfo_data_tools.indexes.series_coverage.kernels import key_codes
from dfo_data_tools.indexes.series_coverage.kernels.row_masks import (
    excluded_row_mask,
)
from dfo_data_tools.indexes.series_coverage.reads import held_cut
from dfo_data_tools.indexes.series_coverage.reads.latest import (
    FamilyLatest,
    LatestRead,
    elected_year,
    series_keys,
)
from dfo_data_tools.indexes.series_coverage.reads.pair_rows import (
    PairRows,
)
from dfo_data_tools.indexes.series_coverage.reads.series_years import (
    KeptFacets,
)
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames, YearHorizon
from tests._group_order import reverse_group_by
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    dev_provenance_nodes,
    documenting,
)
from tests.data_tools.indexes.series_coverage.support import (
    BUILD_EPOCH_YEAR,
    COVERAGE_SLICE_BUILD,
    DEU,
    ETH,
    FACET_ACTUALS,
    FACET_PROJECTED,
    FRA,
    KEN,
    ROLE_NAMES,
    ROWS,
    UNICEF,
    V1,
    V2,
    V4,
    V5,
    build_test_index,
    coverage_table,
    slice_index,
    with_repeated_dictionaries,
)

CRS_PROVENANCE = "provenance/OECDCreditorReportingSystem"


@pytest.fixture
def index() -> CoverageIndex:
    return build_test_index()


# Built straight from rows, for row shapes the shared fixture does not have.
WINDOW_SV = "FixtureStatVar_WindowTestFacet"
WINDOW_FACET = "window-test-facet"
_WINDOW_ROLE_NAMES = {
    WINDOW_SV: RoleNames(donor="financingProvider", recipient="financingRecipient")
}


def _window_index(rows: list[tuple[str, str, str, str, list[int]]]) -> CoverageIndex:
    table, horizon = coverage_table(rows)
    return CoverageIndex(table, _WINDOW_ROLE_NAMES, horizon=horizon)


@pytest.mark.parametrize("donors", ["dictionary", "dictionary_with_null", "plain"])
def test_excluded_rows_read_the_same_from_every_role_column_encoding(donors: str) -> None:
    """A one-chunk dictionary column is read by its dictionary, any other row by row."""
    other = "FixtureStatVar_OtherFlow"
    table, horizon = coverage_table(
        [
            (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020]),
            (WINDOW_SV, WINDOW_FACET, DEU, KEN, [2020]),
            (other, WINDOW_FACET, FRA, KEN, [2020]),
            (other, WINDOW_FACET, DEU, ETH, [2020]),
        ]
    )
    idx = CoverageIndex(
        table, {**_WINDOW_ROLE_NAMES, other: _WINDOW_ROLE_NAMES[WINDOW_SV]}, horizon=horizon
    )
    rows = idx._rows.table.combine_chunks()
    column = cast("pa.DictionaryArray", rows["donor"].chunk(0))
    if donors == "dictionary_with_null":
        first = rows["variable"].to_pylist().index(WINDOW_SV)
        nulls = pa.array(
            [i == first and donor == FRA for i, donor in enumerate(column.to_pylist())]
        )
        indices = pc.if_else(nulls, pa.scalar(None, column.indices.type), column.indices)
        column = pa.DictionaryArray.from_arrays(indices, column.dictionary)
    encoded = column if donors != "plain" else column.cast(pa.string())
    rows = rows.set_column(rows.schema.get_field_index("donor"), "donor", encoded)
    excluded = [(WINDOW_SV, "donor", FRA), (other, "donor", DEU), ("Unknown_Flow", "donor", FRA)]

    expected = [
        (variable, "donor", donor) in excluded
        for variable, donor in zip(
            rows["variable"].to_pylist(), rows["donor"].to_pylist(), strict=True
        )
    ]
    assert expected.count(True) == (1 if donors == "dictionary_with_null" else 2)
    assert (
        excluded_row_mask(rows, excluded, variable_codes=idx._rows.variable_codes).tolist()
        == expected
    )


def test_filter_candidates_windowed_to_a_year_with_no_data_reports_nothing() -> None:
    idx = _window_index([(WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020, 2021, 2022, 2023, 2024])])
    result = idx.filter_candidates(
        variables=[WINDOW_SV],
        bound={"recipient": frozenset({KEN})},
        first_year=2015,
        last_year=2015,
    )
    assert result == []


def test_filter_candidates_windowed_to_a_year_with_data_reports_the_exact_count() -> None:
    idx = _window_index([(WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020, 2021, 2022, 2023, 2024])])
    [coverage] = idx.filter_candidates(
        variables=[WINDOW_SV],
        bound={"recipient": frozenset({KEN})},
        first_year=2022,
        last_year=2022,
    )
    [facet] = coverage.facets
    assert facet.n_obs == 1
    assert facet.year_counts == {2022: 1}


def test_filter_candidates_windowed_count_sums_across_rows_sharing_a_facet() -> None:
    # The windowed count sums both rows that share the `facet_id`.
    idx = _window_index(
        [
            (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020, 2021, 2022]),
            (WINDOW_SV, WINDOW_FACET, DEU, KEN, [2021, 2022, 2023]),
        ]
    )
    [coverage] = idx.filter_candidates(
        variables=[WINDOW_SV],
        bound={"recipient": frozenset({KEN})},
        first_year=2021,
        last_year=2022,
    )
    [facet] = coverage.facets
    assert facet.year_counts == {2021: 2, 2022: 2}
    assert facet.n_obs == 4


def test_filter_candidates_clamps_a_window_starting_before_epoch_year() -> None:
    # The window starts before the 1960 epoch and still overlaps the row's years.
    idx = _window_index([(WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020, 2021, 2022])])
    [coverage] = idx.filter_candidates(
        variables=[WINDOW_SV],
        bound={"recipient": frozenset({KEN})},
        first_year=1900,
        last_year=2021,
    )
    [facet] = coverage.facets
    assert facet.year_counts == {2020: 1, 2021: 1}


def test_filter_candidates_clamps_a_window_ending_after_the_representable_range() -> None:
    # A one-word horizon ends at 2023, before the window does.
    idx = _window_index([(WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020, 2021, 2022])])
    [coverage] = idx.filter_candidates(
        variables=[WINDOW_SV],
        bound={"recipient": frozenset({KEN})},
        first_year=2021,
        last_year=3000,
    )
    [facet] = coverage.facets
    assert facet.year_counts == {2021: 1, 2022: 1}


def test_filter_candidates_a_window_entirely_outside_the_representable_range_is_empty() -> None:
    # Both years precede the epoch, so clamping leaves first_year > last_year.
    idx = _window_index([(WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020, 2021, 2022])])
    result = idx.filter_candidates(
        variables=[WINDOW_SV],
        bound={"recipient": frozenset({KEN})},
        first_year=1900,
        last_year=1950,
    )
    assert result == []


def test_filter_candidates_omits_a_variable_with_no_surviving_rows(index) -> None:
    result = index.filter_candidates(variables=[V1, V4], bound={"recipient": frozenset({KEN})})
    variables = {v.variable for v in result}
    assert variables == {V1}


def test_filter_candidates_rolls_up_facets_per_variable(index) -> None:
    # FACET_ACTUALS: FRA 2018-22 (5 obs) and DEU 2020-22 (3 obs), so 8 over 2018-2022.
    # FACET_PROJECTED: 2023, 1 obs.
    [coverage] = index.filter_candidates(variables=[V1], bound={"recipient": frozenset({KEN})})
    assert coverage.variable == V1
    by_facet = {f.facet_id: f for f in coverage.facets}
    assert by_facet[FACET_ACTUALS].n_obs == 8
    assert by_facet[FACET_ACTUALS].first_year == 2018
    assert by_facet[FACET_ACTUALS].last_year == 2022
    assert by_facet[FACET_PROJECTED].n_obs == 1
    assert by_facet[FACET_PROJECTED].first_year == 2023
    assert coverage.n_obs == 9
    assert coverage.first_year == 2018
    assert coverage.last_year == 2023


def test_filter_candidates_donor_binding_narrows_rows(index) -> None:
    result = index.filter_candidates(
        variables=[V1], bound={"donor": frozenset({DEU}), "recipient": frozenset({KEN})}
    )
    [coverage] = result
    assert coverage.n_obs == 3  # DEU/KEN/FACET_ACTUALS 2020-2022 only
    assert coverage.first_year == 2020
    assert coverage.last_year == 2022


def test_filter_candidates_empty_bound_set_matches_nothing(index) -> None:
    result = index.filter_candidates(variables=[V1], bound={"donor": frozenset()})
    assert result == []


def test_filter_candidates_windowed_excludes_variables_with_no_data_in_window(index) -> None:
    # V2/FRA/KEN spans 2018-2022; UNICEF/ZWE spans 2005.
    result = index.filter_candidates(
        variables=[V1, V2], bound={"recipient": frozenset({KEN})}, first_year=2025, last_year=2026
    )
    assert result == []


def test_filter_candidates_windowed_n_obs_is_exact(index) -> None:
    # Windowed to 2020-2021: two years from FRA/KEN and two from DEU/KEN.
    [coverage] = index.filter_candidates(
        variables=[V1], bound={"recipient": frozenset({KEN})}, first_year=2020, last_year=2021
    )
    by_facet = {f.facet_id: f for f in coverage.facets}
    assert by_facet[FACET_ACTUALS].n_obs == 4  # 2 years x 2 donor rows
    assert by_facet[FACET_ACTUALS].first_year == 2020
    assert by_facet[FACET_ACTUALS].last_year == 2021
    assert FACET_PROJECTED not in by_facet  # its only year, 2023, is outside the window
    assert by_facet[FACET_ACTUALS].year_counts == {2020: 2, 2021: 2}


def _pair_map(rows: PairRows, **window: int) -> dict[tuple[str, str, str, str], int]:
    return {
        (group.variable, group.facet_id, donor, recipient): n_obs
        for group in rows.groups()
        for donor, recipient, n_obs in rows.pairs(
            variable=group.variable, facet_id=group.facet_id, **window
        )
    }


def test_pair_rows_returns_real_donor_recipient_pairs(index) -> None:
    # No row exists for (DEU,ETH) or (FRA,ZWE).
    assert _pair_map(index.pair_rows(variables=[V1])) == {
        (V1, FACET_ACTUALS, FRA, KEN): 5,
        (V1, FACET_PROJECTED, FRA, KEN): 1,
        (V1, FACET_ACTUALS, DEU, KEN): 3,
        (V1, FACET_ACTUALS, FRA, ETH): 2,
    }


def test_pair_rows_groups_summarise_each_variable_and_facet(index) -> None:
    groups = {(g.variable, g.facet_id): g for g in index.pair_rows(variables=[V1]).groups()}
    assert groups.keys() == {(V1, FACET_ACTUALS), (V1, FACET_PROJECTED)}
    actuals = groups[(V1, FACET_ACTUALS)]
    assert actuals.pair_count == 3
    assert actuals.last_year == 2022
    assert actuals.donors == {FRA, DEU}
    assert actuals.recipients == {KEN, ETH}
    projected = groups[(V1, FACET_PROJECTED)]
    assert (projected.pair_count, projected.donors, projected.recipients) == (1, {FRA}, {KEN})


def test_pair_rows_windowed_n_obs_is_exact(index) -> None:
    # (FRA,KEN) actuals narrow to 2 years and projected (2023) drop out; (DEU,KEN) keeps both;
    # (FRA,ETH) narrows to 2020 alone.
    rows = index.pair_rows(variables=[V1], first_year=2020, last_year=2021)
    assert _pair_map(rows) == {
        (V1, FACET_ACTUALS, FRA, KEN): 2,
        (V1, FACET_ACTUALS, DEU, KEN): 2,
        (V1, FACET_ACTUALS, FRA, ETH): 1,
    }
    assert rows.n_obs(variable=V1, facet_id=FACET_ACTUALS) == 5


def test_pair_rows_counts_a_narrower_window_without_dropping_rows(index) -> None:
    # 2021 alone: (FRA,ETH) has no 2021 observation but is still listed.
    rows = index.pair_rows(variables=[V1])
    pairs = rows.pairs(variable=V1, facet_id=FACET_ACTUALS, first_year=2021, last_year=2021)
    assert sorted(pairs) == [(DEU, KEN, 1), (FRA, ETH, 0), (FRA, KEN, 1)]
    assert rows.n_obs(variable=V1, facet_id=FACET_ACTUALS, first_year=2021, last_year=2021) == 2


def test_pair_rows_empty_when_nothing_survives(index) -> None:
    rows = index.pair_rows(variables=[V4])
    assert rows.num_rows == 0
    assert rows.groups() == []
    assert rows.pairs(variable=V4, facet_id=FACET_ACTUALS) == []
    assert rows.n_obs(variable=V4, facet_id=FACET_ACTUALS) == 0


def test_pair_rows_omits_variables_with_no_rows(index) -> None:
    groups = index.pair_rows(variables=[V1, V4]).groups()
    assert {g.variable for g in groups} == {V1}


def test_pair_rows_bound_keeps_the_open_axis_real_dcids(index) -> None:
    rows = index.pair_rows(variables=[V1], bound={"recipient": frozenset({KEN})})
    assert set(_pair_map(rows)) == {
        (V1, FACET_ACTUALS, FRA, KEN),
        (V1, FACET_PROJECTED, FRA, KEN),
        (V1, FACET_ACTUALS, DEU, KEN),
    }


def test_pair_rows_role_bound_to_empty_set_matches_nothing(index) -> None:
    assert index.pair_rows(variables=[V1], bound={"donor": frozenset()}).num_rows == 0


_GBR = "country/GBR"


def _grouped_then_narrowed(
    table: pa.Table, *, variables: Sequence[str], bound: BoundRoles
) -> dict[tuple[str, str, str, str], int]:
    filtered = table.filter(
        pc.is_in(table["variable"], value_set=pa.array(variables, type=pa.string()))
    )
    grouped = filtered.group_by(["donor", "recipient", "variable", "facet_id"]).aggregate(
        (("n_obs", "sum"),)
    )
    return {
        (row["variable"], row["facet_id"], row["donor"], row["recipient"]): row["n_obs_sum"]
        for row in grouped.to_pylist()
        if ("donor" not in bound or row["donor"] in bound["donor"])
        and ("recipient" not in bound or row["recipient"] in bound["recipient"])
    }


_PARITY_BOUNDS: list[BoundRoles] = [
    {},
    {"donor": frozenset({FRA})},
    {"recipient": frozenset({KEN})},
    {"donor": frozenset({FRA, _GBR}), "recipient": frozenset({KEN, ETH})},
]


@pytest.mark.parametrize("bound", _PARITY_BOUNDS, ids=["none", "donor", "recipient", "both"])
def test_pair_rows_bound_matches_grouped_then_narrowed_read(bound: BoundRoles) -> None:
    index = slice_index()
    on_disk = pq.read_table(COVERAGE_SLICE_BUILD / "coverage.parquet").cast(index.horizon.schema)
    variables = sorted(index.role_names)

    expected = _grouped_then_narrowed(on_disk, variables=variables, bound=bound)
    actual = _pair_map(index.pair_rows(variables=variables, bound=bound))

    assert expected, "the slice carries no row under this bound; the parity check is vacuous"
    assert actual == expected


@pytest.mark.parametrize(
    "window", [(None, None), (2015, 2020), (2022, None), (None, 1990)], ids=str
)
@pytest.mark.parametrize("bound", _PARITY_BOUNDS, ids=["none", "donor", "recipient", "both"])
def test_series_counts_count_each_facets_pairs_with_data_in_the_window(
    bound: BoundRoles, window: tuple[int | None, int | None]
) -> None:
    index = slice_index()
    first, last = window
    counted = 0
    variables = [*sorted(index.role_names), "TEST/NoSuchVariable"]
    counts_of = index.series_counts(
        variables=variables, bound=bound, first_year=first, last_year=last
    )
    assert list(counts_of) == variables
    for variable, counts in counts_of.items():
        pairs: dict[str, int] = {}
        rows = index.pair_rows(variables=[variable], bound=bound, first_year=first, last_year=last)
        for (_variable, facet_id, _donor, _recipient), n_obs in _pair_map(rows).items():
            if n_obs:
                pairs[facet_id] = pairs.get(facet_id, 0) + 1
        assert counts == pairs
        counted += len(counts)
    if window == (None, None):
        assert counted, "the slice carries no row under this bound; the check is vacuous"


@pytest.mark.parametrize("bound", _PARITY_BOUNDS, ids=["none", "donor", "recipient", "both"])
def test_facet_spans_state_what_filter_candidates_states_over_every_year(
    bound: BoundRoles,
) -> None:
    index = slice_index()
    variables = sorted(index.role_names)
    expected = {
        (coverage.variable, facet.facet_id): (facet.n_obs, facet.first_year, facet.last_year)
        for coverage in index.filter_candidates(variables=variables, bound=bound)
        for facet in coverage.facets
    }

    spans = index.facet_spans(variables=variables, bound=bound)

    assert expected, "the slice carries no row under this bound; the parity check is vacuous"
    assert {
        key: (span.n_obs, span.first_year, span.last_year) for key, span in spans.items()
    } == expected
    assert index.facet_spans(variables=["TEST/NoSuchVariable"], bound=bound) == {}


@pytest.mark.parametrize("bound", _PARITY_BOUNDS[1:], ids=["donor", "recipient", "both"])
def test_pair_rows_windowed_bound_matches_the_narrowed_unbound_read(bound: BoundRoles) -> None:
    index = slice_index()
    variables = sorted(index.role_names)
    unbound = _pair_map(index.pair_rows(variables=variables, first_year=2015, last_year=2020))
    expected = {
        key: n_obs
        for key, n_obs in unbound.items()
        if all(key[2 if role == "donor" else 3] in dcids for role, dcids in bound.items())
    }
    actual = _pair_map(
        index.pair_rows(variables=variables, bound=bound, first_year=2015, last_year=2020)
    )

    assert expected
    assert actual == expected


# FRA->KEN spans the word boundary (2022-2025 plus 2027); DEU->KEN has data only in word 1 (2024);
# FRA->ETH only in word 0 (2017).
_BOUNDARY_ROWS = [
    (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2022, 2023, 2024, 2025, 2027]),
    (WINDOW_SV, WINDOW_FACET, DEU, KEN, [2024]),
    (WINDOW_SV, WINDOW_FACET, FRA, ETH, [2017]),
]


@pytest.fixture
def boundary_index() -> CoverageIndex:
    idx = _window_index(_BOUNDARY_ROWS)
    assert idx.horizon == YearHorizon(epoch_year=BUILD_EPOCH_YEAR, mask_words=2)
    return idx


def test_filter_candidates_windowed_across_the_word_boundary(boundary_index) -> None:
    [coverage] = boundary_index.filter_candidates(
        variables=[WINDOW_SV], first_year=2023, last_year=2024
    )
    [facet] = coverage.facets
    assert facet.year_counts == {2023: 1, 2024: 2}
    assert (facet.n_obs, facet.first_year, facet.last_year) == (3, 2023, 2024)


def test_filter_candidates_unwindowed_reads_both_words(boundary_index) -> None:
    [coverage] = boundary_index.filter_candidates(variables=[WINDOW_SV])
    assert coverage.n_obs == 7
    assert (coverage.first_year, coverage.last_year) == (2017, 2027)


def test_pair_rows_windowed_across_the_word_boundary(boundary_index) -> None:
    rows = boundary_index.pair_rows(variables=[WINDOW_SV], first_year=2023, last_year=2024)
    assert _pair_map(rows) == {
        (WINDOW_SV, WINDOW_FACET, FRA, KEN): 2,
        (WINDOW_SV, WINDOW_FACET, DEU, KEN): 1,
    }
    [group] = rows.groups()
    assert (group.pair_count, group.last_year) == (2, 2024)
    assert rows.n_obs(variable=WINDOW_SV, facet_id=WINDOW_FACET, first_year=2024) == 2


def test_pair_rows_first_and_last_year_cross_words(boundary_index) -> None:
    rows = boundary_index.pair_rows(variables=[WINDOW_SV], first_year=2023, last_year=2027)
    table = rows._table.to_pylist()
    fra_ken = next(r for r in table if r["donor"] == FRA and r["recipient"] == KEN)
    assert (fra_ken["first_year"], fra_ken["last_year"], fra_ken["n_obs"]) == (2023, 2027, 4)


def test_open_axis_windowed_to_word_one_only(boundary_index) -> None:
    assert boundary_index.open_axis(
        variables=[WINDOW_SV], axis="donor", first_year=2024, last_year=2087
    ) == {FRA, DEU}
    assert boundary_index.open_axis(
        variables=[WINDOW_SV], axis="recipient", first_year=1960, last_year=2023
    ) == {KEN, ETH}


def _grouped(table: pa.Table) -> dict[tuple[str, ...], tuple[int, int]]:
    *keys, first, last = (table[name].cast(pa.string()).to_pylist() for name in table.column_names)
    return {
        tuple(key): (int(low), int(high))
        for *key, low, high in zip(*keys, first, last, strict=True)
    }


def test_grouped_spans_each_combination_across_both_mask_words(boundary_index) -> None:
    # KEN's first year sits in word 0 (FRA, 2022) and its last in word 1 (FRA, 2027).
    assert _grouped(boundary_index.grouped(by=("recipient",))) == {
        (KEN,): (2022, 2027),
        (ETH,): (2017, 2017),
    }
    assert _grouped(boundary_index.grouped(by=("donor", "recipient"))) == {
        (FRA, KEN): (2022, 2027),
        (DEU, KEN): (2024, 2024),
        (FRA, ETH): (2017, 2017),
    }


def test_grouped_agrees_with_filter_candidates_per_recipient(index) -> None:
    variables = list(index.role_names)
    spans = _grouped(index.grouped(by=("recipient", "variable", "facet_id")))
    for recipient in index.open_axis(variables=variables, axis="recipient"):
        held = index.filter_candidates(
            variables=variables, bound={"recipient": frozenset({recipient})}
        )
        assert {
            (recipient, entry.variable, facet.facet_id): (facet.first_year, facet.last_year)
            for entry in held
            for facet in entry.facets
        } == {key: span for key, span in spans.items() if key[0] == recipient}
    assert {key[0] for key in spans} == index.open_axis(variables=variables, axis="recipient")


def test_grouped_restricts_to_the_named_variables(index) -> None:
    assert set(_grouped(index.grouped(by=("donor",), variables=[V2]))) == {(FRA,), (UNICEF,)}
    assert index.grouped(by=("donor",), variables=["Unknown"]).num_rows == 0


def test_headline_finds_the_latest_year_in_the_second_word(boundary_index) -> None:
    headline = boundary_index.headline(variables=[WINDOW_SV])
    assert headline is not None
    assert (headline.year, headline.observations, headline.series) == (2027, 1, 1)


def _recent(headline) -> list[tuple[int, int, dict[str, int]]]:
    return [(c.year, c.series, dict(c.role_counts)) for c in headline.recent_years]


def test_headline_counts_the_two_years_before_the_latest_and_keeps_an_empty_one(
    boundary_index,
) -> None:
    headline = boundary_index.headline(variables=[WINDOW_SV])
    assert headline is not None
    assert _recent(headline) == [
        (2027, 1, {"donor": 1, "recipient": 1}),
        (2026, 0, {}),
        (2025, 1, {"donor": 1, "recipient": 1}),
    ]
    assert all(c.observations == c.series for c in headline.recent_years)


def test_headline_window_picks_the_latest_year_but_not_the_years_counted(boundary_index) -> None:
    headline = boundary_index.headline(variables=[WINDOW_SV], first_year=2024, last_year=2024)
    assert headline is not None
    assert headline.year == 2024
    assert _recent(headline) == [
        (2024, 2, {"donor": 2, "recipient": 1}),
        (2023, 1, {"donor": 1, "recipient": 1}),
        (2022, 1, {"donor": 1, "recipient": 1}),
    ]
    latest = headline.recent_years[0]
    assert (headline.observations, headline.series, headline.role_counts) == (
        latest.observations,
        latest.series,
        latest.role_counts,
    )


@pytest.mark.parametrize(
    ("series_by_year", "expected"),
    [
        pytest.param({2025: 9, 2024: 85, 2023: 91}, 2024, id="thin-newest-year"),
        pytest.param({2025: 89, 2024: 94, 2023: 120}, 2025, id="newest-over-half"),
        pytest.param({2025: 45, 2024: 90, 2023: 60}, 2025, id="exactly-half"),
        pytest.param({2025: 44, 2024: 85, 2023: 91}, 2024, id="just-under-half"),
        pytest.param({2021: 1, 2019: 1, 2006: 5, 2003: 10}, 2021, id="sparse"),
        pytest.param({2026: 1, 2025: 1, 2024: 100}, 2024, id="full-year-in-reach"),
        pytest.param({2027: 1, 2026: 1, 2025: 1, 2024: 100}, 2027, id="full-year-out-of-reach"),
        pytest.param({2025: 0, 2024: 3}, 2024, id="empty-year-holds-nothing"),
        pytest.param({}, None, id="no-series"),
    ],
)
def test_elected_year_is_the_newest_recent_year_half_as_full_as_the_fullest(
    series_by_year: dict[int, int], expected: int | None
) -> None:
    assert elected_year(series_by_year) == expected


_SECOND_SV = "FixtureStatVar_SecondElection"
_ELECTION_ROLE_NAMES = {
    sv: RoleNames(donor="financingProvider", recipient="financingRecipient")
    for sv in (WINDOW_SV, _SECOND_SV)
}


def donor(i: int) -> str:
    return f"country/D{i:03d}"


def donor_rows(
    variable: str, series_by_year: Mapping[int, int], *, facet_id: str = WINDOW_FACET
) -> list[tuple[str, str, str, str, list[int]]]:
    return [
        (variable, facet_id, donor(i), KEN, [y for y, held in series_by_year.items() if i < held])
        for i in range(max(series_by_year.values()))
    ]


def family(
    idx: CoverageIndex,
    variables: Sequence[str],
    *,
    served: Sequence[tuple[str, str, str | None, str | None]] | None = None,
) -> FamilyLatest | None:
    return idx.family_latest(selections=[SeriesSelection(variables=variables, served=served)])


def _elected(
    idx: CoverageIndex,
    *,
    variables: Sequence[str],
    bound: Mapping[str, frozenset[str]] | None = None,
    served: Sequence[tuple[str, str, str | None, str | None]] | None = None,
    excluded: Sequence[tuple[str, str, str]] = (),
    admits: Any = None,
    include: frozenset[str] = frozenset(),
) -> dict[str, int]:
    elected: dict[str, int] = {}
    for variable in variables:
        selection = SeriesSelection(
            variables=[variable], bound=dict(bound or {}), served=served, excluded=excluded
        )
        year = idx.elected_family_year(selections=[selection], admits=admits, include=include)
        if year is not None:
            elected[variable] = year
    if not include:
        pooled = SeriesSelection(
            variables=variables, bound=dict(bound or {}), served=served, excluded=excluded
        )
        together = idx.elected_family_year(selections=[pooled], admits=admits)
        assert idx.elected_years(
            selections=[pooled], reads=[*([v] for v in variables), variables, []], admits=admits
        ) == [*(elected.get(v) for v in variables), together, None]
    return elected


def election_index(
    rows: list[tuple[str, str, str, str, list[int]]],
    facet_metadata: Mapping[str, FacetMetadata] | None = None,
    *,
    build_year: int | None = None,
) -> CoverageIndex:
    table, horizon = coverage_table(rows)
    return CoverageIndex(
        table,
        _ELECTION_ROLE_NAMES,
        facet_metadata or {},
        horizon=horizon,
        build_year=build_year,
    )


def test_a_latest_read_serves_and_heads_the_year_elected_over_the_series_it_holds() -> None:
    """Five donors hold 2025, nine 2024 and eleven 2023. The nine alone would elect 2025, so counts
    must take the year elected over all eleven.
    """
    idx = election_index(donor_rows(WINDOW_SV, {2025: 5, 2024: 9, 2023: 11}))

    elected = _elected(idx, variables=[WINDOW_SV])
    served = idx.series_years(variables=[WINDOW_SV], latest=elected)
    headline = idx.headline(variables=[WINDOW_SV], elected=elected)

    assert elected == {WINDOW_SV: 2024}
    assert served is not None
    epoch = idx.horizon.epoch_year
    assert dict(zip(served.keys(), served.year_bits(), strict=True)) == {
        (WINDOW_SV, KEN, donor(i)): 1 << (2024 - epoch) for i in range(9)
    }
    assert headline is not None
    assert (headline.year, headline.series, dict(headline.role_counts)) == (
        2024,
        9,
        {"donor": 9, "recipient": 1},
    )
    assert _recent(headline) == [
        (2025, 5, {"donor": 5, "recipient": 1}),
        (2024, 9, {"donor": 9, "recipient": 1}),
        (2023, 11, {"donor": 11, "recipient": 1}),
    ]
    assert family(idx, [WINDOW_SV]) == FamilyLatest(year=2024, series=9)
    survivors = [(WINDOW_SV, WINDOW_FACET, KEN, donor(i)) for i in range(9)]
    assert _elected(idx, variables=[WINDOW_SV], served=survivors) == {WINDOW_SV: 2025}
    assert family(idx, [WINDOW_SV], served=survivors) == FamilyLatest(year=2025, series=5)
    by_year = idx.series_by_year(variables=[WINDOW_SV], first_year=2022, last_year=2025)
    assert by_year == {2022: 0, **{c.year: c.series for c in headline.recent_years}}
    assert idx.series_by_year(
        variables=[WINDOW_SV], served=survivors, first_year=2025, last_year=2025
    ) == {2025: 5}
    assert idx.series_by_year(variables=["Unknown"], first_year=2024, last_year=2025) == {
        2024: 0,
        2025: 0,
    }


def test_a_latest_read_elects_no_year_after_the_one_the_index_was_built_in() -> None:
    """The index is built in 2026, so no later year, such as a projection, is elected."""
    rows = [
        *donor_rows(WINDOW_SV, {2030: 6, 2027: 6, 2026: 1, 2025: 1, 2024: 3}),
        *donor_rows(_SECOND_SV, {2030: 3, 2029: 3}),
    ]
    idx = election_index(rows, build_year=2026)
    variables = [WINDOW_SV, _SECOND_SV]

    elected = _elected(idx, variables=variables)
    headline = idx.headline(variables=[WINDOW_SV], elected=elected)
    both = idx.headline(variables=variables, elected=elected)
    alone = idx.headline(variables=[_SECOND_SV], elected=elected)
    projected = idx.series_years(variables=[_SECOND_SV], latest=elected)
    named = idx.headline(variables=[WINDOW_SV], first_year=2025, last_year=2030)

    assert elected == {WINDOW_SV: 2024}
    assert headline is not None
    assert (headline.year, headline.series) == (2024, 3)
    assert [(c.year, c.series) for c in headline.recent_years] == [(2026, 1), (2025, 1), (2024, 3)]
    assert both is not None and alone is not None
    assert (both.year, both.series, both.recent_years) == (2024, 3, headline.recent_years)
    assert (alone.year, alone.series) == (2030, 3)
    assert family(idx, variables) == FamilyLatest(year=2024, series=3)
    assert family(idx, [_SECOND_SV]) is None
    assert projected is not None
    epoch = idx.horizon.epoch_year
    assert set(projected.year_bits()) == {1 << (2030 - epoch)}
    assert named is not None
    assert (named.year, named.series, [c.year for c in named.recent_years]) == (
        2030,
        6,
        [2030, 2029, 2028],
    )
    assert _elected(election_index(rows), variables=variables) == {
        WINDOW_SV: 2030,
        _SECOND_SV: 2030,
    }


def test_a_latest_election_counts_the_series_the_read_selects() -> None:
    """Two donors hold 2025 and eight 2024 in one facet, and two more hold 2025 in another."""
    idx = election_index(
        [
            *donor_rows(WINDOW_SV, {2025: 2, 2024: 8}),
            (WINDOW_SV, _OTHER_FACET, donor(2), KEN, [2025]),
            (WINDOW_SV, _OTHER_FACET, donor(3), KEN, [2025]),
        ]
    )

    assert _elected(idx, variables=[WINDOW_SV]) == {WINDOW_SV: 2025}
    assert _elected(
        idx, variables=[WINDOW_SV], admits=lambda _variable, facet: facet == WINDOW_FACET
    ) == {WINDOW_SV: 2024}
    assert _elected(idx, variables=[WINDOW_SV], served=[(WINDOW_SV, WINDOW_FACET, None, None)]) == {
        WINDOW_SV: 2024
    }
    assert _elected(idx, variables=[WINDOW_SV], excluded=[(WINDOW_SV, "donor", donor(0))]) == {
        WINDOW_SV: 2024
    }
    assert idx.series_by_year(
        variables=[WINDOW_SV],
        excluded=[(WINDOW_SV, "donor", donor(0))],
        first_year=2024,
        last_year=2025,
    ) == {2024: 7, 2025: 3}
    assert _elected(
        idx, variables=[WINDOW_SV], bound={"donor": frozenset(map(donor, (0, 5, 6, 7)))}
    ) == {WINDOW_SV: 2024}


_IDS_PROVENANCE = "provenance/WorldBankInternationalDebtStatistics"
_IDS_REPORTED = "ids-reported"
_IDS_ESTIMATED = "ids-estimated"


def test_a_read_holds_back_partial_and_projected_years_unless_it_opts_in() -> None:
    """CRS is marked partial for 2025; the IDS-like variable has `Estimated` values from 2026, a
    declared projection pair.
    """
    rows = [
        *donor_rows(WINDOW_SV, {2025: 6, 2024: 10, 2023: 10}),
        *donor_rows(_SECOND_SV, {2025: 4, 2024: 4}, facet_id=_IDS_REPORTED),
        *donor_rows(_SECOND_SV, dict.fromkeys(range(2026, 2031), 4), facet_id=_IDS_ESTIMATED),
    ]
    idx = election_index(
        rows,
        {
            WINDOW_FACET: FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
            _IDS_REPORTED: FacetMetadata(provenance_id=_IDS_PROVENANCE, unit="USD"),
            _IDS_ESTIMATED: FacetMetadata(
                provenance_id=_IDS_PROVENANCE, measurement_method="Estimated", unit="USD"
            ),
        },
    )
    variables = [WINDOW_SV, _SECOND_SV]
    crs = {CRS_PROVENANCE: dev_provenance_nodes()[CRS_PROVENANCE]}
    unmarked = {_IDS_PROVENANCE: {"lastDataRefreshDate": ("2026-10-29",)}}

    with bound_catalogue(documenting({**crs, **unmarked})):
        elected = _elected(idx, variables=variables)
        headline = idx.headline(variables=[WINDOW_SV], elected=elected)
        extent = idx.served_extent(variables=variables, first_year=2020, last_year=2030)
        opted = {
            kind: _elected(idx, variables=variables, include=frozenset({kind}))
            for kind in ("partial", "projected")
        }
        opted_headline = idx.headline(
            variables=[WINDOW_SV],
            elected=opted["partial"],
            include=frozenset({"partial"}),
        )
        held = {
            (variable, kinds, bound): idx.years_held(
                variables=[variable],
                bound={"recipient": frozenset({KEN})} if bound else {},
                include=frozenset(kinds),
            )
            for variable, kinds in (
                (WINDOW_SV, ()),
                (WINDOW_SV, ("partial",)),
                (_SECOND_SV, ()),
                (_SECOND_SV, ("projected",)),
            )
            for bound in (False, True)
        }
        candidates = {
            kinds: {
                facet.facet_id: (facet.n_obs, facet.last_year)
                for found in idx.filter_facet_candidates(
                    variables=variables, include=frozenset(kinds)
                )
                for facet in found.facets
            }
            for kinds in ((), ("partial",), ("projected",))
        }
        spans = {
            (variable, kinds): idx.axis_years(
                variables=[variable],
                axis="recipient",
                include=None if kinds is None else frozenset(kinds),
            )
            for variable, kinds in (
                (WINDOW_SV, None),
                (WINDOW_SV, ()),
                (WINDOW_SV, ("partial",)),
                (_SECOND_SV, ()),
                (_SECOND_SV, ("projected",)),
            )
        }

    assert spans == {
        (WINDOW_SV, None): {KEN: (2023, 2025)},
        (WINDOW_SV, ()): {KEN: (2023, 2024)},
        (WINDOW_SV, ("partial",)): {KEN: (2023, 2025)},
        (_SECOND_SV, ()): {KEN: (2024, 2025)},
        (_SECOND_SV, ("projected",)): {KEN: (2024, 2030)},
    }
    assert elected == {WINDOW_SV: 2024, _SECOND_SV: 2025}
    assert headline is not None
    assert [c.year for c in headline.recent_years] == [2024, 2023, 2022]
    assert extent is not None and extent.last_year == 2025
    assert opted == {
        "partial": {WINDOW_SV: 2025, _SECOND_SV: 2025},
        "projected": {WINDOW_SV: 2024, _SECOND_SV: 2030},
    }
    assert opted_headline is not None
    assert (opted_headline.year, opted_headline.series) == (2025, 6)
    for bound in (False, True):
        assert held[(WINDOW_SV, (), bound)] == {2023, 2024}
        assert held[(WINDOW_SV, ("partial",), bound)] == {2023, 2024, 2025}
        assert held[(_SECOND_SV, (), bound)] == {2024, 2025}
        assert held[(_SECOND_SV, ("projected",), bound)] == set(range(2024, 2031))
    assert candidates == {
        (): {WINDOW_FACET: (20, 2024), _IDS_REPORTED: (8, 2025)},
        ("partial",): {WINDOW_FACET: (26, 2025), _IDS_REPORTED: (8, 2025)},
        ("projected",): {
            WINDOW_FACET: (20, 2024),
            _IDS_REPORTED: (8, 2025),
            _IDS_ESTIMATED: (20, 2030),
        },
    }


def test_the_newest_reported_year_counts_a_partial_year_and_no_projection_or_other_source() -> None:
    """A year after the one the coverage was read in is not reported yet."""
    idx = election_index(
        [
            *donor_rows(WINDOW_SV, {2025: 6, 2024: 10}),
            *donor_rows(WINDOW_SV, {2028: 1, 2027: 1}, facet_id="other"),
            *donor_rows(_SECOND_SV, {2024: 4}, facet_id=_IDS_REPORTED),
            *donor_rows(_SECOND_SV, {2030: 4}, facet_id=_IDS_ESTIMATED),
        ],
        {
            WINDOW_FACET: FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
            "other": FacetMetadata(provenance_id="provenance/Other", unit="USD"),
            _IDS_REPORTED: FacetMetadata(provenance_id=_IDS_PROVENANCE, unit="USD"),
            _IDS_ESTIMATED: FacetMetadata(
                provenance_id=_IDS_PROVENANCE, measurement_method="Estimated", unit="USD"
            ),
        },
        build_year=2027,
    )

    def newest(variables: list[str], *provenances: str) -> int | None:
        return idx.reported_through(variables=variables, provenances=provenances)

    assert newest([WINDOW_SV], CRS_PROVENANCE) == 2025
    assert newest([WINDOW_SV], CRS_PROVENANCE, "provenance/Other") == 2027
    assert newest([_SECOND_SV], _IDS_PROVENANCE) == 2024
    assert newest([WINDOW_SV, _SECOND_SV], CRS_PROVENANCE, _IDS_PROVENANCE) == 2025
    assert newest([WINDOW_SV, _SECOND_SV], CRS_PROVENANCE) is None
    assert newest([WINDOW_SV, "absent"], CRS_PROVENANCE) is None
    assert newest([], CRS_PROVENANCE) is None


def test_a_declared_dataset_holds_back_each_member_from_its_earliest_member_mark() -> None:
    """A mint's rows have the dataset's id and are cut at its earliest member mark, so South's 2025
    is held back too.
    """
    from tests.data_tools.materialise._ledger import NORTH, SOUTH, bound_ledger_index

    north, south = "ledger-north", "ledger-south"
    idx = election_index(
        [
            *donor_rows(WINDOW_SV, {2025: 3, 2024: 3}, facet_id=north),
            *donor_rows(_SECOND_SV, {2025: 3, 2024: 3}, facet_id=south),
        ],
        {
            north: FacetMetadata(provenance_id=NORTH, unit="USD"),
            south: FacetMetadata(provenance_id=SOUTH, unit="USD"),
        },
    )
    crs = dev_provenance_nodes()[CRS_PROVENANCE]
    unmarked = {prop: values for prop, values in crs.items() if prop != "partialObservationDate"}
    nodes = {NORTH: {**unmarked, "partialObservationDate": ("2025",)}, SOUTH: unmarked}

    with bound_ledger_index(), bound_catalogue(documenting(nodes)):
        held = {sv: idx.years_held(variables=[sv]) for sv in (WINDOW_SV, _SECOND_SV)}
        opted = idx.years_held(variables=[_SECOND_SV], include=frozenset({"partial"}))

    assert held == {WINDOW_SV: {2024}, _SECOND_SV: {2024}}
    assert opted == {2024, 2025}


def test_a_facet_without_metadata_is_served_whole_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    idx = election_index(donor_rows(WINDOW_SV, {2025: 6, 2024: 10}))
    held_cut.warn_unjudged.cache_clear()
    crs = {CRS_PROVENANCE: dev_provenance_nodes()[CRS_PROVENANCE]}

    with bound_catalogue(documenting(crs)), caplog.at_level(logging.WARNING):
        held = idx.years_held(variables=[WINDOW_SV], bound={"recipient": frozenset({KEN})})
        idx.years_held(variables=[WINDOW_SV], bound={"recipient": frozenset({KEN})})

    assert held == {2024, 2025}
    assert [r.args for r in caplog.records if r.name == held_cut.__name__] == [(WINDOW_FACET,)]


def test_a_two_variable_headline_names_the_newest_elected_year_and_counts_its_variable() -> None:
    idx = election_index(
        [
            *donor_rows(WINDOW_SV, {2025: 4, 2024: 5}),
            *donor_rows(_SECOND_SV, {2025: 1, 2024: 6}),
        ]
    )
    variables = [WINDOW_SV, _SECOND_SV]

    elected = _elected(idx, variables=variables)
    headline = idx.headline(variables=variables, elected=elected)
    extent = idx.served_extent(variables=variables, latest=elected)

    assert elected == {WINDOW_SV: 2025, _SECOND_SV: 2024}
    assert headline is not None
    assert (headline.year, headline.series, dict(headline.role_counts)) == (
        2025,
        4,
        {"donor": 4, "recipient": 1},
    )
    assert _recent(headline)[:2] == [
        (2025, 5, {"donor": 4, "recipient": 1}),
        (2024, 11, {"donor": 6, "recipient": 1}),
    ]
    assert extent == ServedExtent(rows=10, series=10, first_year=2024, last_year=2025)
    # Pooled, 2024's eleven series outweigh 2025's five.
    pooled_headline = idx.headline(variables=variables, elected=dict.fromkeys(variables, 2024))
    assert pooled_headline is not None
    assert family(idx, variables) == FamilyLatest(year=2024, series=pooled_headline.series)
    assert pooled_headline.series == 11
    assert family(idx, ["Unknown"]) is None


def test_a_latest_headline_states_the_series_without_its_year_and_their_latest_years() -> None:
    """Donor 0 also has a series of another facet ending in 2020, which counts for nothing, since
    its other facet has 2024 for the same series.
    """
    rows = [
        *donor_rows(WINDOW_SV, {2025: 5, 2024: 9, 2023: 11}),
        (WINDOW_SV, WINDOW_FACET, donor(11), KEN, [2021, 2022]),
        (WINDOW_SV, WINDOW_FACET, donor(12), KEN, [2019]),
        (WINDOW_SV, "facet/other", donor(0), KEN, [2020]),
    ]
    idx = election_index(rows)

    elected = _elected(idx, variables=[WINDOW_SV])
    headline = idx.headline(variables=[WINDOW_SV], elected=elected)

    assert elected == {WINDOW_SV: 2024}
    assert headline is not None
    assert (headline.year, headline.series) == (2024, 9)
    assert headline.missing == MissingYear(series=4, start_year=2019, end_year=2023)


def test_a_latest_headline_states_no_series_without_its_year_when_every_series_holds_it() -> None:
    idx = election_index(donor_rows(WINDOW_SV, {2024: 3, 2023: 3}))

    headline = idx.headline(variables=[WINDOW_SV], elected={WINDOW_SV: 2024})

    assert headline is not None
    assert (headline.year, headline.missing) == (2024, None)


@pytest.mark.parametrize(
    ("served", "read", "series", "missing"),
    [
        pytest.param([1, 2, 3, 4], None, 4, (1, 2023, 2023), id="one-unserved"),
        pytest.param([0, 1, 2], None, 3, (2, 2023, 2023), id="two-unserved"),
        pytest.param([1, 2], [0, 1, 2], 4, (1, 2023, 2023), id="two-unread"),
    ],
)
def test_a_latest_headline_counts_a_series_its_read_did_not_serve_as_missing_the_year(
    served: list[int], read: list[int] | None, series: int, missing: tuple[int, int, int]
) -> None:
    """A series the read did not read counts in 2024 as the index dates it; one it read and did not
    serve counts as missing.
    """
    idx = election_index(donor_rows(WINDOW_SV, {2024: 5, 2023: 5}))

    headline = idx.headline(
        variables=[WINDOW_SV],
        elected={WINDOW_SV: 2024},
        latest_read=LatestRead(
            served=series_keys((WINDOW_SV, KEN, donor(i)) for i in served),
            read=None if read is None else series_keys((WINDOW_SV, KEN, donor(i)) for i in read),
        ),
    )

    assert headline is not None
    assert (headline.year, headline.series) == (2024, series)
    assert headline.missing == MissingYear(*missing)
    assert headline.recent_years[0].series == 5


@pytest.mark.parametrize(
    ("held", "read", "missing"),
    [
        pytest.param(None, None, (1, 2022, 2022), id="index-dated"),
        pytest.param([0], None, (1, 2022, 2022), id="read-holding-the-index-dated-series"),
        pytest.param([0, 1], None, None, id="read-holding-a-series-the-index-leaves-undated"),
        pytest.param([], None, (2, 2022, 2023), id="read-holding-nothing"),
        pytest.param([], [1], (1, 2022, 2022), id="an-unread-series-the-index-dates"),
    ],
)
def test_missing_year_counts_against_the_read_and_dates_before_the_year(
    held: list[int] | None, read: list[int] | None, missing: tuple[int, int, int] | None
) -> None:
    """A missing series is dated at its newest indexed year before 2024, so the gapped one at 2022,
    never
    2025. With no read, the index's dating decides.
    """
    years = {0: [2023, 2024], 1: [2022, 2025], 2: [2025]}
    idx = election_index(
        [(WINDOW_SV, WINDOW_FACET, donor(i), KEN, held_years) for i, held_years in years.items()]
    )

    stated = idx.missing_at(
        selection=SeriesSelection(variables=[WINDOW_SV]),
        latest_read=None
        if held is None
        else LatestRead(
            served=series_keys((WINDOW_SV, KEN, donor(i)) for i in held),
            read=None if read is None else series_keys((WINDOW_SV, KEN, donor(i)) for i in read),
        ),
        year=2024,
    )

    assert stated == (None if missing is None else MissingYear(*missing))


def test_a_window_headline_states_no_series_without_its_year() -> None:
    idx = election_index(donor_rows(WINDOW_SV, {2024: 3, 2023: 5}))

    headline = idx.headline(variables=[WINDOW_SV])

    assert headline is not None
    assert (headline.year, headline.missing) == (2024, None)


@pytest.mark.parametrize("offset", [0, 1])
def test_headline_recent_years_stop_at_the_horizon(offset) -> None:
    latest = BUILD_EPOCH_YEAR + offset
    idx = _window_index([(WINDOW_SV, WINDOW_FACET, FRA, KEN, [latest])])
    headline = idx.headline(variables=[WINDOW_SV])
    assert headline is not None
    assert [c.year for c in headline.recent_years] == list(range(latest, BUILD_EPOCH_YEAR - 1, -1))


def test_estimate_counts_rows_across_the_word_boundary(boundary_index) -> None:
    estimate = boundary_index.estimate(
        variables=[WINDOW_SV],
        bound={"recipient": frozenset({KEN})},
        first_year=2023,
        last_year=2024,
    )
    assert estimate.rows == 3


def test_a_table_whose_mask_columns_disagree_with_the_horizon_is_refused() -> None:
    table, _horizon = coverage_table(_BOUNDARY_ROWS)
    with pytest.raises(ValueError, match="year-mask columns"):
        CoverageIndex(
            table,
            _WINDOW_ROLE_NAMES,
            horizon=YearHorizon(epoch_year=BUILD_EPOCH_YEAR, mask_words=1),
        )


_KEY_COLUMNS = ("variable", "facet_id", "donor", "recipient")


def test_loaded_index_holds_key_columns_dictionary_encoded(index) -> None:
    for name in _KEY_COLUMNS:
        assert pa.types.is_dictionary(index._rows.table.schema.field(name).type), name
        assert index._rows.table[name].num_chunks == 1, name


def test_plain_string_table_is_dictionary_encoded_and_answers_in_str() -> None:
    idx = _window_index(
        [
            (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020, 2021]),
            (WINDOW_SV, WINDOW_FACET, DEU, KEN, [2021]),
        ]
    )
    for name in _KEY_COLUMNS:
        assert pa.types.is_dictionary(idx._rows.table.schema.field(name).type), name
    donors = idx.open_axis(variables=[WINDOW_SV], axis="donor")
    assert donors == {FRA, DEU}
    assert all(type(donor) is str for donor in donors)
    pairs = idx.pair_rows(variables=[WINDOW_SV]).pairs(variable=WINDOW_SV, facet_id=WINDOW_FACET)
    assert all(type(d) is str and type(r) is str for d, r, _n_obs in pairs)
    [coverage] = idx.filter_candidates(variables=[WINDOW_SV])
    assert type(coverage.variable) is str
    assert type(coverage.facets[0].facet_id) is str


def test_multi_chunk_table_is_unified_into_one_chunk() -> None:
    first, horizon = coverage_table([(WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020])])
    second, _horizon = coverage_table([(WINDOW_SV, WINDOW_FACET, DEU, ETH, [2021])])
    chunked = pa.concat_tables([first, second])
    assert chunked["donor"].num_chunks == 2
    idx = CoverageIndex(chunked, _WINDOW_ROLE_NAMES, horizon=horizon)
    assert idx._rows.table["donor"].num_chunks == 1
    pairs = idx.pair_rows(variables=[WINDOW_SV]).pairs(variable=WINDOW_SV, facet_id=WINDOW_FACET)
    assert {(d, r) for d, r, _n_obs in pairs} == {(FRA, KEN), (DEU, ETH)}


def test_empty_table_builds_an_index_that_answers_nothing() -> None:
    horizon = YearHorizon(epoch_year=BUILD_EPOCH_YEAR, mask_words=1)
    idx = CoverageIndex(horizon.schema.empty_table(), {}, horizon=horizon)
    assert idx.num_rows == 0
    assert idx.pair_rows(variables=[WINDOW_SV]).groups() == []
    assert idx.filter_candidates(variables=[WINDOW_SV]) == []
    assert idx.facet_summary.variable(WINDOW_SV) is None


_FLOW_ROLES = RoleNames(donor="financingProvider", recipient="financingRecipient")


def test_provenance_currencies_give_each_provenance_its_iso_codes() -> None:
    table, horizon = coverage_table(
        [
            ("V-a", "f-usd", FRA, KEN, [2020]),
            ("V-a", "f-eur", FRA, KEN, [2020]),
            ("V-b", "f-usd-again", FRA, KEN, [2020]),
            ("V-b", "f-b", FRA, KEN, [2020]),
            ("V-a", "f-people", FRA, KEN, [2020]),
            ("V-a", "f-lower", FRA, KEN, [2020]),
            ("V-a", "f-long", FRA, KEN, [2020]),
            ("V-a", "f-no-unit", FRA, KEN, [2020]),
            ("V-a", "f-no-provenance", FRA, KEN, [2020]),
            ("V-unnamed", "f-unnamed", FRA, KEN, [2020]),
        ]
    )
    idx = CoverageIndex(
        table,
        {"V-a": _FLOW_ROLES, "V-b": _FLOW_ROLES},
        {
            "f-usd": FacetMetadata(provenance_id="provenance/A", unit="CurrencyUSD"),
            "f-eur": FacetMetadata(provenance_id="provenance/A", unit="CurrencyEUR"),
            "f-usd-again": FacetMetadata(provenance_id="provenance/A", unit="CurrencyUSD"),
            "f-b": FacetMetadata(provenance_id="provenance/B", unit="CurrencyGBP"),
            # A non-currency unit, a lower-case or over-long code, a missing unit and a missing
            # provenance each contribute nothing.
            "f-people": FacetMetadata(provenance_id="provenance/C", unit="Person"),
            "f-lower": FacetMetadata(provenance_id="provenance/C", unit="Currencyusd"),
            "f-long": FacetMetadata(provenance_id="provenance/C", unit="CurrencyUSDX"),
            "f-no-unit": FacetMetadata(provenance_id="provenance/C"),
            "f-no-provenance": FacetMetadata(unit="CurrencyJPY"),
            # A variable without role names is outside what `provenance_shapes` reads.
            "f-unnamed": FacetMetadata(provenance_id="provenance/E", unit="CurrencyCHF"),
        },
        horizon=horizon,
    )

    currencies = idx.provenance_currencies

    assert dict(currencies) == {
        "provenance/A": frozenset({"USD", "EUR"}),
        "provenance/B": frozenset({"GBP"}),
    }
    assert idx.provenance_currencies is currencies


def test_provenance_currencies_ignore_facets_without_coverage_rows() -> None:
    table, horizon = coverage_table([("V-a", "f-people", FRA, KEN, [2020])])
    idx = CoverageIndex(
        table,
        {"V-a": _FLOW_ROLES},
        {
            "f-people": FacetMetadata(provenance_id="provenance/A", unit="Person"),
            "f-unused-usd": FacetMetadata(provenance_id="provenance/A", unit="CurrencyUSD"),
            "f-unused-eur": FacetMetadata(provenance_id="provenance/Z", unit="CurrencyEUR"),
        },
        horizon=horizon,
    )

    assert dict(idx.provenance_currencies) == {}
    assert set(idx.provenance_shapes) == {"provenance/A"}


def test_provenance_shapes_join_facet_periods_and_variable_axes_per_provenance() -> None:
    table, horizon = coverage_table(
        [
            ("V-flow", "f-annual", FRA, KEN, [2020]),
            ("V-flow", "f-annual", DEU, ETH, [2021]),
            ("V-flow", "f-monthly", FRA, KEN, [2020]),
            ("V-debt", "f-annual", FRA, KEN, [2020]),
            ("V-odd", "f-other", FRA, KEN, [2020]),
            ("V-flow", "f-no-provenance", FRA, KEN, [2020]),
            ("V-unnamed", "f-other", FRA, KEN, [2020]),
        ]
    )
    idx = CoverageIndex(
        table,
        {
            "V-flow": RoleNames(donor="financingProvider", recipient="financingRecipient"),
            "V-debt": RoleNames(donor="creditor", recipient="debtor"),
            # A role outside the vocabulary maps to no axis.
            "V-odd": RoleNames(donor="financingProvider", recipient="beneficiaryOrganisation"),
        },
        {
            "f-annual": FacetMetadata(provenance_id="provenance/A", observation_period="P1Y"),
            "f-monthly": FacetMetadata(provenance_id="provenance/B", observation_period="P1M"),
            "f-other": FacetMetadata(provenance_id="provenance/C"),
            "f-no-provenance": FacetMetadata(observation_period="P1Y"),
            "f-unused": FacetMetadata(provenance_id="provenance/D", observation_period="P1Y"),
        },
        horizon=horizon,
    )

    shapes = idx.provenance_shapes

    both = frozenset({"origin", "destination"})
    assert dict(shapes) == {
        "provenance/A": ProvenanceShape(
            observation_periods=frozenset({"P1Y"}), role_axes=frozenset({both})
        ),
        "provenance/B": ProvenanceShape(
            observation_periods=frozenset({"P1M"}), role_axes=frozenset({both})
        ),
        # `V-unnamed` has no role names, so only `V-odd` counts for C.
        "provenance/C": ProvenanceShape(
            observation_periods=frozenset({None}),
            role_axes=frozenset({frozenset({"origin", None})}),
        ),
    }
    assert idx.provenance_shapes is shapes


def test_provenance_shapes_of_an_empty_table_is_empty() -> None:
    horizon = YearHorizon(epoch_year=BUILD_EPOCH_YEAR, mask_words=1)
    idx = CoverageIndex(
        horizon.schema.empty_table(),
        {},
        {"f": FacetMetadata(provenance_id="provenance/A", observation_period="P1Y")},
        horizon=horizon,
    )
    assert dict(idx.provenance_shapes) == {}


def test_variable_provenances_maps_each_variable_to_its_sorted_facet_provenances() -> None:
    table, horizon = coverage_table(
        [
            ("V-two", "f-b", FRA, KEN, [2020]),
            ("V-two", "f-a", FRA, KEN, [2020]),
            ("V-two", "f-a", DEU, ETH, [2021]),
            ("V-one", "f-a", FRA, KEN, [2020]),
            ("V-none", "f-no-provenance", FRA, KEN, [2020]),
            ("V-mixed", "f-no-provenance", FRA, KEN, [2020]),
            ("V-mixed", "f-b", FRA, KEN, [2020]),
            ("V-unknown-facet", "f-not-in-metadata", FRA, KEN, [2020]),
        ]
    )
    idx = CoverageIndex(
        table,
        {},
        {
            "f-a": FacetMetadata(provenance_id="provenance/A"),
            "f-b": FacetMetadata(provenance_id="provenance/B"),
            "f-no-provenance": FacetMetadata(observation_period="P1Y"),
            "f-unused": FacetMetadata(provenance_id="provenance/D"),
        },
        horizon=horizon,
    )

    assert idx.variable_provenances() == {
        "V-two": ("provenance/A", "provenance/B"),
        "V-one": ("provenance/A",),
        "V-none": (),
        "V-mixed": ("provenance/B",),
        "V-unknown-facet": (),
    }


def test_variable_provenances_of_an_empty_table_is_empty() -> None:
    horizon = YearHorizon(epoch_year=BUILD_EPOCH_YEAR, mask_words=1)
    idx = CoverageIndex(
        horizon.schema.empty_table(),
        {},
        {"f": FacetMetadata(provenance_id="provenance/A")},
        horizon=horizon,
    )
    assert idx.variable_provenances() == {}


def test_repeated_series_key_is_refused() -> None:
    with pytest.raises(ValueError, match="repeating a"):
        _window_index(
            [
                (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020]),
                (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2021]),
            ]
        )


def test_open_axis_recipient_under_donor_binding(index) -> None:
    assert index.open_axis(variables=[V1], axis="recipient", bound={"donor": frozenset({FRA})}) == {
        KEN,
        ETH,
    }


def test_open_axis_donor_under_recipient_binding(index) -> None:
    assert index.open_axis(variables=[V1], axis="donor", bound={"recipient": frozenset({KEN})}) == {
        FRA,
        DEU,
    }


def test_open_axis_unbound_returns_every_dcid_across_variables(index) -> None:
    assert index.open_axis(variables=[V1, V2], axis="donor") == {FRA, DEU, UNICEF}


def test_open_axis_empty_for_a_variable_with_no_rows(index) -> None:
    assert index.open_axis(variables=[V4], axis="donor") == frozenset()


def test_headline_picks_the_latest_year_across_every_surviving_row(index) -> None:
    # Latest under recipient KEN is 2023, from V1/FRA/KEN/FACET_PROJECTED alone.
    headline = index.headline(variables=[V1, V2], bound={"recipient": frozenset({KEN})})
    assert headline is not None
    assert headline.year == 2023
    assert headline.observations == 1
    assert headline.series == 1
    assert headline.role_counts == {"donor": 1, "recipient": 1}


def test_headline_role_counts_at_the_latest_year(index) -> None:
    # 2023 has only FRA/KEN/PROJECTED; 2022 has FRA/KEN and DEU/KEN.
    headline = index.headline(variables=[V1])
    assert headline is not None
    assert headline.year == 2023
    assert headline.series == 1


def test_headline_inside_a_window_stops_at_its_last_year() -> None:
    idx = _window_index([(WINDOW_SV, WINDOW_FACET, FRA, KEN, list(range(2015, 2031)))])

    windowed = idx.headline(variables=[WINDOW_SV], first_year=2020, last_year=2026)
    lifetime = idx.headline(variables=[WINDOW_SV])

    assert windowed is not None and windowed.year == 2026
    assert lifetime is not None and lifetime.year == 2030


def test_pair_rows_report_the_largest_row_and_its_members_with_data() -> None:
    idx = _window_index(
        [
            (WINDOW_SV, WINDOW_FACET, FRA, KEN, list(range(2020, 2025))),
            (WINDOW_SV, WINDOW_FACET, FRA, ETH, [2024]),
        ]
    )
    rows = idx.pair_rows(variables=[WINDOW_SV])
    lookup = {"variable": WINDOW_SV, "facet_id": WINDOW_FACET}

    assert rows.max_n_obs(**lookup) == 5
    assert rows.max_n_obs(**lookup, first_year=2020, last_year=2022) == 3
    assert rows.members_with_data(**lookup, member_is_donor=False) == {KEN, ETH}
    assert rows.members_with_data(
        **lookup, member_is_donor=False, first_year=2020, last_year=2022
    ) == {KEN}
    assert rows.members_with_data(**lookup, member_is_donor=True) == {FRA}


_OTHER_FACET = "window-test-other-facet"


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        ({}, ServedExtent(rows=6, series=2, first_year=2018, last_year=2024)),
        ({"latest": {}}, ServedExtent(rows=1, series=1, first_year=2024, last_year=2024)),
        (
            {"latest": {WINDOW_SV: 2020}},
            ServedExtent(rows=1, series=1, first_year=2020, last_year=2020),
        ),
        (
            {"first_year": 2019, "last_year": 2021},
            ServedExtent(rows=3, series=1, first_year=2019, last_year=2021),
        ),
        (
            {"served": [(WINDOW_SV, WINDOW_FACET, None, None)]},
            ServedExtent(rows=4, series=2, first_year=2018, last_year=2024),
        ),
        (
            {"excluded": [(WINDOW_SV, "recipient", ETH)]},
            ServedExtent(rows=5, series=1, first_year=2018, last_year=2022),
        ),
    ],
    ids=["every_year", "own_latest", "elected_latest", "range", "served", "excluded"],
)
def test_served_extent_counts_each_series_years_once_across_its_facets(
    read: dict[str, Any], expected: ServedExtent
) -> None:
    """Kenya's two facets overlap in 2020: five distinct years, six observations. Ethiopia's 2024
    sits past the first mask word.
    """
    idx = _window_index(
        [
            (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2018, 2019, 2020]),
            (WINDOW_SV, _OTHER_FACET, FRA, KEN, [2020, 2021, 2022]),
            (WINDOW_SV, WINDOW_FACET, FRA, ETH, [2024]),
        ]
    )

    assert idx.served_extent(variables=[WINDOW_SV], **read) == expected


def test_headline_none_when_nothing_survives(index) -> None:
    assert index.headline(variables=[V4]) is None
    assert index.headline(variables=[V1], bound={"donor": frozenset({"country/ZZZ"})}) is None


def test_estimate_rows_and_requests(index) -> None:
    estimate = index.estimate(variables=[V1], bound={"recipient": frozenset({KEN})})
    assert estimate.rows == 9  # matches test_filter_candidates_rolls_up_facets_per_variable
    assert estimate.requests == 1  # small variable list, well under the URL budget


def test_estimate_groups_by_role_names_across_heterogeneous_variables(index) -> None:
    # V1 and V5 share no role-name pair, so `estimate` builds two filters and must not raise.
    estimate = index.estimate(variables=[V1, V5], bound={"donor": frozenset({FRA})})
    assert estimate.requests >= 1
    assert estimate.rows > 0


def test_estimate_fully_unbound_is_admitted_with_an_exact_estimate(index) -> None:
    # SDMX requires an entity filter, so an unbound request uses the smaller axis; donor wins the
    # tie.
    estimate = index.estimate(variables=[V1], bound={})
    assert estimate.rows == 11
    assert estimate.requests == 1


def test_estimate_empty_bound_set_admits_zero_rather_than_raising(index) -> None:
    # A role bound to an empty set matches no row: not the unbound case, and not a refusal.
    estimate = index.estimate(variables=[V1], bound={"donor": frozenset()})
    assert estimate == Estimate(rows=0, requests=0)


def test_exhaustive_single_axis_filter_matches_estimate_fully_unbound(index) -> None:
    # Donor {FRA, DEU} ties recipient {KEN, ETH} at 2, and donor wins.
    entities = index.exhaustive_single_axis_filter(
        variables=[V1], donor_role="financingProvider", recipient_role="financingRecipient"
    )
    assert entities == {"financingProvider": (DEU, FRA)}


def test_exhaustive_single_axis_filter_empty_for_no_surviving_coverage(index) -> None:
    assert (
        index.exhaustive_single_axis_filter(
            variables=[V4], donor_role="financingProvider", recipient_role="financingRecipient"
        )
        == {}
    )


def test_role_names_are_carried_through(index) -> None:
    assert index.role_names[V1].donor == "financingProvider"
    assert index.role_names[V5].donor == "creditor"


def test_year_mask_invariant_holds_for_every_row_in_the_test_artifact() -> None:
    _table, horizon = coverage_table(ROWS)
    for _variable, _facet_id, _donor, _recipient, years in ROWS:
        assert sum(word.bit_count() for word in horizon.masks_from_years(years)) == len(years)


# Rows interleaved across groups, with names out of code-point order, one outside ASCII.
_GROUPED_VARIABLES = ("sv/b", "sv/a", "sv/c")
_GROUPED_FACETS = ("facet-2", "facet-1")
_GROUPED_DONORS = ("donor/Z", "donor/b", "donor/É", "donor/a")
_GROUPED_RECIPIENTS = ("recipient/y", "recipient/X", "recipient/ñ")
_GROUPED_ROWS = [
    (variable, facet_id, donor, recipient, [2000 + (i % 7), 2010 + (i % 3)])
    for i, (donor, recipient, variable, facet_id) in enumerate(
        (donor, recipient, variable, facet_id)
        for donor in _GROUPED_DONORS
        for recipient in _GROUPED_RECIPIENTS
        for variable in _GROUPED_VARIABLES
        for facet_id in _GROUPED_FACETS
    )
]
_GROUPED_ROLE_NAMES = {
    variable: RoleNames(donor="financingProvider", recipient="financingRecipient")
    for variable in _GROUPED_VARIABLES
}


def _grouped_index() -> CoverageIndex:
    table, horizon = coverage_table(_GROUPED_ROWS)
    return CoverageIndex(table, _GROUPED_ROLE_NAMES, horizon=horizon)


@pytest.mark.parametrize("reversed_groups", [False, True], ids=["arrow-order", "reversed"])
def test_index_rows_are_grouped_by_sorted_variable_and_facet(
    monkeypatch: pytest.MonkeyPatch, reversed_groups: bool
) -> None:
    """Whatever order Arrow's `group_by` gives its groups in."""
    idx = _grouped_index()
    if reversed_groups:
        reverse_group_by(monkeypatch)
    for name in _KEY_COLUMNS:
        dictionary = cast(
            "list[str]",
            cast("pa.DictionaryArray", idx._rows.table[name].chunk(0)).dictionary.to_pylist(),
        )
        assert dictionary == sorted(dictionary), name
    keys = list(
        zip(*(idx._rows.table[name].to_pylist() for name in ("variable", "facet_id")), strict=True)
    )
    assert keys == sorted(keys)
    groups = idx.pair_rows(variables=list(_GROUPED_VARIABLES)).groups()
    assert [(g.variable, g.facet_id) for g in groups] == sorted(
        (v, f) for v in _GROUPED_VARIABLES for f in _GROUPED_FACETS
    )


@pytest.mark.parametrize("chunks", [1, 2])
def test_dictionaries_repeating_a_value_answer_like_plain_strings(chunks: int) -> None:
    table, horizon = coverage_table(_GROUPED_ROWS)
    repeated = with_repeated_dictionaries(table, chunks=chunks)
    assert repeated["variable"].num_chunks == chunks
    plain = CoverageIndex(table, _GROUPED_ROLE_NAMES, horizon=horizon)
    idx = CoverageIndex(repeated, _GROUPED_ROLE_NAMES, horizon=horizon)
    variables = ["sv/a", "sv/c"]
    bounds: list[BoundRoles] = [
        {},
        {"donor": frozenset({"donor/b", "donor/É"})},
        {"recipient": frozenset({"recipient/ñ"})},
    ]
    for bound in bounds:
        for first_year, last_year in ((None, None), (2003, 2010)):
            window = {"first_year": first_year, "last_year": last_year}
            assert idx.filter_candidates(
                variables=variables, bound=bound, **window
            ) == plain.filter_candidates(variables=variables, bound=bound, **window)
            rows = idx.pair_rows(variables=variables, bound=bound, **window)
            plain_rows = plain.pair_rows(variables=variables, bound=bound, **window)
            assert rows.groups() == plain_rows.groups()
            for group in plain_rows.groups():
                key = {"variable": group.variable, "facet_id": group.facet_id}
                assert rows.pairs(**key) == plain_rows.pairs(**key)
            for axis in ("donor", "recipient"):
                assert idx.open_axis(
                    variables=variables, axis=axis, bound=bound, **window
                ) == plain.open_axis(variables=variables, axis=axis, bound=bound, **window)
            assert idx.estimate(variables=variables, bound=bound, **window) == plain.estimate(
                variables=variables, bound=bound, **window
            )
        assert idx.exhaustive_single_axis_filter(
            variables=variables, donor_role="d", recipient_role="r"
        ) == plain.exhaustive_single_axis_filter(
            variables=variables, donor_role="d", recipient_role="r"
        )
        assert idx.headline(variables=variables, bound=bound) == plain.headline(
            variables=variables, bound=bound
        )
    assert idx._rows.table.equals(plain._rows.table)


def test_repeated_series_key_across_repeated_dictionary_codes_is_refused() -> None:
    table, horizon = coverage_table(
        [
            (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2020]),
            (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2021]),
        ]
    )
    repeated = with_repeated_dictionaries(table, chunks=1)
    assert repeated["donor"].chunk(0).indices.to_pylist() == [0, 1]
    with pytest.raises(ValueError, match="repeating a"):
        CoverageIndex(repeated, _WINDOW_ROLE_NAMES, horizon=horizon)


@pytest.mark.parametrize(("first_year", "last_year"), [(None, None), (2003, 2010)])
@pytest.mark.parametrize("member_is_donor", [True, False])
@pytest.mark.parametrize("member_sorts_first", [True, False])
def test_head_pairs_ranks_like_sorting_the_decoded_pairs(
    first_year: int | None, last_year: int | None, member_is_donor: bool, member_sorts_first: bool
) -> None:
    rows = _grouped_index().pair_rows(variables=list(_GROUPED_VARIABLES))
    for variable in _GROUPED_VARIABLES:
        for facet_id in _GROUPED_FACETS:
            decoded = [
                ((d, r) if member_is_donor else (r, d), n)
                for d, r, n in rows.pairs(
                    variable=variable, facet_id=facet_id, first_year=first_year, last_year=last_year
                )
            ]
            ranked = sorted(
                decoded, key=lambda p: p[0] if member_sorts_first else (p[0][1], p[0][0])
            )
            expected = [(member, opposite, n) for (member, opposite), n in ranked[:5]]
            assert (
                rows.head_pairs(
                    variable=variable,
                    facet_id=facet_id,
                    limit=5,
                    member_is_donor=member_is_donor,
                    has_opposite=True,
                    member_sorts_first=member_sorts_first,
                    first_year=first_year,
                    last_year=last_year,
                )
                == expected
            )
            totals: dict[str, int] = {}
            for (member, _opposite), n in decoded:
                totals[member] = totals.get(member, 0) + n
            assert rows.head_pairs(
                variable=variable,
                facet_id=facet_id,
                limit=2,
                member_is_donor=member_is_donor,
                has_opposite=False,
                first_year=first_year,
                last_year=last_year,
            ) == [(member, None, n) for member, n in sorted(totals.items())[:2]]
            assert rows.n_obs(
                variable=variable, facet_id=facet_id, first_year=first_year, last_year=last_year
            ) == sum(totals.values())


@pytest.mark.parametrize(("first_year", "last_year"), [(None, None), (2003, 2040)])
@pytest.mark.parametrize("member_is_donor", [True, False])
@pytest.mark.parametrize("has_opposite", [True, False])
def test_pair_year_counts_hold_what_head_pairs_counts_one_year_at_a_time(
    first_year: int | None, last_year: int | None, member_is_donor: bool, has_opposite: bool
) -> None:
    rows_with_late_years = [
        (variable, facet_id, donor, recipient, [*years, 2035 + i % 2])
        for i, (variable, facet_id, donor, recipient, years) in enumerate(_GROUPED_ROWS)
    ]
    table, horizon = coverage_table(rows_with_late_years)
    assert horizon.mask_words == 2
    rows = CoverageIndex(table, _GROUPED_ROLE_NAMES, horizon=horizon).pair_rows(
        variables=list(_GROUPED_VARIABLES)
    )
    key = {"member_is_donor": member_is_donor, "has_opposite": has_opposite}
    for variable in _GROUPED_VARIABLES:
        for facet_id in _GROUPED_FACETS:
            group = {"variable": variable, "facet_id": facet_id}
            expected: dict[tuple[str, str | None], list[tuple[int, int]]] = {}
            for year in range(2000, 2040):
                if (first_year is not None and year < first_year) or (
                    last_year is not None and year > last_year
                ):
                    continue
                for member, opposite, n in rows.head_pairs(
                    **group, **key, limit=1000, first_year=year, last_year=year, with_data=True
                ):
                    expected.setdefault((member, opposite), []).append((year, n))
            found = rows.pair_year_counts(
                **group, **key, first_year=first_year, last_year=last_year
            )
            assert {(m, o): list(counts) for m, o, counts in found} == expected
            if not has_opposite:
                assert any(n > 1 for _m, _o, counts in found for _year, n in counts)
            assert len(found) == len(expected)


def test_group_reads_miss_cleanly() -> None:
    rows = _grouped_index().pair_rows(variables=["sv/a"], bound={"donor": frozenset({"donor/a"})})
    for variable, facet_id in (("sv/b", "facet-1"), ("sv/a", "no-such-facet"), ("nope", "facet-1")):
        assert rows.pairs(variable=variable, facet_id=facet_id) == []
        assert rows.n_obs(variable=variable, facet_id=facet_id) == 0
        assert (
            rows.head_pairs(
                variable=variable,
                facet_id=facet_id,
                limit=5,
                member_is_donor=True,
                has_opposite=True,
            )
            == []
        )
    assert {(d, r) for d, r, _n in rows.pairs(variable="sv/a", facet_id="facet-1")} == {
        ("donor/a", recipient) for recipient in _GROUPED_RECIPIENTS
    }


class _ArraySizeSpy:
    """Records per function the largest array any call passed to `np`, `pa` or `pc`."""

    def __init__(self, module: object, largest: dict[str, int]) -> None:
        self._module = module
        self._largest = largest

    @staticmethod
    def _size(value: object) -> int:
        if isinstance(value, (np.ndarray, pa.Array, pa.ChunkedArray)):
            return len(value)
        if isinstance(value, (list, tuple)):
            items = (_ArraySizeSpy._size(item) for item in value)
            return max(len(value) if isinstance(value, list) else 0, *items, 0)
        if isinstance(value, dict):
            return max((_ArraySizeSpy._size(item) for item in value.values()), default=0)
        return 0

    def __getattr__(self, name: str) -> object:
        attr = getattr(self._module, name)
        if not callable(attr) or isinstance(attr, (type, np.ufunc)):
            return attr

        def spied(*args: object, **kwargs: object) -> object:
            size = max((self._size(a) for a in (*args, *kwargs.values())), default=0)
            self._largest[name] = max(self._largest.get(name, 0), size)
            return attr(*args, **kwargs)

        return spied


def _coverage_modules() -> list[ModuleType]:
    package = importlib.import_module("dfo_data_tools.indexes.series_coverage")
    names = [package.__name__] + [
        info.name for info in pkgutil.walk_packages(package.__path__, f"{package.__name__}.")
    ]
    return [importlib.import_module(name) for name in names]


def _spy_on_kernels(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    largest: dict[str, int] = {}
    for module in _coverage_modules():
        for name, library in (("np", np), ("pa", pa), ("pc", pc)):
            if getattr(module, name, None) is library:
                monkeypatch.setattr(module, name, _ArraySizeSpy(library, largest))
    return largest


def _spy_on_decode(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    modules = _coverage_modules()
    (decode,) = {
        module.decode_codes
        for module in modules
        if getattr(module, "decode_codes", None) is not None
        and module.decode_codes.__module__ == module.__name__
    }
    decoded: list[int] = []

    def spied_decode(dictionary: pa.Array, codes: np.ndarray) -> list[str]:
        decoded.append(len(codes))
        return decode(dictionary, codes)

    bound = [module for module in modules if getattr(module, "decode_codes", None) is decode]
    assert bound
    for module in bound:
        monkeypatch.setattr(module, "decode_codes", spied_decode)
    return decoded


_MANY_VARIABLES = [f"sv/{v:04d}" for v in range(4000)]
_ONE_GROUP_SIZE = 24  # 4 donors x 6 recipients


@pytest.fixture(scope="module")
def many_groups_index() -> CoverageIndex:
    rows = [
        (variable, "facet", f"donor/{d}", f"recipient/{r}", [2000 + d, 2010 + r])
        for d in range(4)
        for r in range(6)
        for variable in _MANY_VARIABLES
    ]
    table, horizon = coverage_table(rows)
    idx = CoverageIndex(
        table,
        {variable: RoleNames(donor="d", recipient="r") for variable in _MANY_VARIABLES},
        horizon=horizon,
    )
    assert idx.num_rows == len(_MANY_VARIABLES) * _ONE_GROUP_SIZE
    return idx


@pytest.fixture
def many_groups(many_groups_index: CoverageIndex) -> PairRows:
    """`groups()` is read already, as `role_scope` reads it before any preview."""
    pair_rows = many_groups_index.pair_rows(variables=_MANY_VARIABLES)
    pair_rows.groups()
    return pair_rows


def _read_one_group(pair_rows: PairRows) -> None:
    for first_year, last_year in ((None, None), (2001, 2012)):
        for has_opposite in (True, False):
            head = pair_rows.head_pairs(
                variable="sv/0042",
                facet_id="facet",
                limit=5,
                member_is_donor=False,
                has_opposite=has_opposite,
                first_year=first_year,
                last_year=last_year,
            )
            assert len(head) == 5
        assert (
            pair_rows.n_obs(
                variable="sv/0042", facet_id="facet", first_year=first_year, last_year=last_year
            )
            > 0
        )
        pairs = pair_rows.pairs(
            variable="sv/0042", facet_id="facet", first_year=first_year, last_year=last_year
        )
        assert len(pairs) == _ONE_GROUP_SIZE


def test_one_group_read_passes_only_that_groups_rows_to_any_kernel(
    many_groups: PairRows, monkeypatch
) -> None:
    """Binary searches may read the full code column."""
    largest = _spy_on_kernels(monkeypatch)
    _read_one_group(many_groups)
    monkeypatch.undo()

    probed = largest.pop("searchsorted", 0)
    assert max(largest.values()) <= _ONE_GROUP_SIZE, largest
    assert largest["lexsort"] == _ONE_GROUP_SIZE
    assert probed == many_groups.num_rows


def test_each_group_is_the_rows_holding_its_variable_and_facet() -> None:
    table, horizon = coverage_table(
        [
            ("sv/b", "f/c", "donor/1", "recipient/1", [2001]),
            ("sv/a", "f/b", "donor/1", "recipient/1", [2002]),
            ("sv/b", "f/a", "donor/2", "recipient/2", [2003]),
            ("sv/a", "f/a", "donor/2", "recipient/1", [2004]),
            ("sv/a", "f/b", "donor/2", "recipient/2", [2005]),
            ("sv/c", "f/b", "donor/1", "recipient/2", [2006]),
        ]
    )
    variables = ["sv/a", "sv/b", "sv/c"]
    idx = CoverageIndex(
        table, {sv: RoleNames(donor="d", recipient="r") for sv in variables}, horizon=horizon
    )
    every = idx.pair_rows(variables=variables)
    narrowed = every.excluding(role="donor", dcids=frozenset({"donor/1"}))
    empty = idx.pair_rows(variables=["sv/none"])
    assert [rows.num_rows for rows in (every, narrowed, empty)] == [6, 3, 0]
    for rows in (every, narrowed, empty, every, narrowed):
        held = list(
            zip(
                rows._table["variable"].to_pylist(),
                rows._table["facet_id"].to_pylist(),
                strict=True,
            )
        )
        for variable in (*variables, "sv/none"):
            for facet_id in ("f/a", "f/b", "f/c", "f/none"):
                found = rows._group(variable, facet_id)
                positions = [] if found is None else list(range(rows.num_rows))[found]
                assert positions == [
                    at for at, key in enumerate(held) if key == (variable, facet_id)
                ], (variable, facet_id)


def test_a_group_read_again_searches_no_column(many_groups: PairRows, monkeypatch) -> None:
    _read_one_group(many_groups)
    largest = _spy_on_kernels(monkeypatch)
    _read_one_group(many_groups)
    monkeypatch.undo()

    assert largest["lexsort"] == _ONE_GROUP_SIZE
    assert "searchsorted" not in largest


def test_one_group_read_allocates_nothing_sized_by_the_population(
    many_groups_index: CoverageIndex,
) -> None:
    """At 96,000 rows a bool array alone needs 96 KB, above the 48 KB bound. The minimum of 3 peaks
    limits thread noise.
    """
    peaks = []
    for _ in range(3):
        pair_rows = many_groups_index.pair_rows(variables=_MANY_VARIABLES)
        pair_rows.groups()
        tracemalloc.start()
        try:
            _read_one_group(pair_rows)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    assert min(peaks) < 48 * 1024, peaks


def test_lookups_pass_only_the_requested_variables_rows_to_any_kernel(
    many_groups_index: CoverageIndex, monkeypatch
) -> None:
    """The exceptions are the binary searches and the scan of `_key_values`' presence mask."""
    idx = many_groups_index
    variables = ["sv/0007", "sv/1234", "sv/3999"]
    bound: BoundRoles = {"donor": frozenset({"donor/1", "donor/3"})}
    largest = _spy_on_kernels(monkeypatch)
    decoded = _spy_on_decode(monkeypatch)
    for first_year, last_year in ((None, None), (2001, 2012)):
        window = {"first_year": first_year, "last_year": last_year}
        assert len(idx.filter_candidates(variables=variables, bound=bound, **window)) == 3
        assert idx.pair_rows(variables=variables, bound=bound, **window).groups()
        assert idx.open_axis(variables=variables, axis="recipient", bound=bound, **window)
        assert idx.estimate(variables=variables, bound=bound, **window).rows > 0
        assert idx.estimate(variables=variables, bound={}, **window).rows > 0
    assert idx.exhaustive_single_axis_filter(
        variables=variables, donor_role="d", recipient_role="r"
    )
    assert idx.headline(variables=variables, bound=bound) is not None
    monkeypatch.undo()

    probed = largest.pop("searchsorted", 0)
    marked = largest.pop("flatnonzero", 0)
    assert max(largest.values()) <= len(variables) * _ONE_GROUP_SIZE, largest
    assert probed == idx.num_rows
    assert marked == len(idx._rows.variable_codes) < idx.num_rows
    assert decoded
    assert max(decoded) <= len(variables), decoded


@pytest.mark.parametrize(
    "pair_roles",
    [("recipient",), ("recipient", "donor")],
    ids=["recipient_pairs", "donor_recipient_pairs"],
)
def test_pair_facet_candidates_match_a_filter_on_each_pair(index, pair_roles) -> None:
    variables = sorted({row[0] for row in ROWS})

    by_pair = index.pair_facet_candidates(variables=variables, bound={}, pair_roles=pair_roles)

    assert by_pair
    for (variable, dcids), facets in by_pair.items():
        bound = {role: frozenset({dcid}) for role, dcid in zip(pair_roles, dcids, strict=True)}
        (expected,) = index.filter_candidates(variables=[variable], bound=bound)
        assert facets == expected.facets


def test_pair_facet_candidates_respect_the_bound_roles(index) -> None:
    by_pair = index.pair_facet_candidates(
        variables=[V1], bound={"recipient": frozenset({KEN})}, pair_roles=("recipient",)
    )

    assert {dcids for _variable, dcids in by_pair} == {(KEN,)}


@pytest.mark.parametrize("pair_roles", [("recipient",), ("recipient", "donor")])
@pytest.mark.parametrize(
    ("bound", "years"),
    [({}, (None, None)), ({}, (2015, 2020)), ({"recipient": frozenset({KEN})}, (None, None))],
    ids=["every_year", "a_range", "a_bound_recipient"],
)
def test_pair_count_counts_the_pairs_pair_facet_candidates_returns(
    index, pair_roles, bound, years
) -> None:
    variables = sorted({row[0] for row in ROWS})
    first_year, last_year = years
    arguments = {
        "variables": variables,
        "bound": bound,
        "pair_roles": pair_roles,
        "first_year": first_year,
        "last_year": last_year,
    }

    assert index.pair_count(**arguments) == len(index.pair_facet_candidates(**arguments))


def test_pair_count_is_zero_without_a_row(index) -> None:
    assert index.pair_count(variables=["unknown"], bound={}, pair_roles=("recipient",)) == 0


@pytest.mark.parametrize("pair_roles", [("recipient",), ("recipient", "donor")])
def test_a_range_selects_pairs_holding_data_in_it_and_keeps_their_facets_from_every_year(
    pair_roles,
) -> None:
    other = "other-facet"
    idx = _window_index(
        [
            (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2005, 2020, 2021, 2022]),
            (WINDOW_SV, other, FRA, KEN, [2005]),
            (WINDOW_SV, WINDOW_FACET, DEU, ETH, [2000]),
        ]
    )
    kenya = (KEN,) if pair_roles == ("recipient",) else (KEN, FRA)

    def pairs(first_year: int | None, last_year: int | None):
        return idx.pair_facet_candidates(
            variables=[WINDOW_SV],
            bound={},
            pair_roles=pair_roles,
            first_year=first_year,
            last_year=last_year,
        )

    def count(first_year: int | None, last_year: int | None) -> int:
        return idx.pair_count(
            variables=[WINDOW_SV],
            bound={},
            pair_roles=pair_roles,
            first_year=first_year,
            last_year=last_year,
        )

    by_pair = pairs(2020, 2022)

    assert list(by_pair) == [(WINDOW_SV, kenya)]
    assert [
        (f.facet_id, f.first_year, f.last_year, f.n_obs) for f in by_pair[WINDOW_SV, kenya]
    ] == [
        (other, 2005, 2005, 1),
        (WINDOW_FACET, 2005, 2022, 4),
    ]
    assert count(2020, 2022) == 1
    assert len(pairs(None, None)) == count(None, None) == 2


_OTHER_METHOD_FACET = "other-method-facet"


@pytest.mark.parametrize(
    ("read", "expected", "kept"),
    [
        pytest.param(
            {},
            {(WINDOW_SV, KEN, FRA): [2005, 2020, 2021, 2022], (WINDOW_SV, ETH, DEU): [2000]},
            KeptFacets(frozenset({WINDOW_FACET, _OTHER_METHOD_FACET}), groups=2),
            id="every-year",
        ),
        pytest.param(
            {"first_year": 2020, "last_year": 2022},
            {(WINDOW_SV, KEN, FRA): [2020, 2021, 2022]},
            KeptFacets(frozenset({WINDOW_FACET}), groups=1),
            id="a-range",
        ),
        pytest.param(
            {"latest": {}},
            {(WINDOW_SV, KEN, FRA): [2022]},
            KeptFacets(frozenset({WINDOW_FACET, _OTHER_METHOD_FACET}), groups=2),
            id="latest-keeps-the-variables-latest-year",
        ),
        pytest.param(
            {"latest": {WINDOW_SV: 2005}},
            {(WINDOW_SV, KEN, FRA): [2005]},
            KeptFacets(frozenset({WINDOW_FACET, _OTHER_METHOD_FACET}), groups=2),
            id="latest-keeps-the-elected-year",
        ),
        pytest.param(
            {"admits": lambda _variable, facet: facet != WINDOW_FACET},
            {(WINDOW_SV, KEN, FRA): [2005]},
            KeptFacets(frozenset({_OTHER_METHOD_FACET}), groups=1),
            id="an-admitted-facet",
        ),
    ],
)
def test_series_years_or_each_series_facets(read, expected, kept) -> None:
    """Under `latest` the variable serves 2022 alone, so ETH, whose latest year is 2000, serves
    nothing.
    """
    table, horizon = coverage_table(
        [
            (WINDOW_SV, WINDOW_FACET, FRA, KEN, [2005, 2020, 2021, 2022]),
            (WINDOW_SV, _OTHER_METHOD_FACET, FRA, KEN, [2005]),
            (WINDOW_SV, WINDOW_FACET, DEU, ETH, [2000]),
        ]
    )
    idx = CoverageIndex(
        table,
        _WINDOW_ROLE_NAMES,
        {
            WINDOW_FACET: FacetMetadata(provenance_id="p", observation_period="P1Y"),
            _OTHER_METHOD_FACET: FacetMetadata(
                provenance_id="p", measurement_method="Other", observation_period="P1Y"
            ),
        },
        horizon=horizon,
    )

    found = idx.series_years(variables=[WINDOW_SV], **read)

    assert found is not None
    epoch = idx.horizon.epoch_year
    assert dict(zip(found.keys(), found.year_bits(), strict=True)) == {
        key: sum(1 << (year - epoch) for year in years) for key, years in expected.items()
    }
    assert found.variables == {WINDOW_SV: kept}


@pytest.mark.parametrize("include", [frozenset(), frozenset({"projected"})])
@pytest.mark.parametrize("window", [(None, None), (2020, 2022), (2023, 2024), (2027, 2030)])
@pytest.mark.parametrize("donor", [FRA, ETH])
def test_has_series_agrees_with_the_groups_series_years_finds(donor, window, include) -> None:
    table, horizon = coverage_table(
        [
            (WINDOW_SV, _IDS_REPORTED, FRA, KEN, [2020, 2021, 2022]),
            (WINDOW_SV, _IDS_ESTIMATED, FRA, KEN, [2027, 2028]),
        ]
    )
    facets = {
        _IDS_REPORTED: FacetMetadata(provenance_id=_IDS_PROVENANCE, unit="USD"),
        _IDS_ESTIMATED: FacetMetadata(
            provenance_id=_IDS_PROVENANCE, measurement_method="Estimated", unit="USD"
        ),
    }
    idx = CoverageIndex(table, _WINDOW_ROLE_NAMES, facets, horizon=horizon)
    read = {
        "variables": [WINDOW_SV],
        "bound": {"donor": frozenset({donor})},
        "first_year": window[0],
        "last_year": window[1],
        "include": include,
    }

    has = idx.has_series(**read)

    assert has is (idx.series_years(**read) is not None)
    reported = window in ((None, None), (2020, 2022))
    projected = window == (2027, 2030) and "projected" in include
    assert has is (donor == FRA and (reported or projected))


def test_a_scoped_read_keeps_the_admitted_provenances_facets_judging_each_provenance_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = "provenance/Other"
    table, horizon = coverage_table(ROWS)
    idx = CoverageIndex(
        table,
        ROLE_NAMES,
        {
            FACET_ACTUALS: FacetMetadata(provenance_id=CRS_PROVENANCE, observation_period="P1Y"),
            FACET_PROJECTED: FacetMetadata(provenance_id=other, observation_period="P1Y"),
        },
        horizon=horizon,
    )
    asked: list[str] = []
    admits = FakeCatalogue.admits_in_scope

    def counted(self: FakeCatalogue, provenance: str) -> bool:
        asked.append(provenance)
        return admits(self, provenance)

    monkeypatch.setattr(FakeCatalogue, "admits_in_scope", counted)
    built: list[object] = []
    array = coverage_index_module.pa.array
    monkeypatch.setattr(
        coverage_index_module.pa, "array", lambda *a, **k: built.append(a[0]) or array(*a, **k)
    )

    with bound_catalogue(FakeCatalogue().scoped(frozenset({CRS_PROVENANCE}))):
        crs = idx.admitted_pairs(variable=V1)
    with bound_catalogue(FakeCatalogue().scoped(frozenset({CRS_PROVENANCE}))):
        again = idx.admitted_pairs(variable=V1)
    with bound_catalogue(FakeCatalogue().scoped(frozenset({other}))):
        projected = idx.admitted_pairs(variable=V1)

    assert crs == again == {FACET_ACTUALS: frozenset({(FRA, KEN), (DEU, KEN), (FRA, ETH)})}
    assert projected == {FACET_PROJECTED: frozenset({(FRA, KEN)})}
    assert sorted(asked) == sorted([CRS_PROVENANCE, other] * 3)
    assert built == [[FACET_ACTUALS], [FACET_PROJECTED]]


# Rows span two mask words, split at 2024, and are out of `(variable, facet_id)` order.
_YEARS_HELD_ROWS: list[tuple[str, str, str, str, list[int]]] = [
    (_SECOND_SV, _OTHER_FACET, FRA, KEN, [2049]),
    (WINDOW_SV, WINDOW_FACET, FRA, KEN, list(range(1960, 2031))),
    (WINDOW_SV, _OTHER_FACET, DEU, KEN, [1961, 2023, 2024, 2040]),
    (_SECOND_SV, WINDOW_FACET, DEU, ETH, [1975, 2010]),
    (WINDOW_SV, WINDOW_FACET, DEU, ETH, [2000, 2024, 2025]),
    (_SECOND_SV, WINDOW_FACET, FRA, KEN, [1975, 2047]),
]
_YEARS_HELD_PROVENANCES = {WINDOW_FACET: CRS_PROVENANCE, _OTHER_FACET: "provenance/Other"}


def _reference_years(variables: Sequence[str], facets: Sequence[str]) -> dict[int, int]:
    series: dict[int, set[tuple[str, str, str]]] = {}
    for variable, facet, donor, recipient, years in _YEARS_HELD_ROWS:
        if variable in variables and facet in facets:
            for year in years:
                series.setdefault(year, set()).add((variable, recipient, donor))
    return {year: len(held) for year, held in series.items()}


@pytest.mark.parametrize(
    ("variables", "scope"),
    [
        ([WINDOW_SV], None),
        ([_SECOND_SV], None),
        ([_SECOND_SV, WINDOW_SV, "Unknown"], None),
        (["Unknown"], None),
        ([WINDOW_SV, _SECOND_SV], CRS_PROVENANCE),
        ([WINDOW_SV, _SECOND_SV], "provenance/Other"),
    ],
)
def test_years_held_and_series_by_year_match_a_row_by_row_count(
    variables: list[str], scope: str | None
) -> None:
    table, horizon = coverage_table(_YEARS_HELD_ROWS)
    idx = CoverageIndex(
        table,
        _ELECTION_ROLE_NAMES,
        {
            facet: FacetMetadata(provenance_id=provenance, observation_period="P1Y")
            for facet, provenance in _YEARS_HELD_PROVENANCES.items()
        },
        horizon=horizon,
    )
    facets = [f for f, p in _YEARS_HELD_PROVENANCES.items() if scope is None or p == scope]
    expected = _reference_years(variables, facets)
    window = range(horizon.epoch_year - 1, horizon.max_year + 2)

    def read() -> tuple[frozenset[int], dict[int, int]]:
        counts = idx.series_by_year(variables=variables, first_year=window[0], last_year=window[-1])
        return idx.years_held(variables=variables), counts

    if scope is None:
        held, counts = read()
    else:
        with bound_catalogue(FakeCatalogue().scoped(frozenset({scope}))):
            held, counts = read()

    assert held == frozenset(expected)
    assert counts == {year: expected.get(year, 0) for year in window}


def test_provenance_years_or_every_series_of_the_provenance_across_mask_words() -> None:
    table, horizon = coverage_table(_YEARS_HELD_ROWS)
    idx = CoverageIndex(
        table,
        _ELECTION_ROLE_NAMES,
        {
            facet: FacetMetadata(provenance_id=provenance, observation_period="P1Y")
            for facet, provenance in _YEARS_HELD_PROVENANCES.items()
        },
        horizon=horizon,
    )
    variables = [WINDOW_SV, _SECOND_SV]

    for facet, provenance in _YEARS_HELD_PROVENANCES.items():
        assert idx.provenance_years(provenance) == frozenset(_reference_years(variables, [facet]))
    assert idx.provenance_years("provenance/Unknown") == frozenset()


@pytest.mark.parametrize(
    ("bound", "scoped"),
    [
        ({}, False),
        ({"recipient": frozenset({KEN})}, False),
        ({"recipient": frozenset()}, False),
        ({}, True),
    ],
    ids=["unbound", "bound-recipient", "bound-to-nothing", "source-scoped"],
)
def test_series_provenances_names_each_series_filer_whatever_the_scope(
    bound: dict[str, frozenset[str]], scoped: bool
) -> None:
    """Who files a series is a release fact, so a source scope hides no filer."""
    table, horizon = coverage_table(_YEARS_HELD_ROWS)
    idx = CoverageIndex(
        table,
        _ELECTION_ROLE_NAMES,
        {WINDOW_FACET: FacetMetadata(provenance_id=CRS_PROVENANCE, observation_period="P1Y")},
        horizon=horizon,
    )
    expected = {
        (variable, donor, recipient, CRS_PROVENANCE if facet == WINDOW_FACET else None)
        for variable, facet, donor, recipient, _years in _YEARS_HELD_ROWS
        if variable == WINDOW_SV and recipient in bound.get("recipient", {recipient})
    }

    variables = [WINDOW_SV, "FixtureStatVar_Unknown"]

    def read() -> tuple[pa.Table, frozenset[str | None]]:
        return (
            idx.series_provenances(variables=variables, bound=bound),
            idx.filers(variables=variables, bound=bound),
        )

    if scoped:
        with bound_catalogue(FakeCatalogue().scoped(frozenset({CRS_PROVENANCE}))):
            found, filers = read()
    else:
        found, filers = read()

    assert found.column_names == ["variable", "donor", "recipient", "provenance"]
    assert {
        (row["variable"], row["donor"], row["recipient"], row["provenance"])
        for row in found.to_pylist()
    } == expected
    assert found.num_rows == len(expected)
    assert filers == {provenance for *_series, provenance in expected}


@pytest.mark.parametrize("packed", [True, False], ids=["packed-keys", "row-matrix"])
@pytest.mark.parametrize("open_roles", [(), ("donor",)], ids=["keyed", "open-donor"])
@pytest.mark.parametrize("unnamed", [False, True], ids=["named-facets", "unnamed-facet"])
@pytest.mark.parametrize(
    "provenances",
    [frozenset({CRS_PROVENANCE, "provenance/Other"}), frozenset({CRS_PROVENANCE})],
    ids=["both-filers", "one-filer"],
)
def test_series_filers_counts_and_names_what_series_provenances_lists(
    provenances: frozenset[str],
    unnamed: bool,
    open_roles: tuple[str, ...],
    packed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An open role folds its values into one key, so a variable filed at two donors counts once."""
    if not packed:
        monkeypatch.setattr(key_codes, "fits", lambda widths: False)
    table, horizon = coverage_table(_YEARS_HELD_ROWS)
    named = {WINDOW_FACET: CRS_PROVENANCE} if unnamed else _YEARS_HELD_PROVENANCES
    idx = CoverageIndex(
        table,
        _ELECTION_ROLE_NAMES,
        {
            facet: FacetMetadata(provenance_id=provenance, observation_period="P1Y")
            for facet, provenance in named.items()
        },
        horizon=horizon,
    )
    groups = {WINDOW_SV: 0, _SECOND_SV: 1}
    listed = [
        row
        for row in idx.series_provenances(variables=list(groups)).to_pylist()
        if row["provenance"] is None or row["provenance"] in provenances
    ]
    by_filer: dict[tuple[int, str | None, str, str | None], set[str]] = {}
    by_key: dict[tuple[int, str | None, str], set[str]] = {}
    by_series: dict[tuple[str, str, str], set[str | None]] = {}
    for row in listed:
        donor = None if open_roles else row["donor"]
        key = (groups[row["variable"]], donor, row["recipient"])
        by_filer.setdefault((*key, row["provenance"]), set()).add(row["variable"])
        by_key.setdefault(key, set()).add(row["variable"])
        by_series.setdefault((row["variable"], row["donor"], row["recipient"]), set()).add(
            row["provenance"]
        )
    queries = [
        *sorted(by_series),
        (WINDOW_SV, FRA, ETH),
        ("FixtureStatVar_Unknown", FRA, KEN),
    ]
    observed = pa.table(
        {
            column: [query[position] for query in queries]
            for position, column in enumerate(("variable", "donor", "recipient"))
        }
    )

    found = idx.series_filers(
        variables=groups, provenances=provenances, open_roles=open_roles, observed=observed
    )

    assert {
        (row["group"], row["donor"], row["recipient"], row["provenance"]): (
            row["series"],
            row["key_series"],
        )
        for row in found.counts.to_pylist()
    } == {key: (len(variables), len(by_key[key[:3]])) for key, variables in by_filer.items()}
    assert found.counts.num_rows == len(by_filer)
    named_filers: dict[int, set[str | None]] = {}
    for row in found.observed.to_pylist():
        named_filers.setdefault(row["observed"], set()).add(row["provenance"])
    expected_filers: dict[int, set[str | None]] = {}
    for position, (variable, donor, recipient) in enumerate(queries):
        for (v, d, r), filers in by_series.items():
            if v == variable and r == recipient and (open_roles or d == donor):
                expected_filers.setdefault(position, set()).update(filers)
    assert named_filers == expected_filers
    assert found.observed.num_rows == sum(len(filers) for filers in expected_filers.values())


class _StandInCodeIndex:
    def dataset_of(self, provenance_id: str) -> str:
        return provenance_id


def test_a_code_index_reused_across_coverage_swaps_keeps_no_dead_coverage_facets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code_index = _StandInCodeIndex()
    monkeypatch.setattr(
        "dfo_data_tools.indexes.series_coverage.reads.held_cut.get_index", lambda: code_index
    )
    metadata = {WINDOW_FACET: FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD")}
    built: list[weakref.ref[np.ndarray]] = []

    for years in range(1, 4):
        view = election_index(donor_rows(WINDOW_SV, {2025: years}), metadata)
        built.append(weakref.ref(view._cut.held_facets().provenance))
        del view
        gc.collect()

    assert [ref() for ref in built] == [None, None, None]
