"""Whether a role-bearing shape holds a series at given places counts the years a read of
the window serves (`coverage_series.series_held`). A series holding only its source's
partial year is held by a window opting in to it, and by no other. A part judges its words'
window before its answer settles the opt-in, so it counts every held-back year its request
may serve (`coverage_series.requested_window`). The span a passed-over total states
(`coverage_series.series_span`) leaves out the same years."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from search.engine.region.coverage_series import requested_window, series_held, series_span
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    dev_provenance_nodes,
    documenting,
)
from tests.data_tools.indexes.series_coverage.support import KEN
from tests.data_tools.indexes.series_coverage.test_index import (
    CRS_PROVENANCE,
    WINDOW_FACET,
    WINDOW_SV,
    donor,
    donor_rows,
    election_index,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_NAMED = DateRequest(
    window=TimeWindow(start_year=2020, end_year=2025),
    latest=False,
    reads_held=frozenset({"partial", "projected"}),
)


@pytest.mark.parametrize(
    ("window", "held"),
    [
        pytest.param(None, False, id="every-year"),
        pytest.param(TimeWindow(start_year=2020, end_year=2025), False, id="range"),
        pytest.param(
            TimeWindow(start_year=2020, end_year=2025, include=["partial"]), True, id="opted-in"
        ),
        pytest.param(requested_window(_NAMED), True, id="named-before-settling"),
    ],
)
def test_a_series_holding_only_its_partial_year_is_held_where_a_read_serves_it(
    window: TimeWindow | None, held: bool
) -> None:
    """One CRS donor's series into Kenya holds only 2025, which CRS marks partial."""
    index = election_index(
        donor_rows(WINDOW_SV, {2025: 1}),
        {WINDOW_FACET: FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD")},
    )
    crs = {CRS_PROVENANCE: dev_provenance_nodes()[CRS_PROVENANCE]}

    with bound_catalogue(documenting(crs)):
        found = series_held(
            index,
            variables=[WINDOW_SV],
            bound={"origin": [donor(0)], "destination": [KEN]},
            window=window,
        )

    assert found is held


@pytest.mark.parametrize(
    ("window", "span"),
    [
        pytest.param(None, (2023, 2024), id="every-year"),
        pytest.param(TimeWindow(start_year=2026, end_year=2027), (2023, 2024), id="range"),
        pytest.param(
            TimeWindow(start_year=2026, end_year=2027, include=["partial"]),
            (2023, 2025),
            id="opted-in",
        ),
    ],
)
def test_a_series_span_ends_before_the_partial_year_a_read_holds_back(
    window: TimeWindow | None, span: tuple[int, int]
) -> None:
    """One CRS donor's series into Kenya holds 2023 to 2025, and CRS marks 2025 partial."""
    index = election_index(
        donor_rows(WINDOW_SV, {2023: 1, 2024: 1, 2025: 1}),
        {WINDOW_FACET: FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD")},
    )
    crs = {CRS_PROVENANCE: dev_provenance_nodes()[CRS_PROVENANCE]}

    with bound_catalogue(documenting(crs)):
        found = series_span(
            index,
            variables=[WINDOW_SV],
            bound={"origin": [donor(0)], "destination": [KEN]},
            window=window,
        )

    assert found == span


@pytest.mark.parametrize("place", [KEN, "unknown"])
@pytest.mark.parametrize("years", [(None, None), (2025, 2025), (2026, 2028)])
@pytest.mark.parametrize("include", [frozenset(), frozenset({"partial", "projected"})])
def test_availability_matches_full_series_read(place, years, include):
    index = election_index(
        donor_rows(WINDOW_SV, {2023: 2, 2025: 1}),
        {WINDOW_FACET: FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD")},
    )
    crs = {CRS_PROVENANCE: dev_provenance_nodes()[CRS_PROVENANCE]}
    with bound_catalogue(documenting(crs)):
        full = index.series_years(
            variables=[WINDOW_SV],
            bound={"recipient": frozenset({place})},
            first_year=years[0],
            last_year=years[1],
            include=include,
        )
        assert index.has_series(
            variables=[WINDOW_SV],
            bound={"recipient": frozenset({place})},
            first_year=years[0],
            last_year=years[1],
            include=include,
        ) is (full is not None)
