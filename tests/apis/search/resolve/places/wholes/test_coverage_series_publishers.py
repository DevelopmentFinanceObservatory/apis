"""The provenances filing a series at given places come from one read of the coverage index
(`coverage_series._filing_provenances`), as one read per provenance would name them."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.resolve.places.wholes.coverage_series import _filing_provenances
from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from tests.data_tools.indexes.series_coverage.support import KEN
from tests.data_tools.indexes.series_coverage.test_index import WINDOW_SV, donor, election_index

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _publisher(i: int) -> str:
    return f"provenance/IATIPublisher{i:03d}"


def _index(publishers: int) -> CoverageIndex:
    """Publisher `i` files from donor `i` into Kenya the years 2020 + i % 3 and 2023."""
    rows = [
        (WINDOW_SV, f"facet-{i}", donor(i), KEN, [2020 + i % 3, 2023]) for i in range(publishers)
    ]
    metadata = {f"facet-{i}": FacetMetadata(provenance_id=_publisher(i)) for i in range(publishers)}
    return election_index(rows, metadata)


def _one_read_per_provenance(
    coverage: CoverageIndex,
    bound: BoundRoles,
    provenances: frozenset[str],
    window: TimeWindow | None,
) -> frozenset[str]:
    """The reference: a read of the index for each provenance."""
    metadata = coverage.facet_metadata

    def files(provenance: str) -> bool:
        def admits(_variable: str, facet: str) -> bool:
            named = metadata.get(facet)
            return named is not None and named.provenance_id == provenance

        return (
            coverage.series_years(
                variables=[WINDOW_SV],
                bound=bound,
                admits=admits,
                first_year=None if window is None else window.start_year,
                last_year=None if window is None else window.end_year,
                include=frozenset() if window is None else window.opt_in,
            )
            is not None
        )

    return frozenset(provenance for provenance in provenances if files(provenance))


@pytest.mark.parametrize("publishers", [0, 1, 2, 7])
@pytest.mark.parametrize(
    "window",
    [
        pytest.param(None, id="every-year"),
        pytest.param(TimeWindow(start_year=2020, end_year=2021), id="early-years"),
        pytest.param(TimeWindow(start_year=2022, end_year=2022), id="year-no-one-files"),
        pytest.param(TimeWindow(start_year=2023, end_year=2023), id="year-all-file"),
    ],
)
@pytest.mark.parametrize(
    "bound",
    [
        pytest.param({"recipient": frozenset({KEN})}, id="recipient"),
        pytest.param({"donor": frozenset({donor(0), donor(3)})}, id="two-donors"),
        pytest.param({"donor": frozenset({donor(1)}), "recipient": frozenset({KEN})}, id="both"),
        pytest.param({"donor": frozenset({"country/NONE"})}, id="no-place-files"),
    ],
)
def test_one_read_names_the_provenances_a_read_each_would(
    publishers: int, window: TimeWindow | None, bound: BoundRoles
) -> None:
    """Held-back years and the window cut a provenance's rows alone, so the facets one read
    keeps name the provenances that file. An unnamed provenance never counts."""
    coverage = _index(publishers)
    asked = frozenset(_publisher(i) for i in range(publishers + 1))

    found = _filing_provenances(
        coverage, variables=[WINDOW_SV], bound=bound, provenances=asked, window=window
    )

    assert found == _one_read_per_provenance(coverage, bound, asked, window)


def test_no_provenance_asked_names_none() -> None:
    found = _filing_provenances(
        _index(3),
        variables=[WINDOW_SV],
        bound={"recipient": frozenset({KEN})},
        provenances=frozenset(),
        window=None,
    )

    assert found == frozenset()


def test_the_window_leaves_the_provenances_filing_inside_it() -> None:
    """Publishers 0 and 3 file 2020; 1 files 2021; 2 files 2022; all file 2023."""
    found = _filing_provenances(
        _index(4),
        variables=[WINDOW_SV],
        bound={"recipient": frozenset({KEN})},
        provenances=frozenset(_publisher(i) for i in range(4)),
        window=TimeWindow(start_year=2020, end_year=2020),
    )

    assert found == {_publisher(0), _publisher(3)}
