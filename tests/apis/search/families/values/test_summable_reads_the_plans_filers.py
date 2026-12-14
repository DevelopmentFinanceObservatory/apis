"""Search marks a sum over a dataset of reporting organisations summable only where the
Datasets collapse of the same frame sums it.

Search judges the filers of the read plan's StatVars under its bound roles
(`walked_members.apply_slot_summability`, `CoverageIndex.filers`), and the collapse judges the
filers of the series a short total lacks (`dfo_apis.datasets.frames.reporter_checks.ReporterCheck`). Each case
builds the Ledger coverage and a frame of Kenya's rows, computes Search's flag for a plan
bound to Kenya, and runs the real collapse.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from dfo_apis.search.families.values.walked_members import apply_slot_summability
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError
from tests.apis.datasets.render.test_render_groupby_declaration import (
    _LEDGER_IDENTITY,
    _NORTH,
    _SOUTH,
    _ledger_index,
    _reported,
    _sum_ledger,
)
from tests.apis.search.support._builders import unbound_slot
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.release.support import serving_index

_WINDOW = range(2021, 2024)
_KENYA = "country/KEN"
_UNNAMED_FACET = "facetUnnamed"


def _coverage(
    *series: tuple[str, str, str | None, Sequence[int]],
    named: Sequence[str] = ("SV_health", "SV_malaria"),
) -> CoverageIndex:
    """The release coverage of the Ledger `series`, each a `(StatVar, recipient, member
    provenance or None, years)` from the USA, a facet per member provenance and one naming
    no provenance for None. Only the `named` StatVars carry role names."""
    facets = {member: f"facet{member.removeprefix('provenance/')}" for member in (_NORTH, _SOUTH)}
    return build_coverage_index(
        [
            (stat_var, facets[member] if member else _UNNAMED_FACET, "country/USA", to, years)
            for stat_var, to, member, years in series
        ],
        role_names={
            stat_var: RoleNames(donor="financingProvider", recipient="financingRecipient")
            for stat_var in named
        },
        facet_metadata={
            **{
                facet: FacetMetadata(
                    provenance_id=member,
                    measurement_method=None,
                    unit="USD",
                    observation_period="P1Y",
                )
                for member, facet in facets.items()
            },
            _UNNAMED_FACET: FacetMetadata(
                provenance_id=None, measurement_method=None, unit="USD", observation_period="P1Y"
            ),
        },
    )


@pytest.mark.parametrize(
    ("coverage", "rows", "sums"),
    [
        pytest.param(
            # South files only to Uganda and holds nothing in 2022. Kenya's 2022 total lacks
            # North's malaria row, which North, holding 2022, reads as zero.
            _coverage(
                ("SV_health", _KENYA, _NORTH, [2021, 2022, 2023]),
                ("SV_malaria", _KENYA, _NORTH, [2021, 2023]),
                ("SV_health", "country/UGA", _SOUTH, [2021]),
            ),
            (
                *(("SV_health", str(year), 10.0, _NORTH) for year in _WINDOW),
                ("SV_malaria", "2021", 4.0, _NORTH),
                ("SV_malaria", "2023", 4.0, _NORTH),
            ),
            True,
            id="member-outside-the-bound-roles-lacks-a-year",
        ),
        pytest.param(
            # South files malaria to Kenya and holds nothing in 2022, so Kenya's 2022 total,
            # which lacks it, is unknown.
            _coverage(
                ("SV_health", _KENYA, _NORTH, [2021, 2022, 2023]),
                ("SV_malaria", _KENYA, _SOUTH, [2021, 2023]),
            ),
            (
                *(("SV_health", str(year), 10.0, _NORTH) for year in _WINDOW),
                ("SV_malaria", "2021", 4.0, _SOUTH),
                ("SV_malaria", "2023", 4.0, _SOUTH),
            ),
            False,
            id="filer-lacks-a-year",
        ),
        pytest.param(
            # A facet naming no provenance files malaria to Kenya, so its absence from each
            # total has no known publisher.
            _coverage(
                ("SV_health", _KENYA, _NORTH, [2021, 2022, 2023]),
                ("SV_malaria", _KENYA, None, [2021, 2022, 2023]),
            ),
            tuple(("SV_health", str(year), 10.0, _NORTH) for year in _WINDOW),
            False,
            id="null-provenance-facet",
        ),
        pytest.param(
            # The coverage holds malaria with no role names, so no total can place it.
            _coverage(
                ("SV_health", _KENYA, _NORTH, [2021, 2022, 2023]),
                ("SV_malaria", _KENYA, _NORTH, [2021, 2022, 2023]),
                named=("SV_health",),
            ),
            tuple(("SV_health", str(year), 10.0, _NORTH) for year in _WINDOW),
            False,
            id="stat-var-without-role-names",
        ),
    ],
)
def test_search_marks_a_sum_summable_only_where_the_collapse_sums(
    coverage: CoverageIndex, rows: tuple[tuple[str, str, float, str], ...], sums: bool
):
    index = _ledger_index(absent_zero=True)
    try:
        _sum_ledger(_reported(*rows), index=index, coverage=coverage)
    except RollupNotSummableError as refused:
        assert refused.precondition == "missing_members"
        served = False
    else:
        served = True
    with serving_index(index):
        (slot,) = apply_slot_summability(
            [unbound_slot("how", "crsPurpose", "crsPurpose")],
            _LEDGER_IDENTITY,
            years=_WINDOW,
            coverage=coverage,
            stat_vars=("SV_health", "SV_malaria"),
            bound={"recipient": frozenset({_KENYA})},
        )

    assert served is sums
    assert slot.summable is sums
