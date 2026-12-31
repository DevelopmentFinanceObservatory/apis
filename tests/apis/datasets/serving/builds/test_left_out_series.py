"""Which series a `latest` read leaves out, and which of them a version names."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import pyarrow as pa

from dfo_apis.datasets.serving.builds.left_out_series import LISTED, series_left_out
from dfo_data_tools.indexes.series_coverage.coverage_types import MissingYear
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import LatestYear, ReadSeries, RequestedWindow
from tests.apis.search.support._fake_coverage import build_coverage_index

_FLOW = RoleNames(donor="provider", recipient="recipient")
_DEBT = RoleNames(donor="creditor", recipient="debtor")
_BY_PROVIDER = RoleNames(donor="provider", recipient=None)
_TOTALS = frozenset({"EUTotal"})


def _left_out(
    held: Mapping[str, tuple[RoleNames, Mapping[str, int]]],
    *,
    unserved: Sequence[str] = (),
    unindexed: Sequence[str] = (),
    totals_left_out: bool = False,
):
    """What a read of 2024 leaves out of `held`: by variable, its role names and the last year of
    each provider, all to Kenya where the variable has recipients."""
    index = build_coverage_index(
        [
            (variable, "f", provider, "country/KEN" if names.recipient else ABSENT_ENTITY, [year])
            for variable, (names, years) in held.items()
            for provider, year in years.items()
        ],
        role_names={variable: names for variable, (names, _) in held.items()},
        facet_metadata={"f": FacetMetadata(provenance_id="p", measurement_method=None, unit="USD")},
    )
    requests = [
        MaterialisationRequest(
            stat_var=f"dcid:{variable}",
            role_bindings={},
            declared_roles=held[variable][0].declared if variable in held else _FLOW.declared,
            facet_bindings={},
            window=RequestedWindow(kind="latest"),
        )
        for variable in (*held, *unindexed)
    ]
    result = SimpleNamespace(
        coverage=SimpleNamespace(window={"start_year": 2024, "end_year": 2024}),
        read_series={each.stat_var: ReadSeries(facet_ids=("f",)) for each in requests},
        latest_years={
            f"dcid:{variable}": LatestYear(
                elected=2024, served=None if variable in unserved else 2024
            )
            for variable in (*held, *unindexed)
        },
        latest_served={
            f"dcid:{variable}": pa.table(
                {
                    role: pa.array([party for party, year in years.items() if year == 2024])
                    if role == names.donor
                    else pa.array(["country/KEN" for year in years.values() if year == 2024])
                    for role in names.declared
                },
                schema=pa.schema([(role, pa.string()) for role in names.declared]),
            )
            for variable, (names, years) in held.items()
        },
    )
    parties = {each: SimpleNamespace(kind_over=lambda *_: "total") for each in _TOTALS}
    return series_left_out(
        result,
        requests=requests,
        index=index,
        code_index=SimpleNamespace(parties=parties, statvar_provenances=lambda _: ("p",)),
        totals_left_out=totals_left_out,
    )


def test_the_series_of_a_variable_that_served_nothing_take_no_place_in_the_list():
    left_out = _left_out(
        {
            "Dropped": (_FLOW, {f"country/D{each:03}": 2023 for each in range(LISTED)}),
            "Served": (_FLOW, {"country/FRA": 2024, "country/ITA": 2020}),
        },
        unserved=["Dropped"],
    )

    assert left_out.counted == MissingYear(series=LISTED + 1, start_year=2020, end_year=2023)
    assert [each.refs for each in left_out.listed] == [("country/ITA", "country/KEN", "Served")]


def test_variables_of_other_role_names_are_counted_together():
    left_out = _left_out(
        {
            "Aid": (_FLOW, {"country/FRA": 2024, "country/ITA": 2021, "EUTotal": 2010}),
            "Debt": (_DEBT, {"country/CHN": 2024, "country/IND": 2022}),
            "Raised": (_BY_PROVIDER, {"country/FRA": 2024, "country/ITA": 2021}),
        },
        totals_left_out=True,
    )

    assert left_out.counted == MissingYear(series=3, start_year=2021, end_year=2022)
    assert [(each.refs, each.last_year) for each in left_out.listed] == [
        (("country/IND", "country/KEN", "Debt"), 2022),
        (("country/ITA", "Raised"), 2021),
        (("country/ITA", "country/KEN", "Aid"), 2021),
    ]


def test_nothing_is_counted_beside_a_variable_that_cannot_be():
    held = {"Aid": (_FLOW, {"country/FRA": 2024, "country/ITA": 2021})}

    assert _left_out(held).counted is not None
    assert _left_out(held, unindexed=["Unknown"]).counted is None


def test_the_list_is_the_first_of_every_series_by_year_and_name():
    years = {f"country/D{each:03}": 2010 + each % 3 for each in range(3 * LISTED)}

    left_out = _left_out({"Aid": (_FLOW, years)})

    first = sorted(years, key=lambda party: (-years[party], party))[:LISTED]
    assert [each.refs for each in left_out.listed] == [(party, "country/KEN") for party in first]
    assert left_out.counted == MissingYear(series=3 * LISTED, start_year=2010, end_year=2012)
