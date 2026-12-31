"""Checks the download facts a Spec states where the recorded mints
(`test_download_mint_contract`) do not reach: a member the release's coverage view does not hold,
a series whose facets carry no complete date list, and the licence. Also checks the years a
Spec's series hold data in (`answer_years`) on plans built directly."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Literal

import pytest

from dfo_apis.search.models.spec.coverage import (
    YearsWithData,
)
from dfo_apis.search.models.spec.resolved_facts import (
    DownloadLicence,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityBindingValue,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.download import (
    answer_recent_parties,
    answer_years,
    converted_headline,
    download_facts,
    window_free,
)
from dfo_apis.search.retrieval.materialise.role_resolve import role_plan
from dfo_apis.search.retrieval.plans import plan_series
from dfo_apis.search.retrieval.plans.coverage import answer_headline
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
    plan_pairs,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanRoles,
    PlanSeries,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    plan_standard,
    role_years,
)
from dfo_apis.search.retrieval.units.conversion import (
    UNDECIDED,
    CountConversion,
    CountedConversion,
    counted_conversion,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import ConversionCatalogue, RecipeTables
from dfo_apis.search.retrieval.units.rate_years import (
    FacetKey,
    converted_years,
    request_rate_years,
    served_keys,
)
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CardFacts, DatasetRef
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import (
    UnitRequest,
    bound_variable_breadth,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
)
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES
from search.engine.app import _note_breadth_fallback
from search.engine.region.convertibility import _reads_tables, facet_selections
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV = "Count_Person"
_PLACE = "country/KEN"
_PROVENANCE = "dc/base/Census"
_DATASET = "dc/d/Census"
_EMPTY_INDEX = build_coverage_index([], role_names={})


def _two_facet_plan(*, dated: bool) -> PairPlan:
    """Kenya's series in two facets of one provenance, method and unit, which one group
    serves: 2018 to 2020 and 2020 to 2022, five distinct years over six observations."""
    spans = {"annual": ("2018", "2019", "2020"), "yearly": ("2020", "2021", "2022")}
    facets = tuple(
        Facet(
            obs_count=3,
            earliest_date=dates[0],
            latest_date=dates[-1],
            facet_id=facet_id,
            provenance_id=_PROVENANCE,
            observation_period="P1Y" if facet_id == "annual" else None,
            dates=dates if dated else (),
        )
        for facet_id, dates in spans.items()
    )
    series = PlanSeries(stat_var=_SV, role_tuple=(("observationAbout", _PLACE),), candidates=facets)
    return plan_pairs(
        [series], share_latest_year=False, members=[_SV], years=None, declared=NO_DECLARED_POLICIES
    )


@pytest.mark.parametrize(
    ("dated", "rows", "exact"), [(True, 5, True), (False, 6, False)], ids=["dated", "undated"]
)
def test_a_series_in_two_facets_counts_its_dates_once(dated: bool, rows: int, exact: bool) -> None:
    """With every date listed the file's rows are the distinct dates; without, the facets'
    observation counts are an upper bound, since their dates can coincide."""
    download = download_facts(
        _two_facet_plan(dated=dated),
        _EMPTY_INDEX,
        requested_window=None,
        conversion=None,
        provenance=None,
    )

    assert (download.rows, download.rows_exact, download.series) == (rows, exact, 1)
    assert download.window == TimeWindow(start_year=2018, end_year=2022)


@pytest.mark.parametrize(
    ("earliest", "latest"),
    [(None, "2030"), ("2018", None), (None, None)],
    ids=["no_earliest", "no_latest", "no_dates"],
)
@pytest.mark.parametrize("dated_sibling", [False, True], ids=["alone", "beside_dated_facet"])
def test_a_series_with_an_unknown_bound_states_no_window(
    earliest: str | None, latest: str | None, dated_sibling: bool
) -> None:
    """A facet whose first or last date is unknown leaves the file's years unknown, also
    beside a facet whose span is known, whose bounds would otherwise stand for the series'."""
    facets = [
        Facet(
            obs_count=5,
            earliest_date=earliest,
            latest_date=latest,
            facet_id="partial",
            provenance_id=_PROVENANCE,
        )
    ]
    if dated_sibling:
        facets.append(
            Facet(
                obs_count=3,
                earliest_date="2018",
                latest_date="2020",
                facet_id="dated",
                provenance_id=_PROVENANCE,
                dates=("2018", "2019", "2020"),
            )
        )
    series = PlanSeries(
        stat_var=_SV, role_tuple=(("observationAbout", _PLACE),), candidates=tuple(facets)
    )
    plan = plan_pairs(
        [series], share_latest_year=False, members=[_SV], years=None, declared=NO_DECLARED_POLICIES
    )

    download = download_facts(
        plan, _EMPTY_INDEX, requested_window=None, conversion=None, provenance=None
    )

    assert download.series == 1
    assert download.window is None


def test_a_role_answer_reading_a_member_coverage_lacks_states_no_rows() -> None:
    """The mint reads the member from SDMX, so a count from coverage would understate."""
    plan = PairPlan(
        share_latest_year=False,
        members=("Amount_Uncovered",),
        years=None,
        roles=PlanRoles(
            bound={"donor": frozenset({"country/FRA"})},
            role_names={"donor": "financingProvider", "recipient": "financingRecipient"},
        ),
        declared=NO_DECLARED_POLICIES,
    )

    download = download_facts(
        plan, _EMPTY_INDEX, requested_window=None, conversion=None, provenance=None
    )

    assert (download.rows, download.rows_exact, download.series, download.window) == (
        None,
        False,
        None,
        None,
    )
    assert answer_years(plan, _EMPTY_INDEX, conversion=None, rates=None) is None


@pytest.mark.parametrize(
    ("listed", "facts", "expected"),
    [
        (True, CardFacts(license_type="Public Domain"), DownloadLicence(label="Public Domain")),
        (True, CardFacts(), None),
        (False, CardFacts(license_type="Public Domain"), None),
    ],
    ids=["licence", "no_licence", "unlisted_provenance"],
)
def test_the_licence_is_the_provenance_entry_s_in_the_catalogue(
    listed: bool, facts: CardFacts, expected: DownloadLicence | None
) -> None:
    row = provenance_row(_PROVENANCE, BASE, dataset=DatasetRef(ref=_DATASET, label="Census"))
    catalogue = (
        restrictive_catalogue(provenances=[row], dataset_facts={_DATASET: facts})
        if listed
        else restrictive_catalogue()
    )

    with bound_catalogue(catalogue):
        download = download_facts(
            _two_facet_plan(dated=True),
            _EMPTY_INDEX,
            requested_window=None,
            conversion=None,
            provenance=_PROVENANCE,
        )

    assert download.licence == expected


def _facet(facet_id: str, years: list[int], *, dated: bool = True) -> Facet:
    return Facet(
        obs_count=len(years),
        earliest_date=str(min(years)),
        latest_date=str(max(years)),
        facet_id=facet_id,
        provenance_id=_PROVENANCE,
        observation_period="P1Y",
        dates=tuple(str(y) for y in years) if dated else (),
    )


def _standard_plan(series: dict[str, list[Facet]], *, years: TimeWindow | None = None) -> PairPlan:
    """One series per place in `series`, each in its facets, read under `years`."""
    planned = [
        PlanSeries(stat_var=_SV, role_tuple=(("observationAbout", place),), candidates=tuple(f))
        for place, f in series.items()
    ]
    return plan_pairs(
        planned, share_latest_year=False, members=[_SV], years=years, declared=NO_DECLARED_POLICIES
    )


def _deflating(place: str, years: range) -> CountedConversion:
    """A constant-price conversion whose deflator for `place` holds `years`."""
    return CountedConversion(
        tables=RecipeTables(
            rate_years={},
            deflator_years={place: frozenset(years)},
            base_year_min=years[0],
            base_year_max=years[-1],
        ),
        recipe=RECIPE_BODIES["ConversionRecipeDAC"],
        natives=frozenset({"USD"}),
        base_year=None,
        deflator_role="observationAbout",
        target_role=None,
        named=(),
    )


_GAPPED = [2000, 2001, 2002, 2005, 2006]
_ZETA = "country/ZZZ"


@pytest.mark.parametrize(
    ("series", "conversion", "rates", "stated"),
    [
        pytest.param(
            {_PLACE: [_facet("a", _GAPPED)]},
            None,
            None,
            YearsWithData(start_year=2000, end_year=2006, gap_years=[2003, 2004]),
            id="dated-gap",
        ),
        pytest.param(
            {_PLACE: [_facet("a", _GAPPED), _facet("b", [2003, 2004], dated=False)]},
            None,
            None,
            YearsWithData(start_year=2000, end_year=2006),
            id="undated-span-ends-fill-the-gap",
        ),
        pytest.param(
            {_PLACE: [_facet("a", _GAPPED), _facet("b", [2007, 2009], dated=False)]},
            None,
            None,
            YearsWithData(start_year=2000, end_year=2009, gaps_known=False),
            id="dated-gaps-beside-an-undated-span",
        ),
        pytest.param(
            {_PLACE: [_facet("a", [2000, 2005], dated=False)]},
            None,
            None,
            YearsWithData(start_year=2000, end_year=2005, gaps_known=False),
            id="span-fallback-proves-no-middle",
        ),
        pytest.param(
            {_PLACE: [_facet("a", [2000, 2002, 2005], dated=False)]},
            None,
            frozenset({2001, 2002, 2004}),
            None,
            id="rates-inside-an-undated-span-prove-no-end",
        ),
        pytest.param(
            {_PLACE: [_facet("a", [2000, 2002, 2005], dated=False)]},
            None,
            frozenset({2000, 2003, 2005}),
            YearsWithData(start_year=2000, end_year=2005, gaps_known=False),
            id="rates-keeping-an-undated-span-s-ends",
        ),
        pytest.param({_PLACE: [_facet("a", _GAPPED)]}, UNDECIDED, None, None, id="undecided"),
        pytest.param({_PLACE: [_facet("a", _GAPPED)]}, None, UNDECIDED, None, id="undecided-rates"),
    ],
)
@pytest.mark.parametrize("index", [_EMPTY_INDEX, None], ids=["index", "no_index"])
def test_a_standard_plan_states_the_years_its_facets_hold(
    series: dict[str, list[Facet]],
    conversion: CountConversion,
    rates: frozenset[int] | Literal["undecided"] | None,
    stated: YearsWithData | None,
    index,
) -> None:
    """A facet listing its dates keeps its gaps (the member leaves them out when there
    are none). A facet listing none can hold every year of its own span and proves its first
    and last year. The years run from the first to the last year any facet can hold, stated
    only where some facet proves both, with gaps stated only where every year in range is
    proven or excluded. Rates inside an undated span leave its ends unproven. An undecidable
    conversion or rate states none. The facet metadata alone counts them, with or without a
    coverage index."""
    plan = _standard_plan(series)

    assert answer_years(plan, index, conversion=conversion, rates=rates) == stated


def test_an_undated_span_whose_last_date_the_partial_mark_moved_states_no_years(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partial mark on 2005 ends an undated 2000 to 2005 span at 2004, a year the facet
    may hold no point in, so the last year is unproven and no years are stated."""
    monkeypatch.setattr(
        plan_series,
        "facet_cut",
        lambda *, source, method, include=frozenset(): (
            lambda period: "2004" if period == "2005" else period
        ),
    )
    plan = _standard_plan({_PLACE: [_facet("a", [2000, 2002, 2005], dated=False)]})

    assert answer_years(plan, _EMPTY_INDEX, conversion=None, rates=None) is None


@pytest.mark.parametrize("stated_end", ["earliest_date", "latest_date"])
def test_an_incomplete_date_sample_does_not_bound_a_span(stated_end: str) -> None:
    """Two dates sampled from a facet that states one end leave the other end unknown, so
    no years are stated even though the sample alone would give 2019 to 2020."""
    bounds = {"earliest_date": None, "latest_date": None}
    bounds[stated_end] = "2019" if stated_end == "earliest_date" else "2020"
    facet = Facet(
        obs_count=3,
        facet_id="a",
        provenance_id=_PROVENANCE,
        observation_period="P1Y",
        dates=("2019", "2020"),
        dates_complete=False,
        **bounds,
    )
    plan = _standard_plan({_PLACE: [facet]})

    assert answer_years(plan, _EMPTY_INDEX, conversion=None, rates=None) is None


def test_a_standard_series_with_an_unknown_bound_states_no_years() -> None:
    """A facet whose first date is unknown leaves the years unknown, also beside a facet
    whose dates are known."""
    facet = Facet(
        obs_count=4,
        earliest_date=None,
        latest_date="2020",
        facet_id="a",
        provenance_id=_PROVENANCE,
        observation_period="P1Y",
    )
    plan = _standard_plan({_PLACE: [facet, _facet("b", _GAPPED)]})
    assert {f.facet_id for f in plan.held[0].group} == {"a", "b"}

    assert answer_years(plan, _EMPTY_INDEX, conversion=None, rates=None) is None


_FLOW = "Amount_Flow"
_FRA, _DEU, _KEN = "country/FRA", "country/DEU", "country/KEN"
_FLOW_ROLES = RoleNames(donor="financingProvider", recipient="financingRecipient")
_USD = "USDollar"


def test_a_role_plan_reading_a_member_coverage_lacks_states_no_years() -> None:
    """A plan reading a second member the index does not hold states no years, since the
    mint reads that member from SDMX and the years could start or end elsewhere."""
    index = build_coverage_index(
        [(_FLOW, "f1", _FRA, _KEN, [2000, 2001])],
        role_names={_FLOW: _FLOW_ROLES, "Amount_Uncovered": _FLOW_ROLES},
    )
    plan = role_plan(
        [_FLOW, "Amount_Uncovered"],
        member_facts={},
        names={"destination": "financingRecipient", "origin": "financingProvider"},
        subject_dcids=[_KEN],
        origin_dcids=[_FRA],
        bound_roles={"recipient": frozenset({_KEN})},
        years=role_years(
            DateRequest(window=TimeWindow(start_year=1995, end_year=2020), latest=False),
            index.horizon,
        ),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )

    assert plan.members == (_FLOW, "Amount_Uncovered")
    assert answer_years(plan, index, conversion=None, rates=None) is None


def _years(first: int, last: int) -> frozenset[int]:
    return frozenset(range(first, last + 1))


_FLOWS = [
    ("f1", _FRA, [2000, *range(2002, 2007)]),
    ("f1", _DEU, list(range(1995, 2000))),
    ("f2", _FRA, list(range(2008, 2021))),
]
"""Flows to Kenya under two methods: `f1` holds France's 2000 and 2002 to 2006 and Germany's
1995 to 1999, `f2` France's 2008 to 2020. A window reaching only `f2`'s years elects it,
and every date elects `f1`, which holds both donors."""
_STANDARD = [
    (_PLACE, "fA-KEN", "MethodA", _GAPPED),
    (_PLACE, "fB-KEN", "MethodB", list(range(2008, 2021))),
    (_ZETA, "fA-ZZZ", "MethodA", [1990, 1991]),
]
"""Kenya's series holds 2000 to 2006 less 2003 and 2004 under one method and 2008 to 2020
under another, a second place's 1990 and 1991 under the first. A window reaching only the
second method's years elects it, and every date elects the first, which holds both places."""
_METHODS = {"f1": "MethodA", "f2": "MethodB"}
_RATED = _years(1990, 2030)
_CONVERSION_CATALOGUE = ConversionCatalogue(
    recipes=MappingProxyType({_PROVENANCE: "ConversionRecipeDAC"}),
    tables=MappingProxyType(
        {
            "ConversionRecipeDAC": RecipeTables(
                rate_years={"USD": _RATED, "EUR": _RATED - {2005, 2015}},
                deflator_years={
                    _FRA: _years(2003, 2030),
                    _DEU: _years(1990, 1996),
                    "DACCountriesTotal": _years(1991, 2030),
                },
                base_year_min=1990,
                base_year_max=2030,
            )
        }
    ),
    national_currencies=MappingProxyType({}),
    default_base_year=2010,
)
"""Dollar rates every year from 1990 and euro rates missing 2005 and 2015, under deflators
for France from 2003, for Germany to 1996 and for any other entity from 1991."""


def _unit(currency: str, prices: Literal["current", "constant"]):
    request = IdentityUnitRequest(
        currency=currency, prices=prices, base_year=2010 if prices == "constant" else None
    )
    return {"unit": IdentityFacetValueRequest(request=request)}


_UNITS = {
    "no-unit": None,
    "current-euros": _unit("EUR", "current"),
    "constant-dollars": _unit("USD", "constant"),
}


def _invariant_plan(
    kind: str, window: str | int, search_settings
) -> tuple[ReadPlan, CoverageIndex]:
    """A recorded plan of `kind` read under `window`, a named window or one year, with the
    index its counts read."""
    request = (
        DateRequest(window=TimeWindow(start_year=window, end_year=window), latest=False)
        if isinstance(window, int)
        else {
            "every": None,
            "range": DateRequest(window=TimeWindow(start_year=1998, end_year=2012), latest=False),
            "late-range": DateRequest(
                window=TimeWindow(start_year=2010, end_year=2012), latest=False
            ),
            "early-range": DateRequest(
                window=TimeWindow(start_year=2001, end_year=2004), latest=False
            ),
            "latest": DateRequest(window=None, latest=True),
        }[window]
    )
    usd = {
        facet_id: FacetMetadata(
            provenance_id=_PROVENANCE,
            measurement_method=method,
            unit=_USD,
            observation_period="P1Y",
        )
        for facet_id, method in _METHODS.items()
    }
    if kind == "standard":
        by_place: dict[str, list[Facet]] = {}
        for place, facet_id, method, held in _STANDARD:
            by_place.setdefault(place, []).append(
                replace(_facet(facet_id, held), unit=_USD, measurement_method=method)
            )
        planned = [
            PlanSeries(stat_var=_SV, role_tuple=(("observationAbout", place),), candidates=tuple(f))
            for place, f in by_place.items()
        ]
        years = ("latest" if request.latest else request.window) if request is not None else None
        plan = plan_pairs(
            planned,
            share_latest_year=False,
            members=[_SV],
            years=years,
            declared=NO_DECLARED_POLICIES,
        )
        return plan, build_coverage_index([], role_names={}, facet_metadata=usd)
    search_settings(obs_preview_max_pairs=1 if kind == "bulk" else 120)
    index = build_coverage_index(
        [(_FLOW, facet_id, donor, _KEN, years) for facet_id, donor, years in _FLOWS],
        role_names={_FLOW: _FLOW_ROLES},
        facet_metadata=usd,
    )
    plan = role_plan(
        [_FLOW],
        member_facts={},
        names={"destination": "financingRecipient", "origin": "financingProvider"},
        subject_dcids=[_KEN],
        origin_dcids=[_FRA, _DEU],
        bound_roles={"recipient": frozenset({_KEN})},
        years=role_years(request, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    assert isinstance(plan, BulkPlan) is (kind == "bulk")
    return plan, index


def _stated(plan: ReadPlan, index: CoverageIndex, facets) -> YearsWithData | None:
    """The years the answer built from `plan` states, as `spec_build.build_spec` reads them."""
    free = window_free(plan)
    assert free is not None
    return answer_years(
        free,
        index,
        conversion=counted_conversion(free, facets, catalogue=_CONVERSION_CATALOGUE),
        rates=request_rate_years(free, facets, catalogue=_CONVERSION_CATALOGUE),
    )


def _serves(windowed: ReadPlan, index: CoverageIndex, facets, year: int) -> bool:
    """Whether `windowed`, a plan read under `year` alone, counts a row: its download counts
    one (`download_facts`), and under a unit request the door converts its rows in the
    year. The door's builder (`rate_years.converted_years`) reads the rows whose elected
    unit selection reads the tables (`convertibility.facet_selections`, `_reads_tables`),
    as `convertibility.unit_request_period` passes them. The door refuses a year it does
    not convert, and a conversion the tables cannot read, so neither serves a row."""
    window = TimeWindow(start_year=year, end_year=year)
    conversion = counted_conversion(windowed, facets, catalogue=_CONVERSION_CATALOGUE)
    download = download_facts(
        windowed, index, requested_window=window, conversion=conversion, provenance=None
    )
    if not download.rows:
        return False
    if facets is None:
        return True
    request = facets["unit"].request
    elected = _elected_selections(windowed, request)

    def reads_tables(sv: str, key: FacetKey) -> bool:
        return _reads_tables(facet_selections(elected.get(sv, ()), key))

    if not any(reads_tables(sv, key) for sv, keys in served_keys(windowed).items() for key in keys):
        return True
    converted = converted_years(
        windowed,
        request,
        reads_tables,
        years=frozenset({year}),
        declared_roles=_DECLARED_ROLES[windowed.roles is None],
        catalogue=_CONVERSION_CATALOGUE,
    )
    return converted is not None and year in converted.years


_DECLARED_ROLES = {False: ("financingProvider", "financingRecipient"), True: ("observationAbout",)}
"""The roles the flow and standard members declare, keyed by whether the plan is standard,
which the door reads from the survivors (`convertibility.survivor_declared_roles`)."""


def _elected_selections(
    plan: ReadPlan, request: IdentityUnitRequest
) -> dict[str, tuple[dict[str, FacetSelection], ...]]:
    """Each StatVar's unit election as the door makes it under `request`: one selection per
    facet key `plan` serves, converting that key's unit under the request."""

    def selection(axis: str, ref: str | None, unit: UnitRequest | None = None) -> FacetSelection:
        return FacetSelection(
            axis=axis,
            ref=ref,
            basis="bound",
            default_policy=None,
            default_policy_version=None,
            selection_reason=None,
            dispatch_facet_id=None,
            request=unit,
        )

    unit = UnitRequest(
        currency=request.currency, prices=request.prices, base_year=request.base_year
    )
    return {
        sv: tuple(
            {"unit": selection("unit", native, unit), "provenance": selection("provenance", prov)}
            for native, prov in sorted(keys, key=str)
        )
        for sv, keys in served_keys(plan).items()
    }


def _served_ids(plan: ReadPlan) -> frozenset[str]:
    """The facet ids `plan` dispatches: each series' group, or in bulk the group's
    selection and the facets continuing its lead."""
    if isinstance(plan, BulkPlan):
        return frozenset({*plan.served_facet_ids, *plan.continuing})
    return frozenset(f.facet_id for s in plan.series for f in s.group if f.facet_id)


def _read_in(plan: ReadPlan, kind: str, year: int, search_settings) -> ReadPlan:
    """`plan` read under `year` alone (`ReadPlan.windowed`), keeping only the facets `plan`
    dispatches (`ReadPlan.narrowed`), as a card binding the answer's facets fetches it. A
    bulk plan's candidates hold only the pairs of its own year list (`BulkPlan.candidates`),
    so a bulk read of another year is the plan the same request builds under that year,
    narrowed the same way."""
    served = _served_ids(plan)
    read = (
        _invariant_plan(kind, year, search_settings)[0]
        if kind == "bulk"
        else plan.windowed(TimeWindow(start_year=year, end_year=year))
    )
    return read.narrowed(lambda _sv, facet: facet.facet_id in served)


def _held(stated: YearsWithData | None) -> frozenset[int]:
    if stated is None:
        return frozenset()
    return _years(stated.start_year, stated.end_year) - set(stated.gap_years or ())


@pytest.mark.parametrize("kind", ["per_pair", "bulk"])
def test_a_converted_headline_counts_the_rows_the_download_does(search_settings, kind: str) -> None:
    """France's flows of 2002 to 2004 have no deflator in 2002, so the headline counts no
    observation in it, as the download serves none."""
    plan, index = _invariant_plan(kind, "early-range", search_settings)
    window = TimeWindow(start_year=2001, end_year=2004)
    conversion = counted_conversion(
        plan, _UNITS["constant-dollars"], catalogue=_CONVERSION_CATALOGUE
    )
    stated = answer_headline(plan, index, date_request=DateRequest(window=window, latest=False))
    assert stated is not None

    converted = converted_headline(stated, plan, index, window=window, conversion=conversion)

    download = download_facts(
        plan, index, requested_window=window, conversion=conversion, provenance=None
    )
    assert [year.observations for year in stated.recent_years] == [1, 1, 1]
    assert converted is not None
    assert {year.year: year.observations for year in converted.recent_years} == {
        2004: 1,
        2003: 1,
        2002: 0,
    }
    assert download.rows == 2
    assert (converted.named_window, converted.year_named) == (window, True)


@pytest.mark.parametrize("kind", ["per_pair", "bulk"])
def test_a_converted_latest_headline_counts_the_rows_the_download_does(
    monkeypatch: pytest.MonkeyPatch, search_settings, kind: str
) -> None:
    """France and Germany both have flows in 2006, the year a `latest` answer elects, and
    Germany has no deflator in it. The headline keeps the year and counts France's row alone."""
    flows = [("f1", donor, [2005, 2006]) for donor in (_FRA, _DEU)]
    monkeypatch.setitem(globals(), "_FLOWS", flows)
    plan, index = _invariant_plan(kind, "latest", search_settings)
    conversion = counted_conversion(
        plan, _UNITS["constant-dollars"], catalogue=_CONVERSION_CATALOGUE
    )
    stated = answer_headline(plan, index, date_request=DateRequest(window=None, latest=True))
    assert stated is not None
    assert (stated.year, stated.observations) == (2006, 2)

    converted = converted_headline(stated, plan, index, window="latest", conversion=conversion)

    download = download_facts(
        plan, index, requested_window="latest", conversion=conversion, provenance=None
    )
    assert converted is not None
    assert (converted.year, converted.observations, download.rows) == (2006, 1, 1)


_BESIDE = [
    (_FLOW, "f1", _FRA, [2003, 2004]),
    (_FLOW, "f1", _DEU, [2003]),
    (_FLOW, "f1", "DACCountriesTotal", [2002, 2003, 2004]),
]
"""Flows to Kenya read for 2004. That year has France alone, and 2003 has Germany beside it.
2002 has a group's total alone."""
_OTHER_FLOW = "Amount_OtherFlow"


def _beside_plan(
    years: DateRequest,
    *,
    rows: Sequence[tuple],
    family: Iterable[str],
    members: Sequence[str] = (_FLOW,),
    provenance: str | None = _PROVENANCE,
) -> tuple[ReadPlan, CoverageIndex]:
    """The plan of `members` to Kenya under `years` over `_BESIDE` and `rows`, whose facet `f2`
    differs from `f1` in method alone and `f3` in unit alone."""
    index = build_coverage_index(
        [(sv, facet_id, donor, _KEN, held) for sv, facet_id, donor, held in (*_BESIDE, *rows)],
        role_names=dict.fromkeys((_FLOW, _OTHER_FLOW), _FLOW_ROLES),
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id=provenance,
                measurement_method=method,
                unit=unit,
                observation_period="P1Y",
            )
            for facet_id, method, unit in (
                ("f1", "MethodA", _USD),
                ("f2", "MethodB", _USD),
                ("f3", "MethodA", "Euro"),
            )
        },
    )
    plan = role_plan(
        members,
        family=family,
        member_facts={},
        names={"destination": "financingRecipient", "origin": "financingProvider"},
        subject_dcids=[_KEN],
        origin_dcids=[],
        bound_roles={"recipient": frozenset({_KEN})},
        years=role_years(years, index.horizon),
        coverage_index=index,
        declared=NO_DECLARED_POLICIES,
    )
    return plan, index


_ITALY_OUTSIDE = (_OTHER_FLOW, "f2", "country/ITA", [2003])
_GERMANY_OUTSIDE = (_OTHER_FLOW, "f2", _DEU, [2003])


_OWN_CURRENCY = {
    "unit": IdentityFacetValueRequest.model_validate(
        {
            "state": "value",
            "request": {"currency": {"role": "origin"}, "prices": "current"},
        }
    )
}
_BESIDE_CATALOGUE = replace(
    _CONVERSION_CATALOGUE,
    tables=MappingProxyType(
        {
            recipe: replace(
                tables,
                rate_years={
                    "USD": _RATED,
                    "GBP": _RATED - {2003},
                    "EUR": _RATED,
                    "DEM": frozenset({2004}),
                },
            )
            for recipe, tables in _CONVERSION_CATALOGUE.tables.items()
        }
    ),
    national_currencies=MappingProxyType({_FRA: "EUR", _DEU: "DEM"}),
)
"""The deflators of `_CONVERSION_CATALOGUE`, no sterling rate in 2003 and marks in 2004 alone."""


@pytest.mark.parametrize("kind", ["per_pair", "bulk"])
@pytest.mark.parametrize(
    ("other", "facets", "origins"),
    [
        pytest.param(_ITALY_OUTSIDE, None, {2004: 1, 2002: 1}, id="lacks-a-party"),
        pytest.param(_GERMANY_OUTSIDE, None, {2004: 1, 2003: 2, 2002: 1}, id="has-every-party"),
        pytest.param(
            (_OTHER_FLOW, "f2", "DACOfficialDonors", [2003]),
            None,
            {2004: 1, 2003: 2, 2002: 1},
            id="lacks-a-group-total",
        ),
        pytest.param(
            (_FLOW, "f2", "country/ITA", [2003]),
            None,
            {2004: 1, 2002: 1},
            id="lacks-a-party-of-an-unelected-facet",
        ),
        pytest.param(
            (_FLOW, "f2", "country/ITA", [2003]),
            {"measurementMethod": IdentityBindingValue(ref="MethodA")},
            {2004: 1, 2003: 2, 2002: 1},
            id="the-party-has-another-method-than-the-one-named",
        ),
        pytest.param(
            (_FLOW, "f3", "country/ITA", [2003]),
            None,
            {2004: 1, 2002: 1},
            id="lacks-a-party-of-another-unit",
        ),
        pytest.param(
            (_FLOW, "f3", "country/ITA", [2003]),
            {"unit": IdentityBindingValue(ref=_USD)},
            {2004: 1, 2003: 2, 2002: 1},
            id="the-party-has-another-unit-than-the-one-named",
        ),
        pytest.param(
            _GERMANY_OUTSIDE,
            _UNITS["constant-dollars"],
            {2004: 1, 2003: 1, 2002: 1},
            id="deflated",
        ),
        pytest.param(
            _GERMANY_OUTSIDE, _unit("GBP", "current"), {2004: 1, 2002: 1}, id="unrated-year"
        ),
        # Germany alone has no rate in 2003, and it has no flow in 2004.
        pytest.param(_GERMANY_OUTSIDE, _OWN_CURRENCY, {2004: 1}, id="unrated-party"),
    ],
)
def test_a_year_beside_a_named_one_is_counted_where_no_party_of_the_dataset_is_missing(
    search_settings, kind: str, other: tuple, facets, origins: dict[int, int]
) -> None:
    """A row of the family's other variable, or of a facet the plan did not elect, counts for
    nothing, and one of a party the count lacks leaves its year out, unless the question names
    a method or unit the row does not have. Germany has no deflator
    in 2003, and a group's total no currency of its own."""
    search_settings(obs_preview_max_pairs=1 if kind == "bulk" else 120)
    request = DateRequest(window=TimeWindow(start_year=2004, end_year=2004), latest=False)
    plan, index = _beside_plan(request, rows=[other], family=dict.fromkeys([_FLOW, other[0]]))
    headline = answer_headline(plan, index, date_request=request)
    assert headline is not None

    found = answer_recent_parties(
        plan,
        index,
        headline=headline,
        facets=facets,
        conversion=counted_conversion(plan, facets, catalogue=_BESIDE_CATALOGUE),
        catalogue=_BESIDE_CATALOGUE,
    )

    assert found == {year: {"origin": n, "destination": 1} for year, n in origins.items()}


@pytest.mark.parametrize("kind", ["per_pair", "bulk"])
def test_a_plan_narrowed_to_a_window_counts_no_member_without_a_point_in_it(
    search_settings, kind: str
) -> None:
    """A trailing question's plan keeps the members of the wider read. The other variable
    ends in 2003, where it alone has Italy, so a plan narrowed to 2004 does not count it."""
    search_settings(obs_preview_max_pairs=1 if kind == "bulk" else 120)
    wide = DateRequest(window=TimeWindow(start_year=2002, end_year=2004), latest=False)
    plan, index = _beside_plan(
        wide,
        rows=[(_OTHER_FLOW, "f1", "country/ITA", [2003])],
        family=[_FLOW, _OTHER_FLOW],
        members=[_FLOW, _OTHER_FLOW],
    )
    settled = TimeWindow(start_year=2004, end_year=2004)
    plan = plan.windowed(settled)
    assert _OTHER_FLOW in plan.members
    headline = answer_headline(plan, index, date_request=DateRequest(window=settled, latest=False))
    assert headline is not None
    found = answer_recent_parties(
        plan, index, headline=headline, facets=None, conversion=None, catalogue=None
    )
    assert found is not None and list(found) == [2004, 2002]


@pytest.mark.parametrize(
    ("provenance", "family"),
    [
        pytest.param(None, [_FLOW], id="unknown-dataset"),
        pytest.param(_PROVENANCE, [_FLOW, _OTHER_FLOW], id="variable-without-coverage"),
    ],
)
def test_no_year_beside_a_named_one_is_counted_where_the_rest_of_the_dataset_is_not_known(
    provenance: str | None, family: list[str]
) -> None:
    request = DateRequest(window=TimeWindow(start_year=2004, end_year=2004), latest=False)
    plan, index = _beside_plan(request, rows=[], family=family, provenance=provenance)
    headline = answer_headline(plan, index, date_request=request)
    assert headline is not None
    found = answer_recent_parties(
        plan, index, headline=headline, facets=None, conversion=None, catalogue=None
    )
    assert found is not None and list(found) == [2004]


_INVARIANT_YEARS = range(1988, 2024)


@pytest.mark.parametrize("unit", list(_UNITS))
@pytest.mark.parametrize("window", ["every", "range", "late-range", "latest"])
@pytest.mark.parametrize("kind", ["standard", "per_pair", "bulk"])
def test_a_year_is_stated_exactly_when_a_read_of_that_year_counts_a_row(
    search_settings, kind: str, window: str, unit: str
) -> None:
    """For each recorded plan and each year Y around its data, Y is among the years the
    answer states exactly when the plan read under Y alone counts a row, under no unit
    request, current euros (whose rates miss 2005 and 2015) and constant dollars (whose
    deflators bound France, Germany and the other entities). The read of Y keeps the facets
    the window elected, as a card binding the answer's facets fetches, so where the window
    elects the second method and every date the first, only the second's years count. A
    per-pair plan holds the pairs holding a point under its window and a bulk plan every
    pair of its facets, so a per-pair read of 2010 to 2012 holds no Germany pair and states
    none of its years."""
    plan, index = _invariant_plan(kind, window, search_settings)
    facets = _UNITS[unit]

    held = _held(_stated(plan, index, facets))
    served = frozenset(
        year
        for year in _INVARIANT_YEARS
        if _serves(_read_in(plan, kind, year, search_settings), index, facets, year)
    )

    assert served, "a plan serving no year checks nothing"
    assert held & set(_INVARIANT_YEARS) == served


def test_the_years_with_data_elect_nothing_again_and_read_no_breadth() -> None:
    """A plan at one place whose window holds only the euro facet's early years elects it
    with no tie. Over every date the euro and dollar facets tie on every key before the
    variable's breadth, so electing again would read the breadth, and a failed read would
    mark the answer degraded. The years with data keep the window's euro facet, so they
    read nothing and leave the answer undegraded."""
    early = [*range(1990, 1996), *range(2016, 2021)]
    eur = replace(_facet("fEUR", early), unit="CurrencyEUR")
    usd = replace(_facet("fUSD", list(range(2010, 2021))), unit="CurrencyUSD")
    reads: list[tuple[str, ...]] = []

    def reader(stat_vars, *, deadline):
        reads.append(tuple(stat_vars))
        return {}

    with bound_variable_breadth(reader, refuse_unread=False, on_fallback=_note_breadth_fallback):
        plan = plan_standard(
            {(_SV, _PLACE): (eur, usd)},
            share_latest_year=False,
            members=[_SV],
            years=TimeWindow(start_year=1990, end_year=1995),
            places=[_PLACE],
            declared=NO_DECLARED_POLICIES,
        )
        assert [f.facet_id for s in plan.series for f in s.group] == ["fEUR"]
        with recording_degraded_reads() as record:
            free = window_free(plan)
            assert free is not None
            stated = answer_years(free, None, conversion=None, rates=None)

    assert (reads, record.reads) == ([], [])
    assert _held(stated) == frozenset(early)
