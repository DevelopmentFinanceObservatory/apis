"""The conversions an answer offers (`ResolvedSpec.unit_conversion`) and the catalogue they
come from. The catalogue loads once from the graph and the conversion tables, then reads from memory."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from typing import Any, ClassVar, cast

import pyarrow as pa
import pytest

from dfo_apis.search.families.series.facts import FiveTuple
from dfo_apis.search.models.outcomes import NoData
from dfo_apis.search.models.parts.departure import Departure
from dfo_apis.search.models.spec.resolved_facts import (
    ConversionCurrency,
    DownloadFacts,
    ResolvedFacet,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityCurrencyRole,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.retrieval.plans.facet_election import merge_role_candidates
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import BulkPlan, PairPlan, ReadPlan
from dfo_apis.search.retrieval.plans.plan_series import PlanSeries
from dfo_apis.search.retrieval.units.base_year import TABLE_PROVENANCES
from dfo_apis.search.retrieval.units.conversion import (
    UNDECIDED,
    ConversionAvailability,
    CountedConversion,
    conversion_unavailable_warning,
    converting_window,
    counted_conversion,
    nearest_base_years,
    settled_base_year,
    unit_conversion,
    with_unit_conversion,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    ConversionCatalogueService,
    RecipeTables,
    bound_conversion_catalogue,
    load_conversion_catalogue,
)
from dfo_apis.search.retrieval.units.rate_years import (
    request_base_years,
    request_rate_gap,
    request_rate_years,
)
from dfo_apis.v2.answer import projection
from dfo_apis.v2.edit_checks import unchecked
from dfo_apis.v2.options import currency_items
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import CRS_INCLUSIVE
from dfo_data_tools.materialise.conversion.convert import require_conversion_coverage
from dfo_data_tools.materialise.rates.rate_tables import (
    RATE_TABLE_SCHEMA,
    RateTable,
    RateTableCache,
)
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES
from dfo_data_tools.materialise.rates.recipes import (
    CONVERSION_NODE_PROPERTIES,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    resolve_recipe,
)
from dfo_data_tools.materialise.vocabulary.errors import UpstreamResponseError
from search.engine.conjoin import assemble_region
from search.engine.envelope import now_ms
from tests.apis.search.render._helpers import _entity_from, _entity_subject, _entity_to, _ref, _spec
from tests.apis.search.support._builders import conjoin_spec
from tests.apis.search.support._conjoin_fixtures import PERSON_SHAPE
from tests.apis.search.support._conjoin_fixtures import region_result as conjoin_region
from tests.apis.search.support._role_candidates import role_candidate

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_REFRESH = "2026-09-01"
CRS = "provenance/OECD_CRS"
_IDS = "provenance/WB_IDS"
_WEO = "provenance/IMF_WEO"
NO_RECIPE = "provenance/Undeclared"
_DATASET = "dc/d/ImputedSectors"
_IN_DATASET = "provenance/ImputedSectors"


def _years(first: int, last: int) -> frozenset[int]:
    return frozenset(range(first, last + 1))


def _tables(first: int) -> RecipeTables:
    """Rates for euros, quetzales and US dollars over 1960 to 2031, but quetzales only
    from 1980 and euros missing 2022, under a deflator with actual values from `first` to
    2025, Germany's from 1970 and the fallback's from `first`."""
    return RecipeTables(
        rate_years={
            "EUR": _years(1960, 2031) - {2022},
            "GTQ": _years(1980, 2031),
            "USD": _years(1960, 2031),
        },
        deflator_years={
            "country/DEU": _years(1970, 2026),
            "DACCountriesTotal": _years(first, 2026),
        },
        base_year_min=first,
        base_year_max=2025,
    )


def _run(first: int, last: int) -> TimeWindow:
    return TimeWindow(start_year=first, end_year=last)


CATALOGUE = ConversionCatalogue(
    recipes=MappingProxyType(
        {CRS: "ConversionRecipeDAC", _IDS: "ConversionRecipeIDS", _WEO: "ConversionRecipeIMF"}
    ),
    tables=MappingProxyType(
        {
            "ConversionRecipeDAC": _tables(1960),
            "ConversionRecipeIDS": _tables(1980),
            "ConversionRecipeIMF": _tables(1980),
        }
    ),
    national_currencies=MappingProxyType({"country/DEU": "EUR", "country/GTM": "GTQ"}),
    default_base_year=2024,
)


def offer_members(
    population_type: str = "FinancialFlow",
    qualifier: str | None = "Nominal",
    roles: tuple[str, ...] = ("observationAbout",),
):
    five = FiveTuple(population_type, "amount", "measuredValue", qualifier, None)
    return [SimpleNamespace(read_five_tuple=lambda: five, read_declared_roles=lambda: roles)]


def _usd(provenance: str = CRS, *, entities=None, served: tuple[int, int] | None = None) -> Spec:
    spec = _spec(
        entities=entities,
        facets={
            "unit": ResolvedFacet(basis="fallback", ref="CurrencyUSD", currency="USD"),
            "provenance": ResolvedFacet(basis="fallback", ref=provenance),
        },
    )
    if served is None:
        return spec
    download = DownloadFacts(
        rows=1,
        rows_exact=True,
        series=1,
        window=TimeWindow(start_year=served[0], end_year=served[1]),
    )
    return spec.model_copy(
        update={"resolved": spec.resolved.model_copy(update={"download": download})}
    )


type _RoleTuple = tuple[tuple[str, str], ...]

_DONORS = ("financingProvider", "financingRecipient")


def pair_plan(
    served: tuple[int, int],
    *tuples: _RoleTuple,
    provenance: str = CRS,
    unit: str = "CurrencyUSD",
) -> PairPlan:
    """A plan serving one series per role tuple, each with one point a year over `served`
    in `unit`, the facet's native unit."""
    years = tuple(str(year) for year in range(served[0], served[1] + 1))
    facet = Facet(
        obs_count=len(years),
        earliest_date=years[0],
        latest_date=years[-1],
        facet_id="f1",
        provenance_id=provenance,
        unit=unit,
        dates=years,
    )
    series = tuple(
        PlanSeries(stat_var="TEST/Flow", role_tuple=roles, candidates=(facet,), group=(facet,))
        for roles in tuples
    )
    return PairPlan(
        share_latest_year=False,
        members=("TEST/Flow",),
        years=None,
        series=series,
        declared=NO_DECLARED_POLICIES,
    )


def _offer(spec: Spec, members=None, plans: tuple[ReadPlan, ...] = ()):
    members = members if members is not None else offer_members()
    return unit_conversion(spec, members=members, plans=plans, catalogue=CATALOGUE)


@pytest.mark.parametrize(
    ("provenance", "first_year", "roles", "entity"),
    [
        # Guatemala has no row in the deflator table, so it reads the DAC fallback's.
        (CRS, 1960, ("observationAbout",), "country/GTM"),
        # Debt deflates by the debtor's prices.
        (_IDS, 1980, ("financingRecipient",), "country/DEU"),
    ],
    ids=["crs", "ids"],
)
def test_a_flow_under_a_recipe_offers_its_tables_currencies_and_years(
    provenance, first_year, roles, entity
):
    plan = pair_plan((1990, 2024), ((roles[0], entity),), provenance=provenance)
    offer = _offer(_usd(provenance, served=(1990, 2024)), offer_members(roles=roles), (plan,))
    assert offer is not None
    assert offer.default_base_year == 2024
    served = _run(1990, 2024)
    assert offer.currencies == [
        ConversionCurrency(
            code="EUR",
            noun="euros",
            # Euro rates miss 2022, so the longest run ends in 2021.
            current_years=_run(1990, 2021),
            constant_years=served,
            base_year_min=2023,
            base_year_max=2025,
            # The rates that miss 2022 bound no base year on either side of it.
            base_years=[year for year in range(first_year, 2026) if year != 2022],
            current_shown=_run(1990, 2021),
            constant_shown=served,
            current_unrated=[2022],
        ),
        ConversionCurrency(
            code="GTQ",
            noun="Guatemalan quetzales",
            current_years=served,
            constant_years=served,
            base_year_min=max(first_year, 1980),
            base_year_max=2025,
            base_years=list(range(max(first_year, 1980), 2026)),
            current_shown=served,
            constant_shown=served,
        ),
        ConversionCurrency(
            code="USD",
            noun="US dollars",
            current_years=served,
            constant_years=served,
            base_year_min=first_year,
            base_year_max=2025,
            base_years=list(range(first_year, 2026)),
            current_shown=served,
            constant_shown=served,
        ),
    ]


class _CountedYears(Mapping[str, frozenset[int]]):
    """Year sets by key that count the passes over all of them, as a union makes."""

    def __init__(self, held: Mapping[str, frozenset[int]]) -> None:
        self._held = held
        self.passes = 0

    def __getitem__(self, key: str) -> frozenset[int]:
        return self._held[key]

    def __iter__(self) -> Iterator[str]:
        self.passes += 1
        return iter(self._held)

    def __len__(self) -> int:
        return len(self._held)


def test_an_offer_unions_the_deflator_years_as_often_for_three_currencies_as_for_one(monkeypatch):
    """Neither the tables' deflator years nor the served entities' depend on the currency."""
    availability_of = ConversionAvailability.of
    entity_years: list[_CountedYears] = []

    def counted_of(*args: Any, **kwargs: Any) -> ConversionAvailability:
        availability = availability_of(*args, **kwargs)
        entity_years.append(_CountedYears(availability.deflator_years))
        return replace(availability, deflator_years=entity_years[-1])

    monkeypatch.setattr(ConversionAvailability, "of", counted_of)

    def passes(*codes: str) -> int:
        tables = _tables(1960)
        table_years = _CountedYears(tables.deflator_years)
        tables = replace(
            tables,
            rate_years={code: tables.rate_years[code] for code in codes},
            deflator_years=table_years,
        )
        catalogue = replace(CATALOGUE, tables={**CATALOGUE.tables, "ConversionRecipeDAC": tables})
        table_years.passes = 0
        offer = unit_conversion(
            _usd(served=(1965, 2024)),
            members=offer_members(roles=_DONORS),
            plans=(_DONORS_AID,),
            catalogue=catalogue,
        )
        assert offer is not None
        assert [currency.code for currency in offer.currencies] == list(codes)
        assert all(currency.base_years for currency in offer.currencies)
        assert table_years.passes == 0
        return entity_years[-1].passes

    three = passes("EUR", "GTQ", "USD")
    assert three > 0
    assert three == passes("USD")


def test_a_currency_whose_rates_start_after_the_served_years_offers_the_years_they_cover():
    """CRS aid to Guatemala runs from 1976 and the quetzal's rates from 1980, so a
    current-price request in quetzales shows 1980 to 2024."""
    plan = pair_plan((1976, 2024), (("observationAbout", "country/GTM"),))
    offer = _offer(_usd(served=(1976, 2024)), plans=(plan,))
    assert offer is not None
    gtq = next(currency for currency in offer.currencies if currency.code == "GTQ")
    assert (gtq.current_years, gtq.constant_years, gtq.base_year_min) == (
        _run(1980, 2024),
        _run(1976, 2024),
        1980,
    )


@pytest.mark.parametrize(
    ("missing", "shown"),
    [
        ((), (2000, 2024)),
        ((2000, 2001), (2002, 2024)),
        ((2010,), (2011, 2024)),
        ((2024,), (2000, 2023)),
        ((2005, 2020, 2024), (2006, 2019)),
    ],
    ids=["none", "start", "middle", "end", "several"],
)
def test_an_offer_names_every_year_its_rates_lack(missing, shown):
    """The years outside the run at current prices divide into those with a rate and those
    without, and a build refuses only the second. Constant prices read the target's rate in
    the base year alone, so they lack none."""
    tables = _tables(1960)
    rates = {**tables.rate_years, "EUR": _years(1960, 2025) - set(missing)}
    catalogue = replace(
        CATALOGUE,
        tables={**CATALOGUE.tables, "ConversionRecipeDAC": replace(tables, rate_years=rates)},
    )
    plan = pair_plan((2000, 2024), (("observationAbout", "country/DEU"),))
    offer = unit_conversion(
        _usd(served=(2000, 2024)), members=offer_members(), plans=(plan,), catalogue=catalogue
    )
    assert offer is not None
    euros = next(currency for currency in offer.currencies if currency.code == "EUR")
    assert (euros.current_years, euros.current_unrated) == (_run(*shown), list(missing))
    assert (euros.constant_years, euros.constant_unrated) == (_run(2000, 2024), [])
    v1 = euros.model_dump(mode="json")
    assert not {"current_unrated", "current_shown", "constant_shown", "base_years"} & v1.keys()
    held = euros.model_dump(mode="json", context=ROW_IDENTITY_CONTEXT)
    assert held.get("current_unrated", []) == list(missing)


def test_rows_in_the_currency_asked_lack_no_rate_at_current_prices():
    """Debt in dollars runs from 1970 and the dollar's rates from 1980. A build in current
    dollars reads no rate, so it keeps every year, and constant prices read the dollar's rate
    in each. The years version 1 states stay the table's."""
    tables = _tables(1960)
    rates = {**tables.rate_years, "USD": _years(1980, 2031)}
    catalogue = replace(
        CATALOGUE,
        tables={**CATALOGUE.tables, "ConversionRecipeDAC": replace(tables, rate_years=rates)},
    )
    plan = pair_plan((1970, 2024), (("observationAbout", "country/DEU"),))
    offer = unit_conversion(
        _usd(served=(1970, 2024)), members=offer_members(), plans=(plan,), catalogue=catalogue
    )
    assert offer is not None
    dollars, euros = (
        next(currency for currency in offer.currencies if currency.code == code)
        for code in ("USD", "EUR")
    )
    assert (dollars.current_unrated, dollars.current_shown) == ([], _run(1970, 2024))
    assert dollars.current_years == _run(1980, 2024)
    assert dollars.constant_unrated == list(range(1970, 1980))
    assert euros.current_unrated == [*range(1970, 1980), 2022]


@pytest.mark.parametrize("latest", [False, True])
def test_a_year_without_a_row_is_not_one_without_a_rate(latest):
    """A survey of 2000 and 2010 to 2024 has no row in 2005, so a build reads no rate there.
    Under `latest` it reads each series' own last year: 2022 and 2024, and none in 2023."""
    missing = {2023} if latest else {2005}
    tables = _tables(1960)
    rates = {**tables.rate_years, "EUR": _years(1960, 2031) - missing}
    catalogue = replace(
        CATALOGUE,
        tables={**CATALOGUE.tables, "ConversionRecipeDAC": replace(tables, rate_years=rates)},
    )

    def survey(years: list[int], stat_var: str, place: str) -> PlanSeries:
        dates = tuple(str(year) for year in years)
        facet = Facet(
            obs_count=len(dates),
            earliest_date=dates[0],
            latest_date=dates[-1],
            facet_id="f1",
            provenance_id=CRS,
            unit="CurrencyUSD",
            dates=dates,
        )
        roles = (("observationAbout", place),)
        return PlanSeries(stat_var=stat_var, role_tuple=roles, candidates=(facet,), group=(facet,))

    years = [2000, *range(2010, 2025)]
    series = (
        (
            survey([*range(2010, 2023)], "TEST/Flow", "country/DEU"),
            survey(years, "TEST/Other", "country/DEU"),
        )
        if latest
        else (survey(years, "TEST/Flow", "country/DEU"),)
    )
    plan = PairPlan(
        share_latest_year=False,
        members=tuple(s.stat_var for s in series),
        years="latest" if latest else None,
        series=series,
        roles=cast(Any, object()) if latest else None,
        elect=(lambda _plan: {"TEST/Flow": 2022, "TEST/Other": 2024}) if latest else None,
        declared=NO_DECLARED_POLICIES,
    )
    served = (2022, 2024) if latest else (2000, 2024)
    offer = unit_conversion(
        _usd(served=served), members=offer_members(), plans=(plan,), catalogue=catalogue
    )
    assert offer is not None
    euros = next(currency for currency in offer.currencies if currency.code == "EUR")
    assert (euros.current_unrated, euros.current_shown) == ([], _run(*served))


@pytest.mark.parametrize(
    ("rows", "lacking", "window"),
    [
        ([1990, 2010, 2012], {1990, 2010}, (2012, 2012)),
        ([1990, 1991, 1992, 2010, 2020], {2010}, (1990, 1992)),
        ([1990, 2000, 2010, 2020], {2010}, (1990, 2000)),
        ([1990, 2010, 2020], {2010}, (2020, 2020)),
        ([1990, 2000], {1995}, (1990, 2000)),
        ([1990], {1990}, None),
    ],
    ids=["empty-run", "most-rows", "several", "latest", "rowless", "none"],
)
def test_the_window_offered_holds_the_most_years_with_rows(rows, lacking, window):
    assert converting_window(rows, lacking) == window


@pytest.mark.parametrize(
    ("dates", "window"),
    [(("1990", "2010", "2012"), (2012, 2012)), (("1990", "2010"), None)],
    ids=["one-year-converts", "none-converts"],
)
@pytest.mark.parametrize("prices", ["current", "constant"])
def test_the_menu_and_the_refusal_offer_one_window_that_has_rows(prices, dates, window):
    """Rows of 1990, 2010 and 2012 and no rate in 1990 and 2010: the longest run of years with
    a rate, 1991 to 2009, has no row. Constant prices read the dollar's rate in each year.
    Without the row of 2012 no year converts, so neither menu lists the price basis."""
    lacking = "EUR" if prices == "current" else "USD"
    tables = _tables(1960)
    rates = {**tables.rate_years, "EUR": _years(1960, 2031)}
    rates[lacking] = _years(1960, 2031) - {1990, 2010}
    catalogue = replace(
        CATALOGUE,
        tables={**CATALOGUE.tables, "ConversionRecipeDAC": replace(tables, rate_years=rates)},
    )
    facet = Facet(
        obs_count=len(dates),
        earliest_date=dates[0],
        latest_date=dates[-1],
        facet_id="f1",
        provenance_id=CRS,
        unit="CurrencyUSD",
        dates=dates,
    )
    roles = (("observationAbout", "country/DEU"),)
    series = PlanSeries(stat_var="TEST/Flow", role_tuple=roles, candidates=(facet,), group=(facet,))
    plan = PairPlan(
        share_latest_year=False,
        members=("TEST/Flow",),
        years=None,
        series=(series,),
        declared=NO_DECLARED_POLICIES,
    )
    offer = unit_conversion(
        _usd(served=(int(dates[0]), int(dates[-1]))),
        members=offer_members(),
        plans=(plan,),
        catalogue=catalogue,
    )
    assert offer is not None
    euros = next(currency for currency in offer.currencies if currency.code == "EUR")
    assert getattr(euros, f"{prices}_years") == _run(1991, 2009)
    assert getattr(euros, f"{prices}_shown") == (_run(*window) if window else None)
    (item,) = currency_items(offer, base_id="spec_x", base=None, shown=[euros])
    assert (prices in item) == (window is not None)
    res = {
        "facets": {"unit": {"ref": "CurrencyUSD", "currency": "USD"}},
        "price_bases": [{"prices": prices, "via": "served"}],
        "unit_conversion": offer.model_dump(mode="json", context=ROW_IDENTITY_CONTEXT)
        | {"role_currencies": {"destination": "EUR"}},
    }
    with unchecked():
        rows = projection._unit_alternatives(res, "spec_x", {}, {})
    offered = {(row["params"]["unit"]["currency"], row["params"]["unit"]["prices"]) for row in rows}
    assert (("EUR", prices) in offered) == (window is not None)
    gap = request_rate_gap(
        plan,
        IdentityUnitRequest(
            currency="EUR", prices=prices, base_year=2023 if prices == "constant" else None
        ),
        lambda _sv, _key: True,
        whole=True,
        declared_roles=("observationAbout",),
        catalogue=catalogue,
    )
    assert gap is not None
    assert (gap.window, gap.unrated) == (window, {lacking: (1990, 2010)})


def test_a_refusal_never_names_the_base_year_it_refuses():
    """France alone has rows, and its deflator lacks 2023. Germany's has 2023 and the years of
    the rows, which leaves the base year accepted for the entities together."""
    tables = replace(
        _tables(1960),
        deflator_years={
            "country/DEU": _years(2015, 2023),
            "country/FRA": _years(2010, 2022),
        },
    )
    catalogue = replace(CATALOGUE, tables={**CATALOGUE.tables, "ConversionRecipeDAC": tables})
    plan = pair_plan(
        (2015, 2020),
        (("financingProvider", "country/DEU"),),
        (("financingProvider", "country/FRA"),),
    )
    gap = request_rate_gap(
        plan,
        IdentityUnitRequest(currency="GTQ", prices="constant", base_year=2023),
        lambda _sv, _key: True,
        whole=True,
        declared_roles=_DONORS,
        catalogue=catalogue,
    )
    assert gap is not None and gap.accepted is not None
    assert 2023 not in gap.accepted
    assert 2022 in gap.accepted


def test_a_version_1_answer_states_none_of_what_a_conversion_lacks():
    """Only the projection of `/v2` reads them, from a dump under `ROW_IDENTITY_CONTEXT`."""
    refused = NoData(reason="rate_coverage_gap", message="No data.", rate_gap={"unrated": {}})
    narrowed = Departure(
        code="year_unavailable", binding_ref="when:", text="Fewer years.", by_conversion=True
    )
    for held, name in ((refused, "rate_gap"), (narrowed, "by_conversion")):
        assert name not in held.model_dump(mode="json")
        assert name in held.model_dump(mode="json", context=ROW_IDENTITY_CONTEXT)


def test_a_base_year_that_leaves_no_entity_a_row_is_not_accepted():
    """France's deflator ends before the served years and Germany's starts in 2000. A build
    at a base year before 2000 would keep neither's rows, so the menu leaves it out. The
    range every version 1 answer states is the union of both."""
    tables = replace(
        _tables(1960),
        deflator_years={"country/DEU": _years(2000, 2025), "country/FRA": _years(1960, 1999)},
    )
    catalogue = replace(CATALOGUE, tables={**CATALOGUE.tables, "ConversionRecipeDAC": tables})
    plan = pair_plan(
        (2010, 2024),
        (("financingProvider", "country/DEU"),),
        (("financingProvider", "country/FRA"),),
    )
    offer = unit_conversion(
        _usd(served=(2010, 2024)),
        members=offer_members(roles=_DONORS),
        plans=(plan,),
        catalogue=catalogue,
    )
    assert offer is not None
    dollars = next(currency for currency in offer.currencies if currency.code == "USD")
    assert dollars.base_years == list(range(2000, 2026))
    assert (dollars.base_year_min, dollars.base_year_max) == (1960, 2025)
    assert "base_years" not in dollars.model_dump(mode="json")


@pytest.mark.parametrize(
    ("provenance", "population", "role", "recipe_id"),
    [
        (CRS, "FinancialFlow", "financingProvider", "ConversionRecipeDAC"),
        (_WEO, "EconomicProduction", "observationAbout", "ConversionRecipeIMF"),
    ],
    ids=["parties", "place"],
)
def test_the_menu_the_question_and_the_build_accept_the_same_base_years(
    provenance, population, role, recipe_id
):
    """Euros lack a rate in 2022 and 2024. Each base year the menu lists converts under the
    check a build runs, each one it leaves out refuses there, and a question reads the same
    list from its plan."""
    rates = {**_tables(1960).rate_years, "EUR": _years(1960, 2031) - {2022, 2024}}
    tables = replace(_tables(1960), rate_years=rates)
    catalogue = replace(CATALOGUE, tables={**CATALOGUE.tables, recipe_id: tables})
    plan = pair_plan((2015, 2023), ((role, "country/DEU"),), provenance=provenance)
    members = offer_members(population, roles=(role,))
    offer = unit_conversion(
        _usd(provenance, served=(2015, 2023)), members=members, plans=(plan,), catalogue=catalogue
    )
    assert offer is not None
    menu = next(c for c in offer.currencies if c.code == "EUR").base_years
    question = request_base_years(
        plan,
        IdentityUnitRequest(currency="EUR", prices="constant", base_year=2024),
        lambda _sv, _key: True,
        whole=False,
        declared_roles=(role,),
        catalogue=catalogue,
    )
    assert tuple(menu) == question

    exchange_rates, deflators = _rate_tables(catalogue, recipe_id)
    years = list(range(2015, 2024))

    def builds(base_year: int) -> bool:
        try:
            left_out = require_conversion_coverage(
                prices="constant",
                base_year=base_year,
                recipe=RECIPE_BODIES[recipe_id],
                native_currency="CurrencyUSD",
                target_currencies=["CurrencyEUR"] * len(years),
                deflator_entities=["country/DEU"] * len(years),
                years=years,
                exchange_rate_table=exchange_rates,
                deflator_table=deflators,
            )
        except RateCoverageGapError:
            return False
        return len(left_out) < len(years)

    assert menu == [year for year in range(1960, 2026) if builds(year)]
    assert 2025 in menu and not {2022, 2024} & set(menu)


@pytest.mark.parametrize(
    ("accepted", "nearest", "settled"),
    [
        ((2022, 2023, 2024, 2025), (2024,), 2024),
        ((2021, 2023, 2025), (2023, 2025), 2023),
        ((2025, 2026), (2025,), 2025),
        ((2019, 2020), (2020,), 2020),
        ((), (), None),
    ],
    ids=["none", "middle", "start", "end", "nothing"],
)
def test_the_base_year_taken_is_the_latest_that_converts_else_the_first_after(
    accepted, nearest, settled
):
    assert nearest_base_years(accepted, 2024) == nearest
    assert settled_base_year(accepted, 2024) == settled


_GERMAN_AID = pair_plan((1965, 2024), (("financingProvider", "country/DEU"),))
_DONORS_AID = pair_plan(
    (1965, 2024),
    (("financingProvider", "country/DEU"),),
    # France has no row in the deflator table, so it reads the DAC fallback's, from 1960.
    (("financingProvider", "country/FRA"),),
)


@pytest.mark.parametrize(
    ("entities", "plan", "first"),
    [
        pytest.param(
            [_entity_from("country/DEU", "Germany")], _GERMAN_AID, (1970, 1970), id="bound-donor"
        ),
        pytest.param(None, _DONORS_AID, (1965, 1960), id="open-donors"),
    ],
)
def test_constant_years_and_base_years_follow_the_donor_whose_deflator_holds_them(
    entities, plan, first
):
    """Germany's deflator starts in 1970, so German aid from 1965 converts at constant
    prices from 1970, in a base year from 1970. With France among the donors, whose
    fallback deflator runs from 1960, Germany's earlier rows are left out and France's
    convert: the run starts in 1965, the first served year, and the base years in 1960."""
    first_year, first_base_year = first
    offer = _offer(
        _usd(entities=entities, served=(1965, 2024)), offer_members(roles=_DONORS), (plan,)
    )
    assert offer is not None
    assert [(c.code, c.constant_years, c.base_year_min) for c in offer.currencies] == [
        ("EUR", _run(first_year, 2024), 2023),
        ("GTQ", _run(first_year, 2024), max(first_base_year, 1980)),
        ("USD", _run(first_year, 2024), first_base_year),
    ]


def test_a_native_currency_without_rates_in_a_served_year_offers_the_years_it_has():
    """IDS debt service runs from 1970 and its tables' dollar rates from 1980. Every
    conversion divides by the dollar's rate in each year, so every price basis shows 1980
    to 2024. A unit request the dollar series serve natively leaves their rows in dollars,
    so the offer it then states still divides by the dollar's rates."""
    offers = [
        unit_conversion(spec, members=_IDS_MEMBERS, plans=(_IDS_PLAN,), catalogue=_IDS_CATALOGUE)
        for spec in (_usd(_IDS, served=(1970, 2024)), requested(_usd(_IDS, served=(1970, 2024))))
    ]
    assert [
        [(c.code, c.current_years, c.constant_years) for c in o.currencies] for o in offers
    ] == [
        [("EUR", _run(1980, 2024), _run(1980, 2024)), ("USD", _run(1980, 2024), _run(1980, 2024))]
    ] * 2


_IDS_CATALOGUE = ConversionCatalogue(
    recipes=CATALOGUE.recipes,
    tables={
        **CATALOGUE.tables,
        "ConversionRecipeIDS": RecipeTables(
            rate_years={"EUR": _years(1960, 2031), "USD": _years(1980, 2031)},
            deflator_years={"country/GTM": _years(1960, 2026)},
            base_year_min=1980,
            base_year_max=2025,
        ),
    },
    national_currencies=CATALOGUE.national_currencies,
    default_base_year=2024,
)
"""IDS tables whose euro rates run from 1960 and dollar rates from 1980."""
_IDS_PLAN = pair_plan((1970, 2024), (("financingRecipient", "country/GTM"),), provenance=_IDS)
_IDS_MEMBERS = offer_members(roles=("financingRecipient",))


def requested(spec: Spec, request: IdentityUnitRequest | None = None) -> Spec:
    """`spec` with its identity binding its unit through `request`, current US dollars by
    default."""
    request = request or IdentityUnitRequest(currency="USD", prices="current")
    identity = spec.definition.identity.model_copy(
        update={"facets": {"unit": IdentityFacetValueRequest(request=request)}}
    )
    definition = spec.definition.model_copy(update={"identity": identity})
    return spec.model_copy(update={"definition": definition})


_INR_CATALOGUE = ConversionCatalogue(
    recipes=CATALOGUE.recipes,
    tables={
        **CATALOGUE.tables,
        "ConversionRecipeIMF": RecipeTables(
            rate_years={"INR": _years(1980, 2031), "USD": _years(1960, 2031)},
            deflator_years={"country/IND": _years(1980, 2026)},
            base_year_min=1980,
            base_year_max=2025,
        ),
    },
    national_currencies={"country/IND": "INR"},
    default_base_year=2024,
)
"""IMF tables holding rupee and dollar rates, and India's deflator."""
_INR_PLAN = pair_plan(
    (1990, 2024), (("observationAbout", "country/IND"),), provenance=_WEO, unit="INR"
)


def test_a_bare_iso_code_unit_offers_and_counts_its_conversions():
    """India's nominal GDP is served in the base Data Commons unit `INR`, which the unit
    registry reads as rupees: the answer offers its tables' currencies, a current-price
    rupee request leaves its counts alone, and a dollar request counts the rows it keeps."""
    spec = _spec(
        facets={
            "unit": ResolvedFacet(basis="fallback", ref="INR", currency="INR"),
            "provenance": ResolvedFacet(basis="fallback", ref=_WEO),
        }
    )
    served = spec.model_copy(
        update={
            "resolved": spec.resolved.model_copy(
                update={
                    "download": DownloadFacts(
                        rows=35, rows_exact=True, series=1, window=_run(1990, 2024)
                    )
                }
            )
        }
    )
    offer = unit_conversion(
        served,
        members=offer_members(population_type="EconomicProduction"),
        plans=(_INR_PLAN,),
        catalogue=_INR_CATALOGUE,
    )
    assert offer is not None
    assert [(c.code, c.current_years) for c in offer.currencies] == [
        ("INR", _run(1990, 2024)),
        ("USD", _run(1990, 2024)),
    ]

    def counted(currency: str):
        request = IdentityUnitRequest(currency=currency, prices="current")
        return counted_conversion(
            _INR_PLAN,
            {"unit": IdentityFacetValueRequest(request=request)},
            catalogue=_INR_CATALOGUE,
        )

    assert counted("INR") is None
    assert isinstance(counted("USD"), CountedConversion)


_GTM_GDP = pair_plan(
    (1990, 2024), (("observationAbout", "country/GTM"),), provenance=_WEO, unit="INR"
)


@pytest.mark.parametrize(
    ("plan", "currency", "catalogue", "years"),
    [
        pytest.param(_INR_PLAN, "USD", _INR_CATALOGUE, _years(1980, 2031), id="dollar-rates"),
        pytest.param(_INR_PLAN, "INR", _INR_CATALOGUE, None, id="native-current-prices"),
        pytest.param(_INR_PLAN, "USD", None, UNDECIDED, id="no-catalogue"),
        pytest.param(
            pair_plan((1990, 2024), (("observationAbout", "country/IND"),), provenance=NO_RECIPE),
            "EUR",
            _INR_CATALOGUE,
            UNDECIDED,
            id="no-recipe",
        ),
        pytest.param(
            pair_plan((1990, 2024), (("observationAbout", "country/IND"),), unit="Count"),
            "EUR",
            _INR_CATALOGUE,
            UNDECIDED,
            id="no-currency-unit",
        ),
        pytest.param(
            _INR_PLAN,
            IdentityCurrencyRole(role="origin"),
            _INR_CATALOGUE,
            UNDECIDED,
            id="undeclared-role",
        ),
        pytest.param(
            _GTM_GDP,
            IdentityCurrencyRole(role="observationAbout"),
            _INR_CATALOGUE,
            UNDECIDED,
            id="no-national-currency",
        ),
    ],
)
def test_request_rate_years_are_the_years_every_rate_the_request_reads_is_held(
    plan, currency, catalogue, years
):
    """Converting India's rupee GDP into dollars reads the rupee and dollar rates, held from
    1980 to 2030. A current-price rupee request reads none and bounds no year. A conversion
    the counts cannot read (no catalogue, no recipe, a unit outside the currencies, a role the
    members do not declare, or a role whose entities no currency names) leaves the years
    undecided."""
    request = IdentityUnitRequest(currency=currency, prices="current")
    facets = {"unit": IdentityFacetValueRequest(request=request)}

    assert request_rate_years(plan, facets, catalogue=catalogue) == years


@pytest.mark.parametrize(
    ("base_year", "years"),
    [
        pytest.param(2024, _years(1960, 2031), id="base-year-held"),
        pytest.param(2022, frozenset(), id="base-year-missing"),
    ],
)
def test_request_rate_years_at_constant_prices_read_the_targets_rate_in_the_base_year(
    base_year, years
):
    """A constant-price euro request reads the dollar rate in each year and the euro rate in
    the base year alone, so the euro table's missing 2022 bounds no year unless it is the
    base year, which then leaves no year to convert."""
    plan = pair_plan((1990, 2024), (("observationAbout", "country/GTM"),))
    request = IdentityUnitRequest(currency="EUR", prices="constant", base_year=base_year)
    facets = {"unit": IdentityFacetValueRequest(request=request)}

    assert request_rate_years(plan, facets, catalogue=CATALOGUE) == years


def test_request_rate_years_read_every_served_currency_and_the_one_the_request_names():
    """A dollar request over a series served in quetzales and one served in dollars reads
    the quetzal rate, held from 1980, though the dollar series converts to itself."""
    quetzales = pair_plan((1990, 2024), (("observationAbout", "country/GTM"),), unit="CurrencyGTQ")
    dollars = pair_plan((1990, 2024), (("observationAbout", "country/DEU"),))
    plan = PairPlan(
        share_latest_year=False,
        members=quetzales.members,
        years=None,
        series=quetzales.series + dollars.series,
        declared=NO_DECLARED_POLICIES,
    )
    request = IdentityUnitRequest(currency="USD", prices="current")
    facets = {"unit": IdentityFacetValueRequest(request=request)}

    assert request_rate_years(plan, facets, catalogue=CATALOGUE) == _years(1980, 2031)


@pytest.mark.parametrize(
    ("currency", "years"),
    [
        pytest.param("USD", None, id="lead-native"),
        pytest.param("GTQ", _years(1980, 2031), id="lead-converts"),
    ],
)
def test_request_rate_years_of_a_bulk_plan_read_the_lead_s_key_as_the_door_does(currency, years):
    """A bulk read converts its members under the lead's unit and provenance
    (`rate_years.served_keys`), as the door does, though a second member's selection serves
    a facet in euros. A dollar request is natively satisfied and bounds no year, and a
    quetzal request reads the dollar and quetzal rates alone, so the euro table's missing
    2022 bounds none."""
    pair = (("financingRecipient", "country/GTM"),)
    candidates = {
        facet_id: role_candidate(
            facet_id=facet_id,
            role_tuples=[pair],
            latest_date="2021",
            provenance_id=CRS,
            unit=unit,
        )
        for facet_id, unit in (("FM1", "CurrencyUSD"), ("FM2", "CurrencyEUR"))
    }
    plan = BulkPlan(
        members=("TEST/Flow", "TEST/FlowB"),
        years=None,
        facet_id="FM1",
        selected={"TEST/Flow": ("FM1",), "TEST/FlowB": ("FM2",)},
        candidates=merge_role_candidates(
            {"TEST/Flow": [candidates["FM1"]], "TEST/FlowB": [candidates["FM2"]]},
            ["TEST/Flow", "TEST/FlowB"],
        ),
        declared=NO_DECLARED_POLICIES,
    )
    request = IdentityUnitRequest(currency=currency, prices="current")
    facets = {"unit": IdentityFacetValueRequest(request=request)}

    assert request_rate_years(plan, facets, catalogue=CATALOGUE) == years


def test_a_converted_answer_still_offers_conversion():
    """An answer already in constant 2024 euros offers the same conversions, from the
    dollars its series are served in."""
    request = IdentityUnitRequest(currency="EUR", prices="constant", base_year=2024)
    spec = _spec(
        facets={"unit": ResolvedFacet(basis="bound", ref="CurrencyEUR", currency="EUR")},
        resolved_sources=[_ref(CRS, "CRS")],
        identity_facets={"unit": IdentityFacetValueRequest(request=request)},
    )
    plan = pair_plan((1990, 2024), (("observationAbout", "country/GTM"),))
    assert _offer(spec, plans=(plan,)) is not None
    assert _offer(spec) is None, "a unit request leaves the native currency to the plan"


# --- The conversion accepts every offer -------------------------------------------------


def _rate_tables(catalogue: ConversionCatalogue, recipe_id: str) -> tuple[RateTable, RateTable]:
    """The exchange-rate and deflator tables behind `catalogue`'s `recipe_id` tables, with
    an actual value in every year they hold."""
    recipe = RECIPE_BODIES[recipe_id]
    tables = catalogue.tables[recipe_id]
    rates = [
        (f"Currency{code}", year, "actual")
        for code, years in tables.rate_years.items()
        for year in years
    ]
    deflators = [
        (entity, year, "actual")
        for entity, years in tables.deflator_years.items()
        for year in years
    ]
    provenance = recipe.table_provenance
    return (
        _table("exchange_rate", recipe.exchange_rate_variable, provenance, rates),
        _table("deflator", recipe.deflator_variable, provenance, deflators),
    )


@pytest.mark.parametrize(
    ("spec", "members", "plan", "catalogue", "recipe_id", "donors"),
    [
        pytest.param(
            _usd(entities=[_entity_from("country/DEU", "Germany")], served=(1965, 2024)),
            offer_members(roles=_DONORS),
            _GERMAN_AID,
            CATALOGUE,
            "ConversionRecipeDAC",
            ("country/DEU",),
            id="german-aid",
        ),
        pytest.param(
            _usd(served=(1965, 2024)),
            offer_members(roles=_DONORS),
            _DONORS_AID,
            CATALOGUE,
            "ConversionRecipeDAC",
            ("country/DEU", "country/FRA"),
            id="open-donors",
        ),
        pytest.param(
            requested(_usd(_IDS, served=(1970, 2024))),
            _IDS_MEMBERS,
            _IDS_PLAN,
            _IDS_CATALOGUE,
            "ConversionRecipeIDS",
            ("country/GTM",),
            id="ids-native-dollar-request",
        ),
    ],
)
def test_the_conversion_accepts_every_year_and_base_year_the_offer_states(
    spec, members, plan, catalogue, recipe_id, donors
):
    """Each offered currency, price basis and base year converts every row the offer's
    years hold, at every entity the plan serves on the deflator role, under the check a
    conversion runs (`require_conversion_coverage`)."""
    offer = unit_conversion(spec, members=members, plans=(plan,), catalogue=catalogue)
    assert offer is not None
    recipe = RECIPE_BODIES[recipe_id]
    exchange_rates, deflators = _rate_tables(catalogue, recipe_id)
    checked = 0
    for currency in offer.currencies:
        target = f"Currency{currency.code}"
        if (window := currency.current_years) is not None:
            years = list(range(window.start_year, window.end_year + 1))
            require_conversion_coverage(
                prices="current",
                base_year=None,
                recipe=recipe,
                native_currency="CurrencyUSD",
                target_currencies=[target] * len(years),
                deflator_entities=None,
                years=years,
                exchange_rate_table=exchange_rates,
            )
            checked += 1
        if (window := currency.constant_years) is None:
            continue
        assert currency.base_year_min is not None and currency.base_year_max is not None
        rows = [
            (year, donor)
            for year in range(window.start_year, window.end_year + 1)
            for donor in donors
        ]
        for base_year in range(currency.base_year_min, currency.base_year_max + 1):
            require_conversion_coverage(
                prices="constant",
                base_year=base_year,
                recipe=recipe,
                native_currency="CurrencyUSD",
                target_currencies=[target] * len(rows),
                deflator_entities=[donor for _year, donor in rows],
                years=[year for year, _donor in rows],
                exchange_rate_table=exchange_rates,
                deflator_table=deflators,
            )
            checked += 1
    assert checked > len(offer.currencies)


@pytest.mark.parametrize(
    ("spec", "members"),
    [
        pytest.param(_usd(), offer_members("FinancialPosition"), id="stock"),
        pytest.param(_usd(), offer_members(qualifier="RealValue"), id="constant-prices-series"),
        pytest.param(_usd(NO_RECIPE), offer_members(), id="provenance-without-recipe"),
        pytest.param(
            _spec(facets={"unit": ResolvedFacet(basis="fallback", ref="Percent")}),
            offer_members(),
            id="not-a-currency",
        ),
    ],
)
def test_no_recipe_offers_nothing(spec: Spec, members):
    assert _offer(spec, members) is None


def test_a_composite_offers_the_recipe_its_component_tables_share():
    """A composite answer's provenance facet names the composite, which names no recipe; its
    component tables do, and they share one."""
    composite = DECLARED_COMPOSITES[CRS_INCLUSIVE]
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType(
            {recipe.dataset: "ConversionRecipeDAC" for recipe in composite.components}
        ),
        tables=CATALOGUE.tables,
        national_currencies=CATALOGUE.national_currencies,
        default_base_year=2024,
    )
    plan = pair_plan((1990, 2024), (("observationAbout", "country/GTM"),))

    offer = unit_conversion(
        _usd(composite.provenance, served=(1990, 2024)),
        members=offer_members(),
        plans=(plan,),
        catalogue=catalogue,
    )

    assert offer is not None
    assert [currency.code for currency in offer.currencies] == ["EUR", "GTQ", "USD"]


def test_a_role_bound_to_one_entity_offers_its_national_currency():
    offer = _offer(
        _usd(entities=[_entity_from("country/DEU", "Germany"), _entity_to("country/GTM", "G")])
    )
    assert offer is not None
    assert offer.role_currencies == {"origin": "EUR", "destination": "GTQ"}


def test_a_role_currency_the_offer_leaves_out_is_absent():
    """A currency with no rate in any base year or served year is no offer to name."""
    tables = RecipeTables(
        rate_years={"EUR": _years(1960, 1970), "USD": _years(1960, 2031)},
        deflator_years={},
        base_year_min=2000,
        base_year_max=2025,
    )
    catalogue = ConversionCatalogue(
        recipes=CATALOGUE.recipes,
        tables={**CATALOGUE.tables, "ConversionRecipeDAC": tables},
        national_currencies=CATALOGUE.national_currencies,
        default_base_year=2024,
    )
    spec = _usd(entities=[_entity_from("country/DEU", "Germany")], served=(1990, 2024))
    offer = unit_conversion(spec, members=offer_members(), plans=(), catalogue=catalogue)
    assert offer is not None
    assert [currency.code for currency in offer.currencies] == ["USD"]
    assert offer.role_currencies == {}


def test_a_role_bound_to_a_group_offers_no_currency():
    """The 27 EU members are no single entity to name a currency for, so origin is absent."""
    members = [_entity_from(f"country/{code}", code) for code in ("DEU", "FRA", "ITA")]
    offer = _offer(_usd(entities=[*members, _entity_to("country/GTM", "Guatemala")]))
    assert offer is not None
    assert offer.role_currencies == {"destination": "GTQ"}


def test_an_entity_with_no_national_currency_is_absent():
    spec = _usd(_WEO, entities=[_entity_subject("africa", "Africa")])
    offer = _offer(spec, offer_members("EconomicProduction"))
    assert offer is not None
    assert offer.role_currencies == {}


def test_an_answer_offers_nothing_without_a_bound_catalogue():
    spec = _usd()
    assert (
        with_unit_conversion(spec, members=offer_members(), plans=()).resolved.unit_conversion
        is None
    )
    with bound_conversion_catalogue(CATALOGUE):
        assert with_unit_conversion(
            spec, members=offer_members(), plans=()
        ).resolved.unit_conversion


@pytest.mark.parametrize(
    ("provenance", "member_roles", "expected"),
    [
        pytest.param(CRS, (_DONORS,), "donor", id="dac-aid-by-the-donor"),
        pytest.param(_IDS, (_DONORS,), "recipient", id="ids-debt-by-the-debtor"),
        pytest.param(CRS, (("observationAbout",),), "donor", id="dac-subject-by-the-dac-table"),
        pytest.param(CRS, (_DONORS, ("observationAbout",)), "donor", id="dac-members-on-two-roles"),
        pytest.param(_WEO, (("observationAbout",),), "national", id="imf-subject"),
        pytest.param(_WEO, (_DONORS, ("observationAbout",)), None, id="imf-members-on-two-bases"),
    ],
)
def test_an_offer_states_whose_prices_deflate_it_from_its_members_declared_roles(
    provenance: str, member_roles: tuple[tuple[str, ...], ...], expected: str | None
):
    """The basis follows the served recipe and the deflator role each member declares under
    it (`resolve_deflator_role`), the role the conversion deflates by, so members on roles
    of two bases state none."""
    population = "EconomicProduction" if provenance == _WEO else "FinancialFlow"
    members = [
        member for roles in member_roles for member in offer_members(population, roles=roles)
    ]
    with bound_conversion_catalogue(CATALOGUE):
        converted = with_unit_conversion(_usd(provenance), members=members, plans=())
    assert converted.resolved.unit_conversion is not None
    assert converted.resolved.unit_conversion.deflation_basis == expected


@pytest.mark.parametrize(
    ("spec", "bound", "warns"),
    [
        pytest.param(_usd(), None, True, id="currency-no-catalogue-loaded"),
        pytest.param(_usd(), CATALOGUE, False, id="currency-catalogue-loaded"),
        pytest.param(
            _spec(facets={"unit": ResolvedFacet(basis="fallback", ref="Percent")}),
            None,
            False,
            id="not-a-currency",
        ),
    ],
)
def test_a_currency_answer_warns_while_no_catalogue_is_loaded(spec: Spec, bound, warns):
    """A null offer from an app that has loaded no catalogue reflects a missing load, so the
    part says so."""
    with bound_conversion_catalogue(bound):
        warning = conversion_unavailable_warning(spec)
    assert (warning.code if warning is not None else None) == (
        "unit_conversion_unavailable" if warns else None
    )


def test_no_warning_outside_a_request_scope():
    assert conversion_unavailable_warning(_usd()) is None


@pytest.mark.parametrize("status", ["definite", "candidates"])
@pytest.mark.parametrize(("bound", "warns"), [(None, True), (CATALOGUE, False)])
def test_a_dollar_part_carries_the_warning_while_no_catalogue_is_loaded(bound, warns, status):
    """The part assembled for a dollar answer, or for a set of dollar readings, each of which
    states its own offer, as the app's request scope binds the service's catalogue or,
    before any load succeeds, none."""

    def dollars(constraint: str) -> Spec:
        spec = conjoin_spec(PERSON_SHAPE, constraint)
        unit = ResolvedFacet(basis="fallback", ref="CurrencyUSD", currency="USD")
        facets = {**spec.resolved.facets, "unit": unit}
        resolved = spec.resolved.model_copy(update={"facets": facets})
        return spec.model_copy(update={"resolved": resolved})

    region = conjoin_region(dollars("any"), "aid", status=status, extra_specs=(dollars("other"),))
    with bound_conversion_catalogue(bound):
        response = assemble_region(
            region,
            query="aid",
            extra_warnings=[],
            start_ms=now_ms(),
            engine_build="test",
            max_candidates=10,
        )
    codes = [warning.code for warning in response.parts[0].warnings]
    assert ("unit_conversion_unavailable" in codes) is warns


# --- Loading the catalogue -------------------------------------------------------------


class _Graph:
    """A graph holding the recipe each provenance or Dataset names, the Datasets each
    provenance is part of, the conversion tables' refresh date and base year, and the
    currency units with the places they serve. `extra` adds or replaces nodes."""

    _CURRENCIES: ClassVar[dict[str, tuple[str, ...]]] = {
        "CurrencyEUR": ("country/DEU", "country/FRA", "country/MNE"),
        "CurrencyGTQ": ("country/GTM",),
        # Montenegro is named by two currencies, so it has none.
        "CurrencyXXX": ("country/MNE",),
    }

    def __init__(self, extra: Mapping[str, Mapping[str, tuple[str, ...]]] | None = None) -> None:
        self._nodes: dict[str, Mapping[str, tuple[str, ...]]] = {
            CRS: {"typeOf": ("Provenance",), "conversionRecipe": ("ConversionRecipeDAC",)},
            _DATASET: {"typeOf": ("Dataset",), "conversionRecipe": ("ConversionRecipeDAC",)},
            _IN_DATASET: {"typeOf": ("Provenance",), "isPartOf": (_DATASET,)},
            _IDS: {"typeOf": ("Provenance",), "conversionRecipe": ("ConversionRecipeIDS",)},
            _WEO: {"typeOf": ("Provenance",), "conversionRecipe": ("ConversionRecipeIMF",)},
            **{
                dcid: {"lastDataRefreshDate": (_REFRESH,), "deflatorBaseYear": ("2024",)}
                for dcid in TABLE_PROVENANCES
            },
            **{
                unit: {"typeOf": ("CurrencyUnit",), "nationalCurrencyOf": places}
                for unit, places in self._CURRENCIES.items()
            },
            "DACCountriesTotal": {"name": ("DAC countries, total",)},
            "country/GTM": {"name": ("Guatemala",)},
            **(extra or {}),
        }

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str], deadline: float | None = None
    ) -> dict[str, Mapping[str, tuple[str, ...]] | None]:
        arcs: dict[str, Mapping[str, tuple[str, ...]] | None] = {}
        for dcid in dcids:
            node = self._nodes.get(dcid, {"typeOf": ("Provenance",)})
            arcs[dcid] = {prop: node[prop] for prop in properties if prop in node} or None
        return arcs

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        subjects = tuple(
            subject for subject, node in self._nodes.items() if dcid in node.get(property, ())
        )
        return SubjectPage(dcids=subjects, truncated=False)


def _table(kind, stat_var: str, provenance: str, rows: list[tuple[str, int, str]]) -> RateTable:
    table = pa.table(
        {
            "entity": [entity for entity, _, _ in rows],
            "year": [year for _, year, _ in rows],
            "value": [1.0] * len(rows),
            "facet": [facet for _, _, facet in rows],
        },
        schema=RATE_TABLE_SCHEMA,
    )
    return RateTable(kind, stat_var, provenance, f"v-{stat_var}", _REFRESH, table)


def _cache() -> RateTableCache:
    """Every recipe's tables: rates for US dollars, euros, quetzales, and Zimbabwe gold,
    which no unit request accepts; deflators with actual values from 1960 to 2025 and a
    projection for 2026."""
    cache = RateTableCache()
    for recipe in RECIPE_BODIES.values():
        rates = [(f"Currency{code}", 2020, "actual") for code in ("USD", "EUR", "GTQ", "ZWG")]
        deflators = [
            ("DACCountriesTotal", 1960, "actual"),
            ("DACCountriesTotal", 2025, "actual"),
            ("DACCountriesTotal", 2026, "projected"),
        ]
        provenance = recipe.table_provenance
        cache.admit(_table("exchange_rate", recipe.exchange_rate_variable, provenance, rates))
        cache.admit(_table("deflator", recipe.deflator_variable, provenance, deflators))
    return cache


def _load(graph: _Graph | None = None) -> ConversionCatalogue:
    graph = graph if graph is not None else _Graph()
    return load_conversion_catalogue(graph=graph, reader=graph, sdmx=None, cache=_cache())


def test_the_catalogue_reads_each_provenances_recipe_from_it_or_its_dataset():
    assert dict(_load().recipes) == {
        CRS: "ConversionRecipeDAC",
        _DATASET: "ConversionRecipeDAC",
        _IN_DATASET: "ConversionRecipeDAC",
        _IDS: "ConversionRecipeIDS",
        _WEO: "ConversionRecipeIMF",
    }


_IDS_DATASET = "dc/d/DebtStatistics"
_IN_TWO = "provenance/InTwoDatasets"


@pytest.mark.parametrize(
    ("datasets", "first"),
    [
        ((_DATASET, _IDS_DATASET), "ConversionRecipeDAC"),
        ((_IDS_DATASET, _DATASET), "ConversionRecipeIDS"),
    ],
)
def test_a_provenance_in_two_datasets_takes_the_first_ones_recipe_as_the_materialiser_does(
    datasets: tuple[str, str], first: str
):
    graph = _Graph(
        {
            _IDS_DATASET: {"typeOf": ("Dataset",), "conversionRecipe": ("ConversionRecipeIDS",)},
            _IN_TWO: {"typeOf": ("Provenance",), "isPartOf": datasets},
        }
    )
    arcs = graph.node_arcs_many([_IN_TWO], properties=CONVERSION_NODE_PROPERTIES)[_IN_TWO]
    materialised = resolve_recipe(graph, provenance_id=_IN_TWO, provenance_arcs=arcs)
    assert materialised.recipe_id == first
    assert _load(graph).recipe(_IN_TWO) is materialised


@pytest.mark.parametrize(
    ("dataset", "north", "south", "recipe"),
    [
        pytest.param(("ConversionRecipeIMF",), (), (), "ConversionRecipeIMF", id="node"),
        pytest.param(
            (),
            ("ConversionRecipeDAC",),
            ("ConversionRecipeDAC",),
            "ConversionRecipeDAC",
            id="members-agree",
        ),
        pytest.param(
            (), ("ConversionRecipeDAC",), ("ConversionRecipeIMF",), None, id="members-differ"
        ),
        pytest.param((), ("ConversionRecipeDAC",), (), None, id="a-member-names-none"),
    ],
)
def test_a_declared_dataset_converts_under_the_recipe_the_materialiser_resolves_for_it(
    dataset: tuple[str, ...], north: tuple[str, ...], south: tuple[str, ...], recipe: str | None
):
    """An answer cites a declared dataset by its id, which the catalogue keys its node's
    recipe under, and reads its members' when the node names none, as a mint of it does."""
    from tests.data_tools.materialise._ledger import LEDGER, NORTH, SOUTH, bound_ledger_index

    def node(types: str, recipes: tuple[str, ...], **arcs: tuple[str, ...]):
        return {"typeOf": (types,), **({"conversionRecipe": recipes} if recipes else {}), **arcs}

    graph = _Graph(
        {
            LEDGER: node("Dataset", dataset),
            NORTH: node("Provenance", north, isPartOf=(LEDGER,)),
            SOUTH: node("Provenance", south, isPartOf=(LEDGER,)),
        }
    )
    catalogue = _load(graph)
    arcs = graph.node_arcs_many([LEDGER], properties=CONVERSION_NODE_PROPERTIES)[LEDGER]

    with bound_ledger_index():
        offered = catalogue.recipe(LEDGER)
        if recipe is None:
            with pytest.raises(RecipeNotDeclaredError):
                resolve_recipe(graph, provenance_id=LEDGER, provenance_arcs=arcs)
        else:
            assert resolve_recipe(graph, provenance_id=LEDGER, provenance_arcs=arcs) is offered

    assert (offered.recipe_id if offered is not None else None) == recipe


@pytest.mark.parametrize(
    "extra",
    [
        # The provenance names two recipes: the materialiser refuses it, so the catalogue
        # offers none rather than its Dataset's.
        {
            _IN_DATASET: {
                "isPartOf": (_DATASET,),
                "conversionRecipe": ("ConversionRecipeDAC", "ConversionRecipeIMF"),
            }
        },
        # Its first Dataset names a recipe this deployment has no body for.
        {
            "dc/d/Ghost": {"typeOf": ("Dataset",), "conversionRecipe": ("recipe/Ghost",)},
            _IN_DATASET: {"isPartOf": ("dc/d/Ghost", _DATASET)},
        },
    ],
)
def test_the_catalogue_offers_no_recipe_for_a_provenance_the_materialiser_refuses(extra):
    graph = _Graph(extra)
    arcs = graph.node_arcs_many([_IN_DATASET], properties=CONVERSION_NODE_PROPERTIES)[_IN_DATASET]
    with pytest.raises(UpstreamResponseError):
        resolve_recipe(graph, provenance_id=_IN_DATASET, provenance_arcs=arcs)
    assert _IN_DATASET not in _load(graph).recipes


def test_the_catalogue_holds_the_tables_accepted_currencies_and_actual_years():
    catalogue = _load()
    assert catalogue.tables["ConversionRecipeDAC"] == RecipeTables(
        rate_years={code: frozenset({2020}) for code in ("EUR", "GTQ", "USD")},
        deflator_years={"DACCountriesTotal": frozenset({1960, 2025, 2026})},
        base_year_min=1960,
        base_year_max=2025,
    )
    assert catalogue.default_base_year == 2024
    # Guatemala has a national currency and no deflator row: a constant-price answer that
    # leaves out its rows still names it.
    assert dict(catalogue.entity_names) == {
        "DACCountriesTotal": "DAC countries, total",
        "country/GTM": "Guatemala",
    }


def test_a_place_two_currencies_name_has_no_national_currency():
    assert dict(_load().national_currencies) == {
        "country/DEU": "EUR",
        "country/FRA": "EUR",
        "country/GTM": "GTQ",
    }


# --- The loading service ---------------------------------------------------------------


def _service() -> ConversionCatalogueService:
    return ConversionCatalogueService(retry_delays_s=(0.01,))


def _until_loaded(service: ConversionCatalogueService, catalogue: ConversionCatalogue) -> bool:
    """Whether `service` publishes `catalogue` within five seconds."""
    for _ in range(500):
        if service.snapshot() is catalogue:
            return True
        threading.Event().wait(0.01)
    return False


def test_a_failed_load_logs_an_error_and_is_retried_until_one_succeeds(caplog):
    service = _service()
    attempts: list[int] = []

    def flaky() -> ConversionCatalogue:
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("graph unavailable")
        return CATALOGUE

    # The app's `search` logger may stop propagating, so attach the capture directly.
    logger = logging.getLogger("dfo_apis.search.retrieval.units.conversion_catalogue")
    logger.addHandler(caplog.handler)
    try:
        service.start(flaky)
        # The first load ends, failed, without waiting out its bound.
        assert not service.wait_first_load(5)
        assert _until_loaded(service, CATALOGUE)
    finally:
        logger.removeHandler(caplog.handler)
        service.close()
    assert len(attempts) == 3
    assert "conversion catalogue load failed" in caplog.text


def test_a_failed_reload_keeps_the_loaded_catalogue():
    service = _service()
    service.start(lambda: CATALOGUE)
    assert service.wait_first_load(5)
    failed = threading.Event()

    def fail() -> ConversionCatalogue:
        failed.set()
        raise RuntimeError("graph unavailable")

    service.start(fail)
    assert failed.wait(5)
    service.close()
    assert service.snapshot() is CATALOGUE


def test_a_reload_requested_during_a_load_runs_after_it_and_the_newest_wins():
    """The first load blocks. Two reloads requested meanwhile run once, after it, so the
    catalogue it publishes is the newest generation's."""
    service = _service()
    release = threading.Event()
    running = threading.Event()
    loads: list[str] = []
    stale = ConversionCatalogue(
        recipes={}, tables={}, national_currencies={}, default_base_year=2023
    )

    def load() -> ConversionCatalogue:
        loads.append("load")
        if len(loads) == 1:
            running.set()
            assert release.wait(5)
            return stale
        return CATALOGUE

    service.start(load)
    assert running.wait(5)
    service.reload_in_background()
    service.reload_in_background()
    release.set()
    assert _until_loaded(service, CATALOGUE)
    service.close()
    assert loads == ["load", "load"]


def test_waiting_for_a_load_that_has_not_finished_returns_false_at_its_bound():
    service = _service()
    release = threading.Event()
    service.start(lambda: (release.wait(5), CATALOGUE)[1])
    assert not service.wait_first_load(0.05)
    release.set()
    assert service.wait_first_load(5)
    service.close()
