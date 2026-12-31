"""The years a composite answer counts under a constant-price unit request: those with a row
left once each component's missing deflators leave theirs out
(`download.composite_facts`), and what the answer states of the rest
(`convertibility.composite_omission_departure`)."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Any
from unittest.mock import Mock

import httpx
import pytest

from dfo_apis.search.models.response import DefinitePart
from dfo_apis.search.models.spec.coverage import YearsWithData
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
    IdentityFacetValueRequest,
)
from dfo_apis.search.retrieval.download import (
    composite_facts,
    composite_recent_parties,
    composite_years,
)
from dfo_apis.search.retrieval.units.conversion import (
    UNDECIDED,
    CountedConversion,
    recipe_conversion,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import (
    ConversionCatalogue,
    RecipeTables,
    bound_conversion_catalogue,
)
from dfo_apis.search.scope.composite import (
    CompositeMint,
    _counted_year,
    served_components,
)
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_INCLUSIVE
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.region.convertibility import composite_omission_departure
from tests.apis.search import test_dac2a_destination_populations as dac2a
from tests.apis.search.scope import test_provider as provider
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.apis.search.support._harness import MATERIALISE_BASE_URL, offline_resolve, walk_arcs
from tests.apis.search.test_aid_dataset_bind_e2e import ScriptedLLM
from tests.apis.search.test_promote_shape_sample import SampleReader
from tests.apis.search.test_whole_total_bind_e2e import DAC2A, DAC2A_ATTRIBUTED, DAC2A_MEMBER
from tests.data_tools.materialise._rate_table_support import (
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
)

_TAIWAN = "country/TWN"
_AZERBAIJAN = "country/AZE"
_GERMANY = "country/DEU"
_NET, _GRANT_EQUIVALENT = (
    "Amount_FinancialFlow_Net_Disbursement_DAC1AidType1010_Nominal",
    "GrantEquivalent_FinancialFlow_Disbursement_DAC1AidType1010_Nominal",
)
_YEARS = frozenset(range(2010, 2026))
_CATALOGUE = ConversionCatalogue(
    recipes=MappingProxyType({provider._DAC1: "ConversionRecipeDAC"}),
    tables=MappingProxyType(
        {
            "ConversionRecipeDAC": RecipeTables(
                rate_years={"USD": _YEARS},
                deflator_years={
                    _TAIWAN: _YEARS - {2022},
                    _AZERBAIJAN: frozenset(range(2010, 2021)),
                    _GERMANY: _YEARS,
                },
                base_year_min=2010,
                base_year_max=2025,
            )
        }
    ),
    national_currencies=MappingProxyType({}),
    default_base_year=2024,
    entity_names=MappingProxyType(
        {_TAIWAN: "Taiwan", _AZERBAIJAN: "Azerbaijan", _GERMANY: "Germany"}
    ),
)


def _headline(
    *donors: str, base_year: int | None = 2020, window: tuple[int, int] = (2015, 2024)
) -> CompositeMint:
    """The OECD headline of `donors` over `window`, each with net flows and grant equivalents
    in every year its component serves, in constant dollars of `base_year`, or in current
    dollars with None."""
    facts = provider._dac1_facts(
        extra=[
            (member, d, range(2015, 2025)) for member in (_NET, _GRANT_EQUIVALENT) for d in donors
        ]
    )
    document = provider._dac1_identity(
        provider._DAC1_TOTAL_ODA, donors, window=window, headline=True
    ).model_dump(mode="json", exclude_none=True)
    prices = {"prices": "current"}
    if base_year is not None:
        prices = {"prices": "constant", "base_year": base_year}
    document["facets"]["unit"] = {"state": "value", "request": {"currency": "USD", **prices}}
    identity = BaseIdentity.model_validate(document)
    facts = composite_facts(facts.coverage, identity_version="spec1", catalogue=_CATALOGUE)
    return CompositeMint(
        identity=identity,
        spec_id=identity_spec_id(identity),
        served=tuple(served_components(document, facts=facts)),
        facts=facts,
    )


@pytest.mark.parametrize(
    ("donors", "lost", "latest", "rows", "text_years"),
    [
        pytest.param((_TAIWAN,), {2022}, [2024, 2023, 2021], 9, {2022}, id="taiwan-gap"),
        pytest.param(
            (_AZERBAIJAN,), {2021, 2022, 2023, 2024}, [2020, 2019, 2018], 6, {2021}, id="azerbaijan"
        ),
        pytest.param((_GERMANY,), set(), [2024, 2023, 2022], 10, None, id="germany-to-the-end"),
        pytest.param((_GERMANY, _TAIWAN), set(), [2024, 2023, 2022], 19, {2022}, id="one-of-two"),
    ],
)
def test_a_composite_counts_the_years_its_deflators_leave_a_row_in(
    donors, lost, latest, rows, text_years
):
    mint = _headline(*donors)
    headline, download = mint.headline(None), mint.download()

    assert mint.years == sorted(set(range(2015, 2025)) - lost)
    assert mint.data_years() == (2015, 2024)
    assert headline is not None and download is not None
    assert [year.year for year in headline.recent_years or []] == latest
    assert download.rows == mint.coverage().observation_count == rows
    departure = composite_omission_departure(mint, catalogue=_CATALOGUE)
    if text_years is None:
        assert departure is None
    else:
        assert departure is not None
        ((_name, left_out, _kept),) = departure[1].omitted_years
        assert text_years <= set(left_out)


def test_a_conversion_leaving_no_row_out_counts_as_none_does():
    """The counts read group by group agree with those of the coverage index."""
    converted, plain = (
        _headline(_GERMANY, _TAIWAN, base_year=2020),
        _headline(_GERMANY, _TAIWAN, base_year=None),
    )
    assert all(item.kept is None for item in plain.served)
    (kept, whole) = (
        {year.year: year for year in (mint.headline(None).recent_years or [])}  # ty: ignore
        for mint in (converted, plain)
    )
    assert kept[2024] == whole[2024]
    assert (kept[2022].observations, whole[2022].observations) == (1, 2)


def _beside(mint: CompositeMint) -> dict[int, dict[str, int]] | None:
    """The counts `build_spec` states beside `mint`'s headline."""
    return composite_recent_parties(mint, conversion=None, catalogue=_CATALOGUE)


def test_a_composite_of_one_year_counts_the_parties_of_the_years_before_it():
    """Taiwan keeps no row in 2022, so a dollar answer counts Germany alone there."""
    for base_year, counts in ((2020, [2, 1, 2]), (None, [2, 2, 2])):
        beside = _beside(_headline(_GERMANY, _TAIWAN, base_year=base_year, window=(2023, 2023)))
        assert beside is not None
        assert list(beside) == [2023, 2022, 2021]
        assert [year["origin"] for year in beside.values()] == counts


def _held_from(first: int, *, window: tuple[int, int] | None) -> CompositeMint:
    """The OECD headline of three donors with data from `first`, of which Germany alone has
    2025."""
    donors = (_GERMANY, _TAIWAN, _AZERBAIJAN)
    facts = provider._dac1_facts(
        extra=[
            (member, donor, range(first, 2026 if donor == _GERMANY else 2025))
            for member in (_NET, _GRANT_EQUIVALENT)
            for donor in donors
        ]
    )
    identity = provider._dac1_identity(
        provider._DAC1_TOTAL_ODA, donors, window=window, headline=True
    )
    document = identity.model_dump(mode="json", exclude_none=True)
    return CompositeMint(
        identity=identity,
        spec_id=identity_spec_id(identity),
        served=tuple(served_components(document, facts=facts)),
        facts=facts,
    )


@pytest.mark.parametrize(
    ("first", "window", "origins"),
    [
        pytest.param(2015, None, {2025: 1, 2024: 3, 2023: 3}, id="latest"),
        pytest.param(2024, None, {2025: 1, 2024: 3}, id="a-year-no-component-has"),
        pytest.param(2015, (2024, 2024), {2024: 3, 2023: 3, 2022: 3}, id="named-year"),
    ],
)
def test_a_composite_counts_the_years_beside_its_own_that_a_component_has(
    monkeypatch, first, window, origins
):
    """One component serves them all, so one read counts them and the headline's."""
    mint = _held_from(first, window=window)
    coverage = mint.facts.coverage.index
    spy = Mock(wraps=coverage.year_counts)
    monkeypatch.setattr(coverage, "year_counts", spy)
    beside = _beside(mint)
    headline = mint.headline(None)
    assert headline is not None and headline.year == max(origins)
    assert spy.call_count == 1
    assert beside is not None
    assert {year: counts["origin"] for year, counts in beside.items()} == origins


def test_a_composite_with_a_component_of_unknown_members_counts_no_year_beside_its_own(
    monkeypatch,
):
    mint = _held_from(2015, window=(2024, 2024))
    known, *rest = mint.counted_beside
    monkeypatch.setitem(mint.__dict__, "counted_beside", [replace(known, members=None), *rest])
    assert _beside(mint) is None


@pytest.mark.parametrize("axis", ["unit", "measurementMethod"])
def test_a_composite_of_a_named_unit_or_method_counts_no_year_beside_its_own(axis):
    """The components' counts read every unit and method."""
    mint = _held_from(2015, window=(2024, 2024))
    facets = {**(mint.identity.facets or {}), axis: IdentityBindingValue(ref="named")}
    named = replace(mint, identity=mint.identity.model_copy(update={"facets": facets}))
    assert _beside(mint) is not None
    assert _beside(named) is None


def test_a_composite_s_year_counts_a_party_of_two_reads_once():
    """Two components read apart share Germany, counted once. The recipients come first in the
    answer's JSON."""
    coverage = build_coverage_index(
        [
            ("V1", "f1", _GERMANY, "country/KEN", [2024]),
            ("V1", "f1", _TAIWAN, "country/KEN", [2024]),
            ("V2", "f2", _GERMANY, "country/KEN", [2024]),
            ("V2", "f2", _AZERBAIJAN, "country/KEN", [2024]),
        ],
        role_names=dict.fromkeys(("V1", "V2"), RoleNames(donor="creditor", recipient="debtor")),
    )
    found = [
        coverage.year_counts(variables=[sv], bound={}, years=[2024], include=frozenset())[2024]
        for sv in ("V1", "V2")
    ]
    counted = _counted_year(2024, found, coverage.role_names["V1"])
    assert counted.series == 4
    assert list(counted.role_counts.items()) == [("debtor", 1), ("creditor", 3)]


def test_an_entity_left_no_row_names_the_years_its_deflators_lack():
    """Taiwan in 2022 alone keeps no row, though its deflators cover the years around it."""
    departure = composite_omission_departure(
        _headline(_TAIWAN, window=(2022, 2022)), catalogue=_CATALOGUE
    )
    assert departure is not None
    ((name, lost, covered),) = departure[1].omitted_years
    assert (name, lost) == ("Taiwan", (2022,))
    assert {2021, 2023} <= set(covered)


def _constant_dollars(mint: CompositeMint) -> CountedConversion:
    """The conversion of `mint`'s unit request over the table identity's roles."""
    unit = (mint.identity.facets or {})["unit"]
    assert isinstance(unit, IdentityFacetValueRequest)
    recipe = _CATALOGUE.recipe(provider._DAC1)
    assert recipe is not None
    conversion = recipe_conversion(
        unit.request,
        recipe,
        roles=("financingProvider",),
        natives=frozenset({"USD"}),
        catalogue=_CATALOGUE,
    )
    assert isinstance(conversion, CountedConversion)
    return conversion


@pytest.mark.parametrize(
    ("donors", "last", "gaps"),
    [
        pytest.param((_TAIWAN,), 2024, [2022], id="taiwan-gap"),
        pytest.param((_AZERBAIJAN,), 2020, None, id="azerbaijan-ends"),
        pytest.param((_GERMANY, _TAIWAN), 2024, None, id="one-of-two"),
    ],
)
def test_a_composite_states_the_years_a_build_has_rows_for_outside_its_window(donors, last, gaps):
    mint = _headline(*donors, window=(2019, 2019))
    conversion = _constant_dollars(mint)
    whole = _headline(*donors, window=(1960, 2025))

    stated = composite_years(mint, conversion=conversion, catalogue=_CATALOGUE)

    # Net flows end in 2017 and grant equivalents follow, so a window of 2019 names one table's.
    assert stated == YearsWithData(start_year=2015, end_year=last, gap_years=gaps)
    assert set(range(2015, last + 1)) - set(gaps or ()) == set(whole.years)


def test_a_composite_states_no_year_its_conversion_does_not_settle():
    mint = _headline(_TAIWAN)
    conversion = _constant_dollars(mint)

    def stated(rated: frozenset[int], *, of: CompositeMint = mint) -> YearsWithData | None:
        tables = replace(conversion.tables, rate_years={"USD": rated})
        return composite_years(
            of, conversion=replace(conversion, tables=tables), catalogue=_CATALOGUE
        )

    assert stated(frozenset(range(2016, 2024))) == YearsWithData(
        start_year=2016, end_year=2023, gap_years=[2022]
    )
    # The base year, 2020, has no rate, so no year converts.
    assert stated(_YEARS - {2020}) is None
    assert composite_years(mint, conversion=UNDECIDED, catalogue=_CATALOGUE) is None
    assert composite_years(mint, conversion=conversion, catalogue=None) is None
    unread = replace(mint, facts=replace(mint.facts, kept_years=None))
    assert stated(_YEARS, of=unread) is None


_KENYA, _ETHIOPIA = "country/KEN", "country/ETH"


@pytest.mark.parametrize("role", ["destination", "origin"])
@pytest.mark.parametrize("prices", ["current", "constant"])
@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)
def test_a_year_stated_in_each_party_s_own_currency_is_one_the_definition_answers(
    role, prices, monkeypatch
):
    """Kenya is in the imputed line alone, so the table the answer reads has no row to it, and its
    currency has no rate in 2019. A year is stated exactly where a request for it alone answers."""
    party = _KENYA if role == "destination" else "country/FRA"
    held = {
        (DAC2A_MEMBER, "country/FRA", _ETHIOPIA): 100,
        (DAC2A_ATTRIBUTED, "country/FRA", _ETHIOPIA): 7,
        (DAC2A_ATTRIBUTED, "country/FRA", _KENYA): 11,
    }
    dac2a.patched_coverage(monkeypatch, held, unit="CurrencyUSD")
    currencies = {_KENYA: "KES", _ETHIOPIA: "ETB", "country/FRA": "EUR"}
    years = frozenset(range(2015, 2023))
    late = currencies[party]
    recipe = "ConversionRecipeDAC"
    catalogue = ConversionCatalogue(
        recipes=MappingProxyType({DAC2A: recipe}),
        tables=MappingProxyType(
            {
                recipe: RecipeTables(
                    rate_years={
                        code: years - {2019} if code == late else years
                        for code in ("USD", *currencies.values())
                    },
                    deflator_years={"country/FRA": years},
                    base_year_min=2015,
                    base_year_max=2022,
                )
            }
        ),
        national_currencies=MappingProxyType(currencies),
        default_base_year=2021,
        entity_names=MappingProxyType({}),
    )
    graph = dac2a.graph_with_parties()
    server = RateTableServer(
        recipe_table_bodies(
            recipe,
            rates={
                f"Currency{code}": dict.fromkeys(sorted(rated), 1.0)
                for code, rated in catalogue.tables[recipe].rate_years.items()
            },
            deflators={"country/FRA": dict.fromkeys(sorted(years), 100.0)},
        ),
        fallback=lambda _request: httpx.Response(404),
    )
    arcs = conversion_arcs(
        recipe_id=recipe,
        provenance_id=DAC2A,
        currencies={
            "CurrencyUSD": (),
            **{f"Currency{c}": (place,) for place, c in currencies.items()},
        },
    )
    clients: dict[str, Any] = {
        "graph": graph,
        "llm": ScriptedLLM(dac2a.VARIABLE),
        "sdmx": dac2a.fake_sdmx(held, unit="CurrencyUSD"),
        "materialise_graph": SampleReader(serve=True, arcs=walk_arcs(graph) | arcs),
        "materialise_sdmx": server.client(base_url=MATERIALISE_BASE_URL),
        "rate_cache": RateTableCache(),
    }
    request = {"currency": {"role": role}, "prices": prices}
    if prices == "constant":
        request["base_year"] = 2021
    identity = dac2a.base_identity(DAC2A_INCLUSIVE)
    document = identity.model_dump(mode="json", exclude_none=True)
    document["facets"]["unit"] = {"state": "value", "request": request}

    def answered(year: int) -> DefinitePart | None:
        window = {"kind": "range", "start_year": year, "end_year": year}
        posted = BaseIdentity.model_validate({**document, "requested_window": window})
        response = offline_resolve(dac2a.definition_request(posted), **clients)
        (part,) = response.parts
        return part if isinstance(part, DefinitePart) else None

    with bound_conversion_catalogue(catalogue):
        parts = {year: answered(year) for year in (2019, 2020, 2021)}

    part = parts[2021]
    assert part is not None
    stated = part.spec.resolved.years_with_data
    assert stated is not None and not stated.gap_years
    assert {y for y, each in parts.items() if each is not None} == set(
        range(stated.start_year, stated.end_year + 1)
    )
