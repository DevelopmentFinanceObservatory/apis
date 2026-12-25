"""The years a composite answer counts under a constant-price unit request: those with a row
left once each component's missing deflators leave theirs out
(`download.composite_facts`), and what the answer states of the rest
(`convertibility.composite_omission_departure`)."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import pytest

from dfo_apis.search.models.spec.coverage import YearsWithData
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityFacetValueRequest
from dfo_apis.search.retrieval.download import composite_facts, composite_years
from dfo_apis.search.retrieval.units.conversion import (
    UNDECIDED,
    CountedConversion,
    recipe_conversion,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import ConversionCatalogue, RecipeTables
from dfo_apis.search.scope.composite import CompositeMint, served_components
from search.engine.region.convertibility import composite_omission_departure
from tests.apis.search.scope import test_provider as provider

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
    facts = composite_facts(facts.coverage, catalogue=_CATALOGUE)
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

    stated = composite_years(mint, conversion=conversion, rates=None)

    # Net flows end in 2017 and grant equivalents follow, so a window of 2019 names one table's.
    assert stated == YearsWithData(start_year=2015, end_year=last, gap_years=gaps)
    assert set(range(2015, last + 1)) - set(gaps or ()) == set(whole.years)


def test_a_composite_states_no_year_its_conversion_does_not_settle():
    mint = _headline(_TAIWAN)
    conversion = _constant_dollars(mint)
    rated = frozenset(range(2016, 2024))

    assert composite_years(mint, conversion=conversion, rates=rated) == YearsWithData(
        start_year=2016, end_year=2023, gap_years=[2022]
    )
    assert composite_years(mint, conversion=UNDECIDED, rates=None) is None
    assert composite_years(mint, conversion=conversion, rates=UNDECIDED) is None
    assert composite_years(mint, conversion=conversion, rates=frozenset()) is None
    unread = replace(mint, facts=replace(mint.facts, kept_years=None))
    assert composite_years(unread, conversion=conversion, rates=None) is None
