"""Which places include the same amounts (`place_overlaps.PlaceOverlaps`)."""

from __future__ import annotations

from typing import Any, cast

import pytest

from datasets_api.place_overlaps import PlaceOverlaps
from dc_graph.client import UNRESOLVED_NODE
from dc_graph.errors import GraphReadError
from dfo_analysis_engine.engine.memberships import PlacesNotTold
from materialise.enrichment import EnrichmentLookup
from tests.datasets_api._graph_doubles import FakeMintGraphReader

# UNICEF's Middle East and North Africa, which no list declares.
_NO_LIST = "undata-geo/G00152000"
# The United Nations' least developed countries, which Bhutan left in 2023.
_LEAST_DEVELOPED = "undata-geo/G00404000"
_ENGLAND, _ENGLAND_AND_WALES = "undata-geo/G00000920", "undata-geo/G00000930"

# The World Bank moved Pakistan out of South Asia.
_PAKISTAN_LEFT = ("WorldBankSouthAsia", "country/PAK", "country/PAK", "WorldBankSouthAsia")

_COUNTRY = ("Country",)
_REGION = ("UNGeoRegion",)
_STATE = ("AdministrativeArea1",)
_ZIP = ("CensusZipCodeTabulationArea",)
_TYPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "Earth": (("Place",), ()),
    "africa": (("Continent",), ("Earth",)),
    "europe": (("Continent",), ("Earth",)),
    "EasternAfrica": (_REGION, ("africa", "Earth")),
    "WesternAfrica": (_REGION, ("africa", "Earth")),
    "NorthernEurope": (_REGION, ("europe", "Earth")),
    "WorldBankLowIncome": (("WorldBankIncomeGroup",), ()),
    "WorldBankLowerMiddleIncome": (("WorldBankIncomeGroup",), ()),
    "WorldBankUpperMiddleIncome": (("WorldBankIncomeGroup",), ()),
    "WorldBankLowAndMiddleIncome": (("WorldBankIncomeGroup",), ()),
    "WorldBankHighIncome": (("WorldBankIncomeGroup",), ()),
    _NO_LIST: (("GeoRegion",), ("Earth",)),
    f"{_NO_LIST}1": (("GeoRegion",), ("Earth",)),
    _ENGLAND: (("GeoRegion",), ("Earth",)),
    _ENGLAND_AND_WALES: (("GeoRegion",), ("Earth",)),
    "country/KEN": (_COUNTRY, ("EasternAfrica", "africa")),
    "country/NGA": (_COUNTRY, ("WesternAfrica", "africa")),
    "country/USA": (_COUNTRY, ("northamerica",)),
    "country/GBR": (_COUNTRY, ("NorthernEurope", "europe")),
    "geoId/06": (_STATE, ("country/USA",)),
    "geoId/48": (_STATE, ("country/USA",)),
    "wikidataId/Q62": (("City",), ("country/USA",)),
    "country/BTN": (_COUNTRY, ("SouthernAsia", "LeastDevelopedCountries", _LEAST_DEVELOPED)),
    "LeastDevelopedCountries": (("UNGeoRegion",), ()),
    _LEAST_DEVELOPED: (("UNGeoRegion",), ()),
    f"{_LEAST_DEVELOPED[:-3]}100": (("UNGeoRegion",), ()),
    f"{_LEAST_DEVELOPED[:-3]}300": (("UNGeoRegion",), ()),
    "country/MDV": (_COUNTRY, ("asia",)),
    "country/AFG": (_COUNTRY, ("asia",)),
    "country/VNM": (_COUNTRY, ("asia",)),
    "country/IDN": (_COUNTRY, ("asia",)),
    "WorldBankIDATotal": (("WorldBankLendingGroup",), ()),
    "undata-geo/G00121000": (("UNGeoRegion",), ()),
    "groups/OPEC": (("Organization",), ()),
    "country/AGO": (_COUNTRY, ("africa",)),
    "country/EST": (_COUNTRY, ("NorthernEurope", "europe")),
    "country/SUN": (_COUNTRY, ()),
    "country/DEU": (_COUNTRY, ("europe",)),
    "country/DDR": (_COUNTRY, ()),
    "country/SDN736": (_COUNTRY, ("africa",)),
    "WorldBankSouthAsia": (("WorldBankRegion",), ()),
    "country/PAK": (_COUNTRY, ("asia",)),
    "country/YUG": (_COUNTRY, ()),
    "country/HRV": (_COUNTRY, ("europe",)),
    "zip/90001": (_ZIP, ("geoId/06",)),
    "zip/90002": (_ZIP, ("geoId/06",)),
    "geoId/06037": (("AdministrativeArea2",), ("geoId/06",)),
}


def _enrichment() -> EnrichmentLookup:
    return EnrichmentLookup(
        cast(
            Any,
            FakeMintGraphReader(
                arcs={
                    ref: {"typeOf": types, "containedInPlace": containers}
                    for ref, (types, containers) in _TYPES.items()
                }
            ),
        )
    )


@pytest.mark.parametrize(
    ("places", "overlap"),
    [
        (("country/KEN", "country/NGA"), None),
        (("country/KEN", "Earth"), ("Earth", "country/KEN", "country/KEN")),
        (("country/KEN", "africa"), ("africa", "country/KEN", "country/KEN")),
        (("africa", "europe"), None),
        (("WesternAfrica", "NorthernEurope"), None),
        (("EasternAfrica", "africa"), ("EasternAfrica", "africa", "country/ATF")),
        (("WorldBankLowIncome", "country/USA"), None),
        # Nigeria was a low income country until 2008, and lower middle income since.
        (
            ("WorldBankLowIncome", "country/NGA"),
            ("WorldBankLowIncome", "country/NGA", "country/NGA", "WorldBankLowIncome"),
        ),
        (("WorldBankLowIncome", "country/AFG"), ("WorldBankLowIncome", "country/AFG", ...)),
        # Estonia left upper middle income, and is in Northern Europe.
        (
            ("WorldBankUpperMiddleIncome", "NorthernEurope"),
            ("WorldBankUpperMiddleIncome", "NorthernEurope", ..., "WorldBankUpperMiddleIncome"),
        ),
        # Viet Nam left the International Development Association, and no source read states
        # every country that did.
        (
            ("WorldBankIDATotal", "country/VNM"),
            ("WorldBankIDATotal", "country/VNM", ..., "WorldBankIDATotal"),
        ),
        (("WorldBankIDATotal", "country/USA"), ("WorldBankIDATotal", "country/USA", None)),
        (("WorldBankLowIncome", "WorldBankLowerMiddleIncome"), None),
        (("WorldBankLowAndMiddleIncome", "WorldBankHighIncome"), None),
        (
            ("WorldBankLowAndMiddleIncome", "WorldBankLowIncome"),
            ("WorldBankLowAndMiddleIncome", "WorldBankLowIncome", "country/AFG"),
        ),
        (
            ("WorldBankUpperMiddleIncome", "country/SUN"),
            ("WorldBankUpperMiddleIncome", "country/SUN", ...),
        ),
        (("EasternAfrica", "WorldBankLowIncome"), ("EasternAfrica", "WorldBankLowIncome", ...)),
        (("geoId/06", "geoId/48"), None),
        (("geoId/06", "country/KEN"), None),
        # Los Angeles County is inside California, a second state beside Texas.
        (("geoId/06037", "geoId/48"), None),
        (("WorldBankSouthAsia", "country/PAK"), _PAKISTAN_LEFT),
        (("country/YUG", "country/KEN"), None),
        (("country/YUG", "country/HRV"), ("country/HRV", "country/YUG", "country/HRV")),
        (("zip/90001", "zip/90002"), None),
        (("zip/90001", "geoId/48"), None),
        (("zip/90001", "geoId/06037"), ("zip/90001", "geoId/06037", None)),
        # One region can include another of its type.
        ((_NO_LIST, f"{_NO_LIST}1"), (_NO_LIST, f"{_NO_LIST}1", None)),
        (("geoId/06037", "country/USA"), ("country/USA", "geoId/06037", "geoId/06037")),
        (("geoId/06037", "geoId/06"), ("geoId/06", "geoId/06037", "geoId/06037")),
        ((_ENGLAND, "country/GBR"), ("country/GBR", _ENGLAND, _ENGLAND)),
        ((_ENGLAND, "europe"), ("europe", _ENGLAND, _ENGLAND)),
        ((_ENGLAND, _ENGLAND_AND_WALES), (_ENGLAND_AND_WALES, _ENGLAND, _ENGLAND)),
        ((_ENGLAND, "country/KEN"), None),
        ((_NO_LIST, "country/KEN"), (_NO_LIST, "country/KEN", None)),
        ((_NO_LIST, "Earth"), ("Earth", _NO_LIST, _NO_LIST)),
        (
            ("groups/OPEC", "country/AGO"),
            ("groups/OPEC", "country/AGO", "country/AGO", "groups/OPEC"),
        ),
        (
            ("groups/OPEC", "country/IDN"),
            ("groups/OPEC", "country/IDN", "country/IDN", "groups/OPEC"),
        ),
        (("groups/OPEC", "country/USA"), None),
        (
            ("LeastDevelopedCountries", "country/BTN"),
            ("LeastDevelopedCountries", "country/BTN", "country/BTN"),
        ),
        (
            (_LEAST_DEVELOPED, "country/MDV"),
            (_LEAST_DEVELOPED, "country/MDV", "country/MDV", _LEAST_DEVELOPED),
        ),
        ((f"{_LEAST_DEVELOPED[:-3]}100", f"{_LEAST_DEVELOPED[:-3]}300"), None),
        ((f"{_LEAST_DEVELOPED[:-3]}100", "country/NGA"), None),
        ((f"{_LEAST_DEVELOPED[:-3]}100", "country/USA"), None),
        ((_LEAST_DEVELOPED, "country/BTN"), (_LEAST_DEVELOPED, "country/BTN", "country/BTN")),
        (
            ("undata-geo/G00121000", "country/SDN736"),
            ("country/SDN736", "undata-geo/G00121000", "country/SDN736"),
        ),
        (("country/SUN", "country/EST"), ("country/EST", "country/SUN", "country/EST")),
        (("country/DDR", "country/DEU"), ("country/DEU", "country/DDR", "country/DDR")),
        (("country/SDN736", "country/KEN"), ("country/SDN736", "country/KEN", None)),
        (("country/SDN736", "africa"), ("africa", "country/SDN736", "country/SDN736")),
        (("geoId/06", "wikidataId/Q62"), ("geoId/06", "wikidataId/Q62", None)),
        ((_NO_LIST,), None),
    ],
    ids=lambda case: "-".join(map(str, case)) if isinstance(case, tuple) else "apart",
)
def test_two_places_overlap_when_one_is_inside_the_other_or_both_share_a_country(places, overlap):
    found = next(PlaceOverlaps(reads=_enrichment())(places), None)

    if overlap is None:
        assert found is None
        return
    assert found is not None
    first, second, shared, *in_some_years = overlap
    if isinstance(found, PlacesNotTold):
        assert shared is None
        assert found.named and {first, second} <= found.ones | found.others
        return
    assert found.in_some_years == (in_some_years[0] if in_some_years else None)
    assert found.places == (first, second)
    if shared is ...:
        assert found.shared is not None and found.shared.startswith("country/")
    else:
        assert found.shared == shared


def test_many_places_not_told_apart_are_groups_and_not_pairs():
    """The ZIP code areas of a county can cross its border, and two of them share nothing."""
    county = "geoId/06037"
    areas = [f"zip/{at}" for at in range(5_000)]
    arcs = {ref: {"typeOf": _ZIP, "containedInPlace": ("geoId/06",)} for ref in areas} | {
        ref: {"typeOf": _TYPES[ref][0], "containedInPlace": _TYPES[ref][1]}
        for ref in (county, "geoId/06")
    }
    reads = EnrichmentLookup(cast(Any, FakeMintGraphReader(arcs=arcs)))

    found = list(PlaceOverlaps(reads=reads)([*areas, county]))

    every, one = frozenset(areas), frozenset({county})
    assert len(found) == 2
    assert set(found) == {PlacesNotTold(every, one), PlacesNotTold(one, every)}


def test_a_containing_place_with_no_id_is_a_failed_read():
    arcs = {
        ref: {"typeOf": ("GeoRegion",), "containedInPlace": (UNRESOLVED_NODE,)}
        for ref in (_NO_LIST, "geoId/06")
    }
    enrichment = EnrichmentLookup(cast(Any, FakeMintGraphReader(arcs=arcs)))

    with pytest.raises(GraphReadError):
        next(PlaceOverlaps(reads=enrichment)((_NO_LIST, "geoId/06")), None)


def test_countries_alone_are_told_apart_with_no_read():
    class _NoReads:
        def lookup(self, refs: Any) -> Any:
            raise AssertionError(refs)

        containers = lookup

    countries = ("country/KEN", "country/NGA", "country/USA")
    assert list(PlaceOverlaps(reads=_NoReads())(countries)) == []
