"""`dfo_analysis_engine.vocabulary.place_type`: the levels of every place typed Country beside another type, and
whether several places sit at one level.

The cells are the `typeOf` values the development mixer lists for the places GDP
(`Amount_EconomicActivity_GrossDomesticProduction_Nominal`, 1,996 places) and female life
expectancy (`LifeExpectancy_Person_Female`, 1,885) have data at.
"""

from __future__ import annotations

import pytest

from dfo_analysis_engine.vocabulary.place_type import (
    IDENTITY_KEY_AXES,
    PARTY_KINDS,
    PARTY_ROLES,
    PLACE_ROLE,
    UNTYPED,
    WHOLE_SIDE_POPULATIONS,
    at_one_level,
    enrichment_columns,
    enrichment_role,
    is_type_column,
    levels_of,
    party_roles_on,
)

# Territories each sovereign state's numbers leave out: countries.
_TERRITORIES = {
    "country/ASM": "AdministrativeArea1,Country",
    "country/BMU": "AdministrativeArea1,Country",
    "country/CYM": "AdministrativeArea1,Country",
    "country/FRO": "AdministrativeArea1,Country",  # codespell:ignore
    "country/GIB": "AdministrativeArea1,Country",
    "country/GRL": "AdministrativeArea1,Country",
    "country/GUM": "AdministrativeArea1,Country",
    "country/MNP": "AdministrativeArea1,Country",
    "country/NCL": "AdministrativeArea1,Country",
    "country/TCA": "AdministrativeArea1,Country",
    "country/VGB": "AdministrativeArea1,Country",
    "country/HKG": "AdministrativeArea1,City,Country,SpecialAdministrativeRegion",
    "country/MAC": "AdministrativeArea1,City,Country,SpecialAdministrativeRegion",
    "country/MAF": "AdministrativeArea,Country",
    "country/PYF": "AdministrativeArea,Country",
    "country/VIR": "AdministrativeArea,Country",
    "country/IND": "Country,Place",
    "country/USA": "Country,Place",
}


@pytest.mark.parametrize("cell", sorted(set(_TERRITORIES.values())))
def test_a_place_typed_country_with_no_nuts_level_is_a_country(cell: str) -> None:
    assert "Country" in levels_of(cell)


def test_a_nuts_region_typed_country_is_not_one() -> None:
    # Åland: Finland's numbers include it.
    assert levels_of("AdministrativeArea1,Country,EurostatNUTS1,Region") == {
        "AdministrativeArea1",
        "EurostatNUTS1",
        "Region",
    }


def test_a_place_sits_at_each_of_its_other_types() -> None:
    assert levels_of("AdministrativeArea1,AdministrativeArea2,City,District,EurostatNUTS2") == {
        "AdministrativeArea1",
        "AdministrativeArea2",
        "City",
        "District",
        "EurostatNUTS2",
    }
    assert levels_of(UNTYPED) == frozenset()


def _uncounted() -> int:
    raise AssertionError("the places need no counting")


def test_several_places_sit_at_one_level_when_they_share_a_place_level() -> None:
    assert at_one_level(["Country", *_TERRITORIES.values()], place_count=_uncounted)
    assert at_one_level(["Country,Place"], place_count=_uncounted)
    assert at_one_level([], place_count=_uncounted)
    assert not at_one_level(["Place", "Country,Place"], place_count=_uncounted)
    assert not at_one_level(
        ["Country", "AdministrativeArea1,Country,EurostatNUTS1,Region"], place_count=_uncounted
    )


@pytest.mark.parametrize("cell", ["Place", "ProvisionalNode", "Region", UNTYPED])
def test_one_place_sits_at_one_level_and_several_sharing_no_place_level_do_not(cell: str) -> None:
    assert at_one_level([cell], place_count=lambda: 1)
    assert not at_one_level([cell], place_count=lambda: 2)


def test_places_of_a_type_whose_places_nest_do_not_sit_at_one_level() -> None:
    # Data Commons types both Sub-Saharan Africa and the Eastern Africa it contains UNGeoRegion.
    assert not at_one_level(["UNGeoRegion"], place_count=lambda: 2)


@pytest.mark.parametrize(
    ("column", "role"),
    [
        ("observationAbout_type", "observationAbout"),
        ("financingRecipient_party_kind", "financingRecipient"),
        ("financingProvider_party_class", "financingProvider"),
        ("financingProvider_party_whole", "financingProvider"),
        ("financingProvider_type", "financingProvider"),
        ("financingExtender_party_kind", "financingExtender"),
        ("financingExtender_type", "financingExtender"),
        ("financingRecipient", None),
        ("flow_kind", None),
        ("financingRecipient_label", None),
    ],
)
def test_an_enrichment_column_names_the_role_it_describes(column: str, role: str | None) -> None:
    assert enrichment_role(column, roles={PLACE_ROLE, *PARTY_ROLES}) == role
    if role is not None:
        assert column in enrichment_columns(role)
    assert is_type_column(column) == column.endswith("_type")


def test_a_bare_suffix_is_no_type_column() -> None:
    assert not is_type_column("_type")


@pytest.mark.parametrize(
    ("cell", "accepted"),
    [
        ("party", True),
        ("residual", True),
        ("total", True),
        ("private", False),
        ("whole_total", False),
        (UNTYPED, False),
    ],
)
def test_a_party_kind_cell_names_one_of_three_kinds(cell: str, accepted: bool) -> None:
    assert (cell in PARTY_KINDS) is accepted


def test_the_extending_agency_is_a_party_on_the_origin_beside_the_provider() -> None:
    """IATI's `financingExtender` includes a kind and sits on the origin axis, so its whole side
    is every provider, as the provider's is."""
    assert party_roles_on("origin") == ("financingExtender", "financingProvider")
    assert party_roles_on("destination") == ("financingRecipient",)
    assert {role: IDENTITY_KEY_AXES[role] for role in PARTY_ROLES} == {
        "financingExtender": "origin",
        "financingProvider": "origin",
        "financingRecipient": "destination",
    }
    assert WHOLE_SIDE_POPULATIONS == {
        "financingExtender": "all donors",
        "financingProvider": "all donors",
        "financingRecipient": "all recipients",
    }


@pytest.mark.parametrize(
    ("key", "axis"),
    [
        ("observationAbout", "place"),
        ("origin", "origin"),
        ("destination", "destination"),
        ("creditor", "origin"),
        ("debtor", "destination"),
        ("source", "origin"),
        ("target", "destination"),
    ],
)
def test_an_identity_key_names_its_axis(key: str, axis: str) -> None:
    assert IDENTITY_KEY_AXES[key] == axis
