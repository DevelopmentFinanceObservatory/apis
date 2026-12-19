"""Pins the parser entity guard (`entry.entity_guard`): a country the query does not name is
caught, its names in any language and its code pass, and anything but a country passes."""

from __future__ import annotations

import pytest

from dfo_apis.search.runtime.clients.parser_contract import Target
from search.engine.entry.country_adjectives import ADJECTIVES
from search.engine.entry.entity_guard import unsupported_entities


def _target(*texts: str) -> Target:
    return Target.model_validate(
        {
            "kind": "resolution",
            "parts": [{"measure": "aid"}],
            "entities": [{"text": text} for text in texts],
        }
    )


@pytest.mark.parametrize(
    ("text", "query", "supported"),
    [
        (
            "Canada",
            "gross natioanl income per captia in bangladseh 2020",  # codespell:ignore
            False,
        ),
        ("United States", "tell us the GDP of Ghana", False),
        ("Burkina Faso", "which climate finance datasets does DFO hold (CRDF, BTR)?", False),
        ("Niger", "Nigerian health spending", False),
        ("Kenya", "ayuda de Alemania a Kenia", True),
        ("Germany", "aide publique de l'Allemagne", True),
        ("Senegal", "aide publique au développement au senegal en 2021", True),
        ("Senegal", "aide publique au développement au Sénégal en 2021", True),
        ("Kenya", "ODA to KEN 2020 gross disb", True),
        ("Democratic Republic of the Congo", "ODA to the DRC", True),
        ("World Bank", "¿Cuánto prestó el Banco Mundial a Kenia en 2020?", True),
        ("Sub-Saharan Africa", "aid to sub-Saharan Africa", True),
        ("United States", "U.S. ODA to Ghana 2020", True),
        ("South Africa", "GDP of South Africa and Namibia", True),
        ("Cameroon", "health aid to Cameroon, West Africa", True),
        ("Germany", "German aid to Kenya", True),
        ("Germany", "how much do Germans give", True),
        ("Netherlands", "Dutch development finance", True),
        ("United Kingdom", "British aid", True),
        ("South Korea", "Korean ODA", True),
        ("North Korea", "South Korean aid", False),
        ("Democratic Republic of the Congo", "Congolese health aid", True),
        ("Dominica", "aid to the Dominican Republic", False),
        ("United Kingdom", "aid to the British Virgin Islands", False),
        ("Guinea", "Equatorial Guinean aid", False),
        ("Guinea", "aid to Papua New Guinea", False),
        ("Niger", "Nigerien health spending", True),
        ("Nigeria", "Nigerien health spending", False),
        ("Canada", "Canadianesque aid", False),
        ("South Africa", "GDP of Korea, South Africa and Brazil", True),
        ("South Africa", "GDP of Korea / South Africa", True),
        ("China", "GDP of Hong Kong, China and Japan", True),
        ("Ireland", "Northern Irish aid", False),
        ("Laos", "Lao health aid", True),
        ("Bangladesh", "gross national income per capita in bangladseh 2020", True),
        ("Afghanistan", "aid to Afghnistan", True),
        ("Australia", "aid from Austria", False),
        ("Mauritius", "gdp Mauritana", False),
        ("Benin", "GDP of the Republic of Kennya", False),
        ("Dominica", "aid to the Dominicn Republic", False),
        ("South Africa", "aid to Southern Africa", False),
        ("Malaysia", "malaria spending in Kenya", False),
        ("Macau", "spending on women in Kenya", False),
        ("United States", "how much do African countries spend on health", False),
        ("United Kingdom", "uk aid to africa", True),
        ("Canada", "who can get aid", False),
    ],
    ids=[
        "misspelt-place-read-as-another",
        "lowercase-word-that-is-a-short-name",
        "acronym-read-as-a-place",
        "name-inside-a-longer-word",
        "spanish",
        "french",
        "accents-dropped",
        "accents",
        "iso3",
        "short-name-in-capitals",
        "organisation",
        "region",
        "dotted-initials",
        "countries-a-region-name-lists",
        "country-beside-a-region",
        "adjective",
        "people-form",
        "dutch-is-the-netherlands",
        "british-is-the-uk",
        "korean-is-south-korea",
        "south-korean-is-not-north-korea",
        "congolese-is-the-drc",
        "dominica-inside-dominican-republic",
        "british-inside-british-virgin-islands",
        "guinean-inside-equatorial-guinean",
        "guinea-inside-papua-new-guinea",
        "nigerien-is-niger",
        "nigerien-is-not-nigeria",
        "adjective-inside-a-longer-word",
        "name-across-a-comma",
        "name-across-a-slash",
        "two-places-stored-as-one-name",
        "irish-inside-northern-irish",
        "three-letter-adjective",
        "misspelt-place-read-right",
        "typo-as-close-to-two-spellings-of-one-country",
        "another-country-spelt-right-is-no-misspelling",
        "misspelling-of-a-closer-country",
        "misspelt-after-a-shared-prefix",
        "misspelt-word-of-a-longer-name",
        "region-beside-a-country-name",
        "topic-word-one-letter-from-a-name",
        "short-word-one-letter-from-a-name",
        "region-adjective-near-a-country-adjective",
        "lowercase-initials",
        "lowercase-word-that-is-a-code",
    ],
)
def test_a_country_passes_only_when_the_query_names_it(text, query, supported):
    assert (unsupported_entities(_target(text), query) == []) is supported


def test_unsupported_entities_points_into_every_list():
    target = Target.model_validate(
        {
            "kind": "resolution",
            "parts": [
                {"measure": "GNI", "entities": [{"text": "Chad"}, {"text": "Canada"}]},
                {"measure": "debt", "entities": [{"text": "Ghana", "excluded": True}]},
            ],
        }
    )
    assert unsupported_entities(target, "GNI and debt of Chad") == [
        "parts/0/entities/1",
        "parts/1/entities/0",
    ]


def test_each_adjective_form_names_one_country():
    owners: dict[str, set[str]] = {}
    for iso3, forms in ADJECTIVES.items():
        for form in forms:
            owners.setdefault(form.casefold(), set()).add(iso3)
    assert {form: iso3s for form, iso3s in owners.items() if len(iso3s) > 1} == {}
