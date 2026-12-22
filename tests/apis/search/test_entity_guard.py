"""Pins the parser entity guard (`entry.entity_guard`): a country or region the query does not
name is caught, its names in any language and its code pass, and anything else passes. Before
the parser, a country's or region's name in another language becomes its English one."""

from __future__ import annotations

import pytest

from dfo_apis.search.runtime.clients.parser_contract import Target
from search.engine.entry.country_adjectives import ADJECTIVES
from search.engine.entry.entity_guard import (
    drops_every_place,
    unsupported_entities,
    with_english_names,
)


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
        ("Western Europe", "uksefu wa ajira Angola", False),
        ("Africa", "Landwirtschaftshilfe Ostafrika", False),
        ("Africa", "deni la nchi za Afrika Magharibi", False),
        ("West Africa", "deni la nchi za Afrika Magharibi", True),
        ("Southeast Asia", "desempleo en el sudeste asiático", True),
        ("East Africa", "East African debt", True),
        ("Southern Africa", "deni la Afrika Kusini", False),
        ("Africa", "Schulden afrikanischer Länder", True),
        ("Latin America", "deuda de los países latinoamericanos", True),
        ("North Africa", "deuda del norte de África", True),
        ("Sub-Saharan Africa", "poverty in sub-Saharan countries", True),
        ("Central Africa", "Auslandsverschuldung Zentralafrika", True),
        ("Central African Republic", "debt of Central Africa", True),
        ("United States", "aid to Latin America", False),
        ("ASEAN", "GDP of Ghana", True),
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
        "region-the-query-lacks",
        "continent-inside-a-compound",
        "continent-inside-a-region",
        "region-in-swahili",
        "region-in-spanish",
        "region-adjective",
        "region-inside-a-country",
        "region-adjective-in-german",
        "region-adjective-in-spanish",
        "region-by-direction",
        "region-short-form",
        "region-shared-with-a-country",
        "country-shared-with-a-region",
        "country-alias-inside-a-region",
        "group",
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


@pytest.mark.parametrize(
    ("query", "read_as"),
    [
        ("dette du Tchad et de l'Éthiopie, 2020", "dette du Chad et de l'Ethiopia, 2020"),
        ("pib de Papúa Nueva Guinea (2021)", "pib de Papua New Guinea (2021)"),
        ("DRC's external debt since 2000", "DR Congo's external debt since 2000"),
        ("aide à la RDC", "aide à la DR Congo"),
        ("U.S. aid to KEN and the German aid to Kenya", None),
        ("GDP of Congo", None),
        ("emprego no Chifre da África", None),
        ("dívida da Nigeria em dólares americanos", None),
        ("size of the Marshall Plan", None),
        ("gdp of Bangladseh", None),
        ("Norway salmon exports", None),
        ("dette du Mali en dollars canadiens", None),
        ("PIB de la Guayana Francesa", None),
        ("Congo, DRC", None),
        ("pêche dans l'océan Indien", None),  # codespell:ignore
        ("desempleo en las Islas Vírgenes de los Estados Unidos", None),
        ("deni la nchi za Afrika Magharibi", "deni la nchi za West Africa"),
        ("dette de l'Afrique de l'Est", "dette de l'East Africa"),
        ("aid to European and West African countries", None),
        ("deni la Afrika Kusini", None),
        ("deni la Jamhuri ya Afrika ya Kati", None),
        ("deni la Afrika ya Kusini", None),
        ("Schulden in der Zentralafrikanischen Republik", None),
        ("msaada wa Umoja wa Ulaya kwa Kenya", None),
        ("deni la nchi za Jumuiya ya Afrika Mashariki", None),
    ],
    ids=[
        "two-names-and-punctuation",
        "longest-name",
        "drc-possessive",
        "drc-in-french",
        "english-names-codes-and-adjectives",
        "name-two-countries-share",
        "word-one-letter-from-a-name",
        "currency",
        "name-inside-another-name",
        "misspelt",
        "word-near-a-foreign-name",
        "currency-near-an-adjective",
        "territory-near-another-country",
        "drc-beside-congo",
        "ocean",
        "country-inside-a-territory",
        "region",
        "region-after-an-article",
        "english-region-names",
        "region-inside-a-country",
        "region-inside-a-republic",
        "region-inside-a-longer-country",
        "region-adjective-inside-a-country",
        "region-inside-a-union",
        "region-inside-a-community",
    ],
)
def test_the_parser_reads_country_names_in_english(query, read_as):
    assert with_english_names(query) == (read_as or query)


@pytest.mark.parametrize(
    ("places", "query", "dropped"),
    [
        ((), "DRC's external debt since 2000", True),
        ((), "liberia maternal mortality", True),
        (("Kenya",), "aid to Kenya and Liberia", False),
        ((), "find NY.GSR.NFCY.KN", False),
        ((), "GDP in Kenyan shillings", False),
        ((), "global GDP", False),
        ((), "debt of West Africa", True),
        ((), "African Development Bank loans", False),
        (("destination",), "debt of Kenya by recipient", True),
        (("origin",), "Kenyan debt by creditor", True),
    ],
    ids=[
        "abbreviation",
        "name",
        "another-place-read",
        "indicator-code",
        "currency",
        "no-country",
        "region",
        "region-adjective",
        "axis-word-in-its-place",
        "axis-word-in-an-adjectives-place",
    ],
)
def test_a_reading_without_a_place_drops_the_place_the_query_names(places, query, dropped):
    assert drops_every_place(_target(*places), query) is dropped


def test_each_adjective_form_names_one_country():
    owners: dict[str, set[str]] = {}
    for iso3, forms in ADJECTIVES.items():
        for form in forms:
            owners.setdefault(form.casefold(), set()).add(iso3)
    assert {form: iso3s for form, iso3s in owners.items() if len(iso3s) > 1} == {}
