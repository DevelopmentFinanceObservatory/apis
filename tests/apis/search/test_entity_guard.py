"""Pins the parser entity guard (`entry.entity_guard`): the normalisations the parser
contract asks for pass, and a place the query does not name is caught."""

from __future__ import annotations

import pytest

from dfo_apis.search.runtime.clients.parser_contract import Target
from search.engine.entry.entity_guard import supported, unsupported_entities


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Kenya", "ODA to KENYA in 2020"),
        ("Bangladesh", "GNI per capita in bangladseh 2020"),
        ("Kenya", "ODA to ken 2020"),
        ("Kenya", "ODA to KEN 2020 gross disb"),
        ("Germany", "share of ODA going to Kenya out of all German aid 2015 to 2020"),
        ("Canada", "how fast has Canadian aid to Haiti grown"),
        ("China", "Chinese lending to African governments"),
        ("Germany", "aide publique de l'Allemagne"),
        ("Germany", "ayuda de Alemania a Kenia"),
        ("Kenya", "AOD a Kenia en 2022"),
        ("Senegal", "aide publique au développement au Sénégal en 2021"),
        ("Vietnam", "Adaptation Fund adaptation finance to Viet Nam in 2022"),
        ("World", "global tuberculosis incidence rate"),
        ("World", "worldwide child mortality"),
        ("Sub-Saharan Africa", "aid to sub-Saharan Africa"),
        ("United Kingdom", "aid from the UK to Kenya"),
        ("Democratic Republic of the Congo", "ODA to the DRC"),
        ("IDA", "¿Qué debería priorizar la próxima reposición de la AIF?"),
    ],
    ids=[
        "case",
        "typo",
        "iso3-lowercase",
        "iso3",
        "demonym-by-stem",
        "demonym-stored",
        "demonym-resolvekit-misplaces",
        "french",
        "spanish",
        "spanish-accentless",
        "accents",
        "spaced-name",
        "scope-global",
        "scope-worldwide",
        "region",
        "abbreviation",
        "abbreviation-expanded",
        "organisation-unchecked",
    ],
)
def test_a_normalised_place_the_query_names_is_supported(text, query):
    assert supported(text, query)


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Canada", "gross natioanl income per captia in bangladseh 2020"),  # codespell:ignore
        ("Burkina Faso", "which climate finance datasets does DFO hold (CRDF, BTR)?"),
        ("Canada", "how can Bangladesh raise its GNI"),
        ("India", "aid in Kenya"),
        ("Laos", "ODA loans by Japan"),
        ("Iran", "health spending per person in Ghana"),
    ],
    ids=[
        "misspelt-place-read-as-another",
        "acronym-read-as-a-place",
        "word-that-is-a-code",
        "word-that-is-an-iso2-alias",
        "fuzzy-word",
        "fuzzy-word-high-confidence",
    ],
)
def test_a_place_the_query_does_not_name_is_unsupported(text, query):
    assert not supported(text, query)


def test_unsupported_entities_points_at_every_list_excluded_entries_included():
    target = Target.model_validate(
        {
            "kind": "resolution",
            "entities": [{"text": "Bangladesh"}, {"text": "Canada", "excluded": True}],
            "parts": [
                {"measure": "GNI per capita"},
                {"measure": "population", "entities": [{"text": "Chad"}, {"text": "Ghana"}]},
            ],
        }
    )
    query = "GNI per capita in bangladseh except chad, and the population of Chad"
    assert unsupported_entities(target, query) == ["entities/1", "parts/1/entities/1"]
