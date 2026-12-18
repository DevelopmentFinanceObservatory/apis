"""Pins the parser entity guard (`entry.entity_guard`): the normalisations the parser
contract asks for pass, a swapped country is caught, and anything but a country passes
unchecked."""

from __future__ import annotations

import asyncio
import time

import pytest

from dfo_apis.search.runtime.clients.parser_contract import Target
from search.engine.entry import entity_guard
from search.engine.entry.entity_guard import GuardTimeout, unsupported_entities


@pytest.fixture(autouse=True)
def _roomy_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    # The first check opens the resolver; on a loaded machine that alone can pass 150 ms.
    monkeypatch.setattr(entity_guard, "GUARD_BUDGET_S", 10.0)


def _unsupported(target: Target, query: str) -> list[str]:
    return asyncio.run(unsupported_entities(target, query, deadline=time.monotonic() + 10))


def _supported(text: str, query: str) -> bool:
    target = Target.model_validate(
        {"kind": "resolution", "parts": [{"measure": "aid"}], "entities": [{"text": text}]}
    )
    return _unsupported(target, query) == []


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Kenya", "ODA to KENYA in 2020"),
        ("Bangladesh", "GNI per capita in bangladseh 2020"),
        ("Kenya", "ODA to KEN 2020 gross disb"),
        ("Kenya", "ken gdp"),
        ("Germany", "share of ODA going to Kenya out of all German aid 2015 to 2020"),
        ("China", "Chinese lending to African governments"),
        ("Kenya", "Kenyan debt service"),
        ("Canada", "how fast has Canadian aid to Haiti grown"),
        ("Germany", "aide publique de l'Allemagne"),
        ("Germany", "ayuda de Alemania a Kenia"),
        ("Senegal", "aide publique au développement au Sénégal en 2021"),
        ("Vietnam", "Adaptation Fund adaptation finance to Viet Nam in 2022"),
        ("United Kingdom", "aid from the UK to Kenya"),
        ("Democratic Republic of the Congo", "ODA to the DRC"),
        ("World", "global tuberculosis incidence rate"),
        ("Sub-Saharan Africa", "aid to sub-Saharan Africa"),
        ("South of Sahara", "aid to sub-Saharan Africa"),
        ("World Bank", "¿Cuánto prestó el Banco Mundial a Kenia en 2020?"),
        ("African Development Bank", "AfDB loans to Kenya"),
        ("IDA", "¿Qué debería priorizar la próxima reposición de la AIF?"),
    ],
    ids=[
        "case",
        "typo",
        "iso3",
        "iso3-lowercase-keyword-query",
        "demonym-whole-name",
        "demonym-resolvekit-misplaces",
        "demonym-plus-n",
        "demonym-stored",
        "french",
        "spanish",
        "accents",
        "spaced-name",
        "abbreviation-expanded",
        "abbreviation-long-name",
        "scope-word-unchecked",
        "region-unchecked",
        "dac-region-unchecked",
        "organisation-a-region-resolves",
        "organisation-acronym",
        "organisation-in-another-language",
    ],
)
def test_a_normalised_entity_the_query_names_is_supported(text, query):
    assert _supported(text, query)


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Canada", "gross natioanl income per captia in bangladseh 2020"),  # codespell:ignore
        ("Burkina Faso", "which climate finance datasets does DFO hold (CRDF, BTR)?"),
        ("Canada", "how can Bangladesh raise its GNI"),
        ("India", "aid in Kenya"),
        ("Laos", "ODA loans by Japan"),
        ("Iran", "health spending per person in Ghana"),
        ("Niger", "Nigerian health spending"),
        ("Australia", "Austrian aid to Kenya"),
        ("Dominica", "GDP of the Dominican Republic"),
        ("Republic of the Congo", "ODA to the DRC in 2021"),
        ("Suriname", "données sur le Sénégal"),
        ("Estonia", "aide à l'Afrique de l'Est"),
        ("Comoros", "ajuda com o Quênia"),
        ("Democratic Republic of the Congo", "cod exports from Norway"),
        ("Kenya", "ODA to ken in 2020"),
    ],
    ids=[
        "misspelt-place-read-as-another",
        "acronym-read-as-a-place",
        "word-that-is-a-code",
        "word-that-is-an-iso2-alias",
        "fuzzy-word",
        "fuzzy-word-high-confidence",
        "demonym-of-a-longer-name",
        "demonym-sharing-a-prefix",
        "demonym-inside-another-country-name",
        "country-sharing-a-name",
        "french-word-that-is-a-code",
        "french-word-that-is-a-code-capitalised",
        "portuguese-word-that-is-a-code",
        "english-word-that-is-a-code",
        "lowercase-code-in-a-sentence",
    ],
)
def test_a_country_the_query_does_not_name_is_unsupported(text, query):
    assert not _supported(text, query)


def test_unsupported_entities_points_at_every_list_excluded_entries_included():
    target = Target.model_validate(
        {
            "kind": "resolution",
            "parts": [
                {
                    "measure": "GNI per capita",
                    "entities": [{"text": "Bangladesh"}, {"text": "Canada", "excluded": True}],
                },
                {
                    "measure": "population",
                    "entities": [{"text": "Chad"}, {"text": "Canada"}, {"text": "Ghana"}],
                },
            ],
        }
    )
    query = "GNI per capita in bangladseh, and the population of Chad"
    assert _unsupported(target, query) == [
        "parts/0/entities/1",
        "parts/1/entities/1",
        "parts/1/entities/2",
    ]


def test_a_reading_the_query_writes_out_needs_no_resolver(monkeypatch):
    """Entity texts that appear in the query pass before any resolver call, so even a spent
    budget does not stop them."""
    monkeypatch.setattr(entity_guard, "GUARD_BUDGET_S", 0.0)
    target = Target.model_validate(
        {"kind": "resolution", "parts": [{"measure": "GDP"}], "entities": [{"text": "Kenya"}]}
    )
    assert _unsupported(target, "GDP of kenya") == []


def test_a_check_past_its_budget_raises():
    target = Target.model_validate(
        {"kind": "resolution", "parts": [{"measure": "GDP"}], "entities": [{"text": "Canada"}]}
    )
    with pytest.raises(GuardTimeout):
        asyncio.run(unsupported_entities(target, "GDP of bangladseh", deadline=time.monotonic()))
