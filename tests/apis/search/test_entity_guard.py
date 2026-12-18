"""Pins the parser entity guard (`entry.entity_guard`): a country the query does not name is
caught, its names in any language and its code pass, and anything but a country passes."""

from __future__ import annotations

import pytest

from dfo_apis.search.runtime.clients.parser_contract import Target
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
        ("Germany", "German aid to Kenya", True),
        ("Germany", "how much do Germans give", True),
        ("Netherlands", "Dutch development finance", True),
        ("United Kingdom", "British aid", True),
        ("South Korea", "Korean ODA", True),
        ("North Korea", "Korean ODA", True),
        ("Democratic Republic of the Congo", "Congolese health aid", True),
        ("Niger", "Nigerien health spending", True),
        ("Nigeria", "Nigerien health spending", False),
        ("Canada", "Canadianesque aid", False),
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
        "adjective",
        "people-form",
        "dutch-is-the-netherlands",
        "british-is-the-uk",
        "korean-is-south-korea",
        "korean-is-north-korea",
        "congolese-is-either-congo",
        "nigerien-is-niger",
        "nigerien-is-not-nigeria",
        "adjective-inside-a-longer-word",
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
