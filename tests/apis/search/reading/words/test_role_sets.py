"""The role word a question asks for the places on the giving side by (`role_sets`)."""

from __future__ import annotations

import pytest

from dfo_apis.search.reading.words.role_sets import (
    asks_for_all,
    giver_wordings,
    giving_role,
    names_every_place,
)


@pytest.mark.parametrize(
    ("query", "role"),
    [
        ("GDP of each donor", "donor"),
        ("every donor's total population", "donor"),
        ("each creditor nation's GDP", "creditor"),
        ("GDP of all donor economies in 2020", "donor"),
        ("donors\u2019 GDP", "donor"),
        ("GDP in 2020 of the donor countries", "donor"),
        ("GDP by donor please", "donor"),
        ("health spending from all donors", "donor"),
        ("GDP of all the donors", "donor"),
        ("government debt by creditor", "creditor"),
        ("population by year and donor", "donor"),
        ("GDP per donor country", "donor"),
        ("PIB de los países donantes", "donor"),
        ("PIB por cada acreedor en 2020", "creditor"),
        ("PIB par pays donateur et par année", "donor"),
        ("BIP nach Geberland", "donor"),
    ],
)
def test_a_closed_form_names_the_role_the_question_uses(query, role):
    assert giving_role(query) == role


@pytest.mark.parametrize(
    "query",
    [
        "GDP by country of origin",
        # The receiving side, and the other words for a giver.
        "remittances by recipient",
        "health expenditure by provider",
        "exports by exporter",
        "loans of each lender",
        # A rate over people.
        "blood donations per donor",
        "coût par donateur",
        # A ranking has its own note.
        "top 10 donors by GDP",
        # A word that narrows the set, leaves it out, or makes a compound of it.
        "bilateral donors' GDP",
        "GDP excluding donors' GDP",
        "GDP by donor type",
        "GDP by non-donor",
        "GDP of each creditor of Ghana",
        "GDP of the donor country",
        "GDP funded by donors",
        "Donors Forum GDP",
        "do all donors report GDP",
    ],
)
def test_a_role_word_outside_the_closed_forms_names_none(query):
    assert giving_role(query) is None


@pytest.mark.parametrize(
    ("phrase", "for_all"),
    [
        ("from all donors", True),
        ("total from all donor countries", True),
        ("owed to all creditors", True),
        ("of all donors", True),
        ("from all the donors", True),
        ("of every donor", False),
        ("by donor", False),
        ("from all recipients", False),
        ("all donor types", False),
    ],
)
def test_a_phrase_for_all_givers_is_met_by_their_total(phrase, for_all):
    assert asks_for_all(phrase) is for_all


@pytest.mark.parametrize(
    ("query", "ways"),
    [
        ("health spending from all donors", {"whole"}),
        ("health spending from all the donors", {"whole"}),
        ("government debt owed to all creditors in 2020", {"whole"}),
        ("GDP by all donor countries", {"whole"}),
        ("GDP of all donors", {"each"}),
        ("GDP of all the donors", {"each"}),
        ("all donors' GDP", {"each"}),
        ("GDP from all donors' reports", {"each"}),
        ("GDP, all donors", {"each"}),
        ("aid from every donor", {"each"}),
        ("aid from all donors, by donor", {"each", "whole"}),
        ("aid from all recipients", set()),
    ],
)
def test_givers_after_the_word_for_their_side_are_asked_for_as_one(query, ways):
    assert giver_wordings(query) == ways


@pytest.mark.parametrize(
    ("query", "named"),
    [
        ("fertility rate of all countries by donor", True),
        ("debt of all the economies by creditor", True),
        ("government debt by country and creditor", True),
        ("PIB de todos los países por donante", True),
        ("government debt of countries by creditor", True),
        ("government debt across countries by creditor", True),
        ("which countries have the highest debt by creditor", True),
        ("GDP worldwide by donor", True),
        ("GDP of every recipient country by donor", True),
        ("World Bank lending by donor", False),
        ("GDP of donors' countries", False),
        ("GDP by donor country", False),
        ("GDP of every donor country", False),
        ("PIB de todos los países donantes", False),
        ("GDP of the country's donors", False),
    ],
)
def test_every_place_is_named_apart_from_the_givers(query, named):
    assert names_every_place(query) is named
