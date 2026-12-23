"""The role word a question asks for the places on the giving side by (`role_sets`)."""

from __future__ import annotations

import pytest

from dfo_apis.search.reading.words.role_sets import (
    asks_for_all,
    asks_for_each,
    asks_for_givers,
    giver_word,
    listed_receiver,
    lists_givers,
    measure_places,
    names_every_place,
    names_givers,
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
    assert asks_for_givers(query)
    assert giver_word(query) == role


@pytest.mark.parametrize(
    ("query", "role"),
    [
        ("GDP of the donors", "donor"),
        ("top 10 donors by GDP", "donor"),
        ("which creditor has the highest GDP", "creditor"),
        ("GDP by donor type", "donor"),
        ("bilateral donors' GDP", "donor"),
        ("health expenditure for a provider", "provider"),
        ("coût par donateur", "donor"),
        ("GDP by country of origin", None),
        ("remittances by recipient", None),
        ("exports by exporter", None),
    ],
)
def test_a_word_for_givers_is_read_outside_the_closed_forms(query, role):
    """The word is enough for the note, and none of these refuses or leaves the measure."""
    assert giver_word(query) == role
    assert not asks_for_givers(query)
    assert not asks_for_each(query)


@pytest.mark.parametrize(
    ("query", "measure", "role"),
    [
        ("debt by creditor and GDP by donor", "GDP", "donor"),
        ("debt by creditor and GDP by donor", "debt", "creditor"),
        ("debt by creditor and donors' GDP", "GDP", "donor"),
        ("debt by creditor and GDP by donor", "size of the economy", "creditor"),
    ],
)
def test_a_measure_is_asked_for_by_the_giver_word_beside_it(query, measure, role):
    (place,) = measure_places(query, [measure])
    assert giver_word(query, after=place) == role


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
    ("query", "phrase", "each"),
    [
        ("health spending from all the donors", None, False),
        ("government debt owed to all creditors in 2020", None, False),
        ("GDP by all donor countries", None, False),
        ("GDP of all the donors", None, True),
        ("GDP from all donors' reports", None, True),
        ("GDP, all donors", None, True),
        ("aid from every donor", None, True),
        ("aid from all donors, by donor", None, False),
        ("aid from every recipient", None, False),
        ("loans of each lender", None, False),
        # The phrase leaves out the word before it, which the question holds.
        ("GDP and aid from all donors", "all donors", False),
        ("GDP of all donors and aid from all donors", "all donors", False),
        ("GDP of all donors and aid from all donors", "of all donors", True),
        ("GDP by donor", "all donors", True),
    ],
)
def test_only_a_figure_of_each_giver_is_asked_for_alone(query, phrase, each):
    assert asks_for_each(query, phrase=phrase) is each


@pytest.mark.parametrize(
    ("query", "lists"),
    [
        ("aid by donors", True),
        ("aid by year and provider", True),
        ("aid across donors", True),
        ("aid by donor annually", True),
        ("aid by donor type", True),
        ("aid provided by donors", True),
        ("aid from all donors", False),
        ("number of donors", False),
        ("aid across the donors", True),
        ("aid given by the donor", False),
        # One amount: the plural names who gave it only after a verb of giving.
        ("total aid to Kenya by donors", True),
        ("total aid in 2022 by year and donors", True),
        ("total assistance to Kenya by donors", True),
        ("total assistance given by donors", False),
        ("total aid given annually by donors", False),
        ("total aid given by the donors", False),
        ("total aid given by donor type", True),
        ("aid given by donors as a share of total GNI", True),
        ("assistance given by donors as a share of total GNI", True),
        ("how much aid was given by donors in 2022", False),
        ("total aid given by donors to Kenya", False),
        ("total aid across donors", False),
        ("total aid by donors", True),
        ("total aid given by each donor", True),
        ("how much aid is given by donor", True),
        ("total aid not by donor", False),
        ("aid not by year and donor", False),
        ("aid, not per donor country", False),
        ("aid by year, not total, and by donor", True),
    ],
)
def test_a_lone_measure_is_asked_for_giver_by_giver(query, lists):
    (place,) = measure_places(query, ["aid"]) if "aid" in query.split() else (None,)
    assert lists_givers(query, place=place, lone=True) is lists


@pytest.mark.parametrize(
    ("query", "measures", "lists"),
    [
        ("population and total aid by donor", ["population", "aid"], [False, True]),
        ("aid per donor and GDP", ["aid per donor", "GDP"], [True, False]),
        ("aid from every donor and GDP", ["aid", "GDP"], [True, False]),
        ("aid from each of the donors and GDP", ["aid", "GDP"], [False, False]),
        # Each part has its own words, the longest measure first.
        ("food aid by donor and total aid", ["food aid", "aid"], [True, False]),
        ("food aid by donor and total aid", ["aid", "food aid"], [False, True]),
        ("aid by donor and aid by recipient", ["aid", "aid"], [True, False]),
        ("aid by donor", ["aid", "assistance"], [True, False]),
        # "Total" is said of the part it stands before.
        ("total GDP and aid given by donors", ["GDP", "aid given"], [False, True]),
    ],
)
def test_each_of_several_measures_is_read_by_the_words_beside_it(query, measures, lists):
    places = measure_places(query, measures)
    assert [lists_givers(query, place=place, lone=False) for place in places] == lists


@pytest.mark.parametrize(
    ("phrase", "names"),
    [("donor", True), ("the donor countries", True), ("donor chart", False), ("DAC donors", False)],
)
def test_a_phrase_that_is_a_word_for_givers_names_them(phrase, names):
    assert names_givers(phrase) is names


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
        ("GDP by donor worldwide", True),
        ("debt of every economy by creditor", True),
        ("size of the economy by donor", False),
        ("government debt by debtor and creditor", True),
        ("debt of all the borrowers by creditor", True),
        ("debt by creditor and debtor", True),
        ("aid to the recipient by donor", False),
        ("GDP in place by donor", False),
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


@pytest.mark.parametrize(
    ("query", "asked"),
    [
        ("aid by recipient", "recipient"),
        ("aid per recipient country", "recipient"),
        ("aid by donor and recipient", "recipient"),
        ("aid by recipient countries", "recipient"),
        ("aid in 2022 by recipient countries", "recipient"),
        ("aid by country and borrower", "recipient"),
        ("aid to every country", "country"),
        ("aid by country", "country"),
        ("aid received by country", "country"),
        # These ask for a total, or say who received it.
        ("aid to all recipients", None),
        ("aid to all countries", None),
        ("aid received by recipient countries", None),
        ("aid received by countries", None),
        ("aid provided annually by countries", None),
        ("aid across recipients", None),
        # The noun for places is the givers'.
        ("aid by donor country", None),
        ("aid by country of origin", None),
        ("total aid not by recipient", None),
        ("aid not per recipient country", None),
        ("aid not by donor but by recipient", "recipient"),
    ],
)
def test_a_lone_measure_is_asked_for_receiver_by_receiver(query, asked):
    (place,) = measure_places(query, ["aid"])
    assert listed_receiver(query, place=place, lone=True) == asked


def test_only_the_measure_beside_the_words_is_asked_for_receiver_by_receiver():
    query = "aid by donor and food aid by recipient"
    places = measure_places(query, ["aid", "food aid"])
    asked = [listed_receiver(query, place=place, lone=False) for place in places]
    assert asked == [None, "recipient"]
