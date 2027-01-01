"""The sentences a reader gets where a figure may count the same amounts twice."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_analysis_engine.kernel.memberships import CountedTwice, SeriesRelation
from dfo_apis.contract import document, warning_codes
from dfo_apis.datasets.shared_amounts import (
    AMOUNTS_OVERLAP,
    REFUSED_REASONS,
    STORED_FAULTS,
    SharedAmountsCause,
    SharedAmountsRefusal,
    added_over_years_message,
    amount_added_twice,
    amount_of,
    own_figure_message,
    passed_on_message,
    places_overlap_message,
    series_counted_twice,
    series_overlap_message,
    series_unchecked_message,
    share_part_outside,
    share_unchecked_message,
    share_unsettled_message,
    stock_added_over_years,
    years_unchecked_message,
)
from dfo_apis.v2.codes import error_body, stored_problem

EQUAL, INCLUDES, OVERLAPS, NOT_KNOWN = (
    SeriesRelation.EQUAL,
    SeriesRelation.INCLUDES,
    SeriesRelation.OVERLAPS,
    SeriesRelation.NOT_KNOWN,
)
AID = ("Total aid", "Grants")
FORMS = ("Net aid", "Gross aid")
SAME = ("Grants", "Grants")

REFUSALS: list[tuple[SharedAmountsRefusal, str, str, tuple[str, ...]]] = [
    (
        series_counted_twice(AID, INCLUDES),
        "series_counted_twice",
        "Total aid includes Grants, so adding the two counts the same amounts twice. Use Total aid "
        'alone, or send operation "difference" to compare them.',
        AID,
    ),
    (
        series_counted_twice(FORMS, OVERLAPS),
        "series_counted_twice",
        "Net aid and Gross aid count some of the same amounts, so adding the two counts the same "
        'amounts twice. Use one of the two, or send operation "difference" to compare them.',
        FORMS,
    ),
    (
        series_counted_twice(("Aid", "ODA"), EQUAL),
        "series_counted_twice",
        "Aid and ODA are the same amounts, so adding the two counts the same amounts twice. Use "
        "one of the two.",
        ("Aid", "ODA"),
    ),
    (
        series_counted_twice(AID, INCLUDES, in_one_input=True),
        "series_counted_twice",
        "Total aid includes Grants, so adding the two counts the same amounts twice. Pick one of "
        "the two in the input that has both.",
        AID,
    ),
    (
        series_counted_twice(SAME, INCLUDES),
        "series_counted_twice",
        "Two series named Grants overlap, as one has the other, so adding the two counts the same "
        'amounts twice. Use one of the two, or send operation "difference" to compare them.',
        SAME,
    ),
    (
        stock_added_over_years("Debt stock"),
        "stock_added_over_years",
        "Debt stock is an amount at one date, such as a debt owed at the end of a year, so "
        "adding years counts the same money more than once. Use "
        'the latest year, or send operation "mean".',
        ("Debt stock",),
    ),
    (
        stock_added_over_years("Total debt", part="Long-term debt"),
        "stock_added_over_years",
        "Total debt is an amount at one date, such as a debt owed at the end of a year, and "
        "includes Long-term debt, so adding years counts "
        'the same money more than once. Use the latest year, or send operation "mean".',
        ("Total debt", "Long-term debt"),
    ),
    (
        share_part_outside("Medical research", "Health", coded_under_whole=True),
        "share_part_outside",
        "Health has only the amounts coded to it directly, which leave out those of Medical "
        "research, so it cannot be the total of this share. Divide by the sum of the two and of "
        "the other codes under it. To divide one by the other as a ratio, send operation "
        '"quotient".',
        ("Medical research", "Health"),
    ),
    (
        share_part_outside("Grants", "Loans"),
        "share_part_outside",
        "Grants is not part of Loans, so it cannot be a share of that total. To divide one by the "
        'other as a ratio, send operation "quotient".',
        ("Grants", "Loans"),
    ),
    (
        share_part_outside("Aid from the DAC", "Aid", larger_total=True),
        "share_part_outside",
        "Aid from the DAC is larger than Aid, which leaves that group total out, so it cannot be a "
        'share of it. To divide one by the other as a ratio, send operation "quotient".',
        ("Aid from the DAC", "Aid"),
    ),
    (
        share_part_outside("Total aid", "Aid to health", whole_inside_part=True),
        "share_part_outside",
        "Total aid includes Aid to health, so the total of this share is inside its part. Swap the "
        'two to get the share. To divide one by the other as a ratio, send operation "quotient".',
        ("Total aid", "Aid to health"),
    ),
    (
        amount_added_twice("total debt", ["2019", "2021"], name="Kenya", role="observationAbout"),
        "series_counted_twice",
        "Total debt in Kenya for 2019 and 2021 is in two of the sums added here, so adding them "
        "counts it twice. Leave it out of one of the two, so that it is read once.",
        ("total debt in Kenya",),
    ),
    (
        amount_added_twice(
            "ODA", ["2018", "2019", "2021"], name="Germany", role="financingProvider"
        ),
        "series_counted_twice",
        "ODA from Germany for 2018, 2019, and 2021 is in two of the sums added here, so adding "
        "them counts it twice. Leave it out of one of the two, so that it is read once.",
        ("ODA from Germany",),
    ),
    (
        amount_added_twice("ODA", ["2018", "2019"], in_every_period=True),
        "series_counted_twice",
        "ODA is in two of the sums added here in every year that has it, so adding them counts it twice. "
        "Leave it out of one of the two, so that it is read once.",
        ("ODA",),
    ),
    (
        amount_added_twice("ODA", ["2018-01", "2018-02"], in_every_period=True),
        "series_counted_twice",
        "ODA is in two of the sums added here in every period that has it, so adding them counts it twice. "
        "Leave it out of one of the two, so that it is read once.",
        ("ODA",),
    ),
    (
        amount_added_twice("ODA", ["2018"], in_every_period=True),
        "series_counted_twice",
        "ODA for 2018 is in two of the sums added here, so adding them counts it twice. Leave it "
        "out of one of the two, so that it is read once.",
        ("ODA",),
    ),
    (
        amount_added_twice("ODA", ["2018", "2019", "2020", "2021"]),
        "series_counted_twice",
        "ODA for 4 periods from 2018 to 2021 is in two of the sums added here, so adding them "
        "counts it twice. Leave it out of one of the two, so that it is read once.",
        ("ODA",),
    ),
    (
        series_counted_twice(("", ""), INCLUDES),
        "series_counted_twice",
        "Two series overlap, as one has the other, so adding the two counts the same amounts "
        'twice. Use one of the two, or send operation "difference" to compare them.',
        (),
    ),
    (
        stock_added_over_years(""),
        "stock_added_over_years",
        "A series is an amount at one date, such as a debt owed at the end of a year, so adding "
        'years counts the same money more than once. Use the latest year, or send operation "mean".',
        (),
    ),
    (
        amount_added_twice("", ["2018"]),
        "series_counted_twice",
        "One amount for 2018 is in two of the sums added here, so adding them counts it twice. "
        "Leave it out of one of the two, so that it is read once.",
        (),
    ),
]


@pytest.mark.parametrize(("refusal", "cause", "detail", "amounts"), REFUSALS)
def test_a_refusal_answers_its_cause_and_says_what_to_do_instead(
    refusal: SharedAmountsRefusal, cause: str, detail: str, amounts: tuple[str, ...]
) -> None:
    body = error_body(stored_problem({"code": refusal.cause.value, "detail": refusal.detail}))
    assert (body["code"], body["status"], body["cause"]) == ("derive_step_invalid", 422, cause)
    assert body["detail"] == detail
    assert refusal.amounts == amounts


def test_every_cause_has_a_sentence_and_is_in_the_contract() -> None:
    declared = document()["x-problem-registry"]["derive_step_invalid"]["causes"]
    assert {refusal.cause for refusal, *_ in REFUSALS} == set(SharedAmountsCause)
    assert set(SharedAmountsCause) <= set(declared)
    assert AMOUNTS_OVERLAP in warning_codes()


def test_every_certain_cause_gives_a_held_chart_a_reason_of_the_contract() -> None:
    drawn_on = document()["components"]["schemas"]["Component"]["properties"]["drawn_on"]
    assert REFUSED_REASONS.keys() == {*SharedAmountsCause, *STORED_FAULTS}
    assert set(REFUSED_REASONS.values()) == set(drawn_on["properties"]["stale_reason"]["enum"])


@pytest.mark.parametrize(
    ("message", "text"),
    [
        (
            series_overlap_message(AID, INCLUDES, period="2021"),
            "A figure here adds up or averages Total aid and Grants for 2021. Total aid includes "
            "Grants, so the figure may count the same amounts twice.",
        ),
        (
            series_overlap_message(AID, INCLUDES, certain=True),
            "A figure here adds up or averages Total aid and Grants. Total aid includes Grants, so "
            "the figure counts the same amounts twice.",
        ),
        (
            series_overlap_message(("Commitments", "Disbursements"), OVERLAPS),
            "A figure here adds up or averages Commitments and Disbursements. The two count "
            "some of the same amounts, so the figure may count the same amounts twice.",
        ),
        (
            series_overlap_message(("Aid", "External debt"), NOT_KNOWN),
            "A figure here adds up or averages Aid and External debt. It could not be checked "
            "whether they include the same amounts, so the figure may count some amounts "
            "twice.",
        ),
        (
            series_overlap_message(AID, INCLUDES, taken_away=True),
            "A figure here takes away Total aid and Grants. Total aid includes Grants, so the "
            "figure may take the same amounts away twice.",
        ),
        (
            series_overlap_message(AID, INCLUDES, taken_away=True, certain=True),
            "A figure here takes away Total aid and Grants. Total aid includes Grants, so the "
            "figure takes the same amounts away twice.",
        ),
        (
            series_overlap_message(SAME, NOT_KNOWN),
            "A figure here adds up or averages two series named Grants. It could not be checked "
            "whether they include the same amounts, so the figure may count some amounts "
            "twice.",
        ),
        (
            series_overlap_message(("", "Grants"), OVERLAPS),
            "A figure here adds up or averages two series. The two count some of the same "
            "amounts, so the figure may count the same amounts twice.",
        ),
        (
            passed_on_message(
                ("Imputed aid from France", "Outflows from World Bank"),
                ("France", "World Bank"),
                period="2021",
            ),
            "A figure here adds up or averages Imputed aid from France and Outflows from World "
            "Bank for 2021. One of the two donors may pass on money the other gave it, so the "
            "figure may count the same amounts twice.",
        ),
        (
            passed_on_message(
                ("Total ODA from France", "Total ODA from EU Institutions"),
                ("France", "EU Institutions"),
                period="2021",
                funded="itself",
            ),
            "A figure here adds up or averages Total ODA from France and Total ODA from EU "
            "Institutions for 2021. France's figure includes what it pays to the EU "
            "Institutions, which their own figure counts again.",
        ),
        (
            passed_on_message(
                ("Total ODA from DAC countries", "Total ODA from EU Institutions"),
                ("DAC countries", "EU Institutions"),
                funded="by_members",
            ),
            "A figure here adds up or averages Total ODA from DAC countries and Total ODA from "
            "EU Institutions. The DAC countries' figure includes what its EU members pay to the "
            "EU Institutions, which their own figure counts again.",
        ),
        (
            passed_on_message(
                ("Total ODA from France", "Total ODA from Multilaterals"),
                ("France", "Multilaterals"),
            ),
            "A figure here adds up or averages Total ODA from France and Total ODA from "
            "Multilaterals. One of the two donors may pass on money the other gave it, so the "
            "figure may count the same amounts twice.",
        ),
        (
            passed_on_message(
                ("Imputed aid from All donors", "Outflows from All donors"),
                ("All donors", "All donors"),
                taken_away=True,
            ),
            "A figure here takes away Imputed aid from All donors and Outflows from All donors. "
            "Some of the donors in All donors may pass on money that others in it gave them, so "
            "the figure may take the same amounts away twice.",
        ),
        (
            series_unchecked_message(),
            "It could not be checked whether the series combined here include the same amounts, so "
            "the figure may count some amounts twice.",
        ),
        (
            years_unchecked_message(),
            "It could not be checked whether an amount at one date, such as a debt owed at the end of a year, "
            "is added over several years here, so the figure may count some amounts more than "
            "once.",
        ),
        (
            share_unchecked_message(),
            "It could not be checked whether the total of a share here includes all of its part, "
            "so the figure may not be a true share.",
        ),
        (
            added_over_years_message("Population", "people"),
            "A figure here adds up Population over several years. Population is a count at one "
            "date, so the figure adds the same people once for each year. It is in person-years, and is "
            "not a number of people.",
        ),
        (
            added_over_years_message("Debt stock", "money", certain=True),
            "A figure here adds up Debt stock over several years. Debt stock is an amount at one "
            "date, such as a debt owed at the end of a year, so the figure counts the same money "
            "more than once.",
        ),
        (
            added_over_years_message("Reserves", "not_known"),
            "A figure here adds up Reserves over several years. It could not be checked whether "
            "Reserves is an amount at one date, such as a debt owed at the end of a year, "
            "so the figure may count some amounts more than "
            "once.",
        ),
        (
            share_unsettled_message("Commitments", "Disbursements", partly=True),
            "A figure here gives Commitments as a share of Disbursements. Disbursements includes "
            "only some of Commitments, so the figure may not be a true share.",
        ),
        (
            share_unsettled_message(
                "Education aid",
                "Total ODA",
                partly=True,
                lacking="Saudi Arabia",
                role="financingProvider",
                period="2018",
            ),
            "A figure here gives Education aid as a share of Total ODA. Total ODA has no amount from "
            "Saudi Arabia for 2018, which Education aid includes, so the figure may not be a true "
            "share.",
        ),
        (
            share_unsettled_message(
                amount_of("Total ODA", "Gates Foundation", role="financingProvider"),
                amount_of("Total ODA", "official donors", role="financingProvider"),
            ),
            "A figure here gives Total ODA from Gates Foundation as a share of Total ODA from "
            "official donors. It could not be checked whether Total ODA from official donors "
            "includes all of Total ODA from Gates Foundation, so the figure may not be a true "
            "share.",
        ),
        (
            share_unsettled_message("Saudi Arabia", "All donors"),
            "A figure here gives Saudi Arabia as a share of All donors. It could not be checked "
            "whether All donors includes all of Saudi Arabia, so the figure may not be a true "
            "share.",
        ),
    ],
)
def test_a_caution_names_the_series_and_what_is_known_of_them(message: str, text: str) -> None:
    assert message == text


_NAMES = {"Earth": "World", "country/KEN": "Kenya", "geo/1": "Georgia", "geo/2": "Georgia"}


@pytest.mark.parametrize(
    ("found", "says"),
    [
        (
            CountedTwice(refs=("Earth", "country/KEN"), member="country/KEN"),
            "World includes Kenya, so the figure counts Kenya twice.",
        ),
        (
            CountedTwice(refs=("Earth", "x/1"), member="x/1", taken_away=True),
            "World includes that place, so the figure takes the same amounts away twice.",
        ),
        (
            CountedTwice(refs=("x/1", "country/KEN"), member="country/KEN"),
            "That place includes Kenya, so the figure counts Kenya twice.",
        ),
        (
            CountedTwice(refs=("x/1", "x/2"), member="x/2", dimension="financingProvider"),
            "averages two donors without a name. One of the two includes the other, so",
        ),
        (
            CountedTwice(refs=("geo/1", "geo/2"), member="geo/2", in_some_years="geo/1"),
            "two places named Georgia. One of the two may include the other in some years only, so "
            "the figure may count the same amounts twice.",
        ),
        (
            CountedTwice(refs=("Earth", "x/1"), member="country/KEN"),
            "Both include Kenya, so the figure counts Kenya twice.",
        ),
        (
            CountedTwice(refs=("Earth", "geo/1"), member="x/1", in_some_years="geo/1"),
            "Georgia may include a place without a name in some years only, so",
        ),
        (
            CountedTwice(refs=("Earth", "x/1"), period="2021"),
            "World and a place without a name for 2021. It could not be checked whether",
        ),
        (
            CountedTwice(refs=("x/1", "x/1"), member="x/1", dimension="financingRecipient"),
            "counts a recipient without a name more than once",
        ),
    ],
)
def test_a_caution_of_two_places_says_what_is_counted_twice_and_shows_no_id(
    found: CountedTwice, says: str
) -> None:
    named = {ref: _NAMES[ref] for ref in (*found.refs, found.member) if ref in _NAMES}
    message = places_overlap_message(dataclasses.replace(found, names=named))

    assert says in message
    assert "/" not in message


def test_the_figure_of_a_place_without_a_name_is_not_given_an_id() -> None:
    named = own_figure_message("Honduras", "5", period="2020", role="observationAbout")
    unnamed = own_figure_message("", "5", period="2020", role="financingProvider")

    assert named.startswith("Honduras' own figure for 2020, 5,")
    assert unnamed.startswith("A donor without a name has its own figure for 2020, 5,")


@pytest.mark.parametrize(
    ("label", "opening"),
    [
        ("total ODA", "Total ODA"),
        ("long-term debt", "Long-term debt"),
        ("ODA", "ODA"),
        ("worldBank/DT_DOD", "worldBank/DT_DOD"),
        ("country/KEN", "country/KEN"),
        ("eThekwini", "eThekwini"),
    ],
)
def test_a_sentence_starts_with_a_capital_and_an_id_stays_as_it_is(
    label: str, opening: str
) -> None:
    pair = (label, "grants")
    starts = [
        series_counted_twice(pair, INCLUDES).detail,
        stock_added_over_years(label).detail,
        share_part_outside(label, "grants").detail,
        share_part_outside(label, "grants", whole_inside_part=True).detail,
        share_part_outside(label, "grants", larger_total=True).detail,
        share_part_outside("grants", label, coded_under_whole=True).detail,
        *(
            message.partition(". ")[2]
            for message in (
                series_overlap_message(pair, INCLUDES),
                added_over_years_message(label, "money"),
                share_unsettled_message("grants", label, partly=True),
                share_unsettled_message("grants", label, lacking="Germany"),
            )
        ),
    ]
    assert [text for text in starts if not text.startswith(f"{opening} ")] == []
