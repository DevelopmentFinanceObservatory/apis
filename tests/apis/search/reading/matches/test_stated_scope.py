"""The scope words a text states, and which text each part of a request is read from.

The phrase cases are user messages from recorded Studio conversations, verbatim, beside a
few written to pin a rule the recordings do not exercise."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.spec.scope import ChoiceOrigin, Entry, TextOrigin
from dfo_apis.search.reading.matches.stated_scope import (
    part_scope_intakes,
    read_stated_scope,
    without_scope_phrases,
)
from dfo_data_tools.indexes.code_index.model.declarations import DATASETS

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_NET = "measure_basis:net"
_GROSS = "measure_basis:gross"
_GRANT_EQUIVALENT = "measure_basis:grant_equivalent"
_COMMITMENTS = "measure_basis:commitments"
_BILATERAL = "provider:bilateral"
_INCLUSIVE = "provider:inclusive"
_MULTILATERAL = "provider:multilateral"


@pytest.mark.parametrize(
    ("text", "entries", "total", "mentions"),
    [
        ("What share of G7 ODA is bilateral?", [_BILATERAL], False, [_BILATERAL]),
        (
            "US bilateral aid to Kenya as a share of total US ODA",
            [_BILATERAL],
            True,
            [_BILATERAL],
        ),
        ("Germany's bilateral ODA as a share of its GNI", [_BILATERAL], False, [_BILATERAL]),
        (
            "Show G7 aid to Africa as a share of G7 aid to all developing countries each year "
            "from 1970 to 2024, including imputed multilateral aid",
            [_INCLUSIVE],
            False,
            [_INCLUSIVE],
        ),
        (
            "Show G7 bilateral aid and imputed multilateral aid to Africa separately",
            [],
            False,
            [],
        ),
        (
            "US bilateral aid to Kenya as a share of US ODA to Kenya including imputed "
            "multilateral",
            [],
            False,
            [_BILATERAL, _INCLUSIVE],
        ),
        (
            "What share of US ODA goes to multilaterals?",
            [_MULTILATERAL],
            False,
            [_MULTILATERAL],
        ),
        (
            "How much bilateral aid does France give to Mali, and what is France's total ODA?",
            [_BILATERAL],
            True,
            [_BILATERAL],
        ),
        (
            "France's ODA to Mali and Germany's ODA including imputed multilateral aid",
            [_INCLUSIVE],
            False,
            [_INCLUSIVE],
        ),
        ("total US ODA", [], True, []),
        # A kind of provider names no option, even beside "bilateral".
        ("bilateral and multilateral development banks", [], False, []),
        # A negated "multilateral" states bilateral; a negated "bilateral" states nothing.
        ("aid, excluding multilateral", [_BILATERAL], False, [_BILATERAL]),
        ("non-bilateral aid", [], False, []),
    ],
)
def test_read_stated_scope_entries_total_and_mentions(text, entries, total, mentions):
    """`mentions` names every provider option read before the two-option collapse that
    empties `entries`."""
    stated = read_stated_scope(text)

    assert [e.option_id for e in stated.entries if e.axis == "provider"] == entries
    assert stated.total is total
    assert list(stated.mentions) == mentions


@pytest.mark.parametrize(
    ("text", "stated", "total"),
    [
        # Recorded messages.
        (
            "Net bilateral ODA for education to Kenya",
            [(_NET, "Net"), (_BILATERAL, "bilateral")],
            False,
        ),
        (
            "What was Japan\u2019s grant-equivalent ODA in 2016?",
            [(_GRANT_EQUIVALENT, "grant-equivalent")],
            False,
        ),
        (
            "How much did the DRC receive in external aid (in grant equivalents) in 2024?",
            [(_GRANT_EQUIVALENT, "grant equivalents")],
            False,
        ),
        ("Can you show ODA commitments from 2022-2026?", [(_COMMITMENTS, "commitments")], False),
        (
            "What was the total gross ODA from all providers to Kenya in 2022?",
            [(_GROSS, "gross")],
            True,
        ),
        (
            "Let's just look at national donors, and not multilateral instutitons like GAVI and "
            "GF, who get money from these national donors anyway",
            [(_BILATERAL, "not multilateral")],
            False,
        ),
        (
            "Rank recipients of France's bilateral aid by net disbursements in 2024, including "
            "those with negative net flows.",
            [(_NET, "net"), (_BILATERAL, "bilateral")],
            False,
        ),
        ("Total health ODA to the DRC in 2024", [], True),
        ("not per capita but total", [], True),
        # A negated basis word states nothing.
        ("Show it as total UK ODA, not just gross disbursements", [], True),
        # Two bases asked for together state neither.
        ("ODA inflow to ethiopia during 2024, both gross and net ODA", [], False),
        (
            "How much official finance did the United Kingdom provide to Kenya through private "
            "sector instruments each year from 2018 to 2024, in current US dollars? Name the "
            "source dataset and show commitments and gross disbursements separately.",
            [],
            False,
        ),
        # "multilateral" naming a kind of provider beside "bilateral" leaves the axis unstated.
        (
            "Give me a breakdown of UK's ODA budget by type (bilateral/multilateral), recipient "
            "(income group, region) and sector. Data for latest available  year.",
            [],
            False,
        ),
        (
            "make a simple bar chart that shows African borrowing from domestic, bilateral, and "
            "multilateral creditors from 2000 to 2025. In that chart, separate loans from China.",
            [],
            False,
        ),
        ("France's imputed multilateral ODA to Nigeria for health in 2024.", [], False),
        # "net" as a verb, or heading another measure.
        ("Did you net the two together rather than showing two separate lines?", [], False),
        ("what is the net debt of kenya", [], False),
        # The singular "commitment" is a pledge, not a basis.
        ("Has the US kept its commitment on health aid", [], False),
        # Written cases.
        (
            "health ODA to Kenya including multilateral",
            [(_INCLUSIVE, "including multilateral")],
            False,
        ),
        (
            "bilateral plus imputed multilateral aid from the US",
            [(_INCLUSIVE, "bilateral plus imputed multilateral")],
            False,
        ),
        (
            "aid from France not including multilateral",
            [(_BILATERAL, "not including multilateral")],
            False,
        ),
        (
            "aid to Kenya excluding multilateral flows",
            [(_BILATERAL, "excluding multilateral")],
            False,
        ),
        ("non-bilateral ODA to Kenya", [], False),
        # "multilateral" heading a kind of provider after "including" or "plus" states no
        # scope.
        ("ODA to Kenya including multilateral development banks", [], False),
        ("aid to Ghana plus multilateral lenders", [], False),
        ("aid incl. the multilateral agencies", [], False),
        # Negated, it excludes that kind of provider, as "not multilateral institutions" does.
        (
            "aid from France not including multilateral institutions",
            [(_BILATERAL, "not including multilateral")],
            False,
        ),
        ("ODA to Kenya including multilaterals", [(_INCLUSIVE, "including multilaterals")], False),
        ("ODA as a share of gross national income", [], False),
        # Words naming a donor's core contributions to the multilaterals state DAC1's
        # multilateral ODA; the multilaterals as donors name a kind of provider.
        ("US multilateral ODA in 2022", [(_MULTILATERAL, "multilateral ODA")], False),
        (
            "what share of US ODA goes to multilaterals",
            [(_MULTILATERAL, "to multilaterals")],
            False,
        ),
        ("aid from multilaterals to Kenya", [], False),
        ("ODA to multilateral development banks", [], False),
        ("bilateral and multilateral ODA from the UK", [], False),
        ("ODA net of debt relief", [], False),
        # A reply's "no" closed by a clause or sentence mark negates nothing after it.
        (
            "no, count it including imputed multilateral aid",
            [(_INCLUSIVE, "including imputed multilateral")],
            False,
        ),
        (
            "No. Count it including imputed multilateral aid",
            [(_INCLUSIVE, "including imputed multilateral")],
            False,
        ),
        ("no; gross ODA to Kenya", [(_GROSS, "gross")], False),
        # A negator that reaches its word still negates it.
        ("aid to Kenya, not multilateral", [(_BILATERAL, "not multilateral")], False),
        ("no multilateral aid to Kenya", [(_BILATERAL, "no multilateral")], False),
        ("aid with no multilateral share", [(_BILATERAL, "no multilateral")], False),
        (
            "No - count it including imputed multilateral aid",
            [(_INCLUSIVE, "including imputed multilateral")],
            False,
        ),
        (
            "No \u2014 count it including imputed multilateral aid",
            [(_INCLUSIVE, "including imputed multilateral")],
            False,
        ),
        (
            "Show net ODA. No, count it including imputed multilateral aid",
            [(_NET, "net"), (_INCLUSIVE, "including imputed multilateral")],
            False,
        ),
        (
            "aid to Kenya, not, as before, multilateral",
            [(_BILATERAL, "not, as before, multilateral")],
            False,
        ),
        (
            "aid to Kenya, never, ever multilateral",
            [(_BILATERAL, "never, ever multilateral")],
            False,
        ),
        ("aid to Kenya no-multilateral", [(_BILATERAL, "no-multilateral")], False),
        (
            "Not, as before, multilateral aid to Kenya",
            [(_BILATERAL, "Not, as before, multilateral")],
            False,
        ),
        (
            "Hmm, no, count it including imputed multilateral aid",
            [(_INCLUSIVE, "including imputed multilateral")],
            False,
        ),
        (
            "OK no, count it including imputed multilateral aid",
            [(_INCLUSIVE, "including imputed multilateral")],
            False,
        ),
        (
            "No -- count it including imputed multilateral aid",
            [(_INCLUSIVE, "including imputed multilateral")],
            False,
        ),
        (
            "No- count it including imputed multilateral aid",
            [(_INCLUSIVE, "including imputed multilateral")],
            False,
        ),
        ("not net ODA", [], False),
    ],
)
def test_read_stated_scope(text, stated, total):
    scope = read_stated_scope(text)

    read = []
    for entry in scope.entries:
        origin = entry.origin
        assert isinstance(origin, TextOrigin)
        assert entry.provenance == "explicit"
        assert text[origin.start : origin.end] == origin.text
        read.append((entry.option_id, origin.text))
    assert read == stated
    assert scope.total is total


@pytest.mark.parametrize(
    ("text", "rest"),
    [
        ("France's health ODA including imputed multilateral", "France's health ODA"),
        ("ODA to Kenya, bilateral plus imputed multilateral, in 2020", "ODA to Kenya, , in 2020"),
        ("aid from France not including multilateral", "aid from France"),
        ("including imputed multilateral", ""),
        # Scope words that also name measures and parties stay, and a text without a scope
        # phrase stays as it is.
        ("net bilateral  ODA", "net bilateral  ODA"),
        # Words stating two provider options state no entry, so the phrase stays for the
        # binders and the dropped-qualifier warning.
        (
            "France's bilateral aid including imputed multilateral",
            "France's bilateral aid including imputed multilateral",
        ),
        # A phrase naming a kind of provider states no scope and stays whole.
        (
            "ODA to Kenya including multilateral development banks",
            "ODA to Kenya including multilateral development banks",
        ),
    ],
)
def test_a_scope_phrase_leaves_the_text_with_any_negation_of_it(text, rest):
    (intake,) = part_scope_intakes(message=text, part_texts=[text])

    assert without_scope_phrases(text, intake) == rest


_PHRASED = "France's health ODA including imputed multilateral"


@pytest.mark.parametrize(
    ("intake_text", "text", "rest"),
    [
        pytest.param(None, _PHRASED, _PHRASED, id="no-intake"),
        pytest.param("France's health ODA", _PHRASED, _PHRASED, id="no-entry"),
        # Only the entry a phrase reads licenses it: a bilateral entry leaves an inclusive
        # phrase and an inclusive entry a negated one.
        pytest.param("France's bilateral health ODA", _PHRASED, _PHRASED, id="bilateral-entry"),
        pytest.param(
            "health ODA including multilateral",
            "health ODA not including multilateral",
            "health ODA not including multilateral",
            id="inclusive-entry-negated-phrase",
        ),
        pytest.param(
            "health ODA excluding multilateral",
            "health ODA not including multilateral",
            "health ODA",
            id="bilateral-entry-negated-phrase",
        ),
    ],
)
def test_a_scope_phrase_goes_only_where_the_part_states_the_entry_it_reads(intake_text, text, rest):
    intake = (
        None
        if intake_text is None
        else part_scope_intakes(message=None, part_texts=[intake_text])[0]
    )

    assert without_scope_phrases(text, intake) == rest


def test_a_carried_provider_entry_reads_no_phrase():
    """A carried provider entry, or a switch, is no reading of the part's words, so the
    phrase stays."""
    text = "France's health ODA including imputed multilateral"
    (carried,) = part_scope_intakes(message=None, part_texts=["health ODA"], carried=[_CARRIED])

    assert without_scope_phrases(text, carried) == text


def test_the_provider_word_is_one_the_crs_states_of_its_rows():
    """The word "bilateral" reads as the provider scope because the CRS states it of every row
    (`DatasetDeclaration.stated_words`)."""
    crs = next(d for d in DATASETS if d.label.endswith("(CRS)"))
    assert "bilateral" in {stated.word for stated in crs.stated_words}


_CARRIED = Entry(
    axis="provider",
    option_id=_INCLUSIVE,
    provenance="carried",
    origin=ChoiceOrigin(choice_id="spec:provider"),
)


def test_one_part_reads_the_message_and_takes_every_carried_entry():
    (intake,) = part_scope_intakes(
        message="net health ODA to Kenya", part_texts=["gross health ODA"], carried=[_CARRIED]
    )

    assert [e.option_id for e in intake.entries] == [_NET, _INCLUSIVE]


@pytest.mark.parametrize(
    ("message", "part_text", "carried", "entries"),
    [
        ("APD nette au Kenya", "net ODA", [], [_NET]),
        ("Germany's ODA commitment to Kenya", "ODA commitments", [], ["measure_basis:commitments"]),
        ("AOD bilateral neta a Kenia", "net bilateral ODA", [], [_BILATERAL, _NET]),
        # An axis the message speaks of is the message's, also where it states none.
        ("net or gross ODA to Kenya", "net ODA", [], []),
        ("ODA to Kenya, not net", "net ODA", [], []),
        ("ODA net of debt relief", "net ODA", [], []),
        ("aid from multilateral donors", "multilateral ODA", [], []),
        # The choice the conversation made stands over the reader's words.
        ("et au Ghana ?", "ODA plus imputed multilateral", [_CARRIED], [_INCLUSIVE]),
        # "Total" is often the reader's own word, and changes what a donor's aid counts.
        ("ODA from Germany to Kenya", "total ODA", [], []),
    ],
)
def test_an_axis_the_message_does_not_mention_is_read_from_the_part(
    message, part_text, carried, entries
):
    (intake,) = part_scope_intakes(message=message, part_texts=[part_text], carried=carried)

    assert sorted(e.option_id for e in intake.entries) == sorted(entries)
    assert not intake.total


@pytest.mark.parametrize(
    ("message", "blanked", "part_text"),
    [
        (
            "aid to Kenya excluding multilateral donors",
            "aid to Kenya ;",
            "excluding multilateral donors aid",
        ),
        ("not net ODA to Kenya", "; ODA to Kenya", "net ODA"),
    ],
)
def test_words_the_message_leaves_out_are_mentions(message, blanked, part_text):
    (intake,) = part_scope_intakes(message=blanked, unblanked=message, part_texts=[part_text])

    assert not intake.entries


def test_one_part_without_a_message_reads_its_own_text():
    (intake,) = part_scope_intakes(message=None, part_texts=["total gross health ODA"])

    assert [e.option_id for e in intake.entries] == [_GROSS]
    assert intake.total


def test_several_parts_read_their_own_text_and_never_the_message():
    """One part's words never reach another, and the message's reach none."""
    intakes = part_scope_intakes(
        message="total net bilateral aid to Kenya and GDP",
        part_texts=["net aid to Kenya", "GDP of Kenya"],
        carried=[_CARRIED],
    )

    assert [[e.option_id for e in i.entries] for i in intakes] == [
        [_NET, _INCLUSIVE],
        [_INCLUSIVE],
    ]
    assert [i.total for i in intakes] == [False, False]


@pytest.mark.parametrize(
    ("message", "part_texts", "stated"),
    [
        pytest.param(
            "what share of US ODA goes to multilaterals",
            ["US ODA", "US ODA to multilaterals"],
            [[], [_MULTILATERAL]],
            id="share-to-multilaterals",
        ),
        pytest.param(
            "US bilateral plus multilateral ODA",
            ["US bilateral ODA", "US multilateral ODA"],
            [[_BILATERAL], [_MULTILATERAL]],
            id="bilateral-plus-multilateral",
        ),
        pytest.param(
            "aid from multilaterals to Kenya",
            ["aid from multilaterals to Kenya"],
            [[]],
            id="multilaterals-as-donors",
        ),
    ],
)
def test_each_part_states_the_provider_row_its_own_words_pick(message, part_texts, stated):
    """A part asking for what a donor pays the multilaterals states DAC1's multilateral ODA,
    and a sibling part asking for another row states its own, so the two keep apart. The
    multilaterals named as donors state no provider."""
    intakes = part_scope_intakes(message=message, part_texts=part_texts)

    assert [[e.option_id for e in i.entries if e.axis == "provider"] for i in intakes] == stated


@pytest.mark.parametrize(
    ("text", "sums"),
    [
        pytest.param("US bilateral plus multilateral ODA", True, id="bilateral-plus"),
        pytest.param("bilateral plus imputed multilateral aid", False, id="imputed"),
        pytest.param("health ODA to Kenya including multilateral", False, id="including"),
        pytest.param("aid from France not including multilateral", False, id="negated"),
    ],
)
def test_words_summing_both_lines_with_no_imputed_share_are_marked(text, sums):
    """Only "bilateral plus multilateral", naming no imputed share, leaves the sum to the
    part's dataset (`ScopeIntake.sums_providers`); each still states its entry."""
    (intake,) = part_scope_intakes(message=None, part_texts=[text])

    assert intake.sums_providers is sums


@pytest.mark.parametrize(
    ("text", "years", "projection"),
    [
        (
            "How much has health ODA to sub-Saharan Africa dropped in the last couple of years?",
            [],
            False,
        ),
        (
            "What is the expected cut to education aid from 2024 to 2028?",
            [2024, 2028],
            True,
        ),
        ("aid in 2025", [2025], False),
        ("aid last year", [2025], False),
        ("aid over the last year", [], False),
        ("aid over the past 5 years", [], False),
        ("debt service over the next 3 years", [2027, 2029], False),
        ("2030 Agenda progress", [], False),
        ("Agenda 2030 progress", [], False),
        ("ayuda el año pasado", [2025], False),
        ("projected principal repayments", [], True),
        ("payments due to the war", [], False),
        ("Show projected external debt service for 2026 to 2030", [2026, 2030], True),
        ("aid from the perspectives of donors from 2020 to 2030", [2020, 2030], False),
        ("quelles sont les perspectives de la dette du Kenya", [], True),
        ("perspectives d'aide au Kenya", [], True),
        ("perspectives économiques du Kenya", [], True),
    ],
)
def test_named_years_and_projection_are_read_from_the_words(
    text: str, years: list[int], projection: bool
) -> None:
    stated = read_stated_scope(text, current_year=2026)

    assert (list(stated.named_years), stated.projection) == (years, projection)
