"""`exclusion_admission.admit_exclusions`: each stretch a read leaves out, found as the query
writes it, blanked from the words every reader takes, and disclosed on the answer."""

from __future__ import annotations

import unicodedata

import pytest

from dfo_apis.search.binding.bind_repair import apply_named_exclusions
from dfo_apis.search.families.shape import shape_draft_from
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.reading.matches.exclusion_admission import (
    ExcludedItem,
    Exclusion,
    ExclusionRead,
    LeftOut,
    QueryReading,
    admit_exclusions,
)
from dfo_apis.search.reading.matches.stated_scope import intake_key_document, part_scope_intakes
from search.engine.region.requirements import excluded_run
from search.engine.region.state import exclusion_requirements


def _items(*words: str) -> list[ExcludedItem]:
    """Items of a read, each of `words` one thing that is no source."""
    return [ExcludedItem(span=w, text=w, kind="other", publisher=False) for w in words]


def _read(*phrases: str, left_out: tuple[str, ...] = ()) -> ExclusionRead:
    """A read of `phrases`, each leaving out `left_out`, else its words after the first."""
    return ExclusionRead(
        exclusions=[
            Exclusion(phrase=phrase, items=_items(*(left_out or phrase.split()[1:])))
            for phrase in phrases
        ]
    )


# The measured read of each exclusion row of the acceptance table: the query and its stretch.
_EXCLUSION_ROWS = [
    ("ODA to Kenya excluding humanitarian aid in 2022", "excluding humanitarian aid"),
    ("ODA to Kenya in 2022 not from the United States", "not from the United States"),
    ("ODA to Africa except Kenya in 2022", "except Kenya"),
    ("ODA from France except to Kenya and Uganda in 2022", "except to Kenya and Uganda"),
    ("AOD a Kenia sin ayuda humanitaria en 2022", "sin ayuda humanitaria"),
    ("gross ODA, not net, to Kenya in 2022", "not net"),
    ("not net ODA to Kenya in 2022", "not net"),
    ("no humanitarian aid to Kenya in 2022", "no humanitarian aid"),
    ("everything but humanitarian aid to Kenya", "but humanitarian aid"),
    ("long-term external debt of Kenya without IMF credit in 2020", "without IMF credit"),
    ("what does Kenya owe China, excluding debt relief", "excluding debt relief"),
    ("ODA to Kenya excluding grants in 2022", "excluding grants"),
    ("ODA excluding standard grants from France", "excluding standard grants"),
    ("ODA to Africa excluding North Africa in 2022", "excluding North Africa"),
    ("bilateral ODA to Kenya excluding bilateral loans in 2022", "excluding bilateral loans"),
    ("ODA to Kenya in euros, not dollars", "not dollars"),
    ("aid to Kenya, not imputed", "not imputed"),
    (
        "Norway's bilateral-only aid to Kenya, not counting what goes through multilaterals",
        "not counting what goes through multilaterals",
    ),
    ("education aid to Kenya excluding multilateral donors", "excluding multilateral donors"),
    ("ODA to Kenya excluding the CRS", "excluding the CRS"),
    ("education aid to Kenya excluding the CRS", "excluding the CRS"),
]


@pytest.mark.parametrize(
    ("query", "read", "written"),
    [
        pytest.param(
            "ODA to Kenya excluding the CRS", "Excluding the CRS", "excluding the CRS", id="cue"
        ),
        pytest.param("gross ODA, not net, to Kenya in 2022", "Not net", "not net", id="short"),
        pytest.param(
            "ODA to Kenya Excluding humanitarian aid",
            "excluding humanitarian aid",
            "Excluding humanitarian aid",
            id="the-query-capitalises",
        ),
    ],
)
def test_a_stretch_read_in_another_case_is_admitted_as_the_query_writes_it(query, read, written):
    reading = admit_exclusions(query, _read(read))

    assert reading.text == query.replace(written, ";")
    assert [(stretch.phrase, reading.text[stretch.at[0]]) for stretch in reading.left_out] == [
        (written, ";")
    ]


@pytest.mark.parametrize(("query", "phrase"), _EXCLUSION_ROWS)
def test_an_admitted_stretch_leaves_no_word_of_itself_in_the_text(query, phrase):
    """Only what the stretch alone wrote leaves the text, and the rest of the query stays in
    order around one blank."""
    reading = admit_exclusions(query, _read(phrase))

    assert reading.text == query.replace(phrase, ";")
    assert [(stretch.phrase, reading.text[stretch.at[0]]) for stretch in reading.left_out] == [
        (phrase, ";")
    ]


@pytest.mark.parametrize(
    ("query", "phrase"),
    [
        pytest.param(
            "official development assistance excluding debt relief to Kenya in 2022",
            "excluding debt relief",
            id="inside-a-code-label",
        ),
        pytest.param(
            "ODA from non-DAC countries to Kenya in 2022",
            "non-DAC countries",
            id="a-party-label",
        ),
        pytest.param(
            "ODA to Kenya not including multilateral",
            "not including multilateral",
            id="the-provider-scope",
        ),
        pytest.param(
            "bilateral ODA to Kenya, not including multilateral",
            "not including multilateral",
            id="the-provider-scope-after-bilateral",
        ),
        pytest.param(
            "ODA to Kenya not including multilateral flows",
            "not including multilateral flows",
            id="the-provider-scope-and-its-noun",
        ),
        pytest.param("not net", "not net", id="the-whole-query"),
        pytest.param("ODA to Kenya", "", id="empty"),
    ],
)
def test_a_stretch_failing_admission_leaves_the_query_byte_identical(query, phrase):
    """A query whose read admits nothing reaches every reader byte for byte."""
    assert admit_exclusions(query, _read(phrase, left_out=("aid",))) == QueryReading(text=query)


@pytest.mark.parametrize(
    ("query", "phrase"),
    [
        pytest.param("ODA to Kenya minus aid", "excluding aid", id="not-the-query-words"),
        pytest.param("casino aid to Kenya", "no aid", id="inside-a-word"),
    ],
)
def test_a_stretch_the_query_does_not_write_is_disclosed_unblanked(query, phrase):
    """Layer 1 keys on the query, so an answer to it never drops a stretch the read found:
    one it cannot place stays in the text and is disclosed."""
    reading = admit_exclusions(query, _read(phrase, left_out=("aid",)))

    assert reading == QueryReading(text=query, left_out=(LeftOut(phrase, ("aid",), (), phrase),))


def test_a_stretch_the_query_does_not_write_is_judged_without_its_scope_words():
    """A stretch the query does not write splits as a written one does, so the applied scope
    it holds is neither quoted nor judged."""
    query = "ODA to Kenya not including multilateral, nor humanitarian aid"
    reading = admit_exclusions(
        query,
        _read(
            "not including multilateral or humanitarian aid",
            left_out=("multilateral", "humanitarian aid"),
        ),
    )

    assert reading == QueryReading(
        text=query,
        left_out=(LeftOut("or humanitarian aid", ("humanitarian aid",), (), "humanitarian aid"),),
    )


_SCOPE = "not including multilateral"


@pytest.mark.parametrize(
    ("query", "left_out", "text", "stretches"),
    [
        pytest.param(
            "ODA to Kenya not including multilateral or humanitarian aid",
            ("multilateral", "humanitarian aid"),
            "ODA to Kenya not including multilateral ;",
            (LeftOut("or humanitarian aid", ("humanitarian aid",), (40,), "humanitarian aid"),),
            id="a-list",
        ),
        pytest.param(
            "ODA to Kenya not including multilateral or humanitarian aid",
            ("humanitarian", "aid"),
            "ODA to Kenya not including multilateral ;",
            (LeftOut("or humanitarian aid", ("humanitarian", "aid"), (40,), "humanitarian aid"),),
            id="a-list-read-word-by-word",
        ),
        pytest.param(
            "ODA to Kenya not including multilateral or humanitarian aid",
            ("multilateral or humanitarian aid",),
            "ODA to Kenya not including multilateral ;",
            (LeftOut("or humanitarian aid", ("humanitarian", "aid"), (40,), "humanitarian aid"),),
            id="a-list-read-as-one-item",
        ),
        pytest.param(
            "ODA to Kenya, not including multilateral flows or humanitarian aid",
            ("multilateral flows", "humanitarian aid"),
            "ODA to Kenya, not including multilateral flows ;",
            (LeftOut("or humanitarian aid", ("humanitarian aid",), (47,), "humanitarian aid"),),
            id="a-list-after-the-scope-noun",
        ),
        pytest.param(
            "ODA to Kenya not including multilateral and without IMF credit",
            ("multilateral", "IMF credit"),
            "ODA to Kenya not including multilateral ;",
            (LeftOut("without IMF credit", ("IMF credit",), (40,), "without IMF credit"),),
            id="an-own-cue",
        ),
        pytest.param(
            "ODA to Kenya not including multilateral ODA or net ODA",
            ("multilateral ODA", "net ODA"),
            "ODA to Kenya not including multilateral ODA ;",
            (LeftOut("or net ODA", ("net ODA",), (44,), "net ODA"),),
            id="a-list-after-the-scope-measure",
        ),
        pytest.param(
            "ODA to Kenya excluding debt relief and not including multilateral or loans",
            ("debt relief", "multilateral", "loans"),
            "ODA to Kenya ; and not including multilateral ;",
            (
                LeftOut("excluding debt relief", ("debt relief",), (13,), "excluding debt relief"),
                LeftOut("or loans", ("loans",), (46,), "loans"),
            ),
            id="two-spans",
        ),
        pytest.param(
            "ODA to Kenya excluding debt relief and not including multilateral, loans",
            ("debt relief", "multilateral", "loans"),
            "ODA to Kenya ; and not including multilateral, ;",
            (
                LeftOut("excluding debt relief", ("debt relief",), (13,), "excluding debt relief"),
                LeftOut("loans", ("loans",), (47,), "loans"),
            ),
            id="a-coordinator-before-the-scope",
        ),
    ],
)
def test_a_stretch_stating_the_provider_scope_blanks_only_what_outlives_it(
    query, left_out, text, stretches
):
    """The scope phrase stays for its reader, so the part still reads the bilateral provider
    scope, and no stretch quotes it. A stretch after it is quoted from its own cue, else as
    the words its blank removed, and leaves out only the items those words hold."""
    reading = admit_exclusions(query, _read(query[13:].lstrip(", "), left_out=left_out))

    assert (reading.text, reading.left_out) == (text, stretches)
    assert all(_SCOPE not in stretch.phrase for stretch in reading.left_out)
    # The scope reads the same words, wherever a blank before them moved them.
    (before, after) = (
        [entry["option_id"] for entry in intake_key_document(intake)["entries"]]
        for (intake,) in (
            part_scope_intakes(message=text, part_texts=[text]) for text in (query, reading.text)
        )
    )
    # Blanking "net ODA" takes its netting basis with it; the provider scope stays.
    assert "provider:bilateral" in before
    assert "provider:bilateral" in after
    assert [entry for entry in before if entry in after] == after


@pytest.mark.parametrize(
    ("query", "left_out", "stretches"),
    [
        pytest.param(
            "ODA to Kenya excluding debt relief and multilateral or loans",
            ("debt relief", "multilateral", "loans"),
            [("excluding debt relief and multilateral or loans", ";")],
            id="one-cue",
        ),
        pytest.param(
            "ODA from France except to Kenya and Uganda",
            ("Kenya", "Uganda"),
            [("except to Kenya and Uganda", ";")],
            id="one-cue-two-places",
        ),
        pytest.param(
            "ODA to Kenya excluding debt relief and without IMF credit",
            ("debt relief", "IMF credit"),
            [("excluding debt relief", ";"), ("without IMF credit", ";")],
            id="two-cues",
        ),
        pytest.param(
            "ODA to Kenya excluding debt relief and all humanitarian aid",
            ("debt relief", "humanitarian aid"),
            [("excluding debt relief and all humanitarian aid", ";")],
            id="a-word-that-is-no-cue",
        ),
        pytest.param(
            "no, show aid to Kenya excluding France",
            ("France",),
            [("excluding France", ";")],
            id="a-reply-no-before-the-cue",
        ),
    ],
)
def test_items_under_one_cue_share_a_stretch(query, left_out, stretches):
    """A read phrase splits where an item has a cue of its own, a negation cue before the
    first word it leaves out; items under one cue are one stretch."""
    reading = admit_exclusions(query, _read(query[query.index(" e") + 1 :], left_out=left_out))

    assert [(s.phrase, reading.text[s.at[0]]) for s in reading.left_out if s.at] == (stretches)
    assert all(stretch.phrase == stretch.shown for stretch in reading.left_out)


@pytest.mark.parametrize(
    ("query", "phrase", "item", "text", "stretch"),
    [
        pytest.param(
            "ODA excluding standard grants from France",
            "excluding standard grants from France",
            "standard grants from France",
            "ODA ; from France",
            "excluding standard grants",
            id="donor-after-the-item",
        ),
        pytest.param(
            "ODA excluding grants to South Africa and Kenya in 2022",
            "excluding grants to South Africa and Kenya",
            "grants to South Africa and Kenya",
            "ODA ; to South Africa and Kenya in 2022",
            "excluding grants",
            id="two-recipients-after-the-item",
        ),
        pytest.param(
            "ODA to Kenya excluding France",
            "excluding France",
            "France",
            "ODA to Kenya ;",
            "excluding France",
            id="the-item-is-the-place",
        ),
        pytest.param(
            "ODA to Kenya in 2022 not from the United States",
            "not from the United States",
            "the United States",
            "ODA to Kenya in 2022 ;",
            "not from the United States",
            id="the-item-is-the-place-after-its-cue",
        ),
        pytest.param(
            "ODA excluding loans from the World Bank",
            "excluding loans from the World Bank",
            "loans from the World Bank",
            "ODA ;",
            "excluding loans from the World Bank",
            id="no-place-after-the-item",
        ),
    ],
)
def test_a_stretch_ends_before_a_place_written_after_what_it_leaves_out(
    query, phrase, item, text, stretch
):
    """A place the query writes after the words an item leaves out stays in the text, so
    the reading reads it; a place an item names alone is what it leaves out."""
    reading = admit_exclusions(query, _read(phrase, left_out=(item,)))

    assert reading.text == text
    assert [s.phrase for s in reading.left_out] == [stretch]


def test_a_read_swallowing_a_trailing_place_admits_as_the_read_stopping_before_it():
    """A read whose stretch runs over a place written after the item it leaves out blanks
    and discloses what a read stopping before the place does."""
    query = "ODA excluding standard grants from France"
    swallowed = _read(
        "excluding standard grants from France", left_out=("standard grants from France",)
    )
    stopped = _read("excluding standard grants", left_out=("standard grants",))

    assert admit_exclusions(query, swallowed) == admit_exclusions(query, stopped)


@pytest.mark.parametrize(
    ("query", "left_out", "runs"),
    [
        pytest.param(
            "ODA to Kenya not including multilateral ODA or net ODA",
            ("multilateral ODA", "net ODA"),
            {("net", "nettingBasis")},
            id="net-after-the-scope",
        ),
        pytest.param(
            "ODA to Kenya not including multilateral flows or net flows",
            ("multilateral flows", "net flows"),
            set(),
            id="a-word-no-code-names-after-the-scope",
        ),
        pytest.param(
            "ODA to Kenya not including multilateral aid or humanitarian aid",
            ("multilateral aid", "humanitarian aid"),
            {("humanitarian aid", "crsPurpose")},
            id="humanitarian-after-the-scope",
        ),
        pytest.param(
            "ODA to Kenya not including multilateral grants or loans",
            ("multilateral grants", "loans"),
            {("loans", "crsTypeOfFinance")},
            id="loans-after-the-scope",
        ),
        pytest.param(
            "ODA to Kenya excluding WFP",
            ("WFP",),
            set(),
            id="an-organisation-whose-name-is-a-code-word",
        ),
    ],
)
def test_a_stretch_is_judged_on_the_words_its_blank_removed(query, left_out, runs):
    """The applied scope a stretch is quoted beside judges nothing; its own words do."""
    reading = admit_exclusions(query, _read(query[13:], left_out=left_out))
    (requirements,) = exclusion_requirements([list(reading.left_out)], variables=["ODA"])

    assert {
        (excluded_run(r.rule), getattr(r.rule, "property_dcid", None) or r.rule.code.property_dcid)
        for r in requirements
    } == runs


def test_a_stretch_judges_only_the_items_inside_its_phrase():
    """A source item written past the phrase is none of the stretch's words, so the stretch
    is judged on the items inside it."""
    query = "ODA to Kenya excluding humanitarian aid from the CRS"
    read = ExclusionRead(
        exclusions=[
            Exclusion(
                phrase="excluding humanitarian aid",
                items=[
                    *_items("humanitarian aid"),
                    ExcludedItem(span="CRS", text="CRS", kind="source", publisher=True),
                ],
            )
        ]
    )
    reading = admit_exclusions(query, read)
    (requirements,) = exclusion_requirements([list(reading.left_out)], variables=["ODA"])

    assert [s.things for s in reading.left_out] == [("humanitarian aid",)]
    assert {
        (excluded_run(r.rule), getattr(r.rule, "property_dcid", None) or r.rule.code.property_dcid)
        for r in requirements
    } == {("humanitarian aid", "crsPurpose")}


def test_one_stretch_written_in_two_cases_is_one_record():
    """A phrase the query writes twice in two cases leaves out one stretch, quoted as first
    written, with a blank at each occurrence."""
    query = "ODA to Kenya Excluding loans and OOF to Uganda excluding loans"
    reading = admit_exclusions(query, _read("excluding loans"))

    (stretch,) = reading.left_out
    assert (stretch.phrase, len(stretch.at)) == ("Excluding loans", 2)


@pytest.mark.parametrize(
    "left_out",
    [
        ("multilateral", "humanitarian aid"),
        ("humanitarian", "aid"),
        ("multilateral or humanitarian aid",),
    ],
)
def test_a_stretch_after_the_provider_scope_binds_nothing_it_leaves_out(left_out):
    """ "humanitarian aid" names CRS purpose 700, which the stretch leaves out, so repair
    binds nothing for it, however the read splits its items."""
    query = "ODA to Kenya not including multilateral or humanitarian aid"
    reading = admit_exclusions(
        query, _read("not including multilateral or humanitarian aid", left_out=left_out)
    )
    shape = shape_draft_from(
        shape_id="crs",
        label="ODA",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        constraint_props=["crsPurpose"],
        prop_labels={"crsPurpose": "purpose"},
        prop_observed_values={"crsPurpose": ["CRSPurposeCode700"]},
        sv_arc_facts={},
        slot_taxonomy={"how:crsPurpose": ["CRSPurposeCode700"]},
        place_available=True,
        value_labels={"CRSPurposeCode700": "Humanitarian aid"},
        recalled=False,
    )
    slot = SlotBindingDraft(axis="how", property_dcid="crsPurpose", kind="unbound")

    assert apply_named_exclusions([slot], shape, exclusions=reading.left_out) == ([slot], ())


def test_an_empty_read_keeps_a_query_outside_nfc_byte_identical():
    query = unicodedata.normalize("NFD", "AOD à Kenia")
    assert admit_exclusions(query, ExclusionRead(exclusions=[])).text == query


def test_a_stretch_is_found_as_layer_1_keys_the_query_and_blanked_in_its_own_bytes():
    """NFKC and collapsed whitespace find the stretch; the text keeps the query's own
    characters around each blank."""
    query = unicodedata.normalize("NFD", "AOD sin  ayuda à Kenia,\u00a0sin ayuda en 2022")
    reading = admit_exclusions(query, _read("sin ayuda"))
    assert reading.text == unicodedata.normalize("NFD", "AOD ; à Kenia,\u00a0; en 2022")
    assert [[reading.text[at] for at in stretch.at] for stretch in reading.left_out] == [[";", ";"]]


def test_a_stretch_in_a_query_nfkc_cannot_map_back_is_blanked_in_its_nfc_text():
    """Conjoining jamo compose across starters, so no NFKC character maps back alone; the
    stretch is found and blanked in the query's NFC text."""
    query = "ODA to \u1112\u1161\u11ab\u1100\u116e\u11a8 excluding grants"
    reading = admit_exclusions(query, _read("excluding grants"))

    assert reading.text == unicodedata.normalize("NFC", "ODA to \ud55c\uad6d ;")
    assert [(stretch.phrase, stretch.at) for stretch in reading.left_out] == [
        ("excluding grants", (len(reading.text) - 1,))
    ]


@pytest.mark.parametrize(
    ("second", "left_out"),
    [
        pytest.param("Kenya", [(("Kenya",), True)], id="the-same-items-absorbed"),
        pytest.param(
            "Uganda", [(("Kenya",), True), (("Uganda",), False)], id="other-items-disclosed"
        ),
    ],
)
def test_a_phrase_read_more_often_than_written_takes_its_occurrence_once(second, left_out):
    """The first exclusion of "except Kenya" takes its one occurrence. A second one whose
    items the first holds adds nothing, and one leaving out more is disclosed unblanked."""
    reading = admit_exclusions(
        "ODA except Kenya",
        ExclusionRead(
            exclusions=[
                Exclusion(phrase="except Kenya", items=_items("Kenya")),
                Exclusion(phrase="except Kenya", items=_items(second)),
            ]
        ),
    )
    assert [(stretch.things, bool(stretch.at)) for stretch in reading.left_out] == left_out
