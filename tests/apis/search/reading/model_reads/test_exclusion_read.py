"""The raw-text door reads what a query asks to leave out beside extraction, blanks it from every
reader of the query's words, and says so on the answer.

Async calls use `asyncio.run` because the suite has no pytest-asyncio plugin.
"""

from __future__ import annotations

import asyncio
import gc
import time
import unicodedata
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.binding.bind_repair import apply_named_exclusions
from dfo_apis.search.families.shape import ShapeDraft, shape_draft_from
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.reading.matches.stated_scope import intake_key_document, part_scope_intakes
from dfo_apis.search.reading.model_reads.exclusion_read import (
    EXCLUSION_READ_SYSTEM_PROMPT,
    ExcludedItem,
    Exclusion,
    ExclusionRead,
    LeftOut,
    QueryReading,
    SourceRequest,
    admit_exclusions,
)
from dfo_apis.search.reading.model_reads.extract import (
    Extraction,
)
from dfo_apis.search.reading.model_reads.extracted import (
    EXTRACTION_CALLS,
    ExtractedEntity,
)
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.election import vetted_reply
from dfo_apis.search.resolve.election.requirements import excluded_run, judge, met_measure_phrases
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.grounding.state_records import exclusion_requirements
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.clients import llm as clients_llm
from dfo_apis.search.runtime.clients.llm import (
    LLM,
    SecondSamples,
)
from dfo_apis.search.runtime.clients.llm_clients import (
    UNCOUNTED_CALLS,
    Sampled,
    SupportsLLM,
)
from dfo_apis.search.runtime.errors import LLMInfraError, LLMOutputRefused
from dfo_apis.search.runtime.extraction_store import MemoryExtractionStore
from dfo_apis.search.service.entry import extraction_prep, raw_text
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from tests.apis.search.resolve.parts.test_qualifier_suppression_and_provenance import (
    E2E_QUERY,
    e2e_graph,
)
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, offline_resolve
from tests.apis.search.support._index_slots import CRS, IATI, dataset_flow_slot_keys
from tests.apis.search.support._quantity import NO_QUANTITY

pytestmark = [
    pytest.mark.usefixtures(
        "_held_families_read_off_the_loop",
        "_label_reads_inline",
        "_pin_extract_date",
        "_related_reads_inline",
        "_reset_trace_id",
    ),
    pytest.mark.reads_exclusions,
]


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
    """A query whose read admits nothing sends extraction the bytes it sends today."""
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
    extraction reads it; a place an item names alone is what it leaves out."""
    reading = admit_exclusions(query, _read(phrase, left_out=(item,)))

    assert reading.text == text
    assert [s.phrase for s in reading.left_out] == [stretch]


def test_a_read_swallowing_a_trailing_place_compiles_as_the_read_stopping_before_it():
    query = "ODA excluding standard grants from France"
    swallowed = _read(
        "excluding standard grants from France", left_out=("standard grants from France",)
    )
    stopped = _read("excluding standard grants", left_out=("standard grants",))

    assert (
        admit_exclusions(query, swallowed).compiled() == admit_exclusions(query, stopped).compiled()
    )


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


def test_an_item_outside_every_occurrence_of_its_phrase_counts_once():
    """`outside` counts each item the read places outside its phrase once, however often the
    query writes the phrase."""
    query = "ODA excluding data and OOF excluding data from the CRS"
    read = ExclusionRead(
        exclusions=[
            Exclusion(
                phrase="excluding data",
                items=[ExcludedItem(span="CRS", text="CRS", kind="source", publisher=True)],
            )
        ]
    )

    assert admit_exclusions(query, read).outside == 1


def test_requests_naming_different_sources_compile_apart_with_no_source_dictionary():
    """With no source dictionary an item compiles by its English name, so two samples that
    ask for different sources disagree and one asking for the same source agrees."""
    query = "GDP of Kenya according to the IMF"

    def compiled(name: str) -> tuple[object, ...]:
        item = ExcludedItem(span="IMF", text=name, kind="organisation", publisher=True)
        read = ExclusionRead(
            exclusions=[],
            requests=[SourceRequest(phrase="according to the IMF", items=[item])],
        )
        return admit_exclusions(query, read).compiled()

    assert compiled("International Monetary Fund") != compiled("World Bank")
    assert compiled("International Monetary Fund") == compiled("international monetary fund")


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


@dataclass
class _Door:
    """The two calls the door makes, with the speculative parse of `query` under test control.

    `read` answers the reader. A parse of `hold` waits for ever. `order` records each call as
    it starts and `cancelled` each parse cancelled while it ran. `parsed` is set once the
    first extraction's samples have all answered."""

    read: ExclusionRead | Exception
    hold: str | None = None
    parse_error: Exception | None = None
    read_after_parse: bool = False
    calls: list[tuple[str, str]] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    answered: int = 0
    parsing: asyncio.Event = field(default_factory=asyncio.Event)
    parsed: asyncio.Event = field(default_factory=asyncio.Event)

    async def generate_structured(self, *, prompt, system, schema):
        self.calls.append((schema.__name__, prompt))
        if schema is ExclusionRead:
            # The parse starts first in the event loop only when the door starts both.
            await (self.parsed if self.read_after_parse else self.parsing).wait()
            if self.read_after_parse:
                # The extraction compares its samples a loop turn after the last answers.
                await asyncio.sleep(0)
            if isinstance(self.read, Exception):
                raise self.read
            return self.read, {"input_tokens": 5, "output_tokens": 1, "cached_tokens": 0}
        self.parsing.set()
        if prompt == self.hold:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.calls.append(("cancelled", prompt))
                self.cancelled.append(prompt)
                raise
        if self.parse_error is not None:
            raise self.parse_error
        await asyncio.sleep(0)
        self.answered += 1
        if self.answered == EXTRACTION_CALLS:
            self.parsed.set()
        return Extraction(kind="resolution", variables=["ODA"]), {
            "input_tokens": 7,
            "output_tokens": 2,
            "cached_tokens": 0,
        }


def _door_read(query: str, door: _Door) -> extraction_prep._DoorRead:
    async def run() -> extraction_prep._DoorRead:
        return await raw_text._read_and_extract(query, llm=door, deadline=_far())

    return asyncio.run(run())


def _far() -> float:
    """A deadline that ends a door which waits for the reader before it starts the parse."""
    return time.monotonic() + 30


_HIT_QUERY = "ODA to Kenya excluding grants in 2022"
_BLANKED = "ODA to Kenya ; in 2022"


def test_a_hit_parses_the_blanked_text_and_cancels_a_speculative_parse_still_running():
    door = _Door(read=_read("excluding grants"), hold=_HIT_QUERY)

    read = _door_read(_HIT_QUERY, door)

    # Both samples of the speculative parse are cancelled before the parse of the blanked
    # text starts.
    assert door.calls[-4:] == [("cancelled", _HIT_QUERY)] * 2 + [("Extraction", _BLANKED)] * 2
    assert read.reading.text == _BLANKED
    assert read.extract_result.extraction.variables == ["ODA"]
    assert set(read.timing) == {"extract", "exclusion_read"}
    # The cancelled parse sent its two requests and no response reports their tokens.
    assert read.usage == {
        "input_tokens": 24,
        "output_tokens": 6,
        "cached_tokens": 0,
        "uncounted_calls": 2,
    }


def test_a_hit_counts_the_tokens_of_a_speculative_parse_that_finished():
    """The discarded parse cost what it cost: its usage reaches `diagnostics.llm_usage`."""
    read = _door_read(_HIT_QUERY, _Door(read=_read("excluding grants"), read_after_parse=True))

    assert read.reading.text == _BLANKED
    assert read.usage == {"input_tokens": 38, "output_tokens": 10, "cached_tokens": 0}


def test_a_read_kept_unblanked_keeps_the_speculative_parse():
    door = _Door(read=_read("excluding loans"))

    read = _door_read(_HIT_QUERY, door)

    assert (
        sorted(door.calls) == [("ExclusionRead", _HIT_QUERY)] * 2 + [("Extraction", _HIT_QUERY)] * 2
    )
    assert read.reading.left_out == (LeftOut("excluding loans", ("loans",), (), "excluding loans"),)


def test_a_miss_keeps_the_speculative_parse_and_starts_no_second_one():
    door = _Door(read=ExclusionRead(exclusions=[]))

    read = _door_read(_HIT_QUERY, door)

    assert (
        sorted(door.calls) == [("ExclusionRead", _HIT_QUERY)] * 2 + [("Extraction", _HIT_QUERY)] * 2
    )
    assert read.reading.text == _HIT_QUERY
    assert read.extract_result.extraction.variables == ["ODA"]


def test_a_failed_read_fails_the_query_and_cancels_the_speculative_parse():
    door = _Door(read=LLMInfraError("503"), hold=_HIT_QUERY)

    with pytest.raises(LLMInfraError):
        _door_read(_HIT_QUERY, door)

    assert door.cancelled == [_HIT_QUERY] * 2


def test_a_failed_speculative_parse_is_no_failure_of_the_parse_that_counts():
    door = _Door(read=_read("excluding grants"))
    original = door.generate_structured

    async def failing_first(*, prompt, system, schema):
        if schema is Extraction and prompt == _HIT_QUERY:
            door.parsing.set()
            raise LLMInfraError("503")
        return await original(prompt=prompt, system=system, schema=schema)

    door.generate_structured = failing_first  # ty: ignore[invalid-assignment]

    assert _door_read(_HIT_QUERY, door).reading.text == _BLANKED


class _HeldSecondDoor(LLM):
    """Answers the reader after the speculative parse of `_HIT_QUERY` has served its first
    sample, whose second sample (seed 2) waits for ever. Every call reports 5 input and 1
    output token; `cancelled` records each call cancelled while it ran."""

    def __init__(self, cancelled: list[str], first_served: asyncio.Event) -> None:
        super().__init__(seed=1)
        self._cancelled = cancelled
        self._first_served = first_served

    async def generate_structured(self, *, prompt, system, schema):
        usage = {"input_tokens": 5, "output_tokens": 1, "cached_tokens": 0}
        if schema is ExclusionRead:
            await self._first_served.wait()
            # The speculative parse returns a few loop turns after its first sample.
            await asyncio.sleep(0.05)
            return _read("excluding grants"), usage
        if prompt == _HIT_QUERY and self._seed == 2:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self._cancelled.append(prompt)
                raise
        if prompt == _HIT_QUERY:
            self._first_served.set()
        return Extraction(kind="resolution", variables=["ODA"]), usage


def test_a_discarded_speculative_parse_cancels_its_second_sample_and_counts_it_once():
    """A request's door whose read blanks a stretch discards a speculative parse that served
    its first sample. The parse's second sample, still running, is cancelled before the door
    returns, and counts once, as an uncounted call in the door's usage, never in the
    request's second samples."""

    async def run() -> tuple[extraction_prep._DoorRead, list[str], dict | None]:
        cancelled: list[str] = []
        held = SecondSamples()
        door = held.bind(_HeldSecondDoor(cancelled, asyncio.Event()))
        read = await raw_text._read_and_extract(_HIT_QUERY, llm=door, deadline=_far())
        cancelled_by_return = list(cancelled)
        if running := [second.task for second in held._started if not second.task.done()]:
            await asyncio.wait(running)
        await held.aclose()
        return read, cancelled_by_return, held.usage()

    read, cancelled, second_usage = asyncio.run(run())

    assert read.reading.text == _BLANKED
    assert cancelled == [_HIT_QUERY]
    # The read's and the blanked parse's first samples, and the discarded parse's two.
    assert read.usage == {
        "input_tokens": 15,
        "output_tokens": 3,
        "cached_tokens": 0,
        "uncounted_calls": 1,
    }
    # The second samples of the read and of the blanked parse.
    assert second_usage == {"input_tokens": 10, "output_tokens": 2, "cached_tokens": 0}


def test_a_failed_discarded_parse_retrieves_its_finished_second_samples_failure():
    """A speculative parse the door discards after it failed, whose second sample had
    already failed, counts its two calls as uncounted and retrieves the second's failure,
    so asyncio reports no exception left unretrieved."""

    async def failing() -> Sampled[None]:
        raise LLMInfraError("503")

    async def run() -> tuple[dict | None, list[dict]]:
        unretrieved: list[dict] = []
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: unretrieved.append(context)
        )
        samples = SecondSamples()
        second = samples.start(failing, stage="extraction")
        samples.count(second)
        parse = asyncio.create_task(failing())
        await asyncio.wait([second.task, parse])
        usage = await extraction_prep._discarded_usage(cast(Any, parse), samples)
        del samples, second, parse
        gc.collect()
        return usage, unretrieved

    usage, unretrieved = asyncio.run(run())

    assert usage == {UNCOUNTED_CALLS: EXTRACTION_CALLS}
    assert unretrieved == []


_FIRST_TOKENS = {"input_tokens": 7, "output_tokens": 1, "cached_tokens": 0}
_SECOND_TOKENS = {"input_tokens": 5, "output_tokens": 2, "cached_tokens": 0}


def test_a_refused_discarded_parse_counts_the_tokens_its_samples_report():
    """A speculative parse the door discards after its first sample was refused counts the
    tokens the refusal reports, and the tokens of its second sample, which had answered
    and was cancelled before it was judged."""

    async def answered() -> Sampled[str]:
        return Sampled("second", dict(_SECOND_TOKENS), None)

    async def refused() -> None:
        raise LLMOutputRefused("refused", usage=dict(_FIRST_TOKENS))

    async def run() -> dict | None:
        samples = SecondSamples()
        second = samples.start(answered, stage="extraction")
        samples.count(second)
        parse = asyncio.create_task(refused())
        await asyncio.wait([parse])
        await asyncio.sleep(0)
        return await extraction_prep._discarded_usage(cast(Any, parse), samples)

    assert asyncio.run(run()) == {"input_tokens": 12, "output_tokens": 3, "cached_tokens": 0}


def test_a_failed_extraction_on_a_miss_fails_the_query():
    door = _Door(read=ExclusionRead(exclusions=[]), parse_error=LLMInfraError("503"))
    with pytest.raises(LLMInfraError):
        _door_read(_HIT_QUERY, door)


class _UsageMeta:
    prompt_token_count = 11
    candidates_token_count = 22
    cached_content_token_count = 0


class _CountingModels:
    """Answers the reader from `read` and extraction with one variable, recording each prompt
    by the call it answers."""

    def __init__(self, read: ExclusionRead) -> None:
        self.read = read
        self.reader_prompts: list[str] = []
        self.parse_prompts: list[str] = []

    async def generate_content(self, *, model, contents, config):
        if config.system_instruction == EXCLUSION_READ_SYSTEM_PROMPT:
            self.reader_prompts.append(contents)
            text = self.read.model_dump_json()
        else:
            self.parse_prompts.append(contents)
            text = Extraction(kind="resolution", variables=["ODA"]).model_dump_json()
        return SimpleNamespace(text=text, usage_metadata=_UsageMeta())


def _stored_llm(monkeypatch, read: ExclusionRead) -> tuple[LLM, _CountingModels]:
    models = _CountingModels(read)
    monkeypatch.setattr(
        clients_llm, "get_client", lambda: SimpleNamespace(aio=SimpleNamespace(models=models))
    )
    return LLM(extraction_store=MemoryExtractionStore(max_bytes=1024 * 1024)), models


@pytest.mark.parametrize(
    ("read", "parsed"),
    [
        pytest.param(ExclusionRead(exclusions=[]), _HIT_QUERY, id="miss"),
        pytest.param(_read("excluding grants"), _BLANKED, id="hit"),
    ],
)
def test_a_repeated_query_makes_no_reader_call_and_no_speculative_parse(monkeypatch, read, parsed):
    llm, models = _stored_llm(monkeypatch, read)

    async def run() -> tuple[extraction_prep._DoorRead, extraction_prep._DoorRead]:
        first = await raw_text._read_and_extract(_HIT_QUERY, llm=llm, deadline=_far())
        reader_calls, parse_calls = len(models.reader_prompts), len(models.parse_prompts)
        second = await raw_text._read_and_extract(_HIT_QUERY, llm=llm, deadline=_far())
        assert (len(models.reader_prompts), len(models.parse_prompts)) == (
            reader_calls,
            parse_calls,
        )
        return first, second

    first, second = asyncio.run(run())

    assert models.reader_prompts == [_HIT_QUERY] * 2
    assert parsed in models.parse_prompts
    assert second.reading == first.reading
    assert second.timing["exclusion_read"] == 0


def test_a_stored_read_with_no_stored_parse_runs_no_speculative_parse(monkeypatch):
    """The stored read decides the text first, so only the parse that counts runs."""
    llm, models = _stored_llm(monkeypatch, _read("excluding grants"))

    async def run() -> None:
        await raw_text._read_and_extract(_HIT_QUERY, llm=llm, deadline=_far())
        store = llm.extraction_store
        assert isinstance(store, MemoryExtractionStore)
        for key in [key for key, value in store._entries.items() if "variables" in value]:
            del store._entries[key]
        models.parse_prompts.clear()
        await raw_text._read_and_extract(_HIT_QUERY, llm=llm, deadline=_far())

    asyncio.run(run())

    # The two samples of the blanked text, and no parse of the query.
    assert models.parse_prompts == [_BLANKED] * 2


def test_a_failed_read_stores_nothing(monkeypatch):
    llm, models = _stored_llm(monkeypatch, ExclusionRead(exclusions=[]))

    async def failing(*, model, contents, config):
        if config.system_instruction == EXCLUSION_READ_SYSTEM_PROMPT:
            raise RuntimeError("503")
        return await _CountingModels.generate_content(
            models, model=model, contents=contents, config=config
        )

    models.generate_content = failing  # ty: ignore[invalid-assignment]

    async def run() -> None:
        with pytest.raises(LLMInfraError):
            await raw_text._read_and_extract(_HIT_QUERY, llm=llm, deadline=_far())

    asyncio.run(run())

    store = llm.extraction_store
    assert isinstance(store, MemoryExtractionStore)
    assert not any("exclusions" in value for value in store._entries.values())


_STRETCH = "excluding humanitarian aid"


class _ScriptedLLM:
    """Answers the reader from `read`, extraction with `_E2E_QUERY` and no other reading, and
    bind with no CRS binding, recording each prompt each call took."""

    def __init__(
        self,
        read: ExclusionRead,
        *,
        kind: str = "resolution",
        variables: tuple[str, ...] = (E2E_QUERY,),
    ) -> None:
        self._read = read
        self._kind = kind
        self._variables = list(variables)
        self.prompts: dict[str, list[str]] = {}

    async def generate_structured(self, *, prompt, system, schema):
        self.prompts.setdefault(schema.__name__, []).append(prompt)
        if schema is ExclusionRead:
            return self._read, None
        if schema.__name__ == "Extraction":
            return Extraction(
                kind=self._kind,
                variables=self._variables,
                entities=[ExtractedEntity(text="Kenya")],
            ), None
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, also_plausible=[]), None


def _resolve(query: str, llm: _ScriptedLLM):
    return offline_resolve(
        make_request(query),
        graph=e2e_graph(),
        llm=llm,
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )


def test_an_answer_with_a_stretch_left_out_equals_the_query_without_it_and_says_so():
    """The relation every exclusion row holds to the same query with the stretch deleted: one
    answer, the phrase quoted, nothing claiming the measure leaves it out."""
    query = f"{E2E_QUERY} to Kenya {_STRETCH}"
    llm = _ScriptedLLM(_read(_STRETCH))

    answered = _resolve(query, llm)
    plain = _resolve(f"{E2E_QUERY} to Kenya", _ScriptedLLM(ExclusionRead(exclusions=[])))

    assert llm.prompts["Extraction"][-1] == f"{E2E_QUERY} to Kenya ;"
    assert not any(_STRETCH in prompt for prompt in llm.prompts["_UniversalBindOutput"])
    assert answered.query_echo.raw_query == query
    assert answered.parts[0].spec.definition.spec_id == plain.parts[0].spec.definition.spec_id
    part = answered.parts[0]
    assert [
        (d.code, d.asked, d.text) for d in part.departures if d.code == "measure_not_applied"
    ] == [
        (
            "measure_not_applied",
            _STRETCH,
            f'You asked for "{_STRETCH}". The search did not apply it.',
        )
    ]
    assert [
        w.message for w in answered.diagnostics.warnings if w.code == QUERY_QUALIFIER_DROPPED
    ] == [f'The requested qualifier "{_STRETCH}" was not applied.']
    assert "without it" not in answered.rendered_sentence


@pytest.mark.parametrize(
    ("value", "met"),
    [
        pytest.param("CRSTypeOfFinance110", True, id="the-answer-binds-it"),
        pytest.param("CRSTypeOfFinance421", False, id="the-answer-binds-another"),
    ],
)
def test_a_stretch_binding_repair_bound_is_met_by_an_answer_binding_it(monkeypatch, value, met):
    """The route "without IMF credit" takes: repair of the elected shape's bindings reads the
    part's stretches, and the value it bound is judged on the served answer, which leaves the
    stretch out only when it still binds that value."""
    seen = []

    def bind_it(bindings, shape, *, exclusions, pinned_properties):
        seen.extend(stretch.phrase for stretch in exclusions)
        return list(bindings), ((_STRETCH, "crsTypeOfFinance", value),)

    monkeypatch.setattr(vetted_reply, "apply_named_exclusions", bind_it)

    answered = _resolve(f"{E2E_QUERY} to Kenya {_STRETCH}", _ScriptedLLM(_read(_STRETCH)))

    assert seen == [_STRETCH]
    warned = QUERY_QUALIFIER_DROPPED in [w.code for w in answered.diagnostics.warnings]
    departed = "measure_not_applied" in [d.code for d in answered.parts[0].departures]
    assert (warned, departed) == (not met, not met)


def test_the_read_has_its_own_step_on_the_envelope_and_on_no_part():
    answered = _resolve(f"{E2E_QUERY} to Kenya", _ScriptedLLM(ExclusionRead(exclusions=[])))

    assert {"extract", "exclusion_read"} <= set(answered.diagnostics.timing_ms.by_step)
    assert "exclusion_read" not in answered.parts[0].timing_ms.by_step


@pytest.mark.parametrize(
    ("kind", "answer"),
    [
        pytest.param("catalogue", "catalogue", id="catalogue"),
        pytest.param("out_of_scope", "declined", id="out-of-scope"),
        pytest.param("requires_analysis", "declined", id="requires-analysis"),
    ],
)
def test_a_disposition_keeps_its_answer_and_discloses_the_stretch(kind, answer):
    """A question the blanked text reads as a catalogue, out-of-scope or requires-analysis
    one answers so, and says which words it did not apply."""
    query = "which datasets cover aid to Kenya, excluding the humanitarian ones"
    phrase = "excluding the humanitarian ones"

    response = _resolve(query, _ScriptedLLM(_read(phrase), kind=kind, variables=()))

    assert response.kind == answer
    assert [
        w.message for w in response.diagnostics.warnings if w.code == QUERY_QUALIFIER_DROPPED
    ] == [f'The requested qualifier "{phrase}" was not applied.']


def test_a_query_with_nothing_left_out_sends_extraction_its_own_bytes():
    query = f"{E2E_QUERY} to Kenya"
    llm = _ScriptedLLM(ExclusionRead(exclusions=[]))

    _resolve(query, llm)

    assert llm.prompts["Extraction"] == [query] * 2
    assert llm.prompts["ExclusionRead"] == [query] * 2


_NETTING = "nettingBasis"


def _shape(*properties: str) -> ShapeDraft:
    return shape_draft_from(
        shape_id="flow",
        label="flow",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        constraint_props=list(properties),
        prop_labels=dict.fromkeys(properties, "slot"),
        prop_observed_values={prop: ["Gross", "Net"] for prop in properties},
        sv_arc_facts={},
        slot_taxonomy={f"how:{prop}": ["Gross", "Net"] for prop in properties},
        place_available=True,
        value_labels=None,
        recalled=False,
    )


def _bound(*values: str) -> list[SlotBindingDraft]:
    return [
        SlotBindingDraft(
            axis="how",
            property_dcid=_NETTING,
            kind="value" if values else "unbound",
            value_dcids=list(values),
        )
    ]


@pytest.mark.parametrize(
    ("shape", "bindings", "met"),
    [
        pytest.param(_shape(_NETTING), _bound("Gross"), True, id="binds-the-other-reading"),
        pytest.param(_shape(_NETTING), _bound("Net"), False, id="binds-what-was-left-out"),
        pytest.param(_shape(_NETTING), _bound(), False, id="leaves-the-property-open"),
        pytest.param(_shape(), [], False, id="shape-lacks-the-property"),
    ],
)
def test_a_measure_axis_exclusion_is_met_only_by_an_answer_that_leaves_it_out(shape, bindings, met):
    """ "gross ODA, not net" answers gross and says nothing more. An answer that leaves "net"
    unmet still answers: it names no trace term and no refusal, and the door discloses it."""
    exclusion = LeftOut(phrase="not net", things=("net",), at=(0,), shown="not net")
    (requirements,) = exclusion_requirements([[exclusion]], variables=["ODA"])

    judgement = judge(requirements, [(shape, bindings)])

    assert judgement.met_exclusions() == ({"not net"} if met else frozenset())
    assert judgement.terms(0) == ()
    assert judgement.departures() == ()


@pytest.mark.parametrize(
    ("phrase", "things", "variable"),
    [
        pytest.param(
            "excluding imputed multilateral aid",
            ("imputed", "multilateral", "aid"),
            "ODA",
            id="no-partition",
        ),
        pytest.param("not net fragile", ("net", "fragile"), "ODA", id="a-word-no-code-names"),
        pytest.param("sin ayuda humanitaria", ("ayuda", "humanitaria"), "ODA", id="no-code-at-all"),
        pytest.param("not net", (), "ODA", id="names-no-thing"),
    ],
)
def test_an_exclusion_an_answer_cannot_be_shown_to_meet_gives_no_requirement(
    phrase, things, variable
):
    """Binding one DAC2a aid type says nothing of another it counts, so the phrase stays
    disclosed whatever the answer binds."""
    exclusion = LeftOut(phrase=phrase, things=things, at=(0,), shown=phrase)
    assert exclusion_requirements([[exclusion]], variables=[variable]) == [()]


def _named_state(shape: ShapeDraft) -> ResolveState:
    state = ResolveState(
        variable="external debt",
        entities=[],
        date_request=None,
        detect_query="external debt",
        role_query="external debt",
        pac=True,
        graph=cast(EngineGraphClient, None),
        resolver=cast(EntityResolver, None),
        admission=cast(Admission, None),
        llm=cast(SupportsLLM, None),
        sdmx=cast(EngineSdmxClient, None),
        deadline=None,
        pre_resolved=None,
        variable_index=0,
        emit=None,
        include_option_coverage=False,
        stream_slot_options=False,
        include_observations=False,
        stream_observations=False,
        unit_text=None,
        materialise_graph=None,
        materialise_sdmx=None,
        timing={},
        warnings=[],
        coverage=empty_coverage_snapshot(),
    )
    state.shape_draft = shape
    state.require_named_exclusion("without IMF credit", property_dcid=_NETTING, value="Gross")
    return state


@pytest.mark.parametrize(
    ("bindings", "met"),
    [
        pytest.param(_bound("Gross"), True, id="binds-the-repaired-value"),
        pytest.param(_bound("Net"), False, id="binds-another"),
        pytest.param(_bound(), False, id="never-bound-it"),
    ],
)
def test_a_value_repair_bound_is_judged_on_each_served_answer(bindings, met):
    """Only an answer that still binds the value binding repair bound leaves its stretch out.
    The requirement departs and refuses nothing."""
    state = _named_state(_shape(_NETTING))

    judgement = judge(state.requirements, [(_shape(_NETTING), bindings)])

    assert judgement.met_exclusions() == ({"without IMF credit"} if met else frozenset())
    assert (judgement.terms(0), judgement.departures()) == ((), ())


def test_unbinding_a_repaired_value_drops_what_it_left_out():
    state = _named_state(_shape(_NETTING))

    state.forget_bound({_NETTING})

    assert state.requirements == ()


def _gdp_shape(qualifier: str | None) -> ShapeDraft:
    return shape_draft_from(
        shape_id=f"gdp_{qualifier}",
        label="GDP",
        pop_type_dcid="EconomicActivity",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=qualifier,
        meas_denom_dcid=None,
        constraint_props=[],
        prop_labels={},
        prop_observed_values={},
        sv_arc_facts={},
        slot_taxonomy={},
        place_available=True,
        value_labels=None,
        recalled=False,
    )


@pytest.mark.parametrize(
    ("qualifier", "served", "met"),
    [
        pytest.param("Nominal", None, True, id="current-prices"),
        pytest.param("RealValue", None, False, id="constant-prices"),
        pytest.param(None, None, False, id="states-no-price-basis"),
        pytest.param(None, "current", True, id="served-at-current-prices"),
        pytest.param(None, "constant", False, id="served-at-constant-prices"),
    ],
)
def test_a_shape_axis_exclusion_is_met_by_an_answer_that_does_not_read_it(qualifier, served, met):
    """ "GDP of Kenya not in constant prices" answered in current prices leaves the phrase out:
    the shape or the unit request it is served under states the price basis. A shape that
    states none, served under no unit request, sums over it, so it leaves nothing out and the
    part discloses the phrase."""
    exclusion = LeftOut(
        phrase="not in constant prices",
        things=("constant", "prices"),
        at=(0,),
        shown="not in constant prices",
    )
    (requirements,) = exclusion_requirements([[exclusion]], variables=["GDP"])

    judgement = judge(requirements, [(_gdp_shape(qualifier), [])], served=[served])

    assert judgement.met_exclusions() == ({"not in constant prices"} if met else frozenset())
    assert met_measure_phrases(judgement) == judgement.met_exclusions()
    assert (judgement.terms(0), judgement.departures()) == ((), ())


_MODALITY, _PURPOSE = "crsCooperationModality", "crsPurpose"


def _crs_shape(*properties: str) -> ShapeDraft:
    return shape_draft_from(
        shape_id="crs",
        label="CRS",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        constraint_props=list(properties),
        prop_labels=dict.fromkeys(properties, "slot"),
        prop_observed_values={},
        sv_arc_facts={},
        slot_taxonomy={},
        place_available=True,
        value_labels=None,
        recalled=False,
    )


def _crs_bound(**values: str) -> list[SlotBindingDraft]:
    return [
        SlotBindingDraft(axis="how", property_dcid=prop, kind="value", value_dcids=[value])
        for prop, value in values.items()
    ]


@pytest.mark.parametrize(
    ("shape", "bindings", "met"),
    [
        pytest.param(
            _crs_shape(_MODALITY, _PURPOSE),
            _crs_bound(
                crsCooperationModality="CRSCooperationModalityB01", crsPurpose="CRSPurposeCode110"
            ),
            True,
            id="leaves-out-both-systems",
        ),
        pytest.param(
            _crs_shape(_PURPOSE),
            _crs_bound(crsPurpose="CRSPurposeCode110"),
            False,
            id="sums-over-the-absent-system",
        ),
        pytest.param(
            _crs_shape(_MODALITY, _PURPOSE),
            _crs_bound(crsPurpose="CRSPurposeCode110"),
            False,
            id="leaves-one-system-open",
        ),
    ],
)
def test_a_run_naming_two_systems_is_left_out_only_on_every_property(shape, bindings, met):
    """ "budget support" is a modality and a purpose. An answer summing over the modality
    counts budget support there, so only one leaving it out on both leaves the phrase out."""
    exclusion = LeftOut(
        phrase="excluding budget support",
        things=("budget support",),
        at=(0,),
        shown="excluding budget support",
    )
    (requirements,) = exclusion_requirements([[exclusion]], variables=["ODA"])

    judgement = judge(requirements, [(shape, bindings)])

    assert judgement.met_exclusions() == ({"excluding budget support"} if met else frozenset())


@pytest.mark.parametrize(
    ("dataset", "met"),
    [
        pytest.param(CRS, False, id="crs-answer-reads-no-police"),
        pytest.param(IATI, True, id="iati-answer-leaves-police-out"),
    ],
)
def test_a_run_naming_only_codes_the_answers_rows_lack_is_not_left_out(dataset, met):
    """ "police" names `CRSPurposeCode15132`, which only IATI rows hold. A CRS answer binding
    education reads no police, so it cannot show the police left out, as a word naming no
    code shows nothing; an IATI answer binding education leaves the police out."""
    exclusion = LeftOut(
        phrase="excluding police", things=("police",), at=(0,), shown="excluding police"
    )
    (requirements,) = exclusion_requirements([[exclusion]], variables=["ODA"])
    shape = replace(
        _crs_shape(), meas_qual_dcid="Nominal", slot_keys=dataset_flow_slot_keys(dataset)
    )

    judgement = judge(requirements, [(shape, _crs_bound(crsPurpose="CRSPurposeCode110"))])

    assert judgement.met_exclusions() == ({"excluding police"} if met else frozenset())


def test_a_run_of_codes_the_answers_rows_hold_is_judged_beside_one_they_lack():
    """ "police" names `CRSPurposeCode15132`, which only IATI rows hold, and "education"
    `CRSPurposeCode110`. A CRS answer binding education is outside the police run and
    leaves the education run unmet."""
    phrase = "excluding education and police"
    exclusion = LeftOut(phrase=phrase, things=("education", "police"), at=(0,), shown=phrase)
    (requirements,) = exclusion_requirements([[exclusion]], variables=["ODA"])
    shape = replace(_crs_shape(), meas_qual_dcid="Nominal", slot_keys=dataset_flow_slot_keys(CRS))

    judgement = judge(requirements, [(shape, _crs_bound(crsPurpose="CRSPurposeCode110"))])

    (outcomes,) = judgement.outcomes
    assert {
        (excluded_run(requirement.rule), outcome)
        for requirement, outcome in zip(requirements, outcomes, strict=True)
    } == {("education", "unmet"), ("police", "outside")}


@pytest.mark.parametrize(
    ("met", "part", "envelope"),
    [
        pytest.param((False, False), [[], ["w"]], ["w"], id="only-the-part-it-qualifies"),
        pytest.param((False, True), [[], []], [], id="that-part-leaves-it-out"),
    ],
)
def test_a_stretch_warns_only_on_the_parts_it_qualifies(met, part, envelope):
    """ "ODA to Kenya and GDP of Kenya excluding humanitarian aid" qualifies GDP: the ODA part
    states nothing of it, and the GDP part warns unless its answer leaves it out."""
    stretch = LeftOut(
        "excluding humanitarian aid", ("humanitarian aid",), (30,), "excluding humanitarian aid"
    )
    prep = SimpleNamespace(
        exclusion_warnings=("w",), exclusions=(stretch,), exclusion_targets=((1,),)
    )
    regions = [
        SimpleNamespace(
            specs=("spec",), met_exclusions={stretch.phrase} if left_out else frozenset()
        )
        for left_out in met
    ]

    def unmet(regions, *, parts):
        return [
            w
            for w, _ in extraction_prep._ExtractionPrep._unmet_exclusions(
                prep, regions, parts=parts
            )
        ]

    assert [unmet([region], parts=[i]) for i, region in enumerate(regions)] == part
    assert unmet(regions, parts=range(2)) == envelope
