"""Pins what a parsed request's query leaves out (`parsed_fields.parsed_exclusions`): the
parser's negated qualifiers and excluded entities read as the raw-text door reads Gemini's
exclusion read, so the fan-out gets the blanked query and the stretches each part discloses.
Each body is the parser service's reply for the corpus case it is named after."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from dfo_apis.search.models.doors.request import ParsedEntity, ParsedInput, ParsedPart
from dfo_apis.search.scope.sources import SourceScope
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    Catalogue,
    ProvenanceRow,
    SourceRef,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from search.engine.entry.interpreted import InterpretedPart
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.parsed_fields import measure_left_out, parsed_exclusions
from search.engine.entry.question_words import question_words
from search.engine.region.state import CodeRule, PartExclusions
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue


def _read(query: str, *qualifiers: str, entities: list[dict] | None = None, **part: object) -> dict:
    """The parser's reply to `query`, one part on ODA to Kenya unless `part` says otherwise."""
    return {
        "kind": "parsed",
        "raw_query": query,
        "user_message": query,
        "parts": [
            {
                "variable_text": "ODA",
                "entities": entities or [{"text": "Kenya", "role_text": "destination"}],
                "qualifiers": list(qualifiers),
                **part,
            }
        ],
    }


_2022 = {"dates": [{"kind": "point", "start": 2022}]}
_CRS = {"sources": [{"text": "CRS", "polarity": "include"}]}

_READS = {
    "exclusion-oda-kenya-humanitarian": _read(
        "ODA to Kenya excluding humanitarian aid in 2022", "excluding humanitarian aid", **_2022
    ),
    "exclusion-crs-oda-kenya-excluding-loans": _read(
        "CRS data on ODA to Kenya excluding loans", "excluding loans", **_CRS
    ),
    "exclusion-oda-kenya-excluding-loans-from-crs": _read(
        "ODA to Kenya excluding loans, from the CRS", "excluding loans", **_CRS
    ),
    "dataset-education-aid-kenya-excluding-multilateral-donors": _read(
        "education aid to Kenya excluding multilateral donors",
        "excluding multilateral donors",
        variable_text="education aid",
    ),
    "exclusion-oda-africa-except-kenya": _read(
        "ODA to Africa except Kenya in 2022",
        entities=[
            {"text": "Africa", "role_text": "destination"},
            {"text": "Kenya", "role_text": "destination", "excluded": True},
        ],
        **_2022,
    ),
    "exclusion-oda-africa-north-africa": _read(
        "ODA to Africa excluding North Africa in 2022",
        entities=[
            {"text": "Africa", "role_text": "destination"},
            {"text": "North Africa", "role_text": "destination", "excluded": True},
        ],
        **_2022,
    ),
    "exclusion-oda-nigeria-not-world-bank": _read(
        "ODA to Nigeria excluding the World Bank in 2022",
        entities=[
            {"text": "Nigeria", "role_text": "destination"},
            {"text": "World Bank", "role_text": "origin", "excluded": True},
        ],
        **_2022,
    ),
    "exclusion-control-oda-debt-relief-label": _read(
        "official development assistance excluding debt relief to Kenya in 2022",
        "excluding debt relief",
        variable_text="official development assistance",
        **_2022,
    ),
}


def _interpret(case: str, *, query: bool = True) -> InterpretedPart:
    """The one part of `case` as the parsed door reads it, with the case's query or, as a
    resubmit posts it, none."""
    inp = ParsedInput.model_validate(_READS[case])
    (read,) = interpret_parts(
        inp.parts, pointer_prefixes=["/input/parts/0"], query=(inp.raw_query or "") if query else ""
    ).parts
    return read


def _blanked(case: str) -> str:
    """The query of `case` with each admitted stretch blanked (`parsed_exclusions`)."""
    inp = ParsedInput.model_validate(_READS[case])
    return parsed_exclusions(inp.parts, query=inp.raw_query or "").text


def _codes(read: InterpretedPart) -> tuple[str, ...]:
    """The codes the requirements judging `read`'s answers leave out."""
    return tuple(
        code
        for requirement in read.exclusions.requirements
        if isinstance(requirement.rule, CodeRule)
        for code in requirement.rule.codes
    )


def _dropped_warnings(read: InterpretedPart) -> list[str]:
    return [w.message for w in read.warnings if w.code == "query_qualifier_dropped"]


@pytest.mark.parametrize(
    ("case", "text", "stretch", "codes"),
    [
        (
            "exclusion-oda-kenya-humanitarian",
            "ODA to Kenya ; in 2022",
            "excluding humanitarian aid",
            ("CRSPurposeCode700",),
        ),
        (
            "exclusion-crs-oda-kenya-excluding-loans",
            "CRS data on ODA to Kenya ;",
            "excluding loans",
            ("CRSTypeOfFinance400",),
        ),
        (
            "exclusion-oda-kenya-excluding-loans-from-crs",
            "ODA to Kenya ;, from the CRS",
            "excluding loans",
            ("CRSTypeOfFinance400",),
        ),
        (
            "dataset-education-aid-kenya-excluding-multilateral-donors",
            "education aid to Kenya ;",
            "excluding multilateral donors",
            (),
        ),
        ("exclusion-oda-africa-except-kenya", "ODA to Africa ; in 2022", "except Kenya", ()),
        (
            "exclusion-oda-africa-north-africa",
            "ODA to Africa ; in 2022",
            "excluding North Africa",
            (),
        ),
    ],
)
def test_what_the_parse_leaves_out_is_a_stretch_its_part_discloses(
    case: str, text: str, stretch: str, codes: tuple[str, ...]
) -> None:
    """A negated qualifier or an excluded place is blanked from the query and qualifies the
    part as the raw-text door's stretch, with the requirements that judge the answer on it.
    It neither reaches the bind as a phrase nor warns before the answer is judged. Posted
    with no query, as a resubmit posts it, the part leaves out the same things, read from
    its own words (`parsed_fields.part_words`)."""
    read = _interpret(case)
    assert _blanked(case) == text
    assert [s.phrase for s in read.exclusions.stretches] == [stretch]
    assert _codes(read) == codes
    assert read.bind_phrases == ()
    assert _dropped_warnings(read) == []
    resubmitted = _interpret(case, query=False)
    assert [s.things for s in resubmitted.exclusions.stretches] == [
        s.things for s in read.exclusions.stretches
    ]
    assert resubmitted.exclusions.requirements == read.exclusions.requirements
    assert resubmitted.bind_phrases == ()
    assert _dropped_warnings(resubmitted) == []


@pytest.mark.parametrize(
    ("query", "measure", "qualifiers", "left_out"),
    [
        ("everything but humanitarian aid to Kenya", "humanitarian aid", ["everything but"], True),
        ("everything but humanitarian aid to Kenya", "aid", ["humanitarian"], True),
        ("all but humanitarian aid to Kenya", "humanitarian aid", [], True),
        ("aid to Kenya apart from debt relief", "debt relief", [], True),
        ("aid to Kenya aside from the loans", "loans", [], True),
        ("loans rather than grants to Kenya", "grants", [], True),
        ("loans rather than grants to Kenya", "loans", [], False),
        (
            "everything but humanitarian aid to Kenya",
            "aid",
            ["everything but humanitarian aid"],
            False,
        ),
        ("what does Kenya owe, excluding debt relief", "debt", ["excluding debt relief"], False),
        ("excluding China, aid to Africa", "aid", [], False),
        ("which countries received no aid in 2020", "aid", [], False),
        ("countries without aid in 2020", "aid", [], False),
        ("not net ODA to Kenya", "net ODA", ["not net"], False),
    ],
)
def test_a_measure_the_question_leaves_out_is_found(
    query: str, measure: str, qualifiers: list[str], left_out: bool
) -> None:
    assert measure_left_out(question_words(query), measure, qualifiers) is left_out


def test_a_place_left_out_with_no_cue_before_it_is_disclosed() -> None:
    """The name of a country is a label by itself, and no reason to drop it in silence."""
    kenya = ParsedEntity(text="Kenya", role_text="destination", excluded=True)
    part = ParsedPart(variable_text="aid", entities=[kenya])
    read = parsed_exclusions([part], query="aid to Kenya")
    assert read.text == "aid to ;"
    assert [stretch.phrase for stretch in read.per_part[0].stretches] == ["Kenya"]


def test_a_negated_qualifier_a_label_holds_with_the_measure_joins_it() -> None:
    """ "official development assistance excluding debt relief" is DAC2a aid type 250's
    label, so the qualifier is the measure's words and leaves nothing out."""
    read = _interpret("exclusion-control-oda-debt-relief-label")
    assert read.variable_text == "official development assistance excluding debt relief"
    assert read.exclusions.stretches == ()
    assert read.bind_phrases == ()
    assert (
        _blanked("exclusion-control-oda-debt-relief-label")
        == _READS["exclusion-control-oda-debt-relief-label"]["raw_query"]
    )


_WORLD_BANK_LEFT_OUT = {
    "sources": [{"text": "World Bank", "ref": "dc/s/WorldBank", "polarity": "exclude"}]
}


@pytest.mark.parametrize(
    ("read", "phrases"),
    [
        (_READS["exclusion-oda-nigeria-not-world-bank"], ["excluding the World Bank"]),
        (
            _read("ODA to Nigeria excluding the World Bank in 2022", **_WORLD_BANK_LEFT_OUT),
            ["excluding the World Bank"],
        ),
        (
            _read("ODA to Nigeria excluding data from the World Bank", **_WORLD_BANK_LEFT_OUT),
            [],
        ),
    ],
    ids=["as-a-place", "as-a-source", "as-a-publisher"],
)
def test_an_excluded_organisation_leaves_its_source_out(
    bind_catalogue: Callable[[Catalogue], None], read: dict, phrases: list[str]
) -> None:
    """The World Bank, excluded by its bare name, is a source the part's scope leaves out
    and an organisation whose parties a reading may still count, as on the raw-text door,
    whether its reader posts it as a place or as a source. Excluded as a publisher of data, it
    is a source alone. A client that posts the part's restatement with no query reads the same."""
    rows = [
        ProvenanceRow(
            id=f"provenance/{name}",
            data_commons=DFO,
            source=SourceRef(ref=f"dc/s/{publisher.replace(' ', '')}", label=publisher),
            name=name,
            url="https://example.org",
        )
        for name, publisher in [("IDS", "World Bank"), ("CRS", "OECD")]
    ]
    bind_catalogue(FakeCatalogue(provenances={row.id: row for row in rows}))
    posted = ParsedInput.model_validate(read)
    (part,) = interpret_parts(
        posted.parts, pointer_prefixes=["/input/parts/0"], query=posted.raw_query or ""
    ).parts
    scope = part.source_scope
    assert isinstance(scope, SourceScope)
    assert [(m.text, m.polarity) for m in scope.mentions] == [("World Bank", "exclude")]
    assert part.exclusions.stretches == ()
    assert [o.stretch.phrase for o in part.organisation_exclusions] == phrases
    assert _dropped_warnings(part) == []
    assert part.restatement is not None
    (again,) = interpret_parts([part.restatement], pointer_prefixes=["/input/parts/0"]).parts
    assert again.source_scope == scope
    assert again.exclusions == part.exclusions
    assert [o.organisations for o in again.organisation_exclusions] == [
        o.organisations for o in part.organisation_exclusions
    ]


def test_with_no_query_a_negated_qualifier_is_read_from_its_part() -> None:
    """A client posting no query, as a resubmit does, leaves out what its part's negated
    qualifier names, read from the part's own words: "aid excluding loans" judges its
    answer on loans, and the phrase neither reaches the bind nor warns as not applied. It
    qualifies the part that posts it alone: a sibling's answer is judged on nothing."""
    read, sibling = interpret_parts(
        [
            ParsedPart(variable_text="aid", qualifiers=["excluding loans"]),
            ParsedPart(variable_text="aid", entities=[ParsedEntity(text="Ghana")]),
        ],
        pointer_prefixes=["/p/0", "/p/1"],
    ).parts
    assert sibling.exclusions == PartExclusions()
    assert [s.phrase for s in read.exclusions.stretches] == ["excluding loans"]
    assert _codes(read) == ("CRSTypeOfFinance400",)
    assert read.bind_phrases == ()
    assert _dropped_warnings(read) == []
