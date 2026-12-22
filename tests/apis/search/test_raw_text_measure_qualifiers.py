"""The words of a question its answer leaves unapplied: a word narrowing one measure, judged
on its own part and applied when the answer binds a value it names (`entry.dropped_phrases`),
and a role word naming a set of places the answering series does not record."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dfo_apis.search.models.doors.request import ParsedPart
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.retrieval.units.departures import (
    measure_not_applied,
    price_basis_not_applied,
    warning_key,
)
from search.engine.entry.dropped_phrases import binds_value_named, narrowing_words
from search.engine.entry.interpreted import ReaderContext, finished_region, named_role_sets
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.parser_parts import read_parser_query
from search.engine.region.result import RegionResult, with_dropped_open_roles

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _ref(dcid: str, label: str | None = None) -> GraphRef:
    """A bound value whose graph label is `label`, else its dcid, which names no word."""
    return GraphRef(ref=dcid, label=label or dcid)


def _spec(prop: str, *refs: GraphRef, origin: tuple[str, ...] = ()) -> SimpleNamespace:
    """The part of a Spec `binds_value_named` reads: the values its trace binds per slot,
    and the places its identity binds on each role."""
    slot = SimpleNamespace(key=SimpleNamespace(property=_ref(prop)), refs=list(refs))
    identity = SimpleNamespace(entities={"origin": list(origin)} if origin else {}, facets={})
    return SimpleNamespace(
        resolved=SimpleNamespace(trace=SimpleNamespace(slot_filters=[slot])),
        definition=SimpleNamespace(identity=identity),
    )


@pytest.mark.parametrize(
    ("phrase", "prop", "refs", "applied"),
    [
        ("bilateral", "dac1AidType", [_ref("DAC1AidType1015")], True),
        (
            "Bilateral",
            "dac2aAidType",
            [_ref("DAC2aAidType206"), _ref("DAC1AidType1015")],
            True,
        ),
        ("imputed multilateral", "dac2aAidType", [_ref("DAC2aAidType106")], True),
        (
            "bilateral",
            "idsCreditorType",
            [_ref("IDSCreditorTypeBLAT", "Bilateral")],
            True,
        ),
        ("bilateral", "dac2aAidType", [_ref("DAC2aAidType206")], False),
        # "Official non-concessional flow" is the opposite of what was asked.
        ("concessional", "dac2bAidType", [_ref("DAC2bAidType296")], False),
        ("multilateral", "dac1AidType", [_ref("DAC1AidType1015")], False),
        ("bilateral", "dac2aAidType", [], False),
    ],
)
def test_a_narrowing_word_is_applied_by_a_bound_value_that_names_it(phrase, prop, refs, applied):
    """The words must run whole in one name of a bound value, its graph label or a code's
    label or synonym: DAC2a "official development assistance" names no "bilateral", DAC1
    "bilateral ODA" no "multilateral", and DAC2b "official non-concessional flow" no
    "concessional"."""
    spec = _spec(prop, *refs)
    # A stand-in for the Spec, which carries far more than the slot filters read here.
    assert binds_value_named(phrase, spec) is applied  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("phrase", "origin", "applied"),
    [
        ("multilateral", ("DACMultilaterals",), True),
        ("multilateral", ("country/FRA",), False),
        ("bilateral", ("DACMultilaterals",), False),
    ],
)
def test_a_narrowing_word_is_applied_by_the_party_a_dataset_declares_it_names(
    phrase, origin, applied
):
    """DAC2a declares that "multilateral" names `DACMultilaterals` as provider, so an answer
    from that provider applies the word."""
    spec = _spec("dac2aAidType", _ref("DAC2aAidType206"), origin=origin)
    # A stand-in for the Spec, which carries far more than the fields read here.
    assert binds_value_named(phrase, spec) is applied  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("variable", "words"),
    [
        ("bilateral aid", ("bilateral",)),
        ("imputed multilateral aid", ("multilateral",)),
        ("IDA concessional flows", ("concessional",)),
        # A hyphenated word is one token, so it holds no "concessional".
        ("non-concessional flows", ()),
        ("aid", ()),
    ],
)
def test_a_variable_holds_its_narrowing_words_as_whole_words(variable, words):
    assert narrowing_words(variable) == words


def _answered(variable_text: str, qualifiers: list[str], spec: SimpleNamespace) -> RegionResult:
    """The parsed door's part for `variable_text` with `qualifiers`, as interpreted onto a
    definite answer with `spec`, a stand-in carrying the fields the judgments read."""
    part = ParsedPart(variable_text=variable_text, qualifiers=qualifiers)
    request = interpret_parts([part], pointer_prefixes=["/input/parts/0"])
    region = RegionResult(
        variable_text=variable_text,
        status="definite",
        specs=(spec,),  # ty: ignore[invalid-argument-type]
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
        earliest_index=0,
    )
    return finished_region(region, request.parts[0], request=request)


def _dropped(region: RegionResult) -> list[str]:
    return [w.message for w in region.warnings if w.code == "query_qualifier_dropped"]


@pytest.mark.parametrize(
    ("variable", "qualifiers", "refs", "dropped"),
    [
        ("bilateral aid", [], [_ref("DAC1AidType1015")], []),
        ("bilateral aid", [], [_ref("DAC2aAidType206")], ["bilateral"]),
        ("aid", ["bilateral"], [_ref("IDSCreditorTypeBLAT", "Bilateral")], []),
        ("aid", ["bilateral"], [_ref("DAC2aAidType206")], ["bilateral"]),
    ],
    ids=["measure-word-bound", "measure-word-unapplied", "qualifier-bound", "qualifier-unapplied"],
)
def test_the_parsed_door_judges_a_narrowing_word_by_the_values_its_answer_binds(
    variable, qualifiers, refs, dropped
) -> None:
    """A narrowing word in the measure warns when the answer does not apply it, and a
    narrowing word the answer binds a value for warns for neither the measure nor a posted
    qualifier."""
    region = _answered(variable, qualifiers, _spec("dac1AidType", *refs))
    assert _dropped(region) == [
        f'The requested qualifier "{word}" was not applied.' for word in dropped
    ]


@pytest.mark.parametrize(
    ("phrase", "fact"),
    [
        ("fragile states", measure_not_applied(asked="fragile states", property_dcid=None)),
        (
            "constant 2022 dollars",
            price_basis_not_applied(asked="constant 2022 dollars", shown=None),
        ),
    ],
    ids=["request", "price-basis"],
)
def test_a_dropped_phrase_on_the_parsed_door_departs_for_what_it_asks(phrase, fact) -> None:
    """A dropped phrase naming a request departs as a measure not applied, and a price
    basis as a unit not applied, under its warning."""
    region = _answered("aid", [phrase], _spec("dac1AidType", _ref("DAC1AidType1015")))
    (warning,) = [w for w in region.warnings if w.code == "query_qualifier_dropped"]
    assert region.departure_facts[warning_key(warning)] == fact


_COUNTRY_SERIES = ("observationAbout",)
_AID_SERIES = ("financingProvider", "financingRecipient")


def _role_words(
    query: str,
    *parts: ParsedPart,
    roles: tuple[str, ...] = _COUNTRY_SERIES,
    places: dict[str, list[str]] | None = None,
    unplaced: tuple[str, ...] = (),
) -> list[str | None]:
    """The role words the last of `parts`, which a reader read from `query`, says its answer
    did not apply: a definite answer whose series declares `roles` and which binds `places`."""
    reading = read_parser_query(parts, query=query)
    request = interpret_parts(
        reading.parts,
        pointer_prefixes=[f"/input/parts/{i}" for i in range(len(parts))],
        query=query,
        reader=ReaderContext(
            query=query, reader="parser", unclaimed=reading.unclaimed, unplaced=unplaced
        ),
    )
    spec = _spec("dac1AidType")
    spec.definition.identity.entities = places or {}
    region = RegionResult(
        variable_text=parts[-1].variable_text,
        status="definite",
        specs=(spec,),  # ty: ignore[invalid-argument-type]
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
        answered_roles=roles,
    )
    part = request.parts[-1]
    finished = with_dropped_open_roles(
        region, part.open_axes, named=named_role_sets(part, request=request)
    )
    return [f.asked for f in finished.departure_facts.values() if f.no_side is not None]


_GDP = ParsedPart(variable_text="GDP")
_GDP_BY_ORIGIN = ParsedPart(variable_text="GDP", open_roles=["origin"])


@pytest.mark.parametrize(
    ("query", "part", "word"),
    [
        ("every donor's GDP", _GDP_BY_ORIGIN, "donor"),
        ("GDP by donor", _GDP_BY_ORIGIN, "donor"),
        ("GDP of each donor", _GDP, "donor"),
        ("donors\u2019 GDP", _GDP, "donor"),
        ("recipients' GDP", _GDP, "recipient"),
        ("GDP des donateurs", _GDP, "donateur"),
        (
            "top 10 donors GDP",
            ParsedPart(variable_text="GDP", qualifiers=["top 10 donors"]),
            "donor",
        ),
    ],
)
def test_a_role_word_on_a_series_without_roles_is_stated_as_not_applied(query, part, word):
    """The answer covers every country whether or not the reading kept the role, so each form
    says so."""
    assert _role_words(query, part) == [word]


def test_a_role_set_that_joined_the_measure_is_stated_as_not_applied():
    part = ParsedPart(variable_text="GDP of recipient countries")
    words = _role_words("GDP of recipient countries", part, unplaced=("recipient countries",))
    assert words == ["recipient"]


@pytest.mark.parametrize(
    ("query", "answer"),
    [
        ("GDP by country", {}),
        ("GDP by donor", {"roles": _AID_SERIES}),
        ("GDP excluding Creditor Reporting System", {}),
        ("GDP by country of origin", {}),
        ("which sources cover GDP", {}),
    ],
    ids=["no-role", "role-declared", "source-name", "side-word", "source-word"],
)
def test_no_role_word_is_stated_where_none_was_left_out(query, answer):
    assert _role_words(query, _GDP, **answer) == []


def test_a_role_word_belongs_to_the_part_that_opens_its_side():
    """ "by donor" splits the aid, so the GDP beside it does not state it."""
    aid = ParsedPart(variable_text="ODA", open_roles=["origin"])
    assert _role_words("ODA by donor and GDP by country", aid, _GDP) == []
    assert _role_words("GDP and ODA by donor", _GDP, aid) == ["donor"]
