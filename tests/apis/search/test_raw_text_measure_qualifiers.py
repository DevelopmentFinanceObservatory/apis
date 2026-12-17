"""A word narrowing one measure is judged on its own part, and applied when the part's answer
binds a value it names, on the raw-text door and the parsed door alike
(`entry.dropped_phrases`)."""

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
from search.engine.entry.parsed import interpret_parts
from search.engine.entry.raw_text import _held_by_one
from search.engine.region.result import RegionResult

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


@pytest.mark.parametrize(
    ("phrase", "narrowing", "held"),
    [
        ("bilateral", [("bilateral",), ()], True),
        ("Bilateral", [(), ("bilateral",)], True),
        # Two variables hold it, so it stays with the request.
        ("multilateral", [("multilateral",), ("multilateral",)], False),
        ("across all flows", [("bilateral",), ()], False),
    ],
)
def test_a_dropped_narrowing_word_moves_to_the_one_variable_holding_it(phrase, narrowing, held):
    assert _held_by_one(phrase, narrowing) is held


def _answered(variable_text: str, qualifiers: list[str], spec: SimpleNamespace) -> RegionResult:
    """The parsed door's part for `variable_text` with `qualifiers`, as interpreted onto a
    definite answer with `spec`, a stand-in carrying the fields the judgments read."""
    part = ParsedPart(variable_text=variable_text, qualifiers=qualifiers)
    reading = interpret_parts([part], pointer_prefixes=["/input/parts/0"])
    region = RegionResult(
        variable_text=variable_text,
        status="definite",
        specs=(spec,),  # ty: ignore[invalid-argument-type]
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
        earliest_index=0,
    )
    return reading.interpreted(region, 0)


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
    qualifier, as on the raw-text door."""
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
    basis as a unit not applied, under its warning, as on the raw-text door."""
    region = _answered("aid", [phrase], _spec("dac1AidType", _ref("DAC1AidType1015")))
    (warning,) = [w for w in region.warnings if w.code == "query_qualifier_dropped"]
    assert region.departure_facts[warning_key(warning)] == fact
