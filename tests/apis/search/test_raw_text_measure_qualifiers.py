from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from dfo_apis.search.models.request import ParsedPart
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.retrieval.units.departures import (
    measure_not_applied,
    price_basis_not_applied,
    warning_key,
)
from search.engine.entry.dropped_phrases import binds_value_named, narrowing_words
from search.engine.entry.interpreted import (
    ReaderContext,
    Reading,
    _posted_within,
    finished_region,
)
from search.engine.entry.parsed import interpret_parts
from search.engine.region.result import RegionResult

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _ref(dcid: str, label: str | None = None) -> GraphRef:
    return GraphRef(ref=dcid, label=label or dcid)


def _spec(prop: str, *refs: GraphRef, origin: tuple[str, ...] = ()) -> SimpleNamespace:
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
        ("concessional", "dac2bAidType", [_ref("DAC2bAidType296")], False),
        ("multilateral", "dac1AidType", [_ref("DAC1AidType1015")], False),
        ("bilateral", "dac2aAidType", [], False),
    ],
)
def test_a_narrowing_word_is_applied_by_a_bound_value_that_names_it(phrase, prop, refs, applied):
    spec = _spec(prop, *refs)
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
    spec = _spec("dac2aAidType", _ref("DAC2aAidType206"), origin=origin)
    assert binds_value_named(phrase, spec) is applied  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("variable", "words"),
    [
        ("bilateral aid", ("bilateral",)),
        ("imputed multilateral aid", ("multilateral",)),
        ("IDA concessional flows", ("concessional",)),
        ("non-concessional flows", ()),
        ("aid", ()),
    ],
)
def test_a_variable_holds_its_narrowing_words_as_whole_words(variable, words):
    assert narrowing_words(variable) == words


def _answered(
    variable_text: str,
    qualifiers: list[str],
    spec: SimpleNamespace,
    *,
    codes: Sequence[str] = (),
    reader: ReaderContext | None = None,
) -> RegionResult:
    part = ParsedPart(variable_text=variable_text, qualifiers=qualifiers, purpose_codes=[*codes])
    request = interpret_parts([part], pointer_prefixes=["/input/parts/0"], reader=reader)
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
    region = _answered("aid", [phrase], _spec("dac1AidType", _ref("DAC1AidType1015")))
    (warning,) = [w for w in region.warnings if w.code == "query_qualifier_dropped"]
    assert region.departure_facts[warning_key(warning)] == fact


@pytest.mark.parametrize(
    ("population", "refs", "dropped"),
    [
        ("FinancialFlow", [], ["health"]),
        ("FinancialObligation", [], ["health"]),
        ("FinancialFlow", [_ref("CRSPurposeCode120", "Health")], []),
        ("EconomicActivity", [], []),
    ],
)
def test_a_sector_left_unread_warns_on_money_that_has_sectors(population, refs, dropped) -> None:
    spec = _spec("crsPurpose", *refs)
    spec.definition.identity.shape = SimpleNamespace(population_type=population)
    reader = ReaderContext(
        query="", reader="parser", reading=Reading(unread_sectors=(("health",),))
    )
    region = _answered("disbursements", [], spec, reader=reader)
    assert _dropped(region) == [
        f'The requested qualifier "{word}" was not applied.' for word in dropped
    ]


@pytest.mark.parametrize(
    ("bound", "left"), [("110", "111"), ("111", "110")], ids=["wider-bound", "narrower-bound"]
)
def test_a_code_beside_one_within_it_warns_for_the_one_not_shown(bound, left) -> None:
    spec = _spec("crsPurpose", _ref(f"CRSPurposeCode{bound}"))
    region = _answered("aid", [], spec, codes=("110", "111"))
    request = interpret_parts(
        [ParsedPart(variable_text="aid", purpose_codes=["110", "111"])],
        pointer_prefixes=["/input/parts/0"],
    )
    assert list(_posted_within(request.parts[0], region)) == [left]
