"""The words of a question its answer leaves unapplied: a word narrowing one measure, judged
on its own part and applied when the answer binds a value it names (`entry.dropped_phrases`),
and a role word naming a set of places the answering series does not record."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from dfo_apis.search.models.doors.request import Operation, ParsedEntity, ParsedPart
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.retrieval.units.departures import (
    measure_not_applied,
    price_basis_not_applied,
    warning_key,
)
from search.engine.entry.dropped_phrases import binds_value_named, narrowing_words
from search.engine.entry.interpreted import ReaderContext, finished_region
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
_KENYA = {"observationAbout": ["country/KEN"]}


def _notes(
    query: str,
    *parts: ParsedPart,
    roles: tuple[str, ...] = _COUNTRY_SERIES,
    places: dict[str, list[str]] | None = None,
) -> list[list[tuple[str, ...]]]:
    """The sets of places each of `parts`, which a reader read from `query`, says its answer
    does not mark: a definite answer whose series declares `roles` and which binds `places`."""
    reading = read_parser_query(parts, query=query)
    request = interpret_parts(
        reading.parts,
        pointer_prefixes=[f"/input/parts/{i}" for i in range(len(parts))],
        query=query,
        reader=ReaderContext(query=query, reader="parser", unclaimed=reading.unclaimed),
    )
    spec = _spec("dac1AidType")
    spec.definition.identity.entities = places or {}
    region = RegionResult(
        variable_text="GDP",
        status="definite",
        specs=(spec,),  # ty: ignore[invalid-argument-type]
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
        answered_roles=roles,
    )
    finished = [
        with_dropped_open_roles(region, part.open_axes, named=part.role_sets, posted=False)
        for part in request.parts
    ]
    return [[f.parties for f in f.departure_facts.values() if f.parties] for f in finished]


def _part(measure: str, *places: str, **fields: Any) -> ParsedPart:
    entities = [ParsedEntity(text=place) for place in places]
    return ParsedPart(variable_text=measure, entities=entities or None, **fields)


_GDP, _POPULATION = _part("GDP"), _part("population")


@pytest.mark.parametrize(
    ("query", "part", "parties"),
    [
        ("every donor's GDP", _part("GDP", open_roles=["origin"]), ["donors"]),
        ("GDP by donor", _part("GDP", open_roles=["origin"]), ["donors"]),
        ("GDP of each donor", _GDP, ["donors"]),
        ("donors\u2019 GDP", _GDP, ["donors"]),
        ("show me each donor country's GDP please", _GDP, ["donors"]),
        ("each recipient nation's GDP", _GDP, ["recipients"]),
        ("GDP of all donor economies", _GDP, ["donors"]),
        ("every donor's total population", _POPULATION, ["donors"]),
        ("top 10 donors by GDP", _GDP, ["donors"]),
        ("GDP by donor please", _GDP, ["donors"]),
        ("GDP by donor", _part("GDP", breakdowns=["donor"]), ["donors"]),
        ("GDP of each donor country", _part("GDP of each donor country"), ["donors"]),
        ("GDP of donor countries", _GDP, ["donors"]),
        ("GDP in 2020 of donor countries", _part("GDP", time_text="in 2020"), ["donors"]),
        ("GDP per capita in donor countries", _part("GDP per capita"), ["donors"]),
        ("GDP of donor countries", _part("GDP of donor countries"), ["donors"]),
        ("GDP of the donor nations in 2020", _part("GDP", time_text="in 2020"), ["donors"]),
        ("population in recipient economies", _POPULATION, ["recipients"]),
        ("PIB de los países donantes", _part("PIB"), ["donantes"]),
        ("GDP by recipient per year", _GDP, ["recipients"]),
        ("population by recipient and year", _POPULATION, ["recipients"]),
        ("population by year and recipient", _POPULATION, ["recipients"]),
        ("population by recipient sorted by size", _POPULATION, ["recipients"]),
        ("population by donor and recipient", _POPULATION, ["donors", "recipients"]),
        ("government debt of each borrower", _part("government debt"), ["borrowers"]),
        ("GDP per borrower country", _GDP, ["borrowers"]),
        ("GDP broken down by donor", _GDP, ["donors"]),
        ("GDP of Kenya by donor", _part("GDP", "Kenya"), ["donors"]),
        ("PIB por cada donante en 2020", _part("PIB"), ["donantes"]),
        ("PIB de cada acreedor", _part("PIB"), ["acreedores"]),
        ("PIB par pays donateur et par année", _part("PIB"), ["donateurs"]),
        ("BIP nach Empfängerland", _part("BIP"), ["Empfängerländer"]),
    ],
)
def test_a_set_a_measure_is_broken_down_over_is_stated_as_not_marked(query, part, parties):
    """A series without roles covers its places whether or not the reading kept the role, so
    each closed form says so, once, with the plural of the question's word."""
    assert _notes(query, part) == [[tuple(parties)]]


@pytest.mark.parametrize(
    ("query", "part"),
    [
        ("GDP by country", _GDP),
        ("GDP by country of origin", _GDP),
        ("GDP excluding Creditor Reporting System", _GDP),
        ("which countries receive the most GDP", _part("GDP", open_roles=["destination"])),
        ("What interest rate do lenders charge in Kenya", _part("interest rate", "Kenya")),
        ("lending rate that borrowers pay in Kenya", _part("lending rate", "Kenya")),
        ("cash transfer beneficiaries in Kenya", _part("cash transfer", "Kenya")),
        ("average loan per borrower", _part("average loan")),
        ("Kenya's GDP, excluding donors", _part("GDP", "Kenya")),
        ("GDP excluding donors' GDP", _GDP),
        ("Kenya's GDP compared with donors", _part("GDP", "Kenya")),
        ("GDP of countries that are not donors", _GDP),
        ("non-donor countries' GDP", _GDP),
        ("bilateral donors' GDP", _GDP),
        ("GDP of each recipient of IDA loans", _GDP),
        ("Kenya's population for a report to donors", _part("population", "Kenya")),
        ("Donors Forum GDP", _GDP),
        ('the report "GDP by donor"', _GDP),
        ("GDP funded by donors", _GDP),
        ("GDP by donor type", _GDP),
        ("GDP of a donor country", _GDP),
        (
            "aid for refugees in donor countries",
            _part("aid for refugees in donor countries"),
        ),
        (
            "aid excluding refugee costs in donor countries",
            _part("aid", qualifiers=["excluding refugee costs in donor countries"]),
        ),
        ("GDP of the donor country", _GDP),
        ("GDP of donors", _GDP),
        ("Kenya's GDP compared with donor countries", _part("GDP", "Kenya")),
        ("exports by exporter", _part("exports")),
    ],
)
def test_a_role_word_outside_the_closed_forms_states_nothing(query, part):
    assert _notes(query, part) == [[]]


def test_a_role_word_states_nothing_on_a_series_that_records_the_role():
    assert _notes("GDP by donor", _GDP, roles=_AID_SERIES) == [[]]


@pytest.mark.parametrize(
    ("query", "parts", "noted"),
    [
        ("GDP of each donor and population of Kenya", [_GDP, _part("population", "Kenya")], [1, 0]),
        ("every donor's GDP and population", [_GDP, _POPULATION], [1, 1]),
        ("every donor's GDP and population of Kenya", [_GDP, _part("population", "Kenya")], [1, 0]),
        ("exports by donor and GDP of each donor", [_part("exports"), _GDP], [1, 1]),
        (
            "population of Kenya and GDP of donor countries",
            [_part("population", "Kenya"), _GDP],
            [0, 1],
        ),
        (
            "refugees by country of origin and GDP by donor",
            [_part("refugees", open_roles=["origin"]), _GDP],
            [0, 1],
        ),
        ("GDP and exports by donor", [_GDP, _part("exports")], [0, 1]),
    ],
)
def test_a_role_word_belongs_to_the_part_whose_clause_it_is_in(query, parts, noted):
    """A phrase before a list of measures leads all of them, and one after a list is only sure
    to follow the last."""
    assert [len(notes) for notes in _notes(query, *parts)] == noted


@pytest.mark.parametrize(
    ("part", "parties"),
    [
        (_part("GDP", open_roles=["donor"]), ("donors",)),
        (
            _part(
                "GDP", operations=[Operation(verb="rank", phrase="top 10 donors", over="origin")]
            ),
            ("donors",),
        ),
        (_part("GDP", open_roles=["origin"]), ()),
    ],
)
def test_a_client_names_a_set_by_the_role_it_posts(part, parties):
    (read,) = interpret_parts([part], pointer_prefixes=["/input/parts/0"], query="").parts
    assert tuple(named.noun for named in read.role_sets) == parties
