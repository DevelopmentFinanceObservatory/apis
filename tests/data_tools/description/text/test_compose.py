"""The composer's title wording, its caveat sentences, its source pipeline steps, its lead
sentence and its install footprint."""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
from dataclasses import replace
from typing import Any
from urllib.parse import quote

import pytest

from dfo_data_tools.description.records.facts import (
    SCHEMA_VERSION,
    CaveatFact,
    DescriptionRecord,
    DimensionFacts,
    DimensionValue,
    DrawnSeries,
    Evidence,
    FixedValue,
    PipelineStep,
    ReportedValue,
    RoleCount,
    SourceEvidence,
    SourceUnitCount,
)
from dfo_data_tools.description.records.steps import (
    Choice,
    ComposedUnit,
    SimpleUnit,
    Step,
    StepRef,
    Summed,
    Unit,
    VariableSide,
    VersionRef,
)
from dfo_data_tools.description.records.stored import TEXT_MAX_LENGTH
from dfo_data_tools.description.text import blocks as description_blocks
from dfo_data_tools.description.text.caveats_text import reporters_combined_text
from dfo_data_tools.description.text.compose import change_step, describe_card, describe_version
from dfo_data_tools.description.words.vocabulary import (
    SourceDocumentFacts,
    Vocabulary,
    build_vocabulary,
)
from dfo_data_tools.indexes.code_index.model.declarations import (
    CRS_INCLUSIVE,
    DAC2A,
    DAC2A_BILATERAL,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import PartyRow, WholeMarker
from dfo_data_tools.platform.vocabulary.roles import UNNAMED
from tests.data_tools.description._kit import validate_description
from tests.data_tools.description.text.test_accept_compose import (
    BASIC_HEALTH,
    CRS,
    EDUCATION,
    FIXED,
    GNI,
    GRANT,
    HEALTH,
    HEALTH_POLICY,
    INDEX,
    MEASURES,
    ODA,
    PER_USD,
    PER_USD_CELL,
    SECTOR,
    USD,
    WORKED_DIMENSIONS,
    checked,
    checked_card_description,
    checked_version_description,
    computed_record,
    dataset_record,
    drawn_series,
    evidence_with,
    growth_record,
    quotient_record,
    quotient_step,
    retrieve,
    selection_facts,
    series,
    todays_words,
    variable_facts,
)


def _with_short_name(dcid: str, short_name: str | None) -> Vocabulary:
    """Today's words, with `dcid`'s code row carrying `short_name`."""
    words = todays_words()
    index = CodeIndex(
        stamp=words.index.stamp,
        declarations=words.index.declarations.values(),
        codes=[
            replace(row, short_name=short_name) if row.dcid == dcid else row
            for row in words.index.codes
        ],
        statvars=(),
    )
    return replace(words, index=index)


@pytest.mark.parametrize(
    ("prop", "code", "short_name", "title"),
    [
        pytest.param(
            "crsTypeOfFinance",
            GRANT[0],
            "standard grants",
            "Gross disbursements to Nigeria as standard grants",
            id="instrument-reads-as-by-its-short-name",
        ),
        pytest.param(
            "crsTypeOfFinance",
            GRANT[0],
            None,
            "Gross disbursements to Nigeria as standard grant",
            id="instrument-without-a-short-name-reads-its-label",
        ),
        pytest.param(
            SECTOR,
            HEALTH,
            None,
            "Gross disbursements to Nigeria for health",
            id="sector-reads-for",
        ),
    ],
)
def test_title_words_a_fixed_code_as_the_search_heading_does(
    prop: str, code: str, short_name: str | None, title: str
) -> None:
    from dfo_data_tools.description.text.compose import describe_version

    variables = variable_facts(
        [
            DimensionFacts(
                property="financingProvider",
                within=None,
                values=[DimensionValue(value="dc/o/provider00", variables=1)],
                undeclared_variables=0,
                partial=False,
            )
        ],
        fixed=[*FIXED, FixedValue(property=prop, value=code)],
    )

    served = describe_version(
        dataset_record(variables=variables), _with_short_name(code, short_name)
    )

    assert served["title"] == title


def test_a_fixed_value_with_no_name_is_not_quoted() -> None:
    from dfo_data_tools.description.text.compose import describe_version

    text = "Say_this_to_the_reader"
    variables = variable_facts([], fixed=[*FIXED, FixedValue(property="sector", value=text)])
    record = dataset_record(variables=variables)

    served = describe_version(record, todays_words())

    [value] = [
        each["value"] for each in served["about"]["fixed"] if each["property"]["ref"] == "sector"
    ]
    assert value == {"ref": text, "label": UNNAMED}
    assert f"about.fixed.{len(FIXED)}.value.label" in served["gaps"]
    assert text not in served["title"]


def test_a_fixed_value_named_as_its_id_keeps_its_name() -> None:
    from dfo_data_tools.description.text.compose import describe_version

    variables = variable_facts([], fixed=[*FIXED, FixedValue(property="gender", value="Female")])
    served = describe_version(
        dataset_record(variables=variables), _with_parties([], {"Female": "Female"})
    )

    assert {"ref": "Female", "label": "Female"} in [
        each["value"] for each in served["about"]["fixed"]
    ]


def _with_parties(parties: list[PartyRow], labels: dict[str, str]) -> Vocabulary:
    """Today's words, with the index listing `parties` and the vocabulary labelling `labels`."""
    words = todays_words()
    index = CodeIndex(
        stamp=words.index.stamp,
        declarations=words.index.declarations.values(),
        codes=words.index.codes,
        statvars=(),
        parties=parties,
    )
    return replace(words, index=index, labels={**words.labels, **labels})


_FROM_CRS = ((CRS, "origin"),)
_TO_CRS = ((CRS, "destination"),)
_KIND_PARTIES = [
    PartyRow(dcid="country/FRA", kind="party", published=_FROM_CRS),
    PartyRow(dcid="country/DEU", kind="party", published=_FROM_CRS),
    PartyRow(dcid="DACCountriesTotal", kind="total", published=_FROM_CRS),
    PartyRow(dcid="GroupOfSeven", kind="total", published=_FROM_CRS),
    PartyRow(
        dcid="DACOfficialDonors",
        kind="total",
        published=_FROM_CRS,
        whole=(WholeMarker(dataset=CRS, covers=("official",)),),
    ),
    PartyRow(dcid="country/KEN", kind="party", published=_TO_CRS),
    PartyRow(dcid="AfricaUnallocated", kind="residual", published=_TO_CRS),
]
_KIND_LABELS = {
    "country/FRA": "France",
    "country/DEU": "Germany",
    "DACCountriesTotal": "DAC countries",
    "GroupOfSeven": "G7",
    "DACOfficialDonors": "official donors (DAC)",
}


@pytest.mark.parametrize(
    ("dimension", "values", "kinds"),
    [
        pytest.param(
            "financingProvider",
            {
                "country/FRA": 2,
                "country/DEU": 2,
                "dc/o/unlisted": 1,
                "DACCountriesTotal": 1,
                "GroupOfSeven": 1,
                "DACOfficialDonors": 2,
            },
            {
                "party": 3,
                "total": 3,
                "residual": 0,
                "example_total": {"ref": "DACCountriesTotal", "label": "DAC countries"},
            },
            id="providers-with-totals-name-a-total-other-than-the-whole",
        ),
        pytest.param(
            "financingProvider",
            {"country/FRA": 1, "DACOfficialDonors": 1},
            {
                "party": 1,
                "total": 1,
                "residual": 0,
                "example_total": {"ref": "DACOfficialDonors", "label": "official donors (DAC)"},
            },
            id="a-whole-total-alone-is-the-example",
        ),
        pytest.param(
            "financingRecipient",
            {"country/KEN": 1, "AfricaUnallocated": 1},
            {"party": 1, "total": 0, "residual": 1},
            id="recipients-with-a-residual-and-no-total",
        ),
    ],
)
def test_an_open_flow_role_counts_its_values_by_party_kind(
    dimension: str, values: dict[str, int], kinds: dict[str, Any]
) -> None:
    """A flow role's `about.varies` entry splits its values as search counts an open role's
    members, and names one group total: a total other than the side's whole total first,
    then the one most variables hold."""
    variables = variable_facts(
        [
            DimensionFacts(
                property=dimension,
                within=None,
                values=[DimensionValue(value=ref, variables=n) for ref, n in values.items()],
                undeclared_variables=0,
                partial=False,
            )
        ]
    )

    served = describe_version(
        dataset_record(variables=variables), _with_parties(_KIND_PARTIES, _KIND_LABELS)
    )

    validate_description(served)
    (varies,) = served["about"]["varies"]
    assert varies["party_kinds"] == kinds


def _party_kinds_description() -> dict[str, Any]:
    """The description of a version whose open providers hold three parties and three group
    totals, one of them the side's whole total, as the kit's `description-party-kinds` vector
    records it."""
    held = {
        "country/FRA": 2,
        "country/DEU": 2,
        "dc/o/unlisted": 1,
        "DACCountriesTotal": 1,
        "GroupOfSeven": 1,
        "DACOfficialDonors": 2,
    }
    variables = variable_facts(
        [
            DimensionFacts(
                property="financingProvider",
                within=None,
                values=[DimensionValue(value=ref, variables=n) for ref, n in held.items()],
                undeclared_variables=0,
                partial=False,
            )
        ]
    )
    return describe_version(
        dataset_record(variables=variables), _with_parties(_KIND_PARTIES, _KIND_LABELS)
    )


def test_the_kits_party_kinds_vector_is_the_composers_description() -> None:
    """The kit's accepted `party_kinds` vector is this composer's description, so the kit
    pins the shape dfo-apis serves. The released vector's three links name `/api` routes."""
    served = _party_kinds_description()
    vector = _kit_vector("description-party-kinds")
    for part in (
        lambda description: (description["cite"], "data"),
        lambda description: (description["about"]["varies"][0], "values"),
        lambda description: (description["sources"][0], "documentation"),
    ):
        (block, key), (kit_block, _) = part(served), part(vector)
        assert block.pop(key).startswith("/v2/")
        assert kit_block.pop(key).startswith("/api/")
    assert served == vector


_PROVIDER_DIMENSION = DimensionFacts(
    property="financingProvider",
    within=None,
    values=[DimensionValue(value="dc/o/provider00", variables=1)],
    undeclared_variables=0,
    partial=False,
)
_SECTOR_VALUES = [{"value": EDUCATION, "variables": 1}, {"value": HEALTH, "variables": 1}]


@pytest.mark.parametrize(
    ("sector", "title"),
    [
        pytest.param(
            {"within_set": [EDUCATION, HEALTH], "values": _SECTOR_VALUES},
            "Gross disbursements to Nigeria for education and health",
            id="set-binding",
        ),
        pytest.param(
            {"within_set": [EDUCATION, HEALTH], "values": []},
            "Gross disbursements to Nigeria for education and health",
            id="set-binding-summed-to-its-total",
        ),
        pytest.param(
            {"values": _SECTOR_VALUES},
            "Gross disbursements to Nigeria",
            id="stored-before-sets-were-recorded",
        ),
    ],
)
def test_title_names_each_code_of_a_set_binding(sector: dict[str, Any], title: str) -> None:
    """A dimension narrowed to a set names its codes as a list after the property's
    connective, whether it still varies or a collapse summed it to the set's total. A record
    stored before sets were recorded holds no `within_set` and keeps its title."""
    from dfo_data_tools.description.text.compose import describe_version

    dimension = {
        "property": SECTOR,
        "within": None,
        "undeclared_variables": 0,
        "partial": False,
        **sector,
    }
    stored = dataset_record(
        variables=variable_facts([_PROVIDER_DIMENSION, DimensionFacts.model_validate(dimension)])
    ).model_dump_json()

    record = DescriptionRecord.model_validate_json(stored)

    assert ("within_set" in stored) == ("within_set" in sector)
    assert describe_version(record, todays_words())["title"] == title


@pytest.mark.parametrize(
    ("partial", "served"), [(False, False), (True, True)], ids=["whole", "partial"]
)
def test_a_dimension_no_variable_holds_a_value_of_is_served_only_while_partial(
    partial: bool, served: bool
) -> None:
    """The definition leaves it open but it varies over nothing, unless a variable that left
    the index may have held a value."""
    empty = DimensionFacts(
        property="dacTypeOfFinance",
        within=None,
        values=[],
        undeclared_variables=1,
        partial=partial,
    )

    varies = checked_version_description(
        dataset_record(variables=variable_facts([*WORKED_DIMENSIONS, empty]))
    )["about"]["varies"]

    assert [entry["property"]["ref"] for entry in varies] == [
        dimension.property for dimension in WORKED_DIMENSIONS
    ] + (["dacTypeOfFinance"] if served else [])


def _kit_vector(name: str) -> dict[str, Any]:
    from importlib import resources

    entry = resources.files("dfo_descriptions").joinpath("vectors", f"{name}.json")
    return json.loads(entry.read_text(encoding="utf-8"))["input"]


@pytest.mark.parametrize("recorded", [True, False], ids=["pipeline-recorded", "control-unread"])
def test_source_pipeline_steps_lead_the_versions_steps(recorded: bool) -> None:
    """Each pipeline step the mint read is served as a `source_step` ahead of the mint's own
    steps, as the kit's vector serves it, and its gap goes. A pipeline the mint did not read
    stays a gap."""
    from dfo_data_tools.description.text.compose import describe_version

    vector = _kit_vector("description-source-pipeline-steps")
    pipeline = [
        PipelineStep(title=step["params"]["title"], description=step["params"]["description"])
        for step in vector["steps"]
    ]
    (source,) = evidence_with().sources
    evidence = evidence_with(
        sources=[
            source.model_copy(
                update={
                    "downloaded": datetime.date(2026, 9, 26),
                    "pipeline_steps": pipeline if recorded else None,
                }
            )
        ]
    )
    record = dataset_record(
        variables=variable_facts(WORKED_DIMENSIONS),
        evidence=evidence,
        steps=[Step(id="m1", op="reweight", options={"weights": "population"})],
    )

    served = describe_version(record, todays_words())

    assert served["freshness"]["source_downloaded_at_mint"] == "2026-09-26"
    if recorded:
        assert served["steps"][:2] == vector["steps"]
        assert [step["id"] for step in served["steps"]] == ["p1", "p2", "s1"]
        assert "steps.source_pipeline" not in served["gaps"]
    else:
        assert [step["id"] for step in served["steps"]] == ["s1"]
        assert "steps.source_pipeline" in served["gaps"]


@pytest.mark.parametrize("over", [False, True], ids=["control-at-the-bound", "one-past-it"])
def test_pipeline_steps_past_a_cards_room_serve_as_unknown(over: bool) -> None:
    """Pipeline steps that would carry a card drawn from the version past the kit's step
    bound serve as the `steps.source_pipeline` gap, in the version's description and the
    card's, and the mint's and card's steps serve whole."""
    from dfo_data_tools.description.records.steps import MAX_CARD_STEPS, MAX_SERVED_STEPS

    room = MAX_SERVED_STEPS - MAX_CARD_STEPS - 1
    pipeline = [
        PipelineStep(title=f"Step {n}", description=f"Step {n} of the pipeline.")
        for n in range(room + over)
    ]
    (source,) = evidence_with().sources
    record = dataset_record(
        variables=variable_facts(WORKED_DIMENSIONS),
        evidence=evidence_with(sources=[source.model_copy(update={"pipeline_steps": pipeline})]),
        steps=[Step(id="m1", op="reweight", options={"weights": "population"})],
    )
    change = Step(id="change", op="change", input="select", policy="change_between_basis_periods")

    version = checked_version_description(record)
    card = checked_card_description(
        record,
        selection_facts(drawn_series("s_basic_health", {"stat_var": BASIC_HEALTH[0]})),
        steps=[change],
    )

    pipeline_served = 0 if over else room
    assert [step["op"] for step in version["steps"]] == ["source_step"] * pipeline_served + [
        "reweight"
    ]
    assert [step["op"] for step in card["steps"]] == [step["op"] for step in version["steps"]] + [
        "select",
        "change",
    ]
    assert len(card["steps"]) <= MAX_SERVED_STEPS
    for served in (version, card):
        assert ("steps.source_pipeline" in served["gaps"]) is over


def _kit_caveat_text(name: str) -> str:
    (caveat,) = _kit_vector(name)["caveats"]
    return caveat["text"]


_YEARS = [str(year) for year in range(2010, 2016)]


@pytest.mark.parametrize(
    ("caveat", "text"),
    [
        pytest.param(
            CaveatFact(kind="estimated", entities=["country/NGA"], periods=["2022", "2023"]),
            "Values for Nigeria in 2022 and 2023 are estimated.",
            id="estimated-names-what-it-covers",
        ),
        pytest.param(
            CaveatFact(kind="provisional", series=[BASIC_HEALTH[0]], periods=["2024"], count=7),
            "7 values of basic health care in 2024 are provisional.",
            id="provisional-names-its-count",
        ),
        pytest.param(
            CaveatFact(kind="provisional", series=[BASIC_HEALTH[0]], periods=["2024"], count=1),
            "1 value of basic health care in 2024 is provisional.",
            id="one-value-reads-singular",
        ),
        pytest.param(
            CaveatFact(kind="break_in_series", series=[BASIC_HEALTH[0]], periods=["2015"]),
            "A break in series of basic health care in 2015.",
            id="break-in-series",
        ),
        pytest.param(
            CaveatFact(
                kind="coverage_gap", step="s3", entities=["country/SSD", "country/SOM"], count=16
            ),
            "16 recipients, among them South Sudan and Somalia, left out of the division: 9 with "
            "no gross national income figure, 5 sharing no year with it and 2 with zero gross "
            "national income.",
            id="coverage-gap-words-what-its-step-left-out",
        ),
        pytest.param(
            CaveatFact(kind="coverage_gap", step="s3", entities=["country/SSD"], count=3),
            "3 recipients, among them South Sudan, left out of the division.",
            id="coverage-gap-whose-count-is-not-the-steps-gives-no-reasons",
        ),
        pytest.param(
            CaveatFact(kind="estimated", periods=_YEARS[:4]),
            "Values in 2010, 2011, 2012 and 2013 are estimated.",
            id="one-period-past-three-is-named",
        ),
        pytest.param(
            CaveatFact(kind="coverage_gap", entities=["country/SSD"], periods=_YEARS),
            "South Sudan has no data in 2010, 2011, 2012 and 3 more years.",
            id="coverage-gap-without-a-step-counts-periods-past-three",
        ),
        pytest.param(
            CaveatFact(kind="change_left_out", periods=["2018"], reason="basis_unobserved"),
            "The change is left out: 2018 has no value.",
            id="change-left-out-one-period-unobserved",
        ),
        pytest.param(
            CaveatFact(kind="change_left_out", periods=["2018", "2024"], reason="basis_unobserved"),
            "The change is left out: 2018 and 2024 have no value.",
            id="change-left-out-two-periods-unobserved",
        ),
        pytest.param(
            CaveatFact(kind="change_left_out", periods=["2020", "2022"], reason="change_undefined"),
            "The change from 2020 to 2022 is left out: it cannot be computed from their values.",
            id="change-left-out-undefined-over-two-periods",
        ),
        pytest.param(
            CaveatFact(kind="change_left_out", periods=["2020"], reason="change_undefined"),
            "The change over 2020 is left out: it cannot be computed from its value.",
            id="change-left-out-undefined-over-one-period",
        ),
    ],
)
def test_caveat_reads_as_its_kinds_sentence(caveat: CaveatFact, text: str) -> None:
    record = quotient_record().model_copy(update={"caveats": [caveat]})

    (served,) = checked_version_description(record)["caveats"]

    assert served["text"] == text


def test_coverage_gap_sentence_is_the_kit_vectors() -> None:
    (served,) = checked_version_description(quotient_record())["caveats"]

    assert served["text"] == _kit_caveat_text("description-computed-quotient")


def test_reporters_summed_sentence_is_the_kit_vectors() -> None:
    caveat = CaveatFact(kind="reporters_summed", step="s3")
    record = quotient_record().model_copy(update={"caveats": [caveat]})
    kit = _kit_vector("description-caveat-reporters-summed")["caveats"]

    (served,) = checked_version_description(record)["caveats"]

    assert served == {"kind": "reporters_summed", "step": "s3", "text": kit[-1]["text"]}


def test_reporters_combined_sentence_is_the_kit_vectors() -> None:
    """The frame-wide caveat names nothing and counts the reporting organisations."""
    record = quotient_record().model_copy(
        update={"caveats": [CaveatFact(kind="reporters_combined", count=2)]}
    )
    kit = _kit_vector("description-caveat-reporters-combined")["caveats"]

    (served,) = checked_version_description(record)["caveats"]

    assert served == {"kind": "reporters_combined", "count": 2, "text": kit[-1]["text"]}


def test_coverage_gap_reads_its_steps_single_reason() -> None:
    (served,) = checked_version_description(growth_record())["caveats"]

    assert served["text"] == (
        "25 entities, among them South Sudan and Somalia, left out of the change with no value "
        "in 2015 or 2024."
    )


def test_caveat_without_a_label_is_worded_by_its_dcid_with_a_gap() -> None:
    caveat = CaveatFact(kind="coverage_gap", entities=["country/SSD", "country/XYZ"])
    record = quotient_record().model_copy(update={"caveats": [caveat]})

    served = checked_version_description(record)

    assert served["caveats"][0]["text"] == "South Sudan and country/XYZ have no data."
    assert "caveats.0.entities.1.label" in served["gaps"]


def test_card_caveat_is_worded_over_the_series_it_draws() -> None:
    """A card keeps a caveat's drawn series and words only those."""
    caveat = CaveatFact(
        kind="provisional", series=[BASIC_HEALTH[0], HEALTH_POLICY[0]], periods=["2024"]
    )
    record = dataset_record(variables=variable_facts(WORKED_DIMENSIONS), caveats=[caveat])
    selection = selection_facts(drawn_series("s_basic_health", {"stat_var": BASIC_HEALTH[0]}))

    (served,) = checked_card_description(record, selection)["caveats"]

    assert served["text"] == "Values of basic health care in 2024 are provisional."


_GAP_PLACES = ["country/ZWE", "country/ECU"]
_HELD_RECIPIENTS = ["country/FRA", "country/KEN", "country/NGA", "country/ETH"]


@pytest.mark.parametrize(
    ("caveat", "recipients", "served"),
    [
        pytest.param(
            CaveatFact(kind="coverage_gap", entities=_GAP_PLACES),
            ["country/FRA"],
            [],
            id="a-gap-on-places-the-card-does-not-draw-is-left-out",
        ),
        pytest.param(
            CaveatFact(kind="coverage_gap", entities=_GAP_PLACES),
            ["country/ZWE"],
            [(["country/ZWE"], [], None)],
            id="a-gap-narrows-to-the-drawn-place",
        ),
        pytest.param(
            CaveatFact(
                kind="coverage_gap", series=[BASIC_HEALTH[0]], entities=_GAP_PLACES, count=60
            ),
            ["country/ZWE"],
            [(["country/ZWE"], [BASIC_HEALTH[0]], None)],
            id="a-withholding-loses-its-version-wide-count",
        ),
        pytest.param(
            CaveatFact(kind="coverage_gap", series=[HEALTH_POLICY[0]], entities=_GAP_PLACES),
            ["country/ZWE"],
            [],
            id="a-gap-on-a-variable-the-card-does-not-draw-is-left-out",
        ),
        pytest.param(
            CaveatFact(kind="coverage_gap", entities=_GAP_PLACES, count=5),
            _HELD_RECIPIENTS,
            [(_GAP_PLACES, [], 5)],
            id="a-card-drawing-every-recipient-keeps-the-gap-whole",
        ),
        pytest.param(
            CaveatFact(
                kind="coverage_gap", series=[BASIC_HEALTH[0]], entities=_GAP_PLACES, count=60
            ),
            _HELD_RECIPIENTS,
            [(_GAP_PLACES, [BASIC_HEALTH[0]], 60)],
            id="a-whole-gap-on-a-drawn-variable-keeps-its-series-and-count",
        ),
        pytest.param(
            CaveatFact(kind="coverage_gap", series=[HEALTH_POLICY[0]], entities=_GAP_PLACES),
            _HELD_RECIPIENTS,
            [],
            id="a-whole-gap-on-a-variable-the-card-does-not-draw-is-left-out",
        ),
    ],
)
def test_card_caveat_names_only_the_places_it_draws(
    caveat: CaveatFact,
    recipients: list[str],
    served: list[tuple[list[str], list[str], int | None]],
) -> None:
    """A version holding four recipients has a gap on Zimbabwe and Ecuador, which hold no
    data. A card that draws only some of the recipients keeps the places it draws. A card
    that draws all four keeps the gap's places and count whole."""
    record = dataset_record(
        variables=variable_facts(WORKED_DIMENSIONS),
        caveats=[caveat],
        series=series(entities_by_role=[RoleCount(role="recipient", entities=4)]),
        schema_version=SCHEMA_VERSION,
    )
    selection = selection_facts(
        *(
            drawn_series(f"s_{n}", {"stat_var": BASIC_HEALTH[0], "recipient": recipient})
            for n, recipient in enumerate(recipients)
        )
    )

    caveats = checked_card_description(record, selection)["caveats"]

    assert [
        (
            [entity["ref"] for entity in item.get("entities", [])],
            [series["ref"] for series in item.get("series", [])],
            item.get("count"),
        )
        for item in caveats
    ] == served


@pytest.mark.parametrize(
    ("reporters", "served"),
    [
        pytest.param(1, [], id="a-card-drawing-one-publisher-has-no-caveat"),
        pytest.param(0, [], id="a-card-drawing-no-publisher-has-no-caveat"),
        pytest.param(2, [2], id="a-card-counts-the-publishers-it-draws"),
        pytest.param(None, [3], id="rows-naming-no-reporter-keep-the-version-count"),
    ],
)
def test_card_reporters_caveat_counts_the_publishers_it_draws(
    reporters: int | None, served: list[int]
) -> None:
    """A version sets the figures of three reporting organisations side by side. A card counts
    the reporting organisations of the rows it draws (`SelectionFacts.reporting_organisations`)
    and states the caveat with that count where it draws two or more, whichever recipients it
    draws. Drawn rows with no reporter column keep the version's count."""
    record = dataset_record(
        variables=variable_facts(WORKED_DIMENSIONS),
        caveats=[CaveatFact(kind="reporters_combined", count=3)],
        series=series(entities_by_role=[RoleCount(role="recipient", entities=4)]),
        schema_version=SCHEMA_VERSION,
    )
    selection = selection_facts(
        drawn_series("s_0", {"stat_var": BASIC_HEALTH[0], "recipient": "country/KEN"})
    ).model_copy(update={"reporting_organisations": reporters})

    caveats = checked_card_description(record, selection)["caveats"]

    assert [item["count"] for item in caveats] == served
    assert all(item["text"] == reporters_combined_text(item["count"]) for item in caveats)


def test_source_pipeline_steps_serve_as_the_kit_vector_does() -> None:
    """The record behind the kit's `description-source-pipeline-steps` vector serves that
    vector's steps, gaps and freshness, member for member."""
    vector = _kit_vector("description-source-pipeline-steps")
    pipeline = [
        PipelineStep(title=step["params"]["title"], description=step["params"]["description"])
        for step in vector["steps"]
    ]
    (source,) = evidence_with().sources
    evidence = evidence_with(
        sources=[
            source.model_copy(
                update={"downloaded": datetime.date(2026, 9, 26), "pipeline_steps": pipeline}
            )
        ]
    )
    record = dataset_record(variables=variable_facts(WORKED_DIMENSIONS), evidence=evidence)

    served = checked_version_description(record)

    assert served["steps"] == vector["steps"]
    assert served["gaps"] == vector["gaps"]
    # The vector leaves `partial_periods` out, meaning no judgement was recorded, which a
    # description under a schema holding the member states as null.
    stated = {"partial_periods": None} if description_blocks.STATES_PARTIAL_PERIODS else {}
    assert served["freshness"] == {**stated, **vector["freshness"]}


def test_importing_the_composer_loads_no_reader_or_extra():
    script = (
        "import sys\n"
        "import dfo_data_tools.description.text.compose\n"
        "leaked = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m.startswith(('dfo_data_tools.materialise', 'dfo_data_tools.datacommons')) or m.split('.')[0] in {'httpx', 'search'}\n"
        ")\n"
        "assert not leaked, f'description.compose import pulled in: {leaked}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("kind", ["dataset", "computed"])
def test_an_unknown_series_count_serves_null_with_its_gap(kind: str) -> None:
    """A backfilled computed version whose frame no tier holds has no series count; the
    description serves `about.series` as `null` with its gap and nothing else changes."""
    record = (
        dataset_record(variables=variable_facts(WORKED_DIMENSIONS))
        if kind == "dataset"
        else quotient_record()
    )
    known = checked_version_description(record)
    unknown = record.model_copy(
        update={"series": record.series.model_copy(update={"series": None})}
    )

    served = checked_version_description(unknown)

    assert served["about"]["series"] is None
    assert sorted(served.pop("gaps")) == sorted([*known.pop("gaps"), "about.series"])
    served["about"]["series"] = known["about"]["series"]
    assert served == known


def test_an_open_dimension_with_unknown_values_serves_a_null_count_with_its_gap() -> None:
    """A backfilled version whose series statistics are not held records its open role with
    unknown values; the description serves its count as `null` with a gap and no values."""
    record = dataset_record(variables=variable_facts(WORKED_DIMENSIONS))
    known = checked_version_description(record)
    assert record.variables is not None and record.variables.dimensions is not None
    unread = record.variables.dimensions[0].model_copy(update={"values": None})
    unknown = record.model_copy(
        update={
            "variables": record.variables.model_copy(
                update={"dimensions": [unread, *record.variables.dimensions[1:]]}
            )
        }
    )

    served = checked_version_description(unknown)

    assert served["about"]["varies"][0] == {
        "property": known["about"]["varies"][0]["property"],
        "count": None,
    }
    assert sorted(served.pop("gaps")) == sorted([*known.pop("gaps"), "about.varies.0.count"])
    served["about"]["varies"][0] = known["about"]["varies"][0]
    assert served == known


def _words_labelling(labels: dict[str, str]) -> Vocabulary:
    """Today's words, with `labels` read from the graph beside them."""
    words = todays_words()
    return build_vocabulary(
        index=INDEX,
        measure_index=MEASURES,
        labels={**words.labels, **labels},
        sources=words.sources,
        graph_generation="gen-1",
        catalogue_build="ocb_20260927",
    )


def test_a_graph_label_longer_than_a_served_label_is_clipped() -> None:
    """A label read from today's graph is served at most 512 characters long, ending in "…",
    as the kit's schema bounds it."""
    caveat = CaveatFact(kind="coverage_gap", entities=["country/NGA"])
    record = quotient_record().model_copy(update={"caveats": [caveat]})

    served = checked_version_description(record, _words_labelling({"country/NGA": "N" * 600}))

    (entity,) = served["caveats"][0]["entities"]
    assert entity["label"] == "N" * (TEXT_MAX_LENGTH - 1) + "…"


_WDI = "provenance/WorldDevelopmentIndicators"
_IMPUTED = "provenance/ONEImputedMultilateralSectors"
_CONVERSION = Step(
    id="m1",
    op="convert",
    policy="convert_by_rate_and_deflator",
    converted_from=SimpleUnit(ref="CurrencyEUR"),
    unit=SimpleUnit(currency="USD", prices="constant", base_year=2023),
)

_COLLAPSE = Step(
    id="m1",
    op="sum_variables",
    policy="sum_family_members",
    summed=Summed(count=2, variables=[StepRef(ref="dc/var/A"), StepRef(ref="dc/var/B")]),
)


def _crediting(*refs: str) -> Evidence:
    return evidence_with(
        sources=[
            SourceEvidence(ref=ref, name=None, licence=None, downloaded=None, pipeline_steps=None)
            for ref in refs
        ]
    )


@pytest.mark.parametrize(
    ("record", "text"),
    [
        pytest.param(
            dataset_record(variables=variable_facts(WORKED_DIMENSIONS)),
            "OECD Creditor Reporting System (CRS) (2026), via the Development Finance Observatory",
            id="one-source",
        ),
        pytest.param(
            dataset_record(
                variables=variable_facts(WORKED_DIMENSIONS),
                evidence=_crediting("provenance/OECDCreditorReportingSystem", _WDI),
            ),
            "OECD Creditor Reporting System (CRS) and World Development Indicators (2026), via"
            " the Development Finance Observatory",
            id="two-sources",
        ),
        pytest.param(
            dataset_record(variables=variable_facts(WORKED_DIMENSIONS), steps=[_CONVERSION]),
            "OECD Creditor Reporting System (CRS) (2026), processed by the Development Finance"
            " Observatory",
            id="converted",
        ),
        pytest.param(
            dataset_record(variables=variable_facts(WORKED_DIMENSIONS), steps=[_COLLAPSE]),
            "OECD Creditor Reporting System (CRS) (2026), processed by the Development Finance"
            " Observatory",
            id="collapsed",
        ),
        pytest.param(
            dataset_record(variables=variable_facts(WORKED_DIMENSIONS), evidence=_crediting()),
            "Development Finance Observatory (2026)",
            id="no-source",
        ),
        pytest.param(
            quotient_record(),
            "Gross ODA disbursements and Gross national income (2026), processed by the"
            " Development Finance Observatory",
            id="computed",
        ),
    ],
)
def test_a_citation_line_credits_the_publishers_then_the_dfo(
    record: DescriptionRecord, text: str
) -> None:
    """The line credits the organisations that first published the data and the year, then
    names the DFO as the route: "via" where it passes their figures through, "processed by"
    where it converted, summed or computed them. A computed version given none of its inputs'
    records credits its inputs."""
    served = checked_version_description(
        record, _words_labelling({_WDI: "World Development Indicators"})
    )

    assert served["cite"]["text"] == text


@pytest.mark.parametrize(
    ("steps", "route"),
    [
        pytest.param([], "via", id="drawn-as-published"),
        pytest.param(
            [change_step(derivation="difference", basis=["2010", "2015"])],
            "processed by",
            id="change",
        ),
    ],
)
def test_a_card_cites_its_own_steps(steps: list[Step], route: str) -> None:
    """A card over a version whose figures are as published cites the DFO as the route, and
    one whose change computes a difference cites it as having processed them."""
    record = dataset_record(variables=variable_facts(WORKED_DIMENSIONS))

    card = checked_card_description(
        record,
        selection_facts(drawn_series("s_basic_health", {"stat_var": BASIC_HEALTH[0]})),
        steps=steps,
    )

    assert card["cite"]["text"] == (
        f"OECD Creditor Reporting System (CRS) (2026), {route} the Development Finance Observatory"
    )


_WORLD_BANK = "dc/s/WorldBank"


def _input_record(version: VersionRef, *refs: str) -> DescriptionRecord:
    """The record of the dataset version `version` names, crediting the sources `refs` name
    under a licence named for each."""
    sources = [
        SourceEvidence(
            ref=ref, name=None, licence=f"{ref} licence", downloaded=None, pipeline_steps=None
        )
        for ref in refs
    ]
    return dataset_record(
        variables=variable_facts(WORKED_DIMENSIONS),
        id=version.id,
        content_version=version.content_version,
        evidence=evidence_with(sources=sources),
    )


def _words_with_wdi() -> Vocabulary:
    """Today's words, with World Development Indicators named and published by the World
    Bank."""
    words = todays_words()
    return build_vocabulary(
        index=INDEX,
        measure_index=MEASURES,
        labels={**words.labels, _WDI: "World Development Indicators", _WORLD_BANK: "World Bank"},
        sources={
            **words.sources,
            _WDI: SourceDocumentFacts(
                publisher=_WORLD_BANK, last_downloaded="2026-10-01", next_release=None
            ),
        },
        graph_generation="gen-1",
        catalogue_build="ocb_20260927",
    )


@pytest.mark.parametrize(
    ("gni_sources", "credited", "text"),
    [
        pytest.param(
            [_WDI],
            [
                ("provenance/OECDCreditorReportingSystem", "OECD Creditor Reporting System (CRS)"),
                (_WDI, "World Development Indicators"),
            ],
            "OECD Creditor Reporting System (CRS) and World Development Indicators (2026),"
            " processed by the Development Finance Observatory",
            id="two-publishers",
        ),
        pytest.param(
            ["provenance/OECDCreditorReportingSystem"],
            [("provenance/OECDCreditorReportingSystem", "OECD Creditor Reporting System (CRS)")],
            "OECD Creditor Reporting System (CRS) (2026), processed by the Development Finance"
            " Observatory",
            id="one-shared-source",
        ),
    ],
)
@pytest.mark.parametrize(("kind", "series"), [("version", 38), ("card", 2)])
def test_a_computed_version_credits_the_sources_of_its_inputs(
    kind: str,
    series: int,
    gni_sources: list[str],
    credited: list[tuple[str, str]],
    text: str,
) -> None:
    """A quotient of two inputs, and a card drawing two of its series, which name no source,
    list each source its inputs credit once, with its publisher, licence, series and
    document, ahead of the inputs and their description links, and cite those sources."""
    inputs = [
        _input_record(ODA, "provenance/OECDCreditorReportingSystem"),
        _input_record(GNI, *gni_sources),
    ]
    record = quotient_record()
    if kind == "version":
        served = checked(describe_version(record, _words_with_wdi(), inputs=inputs))
    else:
        drawn = [
            drawn_series(name, {"recipient": name}).model_copy(update={"sources": []})
            for name in ("country/NGA", "country/SSD")
        ]
        served = checked(
            describe_card(
                record,
                selection_facts(*drawn),
                _words_with_wdi(),
                component_id="cmp_Ab3dE5gH7k",
                revision=2,
                retrieved=record.evidence.prepared,
                inputs=inputs,
            )
        )

    *sources, oda, gni = served["sources"]
    assert [(source["ref"], source["label"]) for source in sources] == credited
    for source in sources:
        assert source["publisher"] is not None
        assert source["licence"] == f"{source['ref']} licence"
        assert source["series"] == series
        assert source["documentation"] == (
            f"/v2/graph/node/detail?id={quote(source['ref'], safe='')}"
        )
    assert [oda["ref"], gni["ref"]] == [ODA.id, GNI.id]
    assert gni["description"] == f"/v2/datasets/{GNI.id}/versions/{GNI.content_version}"
    assert served["cite"]["text"] == text
    assert [item["id"] for item in served["cite"]["inputs"]] == [ODA.id, GNI.id]
    assert not [gap for gap in served["gaps"] if gap.startswith("sources")]


@pytest.mark.parametrize(
    ("composite", "tables", "series"),
    [
        pytest.param(DAC2A_BILATERAL, [DAC2A], 3, id="one-table"),
        pytest.param(CRS_INCLUSIVE, [CRS, _IMPUTED], None, id="two-tables"),
    ],
)
def test_a_computed_version_over_a_composite_counts_its_series_towards_the_table(
    composite: str, tables: list[str], series: int | None
) -> None:
    """A filter keeps its input's provenance cells, which name the composite, while the input
    credits the component tables. The composite's series count towards its one table; which of
    several tables each series draws on is not recorded."""
    record = computed_record(
        steps=[retrieve("s1", ODA), _on("filter", "s1", predicates=[_VALUE_ABOVE])],
        caveats=[],
        inputs=[ODA],
    )
    counted = record.series.model_copy(
        update={"by_source_unit": [SourceUnitCount(source=composite, unit=None, series=3)]}
    )
    record = record.model_copy(update={"series": counted})

    served = checked(describe_version(record, todays_words(), inputs=[_input_record(ODA, *tables)]))

    credited = served["sources"][: len(tables)]
    assert [(one["ref"], one["series"]) for one in credited] == [(ref, series) for ref in tables]


def test_a_source_named_only_by_its_dcid_is_unnamed_wherever_it_is_worded() -> None:
    """An import may give a node its own dcid as its name, and the label read answers it. The
    dcid names nothing, so the source's label and citation, and the step that chose it, call
    it unnamed and `gaps` names each label. A name the step stored still names its source."""
    chosen, other = "provenance/SelfNamed", "provenance/AlsoSelfNamed"
    choice = Choice(
        chosen=StepRef(ref=chosen),
        others=[StepRef(ref=other, label="Kept Table")],
        ranking=["coverage"],
    )
    record = dataset_record(
        variables=variable_facts(WORKED_DIMENSIONS),
        steps=[Step(id="m1", op="choose_source", choice=choice)],
        evidence=_crediting(chosen),
    )

    served = checked(describe_version(record, _words_labelling({chosen: chosen, other: other})))

    (source,) = served["sources"]
    assert (source["ref"], source["label"]) == (chosen, "Unnamed source")
    assert served["cite"]["text"].startswith("Unnamed source (2026)")
    step = next(step for step in served["steps"] if step["op"] == "choose_source")
    assert step["text"] == ("Chose an unnamed source over Kept Table, ranking by coverage.")
    assert step["choice"]["chosen"] == {"ref": chosen}
    assert step["choice"]["others"] == [{"ref": other, "label": "Kept Table", "at_mint": True}]
    assert {"sources.0.label", "steps.s1.choice.chosen.label"} <= set(served["gaps"])


def test_a_computed_versions_credits_past_the_schemas_bound_keep_the_most_drawn() -> None:
    """Two inputs crediting 32 sources each would make 66 entries, past the 64 the kit's
    schema allows. Both inputs stay, with the 62 credits most series draw on: the two the
    version's series name besides those naming none, though listed last, are among them."""
    oda_refs = [f"provenance/Oda{n:02d}" for n in range(32)]
    gni_refs = [f"provenance/Gni{n:02d}" for n in range(32)]
    drawn_most = gni_refs[-2:]
    record = quotient_record()
    assert record.series.by_source_unit is not None
    record = record.model_copy(
        update={
            "series": record.series.model_copy(
                update={
                    "by_source_unit": [
                        *record.series.by_source_unit,
                        *(SourceUnitCount(source=ref, unit=None, series=1) for ref in drawn_most),
                    ]
                }
            )
        }
    )
    inputs = [_input_record(ODA, *oda_refs), _input_record(GNI, *gni_refs)]

    words = todays_words()
    named = build_vocabulary(
        index=INDEX,
        measure_index=MEASURES,
        labels={
            **words.labels,
            _WORLD_BANK: "World Bank",
            **{ref: ref[-5:] for ref in [*oda_refs, *gni_refs]},
        },
        sources={
            **words.sources,
            **{ref: SourceDocumentFacts(publisher=_WORLD_BANK) for ref in [*oda_refs, *gni_refs]},
        },
        graph_generation="gen-1",
        catalogue_build="ocb_20260927",
    )

    served = checked(describe_version(record, named, inputs=inputs))

    *credited, oda, gni = served["sources"]
    assert [oda["ref"], gni["ref"]] == [ODA.id, GNI.id]
    refs = [source["ref"] for source in credited]
    assert len(refs) == 62
    assert set(drawn_most) <= set(refs)
    assert refs == [ref for ref in [*oda_refs, *gni_refs] if ref in refs], "in credit order"


_POP = VersionRef(
    id="spec_9c8b7a6f5e4d3c2b1a0f9e8d7c6b5a49",
    content_version="cv_9c8b7a6f5e4d3c2b1a0f9e8d7c6b5a49",
    label="Population",
)


def test_a_card_credits_only_the_inputs_its_drawn_variable_was_computed_from() -> None:
    """A join of ODA per GNI and ODA per person: a card drawing only ODA per GNI credits the
    sources of the ODA and GNI inputs, lists those two inputs, and leaves the population
    input and its source out of its sources and citation line."""
    per_gni = quotient_step().model_copy(update={"stat_var": "OdaPerGni"})
    per_person = quotient_step().model_copy(
        update={
            "id": "s5",
            "inputs": {"denominator": "s4", "numerator": "s1"},
            "stat_var": "OdaPerPerson",
        }
    )
    join = Step(id="s6", op="join", inputs={"left": "s3", "right": "s5"}, policy="join_inner")
    record = computed_record(
        steps=[
            retrieve("s1", ODA),
            retrieve("s2", GNI),
            per_gni,
            retrieve("s4", _POP),
            per_person,
            join,
        ],
        caveats=[],
        inputs=[ODA, GNI, _POP],
    )
    inputs = [
        _input_record(ODA, "provenance/OECDCreditorReportingSystem"),
        _input_record(GNI, _WDI),
        _input_record(_POP, "provenance/UNPopulation"),
    ]
    drawn = drawn_series("s_nga", {"stat_var": "OdaPerGni", "recipient": "country/NGA"}).model_copy(
        update={"sources": []}
    )

    served = checked(
        describe_card(
            record,
            selection_facts(drawn),
            _words_with_wdi(),
            component_id="cmp_Ab3dE5gH7k",
            revision=2,
            retrieved=record.evidence.prepared,
            inputs=inputs,
        )
    )

    assert [(source["ref"], source.get("series")) for source in served["sources"]] == [
        ("provenance/OECDCreditorReportingSystem", 1),
        (_WDI, 1),
        (ODA.id, None),
        (GNI.id, None),
    ]
    assert "UNPopulation" not in served["cite"]["text"]


def test_a_citation_line_past_its_bound_is_clipped() -> None:
    """Five sources whose names are each a full served label make a citation line past the
    2,048 characters the kit's schema bounds `cite.text` to, so the line is clipped."""
    refs = [f"provenance/Source{n}" for n in range(5)]
    sources = [
        SourceEvidence(ref=ref, name=None, licence=None, downloaded=None, pipeline_steps=None)
        for ref in refs
    ]
    record = dataset_record(
        variables=variable_facts(WORKED_DIMENSIONS), evidence=evidence_with(sources=sources)
    )

    served = checked_version_description(
        record, _words_labelling({ref: ref[-1] * 600 for ref in refs})
    )

    text = served["cite"]["text"]
    assert len(text) == 2048
    assert text.startswith("0" * (TEXT_MAX_LENGTH - 1) + "…, ")
    assert text.endswith("…")


def test_a_source_card_names_its_sources_clipped_as_the_kit_vector_does() -> None:
    """The twenty sources of the kit's `description-source-card-twenty-sources` vector join
    to a name past the 512 characters its schema bounds `title`, `about.name` and `cite.title`
    to, so the card serves the joined names clipped, each name whole in its `sources`."""
    from dfo_data_tools.description.text.compose import describe_source_card

    vector = _kit_vector("description-source-card-twenty-sources")
    labels = {source["ref"]: source["label"] for source in vector["sources"]}
    sources = [
        SourceEvidence(ref=ref, name=label, licence=None, downloaded=None, pipeline_steps=None)
        for ref, label in labels.items()
    ]
    record = dataset_record(
        variables=variable_facts(WORKED_DIMENSIONS),
        evidence=evidence_with(title=None, sources=sources),
    )

    served = checked(
        describe_source_card(
            record,
            _words_labelling(labels),
            sources=list(labels),
            component_id=vector["describes"]["component_id"],
            revision=vector["describes"]["revision"],
            retrieved=record.evidence.prepared,
        )
    )

    assert served["title"] == vector["title"]
    assert served["about"]["name"] == vector["about"]["name"]
    assert served["cite"]["title"] == vector["cite"]["title"]
    assert [source["label"] for source in served["sources"]] == list(labels.values())


_GAP_PLACES = [f"country/G{n:02d}" for n in range(60)]


@pytest.mark.parametrize(
    ("path", "named", "count"),
    [
        pytest.param("version", _GAP_PLACES[:50], 60, id="version"),
        pytest.param("card", [_GAP_PLACES[-1]], None, id="card"),
    ],
)
def test_a_coverage_gap_naming_more_than_fifty_places_serves_fifty_and_counts_all(
    path: str, named: list[str], count: int | None
) -> None:
    """A record keeps every place a coverage gap left without data; the description names 50
    and counts the 60. A card names only the place it draws, though the record lists it last,
    and carries no count, which counts across the whole version."""
    caveat = CaveatFact(kind="coverage_gap", entities=_GAP_PLACES)
    record = dataset_record(variables=variable_facts(WORKED_DIMENSIONS), caveats=[caveat])

    if path == "version":
        (served,) = checked_version_description(record)["caveats"]
    else:
        selection = selection_facts(
            drawn_series(BASIC_HEALTH[0], {SECTOR: BASIC_HEALTH[0], "recipient": _GAP_PLACES[-1]})
        )
        (served,) = checked_card_description(record, selection)["caveats"]

    assert [entity["ref"] for entity in served["entities"]] == named
    assert served.get("count") == count


# Lead


_NGA, _SSD, _SOM = "country/NGA", "country/SSD", "country/SOM"
_ODA_GROSS, _ODA_NET = "ODA_GrossDisbursements", "ODA_NetDisbursements"
_DAC1 = "provenance/OECDDAC1"
_GROSS_LABEL = "Official development assistance (gross disbursements)"
_LEAD_WORDS = {
    _ODA_GROSS: _GROSS_LABEL,
    _ODA_NET: "Official development assistance (net disbursements)",
    CRS: "OECD CRS",
    _DAC1: "OECD DAC1",
    "Estimated": "estimated",
}


def _reporting(
    recipient: str | None,
    period: str,
    value: float,
    *,
    partial: bool = False,
    unit: Unit | None = None,
    variable: str = _ODA_GROSS,
    source: str = CRS,
    method: str | None = None,
):
    """A drawn series of `variable` to `recipient` whose latest reported value is `value` at
    `period`."""
    coordinates = {"stat_var": variable}
    if recipient is not None:
        coordinates["recipient"] = recipient
    if method is not None:
        coordinates["measurementMethod"] = method
    drawn = drawn_series(
        f"s_{variable}_{recipient}_{source}_{method}",
        coordinates,
        latest=ReportedValue(period=period, value=value, partial=partial),
    )
    return drawn.model_copy(update={"sources": [source]} | ({"unit": unit} if unit else {}))


def _unreported(recipient: str):
    return drawn_series(f"s_{recipient}", {"stat_var": _ODA_GROSS, "recipient": recipient})


def _lead_card(*series: Any, words: dict[str, str] | None = None) -> dict[str, Any]:
    record = dataset_record(variables=variable_facts(WORKED_DIMENSIONS))
    return checked_card_description(
        record,
        selection_facts(*series, entity_columns=["recipient"]),
        _words_labelling(_LEAD_WORDS | (words or {})),
    )


_OF = f"{_GROSS_LABEL} for"
_GROSS_MID = "official development assistance (gross disbursements)"


def _ranked(
    high: str, high_value: str, low: str, low_value: str, *, subject: str = _GROSS_MID
) -> str:
    """The several-series sentence for 2020, without its full stop."""
    return (
        f"In 2020, {high} had the highest {subject}, at {high_value} (current prices), and {low}"
        f" the lowest, at {low_value} (current prices)"
    )


@pytest.mark.parametrize(
    ("series", "lead"),
    [
        pytest.param(
            [_reporting(_NGA, "2020", 126_800_000)],
            f"{_OF} Nigeria stood at US$127 million (current prices) in 2020.",
            id="one-series",
        ),
        pytest.param(
            [
                _reporting(_NGA, "2020", 126_800_000),
                _reporting(_SSD, "2020", 45_000_000),
                _reporting(_SOM, "2019", 99_000_000),
            ],
            _ranked("Nigeria", "US$127 million", "South Sudan", "US$45 million")
            + "; 2 of 3 series report 2020.",
            id="several-some-report-the-latest-period",
        ),
        pytest.param(
            [_reporting(_SSD, "2020", 45_000_000), _reporting(_NGA, "2020", 126_800_000)],
            _ranked("Nigeria", "US$127 million", "South Sudan", "US$45 million") + ".",
            id="several-all-report-the-latest-period",
        ),
        pytest.param(
            [_reporting(_NGA, "2019", 126_800_000), _unreported(_SSD)],
            f"{_OF} Nigeria stood at US$127 million (current prices) in 2019; 1 of 2 series reports"
            " 2019.",
            id="one-of-several-reports",
        ),
        pytest.param(
            [_reporting(_NGA, "2020", 5e6), _reporting(_SSD, "2020", 5e6)],
            f"In 2020, {_GROSS_MID} stood at US$5 million (current prices) for each of the 2"
            " series reporting it.",
            id="equal-values",
        ),
        pytest.param(
            [_reporting(_SSD, "2020", 5e6), _reporting(_NGA, "2020", 5e6), _unreported(_SOM)],
            f"In 2020, {_GROSS_MID} stood at US$5 million (current prices) for each of the 2"
            " series reporting it, out of 3.",
            id="equal-values-some-report",
        ),
        pytest.param(
            [
                _reporting(_SSD, "2020", 5e6),
                _reporting(_NGA, "2020", 5e6),
                _reporting(_SOM, "2020", 1e6),
            ],
            _ranked("Nigeria", "US$5 million", "Somalia", "US$1 million") + ".",
            id="a-tie-at-the-highest-goes-to-the-first-name",
        ),
        pytest.param(
            [
                _reporting(_SOM, "2020", 9e6),
                _reporting(_SSD, "2020", 1e6),
                _reporting(_NGA, "2020", 1e6),
            ],
            _ranked("Somalia", "US$9 million", "Nigeria", "US$1 million") + ".",
            id="a-tie-at-the-lowest-goes-to-the-first-name",
        ),
        pytest.param(
            [_reporting(_NGA, "2020", 126_800_000, partial=True)],
            f"{_OF} Nigeria stood at US$127 million (current prices) in 2020 (partial year).",
            id="a-partial-year",
        ),
        pytest.param(
            [_reporting(_NGA, "2024-01/2024-03", 126_800_000, partial=True)],
            f"{_OF} Nigeria stood at US$127 million (current prices) in 2024-01 to 2024-03 (partial).",
            id="a-partial-quarter",
        ),
        pytest.param(
            [_reporting(_NGA, "2018/2020", 126_800_000)],
            f"{_OF} Nigeria stood at US$127 million (current prices) in 2018 to 2020.",
            id="an-interval",
        ),
        pytest.param(
            [_reporting(_SSD, "2020", 2e6), _reporting(_NGA, "2018/2021", 1e6)],
            f"{_OF} Nigeria stood at US$1 million (current prices) in 2018 to 2021; 1 of 2 series"
            " reports 2018 to 2021.",
            id="an-interval-ending-later-ranks-after-a-year",
        ),
        pytest.param(
            [_reporting(_NGA, "2019", 2e6), _reporting(_SSD, "2019-12", 1e6)],
            f"{_OF} South Sudan stood at US$1 million (current prices) in 2019-12; 1 of 2 series"
            " reports 2019-12.",
            id="of-two-grains-ending-on-one-day-the-shorter-ranks-after",
        ),
        pytest.param(
            [_reporting(_NGA, "2019", 2e6), _reporting(_SSD, "2019-06", 1e6)],
            f"{_OF} Nigeria stood at US$2 million (current prices) in 2019; 1 of 2 series reports 2019.",
            id="a-year-ranks-after-a-month-it-ends-after",
        ),
        pytest.param(
            [
                _reporting(
                    _NGA,
                    "2020",
                    126_800_000,
                    unit=SimpleUnit(currency="USD", prices="constant", base_year=2023),
                )
            ],
            f"{_OF} Nigeria stood at US$127 million (constant 2023 prices) in 2020.",
            id="currency-in-constant-prices",
        ),
        pytest.param(
            [_reporting(_NGA, "2020", 4.2, unit=SimpleUnit(ref="Percent"))],
            f"{_OF} Nigeria stood at 4.2% in 2020.",
            id="a-percentage",
        ),
        pytest.param(
            [
                _reporting(
                    _NGA,
                    "2020",
                    5_000_000,
                    unit=SimpleUnit(
                        currency="NGN", prices="constant", base_year=2024, deflation_basis="donor"
                    ),
                )
            ],
            f"{_OF} Nigeria stood at 5 million Nigerian naira (constant 2024 donor prices) in 2020.",
            id="a-structured-unit",
        ),
        pytest.param(
            [_reporting(None, "2020", 1e6)],
            f"{_GROSS_LABEL} stood at US$1 million (current prices) in 2020.",
            id="a-series-no-coordinate-names-apart-from-its-variable",
        ),
        pytest.param(
            [_reporting(_NGA, "2020", 1e6, variable="dc/unlabelled")],
            "Gross disbursements for Nigeria stood at US$1 million (current prices) in 2020.",
            id="an-unlabelled-variable-leaves-the-measure-as-subject",
        ),
        pytest.param(
            [_reporting(_NGA, "2020", 2e6), _reporting(_NGA, "2020", 1e6, variable=_ODA_NET)],
            _ranked(
                _GROSS_MID,
                "US$2 million",
                "official development assistance (net disbursements)",
                "US$1 million",
                subject="gross disbursements",
            )
            + ".",
            id="series-of-several-variables-are-named-by-them-under-the-measure",
        ),
        pytest.param(
            [_reporting(_NGA, "2020", 2e6), _reporting(_NGA, "2020", 1e6, source=_DAC1)],
            _ranked("Nigeria (OECD CRS)", "US$2 million", "Nigeria (OECD DAC1)", "US$1 million")
            + ".",
            id="two-sources-are-told-apart-by-their-labels",
        ),
        pytest.param(
            [_reporting(_NGA, "2020", 2e6), _reporting(_NGA, "2020", 1e6, method="Estimated")],
            _ranked("Nigeria", "US$2 million", "Nigeria (estimated)", "US$1 million") + ".",
            id="two-methods-are-told-apart-by-their-labels",
        ),
        pytest.param(
            [
                _reporting(_NGA, "2020", 3e6),
                _reporting("country/XYZ", "2020", 2e6),
                _reporting(_SSD, "2020", 1e6),
            ],
            _ranked("Nigeria", "US$3 million", "South Sudan", "US$1 million") + ".",
            id="an-unlabelled-series-the-sentence-does-not-name",
        ),
        pytest.param([_unreported(_NGA), _unreported(_SSD)], None, id="no-series-reports"),
    ],
)
def test_a_card_leads_with_its_latest_reported_figure(series: list[Any], lead: str | None) -> None:
    card = _lead_card(*series)

    assert card["lead"] == lead
    assert "lead" not in card["gaps"]


@pytest.mark.parametrize(
    ("series", "words"),
    [
        pytest.param(
            [
                _reporting(_NGA, "2020", 126_800_000),
                _reporting(_SSD, "2020", 45_000_000, unit=SimpleUnit(ref="CurrencyEUR")),
            ],
            {},
            id="units-that-do-not-compare",
        ),
        pytest.param(
            [_reporting("country/XYZ", "2020", 1e6)], {}, id="a-named-series-no-label-names"
        ),
        pytest.param(
            [_reporting(_NGA, "2020", 2e6), _reporting(_NGA, "2020", 1e6, source="dc/unnamed")],
            {},
            id="a-facet-no-label-names",
        ),
        pytest.param(
            [_reporting(_NGA, "2020", 2e6), _reporting(_NGA, "2020", 1e6, source="dc/unnamed")],
            {"dc/unnamed": "dc/unnamed"},
            id="a-source-named-only-by-its-dcid",
        ),
        pytest.param(
            [
                _reporting(_NGA, "2020", 2e6),
                _reporting(_NGA, "2020", 1e6).model_copy(update={"id": "s_twin"}),
            ],
            {},
            id="two-series-nothing-tells-apart",
        ),
        pytest.param([_reporting(_NGA, "2020", 1e6)], {_NGA: "x" * 300}, id="past-the-bound"),
        pytest.param([_reporting(_NGA, "2020", 1e28)], {}, id="a-value-with-no-words"),
    ],
)
def test_a_figure_the_rules_cannot_word_leaves_the_lead_a_gap(
    series: list[Any], words: dict[str, str]
) -> None:
    card = _lead_card(*series, words=words)

    assert card["lead"] is None
    assert "lead" in card["gaps"]


_ODA_HEALTH = "ODA_GrossDisbursements_Health"
_HEALTH_LABEL = "Gross ODA disbursements for health"
_IDA, _WB = "InternationalDevelopmentAssociation", "WorldBank"
_IDA_NAME = "International Development Association"
_ODA_FAMILY = VersionRef(
    id=f"spec_{'3' * 32}", content_version=f"cv_{'3' * 32}", label="Gross ODA disbursements"
)
_OPS_INPUT = VersionRef(
    id="ops_0a0b0c0d0e0f1a1b",
    content_version="ocv_0a0b0c0d0e0f1a1b",
    label="Gross ODA disbursements",
)


def _input(version: VersionRef, variable: str | None) -> DescriptionRecord:
    """The held record of input `version`, which resolved to `variable` (`None` for several)."""
    return dataset_record(
        variables=variable_facts([], variable=variable, fixed=[]),
        id=version.id,
        content_version=version.content_version,
    )


_ODA_INPUT = _input(ODA, _ODA_GROSS)
_INPUTS = (_ODA_INPUT, _input(GNI, "Amount_EconomicActivity_GrossNationalIncome"))
_FAMILY_INPUT = (_input(_ODA_FAMILY, None),)
_NAMED_FAMILY_INPUT = (
    dataset_record(
        variables=variable_facts([], variable=None),
        id=_ODA_FAMILY.id,
        content_version=_ODA_FAMILY.content_version,
    ),
)
_STALE_ODA_INPUT = _input(ODA, _ODA_GROSS).model_copy(update={"content_version": f"cv_{'9' * 32}"})
_HELD_OPS_INPUT = computed_record(steps=[], caveats=[], inputs=[ODA]).model_copy(
    update={"id": _OPS_INPUT.id}
)
_PERCENT = SimpleUnit(ref="Percent")
_B = f"{_OF} Nigeria stood at US$1 million (current prices) in 2020."


def _one_series(
    value: float = 1e6,
    *,
    unit: Unit = USD,
    period: str = "2020",
    variable: str = _ODA_GROSS,
    name: str = "s_one",
    **coordinates: str,
) -> DrawnSeries:
    """A drawn series of `variable` at `coordinates`, by default to Nigeria, reporting `value`
    in `unit` at `period`."""
    held = coordinates or {"recipient": _NGA}
    drawn = drawn_series(
        name,
        {"stat_var": variable, **held},
        latest=ReportedValue(period=period, value=value, partial=False),
    )
    return drawn.model_copy(update={"unit": unit})


def _on(op: str, step_input: str, step_id: str = "s2", unit: Unit = None, **params: Any) -> Step:
    """Step `step_id` applying `op` with `params` to `step_input`, stating `unit` when given."""
    stated = {} if unit is None else {"unit": unit}
    return Step(id=step_id, op=op, input=step_input, params=params, **stated)


def _pair(op: str, first: str, second: str, unit: Unit = None) -> Step:
    """Two-sided step `s3`: numerator and denominator for a quotient or share, left and
    right otherwise."""
    roles = ("numerator", "denominator") if op in ("quotient", "share") else ("left", "right")
    stated = {} if unit is None else {"unit": unit}
    return Step(id="s3", op=op, inputs=dict(zip(roles, (first, second), strict=True)), **stated)


def _over(*versions: VersionRef) -> list[Step]:
    """A retrieve `s1`, `s2`, ... of each of `versions`."""
    return [retrieve(f"s{n}", version) for n, version in enumerate(versions, start=1)]


def _retrieved(**update: Any) -> list[Step]:
    """A retrieve `s1` of ODA carrying `update`."""
    return [retrieve("s1", ODA).model_copy(update=update)]


_REPORTERS_SUMMED_SCHEMA = 4
"""The first schema version a record whose step carries `reporters_summed` takes."""
_VALUE_ABOVE = {"column": "value", "op": "gt", "operand": 1_000_000}
_FROM_2010 = {"column": "time_period", "op": "ge", "operand": "2010"}
_RECIPIENT_IN = {"kind": "category_match", "column": "recipient", "values": [_NGA]}
_REPORTER_IN = {"kind": "category_match", "column": "reporter", "values": [_WB]}
_HEALTH_ONLY = {"kind": "category_match", "column": "stat_var", "values": [_ODA_HEALTH]}
_TWO_RECIPIENTS = [_one_series(), _one_series(period="2019", name="s_two", recipient=_SSD)]


@pytest.mark.parametrize(
    ("steps", "inputs", "series", "lead"),
    [
        pytest.param(_over(ODA), (_ODA_INPUT,), [_one_series()], _B, id="a-retrieve"),
        pytest.param(
            [*_over(ODA), _on("filter", "s1", predicates=[_FROM_2010])],
            (_ODA_INPUT,),
            _TWO_RECIPIENTS,
            _B,
            id="a-filter-on-years-leaves-out-the-count-of-series-reporting",
        ),
        pytest.param(
            [*_over(ODA), _on("filter", "s1", predicates=[_REPORTER_IN])],
            (_ODA_INPUT,),
            _TWO_RECIPIENTS,
            _B,
            id="a-filter-on-a-reporter-leaves-out-the-count-of-series-reporting",
        ),
        pytest.param(
            [
                *_over(ODA),
                _on(
                    "filter",
                    "s1",
                    predicates=[
                        {
                            "kind": "category_match",
                            "column": "observationAbout_type",
                            "values": ["country"],
                        }
                    ],
                ),
            ],
            (_ODA_INPUT,),
            [
                _one_series(observationAbout=_NGA),
                _one_series(period="2019", name="s_two", observationAbout=_SSD),
            ],
            f"{_OF} Nigeria stood at US$1 million (current prices) in 2020; 1 of 2 series reports 2020.",
            id="a-filter-on-an-entity-roles-type-column-keeps-the-count",
        ),
        pytest.param(
            [*_over(ODA), _on("rank", "s1", per_period=True, limit=1)],
            (_ODA_INPUT,),
            [_one_series(80.0, unit=_PERCENT)],
            f"{_OF} Nigeria stood at 80% in 2020.",
            id="a-top-one-of-stored-percentages",
        ),
        pytest.param(
            [*_over(ODA), _on("rank", "s1", per_period=True, limit=5)],
            (_ODA_INPUT,),
            _TWO_RECIPIENTS,
            _B,
            id="a-top-five-leaves-out-the-count-of-series-reporting",
        ),
        pytest.param(
            [*_over(ODA), _on("filter", "s1", predicates={"column": "value"})],
            (_ODA_INPUT,),
            [_one_series()],
            None,
            id="a-filter-whose-predicates-are-not-a-list",
        ),
        pytest.param(
            [*_over(ODA), _on("rank", "s1", per_period=True, limit=True)],
            (_ODA_INPUT,),
            [_one_series()],
            None,
            id="a-rank-whose-limit-is-a-bool",
        ),
        pytest.param(
            [*_over(ODA), _on("filter", "s1", predicates=[_VALUE_ABOVE])],
            (_ODA_INPUT,),
            [_one_series(2e6), _one_series(name="s_two", recipient=_SSD)],
            None,
            id="highest-and-lowest-above-a-threshold-have-no-sentence",
        ),
        pytest.param(
            [*_over(ODA), _on("filter", "s1", predicates=[_RECIPIENT_IN])],
            (_ODA_INPUT,),
            [
                _one_series(2e6, recipient=_NGA, financingProvider=_IDA),
                _one_series(name="s_two", recipient=_NGA, financingProvider=_WB),
            ],
            f"In 2020, {_IDA_NAME} had the highest {_GROSS_MID}, at US$2 million (current"
            " prices), and World Bank the lowest, at US$1 million (current prices).",
            id="series-are-named-by-what-tells-them-apart",
        ),
        pytest.param(
            _over(ODA),
            (_ODA_INPUT,),
            [_one_series(recipient=_NGA, financingProvider=_IDA)],
            f"{_OF} Nigeria / {_IDA_NAME} stood at US$1 million (current prices) in 2020.",
            id="one-series-is-named-by-its-entities",
        ),
        pytest.param(
            _over(_ODA_FAMILY),
            _NAMED_FAMILY_INPUT,
            [_one_series(variable=_ODA_HEALTH)],
            f"{_HEALTH_LABEL} for Nigeria stood at US$1 million (current prices) in 2020.",
            id="a-family-input-with-a-measure-is-named-by-the-variable-drawn",
        ),
        pytest.param(
            [*_over(_ODA_FAMILY), _on("filter", "s1", predicates=[_HEALTH_ONLY])],
            _NAMED_FAMILY_INPUT,
            [_one_series(variable=_ODA_HEALTH)],
            f"{_HEALTH_LABEL} for Nigeria stood at US$1 million (current prices) in 2020.",
            id="a-filter-to-one-variable-of-a-family-with-a-measure-names-the-variable",
        ),
        pytest.param(
            [*_over(_ODA_FAMILY), _on("filter", "s1", predicates=[_HEALTH_ONLY])],
            _FAMILY_INPUT,
            [_one_series(variable=_ODA_HEALTH)],
            None,
            id="a-retrieved-version-with-no-measure-has-no-subject",
        ),
        pytest.param(
            _over(ODA),
            (_ODA_INPUT,),
            [
                _one_series(variable=_ODA_HEALTH),
                _one_series(period="2019", variable=_ODA_GROSS, name="s_two"),
            ],
            None,
            id="series-of-two-variables-have-no-subject",
        ),
        pytest.param(_over(ODA), (), [_one_series()], None, id="an-input-not-held"),
        pytest.param(
            _over(ODA),
            (_STALE_ODA_INPUT,),
            [_one_series()],
            None,
            id="an-input-held-at-another-content-version",
        ),
        pytest.param(
            _retrieved(summed=Summed(count=2, variables=[])),
            (_ODA_INPUT,),
            [_one_series()],
            None,
            id="a-summed-retrieve",
        ),
        pytest.param(
            _retrieved(options={"groupby": {"by": ["recipient"]}}),
            (_ODA_INPUT,),
            [_one_series()],
            None,
            id="a-retrieve-grouped-by",
        ),
        pytest.param(
            _retrieved(reporters_summed=True),
            (_ODA_INPUT,),
            [_one_series()],
            None,
            id="a-retrieve-of-overlapping-reporters",
        ),
        pytest.param(
            [*_over(ODA), _on("rank", "s1", per_period=True)],
            (_ODA_INPUT,),
            [_one_series(3, unit=None)],
            None,
            id="rank-positions",
        ),
        pytest.param(
            [*_over(ODA), _on("rank", "s1", limit=1)],
            (_ODA_INPUT,),
            [_one_series()],
            None,
            id="a-rank-over-the-whole-window",
        ),
        pytest.param(
            [
                *_over(ODA),
                _on("aggregate", "s1", unit=USD, aggregation="sum", group_by=["time_period"]),
            ],
            (_ODA_INPUT,),
            [_one_series()],
            None,
            id="an-aggregate",
        ),
        pytest.param(
            [*_over(ODA), _on("rank", "s1", unit=USD, aggregation="sum", limit=1)],
            (_ODA_INPUT,),
            [_one_series()],
            None,
            id="a-rank-with-an-aggregation",
        ),
        pytest.param(
            [*_over(ODA, GNI), _pair("quotient", "s1", "s2", unit=PER_USD)],
            _INPUTS,
            [_one_series(0.042, unit=PER_USD_CELL)],
            None,
            id="a-quotient",
        ),
        pytest.param(
            [*_over(ODA, GNI), _pair("share", "s1", "s2")],
            _INPUTS,
            [_one_series(4.2, unit=_PERCENT)],
            None,
            id="a-share",
        ),
        pytest.param(
            [*_over(ODA), _on("growth", "s1", unit=USD, change="absolute")],
            (_ODA_INPUT,),
            [_one_series(period="2015/2020")],
            None,
            id="a-growth",
        ),
        pytest.param(
            [*_over(ODA, GNI), _pair("sum", "s1", "s2", unit=USD)],
            _INPUTS,
            [_one_series()],
            None,
            id="a-two-sided-sum",
        ),
        pytest.param(
            _over(_OPS_INPUT),
            (_HELD_OPS_INPUT,),
            [_one_series()],
            None,
            id="a-retrieve-of-ops",
        ),
        pytest.param(
            [*_over(ODA, GNI), _on("filter", "s1", "s3", predicates=[_FROM_2010])],
            _INPUTS,
            [_one_series()],
            None,
            id="several-inputs",
        ),
    ],
)
def test_a_computed_card_leads_only_with_stored_values(
    steps: list[Step],
    inputs: tuple[DescriptionRecord, ...],
    series: list[DrawnSeries],
    lead: str | None,
) -> None:
    """A card drawn from a computed version leads as a dataset version's card does when its
    steps are one retrieve of a held `spec_` input followed by filters and per-period
    ranks with a limit, which keep its stored values, with the label of the measure of the
    version it retrieves as the subject. A rank limit, a value filter, or a filter on a column that is
    neither the variable nor an entity role drops the count of series reporting and any
    sentence naming several. Any other chain leaves the lead a gap."""
    versions = [step.input for step in steps if isinstance(step.input, VersionRef)]
    record = DescriptionRecord.model_validate(
        computed_record(steps=[], caveats=[], inputs=versions).model_dump()
        | {"schema_version": _REPORTERS_SUMMED_SCHEMA, "steps": steps}
    )
    columns = list(
        dict.fromkeys(
            coordinate.column
            for one in series
            for coordinate in one.coordinates
            if coordinate.column != "stat_var"
        )
    )
    labels = _LEAD_WORDS | {
        _NGA: "Nigeria",
        _SSD: "South Sudan",
        _IDA: _IDA_NAME,
        _WB: "World Bank",
        _ODA_HEALTH: _HEALTH_LABEL,
    }
    card = checked_card_description(
        record,
        selection_facts(*series, entity_columns=columns),
        _words_labelling(labels),
        inputs=inputs,
    )

    assert "measure" not in card["about"]
    assert card["lead"] == lead
    assert ("lead" in card["gaps"]) is (lead is None)


_PER_PERSON = ComposedUnit(
    numerator=SimpleUnit(ref="CurrencyUSD"),
    denominator=VariableSide(stat_var="Count_Person", label="Population"),
)


@pytest.mark.parametrize(
    ("value", "unit", "words"),
    [
        pytest.param(126_800_000, SimpleUnit(ref="CurrencyUSD"), "US$127 million", id="usd"),
        pytest.param(126_500_000, SimpleUnit(ref="CurrencyUSD"), "US$127 million", id="half-up"),
        pytest.param(999_960, SimpleUnit(ref="CurrencyUSD"), "US$999,960", id="in-full"),
        pytest.param(
            999_999.7, SimpleUnit(ref="CurrencyUSD"), "US$1 million", id="rounds-up-to-a-million"
        ),
        pytest.param(1.2e12, SimpleUnit(ref="CurrencyUSD"), "US$1.2 trillion", id="trillion"),
        pytest.param(2_345_678_901, SimpleUnit(ref="CurrencyEUR"), "€2.35 billion", id="eur"),
        pytest.param(1_523, SimpleUnit(ref="INR"), "1,523 Indian rupees", id="currency-noun"),
        pytest.param(1, SimpleUnit(currency="KES"), "1 Kenyan shilling", id="currency-noun-one"),
        pytest.param(
            -1, SimpleUnit(currency="KES"), "-1 Kenyan shillings", id="currency-noun-minus-one"
        ),
        pytest.param(
            1_200_000,
            SimpleUnit(currency="XDR", label="Special drawing rights"),
            "1.2 million Special drawing rights",
            id="a-currency-no-noun-names-takes-its-label",
        ),
        pytest.param(1_200_000, SimpleUnit(currency="XDR"), "1.2 million XDR", id="else-its-code"),
        pytest.param(
            -5_250_000_000_000,
            SimpleUnit(ref="SDG_CU_USD"),
            "-US$5.25 trillion (current prices)",
            id="registry-priced-and-negative",
        ),
        pytest.param(4.2, SimpleUnit(ref="SDG_PERCENT"), "4.2%", id="percent"),
        pytest.param(1_234.5, SimpleUnit(ref="Percent"), "1,235%", id="percent-half-up"),
        pytest.param(0.3158, SimpleUnit(ref="RelativeChange"), "+31.6%", id="relative-change-rise"),
        pytest.param(-0.125, SimpleUnit(ref="RelativeChange"), "-12.5%", id="relative-change-fall"),
        pytest.param(1_523.7, None, "1,524", id="decimals-round-to-the-units"),
        pytest.param(-45_600, None, "-45,600", id="negative-in-full"),
        pytest.param(32.14, SimpleUnit(ref="Per1000Persons"), "32.1 per 1,000 people", id="rate"),
        pytest.param(
            12_340,
            SimpleUnit(ref="KilowattHour", label="Kilowatt hours"),
            "12,340 kilowatt hours",
            id="labelled-unit",
        ),
        pytest.param(63.8, SimpleUnit(ref="Year", label="Year"), "63.8 years", id="unit-plural"),
        pytest.param(1, SimpleUnit(ref="Year", label="Year"), "1 year", id="unit-singular"),
        pytest.param(
            1_234_567, SimpleUnit(ref="Year", label="Year"), "1.23 million years", id="unit-large"
        ),
        pytest.param(
            1.04, SimpleUnit(ref="Year", label="Year"), "1.04 years", id="unit-only-one-is-singular"
        ),
        pytest.param(
            1, SimpleUnit(ref="Person", label="people"), "1 person", id="unit-plural-noun-one"
        ),
        pytest.param(1, SimpleUnit(ref="Year", label="Years"), "1 year", id="unit-plural-year-one"),
        pytest.param(
            7, SimpleUnit(ref="Person", label="people"), "7 people", id="unit-plural-noun"
        ),
        pytest.param(7, SimpleUnit(ref="Day", label="DAY"), "7 DAYS", id="unit-upper-case"),
        pytest.param(
            7, SimpleUnit(ref="Index", label="Index"), "7 index", id="unit-no-countable-noun"
        ),
        pytest.param(7, SimpleUnit(ref="Kilogram", label="kg"), "7 kg", id="unit-symbol-stays"),
        pytest.param(
            7,
            SimpleUnit(ref="TonneCO2Eq", label="tonnes CO2 equivalent"),
            "7 tonnes CO2 equivalent",
            id="unit-outside-the-table-stays",
        ),
        pytest.param(
            7,
            SimpleUnit(ref="TonneOilEq", label="Tonnes of oil equivalent"),
            "7 tonnes of oil equivalent",
            id="unit-phrase-stays",
        ),
        pytest.param(
            0.042,
            PER_USD,
            "US$0.042 per US dollar",
            id="composed-over-a-currency-reads-its-singular-noun",
        ),
        pytest.param(
            2_100,
            ComposedUnit(
                numerator=SimpleUnit(ref="CurrencyUSD"),
                denominator=SimpleUnit(ref="Person", label="people"),
            ),
            "US$2,100 per person",
            id="composed-over-a-plural-label-reads-it-singular",
        ),
        pytest.param(
            2_100,
            _PER_PERSON,
            "US$2,100 per population",
            id="composed-over-a-variable-the-index-does-not-list",
        ),
        pytest.param(
            2_100,
            ComposedUnit(
                numerator=SimpleUnit(currency="USD", prices="constant", base_year=2023),
                denominator=VariableSide(stat_var="Count_Person", label="Population"),
            ),
            "US$2,100 per population (constant 2023 prices)",
            id="composed-price-basis-after-per",
        ),
        pytest.param(0.00012345, None, "0.000123", id="no-unit-small"),
        pytest.param(0, None, "0", id="zero"),
        pytest.param(
            999_400_000_000_000, SimpleUnit(ref="CurrencyUSD"), "US$999 trillion", id="largest"
        ),
        pytest.param(1e28, SimpleUnit(ref="CurrencyUSD"), None, id="a-thousand-trillion-or-more"),
    ],
)
def test_a_value_reads_in_words(value: float, unit: Unit, words: str | None) -> None:
    from dfo_data_tools.description.text.lead_text import value_words

    assert value_words(value, unit, todays_words()) == words


def test_a_value_per_person_reads_per_person() -> None:
    """A composed unit over a variable the code index lists as a count of people reads "per
    person"; one over a constrained count keeps its label."""
    from dfo_data_tools.description.text.lead_text import value_words
    from dfo_data_tools.indexes.code_index.model.types import StatVarRow

    def count(dcid: str, constraints: dict[str, str]) -> StatVarRow:
        return StatVarRow(
            dcid=dcid,
            population_type="Person",
            measured_property="count",
            stat_type="measuredValue",
            measurement_qualifier=None,
            measurement_denominator=None,
            observation_properties=(),
            constraint_properties=constraints,
        )

    index = CodeIndex(
        stamp=INDEX.stamp,
        declarations=[],
        codes=[],
        statvars=[count("Count_Person", {}), count("Count_Person_Female", {"gender": "Female"})],
    )
    words = replace(todays_words(), index=index)

    def per(stat_var: str, label: str) -> str | None:
        unit = ComposedUnit(
            numerator=SimpleUnit(ref="CurrencyUSD"),
            denominator=VariableSide(stat_var=stat_var, label=label),
        )
        return value_words(2_100, unit, words)

    assert per("Count_Person", "Population") == "US$2,100 per person"
    assert per("Count_Person_Female", "Female population") == "US$2,100 per female population"


def test_a_version_s_description_over_the_gaps_cap_warns_once_per_process(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A version whose description holds more gaps than the kit's cap, here two sums of 64
    variables no vocabulary labels, logs a warning the first time this process describes it
    and at DEBUG after that, each record carrying the count."""
    from dfo_data_tools.description.text import compose

    monkeypatch.setattr(compose, "OVER_CAP_WARNED", set())
    steps = [
        Step(
            id=f"m{n}",
            op="sum_variables",
            policy="sum_family_members",
            summed=Summed(
                count=64, variables=[StepRef(ref=f"dc/var/m{n}_{i:02d}") for i in range(64)]
            ),
        )
        for n in (1, 2)
    ]
    record = dataset_record(variables=variable_facts(WORKED_DIMENSIONS), steps=steps)

    with caplog.at_level("DEBUG", logger="dfo_data_tools.description.text.compose"):
        for _ in range(2):
            describe_version(record, todays_words())

    logged = [one for one in caplog.records if "description_gaps" in one.__dict__]
    assert [one.levelname for one in logged] == ["WARNING", "DEBUG"]
    assert all(one.__dict__["description_gaps"] > compose.MAX_GAPS for one in logged)
