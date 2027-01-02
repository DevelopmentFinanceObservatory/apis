"""A word a table notes (`DatasetDeclaration.noted_words`) is read on a part answering from that
table, and the answer states the note.

The test index gives the CRS no reader for "aid", unlike the packaged one, so a CRS part refuses on
the word. The binder nominates every menu shape, as Jev pools them.
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import cast

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import SLOT_DEFAULTED
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_data_tools.indexes.code_index.model.types import CodeRow, NotedWord, StatedWord
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from search.engine.region import pipeline
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import ResolveState
from tests.apis.search.support._binders import MenuRecordingBinder, elected_reply
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.search.test_recall_reading_families import (
    CLIMATE,
    CLIMATE_ADAPTATION,
    CLIMATE_TOTAL,
    CODES,
    CRS,
    CRS_HEALTH,
    DAC1,
    DAC1_COMMITMENTS,
    DEU,
    KEN,
    ROWS,
    SYSTEMS,
    TOTAL,
    dataset,
    families_coverage,
    families_graph,
    families_index,
    flow,
    obligation,
)
from tests.apis.search.test_rival_held_qualifiers import Reply
from tests.apis.search.test_same_shape import role_bound_region
from tests.data_tools.release.support import serving_index
from tests.fixtures import make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_NOTE = "The figure counts other official flows as well as ODA."
_NOTED = ("aid", "oda", "official development assistance")
_DATASETS = (
    dataclasses.replace(dataset(CRS, 0), house_default_for=("recipient",)),
    dataset(DAC1, 1),
    dataclasses.replace(
        dataset(CLIMATE, 2),
        noted_words=tuple(NotedWord(word=word, note=_NOTE) for word in _NOTED),
    ),
)
_ODA_FLOW = CodeRow(
    dcid="CRSTypeOfFlow10",
    code_system="crsTypeOfFlow",
    code="10",
    label="official development assistance",
    synonyms=("ODA",),
    parent=None,
)
_CRS_ODA_AGRICULTURE = flow(
    "TESTFIXTURE/Noted/CrsOdaAgriculture",
    {"crsPurpose": "CRSPurposeCode311", "crsTypeOfFlow": _ODA_FLOW.dcid},
    CRS,
)
_ROWS_WITH_ODA = (*ROWS, _CRS_ODA_AGRICULTURE)


class _ElectNominating(GeminiBinder):
    def __init__(self, dcid: str) -> None:
        self._dcid = dcid

    async def bind(self, request, *, llm):
        chosen = next(
            position
            for position, shape in enumerate(request.shapes)
            if self._dcid in (shape.sv_arc_facts or ())
        )
        others = [position for position in range(len(request.shapes)) if position != chosen]
        reply = elected_reply(chosen, also_plausible=others)
        return await super().bind(request, llm=_Fixed(reply))


class _Fixed:
    def __init__(self, reply) -> None:
        self._reply = reply

    async def generate_structured(self, *, prompt, system, schema):
        return self._reply, None


def _resolve(query, variable, recalled, elect, entities):
    graph = families_graph(query, recalled, rows=_ROWS_WITH_ODA)
    index = families_index(
        (*CODES, _ODA_FLOW),
        datasets=_DATASETS,
        rows=_ROWS_WITH_ODA,
        systems={**SYSTEMS, "crsTypeOfFlow": (False, "type of flow")},
    )
    with serving_index(index):
        coverage = families_coverage(_ROWS_WITH_ODA)
        return asyncio.run(
            resolve_variable(
                variable,
                identity_version="spec1",
                entities=entities,
                date_request=None,
                detect_query=query,
                role_query=query,
                entity_roles=door_roles_for_test_query(query, entities),
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=Reply(0),
                binder=_ElectNominating(elect),
                sdmx=FakeSdmxClient(observations={}),
                base_timing={},
                coverage=coverage.snapshot(),
                source_scope=None,
            )
        )


def _answered(result) -> set[str]:
    if result.specs:
        return {member.ref.ref for spec in result.specs for member in spec.resolved.members}
    return {ref.ref for ref in result.elected_stat_vars or ()}


def _notes(result) -> list[str]:
    return [warning.message for warning in result.warnings if warning.code == SLOT_DEFAULTED]


@pytest.mark.parametrize(
    ("query", "variable", "entities", "answers"),
    [
        pytest.param(
            "adaptation aid from Germany in 2022",
            "adaptation aid",
            ["Germany"],
            CLIMATE_ADAPTATION.dcid,
            id="adaptation-aid",
        ),
        pytest.param(
            "climate aid to Kenya", "climate aid", ["Kenya"], CLIMATE_TOTAL.dcid, id="climate-aid"
        ),
        pytest.param(
            "climate ODA from Germany to Kenya",
            "climate ODA",
            ["Germany", "Kenya"],
            CLIMATE_TOTAL.dcid,
            id="climate-oda",
        ),
        pytest.param(
            "climate official development assistance from Germany to Kenya",
            "climate official development assistance",
            ["Germany", "Kenya"],
            CLIMATE_TOTAL.dcid,
            id="climate-official-development-assistance",
        ),
    ],
)
def test_aid_on_the_climate_table_is_read_and_its_note_stated(query, variable, entities, answers):
    """The dev graph's resolve recalls a climate family beside the CRS like this. The CRS leaves at
    the family election, so the recipient house default never reaches it.
    """
    recalled = ((CRS_HEALTH.dcid, 0.8), (CLIMATE_TOTAL.dcid, 0.7))
    result = _resolve(query, variable, recalled, CLIMATE_TOTAL.dcid, entities)

    assert result.status == "definite", result
    assert result.unbound_qualifiers == ()
    assert _answered(result) == {answers}
    assert _notes(result) == [_NOTE]


@pytest.mark.parametrize(
    ("query", "variable", "recalled", "entities", "status"),
    [
        pytest.param(
            "ODA from Germany in 2022",
            "ODA",
            DAC1_COMMITMENTS.dcid,
            ["Germany"],
            "definite",
            id="oda-on-dac1",
        ),
        pytest.param(
            "health aid to Kenya",
            "health aid",
            CRS_HEALTH.dcid,
            ["Kenya"],
            "no_data",
            id="health-aid-on-the-crs",
        ),
    ],
)
def test_a_table_noting_no_word_answers_as_before(query, variable, recalled, entities, status):
    result = _resolve(query, variable, ((recalled, 0.8),), recalled, entities)

    assert result.status == status, result
    assert _answered(result) == {recalled}
    assert _notes(result) == []
    if status == "no_data":
        assert [qualifier.text for qualifier in result.unbound_qualifiers] == ["aid"]


_DAC2A = "provenance/OECDDAC2A"
_IMPUTED_AID_TYPE = CodeRow(
    dcid="DAC2aAidType106",
    code_system="dac2aAidType",
    code="106",
    label="imputed multilateral ODA",
    synonyms=(),
    parent=None,
)
_BASIC_HEALTH = CodeRow(
    dcid="CRSPurposeCode122",
    code_system="crsPurpose",
    code="122",
    label="basic health",
    synonyms=(),
    parent=None,
)


def _attributed(row):
    return dataclasses.replace(row, measured_property="attributedAmount")


_CLIMATE_OBJECTIVE = {"climatePolicyObjective": TOTAL}
_IMPUTED = {"dac2aAidType": _IMPUTED_AID_TYPE.dcid}
_HEALTH = {"crsPurpose": _BASIC_HEALTH.dcid}


@pytest.mark.parametrize(
    ("query", "climate", "rival"),
    [
        pytest.param(
            "aid attributed to donors",
            _attributed(flow("TESTFIXTURE/Noted/ClimateAttributed", _CLIMATE_OBJECTIVE, CLIMATE)),
            _attributed(flow("TESTFIXTURE/Noted/Dac2aImputed", _IMPUTED, _DAC2A)),
            id="shared-measure",
        ),
        pytest.param(
            "aid commitments attributed to donors",
            _attributed(
                obligation(
                    "TESTFIXTURE/Noted/ClimateAttributedCommitments", _CLIMATE_OBJECTIVE, CLIMATE
                )
            ),
            _attributed(obligation("TESTFIXTURE/Noted/Dac2aImputedCommitments", _IMPUTED, _DAC2A)),
            id="shared-constraint-measure-word",
        ),
        pytest.param(
            "aid for basic health",
            flow(
                "TESTFIXTURE/Noted/ClimateBasicHealth", {**_CLIMATE_OBJECTIVE, **_HEALTH}, CLIMATE
            ),
            flow("TESTFIXTURE/Noted/CrsBasicHealth", _HEALTH, CRS),
            id="shared-purpose",
        ),
    ],
)
def test_a_noted_word_beside_phrases_a_rival_reads_keeps_every_family(query, climate, rival):
    rows = (*ROWS, climate, rival)
    recalled = ((climate.dcid, 0.8), (rival.dcid, 0.8))
    index = families_index(
        (*CODES, _IMPUTED_AID_TYPE, _BASIC_HEALTH),
        datasets=(
            *_DATASETS,
            dataclasses.replace(dataset(CRS, 3), id=_DAC2A, label="OECD DAC2a"),
        ),
        rows=rows,
        systems={**SYSTEMS, "dac2aAidType": (False, "aid type")},
    )
    binder = MenuRecordingBinder()
    graph = families_graph(query, recalled, rows=rows)
    with serving_index(index):
        coverage = families_coverage(rows)
        asyncio.run(
            resolve_variable(
                query,
                identity_version="spec1",
                entities=[],
                date_request=None,
                detect_query=query,
                role_query=query,
                entity_roles=door_roles_for_test_query(query, []),
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=Reply(0),
                binder=binder,
                sdmx=FakeSdmxClient(observations={}),
                base_timing={},
                coverage=coverage.snapshot(),
                source_scope=None,
            )
        )

    on_menu = {dcid for shape in binder.menus[0] for dcid in shape}
    assert {climate.dcid, rival.dcid} <= on_menu


_OECD_CLIMATE = "provenance/OECDClimateRelatedDevelopmentFinance"
_OECD_NOTE = "The OECD's figure counts other official flows as well as ODA."
_CLIMATE_AID = "climate aid to Kenya"


def _climate_aid_shared(*, oecd_opt_in: bool, one_notes: bool = True, oecd_notes: bool = True):
    shared = dataclasses.replace(CLIMATE_TOTAL, datasets=(CLIMATE, _OECD_CLIMATE))
    rows = tuple(shared if row is CLIMATE_TOTAL else row for row in _ROWS_WITH_ODA)
    oecd = dataclasses.replace(
        dataset(CLIMATE, 3),
        id=_OECD_CLIMATE,
        label="OECD Climate-related Development Finance",
        opt_in=oecd_opt_in,
        noted_words=tuple(NotedWord(word=word, note=_OECD_NOTE) for word in _NOTED)
        if oecd_notes
        else (),
    )
    datasets = (
        _DATASETS
        if one_notes
        else (
            *_DATASETS[:2],
            dataclasses.replace(
                _DATASETS[2],
                noted_words=(),
                stated_words=(StatedWord(word="aid", measured_property="amount"),),
            ),
        )
    )
    index = families_index(
        (*CODES, _ODA_FLOW),
        datasets=(*datasets, oecd),
        rows=rows,
        systems={**SYSTEMS, "crsTypeOfFlow": (False, "type of flow")},
    )
    recipient = {row.dcid: "financingRecipient" in row.observation_properties for row in rows}
    records = [
        (row.dcid, dataset, DEU, KEN if recipient[row.dcid] else ABSENT_ENTITY, [2021])
        for row in rows
        for dataset in row.datasets
    ]
    role_names = {
        dcid: RoleNames(
            donor="financingProvider", recipient="financingRecipient" if has_recipient else None
        )
        for dcid, has_recipient in recipient.items()
    }
    return shared, rows, index, records, role_names


def _first_answer(shared, rows, coverage, *, date_request=None):
    graph = families_graph(_CLIMATE_AID, ((CRS_HEALTH.dcid, 0.8), (shared.dcid, 0.7)), rows=rows)
    first = asyncio.run(
        resolve_variable(
            "climate aid",
            identity_version="spec1",
            entities=["Kenya"],
            date_request=date_request,
            detect_query=_CLIMATE_AID,
            role_query=_CLIMATE_AID,
            entity_roles=door_roles_for_test_query(_CLIMATE_AID, ["Kenya"]),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=Reply(0),
            binder=_ElectNominating(shared.dcid),
            sdmx=FakeSdmxClient(observations={}),
            base_timing={},
            coverage=FakeCoverageService(coverage).snapshot(),
            source_scope=None,
        )
    )
    return first, graph


@pytest.mark.parametrize(
    ("oecd_opt_in", "one_notes", "oecd_notes", "year", "status", "notes"),
    [
        pytest.param(
            False, True, True, None, "definite", [_NOTE], id="serving-one-of-two-noting-tables"
        ),
        pytest.param(
            True, True, True, None, "definite", [_NOTE], id="beside-an-opt-in-noting-table"
        ),
        pytest.param(True, False, True, None, "definite", [], id="serving-the-table-noting-none"),
        pytest.param(
            False,
            True,
            False,
            None,
            "definite",
            [_NOTE],
            id="serving-the-noting-table-of-a-shape-a-table-noting-none-publishes",
        ),
        pytest.param(True, True, True, 2010, "no_data", [], id="refused"),
    ],
)
def test_a_first_answer_states_the_notes_of_the_tables_it_serves(
    oecd_opt_in: bool,
    one_notes: bool,
    oecd_notes: bool,
    year: int | None,
    status: str,
    notes: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    shared, rows, index, records, role_names = _climate_aid_shared(
        oecd_opt_in=oecd_opt_in, one_notes=one_notes, oecd_notes=oecd_notes
    )
    date_request = (
        None
        if year is None
        else DateRequest(window=TimeWindow(start_year=year, end_year=year), latest=False)
    )
    with serving_index(index):
        coverage = patch_coverage(
            monkeypatch,
            records,
            role_names=role_names,
            facet_metadata={
                dataset: FacetMetadata(provenance_id=dataset, observation_period="P1Y")
                for dataset in (CRS, DAC1, CLIMATE, _OECD_CLIMATE)
            },
        )
        first, _ = _first_answer(shared, rows, coverage, date_request=date_request)

    assert first.status == status, first
    assert _notes(first) == notes
    assert [w.code for w in first.warnings if w.code == "query_qualifier_dropped"] == []


_OTHER_CLIMATE = "provenance/OtherClimateFinance"
_OTHER_CLIMATE_TOTAL = dataclasses.replace(
    flow("TESTFIXTURE/Noted/OtherClimateTotal", {"climatePolicyObjective": TOTAL}, CLIMATE),
    population_type="ClimateFinancePledge",
    datasets=(_OTHER_CLIMATE,),
)


def _noted_word_candidates(other_notes: tuple[NotedWord, ...] = ()):
    rows = (*_ROWS_WITH_ODA, _OTHER_CLIMATE_TOTAL)
    other = dataclasses.replace(
        dataset(CLIMATE, 3),
        id=_OTHER_CLIMATE,
        label="Other climate finance",
        stated_words=(StatedWord(word="aid", measured_property="amount"),),
        noted_words=other_notes,
    )
    index = families_index(
        (*CODES, _ODA_FLOW),
        datasets=(*_DATASETS, other),
        rows=rows,
        systems={**SYSTEMS, "crsTypeOfFlow": (False, "type of flow")},
    )
    recipient = {row.dcid: "financingRecipient" in row.observation_properties for row in rows}
    records = [
        (row.dcid, dataset, DEU, KEN if recipient[row.dcid] else ABSENT_ENTITY, [2021])
        for row in rows
        for dataset in row.datasets
    ]
    graph = families_graph(
        _CLIMATE_AID, ((CLIMATE_TOTAL.dcid, 0.8), (_OTHER_CLIMATE_TOTAL.dcid, 0.79)), rows=rows
    )
    return index, records, recipient, graph


def _reading_of(result, dcid: str) -> str:
    (spec_id,) = (
        spec.spec_id
        for spec in result.specs
        if [member.ref.ref for member in spec.resolved.members] == [dcid]
    )
    return spec_id


def _scoped_notes(warnings) -> list[tuple[str, str | None]]:
    return [(w.message, w.spec_id) for w in warnings if w.code == SLOT_DEFAULTED]


_OTHER_NOTE = "The other publisher counts pledges as well as disbursements."


@pytest.mark.parametrize(
    "other_notes", [False, True], ids=["other-notes-none", "other-notes-climate"]
)
def test_a_candidates_part_states_a_note_on_the_reading_it_is_true_of(
    other_notes: bool, monkeypatch: pytest.MonkeyPatch
):
    index, records, recipient, graph = _noted_word_candidates(
        (NotedWord(word="climate", note=_OTHER_NOTE),) if other_notes else ()
    )
    with serving_index(index):
        coverage = patch_coverage(
            monkeypatch,
            records,
            role_names={
                dcid: RoleNames(
                    donor="financingProvider",
                    recipient="financingRecipient" if has_recipient else None,
                )
                for dcid, has_recipient in recipient.items()
            },
            facet_metadata={
                dataset: FacetMetadata(provenance_id=dataset, observation_period="P1Y")
                for dataset in (CRS, DAC1, CLIMATE, _OTHER_CLIMATE)
            },
        )
        first = asyncio.run(
            resolve_variable(
                "climate aid",
                identity_version="spec1",
                entities=["Kenya"],
                date_request=None,
                detect_query=_CLIMATE_AID,
                role_query=_CLIMATE_AID,
                entity_roles=door_roles_for_test_query(_CLIMATE_AID, ["Kenya"]),
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=Reply(0),
                binder=_ElectNominating(CLIMATE_TOTAL.dcid),
                sdmx=FakeSdmxClient(observations={}),
                base_timing={},
                coverage=FakeCoverageService(coverage).snapshot(),
                source_scope=None,
            )
        )
        assert first.status == "candidates", first
        one = _reading_of(first, CLIMATE_TOTAL.dcid)
        noted = [(_NOTE, one)]
        if other_notes:
            noted.append((_OTHER_NOTE, _reading_of(first, _OTHER_CLIMATE_TOTAL.dcid)))
        assert _scoped_notes(first.warnings) == noted


def test_a_definite_answer_states_each_note_once_however_many_specs_serve_it(
    monkeypatch: pytest.MonkeyPatch,
):
    note = Warning(code=SLOT_DEFAULTED, severity="warn", message="Counts OOF as well as ODA.")
    monkeypatch.setattr(pipeline, "question_noted_words", lambda _state: ("aid",))
    monkeypatch.setattr(pipeline, "noted_warnings", lambda _spec, _words, spec_id: [note])
    region = role_bound_region(
        "country/KEN", origin_dcids=frozenset({"country/FRA"}), earliest_index=0
    )
    other = role_bound_region(
        "country/UGA", origin_dcids=frozenset({"country/FRA"}), earliest_index=0
    )
    region = dataclasses.replace(region, specs=(region.spec, other.spec))

    stated = pipeline._stating_noted_words(region, cast("ResolveState", None))

    assert [w for w in stated.warnings if w.code == SLOT_DEFAULTED] == [note]
