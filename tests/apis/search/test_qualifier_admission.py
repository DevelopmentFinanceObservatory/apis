"""Qualifier admission against candidate shapes, then binding and warnings. A synthetic index checks
code systems outside the CRS corpus.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Literal, cast
from unittest.mock import patch

import pytest

from dfo_apis.search.binding.bind import (
    CandidateMenu,
    _build_universal_bind_prompt,
)
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.bound_values import (
    held_codes,
    shape_for_part,
)
from dfo_apis.search.families.values.measure_election import (
    vocabulary_datasets,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.request import ParsedPart, SourceMention
from dfo_apis.search.reading.matches.qualifier_lookup import (
    bindable_codes,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierReadings,
    QualifierTie,
    declared_measures_named,
    governing_connectives,
    match_qualifiers,
    read_qualifiers,
)
from dfo_apis.search.reading.matches.quantity import DenominatorRead
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.render.plan import render_sentence
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.derive import derive_shapes
from dfo_apis.search.retrieval.graph_reads.interpret import Recall
from dfo_apis.search.retrieval.units.departures import warning_key
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    IndexStamp,
    MeasureValueRow,
)
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Entity, Resolved
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from search.engine.entry.parsed import interpret_parts
from search.engine.fanout import FanOutDeps, RunPolicy, run_parts
from search.engine.region.party_aliases import bound_party_spans
from search.engine.region.phase_election import _phase_settle
from search.engine.region.phase_rank_bind import (
    _admit_qualifier_matches,
    _admit_qualifier_matches_against_elected_shape,
    _admit_qualifier_ties,
    _candidate_menus,
    _coverage_records,
    _dataset_candidates,
    _dataset_stated_words,
    _filter_admitted_matches,
    _force_qualifier_bindings,
    _log_admitted_qualifiers,
    _menu_choices,
    _read_sources,
    _resolve_query_qualifiers,
    _unbindable_qualifiers,
    _undeclared_qualifiers,
)
from search.engine.region.pipeline import resolve_variable
from search.engine.region.place_spans import provider_texts
from search.engine.region.qualifier_readings import match_query_readings
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState, shape_vocabulary
from tests.apis.search import test_two_ended_menu as two_ended_menu
from tests.apis.search.support._binders import as_bound, elected_reply
from tests.apis.search.support._builders import place_sets
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.search.support._index_slots import (
    CRS,
    IATI,
    crs_flow_slot_keys,
    crs_vocabulary,
    dataset_scopes,
    dataset_vocabulary,
    own_variable_spans,
    query_qualifiers,
    read_text,
)
from tests.apis.search.support._reading import reader_of
from tests.apis.search.support._replies import NoCallLLM
from tests.apis.search.support._requirements import depart_requirements
from tests.apis.search.support._source_scopes import part_scope
from tests.apis.search.test_two_ended_menu import CRS_SV as _TWO_ENDED_CRS_SV
from tests.apis.search.test_two_ended_menu import DAC2A_ODA_SV as _TWO_ENDED_DAC2A_ODA_SV
from tests.apis.search.test_two_ended_menu import SUBJECT_SV as _TWO_ENDED_SUBJECT_SV
from tests.apis.search.test_two_ended_menu import index_row_node
from tests.apis.search.test_two_ended_menu import resolve_two_ended as _resolve_two_ended
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_REAL_INDEX = get_index()
_CRS_PROVENANCE = "provenance/OECDCreditorReportingSystem"
_DAC2A_PROVENANCE = "provenance/OECDDAC2A"


def _admit(
    variable: str,
    shapes: list[ShapeDraft],
    dropped_qualifier_phrases: list[str] | None = None,
    query_text: str | None = None,
) -> tuple[QualifierMatch, ...]:
    read = query_qualifiers(
        variable,
        dropped_qualifier_phrases or [],
        query_text=query_text,
        vocabularies=[shape_vocabulary(shape) for shape in shapes],
    )
    return _admit_qualifier_matches(shapes, read.matches)


_CRS = crs_vocabulary()


def _crs_ties(query: str) -> tuple[QualifierTie, ...]:
    return read_text(query, _REAL_INDEX, vocabularies=[_CRS]).by_vocabulary[_CRS].ties


def _shape(shape_id: str, slot_keys: tuple[SlotKeyDraft, ...]) -> ShapeDraft:
    return ShapeDraft(
        shape_id=shape_id,
        label="test shape",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="grantEquivalent",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=slot_keys,
        # A recall sample: the CRS grant-equivalent rows, whose codes tie admission reads
        # (`held_codes`).
        sv_arc_facts_complete=False,
    )


_CRS_SLOT_KEYS = (
    SlotKeyDraft(axis="what", property_dcid="crsTypeOfFlow", label="flow type"),
    SlotKeyDraft(axis="what", property_dcid="crsTypeOfFinance", label="finance type"),
    SlotKeyDraft(axis="how", property_dcid="crsPurpose", label="purpose"),
    SlotKeyDraft(axis="how", property_dcid="crsCooperationModality", label="modality"),
)
_CRS_SHAPE = _shape("crs_shape", _CRS_SLOT_KEYS)

_DEMOGRAPHIC_SHAPE = _shape(
    "demographic_shape",
    (SlotKeyDraft(axis="how", property_dcid="age", label="age group"),),
)

_CRS_SHAPE_WITH_MEASURE = _shape(
    "crs_shape_with_measure",
    (
        *_CRS_SLOT_KEYS,
        SlotKeyDraft(axis="what", property_dcid="nettingBasis", label="netting basis"),
        SlotKeyDraft(axis="what", property_dcid="financialObligationType", label="obligation type"),
    ),
)


def _by_system(matches: tuple[QualifierMatch, ...]) -> dict[str, QualifierMatch]:
    return {m.code_system: m for m in matches}


def test_plain_health_query_admits_the_purpose_qualifier():
    by_system = _by_system(_admit("ODA grants for health", [_CRS_SHAPE]))
    assert by_system["crsPurpose"].code_dcid == "CRSPurposeCode120"
    assert by_system["crsTypeOfFlow"].code_dcid == "CRSTypeOfFlow10"
    assert "crsTypeOfFinance" not in by_system
    assert "crsCooperationModality" not in by_system


def test_plain_malaria_query_admits_the_purpose_qualifier():
    by_system = _by_system(_admit("ODA grants for malaria control", [_CRS_SHAPE]))
    assert by_system["crsPurpose"].code_dcid == "CRSPurposeCode12262"
    assert "crsTypeOfFinance" not in by_system
    assert "crsCooperationModality" not in by_system


def test_standard_grants_admits_the_finance_type_qualifier():
    by_system = _by_system(_admit("ODA standard grants for health", [_CRS_SHAPE]))
    finance = by_system["crsTypeOfFinance"]
    assert finance.code_dcid == "CRSTypeOfFinance110"
    assert finance.label == "standard grant"
    assert by_system["crsPurpose"].code_dcid == "CRSPurposeCode120"


def test_modality_d02_admits_the_modality_qualifier():
    by_system = _by_system(
        _admit("ODA grants for malaria control through modality D02", [_CRS_SHAPE])
    )
    modality = by_system["crsCooperationModality"]
    assert modality.code_dcid == "CRSCooperationModalityD02"
    assert modality.source == "code"
    assert "crsTypeOfFinance" not in by_system


def test_purpose_code_120_admits_the_exact_code_qualifier():
    by_system = _by_system(
        _admit("ODA grants for records coded exactly to purpose code 120", [_CRS_SHAPE])
    )
    purpose = by_system["crsPurpose"]
    assert purpose.code_dcid == "CRSPurposeCode120"
    assert purpose.source == "code"
    assert "crsTypeOfFinance" not in by_system


def test_entities_only_query_admits_only_the_flow_qualifier():
    by_system = _by_system(_admit("ODA grants from France to Togo", [_CRS_SHAPE]))
    assert set(by_system) == {"crsTypeOfFlow"}
    assert by_system["crsTypeOfFlow"].code_dcid == "CRSTypeOfFlow10"


_COLLISION_QUERIES = (
    "welfare spending trends",
    "insurance coverage by district",
    "nutrition programs in rural areas",
    "media consumption habits",
    "radio ownership rates",
    "statistics office staffing",
    "roads maintenance budget",
    "election turnout by region",
    "gold reserves held by central banks",
    "coal production totals",
)


def test_collision_words_raw_match_a_real_crs_row():
    """A fixture cross-check: if a corpus refresh makes a collision query stop matching a code row,
    the admission test below would pass for the wrong reason.
    """
    for query in _COLLISION_QUERIES:
        assert read_text(query, _REAL_INDEX, vocabularies=[_CRS]).by_vocabulary[_CRS].matches, query


def test_collision_words_are_never_admitted_against_a_non_crs_shape():
    for query in _COLLISION_QUERIES:
        assert _admit(query, [_DEMOGRAPHIC_SHAPE]) == (), query


def test_no_capped_shape_at_all_admits_nothing():
    assert _admit("ODA standard grants for health", []) == ()


@pytest.mark.parametrize(
    ("variable", "everywhere", "own"),
    [
        (
            "population policies and reproductive health ODA",
            {"population": ["CRSTypeOfFinance4"]},
            {},
        ),
        (
            "goods donations",
            {"goods donations": ["CRSCooperationModalityJ", "CRSCooperationModalityJ01"]},
            {},
        ),
        ("gross national income", {"gross national income": ["CRSTypeOfFinance1"]}, {}),
        ("ODA", {}, {"ODA": ["CRSTypeOfFlow10"]}),
    ],
    ids=["population", "goods-donations", "gross-national-income", "held-code"],
)
def test_a_code_no_row_holds_claims_no_word_on_a_shape(variable, everywhere, own):
    """These codes (population, in-kind modalities, gross national income) are on no index row,
    itself or through a descendant, so a CRS shape's reading of itself neither matches nor ties
    them.

    The reading in every code system keeps them.
    """
    reading = read_text(variable, _REAL_INDEX, get_measure_index(), vocabularies=[_CRS])

    bindable = bindable_codes(_REAL_INDEX)
    unheld = {
        span.matched_text: sorted(row.dcid for row in span.rows)
        for span in reading.everywhere.spans
        if all(isinstance(row, CodeRow) and row.dcid not in bindable for row in span.rows)
    }
    assert unheld == everywhere
    crs_codes = {
        span.matched_text: sorted(row.dcid for row in span.rows)
        for span in reading.by_vocabulary[_CRS].spans
        if all(isinstance(row, CodeRow) for row in span.rows)
    }
    assert {text: crs_codes[text] for text in own} == own
    assert not set(crs_codes) & set(everywhere)
    assert not [
        span
        for span in reading.by_vocabulary[_CRS].spans
        if any(isinstance(row, MeasureValueRow) for row in span.rows)
        and span.matched_text == "gross"
    ]


def test_a_code_only_another_datasets_rows_hold_claims_no_word_on_a_crs_shape():
    iati = dataset_vocabulary(IATI)
    reading = read_text(
        "police ODA", _REAL_INDEX, vocabularies=[_CRS, iati], datasets=dataset_scopes(CRS, IATI)
    )

    def purposes(vocabulary: frozenset[str]) -> set[str]:
        return {
            row.dcid
            for span in reading.by_vocabulary[vocabulary].spans
            for row in span.rows
            if isinstance(row, CodeRow) and row.code_system == "crsPurpose"
        }

    assert purposes(_CRS) == set()
    assert purposes(iati) == {"CRSPurposeCode15132"}


@pytest.mark.parametrize(
    ("variable", "unavailable"),
    [
        pytest.param("police aid to Kenya", [("police", "unavailable")], id="police"),
        # "urban development" names 43032, which only IATI rows have, and 43030, which CRS rows
        # have.
        pytest.param("urban development ODA to Kenya", [], id="urban-development"),
    ],
)
def test_a_code_only_another_datasets_rows_hold_is_unavailable_on_a_crs_shape(
    variable, unavailable
):
    state = _model_choice_state(variable, [])
    records = _unbindable_qualifiers(
        variable,
        state.variable_spans_in_every_system,
        state.capped_shapes[0],
        state.variable_spans_by_vocabulary,
        named=(),
        denominators={},
    )

    assert [(record.text, record.evidence) for record in records] == unavailable


_FLOW_ROLES = ("financingProvider", "financingRecipient")


def _flow_family_shape(slots: Literal["crs", "dac2a"], measured_property: str) -> ShapeDraft:
    flow_row = next(row for row in _REAL_INDEX.statvars if row.population_type == "FinancialFlow")
    slot_keys = (
        crs_flow_slot_keys()
        if slots == "crs"
        else (SlotKeyDraft(axis="what", property_dcid="dac2aAidType", label="aid type"),)
    )
    return ShapeDraft(
        shape_id="amount",
        label="amount",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid=measured_property,
        stat_type_dcid=flow_row.stat_type,
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=slot_keys,
        declared_roles=_FLOW_ROLES,
    )


def _part_state(
    variable: str,
    shapes: list[ShapeDraft],
    recipient: Literal["country", "organisation"] | None = None,
) -> ResolveState:
    state = _vet_state(
        variable=variable,
        capped_shapes=shapes,
        chosen_shape_index=0,
        bindings=[],
        admitted_ties=(),
    )
    if recipient is not None:
        entity = Entity(dcid="country/KEN", name="Kenya", kind=recipient, graph_types=("Country",))
        state.entities = ["Kenya"]
        state.place_sets = place_sets({"Kenya": "country/KEN"})
        state.entity_roles = door_roles_for_test_query("aid to Kenya", ["Kenya"])
        state.rcl = Recall(candidates=[], resolutions={"Kenya": Resolved(entity=entity)})
    return state


@pytest.mark.parametrize(
    ("variable", "refused"),
    [
        ("OOF budget support to Kenya", []),
        ("multilateral ODA to Kenya", ["multilateral ODA"]),
        ("multilateral ODA loans to Kenya", ["multilateral ODA loans"]),
        ("bilateral ODA grants to Kenya", []),
        ("DAC1 aid type 1010", ["1010"]),
    ],
)
def test_a_part_naming_the_crs_refuses_only_terms_its_own_reading_cannot_hold(variable, refused):
    """Read in every code system, each term names a DAC1 aid type no CRS row has; "bilateral" is a
    word the CRS states of every row.
    """
    flow_row = next(row for row in _REAL_INDEX.statvars if row.population_type == "FinancialFlow")
    shape = ShapeDraft(
        shape_id="crs-amount",
        label="crs-amount",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid=flow_row.stat_type,
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=crs_flow_slot_keys(),
    )
    candidates = _dataset_candidates([shape], part_scope("provenance/OECDCreditorReportingSystem"))

    undeclared = _undeclared_qualifiers(
        variable,
        read_text(variable, _REAL_INDEX, get_measure_index()).everywhere.spans,
        candidates,
        own_variable_spans(variable, *candidates),
        state=_part_state(variable, candidates),
        named=declared_measures_named(variable),
    )

    assert [record.text for record in undeclared] == refused


@pytest.mark.parametrize(
    ("provenance", "slots", "measured_property", "variable", "recipient", "refused"),
    [
        (_CRS_PROVENANCE, "crs", "amount", "bilateral ODA grants to Kenya", None, []),
        (_CRS_PROVENANCE, "crs", "amount", "bilateral ODA to Kenya", "organisation", []),
        # DAC2a states "bilateral" only where the destination is a country.
        (_DAC2A_PROVENANCE, "dac2a", "amount", "bilateral ODA to Kenya", "country", []),
        (_DAC2A_PROVENANCE, "dac2a", "amount", "bilateral ODA", None, ["bilateral ODA"]),
        (
            _DAC2A_PROVENANCE,
            "dac2a",
            "amount",
            "bilateral ODA to Kenya",
            "organisation",
            ["bilateral ODA"],
        ),
        # No table states "multilateral", and DAC2a's imputed multilateral aid states no
        # "bilateral".
        (_CRS_PROVENANCE, "crs", "amount", "multilateral ODA to Kenya", None, ["multilateral ODA"]),
        (
            _DAC2A_PROVENANCE,
            "dac2a",
            "attributedAmount",
            "bilateral ODA to Kenya",
            "country",
            ["bilateral ODA"],
        ),
    ],
)
def test_a_part_naming_a_table_that_states_a_word_does_not_refuse_it(
    provenance, slots, measured_property, variable, recipient, refused
):
    candidates = _dataset_candidates(
        [_flow_family_shape(slots, measured_property)], part_scope(provenance)
    )

    undeclared = _undeclared_qualifiers(
        variable,
        read_text(variable, _REAL_INDEX, get_measure_index()).everywhere.spans,
        candidates,
        own_variable_spans(variable, *candidates),
        state=_part_state(variable, candidates, recipient),
        named=declared_measures_named(variable),
    )

    assert [record.text for record in undeclared] == refused


@pytest.mark.parametrize(
    ("slots", "recipient", "stated"),
    [
        ("crs", None, {"bilateral"}),
        ("dac2a", "country", {"bilateral"}),
        ("dac2a", None, set()),
    ],
)
def test_a_shape_no_candidacy_stamped_states_what_the_tables_of_its_family_state(
    slots, recipient, stated
):
    shape = _flow_family_shape(slots, "amount")
    assert shape.datasets is None

    state = _part_state("bilateral ODA", [shape], recipient)

    assert _dataset_stated_words(shape, _REAL_INDEX, state) == stated


@pytest.mark.parametrize("named_at", ["ref", "words"])
@pytest.mark.parametrize(
    ("variable", "refused"),
    [("multilateral ODA to Kenya", ["multilateral ODA"]), ("ODA to Kenya", [])],
)
def test_a_term_the_elected_crs_shape_reads_in_part_is_unavailable(named_at, variable, refused):
    """Were the term not recorded as unavailable, "multilateral" would only warn and the part would
    answer all CRS ODA to Kenya.
    """
    crs = "provenance/OECDCreditorReportingSystem"
    flow_row = next(row for row in _REAL_INDEX.statvars if row.population_type == "FinancialFlow")
    derived = ShapeDraft(
        shape_id="crs-amount",
        label="crs-amount",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid=flow_row.stat_type,
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=crs_flow_slot_keys(),
    )
    scope = part_scope(crs)
    assert scope is not None
    if named_at == "words":
        scope = dataclasses.replace(scope, mentions=(SourceMention(text="CRS", ref=crs),))
    (shape,) = _dataset_candidates([derived], scope)
    flow = SlotBindingDraft(
        axis="what", property_dcid="crsTypeOfFlow", kind="value", value_dcids=["CRSTypeOfFlow10"]
    )
    state = _vet_state(
        variable=variable,
        capped_shapes=[shape],
        chosen_shape_index=0,
        bindings=[flow],
        admitted_ties=(),
    )
    state.entities = ["Kenya"]
    state.scope = scope
    reading = read_text(
        variable, _REAL_INDEX, get_measure_index(), vocabularies=[shape_vocabulary(shape)]
    )
    state.variable_spans_in_every_system = reading.everywhere.spans
    state.variable_spans_by_vocabulary = {
        vocabulary: own.spans for vocabulary, own in reading.by_vocabulary.items()
    }

    assert asyncio.run(_phase_settle(as_bound(state))) is None
    assert state.settled_dataset() == crs
    state.bindings = list(state.bind_result.bindings)

    unbound = [q for q in _resolve_query_qualifiers(state) if q.disposition != "bound"]

    assert [(q.text, q.evidence) for q in unbound] == [(text, "unavailable") for text in refused]


def test_match_admitted_against_a_non_elected_candidate_does_not_survive_election():
    pre_bind = _admit("ODA standard grants for health", [_CRS_SHAPE])
    assert {m.code_system for m in pre_bind} == {"crsTypeOfFlow", "crsTypeOfFinance", "crsPurpose"}

    survivors = _admit_qualifier_matches_against_elected_shape(pre_bind, _DEMOGRAPHIC_SHAPE)
    assert survivors == ()


def test_match_admitted_against_the_elected_shape_survives_election():
    pre_bind = _admit("ODA standard grants for health", [_CRS_SHAPE])
    survivors = _admit_qualifier_matches_against_elected_shape(pre_bind, _CRS_SHAPE)
    assert {m.code_system for m in survivors} == {"crsTypeOfFlow", "crsTypeOfFinance", "crsPurpose"}


def test_election_drop_is_per_property_not_all_or_nothing():
    partial_shape = _shape(
        "partial_crs_shape",
        (SlotKeyDraft(axis="how", property_dcid="crsPurpose", label="purpose"),),
    )
    pre_bind = _admit("ODA standard grants for health", [_CRS_SHAPE])
    survivors = _admit_qualifier_matches_against_elected_shape(pre_bind, partial_shape)
    assert {m.code_system for m in survivors} == {"crsPurpose"}


def test_admit_qualifier_ties_promotes_when_exactly_one_row_survives_narrowing():
    ties = _crs_ties("budget support")
    assert len(ties) == 1
    purpose_only_shape = _shape(
        "purpose_only_shape",
        (SlotKeyDraft(axis="how", property_dcid="crsPurpose", label="purpose"),),
    )
    promoted, admitted_ties, _unheld = _admit_qualifier_ties(
        [purpose_only_shape], {shape_vocabulary(purpose_only_shape): ties}, holds=held_codes
    )
    assert admitted_ties == ()
    assert len(promoted) == 1
    assert promoted[0].code_system == "crsPurpose"
    assert promoted[0].code_dcid == "CRSPurposeCode510"


def test_admit_qualifier_ties_passes_through_when_two_or_more_rows_survive():
    ties = _crs_ties("budget support")
    promoted, admitted_ties, _unheld = _admit_qualifier_ties(
        [_CRS_SHAPE], {shape_vocabulary(_CRS_SHAPE): ties}, holds=held_codes
    )
    assert promoted == ()
    assert len(admitted_ties) == 1
    assert {row.code_system for row in admitted_ties[0].rows} == {
        "crsCooperationModality",
        "crsPurpose",
    }
    assert admitted_ties[0].matched_text == "budget support"


def test_admit_qualifier_ties_promotes_the_row_every_other_row_nests_under():
    ties = _crs_ties("grants")
    assert {row.code_dcid for tie in ties for row in tie.rows} == {
        "CRSTypeOfFinance100",
        "CRSTypeOfFinance110",
    }
    promoted, admitted_ties, _unheld = _admit_qualifier_ties(
        [_CRS_SHAPE], {shape_vocabulary(_CRS_SHAPE): ties}, holds=held_codes
    )
    assert admitted_ties == ()
    assert [match.code_dcid for match in promoted] == ["CRSTypeOfFinance100"]


@pytest.mark.parametrize(
    "query_text",
    [
        pytest.param("budget support", id="same-case"),
        pytest.param("Budget Support", id="other-case"),
    ],
)
def test_admit_qualifier_ties_keeps_a_tie_the_variable_and_the_query_text_both_carry_once(
    query_text: str,
):
    ties = _crs_ties("budget support")
    _promoted, admitted_ties, _unheld = _admit_qualifier_ties(
        [_CRS_SHAPE],
        {shape_vocabulary(_CRS_SHAPE): (*ties, *_crs_ties(query_text))},
        holds=held_codes,
    )
    assert admitted_ties == ties


def test_admit_qualifier_ties_drops_when_no_shape_declares_either_property():
    ties = read_qualifiers("budget support", _REAL_INDEX)[1]
    promoted, admitted_ties, _unheld = _admit_qualifier_ties(
        [_DEMOGRAPHIC_SHAPE], {shape_vocabulary(_DEMOGRAPHIC_SHAPE): ties}, holds=held_codes
    )
    assert promoted == ()
    assert admitted_ties == ()


def test_admit_qualifier_ties_narrows_a_four_row_tie_per_declaring_shape():
    ties = _crs_ties("debt relief grants")
    debt_relief = next(t for t in ties if t.matched_text == "debt relief")
    assert len(debt_relief.rows) == 4
    modality_only_shape = _shape(
        "modality_only_shape",
        (SlotKeyDraft(axis="how", property_dcid="crsCooperationModality", label="modality"),),
    )
    promoted, _admitted_ties, _unheld = _admit_qualifier_ties(
        [modality_only_shape], {shape_vocabulary(modality_only_shape): ties}, holds=held_codes
    )
    debt_relief_promoted = [m for m in promoted if m.matched_text == "debt relief"]
    assert len(debt_relief_promoted) == 1
    assert debt_relief_promoted[0].code_system == "crsCooperationModality"
    assert debt_relief_promoted[0].code_dcid == "CRSCooperationModalityF01"


def test_admit_qualifier_ties_keeps_only_the_codes_the_shapes_rows_hold():
    """ "ODA" ties CRS's flow type and DAC2a's ODA code on ONE's imputed sectors table, whose rows
    have the flow type alone.
    """
    sectors_sv = (
        "AttributedAmount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_DAC2aAidType106_"
        "CRSPurposeCode11220_Nominal"
    )
    graph = FakeGraph(nodes={sectors_sv: index_row_node(sectors_sv)}, obs={}, detect={}, resolve={})
    (sectors,) = derive_shapes(confirmed_svs=[sectors_sv], graph=graph)
    vocabulary = shape_vocabulary(sectors)
    own = read_text(
        "ODA to Kenya",
        _REAL_INDEX,
        vocabularies=[vocabulary],
        datasets=vocabulary_datasets([sectors]),
    ).by_vocabulary[vocabulary]
    assert [match.code_dcid for match in own.matches] == ["CRSTypeOfFlow10"]
    assert own.ties == ()
    ties = (
        read_text("ODA to Kenya", _REAL_INDEX, vocabularies=[vocabulary])
        .by_vocabulary[vocabulary]
        .ties
    )
    assert [{row.code_dcid for row in tie.rows} for tie in ties] == [
        {"CRSTypeOfFlow10", "DAC2aAidType206"}
    ]

    promoted, admitted_ties, _unheld = _admit_qualifier_ties(
        [sectors], {vocabulary: ties}, holds=held_codes
    )

    assert admitted_ties == ()
    assert [match.code_dcid for match in promoted] == ["CRSTypeOfFlow10"]


_DAC2A_NET_NODES = {
    row.dcid: index_row_node(row.dcid)
    for row in _REAL_INDEX.statvars
    if "provenance/OECDDAC2A" in row.datasets
    and row.constraint_properties.get("nettingBasis") == "Net"
}


@pytest.mark.parametrize(
    ("query", "entities", "variable", "recalled"),
    [
        pytest.param(
            "deaths attributed to air pollution",
            [],
            "deaths attributed to air pollution",
            (_TWO_ENDED_SUBJECT_SV, 0.9),
            id="health-question",
        ),
        pytest.param(
            "aid attributed to Kenya",
            ["Kenya"],
            "aid attributed",
            (_TWO_ENDED_DAC2A_ODA_SV, 0.9),
            id="aid-question",
        ),
    ],
)
def test_attributed_as_a_plain_verb_names_no_measure(
    query, entities, variable, recalled, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(two_ended_menu, "NODES", {**two_ended_menu.NODES, **_DAC2A_NET_NODES})
    result, _menu = _resolve_two_ended(query, entities, variable=variable, recalled=(recalled,))

    assert not [
        w
        for w in result.warnings
        if w.code == QUERY_QUALIFIER_DROPPED and "attributed" in w.message
    ]


_WOULD_REFUSE = "qualifier_coverage would_refuse "


@pytest.mark.parametrize("mode", ["log", "refuse"])
def test_a_term_naming_codes_no_row_holds_follows_the_coverage_mode(search_settings, caplog, mode):
    search_settings(qualifier_coverage=mode, move_decision_model="")
    with caplog.at_level(logging.INFO, logger="search.engine.region.phase_election"):
        result, menu = _resolve_two_ended(
            "ODA goods donations from France to Kenya",
            ["France", "Kenya"],
            variable="ODA goods donations",
            recalled=((_TWO_ENDED_CRS_SV, 0.9),),
        )

    assert menu == [(_TWO_ENDED_CRS_SV,)]
    would_refuse = [
        (line["phrase"], line["codes"])
        for r in caplog.records
        if (message := r.getMessage()).startswith(_WOULD_REFUSE)
        for line in [json.loads(message.removeprefix(_WOULD_REFUSE))]
    ]
    dropped = [w for w in result.warnings if w.code == QUERY_QUALIFIER_DROPPED]
    if mode == "log":
        assert result.no_data_reason != "qualifier_not_bound"
        assert not result.unbound_qualifiers
        assert len(dropped) == 1 and "goods donations" in dropped[0].message
        assert would_refuse == [
            ("goods donations", ["CRSCooperationModalityJ", "CRSCooperationModalityJ01"])
        ]
        return
    assert result.no_data_reason == "qualifier_not_bound"
    assert [
        (q.text, q.evidence, {ref.ref for ref in q.named}) for q in result.unbound_qualifiers
    ] == [
        (
            "goods donations",
            "unavailable",
            {"CRSCooperationModalityJ", "CRSCooperationModalityJ01"},
        )
    ]
    assert result.flagged_match
    assert would_refuse == []


def _vet_state(
    *,
    variable: str,
    capped_shapes: list[ShapeDraft],
    chosen_shape_index: int,
    bindings: list[SlotBindingDraft],
    admitted_ties: tuple[QualifierTie, ...],
    variable_matched_qualifier_phrases: frozenset[str] = frozenset(),
    query_qualifier_readings: tuple[QualifierReadings, ...] = (),
) -> ResolveState:
    return ResolveState(
        identity_version="spec1",
        variable=variable,
        entities=[],
        date_request=None,
        detect_query=variable,
        role_query=variable,
        pac=True,
        graph=cast(EngineGraphClient, None),
        resolver=cast(EntityResolver, None),
        admission=cast(Admission, None),
        llm=NoCallLLM(),
        sdmx=cast(EngineSdmxClient, None),
        deadline=None,
        pre_resolved=None,
        variable_index=0,
        include_option_coverage=False,
        include_observations=False,
        unit_text=None,
        materialise_graph=None,
        materialise_sdmx=None,
        timing={},
        warnings=[],
        capped_shapes=capped_shapes,
        query_qualifier_ties={shape_vocabulary(shape): admitted_ties for shape in capped_shapes},
        admitted_ties=admitted_ties,
        variable_matched_qualifier_phrases=variable_matched_qualifier_phrases,
        query_qualifier_readings=query_qualifier_readings,
        bind_result=elected_reply(chosen_shape_index, bindings=bindings, also_plausible=None),
        coverage=empty_coverage_snapshot(),
    )


def _run_vet(state: ResolveState) -> None:
    result = asyncio.run(_phase_settle(as_bound(state)))
    assert result is None, "expected _phase_settle to fall through"
    depart_requirements(state)


_BUDGET_SUPPORT_TIE = _crs_ties("budget support")[0]


def test_vet_election_keeps_a_single_model_elected_tie_row():
    state = _vet_state(
        variable="budget support to Kenya",
        capped_shapes=[_CRS_SHAPE],
        chosen_shape_index=0,
        bindings=[
            SlotBindingDraft(
                axis="how",
                property_dcid="crsPurpose",
                kind="value",
                value_dcids=["CRSPurposeCode510"],
            )
        ],
        admitted_ties=(_BUDGET_SUPPORT_TIE,),
        variable_matched_qualifier_phrases=frozenset({"budget support"}),
    )
    _run_vet(state)
    assert state.elected_tie_phrases == {"budget support"}
    assert state.warnings == []
    by_property = {b.property_dcid: b for b in state.bind_result.bindings}
    assert by_property["crsPurpose"].kind == "value"
    assert by_property["crsPurpose"].value_dcids == ["CRSPurposeCode510"]


def test_vet_election_drops_a_tie_the_model_never_bound():
    state = _vet_state(
        variable="budget support to Kenya",
        capped_shapes=[_CRS_SHAPE],
        chosen_shape_index=0,
        bindings=[],
        admitted_ties=(_BUDGET_SUPPORT_TIE,),
        variable_matched_qualifier_phrases=frozenset({"budget support"}),
    )
    _run_vet(state)
    assert state.elected_tie_phrases == frozenset()
    assert len(state.warnings) == 1
    assert state.warnings[0].code == QUERY_QUALIFIER_DROPPED
    assert "budget support" in state.warnings[0].message
    assert state.departure_facts == {
        warning_key(state.warnings[0]): DepartureFact(
            code="measure_not_applied", binding_ref=None, asked="budget support"
        )
    }


def test_vet_election_zero_count_stays_silent_when_the_tie_is_owned_elsewhere():
    # An empty `variable_matched_qualifier_phrases` mirrors a tie found only in a dropped phrase,
    # which the entry door already warns on.
    state = _vet_state(
        variable="ODA to Kenya",
        capped_shapes=[_CRS_SHAPE],
        chosen_shape_index=0,
        bindings=[],
        admitted_ties=(_BUDGET_SUPPORT_TIE,),
        variable_matched_qualifier_phrases=frozenset(),
    )
    _run_vet(state)
    assert state.elected_tie_phrases == frozenset()
    assert state.warnings == []


def test_vet_election_resets_an_over_narrow_conjunction_to_unbound():
    bindings = [
        SlotBindingDraft(
            axis="how",
            property_dcid="crsCooperationModality",
            kind="value",
            value_dcids=["CRSCooperationModalityA"],
        ),
        SlotBindingDraft(
            axis="how",
            property_dcid="crsPurpose",
            kind="value",
            value_dcids=["CRSPurposeCode510"],
        ),
    ]
    state = _vet_state(
        variable="budget support to Kenya",
        capped_shapes=[_CRS_SHAPE],
        chosen_shape_index=0,
        bindings=bindings,
        admitted_ties=(_BUDGET_SUPPORT_TIE,),
        variable_matched_qualifier_phrases=frozenset({"budget support"}),
    )
    _run_vet(state)
    assert state.elected_tie_phrases == frozenset()
    assert len(state.warnings) == 1
    assert state.warnings[0].code == QUERY_QUALIFIER_DROPPED
    by_property = {b.property_dcid: b for b in state.bind_result.bindings}
    assert by_property["crsCooperationModality"].kind == "unbound"
    assert by_property["crsCooperationModality"].value_dcids == []
    assert by_property["crsPurpose"].kind == "unbound"
    assert by_property["crsPurpose"].value_dcids == []


# The PPP reading is on a constraint that is in no index.
_IMF_GDP_PPP_SHAPE = dataclasses.replace(
    _shape(
        "imf_gdp_ppp",
        (
            SlotKeyDraft(
                axis="how", property_dcid="currencyConversionBasis", label="conversion basis"
            ),
        ),
    ),
    pop_type_dcid="EconomicProduction",
    meas_prop_dcid="valueAdded",
    value_labels={"PurchasingPowerParityRate": "purchasing power parity rate"},
)


@pytest.mark.parametrize(
    ("kind", "value_dcids", "dropped"),
    [
        pytest.param("value", ["PurchasingPowerParityRate"], False, id="bound-value-reads-ppp"),
        pytest.param("unbound", [], True, id="unbound-drops-ppp"),
    ],
)
def test_vet_election_counts_ppp_read_by_a_bound_constraint_value(kind, value_dcids, dropped):
    readings, owned = match_query_readings("GDP PPP")
    state = _vet_state(
        variable="GDP PPP",
        capped_shapes=[_IMF_GDP_PPP_SHAPE],
        chosen_shape_index=0,
        bindings=[
            SlotBindingDraft(
                axis="how",
                property_dcid="currencyConversionBasis",
                kind=kind,
                value_dcids=value_dcids,
            )
        ],
        admitted_ties=(),
        variable_matched_qualifier_phrases=owned,
        query_qualifier_readings=readings,
    )
    _run_vet(state)
    assert [w.code for w in state.warnings] == ([QUERY_QUALIFIER_DROPPED] if dropped else [])
    assert ("ppp" in state.satisfied_measure_phrases) is not dropped


def test_forced_binding_overrides_an_existing_llm_drafted_binding():
    existing = [
        SlotBindingDraft(
            axis="what", property_dcid="crsTypeOfFinance", kind="unbound", value_dcids=[]
        ),
        SlotBindingDraft(axis="how", property_dcid="crsPurpose", kind="unbound", value_dcids=[]),
    ]
    matches = _admit("ODA standard grants for health", [_CRS_SHAPE])
    forced, properties = _force_qualifier_bindings(
        existing, matches, _CRS_SHAPE, variable="ODA standard grants for health"
    )
    by_property = {b.property_dcid: b for b in forced}
    assert properties == {m.code_system for m in matches}
    assert by_property["crsTypeOfFinance"].kind == "value"
    assert by_property["crsTypeOfFinance"].value_dcids == ["CRSTypeOfFinance110"]
    assert by_property["crsPurpose"].kind == "value"
    assert by_property["crsPurpose"].value_dcids == ["CRSPurposeCode120"]
    assert by_property["crsTypeOfFlow"].value_dcids == ["CRSTypeOfFlow10"]
    assert len(forced) == len(by_property)


def test_forced_binding_added_when_the_llm_drafted_no_binding_at_all():
    matches = _admit("ODA grants for malaria control", [_CRS_SHAPE])
    forced, _ = _force_qualifier_bindings(
        [], matches, _CRS_SHAPE, variable="ODA grants for malaria control"
    )
    by_property = {b.property_dcid: b for b in forced}
    assert by_property["crsPurpose"].value_dcids == ["CRSPurposeCode12262"]


def test_private_development_finance_forces_its_flow_value():
    matches = _admit("private development finance to Kenya", [_CRS_SHAPE])
    forced, _ = _force_qualifier_bindings(
        [], matches, _CRS_SHAPE, variable="private development finance to Kenya"
    )
    by_property = {binding.property_dcid: binding for binding in forced}

    assert by_property["crsTypeOfFlow"].kind == "value"
    assert by_property["crsTypeOfFlow"].value_dcids == ["CRSTypeOfFlow30"]


@pytest.mark.parametrize(
    "variable",
    ["refugee costs in donor countries ODA", "ODA refugee costs in donor countries"],
)
def test_two_nested_matches_on_one_property_force_the_descendant(variable: str):
    dac1_sv = "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1010_Nominal"
    graph = FakeGraph(nodes={dac1_sv: index_row_node(dac1_sv)}, obs={}, detect={}, resolve={})
    (dac1,) = derive_shapes(confirmed_svs=[dac1_sv], graph=graph)
    matches = _admit(variable, [dac1])
    assert {m.code_dcid for m in matches if m.code_system == "dac1AidType"} == {
        "DAC1AidType1010",
        "DAC1AidType1820",
    }

    forced, _ = _force_qualifier_bindings([], matches, dac1, variable=variable)

    assert [b.value_dcids for b in forced if b.property_dcid == "dac1AidType"] == [
        ["DAC1AidType1820"]
    ]


def _crs_amount_shape() -> ShapeDraft:
    flow_row = next(row for row in _REAL_INDEX.statvars if row.population_type == "FinancialFlow")
    return ShapeDraft(
        shape_id="crs-amount",
        label="crs-amount",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid=flow_row.stat_type,
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=crs_flow_slot_keys(),
    )


_HIV_AND_130 = "HIV/AIDS and population policy, programme, and reproductive health"
_UNION = ("union", ["CRSPurposeCode13040", "CRSPurposeCode130"])
_REFINEMENT = ("refinement", ["CRSPurposeCode12262", "CRSPurposeCode120"])
_UNSUPPORTED = ("no_vocabulary", "unsupported", None)
_INCLUDING = ("union", ["CRSPurposeCode120", "CRSPurposeCode12262"])
_AFTER_EXCLUSION = ("refinement", ["CRSPurposeCode120", "CRSPurposeCode12250"])


@pytest.mark.parametrize("mode", ["log", "refuse"])
@pytest.mark.parametrize(
    ("variable", "purpose", "records", "gated"),
    [
        (
            _HIV_AND_130,
            ["CRSPurposeCode130"],
            {
                "HIV": ("bound", None, _UNION),
                "AIDS": ("bound", None, _UNION),
                "population policy, programme, and reproductive health": (
                    "bound",
                    None,
                    _UNION,
                ),
            },
            {},
        ),
        (
            "health and education ODA",
            ["CRSPurposeCode110", "CRSPurposeCode120", "CRSPurposeCode130"],
            {
                "health": ("bound", None, ("union", ["CRSPurposeCode120", "CRSPurposeCode110"])),
                "education": (
                    "bound",
                    None,
                    ("union", ["CRSPurposeCode120", "CRSPurposeCode110"]),
                ),
            },
            {},
        ),
        (
            "malaria control within health ODA",
            ["CRSPurposeCode12262"],
            {
                "malaria control": ("bound", None, _REFINEMENT),
                "health": ("bound", None, _REFINEMENT),
            },
            {},
        ),
        (
            "health excluding malaria control ODA",
            ["CRSPurposeCode120", "CRSPurposeCode130"],
            {
                "health": ("bound", None, None),
                "malaria control": ("unbound", None, None),
            },
            {"excluding malaria control": _UNSUPPORTED},
        ),
        (
            "health versus malaria control ODA",
            ["CRSPurposeCode12262"],
            {
                "health": (
                    "bound",
                    None,
                    ("refinement", ["CRSPurposeCode120", "CRSPurposeCode12262"]),
                ),
                "malaria control": (
                    "bound",
                    None,
                    ("refinement", ["CRSPurposeCode120", "CRSPurposeCode12262"]),
                ),
            },
            {"versus malaria control": _UNSUPPORTED},
        ),
        (
            "compare aid to health and education",
            None,
            {
                "health": ("unbound", None, None),
                "education": ("unbound", None, None),
                "compare aid to health": _UNSUPPORTED,
            },
            {},
        ),
        (
            "health versus education ODA",
            None,
            {
                "health": ("unbound", None, None),
                "education": ("unbound", None, None),
                "versus education": _UNSUPPORTED,
            },
            {},
        ),
        (
            "health & education ODA",
            ["CRSPurposeCode110", "CRSPurposeCode120", "CRSPurposeCode130"],
            {
                "health": ("bound", None, ("union", ["CRSPurposeCode120", "CRSPurposeCode110"])),
                "education": (
                    "bound",
                    None,
                    ("union", ["CRSPurposeCode120", "CRSPurposeCode110"]),
                ),
            },
            {},
        ),
        (
            "health including malaria control ODA",
            ["CRSPurposeCode120", "CRSPurposeCode130"],
            {
                "health": ("bound", None, _INCLUDING),
                "malaria control": ("bound", None, _INCLUDING),
            },
            {},
        ),
        (
            "ODA to Kenya excluding health",
            None,
            {"health": ("unbound", None, None)},
            {"excluding health": _UNSUPPORTED},
        ),
        (
            "health excluding malaria control versus infectious disease control ODA",
            ["CRSPurposeCode12250"],
            {
                "health": ("bound", None, _AFTER_EXCLUSION),
                "malaria control": ("unbound", None, None),
                "infectious disease control": ("bound", None, _AFTER_EXCLUSION),
            },
            {
                "excluding malaria control": _UNSUPPORTED,
                "versus infectious disease control": _UNSUPPORTED,
            },
        ),
    ],
    ids=[
        "union",
        "set",
        "refinement",
        "exclusion",
        "nested-comparison",
        "compare",
        "versus",
        "ampersand",
        "including",
        "excluding-the-only-code",
        "comparison-after-an-exclusion",
    ],
)
@pytest.mark.parametrize("query_text", [False, True], ids=["variable", "with-query-text"])
def test_two_matches_on_one_code_system_bind_by_the_connective_between_them(
    search_settings, mode, query_text, variable, purpose, records, gated
):
    search_settings(qualifier_coverage=mode)
    shape = _crs_amount_shape()
    vocabulary = shape_vocabulary(shape)
    reading = read_text(variable, _REAL_INDEX, get_measure_index(), vocabularies=[vocabulary])
    query = f"{variable} to Uganda, 2010 to 2024" if query_text else None
    state = _vet_state(
        variable=variable,
        capped_shapes=[shape],
        chosen_shape_index=0,
        bindings=[],
        admitted_ties=(),
    )
    state.variable_spans_in_every_system = reading.everywhere.spans
    state.variable_spans_by_vocabulary = {
        vocabulary: own.spans for vocabulary, own in reading.by_vocabulary.items()
    }
    state.entities = ["Kenya"]
    state.query_text = query
    state.query_qualifier_matches = query_qualifiers(
        variable, query_text=query, vocabularies=[vocabulary]
    ).matches

    _run_vet(state)
    state.bindings = list(state.bind_result.bindings)
    qualifiers = _resolve_query_qualifiers(state)

    bound = {b.property_dcid: b for b in state.bindings if b.kind != "unbound"}
    if purpose is None:
        assert "crsPurpose" not in bound
    else:
        assert bound["crsPurpose"].kind == ("value" if len(purpose) == 1 else "set")
        assert bound["crsPurpose"].value_dcids == purpose
    expected = {**records, **(gated if mode == "refuse" else {})}

    def summary(q):
        if q.evidence == "unsupported":
            return (q.disposition, q.evidence, q.operation)
        operation = (q.operation, [ref.ref for ref in q.selected]) if q.operation else None
        return (q.disposition, q.evidence, operation)

    assert {q.text: summary(q) for q in qualifiers if q.text != "ODA"} == expected
    if mode == "log":
        assert [q.text for q in _coverage_records(state, qualifiers)] == list(gated)


@pytest.mark.parametrize(
    ("variable", "phrases"),
    [
        ("health excluding malaria control ODA", ["excluding malaria control"]),
        ("ODA without the health", ["without the health"]),
        ("compare aid to health and education", ["compare aid to health"]),
        ("Kenya versus Uganda health ODA", []),
        ("ODA compared to 2010", []),
    ],
)
def test_an_exclusion_or_comparison_connective_governs_the_match_after_it(variable, phrases):
    matches = read_text(variable, _REAL_INDEX, vocabularies=[_CRS]).by_vocabulary[_CRS].matches
    assert [variable[c.start : c.end] for c in governing_connectives(variable, matches)] == phrases


def test_no_admitted_matches_leaves_bindings_untouched():
    existing = [
        SlotBindingDraft(axis="how", property_dcid="crsPurpose", kind="unbound", value_dcids=[])
    ]
    forced, properties = _force_qualifier_bindings(existing, (), _CRS_SHAPE, variable="health")
    assert forced == existing
    assert properties == frozenset()


def test_net_oda_forces_netting_basis_through_admission_and_forcing():
    matches = _admit("net ODA to Kenya", [_CRS_SHAPE_WITH_MEASURE])
    by_system = _by_system(matches)
    assert by_system["nettingBasis"].code_dcid == "Net"
    assert by_system["crsTypeOfFlow"].code_dcid == "CRSTypeOfFlow10"

    forced, _ = _force_qualifier_bindings(
        [], matches, _CRS_SHAPE_WITH_MEASURE, variable="net ODA to Kenya"
    )
    by_property = {b.property_dcid: b for b in forced}
    assert by_property["nettingBasis"].kind == "value"
    assert by_property["nettingBasis"].value_dcids == ["Net"]


def test_netting_basis_match_is_not_admitted_without_a_declaring_shape():
    by_system = _by_system(_admit("net ODA to Kenya", [_CRS_SHAPE]))
    assert "nettingBasis" not in by_system


def test_dropped_phrase_naming_a_measure_is_admitted_and_forced():
    assert "nettingBasis" not in _by_system(_admit("ODA to Kenya", [_CRS_SHAPE_WITH_MEASURE]))
    matches = _admit("ODA to Kenya", [_CRS_SHAPE_WITH_MEASURE], ["net"])
    by_system = _by_system(matches)
    assert by_system["nettingBasis"].code_dcid == "Net"

    forced, properties = _force_qualifier_bindings(
        [], matches, _CRS_SHAPE_WITH_MEASURE, variable="ODA to Kenya"
    )
    by_property = {b.property_dcid: b for b in forced}
    assert by_property["nettingBasis"].kind == "value"
    assert by_property["nettingBasis"].value_dcids == ["Net"]
    assert properties == {"crsTypeOfFlow", "nettingBasis"}

    rivals = _admit("ODA to Kenya", [_CRS_SHAPE_WITH_MEASURE], ["net", "gross"])
    assert {m.code_dcid for m in rivals if m.code_system == "nettingBasis"} == {"Net", "Gross"}
    forced, properties = _force_qualifier_bindings(
        [], rivals, _CRS_SHAPE_WITH_MEASURE, variable="ODA to Kenya"
    )
    assert properties == {"crsTypeOfFlow"}
    assert "nettingBasis" not in {b.property_dcid for b in forced}


def test_dropped_phrase_naming_a_code_system_value_is_admitted_the_same_way():
    in_variable = _by_system(_admit("ODA grants for health", [_CRS_SHAPE]))
    dropped = _by_system(_admit("ODA grants", [_CRS_SHAPE], ["for health"]))
    assert dropped["crsPurpose"].code_dcid == in_variable["crsPurpose"].code_dcid
    assert dropped["crsTypeOfFlow"].code_dcid == in_variable["crsTypeOfFlow"].code_dcid


def test_dropped_phrase_matching_nothing_leaves_admission_unchanged():
    baseline = _admit("ODA standard grants for health", [_CRS_SHAPE])
    with_unmatched_phrase = _admit(
        "ODA standard grants for health",
        [_CRS_SHAPE],
        ["a phrase naming nothing in the index"],
    )
    assert with_unmatched_phrase == baseline


def test_measure_word_already_in_the_variable_is_untouched_by_a_dropped_phrase():
    baseline = _admit("net ODA to Kenya", [_CRS_SHAPE_WITH_MEASURE])
    with_unmatched_phrase = _admit(
        "net ODA to Kenya",
        [_CRS_SHAPE_WITH_MEASURE],
        ["a phrase naming nothing in the index"],
    )
    assert with_unmatched_phrase == baseline


def test_query_text_admits_a_purpose_code_the_paraphrase_dropped():
    matches = query_qualifiers(
        "agricultural funding",
        (),
        query_text="funding for agriculture in Ethiopia",
        vocabularies=[_CRS],
    ).matches
    by_system = _by_system(matches[_CRS])
    assert by_system["crsPurpose"].code_dcid == "CRSPurposeCode311"


def test_query_text_match_is_admitted_and_forced_the_same_way_a_variable_match_is():
    matches = _admit(
        "agricultural funding",
        [_CRS_SHAPE],
        query_text="funding for agriculture in Ethiopia",
    )
    by_system = _by_system(matches)
    assert by_system["crsPurpose"].code_dcid == "CRSPurposeCode311"

    forced, _ = _force_qualifier_bindings([], matches, _CRS_SHAPE, variable="agricultural funding")
    by_property = {b.property_dcid: b for b in forced}
    assert by_property["crsPurpose"].kind == "value"
    assert by_property["crsPurpose"].value_dcids == ["CRSPurposeCode311"]


def test_query_text_match_is_additive_to_a_variable_match_not_a_replacement():
    matches = _admit(
        "agricultural funding",
        [_CRS_SHAPE],
        query_text="ODA funding for agriculture in Ethiopia",
    )
    by_system = _by_system(matches)
    assert set(by_system) == {"crsPurpose", "crsTypeOfFlow"}


def test_query_text_none_matches_nothing_the_same_as_before_this_fix():
    baseline = _admit("ODA standard grants for health", [_CRS_SHAPE])
    explicit_none = _admit("ODA standard grants for health", [_CRS_SHAPE], query_text=None)
    assert explicit_none == baseline


def test_query_text_ownership_set_credits_a_query_text_only_match():
    owned = query_qualifiers(
        "agricultural funding",
        (),
        query_text="funding for agriculture in Ethiopia",
        vocabularies=[_CRS],
    ).phrases
    assert "agriculture" in owned


def test_n2_fanout_broadcasts_query_text_none_to_every_leg():
    seen_query_text: list[object] = []

    async def _stub_resolve_variable(variable: str, **kwargs: object) -> RegionResult:
        seen_query_text.append(kwargs["query_text"])
        return RegionResult(
            variable_text=variable,
            status="no_data",
            specs=(),
            no_data_reason="variable_not_resolved",
            warnings=(),
            timing_by_step={},
        )

    graph = FakeGraph()
    resolver = make_resolver(graph)
    admission = Admission(graph=graph)
    sdmx = FakeSdmxClient(observations={}, availability={})

    async def _scenario() -> None:
        with patch("search.engine.fanout.resolve_variable", new=_stub_resolve_variable):
            await run_parts(
                interpret_parts(
                    [ParsedPart(variable_text="v0"), ParsedPart(variable_text="v1")],
                    pointer_prefixes=["/input/parts/0", "/input/parts/1"],
                    reader=reader_of("a raw query naming two variables"),
                ),
                deps=FanOutDeps(
                    identity_version="spec1",
                    graph=graph,
                    resolver=resolver,
                    admission=admission,
                    llm=FakeLLM(responses={}),
                    binder=GeminiBinder(),
                    sdmx=sdmx,
                    coverage=empty_coverage_snapshot(),
                ),
                policy=RunPolicy(
                    deadline=time.monotonic() + 3600,
                    degrade_on_error=True,
                    use_semaphore=False,
                ),
            )

    asyncio.run(_scenario())
    assert seen_query_text == [None, None]


_PROMPT_SHAPE = ShapeDraft(
    shape_id="prompt_test_shape",
    label="test shape",
    pop_type_dcid="FinancialFlow",
    meas_prop_dcid="grantEquivalent",
    stat_type_dcid="measuredValue",
    meas_qual_dcid="Nominal",
    meas_denom_dcid=None,
    slot_keys=(),
)


def test_prompt_is_byte_identical_to_the_no_admission_form_when_nothing_is_admitted():
    with_default = _build_universal_bind_prompt("test variable", [_PROMPT_SHAPE])
    with_explicit_empty = _build_universal_bind_prompt(
        "test variable", [_PROMPT_SHAPE], admitted_qualifiers=(), admitted_ties=()
    )
    with_no_menu = _build_universal_bind_prompt(
        "test variable", [_PROMPT_SHAPE], candidate_menus=[()]
    )
    assert with_default == with_explicit_empty == with_no_menu
    assert "FIXED CONTEXT" not in with_default
    assert "QUERY-NAMED ALTERNATIVES" not in with_default
    assert with_default == (
        "Variable phrase: test variable\n\n"
        "CANDIDATE SHAPES (1 total):\n\n"
        "Shape 0:\n"
        "  label: test shape\n"
        "  origin: our Data Commons\n"
        "  family: standard Data Commons\n"
        "  five_tuple: populationType=FinancialFlow, measuredProperty=grantEquivalent, "
        "statType=measuredValue\n"
        "    measurementQualifier=Nominal, measurementDenominator=(none)\n"
        "  constraint_slots: (none)\n"
    )


def test_prompt_renders_admitted_ties_as_query_named_alternatives_without_matched_text():
    # "grants" differs from both rows' labels by the plural "s", so its absence from the block
    # cannot be explained by overlap with a safe field.
    tie = next(t for t in _crs_ties("debt relief grants") if t.matched_text == "grants")
    prompt = _build_universal_bind_prompt(
        "debt relief grants to Kenya", [_CRS_SHAPE], admitted_ties=[(tie,)]
    )
    assert "QUERY-NAMED ALTERNATIVES" in prompt
    assert "property_dcid=crsTypeOfFinance, value_dcid=CRSTypeOfFinance100 (grant)" in prompt
    assert (
        "property_dcid=crsTypeOfFinance, value_dcid=CRSTypeOfFinance110 (standard grant)" in prompt
    )
    alternatives_block = prompt.split("  query_named_alternatives:")[1]
    assert "grants" not in alternatives_block


def test_prompt_drops_a_tie_left_with_fewer_than_two_rows_after_withholding():
    tie = QualifierTie(
        matched_text="net budget support",
        rows=(
            QualifierMatch(
                code_system="crsPurpose",
                code_dcid="CRSPurposeCode510",
                label="budget support",
                source="label",
                matched_text="net budget support",
            ),
            QualifierMatch(
                code_system="nettingBasis",
                code_dcid="Net",
                label="net",
                source="synonym",
                matched_text="net budget support",
            ),
        ),
    )
    # The shape lists both slots, so withholding the netting basis is what leaves one row.
    shown = _build_universal_bind_prompt(
        "net budget support to Kenya", [_CRS_SHAPE_WITH_MEASURE], admitted_ties=[(tie,)]
    )
    assert "QUERY-NAMED ALTERNATIVES" in shown
    prompt = _build_universal_bind_prompt(
        "net budget support to Kenya",
        [_CRS_SHAPE_WITH_MEASURE],
        admitted_ties=[(tie,)],
        withheld_measure_axes=frozenset({"nettingBasis"}),
    )
    assert "QUERY-NAMED ALTERNATIVES" not in prompt


def test_prompt_renders_admitted_matches_as_fixed_context_without_matched_text():
    matches = _admit("ODA standard grants for health", [_CRS_SHAPE])
    prompt = _build_universal_bind_prompt(
        "ODA standard grants for health", [_CRS_SHAPE], admitted_qualifiers=[matches]
    )
    assert "FIXED CONTEXT" in prompt
    assert (
        "property_dcid=crsTypeOfFinance, value_dcid=CRSTypeOfFinance110 (standard grant)" in prompt
    )
    assert "property_dcid=crsPurpose, value_dcid=CRSPurposeCode120" in prompt
    # `matched_text` is raw user text and must never reach FIXED CONTEXT. Its plural differs from
    # the label, so overlap with a safe field cannot explain its absence.
    finance_match = next(m for m in matches if m.code_system == "crsTypeOfFinance")
    assert finance_match.matched_text == "standard grants"
    fixed_context = prompt.split("  fixed_context:")[1]
    assert finance_match.matched_text not in fixed_context


def test_prompt_lists_a_candidate_menu_under_its_phrase_in_place_of_its_terms():
    variable = "global health ODA"
    matches = _admit(variable, [_CRS_SHAPE])
    health = next(m for m in matches if m.code_system == "crsPurpose")
    rows = tuple(
        row for row in _REAL_INDEX.codes if row.code_system == "crsPurpose" and row.parent
    )[:24]
    menu = CandidateMenu(
        text="global health",
        start=0,
        end=health.end or 0,
        candidates=rows,
        hits=(rows[0].dcid,),
    )
    shape = dataclasses.replace(
        _CRS_SHAPE,
        slot_taxonomy={
            "how:crsPurpose": ["CRSPurposeCode12110", "CRSPurposeCode13010"],
            "what:crsTypeOfFinance": ["CRSTypeOfFinance110"],
        },
        slot_taxonomy_index_sourced=True,
    )
    prompt = _build_universal_bind_prompt(
        variable, [shape], admitted_qualifiers=[matches], candidate_menus=[(menu,)]
    )
    assert "CANDIDATE MENUS" in prompt
    listed = prompt.split('    phrase "global health":\n')[1].split("\n\n")[0].splitlines()
    assert [line.strip() for line in listed] == [
        f"property_dcid=crsPurpose, value_dcid={row.dcid} ({row.label})" for row in rows
    ]
    fixed = prompt.split("  fixed_context:\n")[1].split("  candidate_menus:")[0]
    assert "CRSTypeOfFlow10" in fixed
    assert "crsPurpose" not in fixed
    finance_slot = prompt.split("property_dcid=crsTypeOfFinance (")[1].split("    axis=")[0]
    purpose_slot = prompt.split("property_dcid=crsPurpose (")[1].split("    axis=")[0]
    assert "labels:" in finance_slot
    assert "labels:" not in purpose_slot


def test_prompt_shows_each_shape_only_its_own_reading_of_a_word():
    dac1_shape = _shape(
        "dac1_shape", (SlotKeyDraft(axis="what", property_dcid="dac1AidType", label="aid type"),)
    )
    flow_shape = _shape(
        "flow_shape",
        (*_CRS_SLOT_KEYS, SlotKeyDraft(axis="what", property_dcid="dac1AidType", label="aid type")),
    )
    shapes = [flow_shape, dac1_shape]
    matches = query_qualifiers(
        "multilateral ODA",
        vocabularies=[shape_vocabulary(_CRS_SHAPE), shape_vocabulary(dac1_shape)],
    ).matches
    own = [matches[shape_vocabulary(_CRS_SHAPE)], matches[shape_vocabulary(dac1_shape)]]

    prompt = _build_universal_bind_prompt("multilateral ODA", shapes, admitted_qualifiers=own)

    first, second = prompt.split("Shape 1:")
    assert "value_dcid=CRSTypeOfFlow10" in first
    assert "DAC1AidType2000" not in first
    assert "value_dcid=DAC1AidType2000" in second
    assert "CRSTypeOfFlow10" not in second


def test_prompt_renders_an_admitted_measure_match_as_fixed_context_too():
    query = "ODA commitments to Kenya"
    matches = _admit(query, [_CRS_SHAPE_WITH_MEASURE])
    # "commitments" differs from the label by the plural "s", so overlap with a safe field cannot
    # explain its absence.
    obligation_match = next(m for m in matches if m.code_system == "financialObligationType")
    assert obligation_match.matched_text == "commitments"

    prompt = _build_universal_bind_prompt(
        query, [_CRS_SHAPE_WITH_MEASURE], admitted_qualifiers=[matches]
    )
    assert "FIXED CONTEXT" in prompt
    assert "property_dcid=financialObligationType, value_dcid=Commitment (commitment)" in prompt
    fixed_context = prompt.split("  fixed_context:")[1]
    assert obligation_match.matched_text not in fixed_context

    # `financialObligationType` is a constraint measure axis `_phase_bind` withholds, so a match on
    # it leaves FIXED CONTEXT too.
    withheld_prompt = _build_universal_bind_prompt(
        query,
        [dataclasses.replace(_CRS_SHAPE_WITH_MEASURE, slot_taxonomy_index_sourced=True)],
        admitted_qualifiers=[matches],
        withheld_measure_axes=frozenset({"financialObligationType"}),
    )
    assert "FIXED CONTEXT" in withheld_prompt
    assert "financialObligationType" not in withheld_prompt
    assert "property_dcid=crsTypeOfFlow" in withheld_prompt


def test_trace_names_each_admitted_match_and_its_source(caplog):
    matches = _admit("ODA standard grants for health", [_CRS_SHAPE])
    with caplog.at_level(logging.INFO, logger="search.engine.region.phase_rank_bind"):
        _log_admitted_qualifiers(matches)
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for match in matches:
        assert match.code_system in logged
        assert match.code_dcid in logged
        assert match.source in logged
        assert match.matched_text in logged


def _synthetic_index(*rows: CodeRow, code_system: str = "syntheticAxis") -> CodeIndex:
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="synthetic",
            code_counts={code_system: len(rows)},
            statvar_shape_counts={},
            content_hash="synthetic",
        ),
        declarations=(
            CodeSystemDeclaration(
                code_system=code_system,
                hierarchical=False,
                disjoint_from_children=True,
                summable=True,
                absent_reading="not_declared",
                plain_name="axis",
            ),
        ),
        codes=rows,
        statvars=(),
    )


def test_synthetic_code_system_admits_the_same_way_a_real_one_does():
    index = _synthetic_index(
        CodeRow(
            dcid="SyntheticAxisCodeAlpha",
            code_system="syntheticAxis",
            code="alpha",
            label="synthetic widget grade",
            synonyms=(),
            parent=None,
        )
    )
    matches = match_qualifiers("spending on synthetic widget grade equipment", index)
    assert len(matches) == 1
    assert matches[0].code_system == "syntheticAxis"

    declaring_shape = _shape(
        "synthetic_shape",
        (SlotKeyDraft(axis="how", property_dcid="syntheticAxis", label="synthetic axis"),),
    )
    admitted = _filter_admitted_matches(matches, {"syntheticAxis"})
    assert admitted == matches

    non_declaring_shape = _shape(
        "unrelated_shape", (SlotKeyDraft(axis="how", property_dcid="otherAxis", label="other"),)
    )
    declared = {
        prop
        for slot in non_declaring_shape.slot_keys
        for prop in (slot.property_dcid,)
        if prop is not None
    }
    assert _filter_admitted_matches(matches, declared) == ()
    declared_ok = {
        prop
        for slot in declaring_shape.slot_keys
        for prop in (slot.property_dcid,)
        if prop is not None
    }
    assert _filter_admitted_matches(matches, declared_ok) == matches


_E2E_QUERY = "ODA standard grants to Kenya"
_E2E_SV_DCID = (
    "GrantEquivalent_FinancialFlow_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA02_CRSPurposeCode11110_Nominal"
)
_E2E_KEN_DCID = "country/KEN"


def test_e2e_fixture_matches_the_real_fixture_index():
    row = next(r for r in _REAL_INDEX.statvars if r.dcid == _E2E_SV_DCID)
    assert row.constraint_properties["crsTypeOfFlow"] == "CRSTypeOfFlow10"
    assert row.constraint_properties["crsTypeOfFinance"] == "CRSTypeOfFinance110"
    matches = _by_system(
        read_text(_E2E_QUERY, _REAL_INDEX, vocabularies=[_CRS]).by_vocabulary[_CRS].matches
    )
    assert matches["crsTypeOfFlow"].code_dcid == "CRSTypeOfFlow10"
    assert matches["crsTypeOfFinance"].code_dcid == "CRSTypeOfFinance110"

    synthetic_arcs = _e2e_sv_arcs()
    synthetic_roles = tuple(n["dcid"] for n in synthetic_arcs["observationProperties"]["nodes"])
    assert synthetic_roles == row.observation_properties


def _e2e_sv_arcs() -> dict:
    row = next(r for r in _REAL_INDEX.statvars if r.dcid == _E2E_SV_DCID)
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": _E2E_SV_DCID}]},
        "populationType": {"nodes": [{"dcid": "FinancialFlow"}]},
        "measuredProperty": {"nodes": [{"dcid": "grantEquivalent"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
        "constraintProperties": {"nodes": [{"dcid": p} for p in row.constraint_properties]},
        "observationProperties": {"nodes": [{"dcid": p} for p in row.observation_properties]},
        **{p: {"nodes": [{"dcid": v}]} for p, v in row.constraint_properties.items()},
    }


_E2E_NODES = {
    _E2E_KEN_DCID: {"label": "Kenya", "type": "Country"},
    _E2E_SV_DCID: {
        "label": "test grant equivalent flow",
        "type": "StatisticalVariable",
        "arcs": _e2e_sv_arcs(),
    },
    "CRSTypeOfFlow10": {"label": "ODA"},
    "CRSTypeOfFinance110": {"label": "standard grant"},
}
_E2E_DETECT = {_E2E_QUERY: {"svs": [_E2E_SV_DCID], "cosine_scores": [0.9]}}

_E2E_ROLE_RECIPIENT = "financingRecipient"


_E2E_ROLE_PROVIDER = "financingProvider"

_E2E_COVERAGE_ROWS = [(_E2E_SV_DCID, "f1", "country/FRA", _E2E_KEN_DCID, [2020])]
_E2E_ROLE_NAMES = {_E2E_SV_DCID: RoleNames(donor=_E2E_ROLE_PROVIDER, recipient=_E2E_ROLE_RECIPIENT)}


class _NoBindingLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        # The raw phrase appears only in the echoed variable line.
        fixed_context = prompt.split("FIXED CONTEXT")[1].split("CANDIDATE")[0]
        assert "standard grants" not in fixed_context
        return elected_reply(0, also_plausible=[]), None


def _run_e2e(
    caplog,
    monkeypatch,
    *,
    variable: str = _E2E_QUERY,
    query_text: str | None = None,
    llm: SupportsLLM | None = None,
):
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch, _E2E_COVERAGE_ROWS, role_names=_E2E_ROLE_NAMES
    )
    graph = FakeGraph(
        nodes=_E2E_NODES, detect=_E2E_DETECT, resolve={"Kenya": _E2E_KEN_DCID}, obs={}
    )
    with caplog.at_level(logging.INFO, logger="search.engine.region.phase_rank_bind"):
        result = asyncio.run(
            resolve_variable(
                variable,
                identity_version="spec1",
                entities=["Kenya"],
                date_request=None,
                detect_query=_E2E_QUERY,
                role_query=_E2E_QUERY,
                entity_roles=door_roles_for_test_query(_E2E_QUERY, ["Kenya"]),
                query_text=query_text,
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                llm=llm if llm is not None else _NoBindingLLM(),
                base_timing={},
                coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
            )
        )
    return result


def test_e2e_admitted_matches_reach_the_wire_as_forced_value_slots(caplog, monkeypatch):
    result = _run_e2e(caplog, monkeypatch)
    assert result.status == "definite"
    spec = result.specs[0]

    def _slot(prop: str):
        return next(
            s
            for s in spec.resolved.slots
            if s.key.property is not None and s.key.property.ref == prop
        )

    # The shape measures grant equivalents, which count ODA as flows 10 and 60 (`BASIS_MEASURES`).
    flow_slot = _slot("crsTypeOfFlow")
    assert flow_slot.binding.kind == "set"
    assert [v.ref.ref for v in flow_slot.binding.values] == ["CRSTypeOfFlow10", "CRSTypeOfFlow60"]

    finance_slot = _slot("crsTypeOfFinance")
    assert finance_slot.binding.kind == "value"
    assert finance_slot.binding.value.ref.ref == "CRSTypeOfFinance110"

    # The query does not name `financialFlowType`. No FinancialFlow row with the admitted values
    # lacks Disbursement, so `settle_shape` forces it: an engine binding, not an admitted match.
    flow_type_slot = _slot("financialFlowType")
    assert flow_type_slot.binding.kind == "value"
    assert flow_type_slot.binding.value.ref.ref == "Disbursement"

    for prop in ("crsPurpose", "crsCooperationModality"):
        assert _slot(prop).binding.kind == "unbound"

    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert "crsTypeOfFlow" in logged
    assert "CRSTypeOfFlow10" in logged
    assert "crsTypeOfFinance" in logged
    assert "CRSTypeOfFinance110" in logged


def test_e2e_query_text_admits_a_finance_type_qualifier_the_paraphrase_dropped(caplog, monkeypatch):
    result = _run_e2e(caplog, monkeypatch, variable="ODA funding", query_text=_E2E_QUERY)
    assert result.status == "definite"
    spec = result.specs[0]

    def _slot(prop: str):
        return next(
            s
            for s in spec.resolved.slots
            if s.key.property is not None and s.key.property.ref == prop
        )

    # The shape measures grant equivalents, which count ODA as flows 10 and 60 (`BASIS_MEASURES`).
    flow_slot = _slot("crsTypeOfFlow")
    assert flow_slot.binding.kind == "set"
    assert [v.ref.ref for v in flow_slot.binding.values] == ["CRSTypeOfFlow10", "CRSTypeOfFlow60"]

    finance_slot = _slot("crsTypeOfFinance")
    assert finance_slot.binding.kind == "value"
    assert finance_slot.binding.value.ref.ref == "CRSTypeOfFinance110"

    assert not any(q.slot == "crsTypeOfFinance" for q in spec.resolved.trace.query_qualifiers)


class _PermissiveNoBindingLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return (
            elected_reply(0, also_plausible=[]),
            None,
        )


def test_e2e_qualifier_not_bound_refuses_while_a_bound_control_still_answers(caplog, monkeypatch):
    control = _run_e2e(caplog, monkeypatch)
    assert control.status == "definite"

    result = _run_e2e(
        caplog, monkeypatch, variable="budget support to Kenya", llm=_PermissiveNoBindingLLM()
    )
    assert result.status == "no_data"
    assert result.no_data_reason == "qualifier_not_bound"
    assert [q.text for q in result.unbound_qualifiers] == ["budget support"]
    assert result.unbound_qualifiers[0].disposition == "unbound"


class _StandardGrantLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return (
            elected_reply(
                0,
                bindings=[
                    SlotBindingDraft(
                        axis="what",
                        property_dcid="crsTypeOfFinance",
                        kind="value",
                        value_dcids=["CRSTypeOfFinance110"],
                    )
                ],
                also_plausible=[],
            ),
            None,
        )


@pytest.mark.parametrize(
    "llm",
    [
        pytest.param(_StandardGrantLLM(), id="reply-binds-the-nested-row"),
        pytest.param(_PermissiveNoBindingLLM(), id="reply-binds-neither"),
    ],
)
def test_e2e_query_text_only_nested_tie_binds_the_broadest_row(caplog, monkeypatch, llm):
    result = _run_e2e(
        caplog,
        monkeypatch,
        variable="ODA to Kenya",
        query_text="ODA grants to Kenya",
        llm=llm,
    )
    assert result.status == "definite"
    (spec,) = result.specs
    assert [
        slot.binding.value.ref.ref
        for slot in spec.resolved.slots
        if slot.key.property is not None
        and slot.key.property.ref == "crsTypeOfFinance"
        and slot.binding.kind == "value"
        and slot.binding.value.ref is not None
    ] == ["CRSTypeOfFinance100"]


_CRS_GROSS_SV = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA02_CRSPurposeCode11110_Nominal"
)


def _model_choice_state(
    variable: str, chosen: list[str], others: Sequence[str] = ()
) -> ResolveState:
    svs = [_CRS_GROSS_SV, *others]
    graph = FakeGraph(nodes={sv: index_row_node(sv) for sv in svs}, obs={}, detect={}, resolve={})
    shape, *elsewhere = [
        shape_for_part(derived, None, _REAL_INDEX)
        for sv in svs
        for derived in derive_shapes(confirmed_svs=[sv], graph=graph)
    ]
    scopes = vocabulary_datasets([shape])
    reading = read_text(
        variable, _REAL_INDEX, get_measure_index(), vocabularies=scopes, datasets=scopes
    )
    bindings = (
        [
            SlotBindingDraft(
                axis="how",
                property_dcid="crsPurpose",
                kind="value" if len(chosen) == 1 else "set",
                value_dcids=chosen,
            )
        ]
        if chosen
        else []
    )
    state = _vet_state(
        variable=variable,
        capped_shapes=[shape, *elsewhere],
        chosen_shape_index=0,
        bindings=bindings,
        admitted_ties=(),
    )
    state.shapes_found = [shape, *elsewhere]
    state.variable_spans_in_every_system = reading.everywhere.spans
    state.variable_spans_by_vocabulary = {
        vocabulary: own.spans for vocabulary, own in reading.by_vocabulary.items()
    }
    state.query_qualifier_matches = {
        vocabulary: own.matches for vocabulary, own in reading.by_vocabulary.items()
    }
    recalled = [shape, *elsewhere]
    state.pinned_part_matches = query_qualifiers(
        variable,
        vocabularies=[shape_vocabulary(s) for s in recalled],
        datasets=vocabulary_datasets(recalled),
    ).matches
    return state


_P130_13030 = ("union", ["CRSPurposeCode13030", "CRSPurposeCode130"])


@pytest.mark.parametrize("mode", ["log", "refuse"])
@pytest.mark.parametrize(
    ("variable", "chosen", "purpose", "records", "gated"),
    [
        (
            "contraceptive services and reproductive health ODA",
            ["CRSPurposeCode13030"],
            ["CRSPurposeCode130"],
            {
                "contraceptive services": ("bound", "model", _P130_13030),
                "reproductive health": ("bound", None, _P130_13030),
            },
            {},
        ),
        (
            "population policies and reproductive health ODA",
            ["CRSPurposeCode13010"],
            ["CRSPurposeCode130"],
            {
                "population policies": ("bound", "model", None),
                "reproductive health": ("bound", None, None),
            },
            {},
        ),
        (
            "population policies and reproductive health ODA",
            [],
            ["CRSPurposeCode130"],
            {"reproductive health": ("bound", None, None)},
            {
                "population": ("unbound", "unavailable", None),
                "policies": ("unbound", "uncovered", None),
            },
        ),
        (
            "contraceptive services ODA",
            ["CRSPurposeCode13030"],
            ["CRSPurposeCode13030"],
            {"contraceptive services": ("bound", "model", None)},
            {},
        ),
        (
            "infant health ODA",
            ["CRSPurposeCode120"],
            ["CRSPurposeCode120", "CRSPurposeCode130"],
            {"health": ("bound", None, None)},
            {"infant": ("unbound", "uncovered", None)},
        ),
        (
            "infant health ODA",
            ["CRSPurposeCode121"],
            ["CRSPurposeCode120", "CRSPurposeCode130"],
            {"health": ("bound", None, None)},
            {"infant": ("unbound", "uncovered", None)},
        ),
        (
            "population ODA",
            ["CRSPurposeCode100"],
            ["CRSPurposeCode100"],
            {},
            {"population": ("unbound", "unavailable", None)},
        ),
        (
            "population ODA",
            ["CRSPurposeCode13020"],
            ["CRSPurposeCode13020"],
            {"population": ("bound", "model", None)},
            {},
        ),
        (
            "contraceptive services ODA and population policies ODA",
            ["CRSPurposeCode130"],
            ["CRSPurposeCode130"],
            {},
            {
                "population": ("unbound", "unavailable", None),
                "contraceptive services": ("unbound", "uncovered", None),
            },
        ),
        (
            "maternal and infant health ODA",
            ["CRSPurposeCode12240"],
            ["CRSPurposeCode12240"],
            {"infant health": ("bound", "model", None)},
            {"maternal": ("unbound", "uncovered", None)},
        ),
        (
            "girls education ODA",
            ["CRSPurposeCode15180"],
            ["CRSPurposeCode110"],
            {"education": ("bound", None, None)},
            {"girls": ("unbound", "uncovered", None)},
        ),
        (
            "environment education ODA",
            ["CRSPurposeCode41081"],
            ["CRSPurposeCode41081"],
            {"environment education": ("bound", "model", None)},
            {},
        ),
        (
            "water education ODA",
            ["CRSPurposeCode14081"],
            ["CRSPurposeCode14081"],
            {"water education": ("bound", "model", None)},
            {},
        ),
        (
            "hygiene education ODA",
            ["CRSPurposeCode12261"],
            ["CRSPurposeCode12261"],
            {"hygiene education": ("bound", "model", None)},
            {},
        ),
        (
            "aid for primary education, basic drinking water supply and sanitation",
            ["CRSPurposeCode11220", "CRSPurposeCode14031"],
            ["CRSPurposeCode11220", "CRSPurposeCode14031"],
            {
                phrase: ("bound", None, ("union", ["CRSPurposeCode11220", "CRSPurposeCode14031"]))
                for phrase in ("primary education", "basic drinking water supply")
            },
            {"sanitation": ("unbound", "uncovered", None)},
        ),
        (
            "aid for basic health care and primery education and basic drinking water supply",
            ["CRSPurposeCode12220", "CRSPurposeCode110", "CRSPurposeCode14031"],
            ["CRSPurposeCode12220", "CRSPurposeCode110", "CRSPurposeCode14031"],
            {
                "basic health care": ("bound", None, None),
                **{
                    phrase: ("bound", None, ("union", ["CRSPurposeCode110", "CRSPurposeCode14031"]))
                    for phrase in ("education", "basic drinking water supply")
                },
            },
            {"primery": ("unbound", "uncovered", None)},
        ),
    ],
    ids=[
        "chosen-in-a-union",
        "chosen-reads-as-its-ancestor",
        "nothing-chosen",
        "chosen-leaf",
        "chosen-seed",
        "chosen-seed-child",
        "chosen-hit-ancestor",
        "chosen-hit-descendant",
        "on-two-menus",
        "unread-beside-a-chosen-phrase",
        "chosen-outside-the-terms-code",
        "chosen-outside-the-terms-code-naming-the-term-environment",
        "chosen-outside-the-terms-code-naming-the-term-water",
        "chosen-outside-the-terms-code-naming-the-term-hygiene",
        "chosen-for-another-phrase",
        "chosen-beside-a-misspelt-word",
    ],
)
def test_a_code_chosen_from_a_phrases_menu_reads_the_phrase(
    search_settings, mode, variable, chosen, purpose, records, gated
):
    """A chosen code reads the phrase when it is a lexical hit of the menu or a descendant of one
    (`_broadest_reading` widens it to a hit above sharing its words).

    A code on two phrases' menus is no choice. A code outside a term's menu hits (the term code, its
    child, a hit's ancestor) reads nothing unless its label or a synonym has the term's words.

    "health" names CRS 120, which binds as the health grouping with 130.
    """
    search_settings(qualifier_coverage=mode)
    state = _model_choice_state(variable, chosen)

    _run_vet(state)
    state.bindings = list(state.bind_result.bindings)
    qualifiers = _resolve_query_qualifiers(state)

    bound = {b.property_dcid: b.value_dcids for b in state.bindings if b.kind != "unbound"}
    assert bound["crsPurpose"] == purpose

    def summary(q):
        operation = (q.operation, [ref.ref for ref in q.selected]) if q.operation else None
        return (q.disposition, q.evidence, operation)

    expected = {**records, **(gated if mode == "refuse" else {})}
    assert {q.text: summary(q) for q in qualifiers if q.text != "ODA"} == expected


def test_a_chosen_code_reads_its_phrase_beside_the_question_s_own_copy_of_a_term(
    search_settings,
) -> None:
    search_settings(qualifier_coverage="refuse")
    state = _model_choice_state("government elections ODA", ["CRSPurposeCode15151"])
    state.query_qualifier_matches = {
        vocabulary: (*own, *(dataclasses.replace(match, start=None, end=None) for match in own))
        for vocabulary, own in state.query_qualifier_matches.items()
    }
    _run_vet(state)
    state.bindings = list(state.bind_result.bindings)
    read = {q.text: q.disposition for q in _resolve_query_qualifiers(state) if q.text != "ODA"}
    assert read == {"government elections": "bound"}


_IMPUTED_SECTORS_SV = (
    "AttributedAmount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_DAC2aAidType106_"
    "CRSPurposeCode11220_Nominal"
)
_DAC1_MULTILATERAL_SV = "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType2000_Nominal"
_IATI_CULTURE_SV = (
    "Amount_FinancialFlow_Gross_Disbursement_IATITransactionType3_CRSTypeOfFlow10_"
    "CRSTypeOfFinance110_CRSCooperationModalityB01_CRSPurposeCode16066_Nominal"
)


@pytest.mark.parametrize(
    ("variable", "others", "menus"),
    [
        # "imputed" is DAC2a aid type 106 on the imputed sectors shape and "multilateral ODA" DAC1
        # aid type 2000, both read by another recalled shape.
        ("imputed education aid", [_IMPUTED_SECTORS_SV], []),
        ("multilateral ODA", [_DAC1_MULTILATERAL_SV], []),
        # "ODA loans" is DAC2a aid type 218, and "loans" is offered type of finance 420.
        ("imputed education aid", [], ["imputed education"]),
        ("ODA loans for education", [], ["loans"]),
        ("ODA loans for education", [_IMPUTED_SECTORS_SV], ["loans"]),
        # "culture" is purpose 16066, which only IATI rows have; an unnamed part does not need the
        # opt-in IATI shape.
        ("culture ODA", [], ["culture"]),
        ("culture ODA", [_IATI_CULTURE_SV], ["culture"]),
        ("equity investment ODA", [], ["equity investment"]),
        ("technical cooperation ODA", [], ["technical cooperation"]),
        # A word naming data itself is read, and a run reaches past an amount word to the code span.
        ("health data", [], []),
        ("water spending ODA", [], ["water"]),
        # "population" is type of finance 4, which binds on no shape.
        ("population ODA", [], ["population"]),
        ("contraceptive services ODA", [], ["contraceptive services"]),
    ],
)
def test_a_candidate_menu_is_offered_for_words_no_code_reads(variable, others, menus):
    state = _model_choice_state(variable, [], others)
    assert [menu.text for menu in _candidate_menus(state, state.capped_shapes[0])] == menus


@pytest.mark.parametrize(("bound", "menus"), [(False, ["EU"]), (True, [])])
def test_a_bound_partys_abbreviation_is_offered_no_menu(bound, menus):
    state = _model_choice_state("EU ODA", [])
    if bound:
        union = Entity(dcid="EuropeanUnion", name="European Union", kind="group", graph_types=())
        state.party_alias_spans = bound_party_spans("EU ODA", [Resolved(entity=union)])
    assert [menu.text for menu in _candidate_menus(state, state.capped_shapes[0])] == menus


@pytest.mark.parametrize(
    ("places", "menus"),
    [
        ({}, ["domestic general government health"]),
        # Two places with no direction take no role on a flow shape (`role_not_resolved`).
        ({"Kenya": "country/KEN", "Ghana": "country/GHA"}, []),
    ],
)
def test_a_shape_the_places_do_not_bind_to_is_offered_no_menu(places, menus):
    state = _model_choice_state("domestic general government health expenditure", [])
    state.entities = list(places)
    state.place_sets = place_sets(places)
    assert [menu.text for menu in _candidate_menus(state, state.capped_shapes[0])] == menus


@pytest.mark.parametrize(
    ("variable", "code_system", "chosen", "read"),
    [
        # 420's synonym "loan instrument" shares "loans" with its child 421.
        ("education loans", "crsTypeOfFinance", "CRSTypeOfFinance421", "CRSTypeOfFinance420"),
        # "ODA loans" is DAC2a aid type 218, which no shape of the part binds.
        (
            "ODA loans for education",
            "crsTypeOfFinance",
            "CRSTypeOfFinance420",
            "CRSTypeOfFinance420",
        ),
        ("population ODA", "crsPurpose", "CRSPurposeCode13010", "CRSPurposeCode130"),
        # 13030 shares "contraceptive", which none of its ancestors has.
        ("contraceptive services ODA", "crsPurpose", "CRSPurposeCode13030", "CRSPurposeCode13030"),
    ],
)
def test_a_chosen_hit_reads_as_its_broadest_ancestor_sharing_its_words(
    variable, code_system, chosen, read
):
    state = _model_choice_state(variable, [])
    binding = SlotBindingDraft(
        axis="how", property_dcid=code_system, kind="value", value_dcids=[chosen]
    )
    choices = _menu_choices(state, state.capped_shapes[0], [binding], terms=())
    assert [choice.code_dcid for choice in choices] == [read]


class _MenuChoosingLLM:
    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        menu = prompt.split('    phrase "school governance":\n')[1].split("\n\n")[0]
        assert "value_dcid=CRSPurposeCode11110 (" in menu
        binding = SlotBindingDraft(
            axis="how",
            property_dcid="crsPurpose",
            kind="value",
            value_dcids=["CRSPurposeCode11110"],
        )
        return (
            elected_reply(0, bindings=[binding], also_plausible=[]),
            None,
        )


def test_e2e_a_menu_choice_binds_and_the_confirmation_sentence_names_it(
    caplog, monkeypatch, search_settings
):
    search_settings(qualifier_coverage="refuse")
    result = _run_e2e(
        caplog, monkeypatch, variable="school governance ODA to Kenya", llm=_MenuChoosingLLM()
    )
    assert result.status == "definite"
    spec = result.specs[0]
    purpose = next(
        s for s in spec.resolved.slots if s.key.property and s.key.property.ref == "crsPurpose"
    )
    assert purpose.binding.value.ref.ref == "CRSPurposeCode11110"
    assert "education policy and administrative management" in render_sentence(spec)
    record = next(q for q in spec.resolved.trace.query_qualifiers if q.evidence == "model")
    assert (record.text, record.disposition) == ("school governance", "bound")
    purpose_filter = next(
        f
        for f in spec.resolved.trace.slot_filters
        if f.key.property is not None and f.key.property.ref == "crsPurpose"
    )
    assert purpose_filter.provenance == "binder"


_GNI_SHAPE = ShapeDraft(
    shape_id="economicunit_primaryincome_measuredvalue_nominal",
    label="Gross national income",
    pop_type_dcid="EconomicUnit",
    meas_prop_dcid="primaryIncome",
    stat_type_dcid="measuredValue",
    meas_qual_dcid="Nominal",
    meas_denom_dcid=None,
    slot_keys=(
        SlotKeyDraft(
            axis="how",
            property_dcid="fixedCapitalConsumptionBasis",
            label="fixed capital consumption basis",
        ),
    ),
)
_ODA_PER_GNI_SHAPE = ShapeDraft(
    shape_id="financialflow_amount_measuredvalue_gni",
    label="ODA disbursements as a share of gross national income",
    pop_type_dcid="FinancialFlow",
    meas_prop_dcid="amount",
    stat_type_dcid="measuredValue",
    meas_qual_dcid="Nominal",
    meas_denom_dcid="Amount_EconomicActivity_GrossNationalIncome_Nominal",
    slot_keys=(SlotKeyDraft(axis="how", property_dcid="nettingBasis", label="netting basis"),),
    sv_arc_facts={
        "sv_oda_gni": {
            "constraintProperties": {"nodes": [{"dcid": "financialFlowType"}]},
            "financialFlowType": {"nodes": [{"dcid": "Disbursement"}]},
        }
    },
)


_GNI_READ = DenominatorRead(
    kind="other",
    name="Gross national income",
    pairs=(("populationType", "EconomicActivity"), ("measuredProperty", "amount")),
)


def _named_members_shape(
    pop_type: str,
    measured_property: str,
    denominator: str | None,
    names: Sequence[str | None],
) -> ShapeDraft:
    return ShapeDraft(
        shape_id=f"{pop_type}_{measured_property}".casefold(),
        label=next(name for name in names if name),
        pop_type_dcid=pop_type,
        meas_prop_dcid=measured_property,
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=denominator,
        slot_keys=(),
        sv_arc_facts={
            f"sv_{position}": {"name": {"nodes": [{"value": name}]}} if name else {}
            for position, name in enumerate(names)
        },
    )


_DENSITY_SHAPE = _named_members_shape(
    "Person", "count", "area", ["Population Density", "Rural Population Density"]
)
_ENERGY_SHAPE = _named_members_shape(
    "Energy", "consumption", None, ["Energy consumption", "Energy consumption: renewable"]
)
_HALF_NAMED_SHAPE = _named_members_shape(
    "Energy", "consumption", None, ["Energy consumption", None]
)


@pytest.mark.parametrize(
    ("variable", "shape", "denominators", "refused"),
    [
        ("GNI", _GNI_SHAPE, {}, []),
        ("gross national income", _GNI_SHAPE, {}, []),
        ("ODA as a share of GNI", _GNI_SHAPE, {}, ["ODA as a share of GNI"]),
        ("GNI", _ODA_PER_GNI_SHAPE, {}, ["GNI"]),
        (
            "GNI",
            _ODA_PER_GNI_SHAPE,
            {"Amount_EconomicActivity_GrossNationalIncome_Nominal": _GNI_READ},
            [],
        ),
        ("population density", _DENSITY_SHAPE, {}, []),
        ("energy consumption", _ENERGY_SHAPE, {}, []),
        ("population density for police", _DENSITY_SHAPE, {}, ["police"]),
        ("energy consumption", _HALF_NAMED_SHAPE, {}, ["energy"]),
    ],
    ids=[
        "acronym",
        "expansion",
        "other-words",
        "named-only-in-the-label",
        "the-shape-s-base",
        "member-name-words-person-count",
        "member-name-words-other-measure",
        "a-word-no-member-name-holds",
        "one-member-unnamed",
    ],
)
def test_a_term_naming_the_elected_measure_is_no_unread_qualifier(
    variable, shape, denominators, refused
):
    """ "GNI" names finance and flow codes no GNI row has, yet it names the declared measure the
    shape measures or divides by (`measure_verdict.measure_verdicts`).

    On a shape the index does not carry, words every member's name has are the measure; one unnamed
    member may lack the word.
    """
    spans = read_text(variable, _REAL_INDEX, get_measure_index()).everywhere.spans
    state = _part_state(variable, [shape])
    state.denominator_reads = denominators

    undeclared = _undeclared_qualifiers(
        variable,
        spans,
        [shape],
        own_variable_spans(variable, shape),
        state=state,
        named=declared_measures_named(variable),
    )

    assert [record.text for record in undeclared] == refused


@pytest.mark.parametrize(
    ("query", "places", "providers", "codes"),
    [
        pytest.param(
            "aid to developing countries unspecified",
            ["developing countries unspecified"],
            [],
            set(),
            id="a-word-of-the-place-reads-no-code",
        ),
        pytest.param(
            "regional aid to least developed countries from Japan",
            ["least developed countries", "Japan"],
            ["Japan"],
            {"DAC2aAidType299"},
            id="a-code-running-past-the-place-stays",
        ),
        pytest.param(
            "Germany's multilateral contributions to EU institutions",
            ["Germany", "EU institutions"],
            ["Germany"],
            {"DAC1AidType2100", "DAC1AidType2102"},
            id="a-code-naming-the-whole-place-stays",
        ),
        pytest.param(
            "aid from EU institutions",
            ["EU institutions"],
            ["EU institutions"],
            set(),
            id="a-provider-naming-a-code-reads-none",
        ),
    ],
)
def test_a_code_of_the_query_naming_some_of_a_places_words_is_the_places(
    query: str, places: list[str], providers: list[str], codes: set[str]
) -> None:
    """ "Unspecified" names CRS purpose 998, but here it is a word of the place."""
    sources = _read_sources(
        "aid", query_text=query, places=places, providers=providers, vocabularies=()
    )

    assert {m.code_dcid for m in sources.texts[1].everywhere.matches} == codes


@pytest.mark.parametrize(
    ("words", "codes"),
    [
        pytest.param({}, {"DAC1AidType2102"}, id="named-only-by-its-label"),
        pytest.param(
            {"EU institutions": "European Union"}, set(), id="named-by-the-request-s-words"
        ),
    ],
)
def test_a_provider_named_in_the_request_s_own_words_reads_no_code(
    words: dict[str, str], codes: set[str]
) -> None:
    state = SimpleNamespace(
        frame=SimpleNamespace(places=[SimpleNamespace(name="EU institutions", direction="origin")]),
        entity_words=words,
    )
    query = "ODA from the European Union"

    sources = _read_sources(
        "ODA",
        query_text=query,
        places=["EU institutions", *words.values()],
        providers=provider_texts(state),
        vocabularies=(),
    )

    assert {m.code_dcid for m in sources.texts[1].everywhere.matches} & {"DAC1AidType2102"} == codes
