"""How coded qualifier sidecars affect admission, binding, warnings and recall text."""

from __future__ import annotations

import asyncio
from typing import cast

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.bound_values import held_codes
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.reading.matches.qualifier_lookup import (
    QualifierSpan,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    match_qualifiers,
    recall_text,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from search.engine.region.phase_election import _phase_settle
from search.engine.region.phase_rank_bind import (
    _admit_qualifier_matches,
    _admit_qualifier_ties,
    _force_qualifier_bindings,
    _resolve_query_qualifiers,
)
from search.engine.region.state import ResolveState, shape_vocabulary
from tests.apis.search.support._binders import as_bound
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._index_slots import crs_vocabulary, own_variable_spans, read_text
from tests.apis.search.support._index_slots import query_qualifiers as read_query_qualifiers
from tests.apis.search.support._requirements import depart_requirements

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_INDEX = get_index()
_MEASURE_INDEX = get_measure_index()


def _shape(shape_id: str, *slot_keys: SlotKeyDraft) -> ShapeDraft:
    return ShapeDraft(
        shape_id=shape_id,
        label="test shape",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="grantEquivalent",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=slot_keys,
        # A recall sample, so admission reads the codes of the CRS grant-equivalent family
        # (`held_codes`).
        sv_arc_facts_complete=False,
    )


_FINANCE_SHAPE = _shape(
    "finance_shape",
    SlotKeyDraft(axis="what", property_dcid="crsTypeOfFinance", label="finance type"),
)
# The vocabulary of the DAC1 flow shape, as the committed index's family declares it.
_DAC1_VOCABULARY = frozenset(
    {"dac1AidType", "dacTypeOfFinance", "financialFlowType", "nettingBasis"}
)
_CRS_SHAPE = _shape(
    "crs_shape",
    SlotKeyDraft(axis="how", property_dcid="crsCooperationModality", label="modality"),
    SlotKeyDraft(axis="how", property_dcid="crsPurpose", label="purpose"),
)


def _coded(phrase: str) -> CodedQualifier:
    return CodedQualifier(
        phrase=phrase,
        spans=read_text(phrase, _INDEX, _MEASURE_INDEX).everywhere.spans,
        matches=match_qualifiers(phrase, _INDEX, _MEASURE_INDEX),
    )


def test_sidecar_match_reaches_admitted_qualifiers_and_forced_bindings():
    coded = _coded("type of finance 110")
    vocabulary = shape_vocabulary(_FINANCE_SHAPE)
    read = read_query_qualifiers(
        "aid to Kenya",
        [],
        query_text=None,
        qualifiers=(coded,),
        vocabularies=[vocabulary, _DAC1_VOCABULARY],
    )
    assert {m.code_dcid for m in read.matches[vocabulary]} == {"CRSTypeOfFinance110"}
    # A vocabulary without the CRS type of finance does not receive the code.
    assert read.matches[_DAC1_VOCABULARY] == ()
    assert "110" in read.phrases

    admitted = _admit_qualifier_matches([_FINANCE_SHAPE], read.matches)
    assert {m.code_dcid for m in admitted} == {"CRSTypeOfFinance110"}

    forced, _ = _force_qualifier_bindings([], admitted, _FINANCE_SHAPE, variable="aid to Kenya")
    by_property = {b.property_dcid: b for b in forced}
    assert by_property["crsTypeOfFinance"].kind == "value"
    assert by_property["crsTypeOfFinance"].value_dcids == ["CRSTypeOfFinance110"]


# A sidecar-only tie the elected shape leaves unresolved raises `QUERY_QUALIFIER_DROPPED`.


def _vet_state(
    *,
    capped_shapes: list[ShapeDraft],
    bindings: list[SlotBindingDraft],
    admitted_ties,
    variable_matched_qualifier_phrases: frozenset[str],
) -> ResolveState:
    return ResolveState(
        identity_version="spec1",
        variable="ODA to Kenya",
        entities=[],
        date_request=None,
        detect_query="ODA to Kenya",
        role_query="ODA to Kenya",
        pac=True,
        graph=cast(EngineGraphClient, None),
        resolver=cast(EntityResolver, None),
        admission=cast(Admission, None),
        llm=cast(SupportsLLM, None),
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
        bind_result=_UniversalBindOutput(
            chosen_shape_index=0, bindings=bindings, also_plausible=None, ask=None
        ),
        coverage=empty_coverage_snapshot(),
    )


def test_sidecar_only_tie_left_unresolved_produces_query_qualifier_dropped():
    # The sidecar is the only source of "budget support". The producer would not fold an ambiguous
    # phrase, but the consumption path does not assume that.
    coded = CodedQualifier(
        phrase="budget support",
        spans=read_text("budget support", _INDEX, _MEASURE_INDEX).everywhere.spans,
        matches=(),
    )
    read = read_query_qualifiers(
        "ODA to Kenya",
        [],
        query_text=None,
        qualifiers=(coded,),
        vocabularies=[shape_vocabulary(_CRS_SHAPE), _DAC1_VOCABULARY],
    )
    ties, owned_phrases = read.ties, read.phrases
    assert {t.matched_text for t in ties[shape_vocabulary(_CRS_SHAPE)]} == {"budget support"}
    # A DAC1 vocabulary keeps only the tie rows of its system.
    assert [{row.code_dcid for row in tie.rows} for tie in ties[_DAC1_VOCABULARY]] == [
        {"DAC1AidType1100", "DAC1AidType2210"}
    ]
    assert "budget support" in owned_phrases

    _promoted, admitted_ties, _unheld = _admit_qualifier_ties([_CRS_SHAPE], ties, holds=held_codes)
    assert len(admitted_ties) == 1, "both rows survive -- _CRS_SHAPE declares both systems"

    state = _vet_state(
        capped_shapes=[_CRS_SHAPE],
        bindings=[],  # the model drafts nothing -- zero rows bound, tie dropped
        admitted_ties=admitted_ties,
        variable_matched_qualifier_phrases=owned_phrases,
    )
    result = asyncio.run(_phase_settle(as_bound(state)))
    assert result is None, "expected _phase_settle to fall through"
    depart_requirements(state)
    assert len(state.warnings) == 1
    assert state.warnings[0].code == QUERY_QUALIFIER_DROPPED
    assert "budget support" in state.warnings[0].message


def test_sidecar_tie_owned_elsewhere_stays_silent():
    coded = CodedQualifier(
        phrase="budget support",
        spans=read_text("budget support", _INDEX, _MEASURE_INDEX).everywhere.spans,
        matches=(),
    )
    ties = read_query_qualifiers(
        "ODA to Kenya",
        [],
        query_text=None,
        qualifiers=(coded,),
        vocabularies=[shape_vocabulary(_CRS_SHAPE)],
    ).ties
    _promoted, admitted_ties, _unheld = _admit_qualifier_ties([_CRS_SHAPE], ties, holds=held_codes)

    state = _vet_state(
        capped_shapes=[_CRS_SHAPE],
        bindings=[],
        admitted_ties=admitted_ties,
        variable_matched_qualifier_phrases=frozenset(),
    )
    result = asyncio.run(_phase_settle(as_bound(state)))
    assert result is None
    depart_requirements(state)
    assert state.warnings == []


def test_sidecar_duplicate_of_a_variable_match_appears_once():
    variable = "ODA standard grants for health"
    coded = _coded("type of finance 110")  # same CRSTypeOfFinance110 row, different matched_text

    read = read_query_qualifiers(
        variable, [], query_text=None, qualifiers=(coded,), vocabularies=[crs_vocabulary()]
    )
    matches, variable_matched_phrases = read.matches, read.phrases
    finance_matches = [m for m in matches[crs_vocabulary()] if m.code_dcid == "CRSTypeOfFinance110"]
    assert len(finance_matches) == 1
    # The surviving copy is the one from `variable`, which is matched first.
    assert finance_matches[0].matched_text == "standard grants"
    # The sidecar's phrase still joins the ownership set, since it has no other owner.
    assert "110" in variable_matched_phrases
    assert "standard grants" in variable_matched_phrases


def _guard_state(
    *, variable: str, shape_draft: ShapeDraft, unplaced: list[str], qualifiers
) -> ResolveState:
    return ResolveState(
        identity_version="spec1",
        variable=variable,
        entities=[],
        date_request=None,
        detect_query=variable,
        role_query=variable,
        qualifiers=qualifiers,
        pac=True,
        graph=cast(EngineGraphClient, None),
        resolver=cast(EntityResolver, None),
        admission=cast(Admission, None),
        llm=cast(SupportsLLM, None),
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
        bind_result=_UniversalBindOutput(
            chosen_shape_index=0, bindings=[], also_plausible=None, ask=None, unplaced=unplaced
        ),
        shape_draft=shape_draft,
        # `variable` has no CRS text, so `occupied_ranges` starts empty.
        variable_spans_by_vocabulary=own_variable_spans(variable, shape_draft),
        coverage=empty_coverage_snapshot(),
    )


def test_sidecar_span_offsets_never_enter_occupied_ranges():
    variable = "aid to Kenya"
    assert read_text(variable, _INDEX, _MEASURE_INDEX).everywhere.spans == ()
    kenya_start = variable.casefold().index("kenya")
    kenya_end = kenya_start + len("kenya")

    # This sidecar span's offsets point into its phrase, not `variable`. Folded into
    # `occupied_ranges`, it would wrongly exclude "Kenya".
    real_code_row = (
        read_text("type of finance 110", _INDEX, _MEASURE_INDEX).everywhere.spans[0].rows[0]
    )
    assert isinstance(real_code_row, CodeRow)
    fabricated_span = QualifierSpan(
        matched_text="fabricated phrase text",
        start=kenya_start,
        end=kenya_end,
        rows=(real_code_row,),
    )
    coded = CodedQualifier(phrase="fabricated phrase text", spans=(fabricated_span,), matches=())

    # The shape declares nothing, so only `occupied_ranges` is under test.
    bare_shape = _shape("bare_shape")
    state = _guard_state(
        variable=variable, shape_draft=bare_shape, unplaced=["Kenya"], qualifiers=(coded,)
    )
    qualifiers = _resolve_query_qualifiers(state)
    by_text = {q.text: q for q in qualifiers}
    assert "Kenya" in by_text, (
        "the sidecar span's offsets leaked into occupied_ranges and "
        "spuriously suppressed the unplaced 'Kenya' phrase"
    )
    assert by_text["Kenya"].disposition == "no_vocabulary"


def test_qualifiers_empty_is_the_exact_baseline_behaviour():
    variable = "ODA standard grants for health"
    crs = [crs_vocabulary()]
    read_none = read_query_qualifiers(variable, [], query_text=None, vocabularies=crs)
    read_default = read_query_qualifiers(
        variable, [], query_text=None, qualifiers=None, vocabularies=crs
    )
    read_empty = read_query_qualifiers(
        variable, [], query_text=None, qualifiers=(), vocabularies=crs
    )
    assert read_none == read_default == read_empty

    ties_none = read_query_qualifiers("budget support", [], query_text=None, vocabularies=crs)
    ties_empty = read_query_qualifiers(
        "budget support", [], query_text=None, qualifiers=(), vocabularies=crs
    )
    assert ties_none == ties_empty
    assert ties_none.ties[crs_vocabulary()]


# A sidecar must have the same downstream effect as the phrase appended to the variable.


_EQUIVALENCE_SHAPE = _shape(
    "finance_and_flow_shape",
    SlotKeyDraft(axis="what", property_dcid="crsTypeOfFinance", label="finance type"),
    SlotKeyDraft(axis="how", property_dcid="crsTypeOfFlow", label="flow type"),
)


def _run_qualifier_pipeline(
    variable: str, qualifiers: tuple[CodedQualifier, ...]
) -> tuple[
    tuple,
    tuple,
    tuple,
    tuple,
    object,
]:
    read = read_query_qualifiers(
        variable,
        [],
        query_text=None,
        qualifiers=qualifiers,
        vocabularies=[shape_vocabulary(_EQUIVALENCE_SHAPE)],
    )
    matches, variable_matched_phrases = read.matches, read.phrases
    pre_bind_admitted = _admit_qualifier_matches([_EQUIVALENCE_SHAPE], matches)
    state = ResolveState(
        identity_version="spec1",
        variable=variable,
        entities=[],
        date_request=None,
        detect_query=variable,
        role_query=variable,
        qualifiers=qualifiers,
        pac=True,
        graph=cast(EngineGraphClient, None),
        resolver=cast(EntityResolver, None),
        admission=cast(Admission, None),
        llm=cast(SupportsLLM, None),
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
        capped_shapes=[_EQUIVALENCE_SHAPE],
        query_qualifier_matches=matches,
        admitted_qualifiers=pre_bind_admitted,
        variable_matched_qualifier_phrases=variable_matched_phrases,
        variable_spans_by_vocabulary=own_variable_spans(variable, _EQUIVALENCE_SHAPE),
        bind_result=_UniversalBindOutput(
            chosen_shape_index=0, bindings=[], also_plausible=None, ask=None
        ),
        coverage=empty_coverage_snapshot(),
    )
    fell_through = asyncio.run(_phase_settle(as_bound(state)))
    depart_requirements(state)
    # `_resolve_query_qualifiers` reads `state.bindings`, not `state.bind_result.bindings`.
    state.bindings = list(state.bind_result.bindings)
    query_qualifiers = _resolve_query_qualifiers(state)
    return (
        state.admitted_qualifiers,
        tuple(state.bind_result.bindings),
        tuple(state.warnings),
        tuple(query_qualifiers),
        fell_through,
    )


def test_bare_variable_plus_sidecar_reproduces_the_old_appended_strings_outcome(search_settings):
    """`detect_query` (`qualifier_match.recall_text`) must be byte-identical to the appended string."""
    # The appended string has words no coverage reader covers, so under refuse mode its records
    # would differ.
    search_settings(qualifier_coverage="log")
    variable = "gross disbursements"
    populated = (_coded("type of finance 110 type of flow 10"),)
    assert {m.code_dcid for coded in populated for m in coded.matches} == {
        "CRSTypeOfFinance110",
        "CRSTypeOfFlow10",
    }

    detect_query = recall_text(variable, populated)
    # Recall's input must not move.
    assert detect_query == "gross disbursements type of finance 110 type of flow 10"

    new_shape_result = _run_qualifier_pipeline(variable, populated)
    old_shape_result = _run_qualifier_pipeline(detect_query, ())

    assert new_shape_result == old_shape_result

    # Not vacuously equal: both codes bind.
    admitted, forced, warnings, query_qualifiers, fell_through = new_shape_result
    assert {m.code_dcid for m in admitted} == {"CRSTypeOfFinance110", "CRSTypeOfFlow10"}
    by_property = {b.property_dcid: b for b in forced}
    assert by_property["crsTypeOfFinance"].value_dcids == ["CRSTypeOfFinance110"]
    assert by_property["crsTypeOfFlow"].value_dcids == ["CRSTypeOfFlow10"]
    assert warnings == ()
    assert {q.disposition for q in query_qualifiers} == {"bound"}
    assert fell_through is None


def test_recall_text_composes_two_dropped_qualifiers_with_disjoint_codes():
    variable = "gross disbursements"
    populated = tuple(_coded(phrase) for phrase in ["type of finance 110", "type of flow 10"])
    assert {m.code_dcid for coded in populated for m in coded.matches} == {
        "CRSTypeOfFinance110",
        "CRSTypeOfFlow10",
    }

    detect_query = recall_text(variable, populated)
    assert detect_query == "gross disbursements type of finance 110 type of flow 10"


def test_recall_text_composes_two_dropped_qualifiers_with_overlapping_codes():
    """`recall_text` skips by literal substring, not by code, so the second phrase is appended."""
    variable = "gross disbursements"
    populated = tuple(
        _coded(phrase) for phrase in ["type of finance 110", "type of finance code 110"]
    )
    detect_query = recall_text(variable, populated)
    assert detect_query == "gross disbursements type of finance 110 type of finance code 110"


def test_recall_text_skips_a_dropped_qualifier_whose_text_is_a_substring_of_the_composed_text():
    """The skip checks the composed text, not `variable` alone."""
    variable = "gross disbursements"
    populated = tuple(_coded(phrase) for phrase in ["type of finance 110", "finance 110"])
    detect_query = recall_text(variable, populated)
    assert detect_query == "gross disbursements type of finance 110"
