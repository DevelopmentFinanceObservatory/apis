"""Tests when registered twin StatVars move from candidates to `equivalent_readings`.

Offline scenarios use hand-built graph and LLM doubles with registry dcids.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable

import pytest

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.models.parts.warning_codes import ELECTED_SHAPE_NO_DATA
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.grounding.state_records import EngineOptions
from dfo_apis.search.resolve.parts.conjoin import assemble_region
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.resolve.records.envelope import now_ms
from dfo_apis.search.runtime.config import SearchSettings
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_data_tools.materialise.reads import default_presence
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._quantity import NO_QUANTITY, NO_RATING
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_KEN_NODE = {"country/KEN": {"label": "Kenya", "type": "Country"}}

# The registry's electricity-access cluster (families/series/equivalent_series.py):
# exactly two members, used for the plain divert/no-divert scenarios below.
ELEC_WB = "worldBank/EG_ELC_ACCS_ZS"
ELEC_SDG = "undata/sdg/EG_ACS_ELEC"

# The registry's under-five mortality cluster: its only three-member cluster.
MORT_WB = "worldBank/SH_DYN_MORT"
MORT_SDG = "undata/sdg/SH_DYN_MORT.AGE--Y0T4"
_MORT_DFO = "MortalityRate_Person_Upto4Years_AsFractionOf_Count_BirthEvent_LiveBirth"

# The registry's maternal mortality cluster: two UN publishers' copies of one series, the
# SDG Global Database's preferred.
_MMR_UNICEF = "undata/unicef/MNCH_MMR.SEX--F"
_MMR_SDG = "undata/sdg/SH_STA_MORT.SEX--F"

# An unregistered StatVar serves as a competing alternate.
_UNRELATED_SV = "Count_Person_Employed"


def arcs(*, pop_type: str, meas_prop: str) -> dict:
    return {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": f"{pop_type}/{meas_prop}"}]},
        "populationType": {"nodes": [{"dcid": pop_type}]},
        "measuredProperty": {"nodes": [{"dcid": meas_prop}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }


def node(pop_type: str, meas_prop: str) -> dict:
    return {
        "label": f"{pop_type} {meas_prop}",
        "type": "StatisticalVariable",
        "arcs": arcs(pop_type=pop_type, meas_prop=meas_prop),
    }


# Every SV used below gets its own five-tuple (a distinct populationType/
# measuredProperty pair) so each becomes a structurally distinct shape --
# real cross-vocabulary twins are exactly this: different source vocabularies
# assert different five-tuple arcs for the same real-world indicator.
_NODES = {
    **_KEN_NODE,
    ELEC_WB: node("Household", "electricityAccessWorldBank"),
    ELEC_SDG: node("Household", "electricityAccessSdg"),
    MORT_WB: node("Person", "mortalityWorldBank"),
    MORT_SDG: node("Person", "mortalitySdg"),
    _MORT_DFO: node("Person", "mortalityDfo"),
    _MMR_UNICEF: node("undata/unicef/SERIES-MNCH_MMR", "value"),
    _MMR_SDG: node("undata/sdg/SERIES-SH_STA_MORT", "value"),
    _UNRELATED_SV: node("Person", "employedCount"),
}


class _CandidateBindLLM:
    """Elects `chosen_shape_index` and flags `also_plausible` -- the model's
    own ambiguity signal -- for the universal choose+bind call. No
    constraint slots on any candidate shape here."""

    def __init__(self, *, chosen_shape_index: int, also_plausible: list[int] | None):
        self._chosen_shape_index = chosen_shape_index
        self._also_plausible = also_plausible

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(
            self._chosen_shape_index, bindings=[], also_plausible=self._also_plausible
        ), None


def facet(*, provenance_id: str | None) -> dict:
    return {
        "earliestDate": "2015",
        "latestDate": "2020",
        "obsCount": 5,
        "provenanceId": provenance_id,
    }


def run(
    *,
    binder: Binder | None = None,
    svs: list[str],
    scores: list[float],
    chosen_shape_index: int,
    also_plausible: list[int] | None,
    obs: dict,
    search_max_candidates: int | None = None,
    search_settings: Callable[..., SearchSettings] | None = None,
    include_option_coverage: bool = False,
):
    if search_max_candidates is not None:
        assert search_settings is not None
        search_settings(max_candidates=search_max_candidates)
    graph = FakeGraph(
        nodes=_NODES,
        detect={"indicators in Kenya": {"svs": svs, "cosine_scores": scores}},
        resolve={"Kenya": "country/KEN"},
        obs=obs,
    )
    return asyncio.run(
        resolve_variable(
            "indicators in Kenya",
            entities=["Kenya"],
            date_request=None,
            detect_query="indicators in Kenya",
            role_query="indicators in Kenya",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            binder=binder,
            llm=_CandidateBindLLM(
                chosen_shape_index=chosen_shape_index, also_plausible=also_plausible
            ),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(include_option_coverage=include_option_coverage),
        )
    )


def sv_refs(spec) -> set[str]:
    return {sv.ref.ref for sv in spec.resolved.members}


def _warning_codes(result) -> set[str]:
    return {w.code for w in result.warnings}


def _placeless(
    monkeypatch: pytest.MonkeyPatch, svs: list[str], obs: dict, *, unsettled: frozenset[str]
):
    """`svs` resolved with no place named, the first elected and the rest nominated, each
    over its own default scope, `unsettled` of them by a countries fallback this request
    alone took."""
    read = default_presence.read_default_presence

    def reading(**kwargs):
        return dataclasses.replace(read(**kwargs), unsettled=unsettled)

    monkeypatch.setattr(default_presence, "read_default_presence", reading)
    graph = FakeGraph(
        nodes=_NODES,
        detect={
            "electricity access": {
                "svs": svs,
                "cosine_scores": [0.9 - 0.05 * i for i in range(len(svs))],
            }
        },
        obs=obs,
        children={"Earth": {"Country": ["country/KEN"]}},
    )
    return asyncio.run(
        resolve_variable(
            "electricity access",
            entities=[],
            date_request=None,
            detect_query="electricity access",
            role_query="electricity access",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_CandidateBindLLM(chosen_shape_index=0, also_plausible=list(range(1, len(svs)))),
            base_timing={},
            sdmx=FakeSdmxClient(
                observations={}, availability={}, scope_availability=graph.scope_availability
            ),
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(),
        )
    )


@pytest.mark.parametrize("unsettled", [True, False], ids=["fallback", "settled"])
def test_a_twin_read_over_an_unsettled_scope_keeps_the_answer_uncached(
    monkeypatch: pytest.MonkeyPatch, unsettled: bool
) -> None:
    """With no place named, the twin diverted into `equivalent_readings` is read over its
    own default scope. A countries fallback there holds for this request only."""
    result = _placeless(
        monkeypatch,
        [ELEC_WB, ELEC_SDG],
        {
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
        },
        unsettled=frozenset({ELEC_SDG} if unsettled else ()),
    )

    assert result.status == "definite", result
    [twin] = result.specs[0].resolved.equivalent_readings or []
    assert sv_refs(twin) == {ELEC_SDG}
    assert result.degraded is unsettled


@pytest.mark.parametrize("unsettled", [True, False], ids=["fallback", "settled"])
def test_an_equivalent_passed_over_on_an_unsettled_scope_keeps_the_answer_uncached(
    monkeypatch: pytest.MonkeyPatch, unsettled: bool
) -> None:
    """The elected series has no data, so its equivalents stand in, in menu order
    (`_reelect_zero_observation_sibling`). The SDG copy, read over its own default scope,
    shows none, and the DFO series answers: the SDG copy's scope decided the choice. The
    DFO series' member walk settles nothing here, a lost read either way, so the test reads
    the scopes the part consulted."""
    with recording_degraded_reads() as lost:
        result = _placeless(
            monkeypatch,
            [MORT_WB, MORT_SDG, _MORT_DFO],
            {f"{_MORT_DFO}|country/KEN": [facet(provenance_id="source/DFO")]},
            unsettled=frozenset({MORT_SDG} if unsettled else ()),
        )

    assert result.status == "definite", result
    assert sv_refs(result.specs[0]) == {_MORT_DFO}
    assert lost.unsettled == ({MORT_SDG} if unsettled else set())


# A genuine twin diverts: definite, with the twin named in equivalent_readings.


def test_genuine_twin_diverts_to_definite():
    result = run(
        svs=[ELEC_WB, ELEC_SDG],
        scores=[0.90, 0.85],
        chosen_shape_index=0,
        also_plausible=[1],
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
        },
    )
    assert result.status == "definite"
    assert len(result.specs) == 1
    elected = result.specs[0]
    assert sv_refs(elected) == {ELEC_WB}
    twins = elected.resolved.equivalent_readings
    assert twins is not None and len(twins) == 1
    assert sv_refs(twins[0]) == {ELEC_SDG}


def test_same_provenance_split_does_not_divert():
    result = run(
        svs=[ELEC_WB, ELEC_SDG],
        scores=[0.90, 0.85],
        chosen_shape_index=0,
        also_plausible=[1],
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/Shared")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/Shared")],
        },
    )
    assert result.status == "candidates"
    assert len(result.specs) == 2
    elected = next(s for s in result.specs if sv_refs(s) == {ELEC_WB})
    assert elected.resolved.equivalent_readings is None


def test_missing_provenance_does_not_divert():
    """The gate requires distinct provenance. Missing ids keep both candidates."""
    result = run(
        svs=[ELEC_WB, ELEC_SDG],
        scores=[0.90, 0.85],
        chosen_shape_index=0,
        also_plausible=[1],
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id=None)],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id=None)],
        },
    )
    assert result.status == "candidates"
    assert len(result.specs) == 2


# The under-five mortality triplet: two non-elected members both survive and
# both divert -- this is what equivalent_readings's list type exists for.


def test_mortality_triplet_diverts_both_twins():
    result = run(
        svs=[MORT_WB, MORT_SDG, _MORT_DFO],
        scores=[0.90, 0.85, 0.80],
        chosen_shape_index=0,
        also_plausible=[1, 2],
        obs={
            f"{MORT_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{MORT_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
            f"{_MORT_DFO}|country/KEN": [facet(provenance_id="source/DFO")],
        },
    )
    assert result.status == "definite"
    assert len(result.specs) == 1
    elected = result.specs[0]
    assert sv_refs(elected) == {MORT_WB}
    twins = elected.resolved.equivalent_readings
    assert twins is not None
    assert {sv for t in twins for sv in sv_refs(t)} == {MORT_SDG, _MORT_DFO}


def test_an_elected_publisher_copy_answers_with_the_preferred_series():
    """The model elects UNICEF's maternal mortality ratio and nominates the SDG series, the
    same estimates. The SDG series, the cluster's preferred member, answers, and UNICEF's
    copy is listed as its equivalent reading."""
    result = run(
        svs=[_MMR_UNICEF, _MMR_SDG],
        scores=[0.90, 0.85],
        chosen_shape_index=0,
        also_plausible=[1],
        obs={
            f"{_MMR_UNICEF}|country/KEN": [facet(provenance_id="undata/p/UNICEF")],
            f"{_MMR_SDG}|country/KEN": [facet(provenance_id="undata/p/SDG")],
        },
    )
    assert result.status == "definite"
    (served,) = result.specs
    assert sv_refs(served) == {_MMR_SDG}
    twins = served.resolved.equivalent_readings
    assert twins is not None
    assert [sv_refs(t) for t in twins] == [{_MMR_UNICEF}]


# A diverted twin leaves the candidate set and is listed on the elected spec.


def test_a_diverted_twin_leaves_the_candidate_set():
    result = run(
        svs=[ELEC_WB, ELEC_SDG, _UNRELATED_SV],
        scores=[0.90, 0.85, 0.80],
        chosen_shape_index=0,
        also_plausible=[1, 2],
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
            f"{_UNRELATED_SV}|country/KEN": [facet(provenance_id="source/Other")],
        },
    )
    assert result.status == "candidates"
    assert len(result.specs) == 2
    elected = next(s for s in result.specs if sv_refs(s) == {ELEC_WB})
    twins = elected.resolved.equivalent_readings
    assert twins is not None and sv_refs(twins[0]) == {ELEC_SDG}


# A twin with data answers for an elected shape with no observations.


@pytest.mark.parametrize(
    ("svs", "obs", "status"),
    [
        pytest.param(
            [ELEC_WB, ELEC_SDG],
            {f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")]},
            "definite",
            id="twin-answers",
        ),
        pytest.param(
            [ELEC_WB, _UNRELATED_SV],
            {f"{_UNRELATED_SV}|country/KEN": [facet(provenance_id="source/Other")]},
            "no_data",
            id="unrelated-alternate-stays-alternate",
        ),
    ],
)
def test_elected_no_data_twin_answers(svs, obs, status):
    """The twin reads the elected indicator, so it answers definite and names the elected
    shape's empty read in an info warning. It lists nothing, since the elected shape holds
    nothing to read. An unrelated alternate stays the no-data answer's alternate match."""
    result = run(
        svs=svs,
        scores=[0.90, 0.85],
        chosen_shape_index=0,
        also_plausible=[1],
        # No entry for the elected StatVar: confirmed structurally, zero observations.
        obs=obs,
        binder=ReplyBinder(),
    )
    assert result.status == status
    if status == "no_data":
        assert result.alternate_match is not None
        assert sv_refs(result.alternate_match) == {_UNRELATED_SV}
        return
    (answer,) = result.specs
    assert sv_refs(answer) == {ELEC_SDG}
    assert not answer.resolved.equivalent_readings
    assert [(w.code, w.severity) for w in result.warnings if w.code == ELECTED_SHAPE_NO_DATA] == [
        (ELECTED_SHAPE_NO_DATA, "info")
    ]


def test_divert_under_tightest_candidate_budget(search_settings):
    result = run(
        svs=[ELEC_WB, ELEC_SDG, _UNRELATED_SV],
        scores=[0.90, 0.85, 0.80],
        chosen_shape_index=0,
        also_plausible=[1, 2],
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
            f"{_UNRELATED_SV}|country/KEN": [facet(provenance_id="source/Other")],
        },
        search_max_candidates=2,
        search_settings=search_settings,
    )
    assert result.status == "definite"
    assert len(result.specs) == 1
    elected = result.specs[0]
    assert sv_refs(elected) == {ELEC_WB}
    twins = elected.resolved.equivalent_readings
    assert twins is not None and len(twins) == 1
    assert sv_refs(twins[0]) == {ELEC_SDG}


# A diverted shape becomes an `equivalent_readings` annotation, so the candidate warning would be inaccurate.


def test_gate_fires_on_diverted_shape_suppresses_warning():
    result = run(
        # The 0.01 margin is below the 0.025 threshold. The query names neither label,
        # so the gate fires without a model ambiguity signal.
        svs=[ELEC_WB, ELEC_SDG],
        scores=[0.90, 0.89],
        chosen_shape_index=0,
        also_plausible=None,
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
        },
    )
    assert result.status == "definite"
    assert len(result.specs) == 1
    elected = result.specs[0]
    assert sv_refs(elected) == {ELEC_WB}
    twins = elected.resolved.equivalent_readings
    assert twins is not None and len(twins) == 1
    assert sv_refs(twins[0]) == {ELEC_SDG}


def test_diverted_gate_twin_clears_confidence_and_ordering_state():
    """A gated twin leaves elected and unrelated candidate confidence unchanged."""
    result = run(
        svs=[ELEC_WB, ELEC_SDG, _UNRELATED_SV],
        scores=[0.90, 0.89, 0.85],
        chosen_shape_index=0,
        also_plausible=[2],
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
            f"{_UNRELATED_SV}|country/KEN": [facet(provenance_id="source/Other")],
        },
    )

    assert result.status == "candidates"
    assert [sv_refs(spec) for spec in result.specs] == [{ELEC_WB}, {_UNRELATED_SV}]
    elected, unrelated = result.specs
    twins = elected.resolved.equivalent_readings
    assert twins is not None and sv_refs(twins[0]) == {ELEC_SDG}
    assert elected.resolved.confidence == "high"
    assert twins[0].resolved.confidence == "high"
    assert unrelated.resolved.confidence == "high"


# An unrelated reading nobody nominated is no rival, however close its score: the answer is
# the elected reading with its nominated twin listed as an equivalent reading.


def test_an_unnominated_close_scorer_is_no_rival_beside_a_diverted_twin():
    result = run(
        svs=[ELEC_WB, _UNRELATED_SV, ELEC_SDG],
        scores=[0.90, 0.89, 0.70],
        chosen_shape_index=0,
        also_plausible=[2],
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{_UNRELATED_SV}|country/KEN": [facet(provenance_id="source/Other")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
        },
    )
    assert result.status == "definite"
    (elected,) = result.specs
    assert sv_refs(elected) == {ELEC_WB}
    twins = elected.resolved.equivalent_readings
    assert twins is not None and sv_refs(twins[0]) == {ELEC_SDG}


def test_a_nominated_twin_with_data_lists_on_a_definite_answer():
    result = run(
        svs=[ELEC_WB, ELEC_SDG],
        scores=[0.90, 0.85],
        chosen_shape_index=0,
        also_plausible=[1],
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
        },
    )
    assert result.status == "definite"
    elected = result.specs[0]
    assert elected.resolved.equivalent_readings is not None


# A twin carries no rendered sentence and no facet_options, even when
# include_option_coverage is on for the request: with_sentence (dfo_apis.search.resolve.parts.assemble) only ever renders
# interpretations[0]/extras/candidates/nearest_real/flagged_match, and the
# facet_options probe (_attach_candidate_facet_options, region/pipeline.py)
# only ever runs on post-divert survivors -- a twin is neither.


def test_diverted_twin_carries_no_sentence_or_facet_options_with_both_flags_on():
    region = run(
        svs=[ELEC_WB, ELEC_SDG],
        scores=[0.90, 0.85],
        chosen_shape_index=0,
        also_plausible=[1],
        obs={
            f"{ELEC_WB}|country/KEN": [facet(provenance_id="source/WorldBank")],
            f"{ELEC_SDG}|country/KEN": [facet(provenance_id="source/SDG")],
        },
        include_option_coverage=True,
    )
    assert region.status == "definite"

    response = assemble_region(
        region,
        query="indicators in Kenya",
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=5,
    )

    elected = response.parts[0].spec
    # Prove both flags actually took effect on the elected spec itself -- a
    # test that passed because they'd silently defaulted off would prove
    # nothing about the twin below.
    assert elected.resolved.rendered_sentence is not None
    assert elected.resolved.sentence_plan is not None
    assert elected.resolved.facet_options != []

    twins = elected.resolved.equivalent_readings
    assert twins is not None and len(twins) == 1
    twin = twins[0]
    assert twin.resolved.rendered_sentence is None
    assert twin.resolved.sentence_plan is None
    assert twin.resolved.facet_options == []
