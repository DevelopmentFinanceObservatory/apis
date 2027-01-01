"""The no-data guard for alternate shapes when the elected shape has no observations.

A nominated alternate that is neither an equivalent reading nor a price-basis sibling rides on the
refusal as its alternate match (status rule 1).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence

import pytest

from dfo_apis.search.binding.bind import ShapeRating, _UniversalBindOutput
from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import (
    ELECTED_SHAPE_NO_DATA,
    ONLY_ALTERNATE_HAS_DATA,
)
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.retrieval.materialise.results import NoDataDraft
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import _elected_stat_vars
from tests.apis.search.support._binders import ReplyBinder, nominee_ratings
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    empty_coverage_snapshot,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.search.support._replies import NO_RATING
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_ELECTED_SV = "Count_Person_HighAltitude"
_STD_SV = "HealthcareExpenditureAsFractionOfGDP"
_STD_SV_2 = "Count_MedicalDoctor_PerCapita"


def _std_arcs(label: str, *, pop_type: str, meas_prop: str, denom: str | None = None) -> dict:
    arcs = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": label}]},
        "populationType": {"nodes": [{"dcid": pop_type}]},
        "measuredProperty": {"nodes": [{"dcid": meas_prop}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }
    if denom:
        arcs["measurementDenominator"] = {"nodes": [{"dcid": denom}]}
    return arcs


_KEN_NODE = {"country/KEN": {"label": "Kenya", "type": "Country"}}
_ELECTED_NODE = {
    _ELECTED_SV: {
        "label": "Count of people at high altitude",
        "type": "StatisticalVariable",
        "arcs": _std_arcs(
            "Count of people at high altitude", pop_type="Person", meas_prop="countHighAltitude"
        ),
    },
}


class _GuardBindLLM:
    def __init__(
        self,
        also_plausible: list[int],
        *,
        chosen_shape_index: int,
        unplaced: Sequence[str] = (),
        bindings: Sequence[SlotBindingDraft] = (),
        rated: Sequence[int] = (),
    ):
        self._also_plausible = also_plausible
        self._rated = list(rated)
        self._chosen_shape_index = chosen_shape_index
        self._unplaced = list(unplaced)
        self._bindings = list(bindings)

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        return _UniversalBindOutput(
            chosen_shape_index=self._chosen_shape_index,
            bindings=self._bindings,
            also_plausible=self._also_plausible,
            ask=None,
            unplaced=self._unplaced,
            measuring=[
                *(
                    ShapeRating(index=i, rating=1.0)
                    for i in dict.fromkeys([self._chosen_shape_index, *self._rated])
                ),
                *nominee_ratings(
                    self._also_plausible, rated=(self._chosen_shape_index, *self._rated)
                ),
            ],
        ), None


def _run(
    *,
    binder: Binder | None = None,
    nodes: dict,
    detect: dict,
    obs: dict,
    also_plausible: list[int],
    chosen_shape_index: int,
    unplaced: list[str] | None = None,
):
    graph = FakeGraph(nodes=nodes, detect=detect, resolve={"Kenya": "country/KEN"}, obs=obs)
    return asyncio.run(
        resolve_variable(
            "indicators in Kenya",
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query="indicators in Kenya",
            role_query="indicators in Kenya",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            binder=binder,
            llm=_GuardBindLLM(
                also_plausible, chosen_shape_index=chosen_shape_index, unplaced=unplaced or ()
            ),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


_ONE_ALT_NODES: dict = {
    **_KEN_NODE,
    **_ELECTED_NODE,
    _STD_SV: {
        "label": "Healthcare expenditure as fraction of GDP",
        "type": "StatisticalVariable",
        "arcs": _std_arcs(
            "Healthcare expenditure as fraction of GDP",
            pop_type="EconomicActivity",
            meas_prop="amount",
            denom="GrossDomesticProduction",
        ),
    },
}
_ONE_ALT_DETECT = {
    "indicators in Kenya": {
        "svs": [_STD_SV, _ELECTED_SV],
        "cosine_scores": [0.85, 0.82],
    },
}
_ONE_ALT_OBS = {
    f"{_STD_SV}|country/KEN": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
    # Deliberately no entry for the elected SV: confirmed structurally, with zero observations.
}


def _run_one_alt_scenario(*, unplaced: list[str] | None = None):
    return _run(
        nodes=_ONE_ALT_NODES,
        detect=_ONE_ALT_DETECT,
        obs=_ONE_ALT_OBS,
        also_plausible=[0],
        chosen_shape_index=1,
        unplaced=unplaced,
    )


def test_one_alt_survivor_is_no_data_not_definite():
    result = _run_one_alt_scenario()
    assert result.status == "no_data", (
        f"expected no_data (a lone non-elected alt can't fill CandidateSet's "
        f"min_length=2, and must never silently become definite), got {result.status!r}"
    )


def test_one_alt_survivor_carries_no_diagnostics_warning():
    result = _run_one_alt_scenario()
    assert not any(w.code == ONLY_ALTERNATE_HAS_DATA for w in result.warnings), (
        f"expected no ONLY_ALTERNATE_HAS_DATA warning, got {[w.code for w in result.warnings]}"
    )


def test_one_alt_survivor_carried_as_alternate_match():
    result = _run_one_alt_scenario()
    assert result.specs == ()
    assert result.flagged_match is None
    assert result.alternate_match is not None
    sv_dcids = [sv.ref.ref for sv in result.alternate_match.resolved.members]
    assert sv_dcids == [_STD_SV]


def test_one_alt_survivor_carries_only_alternate_has_data_gate():
    result = _run_one_alt_scenario()
    assert result.gate == ONLY_ALTERNATE_HAS_DATA


@pytest.mark.parametrize(
    "unplaced", [[], ["indicators"]], ids=["every-word-placed", "unplaced-word"]
)
def test_one_alt_survivor_departs_each_word_its_trace_leaves_unmet(unplaced):
    result = _run_one_alt_scenario(unplaced=unplaced)
    assert result.gate == ONLY_ALTERNATE_HAS_DATA
    assert result.alternate_match is not None
    trace = result.alternate_match.resolved.trace.query_qualifiers
    assert [q.text for q in trace] == unplaced
    assert [(f.code, f.asked) for f in result.departure_facts.values()] == [
        ("measure_not_applied", word) for word in unplaced
    ]


def test_one_alt_survivor_elected_stat_vars_names_the_elected_shape():
    result = _run_one_alt_scenario()
    assert result.elected_stat_vars == [
        GraphRef(ref=_ELECTED_SV, label="Count of people at high altitude")
    ]


def test_elected_stat_vars_none_when_mat_result_is_no_data_draft():
    shape = ShapeDraft(
        shape_id="shape_placeholder",
        label="shape placeholder",
        pop_type_dcid="Person",
        meas_prop_dcid="count",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        sv_arc_facts={_ELECTED_SV: _ELECTED_NODE[_ELECTED_SV]["arcs"]},
    )
    assert _elected_stat_vars(NoDataDraft(reason="role_incompatible"), shape) is None


_ROLE_SV = "TESTFIXTURE/OnlyAlternateHasDataGuard/RoleBearingFlow"
# The subject-only alternate divides by another base, so it is no equivalent reading of `_ROLE_SV`
# (status rule 1). The query names a share, which both honour, so the elected flow passes the
# quantity gate.
_AID_SV = "AidReceivedAsFractionOfGDP"
_ROLE_NODE = {
    _ROLE_SV: {
        "label": "aid flow",
        "type": "StatisticalVariable",
        "arcs": {
            **_std_arcs(
                "aid flow",
                pop_type="EconomicActivity",
                meas_prop="amount",
                denom="GrossDomesticProduction",
            ),
            "observationProperties": {"nodes": [{"dcid": "creditor"}, {"dcid": "debtor"}]},
        },
    },
    _AID_SV: {
        "label": "Aid received as a fraction of GNI",
        "type": "StatisticalVariable",
        "arcs": _std_arcs(
            "Aid received as a fraction of GNI",
            pop_type="EconomicActivity",
            meas_prop="amount",
            denom="GrossNationalIncome",
        ),
    },
}
_ROLE_GUARD_QUERY = "aid to Kenya as a share of GDP"
_ROLE_GUARD_DETECT = {
    _ROLE_GUARD_QUERY: {
        "svs": [_AID_SV, _ROLE_SV],
        "cosine_scores": [0.85, 0.82],
    },
}
_ROLE_GUARD_OBS = {
    f"{_AID_SV}|country/KEN": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
}


_DENOMINATOR_NOUNS = {"GrossNationalIncome": "GNI", "GrossDomesticProduction": "GDP"}


def _run_role_bearing_one_alt_scenario(
    aid_denominator: str = "GrossNationalIncome", *, rated: Sequence[int] = ()
):
    graph = FakeGraph(
        nodes={
            **_KEN_NODE,
            **_ROLE_NODE,
            _AID_SV: {
                **_ROLE_NODE[_AID_SV],
                "arcs": _std_arcs(
                    f"Aid received as a fraction of {_DENOMINATOR_NOUNS[aid_denominator]}",
                    pop_type="EconomicActivity",
                    meas_prop="amount",
                    denom=aid_denominator,
                ),
            },
        },
        detect=_ROLE_GUARD_DETECT,
        resolve={"Kenya": "country/KEN"},
        obs=_ROLE_GUARD_OBS,
    )
    return asyncio.run(
        resolve_variable(
            _ROLE_GUARD_QUERY,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=_ROLE_GUARD_QUERY,
            role_query=_ROLE_GUARD_QUERY,
            entity_roles=door_roles_for_test_query(_ROLE_GUARD_QUERY, ["Kenya"]),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_GuardBindLLM([0], chosen_shape_index=1, rated=rated),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def test_role_bearing_elected_shape_no_observations_elects_stat_vars():
    result = _run_role_bearing_one_alt_scenario()
    assert result.status == "no_data"
    assert result.no_data_reason == "no_observations"
    assert result.flagged_match is None
    assert result.alternate_match is not None
    assert result.gate == ONLY_ALTERNATE_HAS_DATA
    assert result.elected_stat_vars == [GraphRef(ref=_ROLE_SV, label="aid flow")]


def test_the_house_policy_elects_the_subject_only_twin_with_data(caplog):
    caplog.set_level(logging.INFO, logger="search.engine.region.phase_rank_bind")

    result = _run_role_bearing_one_alt_scenario(
        aid_denominator="GrossDomesticProduction", rated=(0, 1)
    )

    (decision,) = [
        json.loads(r.getMessage().removeprefix("bind_decision "))
        for r in caplog.records
        if r.getMessage().startswith("bind_decision ")
    ]
    assert (decision["chosen"], decision["elected"], decision["answered"]) == (1, 0, 0)
    assert decision["fired"] == ["data_at_places"]
    assert result.status == "definite"
    assert [sv.ref.ref for sv in result.specs[0].resolved.members] == [_AID_SV]
    assert ELECTED_SHAPE_NO_DATA not in [w.code for w in result.warnings]


_GRANT_SV = "TESTFIXTURE/OnlyAlternateHasDataGuard/AidGrant"
_LOAN_SV = "TESTFIXTURE/OnlyAlternateHasDataGuard/AidLoan"
_GRANT_FLOW_SV = "TESTFIXTURE/OnlyAlternateHasDataGuard/AidGrantFlow"
_LOAN_FLOW_SV = "TESTFIXTURE/OnlyAlternateHasDataGuard/AidLoanFlow"
_GRANT_QUERY = "grant aid to Kenya"
_FLOW_ROLES = RoleNames(donor="creditor", recipient="debtor")


def _flow_kind_node(label: str, kind: str, *, role_bearing: bool) -> dict:
    arcs = {
        **_std_arcs(label, pop_type="EconomicActivity", meas_prop="amount"),
        "constraintProperties": {"nodes": [{"dcid": "flowKind"}]},
        "flowKind": {"nodes": [{"dcid": kind}]},
    }
    if role_bearing:
        arcs["observationProperties"] = {"nodes": [{"dcid": "creditor"}, {"dcid": "debtor"}]}
    return {"label": label, "type": "StatisticalVariable", "arcs": arcs}


def test_a_flow_twin_answers_when_the_bound_member_has_no_data():
    """Menu availability reads each shape before bind, so the aid shape has data through its loan
    member; the drawn grant has none.
    """
    graph = FakeGraph(
        nodes={
            **_KEN_NODE,
            _GRANT_SV: _flow_kind_node("grant aid", "Grant", role_bearing=False),
            _LOAN_SV: _flow_kind_node("loan aid", "Loan", role_bearing=False),
            _GRANT_FLOW_SV: _flow_kind_node("grant aid flow", "Grant", role_bearing=True),
            _LOAN_FLOW_SV: _flow_kind_node("loan aid flow", "Loan", role_bearing=True),
            "Grant": {"label": "Grant", "type": "FlowKind"},
            "Loan": {"label": "Loan", "type": "FlowKind"},
        },
        detect={
            _GRANT_QUERY: {
                "svs": [_GRANT_SV, _LOAN_SV, _GRANT_FLOW_SV, _LOAN_FLOW_SV],
                "cosine_scores": [0.85, 0.84, 0.83, 0.82],
            }
        },
        resolve={"Kenya": "country/KEN"},
        obs={
            f"{_LOAN_SV}|country/KEN": [
                {"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}
            ]
        },
    )
    coverage = build_coverage_index(
        [(_GRANT_FLOW_SV, "facet1", "country/USA", "country/KEN", [2015, 2016])],
        role_names={_GRANT_FLOW_SV: _FLOW_ROLES, _LOAN_FLOW_SV: _FLOW_ROLES},
    )
    grant = SlotBindingDraft(
        axis="how", property_dcid="flowKind", kind="value", value_dcids=["Grant"]
    )
    result = asyncio.run(
        resolve_variable(
            _GRANT_QUERY,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=_GRANT_QUERY,
            role_query=_GRANT_QUERY,
            entity_roles=door_roles_for_test_query(_GRANT_QUERY, ["Kenya"]),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_GuardBindLLM([], chosen_shape_index=0, bindings=[grant]),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=FakeCoverageService(coverage).snapshot(),
        )
    )
    assert result.status == "definite"
    assert [sv.ref.ref for sv in result.specs[0].resolved.members] == [_GRANT_FLOW_SV]
    assert ELECTED_SHAPE_NO_DATA in [w.code for w in result.warnings]


_TWO_ALT_NODES: dict = {
    **_KEN_NODE,
    **_ELECTED_NODE,
    _STD_SV: {
        "label": "Healthcare expenditure as fraction of GDP",
        "type": "StatisticalVariable",
        "arcs": _std_arcs(
            "Healthcare expenditure as fraction of GDP",
            pop_type="EconomicActivity",
            meas_prop="amount",
            denom="GrossDomesticProduction",
        ),
    },
    # Distinct five-tuples need different `populationType` or `measuredProperty` values; shared ones
    # deduplicate to one shape.
    _STD_SV_2: {
        "label": "Physicians per 1000 people",
        "type": "StatisticalVariable",
        "arcs": _std_arcs(
            "Physicians per 1000 people",
            pop_type="MedicalDoctor",
            meas_prop="count",
        ),
    },
}
_TWO_ALT_DETECT = {
    "indicators in Kenya": {
        "svs": [_STD_SV, _STD_SV_2, _ELECTED_SV],
        "cosine_scores": [0.86, 0.85, 0.82],
    },
}
_TWO_ALT_OBS = {
    f"{_STD_SV}|country/KEN": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
    f"{_STD_SV_2}|country/KEN": [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}],
}


def _run_two_alt_scenario(*, binder: Binder | None = None):
    return _run(
        nodes=_TWO_ALT_NODES,
        detect=_TWO_ALT_DETECT,
        obs=_TWO_ALT_OBS,
        also_plausible=[0, 1],
        chosen_shape_index=2,
        binder=binder,
    )


def test_two_alt_survivors_leave_the_part_refused_with_the_first_riding():
    result = _run_two_alt_scenario(binder=ReplyBinder())
    assert (result.status, result.no_data_reason) == ("no_data", "no_observations")
    assert result.gate == ONLY_ALTERNATE_HAS_DATA
    assert result.alternate_match is not None
    assert [sv.ref.ref for sv in result.alternate_match.resolved.members] == [_STD_SV]
    assert ELECTED_SHAPE_NO_DATA not in [w.code for w in result.warnings]
