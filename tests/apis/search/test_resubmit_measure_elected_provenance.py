"""The fixture CRS grant-equivalent family forces
financialFlowType=Disbursement. These tests pin its `measure_elected`
provenance on no-seed, edited, and widened resubmits.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.families.values.measure_election import expand_values
from dfo_apis.search.models.request import (
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingUnbound,
    BindingValue,
    GraphRef,
    Slot,
    SlotKey,
    SlotValue,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.state import EngineOptions
from tests.apis.search.reading.model_reads.test_candidates_measure_alternatives import (
    ROLE_RECIPIENT,
    ROLES,
)
from tests.apis.search.support._axis_doubles import axis_confirming_reader
from tests.apis.search.support._base_identity import destination_entity, make_base, make_identity
from tests.apis.search.support._builders import binding_set_slot
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.apis.search.test_resubmit_alternative_measure_round_trip import (
    KEN,
    arcs_for_row,
    family_graph,
    sibling_sdmx,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_CRS_PURPOSE = "CRSPurposeCode51010"
_FORCED_FLOW_TYPE_VALUE = "Disbursement"
_REP_SV = (
    "GrantEquivalent_FinancialFlow_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSCooperationModalityA01_CRSPurposeCode51010_Nominal"
)
# The family's own declared role names (observationProperties on every
# member, see _arcs_for_row in test_resubmit_alternative_measure_round_trip.py).
_ROLE_NAMES = RoleNames(donor=ROLES[0], recipient=ROLES[1])


def _bound_slot(prop: str, value: str) -> Slot:
    return Slot(
        key=SlotKey(axis="how", property=GraphRef(ref=prop, label=prop), label=prop),
        binding=BindingValue(
            value=SlotValue(ref=GraphRef(ref=value, label=value), value_kind="enum_value")
        ),
    )


def _unbound_slot(prop: str) -> Slot:
    return Slot(
        key=SlotKey(axis="how", property=GraphRef(ref=prop, label=prop), label=prop),
        binding=BindingUnbound(),
    )


def _member_rows():
    index = get_index()
    rows = [
        row
        for row in index.statvars
        if row.population_type == "FinancialFlow"
        and row.measured_property == "grantEquivalent"
        and row.measurement_qualifier == "Nominal"
        and row.constraint_properties.get("crsPurpose") == _CRS_PURPOSE
    ]
    assert rows, "fixture drift: expected real grantEquivalent/CRSPurposeCode51010 members"
    return rows


def _shape():
    return identity_shape_for(
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="grantEquivalent",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
    )


def _filter_for(spec, prop: str):
    return next(
        f
        for f in spec.resolved.trace.slot_filters
        if f.key.property is not None and f.key.property.ref == prop
    )


def test_named_family_election_reads_measure_elected_on_resubmit(monkeypatch):
    """A no-seed resubmit that only names `crsPurpose` recovers this
    family's members through `elect_measure_family`
    (`state.stat_var_dcids_from_election`), and the axis that election
    forces -- `financialFlowType` -- must read `"measure_elected"` and be
    bound to the forced value rather than the "widened axes win last"
    unbound reset a client's own posted-unbound axis gets. `crsPurpose`,
    the client's own posted value, still reads `"binder"`.
    """
    member_rows = _member_rows()
    slots = [
        _unbound_slot("crsCooperationModality"),
        _bound_slot("crsPurpose", _CRS_PURPOSE),
        _unbound_slot("crsTypeOfFinance"),
        _unbound_slot("crsTypeOfFlow"),
        _unbound_slot("financialFlowType"),
    ]
    identity = make_identity(_shape(), slots, entities=[destination_entity(KEN)])

    graph = family_graph(member_rows)
    sdmx = sibling_sdmx(_REP_SV)
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(_REP_SV, "f1", "country/USA", KEN, [2018, 2019, 2020])],
        role_names={_REP_SV: _ROLE_NAMES},
    )
    materialise_graph = axis_confirming_reader(*(row.dcid for row in member_rows), graph=graph)

    inp = ResubmitIdentityPayload(identity=identity)
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=graph,
        sdmx=sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        options=walk_options(graph, EngineOptions(materialise_graph=materialise_graph)),
    )

    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]

    flow_type_filter = _filter_for(spec, "financialFlowType")
    assert flow_type_filter.provenance == "measure_elected"
    assert flow_type_filter.binding_kind == "value"
    assert flow_type_filter.refs and flow_type_filter.refs[0].ref == _FORCED_FLOW_TYPE_VALUE

    purpose_filter = _filter_for(spec, "crsPurpose")
    assert purpose_filter.provenance == "binder"


def test_edited_slot_reads_binder_even_on_the_forceable_family(monkeypatch):
    """The other half: a named family's own membership always comes from
    the fixture index's election now, whether or not a seed is posted, so
    the seeded and unseeded paths agree -- `financialFlowType` reads
    `"measure_elected"` here too, the same axis the election forces on the
    no-seed path above. Narrowing `crsCooperationModality` -- the edit this
    resubmit actually makes -- reads `"binder"`, the client's own choice,
    since that axis is never one the election forces.
    """
    member_rows = _member_rows()
    seed_dcids = [row.dcid for row in member_rows]
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(dcid, "f1", "country/USA", KEN, [2018, 2019, 2020]) for dcid in seed_dcids],
        role_names=dict.fromkeys(seed_dcids, _ROLE_NAMES),
    )

    narrowed_slots = [
        _bound_slot("crsCooperationModality", "CRSCooperationModalityA01"),
        _bound_slot("crsPurpose", _CRS_PURPOSE),
        _unbound_slot("crsTypeOfFinance"),
        _unbound_slot("crsTypeOfFlow"),
        _unbound_slot("financialFlowType"),
    ]
    _, narrowed_identity = make_base(_shape(), narrowed_slots, entities=[destination_entity(KEN)])

    graph = family_graph(member_rows)
    observations = {
        sv: {
            ((ROLE_RECIPIENT, KEN),): [
                Facet(
                    earliest_date="2020",
                    latest_date="2020",
                    obs_count=3,
                    dates=["2020"],
                    values=[0.0],
                    facet_id="f1",
                )
            ]
        }
        for sv in seed_dcids
    }
    sdmx = FakeSdmxClient(observations=observations, availability={})
    materialise_graph = axis_confirming_reader(*seed_dcids, graph=graph)

    inp = ResubmitIdentityPayload(identity=narrowed_identity)
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=graph,
        sdmx=sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        options=walk_options(graph, EngineOptions(materialise_graph=materialise_graph)),
    )

    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]

    cooperation_filter = _filter_for(spec, "crsCooperationModality")
    assert cooperation_filter.provenance == "binder"
    assert cooperation_filter.refs and cooperation_filter.refs[0].ref == "CRSCooperationModalityA01"

    flow_type_filter = _filter_for(spec, "financialFlowType")
    assert flow_type_filter.provenance == "measure_elected"


def test_widening_a_base_bound_axis_still_reads_unbound_on_the_no_seed_path(monkeypatch):
    """A third case, alongside the two above: a property the client itself
    had bound in `base_identity`, posted unbound in this same no-seed
    resubmit, is a genuine widening -- distinct from `financialFlowType`
    (the election-forced axis, which the first test above shows stays
    bound). `crsCooperationModality` varies across this family's own members
    (unlike `financialFlowType`, which every member shares `Disbursement`
    for), so the election leaves it open rather than forcing it; posting it
    unbound over a base-bound value must still read unbound in the response,
    the same "widened axes win last" rule as before this fix, since
    `crsCooperationModality` was never in `measure_elected_properties` to
    begin with.
    """
    member_rows = _member_rows()

    posted_slots = [
        _unbound_slot("crsCooperationModality"),
        _bound_slot("crsPurpose", _CRS_PURPOSE),
        _unbound_slot("crsTypeOfFinance"),
        _unbound_slot("crsTypeOfFlow"),
        _unbound_slot("financialFlowType"),
    ]
    _, posted_identity = make_base(_shape(), posted_slots, entities=[destination_entity(KEN)])

    graph = family_graph(member_rows)
    sdmx = sibling_sdmx(_REP_SV)
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(_REP_SV, "f1", "country/USA", KEN, [2018, 2019, 2020])],
        role_names={_REP_SV: _ROLE_NAMES},
    )
    materialise_graph = axis_confirming_reader(*(row.dcid for row in member_rows), graph=graph)

    inp = ResubmitIdentityPayload(identity=posted_identity)
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=inp,
        graph=graph,
        sdmx=sdmx,
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        options=walk_options(graph, EngineOptions(materialise_graph=materialise_graph)),
    )

    assert region.status == "definite", region.no_data_reason
    spec = region.specs[0]

    cooperation_filter = _filter_for(spec, "crsCooperationModality")
    assert cooperation_filter.binding_kind == "unbound"
    assert cooperation_filter.refs == []

    flow_type_filter = _filter_for(spec, "financialFlowType")
    assert flow_type_filter.binding_kind == "value"
    assert flow_type_filter.refs and flow_type_filter.refs[0].ref == _FORCED_FLOW_TYPE_VALUE
    assert flow_type_filter.provenance == "measure_elected"


def _resubmit_with_a01_drifted(monkeypatch, modality: Slot):
    """Resubmit the 51010 grant-equivalent identity posting `modality` on
    `crsCooperationModality`, over a graph that gives every member the fixture index holds
    under A01 the value C01 instead, so no elected member carries A01."""
    member_rows = _member_rows()
    seed_dcids = [row.dcid for row in member_rows]
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(dcid, "f1", "country/USA", KEN, [2018, 2019, 2020]) for dcid in seed_dcids],
        role_names=dict.fromkeys(seed_dcids, _ROLE_NAMES),
    )
    posted_slots = [
        modality,
        _bound_slot("crsPurpose", _CRS_PURPOSE),
        _unbound_slot("crsTypeOfFinance"),
        _unbound_slot("crsTypeOfFlow"),
        _unbound_slot("financialFlowType"),
    ]
    _, posted_identity = make_base(_shape(), posted_slots, entities=[destination_entity(KEN)])

    nodes: dict = {KEN: {"label": "Kenya", "type": "Country"}}
    drifted = 0
    for row in member_rows:
        arcs = arcs_for_row(row)
        if row.constraint_properties.get("crsCooperationModality") == "CRSCooperationModalityA01":
            arcs["crsCooperationModality"] = {"nodes": [{"dcid": "CRSCooperationModalityC01"}]}
            drifted += 1
        nodes[row.dcid] = {"label": row.dcid, "type": "StatisticalVariable", "arcs": arcs}
    assert drifted, "fixture drift: expected index rows carrying CRSCooperationModalityA01"
    graph = FakeGraph(nodes=nodes, obs={})
    observations = {
        sv: {
            ((ROLE_RECIPIENT, KEN),): [
                Facet(
                    earliest_date="2020",
                    latest_date="2020",
                    obs_count=3,
                    dates=["2020"],
                    values=[0.0],
                    facet_id="f1",
                )
            ]
        }
        for sv in seed_dcids
    }
    return resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(identity=posted_identity),
        graph=graph,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        options=walk_options(
            graph,
            EngineOptions(materialise_graph=axis_confirming_reader(*seed_dcids, graph=graph)),
        ),
    )


def test_a_posted_value_no_elected_member_carries_refuses(monkeypatch):
    """The measure-family election reads the fixture index, where the A01 members carry
    the posted `crsCooperationModality`, but the graph, which the resubmit re-reads, gives
    them C01. No elected member carries A01, so the narrow keeps none and the elected
    members stand. The representative's own C01 is not the value posted, so the resubmit
    refuses `qualifier_not_bound` on A01 and flags the read without it, where it answered
    definite under C01."""
    region = _resubmit_with_a01_drifted(
        monkeypatch, _bound_slot("crsCooperationModality", "CRSCooperationModalityA01")
    )

    assert (region.status, region.no_data_reason) == ("no_data", "qualifier_not_bound")
    (term,) = region.unbound_qualifiers
    assert term.slot == "crsCooperationModality"
    assert [ref.ref for ref in term.named] == ["CRSCooperationModalityA01"]
    (flagged,) = region.flagged_match or ()
    assert _filter_for(flagged, "crsCooperationModality").binding_kind == "unbound"


def test_a_posted_set_value_no_elected_member_carries_departs(monkeypatch):
    """The same drift under a posted A01/C01 set. Every member's C01 lies inside the set,
    so no edit is detected and the answer reads the set. Every term the identity posts is
    applied, refused or disclosed, so the answer departs `measure_not_applied` on the
    modality slot naming A01, where it answered definite with nothing disclosed."""
    region = _resubmit_with_a01_drifted(
        monkeypatch,
        binding_set_slot(
            "how",
            "crsCooperationModality",
            "crsCooperationModality",
            ["CRSCooperationModalityA01", "CRSCooperationModalityC01"],
        ),
    )

    assert region.status == "definite", (region.no_data_reason, region.unbound_qualifiers)
    assert [
        (fact.binding_ref, fact.asked)
        for fact in region.departure_facts.values()
        if fact.code == "measure_not_applied"
    ] == [("how:crsCooperationModality", "general budget support")]


_PARENT_PURPOSES = ("CRSPurposeCode120", "CRSPurposeCode110")


def test_a_posted_set_of_parent_codes_is_carried_by_members_holding_their_children(monkeypatch):
    """A resubmit posts `crsPurpose` as the parent codes 120 (health) and 110 (education).
    The elected members carry only five-digit codes below them, but the graph the resubmit
    re-reads gives three of them 51010, so the purpose is an edit and the narrow keeps the
    members below a parent. Each posted parent is carried by a surviving member holding a
    descendant, so the answer binds both, where it refused `qualifier_not_bound` on both."""
    index = get_index()
    below = {parent: set(expand_values(index, [parent])) - {parent} for parent in _PARENT_PURPOSES}
    member_rows = [
        row
        for row in index.statvars
        if row.population_type == "FinancialFlow"
        and row.measured_property == "grantEquivalent"
        and row.measurement_qualifier == "Nominal"
        and row.constraint_properties.get("crsCooperationModality") == "CRSCooperationModalityC01"
        and any(row.constraint_properties.get("crsPurpose") in codes for codes in below.values())
    ]
    assert all(
        sum(row.constraint_properties["crsPurpose"] in below[p] for row in member_rows) > 3
        for p in _PARENT_PURPOSES
    ), "fixture drift: expected members below each parent purpose"
    seed_dcids = [row.dcid for row in member_rows]
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(dcid, "f1", "country/USA", KEN, [2018, 2019, 2020]) for dcid in seed_dcids],
        role_names=dict.fromkeys(seed_dcids, _ROLE_NAMES),
    )
    purpose = Slot(
        key=SlotKey(
            axis="how", property=GraphRef(ref="crsPurpose", label="crsPurpose"), label="purpose"
        ),
        binding=BindingSet(
            values=[
                SlotValue(ref=GraphRef(ref=code, label=code), value_kind="enum_value")
                for code in _PARENT_PURPOSES
            ]
        ),
    )
    posted_slots = [
        _bound_slot("crsCooperationModality", "CRSCooperationModalityC01"),
        purpose,
        _unbound_slot("crsTypeOfFinance"),
        _unbound_slot("crsTypeOfFlow"),
        _unbound_slot("financialFlowType"),
    ]
    _, posted_identity = make_base(_shape(), posted_slots, entities=[destination_entity(KEN)])
    nodes: dict = {KEN: {"label": "Kenya", "type": "Country"}}
    for drifted, row in enumerate(member_rows):
        arcs = arcs_for_row(row)
        if drifted < 3:
            arcs["crsPurpose"] = {"nodes": [{"dcid": _CRS_PURPOSE}]}
        nodes[row.dcid] = {"label": row.dcid, "type": "StatisticalVariable", "arcs": arcs}
    graph = FakeGraph(nodes=nodes, obs={})
    observations = {
        sv: {
            ((ROLE_RECIPIENT, KEN),): [
                Facet(
                    earliest_date="2020",
                    latest_date="2020",
                    obs_count=3,
                    dates=["2020"],
                    values=[0.0],
                    facet_id="f1",
                )
            ]
        }
        for sv in seed_dcids
    }
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(identity=posted_identity),
        graph=graph,
        sdmx=FakeSdmxClient(observations=observations, availability={}),
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
        options=walk_options(
            graph,
            EngineOptions(materialise_graph=axis_confirming_reader(*seed_dcids, graph=graph)),
        ),
    )

    assert region.status == "definite", (region.no_data_reason, region.unbound_qualifiers)
    purpose_filter = _filter_for(region.specs[0], "crsPurpose")
    assert purpose_filter.binding_kind == "set"
    assert sorted(ref.ref for ref in purpose_filter.refs) == sorted(_PARENT_PURPOSES)
