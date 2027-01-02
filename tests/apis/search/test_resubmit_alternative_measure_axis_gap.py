"""A resubmit of an identity that binds measure axes serves the family a Datasets mint of it serves
(`views.members.index_family`).

The fixture index holds Net rows under CRSPurposeCode700 with `crsCooperationModality`, a slot the
Net alternative's identity omits.
"""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.families.shape import ShapeDraft, identity_shape_for
from dfo_apis.search.families.values import bound_values as bound_values_module
from dfo_apis.search.families.values import measure_election, measure_families, walked_members
from dfo_apis.search.families.values.measure_election import (
    identity_query,
)
from dfo_apis.search.families.values.measure_families import (
    elect_default_partition,
    measure_family_partitions,
)
from dfo_apis.search.models.terms.grammar import (
    BindingUnbound,
    BindingValue,
    GraphRef,
    Slot,
    SlotKey,
    SlotValue,
)
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.views.members import index_family
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.state import EngineOptions
from search.engine.spec_build import _measure_alternatives
from tests.apis.search.reading.model_reads.test_candidates_measure_alternatives import (
    ROLE_NAMES,
    ROLE_RECIPIENT,
)
from tests.apis.search.support._axis_doubles import axis_confirming_reader
from tests.apis.search.support._base_identity import destination_entity, make_base
from tests.apis.search.support._builders import binding_set_slot
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.apis.search.test_resubmit_alternative_measure_round_trip import (
    KEN,
    arcs_for_row,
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


_PURPOSE_PROP = "crsPurpose"
_PURPOSE = "CRSPurposeCode700"
_MODALITY_PROP = "crsCooperationModality"
_MODALITY_VALUE = "CRSCooperationModalityA02"
_ROUTING_PROPS = ("crsTypeOfFinance", "crsTypeOfFlow")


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


_NOMINAL_FLOW_SHAPE = identity_shape_for(
    pop_type_dcid="FinancialFlow",
    meas_prop_dcid="amount",
    stat_type_dcid="measuredValue",
    meas_qual_dcid="Nominal",
    meas_denom_dcid=None,
)


def _elected_identity():
    slots = [
        _bound_slot(_PURPOSE_PROP, _PURPOSE),
        *(_unbound_slot(p) for p in _ROUTING_PROPS),
        _bound_slot("financialFlowType", "Disbursement"),
        _bound_slot("nettingBasis", "Gross"),
    ]
    return make_base(_NOMINAL_FLOW_SHAPE, slots, entities=[destination_entity(KEN)])


def _real_election():
    axes = get_measure_index().axes
    shape = ShapeDraft(
        shape_id="",
        label="",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=(),
    )
    partitions = measure_family_partitions(
        shape, get_index(), axes, identity_query(_elected_identity()[1])
    )
    election = elect_default_partition(partitions, axes)
    assert election is not None
    return election


def _net_partition(election):
    return next(p for p in election.siblings if dict(p.values).get("nettingBasis") == "Net")


def _net_alternative(alternatives):
    for alt in alternatives:
        for slot in alt.definition.identity.slots:
            if (
                slot.property == "nettingBasis"
                and slot.binding.state == "value"
                and slot.binding.ref == "Net"
            ):
                return alt
    raise AssertionError("fixture drift: no Net alternative published")


def _multi_sibling_sdmx(sibling_svs) -> FakeSdmxClient:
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
        for sv in sibling_svs
    }
    return FakeSdmxClient(observations=observations, availability={})


def _coverage_for_svs(monkeypatch, svs):
    svs = list(svs)
    rows = [(sv, "f1", "country/USA", KEN, [2020]) for sv in svs]
    index = patch_coverage(monkeypatch, rows, role_names=dict.fromkeys(svs, ROLE_NAMES))
    return FakeCoverageService(index).snapshot()


def _augmented_index(target_dcid: str) -> CodeIndex:
    real_index = get_index()
    statvars = tuple(
        dataclasses.replace(
            row,
            constraint_properties={**row.constraint_properties, _MODALITY_PROP: _MODALITY_VALUE},
        )
        if row.dcid == target_dcid
        else row
        for row in real_index.statvars
    )
    return CodeIndex(
        stamp=real_index.stamp,
        declarations=real_index.declarations.values(),
        codes=real_index.codes,
        statvars=statvars,
        datasets=real_index.datasets.values(),
    )


def _family_members(identity) -> frozenset[str]:
    family = index_family(get_index(), identity_query(identity))
    assert family is not None
    return frozenset(row.dcid for row in family.rows)


def resubmit_over_rows(monkeypatch, identity, rows):
    nodes = {KEN: {"label": "Kenya", "type": "Country"}}
    for row in rows:
        nodes[row.dcid] = {
            "label": row.dcid,
            "type": "StatisticalVariable",
            "arcs": arcs_for_row(row),
        }
    graph = FakeGraph(nodes=nodes, obs={})
    dcids = [row.dcid for row in rows]
    return resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=identity),
        graph=graph,
        sdmx=_multi_sibling_sdmx(dcids),
        coverage=_coverage_for_svs(monkeypatch, dcids),
        options=walk_options(
            graph, EngineOptions(materialise_graph=axis_confirming_reader(*dcids, graph=graph))
        ),
    )


def _rows_holding(**values: str) -> list:
    return [
        row
        for row in get_index().statvars
        if all(row.constraint_properties.get(prop) == value for prop, value in values.items())
    ]


def _net_alternative_identity():
    election = _real_election()
    _, elected_identity = _elected_identity()
    alternatives, _ = _measure_alternatives(elected_identity, election.elected, election.siblings)
    assert alternatives is not None
    net_alt = _net_alternative(alternatives)
    return _net_partition(election), net_alt


def _net_rows_of_the_purpose() -> list:
    purposes = set(get_index().descendants(_PURPOSE))
    return [
        row
        for row in _rows_holding(financialFlowType="Disbursement", nettingBasis="Net")
        if row.constraint_properties.get(_PURPOSE_PROP) in purposes
        and (row.population_type, row.measured_property, row.measurement_qualifier)
        == ("FinancialFlow", "amount", "Nominal")
        and row.measurement_denominator is None
    ]


def five_slot_crs_resubmit():
    """Sixteen CRS rows share the identity's five bound values; fifteen also assert
    `crsCooperationModality`, which it omits.
    """
    bound = {
        "crsPurpose": "CRSPurposeCode99810",
        "crsTypeOfFinance": "CRSTypeOfFinance110",
        "crsTypeOfFlow": "CRSTypeOfFlow10",
        "financialFlowType": "Disbursement",
        "nettingBasis": "Gross",
    }
    _, identity = make_base(
        _NOMINAL_FLOW_SHAPE,
        [_bound_slot(prop, value) for prop, value in bound.items()],
        entities=[destination_entity(KEN)],
    )
    rows = [
        row
        for row in _rows_holding(**bound)
        if (row.population_type, row.measured_property) == ("FinancialFlow", "amount")
        and row.measurement_denominator is None
        and "provenance/OECDCreditorReportingSystem" in row.datasets
    ]
    return identity, rows


def measure_axis_set_resubmit():
    _, identity = make_base(
        _NOMINAL_FLOW_SHAPE,
        [
            _bound_slot("dac2aAidType", "DAC2aAidType206"),
            _unbound_slot("dacTypeOfFinance"),
            _bound_slot("financialFlowType", "Disbursement"),
            binding_set_slot("how", "nettingBasis", "nettingBasis", ["Gross", "Net"]),
        ],
        entities=[destination_entity(KEN)],
    )
    rows = [
        row
        for row in _rows_holding(dac2aAidType="DAC2aAidType206", financialFlowType="Disbursement")
        if row.measurement_denominator is None
    ]
    return identity, rows


def test_the_net_sibling_partition_is_the_family_of_the_identity_it_mints():
    net_partition, net_alt = _net_alternative_identity()

    family = _family_members(net_alt.definition.identity)

    assert set(net_partition.members) == family
    assert family < {row.dcid for row in _net_rows_of_the_purpose()}  # fixture guard


def test_no_seed_resubmit_of_the_net_alternative_serves_its_identitys_family(monkeypatch):
    _, net_alt = _net_alternative_identity()
    identity = net_alt.definition.identity
    rows = _net_rows_of_the_purpose()
    family = _family_members(identity)
    assert family < {row.dcid for row in rows}  # fixture guard: the rows are wider

    region = resubmit_over_rows(monkeypatch, identity, rows)

    assert region.status == "definite", region.no_data_reason
    assert region.specs[0].resolved.measure_label == net_alt.label
    assert region.specs[0].resolved.stat_vars.member_count == len(family)


def test_resubmit_of_a_five_slot_crs_identity_serves_the_member_asserting_no_other_slot(
    monkeypatch,
):
    identity, rows = five_slot_crs_resubmit()
    family = _family_members(identity)
    assert (len(rows), len(family)) == (16, 1)  # fixture guard

    region = resubmit_over_rows(monkeypatch, identity, rows)

    assert region.status == "definite", region.no_data_reason
    assert region.specs[0].resolved.stat_vars.member_count == 1
    assert region.specs[0].resolved.stat_vars.served_count == 1


def test_resubmit_with_an_unbound_measure_axis_elects_a_value_its_family_holds(monkeypatch):
    bound = {
        "crsPurpose": "CRSPurposeCode99810",
        "crsTypeOfFinance": "CRSTypeOfFinance422",
        "crsTypeOfFlow": "CRSTypeOfFlow10",
        "financialFlowType": "Disbursement",
    }
    _, identity = make_base(
        _NOMINAL_FLOW_SHAPE,
        [
            *(_bound_slot(prop, value) for prop, value in bound.items()),
            _unbound_slot("nettingBasis"),
        ],
        entities=[destination_entity(KEN)],
    )
    rows = [
        row
        for row in _rows_holding(**bound)
        if (row.population_type, row.measured_property) == ("FinancialFlow", "amount")
        and row.measurement_denominator is None
    ]
    _, net_identity = make_base(
        _NOMINAL_FLOW_SHAPE,
        [
            *(_bound_slot(prop, value) for prop, value in bound.items()),
            _bound_slot("nettingBasis", "Net"),
        ],
        entities=[destination_entity(KEN)],
    )
    family = _family_members(net_identity)
    assert len(family) == 1  # fixture guard
    assert any(row.constraint_properties.get("nettingBasis") == "Gross" for row in rows)

    region = resubmit_over_rows(monkeypatch, identity, rows)

    assert region.status == "definite", region.no_data_reason
    netting = next(
        s
        for s in region.specs[0].resolved.slots
        if s.key.property is not None and s.key.property.ref == "nettingBasis"
    )
    assert netting.binding.kind == "value"
    assert netting.binding.value.ref is not None
    assert netting.binding.value.ref.ref == "Net"
    assert {sv.ref.ref for sv in region.specs[0].resolved.members} == family
    assert region.specs[0].resolved.stat_vars.member_count == 1


def test_resubmit_of_a_measure_axis_set_binding_serves_every_value_of_the_set(monkeypatch):
    identity, rows = measure_axis_set_resubmit()
    family = _family_members(identity)
    assert len(family) == 2  # fixture guard: one Gross and one Net member

    region = resubmit_over_rows(monkeypatch, identity, rows)

    assert region.status == "definite", region.no_data_reason
    assert region.specs[0].resolved.stat_vars.member_count == 2
    assert region.specs[0].resolved.stat_vars.served_count == 2


def test_the_net_alternative_round_trips_definite_and_remints_its_own_spec_id(
    monkeypatch,
):
    """The resolved spec re-mints the identical spec_id: `mint_sibling_identity` pads no member-only
    axis onto a sibling's slot set.
    """
    election = _real_election()
    net_partition = _net_partition(election)
    target_dcid = net_partition.members[0]

    monkeypatch.setattr(bound_values_module, "get_index", lambda: _augmented_index(target_dcid))
    monkeypatch.setattr(measure_election, "get_index", lambda: _augmented_index(target_dcid))
    monkeypatch.setattr(measure_families, "get_index", lambda: _augmented_index(target_dcid))
    monkeypatch.setattr(walked_members, "get_index", lambda: _augmented_index(target_dcid))

    _, elected_identity = _elected_identity()
    alternatives, _ = _measure_alternatives(elected_identity, election.elected, election.siblings)
    assert alternatives is not None
    net_alt = _net_alternative(alternatives)

    assert all(slot.property != _MODALITY_PROP for slot in net_alt.definition.identity.slots)

    by_dcid = {row.dcid: row for row in get_index().statvars}
    member_rows = [by_dcid[dcid] for dcid in net_partition.members]
    # So that the posted graph and the minted identity agree on which member carries the modality.
    augmented = [
        dataclasses.replace(
            row,
            constraint_properties={**row.constraint_properties, _MODALITY_PROP: _MODALITY_VALUE},
        )
        if row.dcid == target_dcid
        else row
        for row in member_rows
    ]

    nodes = {KEN: {"label": "Kenya", "type": "Country"}}
    for row in augmented:
        nodes[row.dcid] = {
            "label": row.dcid,
            "type": "StatisticalVariable",
            "arcs": arcs_for_row(row),
        }
    graph = FakeGraph(nodes=nodes, obs={})
    sdmx = sibling_sdmx(augmented[0].dcid)
    materialise_graph = axis_confirming_reader(*(row.dcid for row in augmented), graph=graph)

    identity = net_alt.definition.identity
    inp = DefinitionPayload(identity=identity)

    region = resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=graph,
        sdmx=sdmx,
        coverage=_coverage_for_svs(monkeypatch, (row.dcid for row in augmented)),
        options=walk_options(graph, EngineOptions(materialise_graph=materialise_graph)),
    )

    assert region.status == "definite", region.no_data_reason
    assert region.specs[0].resolved.measure_label == net_alt.label
    assert region.specs[0].spec_id == net_alt.definition.spec_id
