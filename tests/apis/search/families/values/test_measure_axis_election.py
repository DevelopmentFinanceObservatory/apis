from __future__ import annotations

import pytest

from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
from dfo_apis.search.families.values.measure_election import elect_measure_family
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import IndexStamp, MeasureAxis, StatVarRow
from tests.apis.search.support._index_slots import crs_flow_slot_keys, query_for

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_FIVE_TUPLE = {
    "pop_type_dcid": "Widget",
    "meas_prop_dcid": "count",
    "stat_type_dcid": "measuredValue",
    "meas_qual_dcid": None,
    "meas_denom_dcid": None,
}


def _row(
    dcid: str,
    *,
    population_type: str | None = None,
    observation_properties: tuple[str, ...] = (),
    **constraints: str,
) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type=population_type or _FIVE_TUPLE["pop_type_dcid"],
        measured_property=_FIVE_TUPLE["meas_prop_dcid"],
        stat_type=_FIVE_TUPLE["stat_type_dcid"],
        measurement_qualifier=_FIVE_TUPLE["meas_qual_dcid"],
        measurement_denominator=_FIVE_TUPLE["meas_denom_dcid"],
        observation_properties=observation_properties,
        constraint_properties=constraints,
        datasets=("provenance/Test",),
    )


def _index(statvars: list[StatVarRow]) -> CodeIndex:
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="test",
            code_counts={},
            statvar_shape_counts={},
            content_hash="test-hash",
        ),
        declarations=(),
        codes=(),
        statvars=statvars,
    )


def _shape(index: CodeIndex, *, declared_roles: tuple[str, ...] | None = None) -> ShapeDraft:
    properties = sorted({prop for row in index.statvars for prop in row.constraint_properties})
    return ShapeDraft(
        shape_id="widget",
        label="widget",
        pop_type_dcid=_FIVE_TUPLE["pop_type_dcid"],
        meas_prop_dcid=_FIVE_TUPLE["meas_prop_dcid"],
        stat_type_dcid=_FIVE_TUPLE["stat_type_dcid"],
        meas_qual_dcid=_FIVE_TUPLE["meas_qual_dcid"],
        meas_denom_dcid=_FIVE_TUPLE["meas_denom_dcid"],
        slot_keys=tuple(
            SlotKeyDraft(axis="how", property_dcid=prop, label=prop) for prop in properties
        ),
        declared_roles=declared_roles,
    )


_MATERIAL = MeasureAxis(
    axis="material", kind="constraint", role="free", prefer=("Plastic", "Metal")
)
_FINISH = MeasureAxis(axis="finish", kind="constraint", role="free", prefer=("Matte", "Glossy"))
_WARRANTY = MeasureAxis(axis="warranty", kind="constraint", role="free", prefer=("Yes", "No"))


def test_most_significant_axis_decides_over_a_later_one():
    # SV1 wins on material, listed first and so more significant, and loses on finish; material
    # decides regardless.
    rows = [
        _row("SV1", material="Plastic", finish="Glossy"),
        _row("SV2", material="Metal", finish="Matte"),
    ]
    index = _index(rows)

    election = elect_measure_family(
        _shape(index), index, (_MATERIAL, _FINISH), query_for(_shape(index), {})
    )

    assert election is not None
    assert election.forced == (("material", "Plastic"), ("finish", "Glossy"))


def test_axis_already_bound_is_not_elected():
    rows = [
        _row("SV1", material="Plastic", finish="Glossy"),
        _row("SV2", material="Metal", finish="Matte"),
    ]
    index = _index(rows)

    election = elect_measure_family(
        _shape(index),
        index,
        (_MATERIAL, _FINISH),
        query_for(_shape(index), {"material": ["Metal"]}),
    )

    assert election is not None
    assert election.forced == (("finish", "Matte"),)
    assert election.dropped == ()


def test_axis_whose_elected_partition_carries_none_yields_no_pair():
    rows = [
        _row("SV1", material="Plastic"),
        _row("SV2", material="Metal"),
    ]
    index = _index(rows)

    election = elect_measure_family(
        _shape(index), index, (_MATERIAL, _WARRANTY), query_for(_shape(index), {})
    )

    assert election is not None
    assert election.forced == (("material", "Plastic"),)
    assert election.dropped == ("warranty",)


def test_empty_populated_set_fails_open_rather_than_electing_unscoped():
    rows = [
        _row("SV1", material="Plastic", finish="Glossy"),
        _row("SV2", material="Metal", finish="Matte"),
    ]
    index = _index(rows)

    election = elect_measure_family(
        _shape(index),
        index,
        (_MATERIAL, _FINISH),
        query_for(_shape(index), {"material": ["Chrome"]}),
    )

    assert election is None

    unscoped = elect_measure_family(
        _shape(index), index, (_MATERIAL, _FINISH), query_for(_shape(index), {})
    )
    assert unscoped is not None
    assert unscoped.forced != ()


def test_joint_election_never_returns_a_combination_no_row_carries():
    # Axis values correlate, so independent preferences would invent Air+Pending.
    mode = MeasureAxis(axis="packageMode", kind="constraint", role="free", prefer=("Air", "Sea"))
    status = MeasureAxis(
        axis="packageStatus", kind="constraint", role="free", prefer=("Pending", "Delivered")
    )
    rows = [
        _row("SV_AIR", packageMode="Air", packageStatus="Delivered"),
        _row("SV_SEA", packageMode="Sea", packageStatus="Pending"),
    ]
    index = _index(rows)

    election = elect_measure_family(
        _shape(index), index, (mode, status), query_for(_shape(index), {})
    )

    assert election is not None
    assert election.forced == (("packageMode", "Air"), ("packageStatus", "Delivered"))


def test_forced_and_dropped_partition_the_open_constraint_axes_disjointly():
    rows = [
        _row("SV1", material="Plastic", finish="Glossy"),
        _row("SV2", material="Metal", finish="Matte"),
    ]
    index = _index(rows)

    election = elect_measure_family(
        _shape(index),
        index,
        (_MATERIAL, _FINISH, _WARRANTY),
        query_for(_shape(index), {"material": ["Plastic"]}),
    )

    assert election is not None
    assert election.forced == (("finish", "Glossy"),)
    assert election.dropped == ("warranty",)
    assert not (set(dict(election.forced)) & set(election.dropped))


_POPULATION = MeasureAxis(
    axis="populationType", kind="shape", role="free", prefer=("Widget", "Gadget")
)
_GRADE = MeasureAxis(axis="grade", kind="constraint", role="basis", prefer=("A", "B"))
_FAMILY_FINISH = MeasureAxis(
    axis="finish", kind="constraint", role="free", prefer=("Matte", "Glossy")
)
_FAMILY_AXES = (_POPULATION, _GRADE, _FAMILY_FINISH)


def _family_rows() -> list[StatVarRow]:
    return [
        _row("SV_W_A_MATTE", population_type="Widget", grade="A", finish="Matte"),
        _row("SV_W_A_GLOSSY", population_type="Widget", grade="A", finish="Glossy"),
        _row("SV_W_B_MATTE", population_type="Widget", grade="B", finish="Matte"),
        _row("SV_G_A_MATTE", population_type="Gadget", grade="A", finish="Matte"),
        _row("SV_G_B_MATTE", population_type="Gadget", grade="B", finish="Matte"),
        _row("SV_W_A_NONE", population_type="Widget", grade="A"),
    ]


def test_siblings_differ_only_on_free_axes_and_exclude_the_elected_partition():
    index = _index(_family_rows())

    election = elect_measure_family(
        _shape(index), index, _FAMILY_AXES, query_for(_shape(index), {})
    )

    assert election is not None
    assert election.elected.values == (
        ("populationType", "Widget"),
        ("grade", "A"),
        ("finish", "Matte"),
    )
    sibling_values = {s.values for s in election.siblings}
    assert (("populationType", "Widget"), ("grade", "A"), ("finish", "Glossy")) in sibling_values
    assert (("populationType", "Widget"), ("grade", "A"), ("finish", None)) in sibling_values
    assert (("populationType", "Gadget"), ("grade", "A"), ("finish", "Matte")) in sibling_values
    assert (("populationType", "Widget"), ("grade", "B"), ("finish", "Matte")) not in sibling_values
    assert (("populationType", "Gadget"), ("grade", "B"), ("finish", "Matte")) not in sibling_values
    assert election.elected.values not in sibling_values
    assert len(election.siblings) == 3


def test_full_set_still_offers_the_other_measure_value_as_a_sibling():
    index = _index(_family_rows())

    election = elect_measure_family(
        _shape(index), index, _FAMILY_AXES, query_for(_shape(index), {"finish": ["Glossy"]})
    )

    assert election is not None
    assert election.elected.values == (
        ("populationType", "Widget"),
        ("grade", "A"),
        ("finish", "Glossy"),
    )
    sibling_values = {s.values for s in election.siblings}
    assert (("populationType", "Widget"), ("grade", "A"), ("finish", "Matte")) in sibling_values


def test_a_bound_non_measure_property_removes_a_partition_outside_its_scope():
    rows = [
        _row("SV1", finish="Matte", region="West"),
        _row("SV2", finish="Glossy", region="East"),
    ]
    index = _index(rows)

    unscoped = elect_measure_family(_shape(index), index, (_FINISH,), query_for(_shape(index), {}))
    assert unscoped is not None
    assert len(unscoped.siblings) == 1

    scoped = elect_measure_family(
        _shape(index), index, (_FINISH,), query_for(_shape(index), {"region": ["West"]})
    )
    assert scoped is not None
    assert scoped.elected.values == (("finish", "Matte"),)
    assert scoped.siblings == ()


def test_no_consistent_partition_yields_no_forced_pair_and_no_sibling():
    rows = [
        _row("SV_G_A", population_type="Gadget", grade="A"),
        _row("SV_G_B", population_type="Gadget", grade="B"),
    ]
    index = _index(rows)

    election = elect_measure_family(
        _shape(index), index, (_POPULATION, _GRADE), query_for(_shape(index), {})
    )

    assert election is None


def test_real_index_elects_gross_nominal_disbursements_with_two_siblings():
    from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index

    index = get_index()
    axes = get_measure_index().axes
    flow_row = next(row for row in index.statvars if row.population_type == "FinancialFlow")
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

    election = elect_measure_family(shape, index, axes, query_for(shape, {}))

    assert election is not None
    elected_values = dict(election.elected.values)
    assert elected_values["populationType"] == "FinancialFlow"
    assert elected_values["measuredProperty"] == "amount"
    assert elected_values["measurementQualifier"] == "Nominal"
    assert elected_values["nettingBasis"] == "Gross"
    assert election.forced == (("financialFlowType", "Disbursement"), ("nettingBasis", "Gross"))
    assert election.dropped == ("financialObligationType",)
    assert len(election.siblings) == 2
    assert all(dict(s.values)["measuredProperty"] != "grantEquivalent" for s in election.siblings)


def test_row_declaring_different_roles_is_neither_elected_nor_a_sibling():
    rows = [
        _row("SV_MATCH", observation_properties=("financingRecipient",), finish="Matte"),
        _row("SV_OTHER_ROLE", observation_properties=("financingProvider",), finish="Glossy"),
    ]
    index = _index(rows)
    shape = _shape(index, declared_roles=("financingRecipient",))

    election = elect_measure_family(shape, index, (_FINISH,), query_for(shape, {}))

    assert election is not None
    assert election.elected.values == (("finish", "Matte"),)
    assert election.siblings == ()


def test_row_declaring_the_shapes_own_roles_is_elected():
    rows = [
        _row("SV_MATCH", observation_properties=("financingRecipient",), finish="Matte"),
        _row("SV_OTHER_ROLE", observation_properties=("financingProvider",), finish="Glossy"),
    ]
    index = _index(rows)
    shape = _shape(index, declared_roles=("financingProvider",))

    election = elect_measure_family(shape, index, (_FINISH,), query_for(shape, {}))

    assert election is not None
    assert election.elected.values == (("finish", "Glossy"),)
    assert election.siblings == ()


def test_empty_observation_properties_reads_as_observation_about():
    # `observation_properties=()` is the index's spelling of a plain subject-only member, so a shape
    # declaring that role still matches it.
    rows = [_row("SV_SUBJECT", observation_properties=(), finish="Matte")]
    index = _index(rows)
    shape = _shape(index, declared_roles=("observationAbout",))

    election = elect_measure_family(shape, index, (_FINISH,), query_for(shape, {}))

    assert election is not None
    assert election.elected.members == ("SV_SUBJECT",)


def test_declared_roles_none_leaves_role_filtering_off():
    # A shape built outside `derive_shapes` (`declared_roles=None`) has no role set to compare, so
    # both rows stay candidates.
    rows = [
        _row("SV_PROVIDER", observation_properties=("financingProvider",), finish="Matte"),
        _row("SV_ROLE", observation_properties=("financingRecipient",), finish="Glossy"),
    ]
    index = _index(rows)
    shape = _shape(index, declared_roles=None)

    election = elect_measure_family(shape, index, (_FINISH,), query_for(shape, {}))

    assert election is not None
    assert election.elected.values == (("finish", "Matte"),)
    assert len(election.siblings) == 1
