"""Lists populated measure partitions and finds exact axis values in the fixture CRS index."""

from __future__ import annotations

from dataclasses import replace

import pytest

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values import measure_families
from dfo_apis.search.families.values.measure_election import (
    shape_query,
)
from dfo_apis.search.families.values.measure_families import (
    measure_family_partitions,
    partition_for_values,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from tests.apis.search.support._index_slots import crs_flow_slot_keys, index_slot_keys, query_for

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_CRS = "provenance/OECDCreditorReportingSystem"


def _crs_shape() -> ShapeDraft:
    index = get_index()
    flow_row = next(row for row in index.statvars if row.population_type == "FinancialFlow")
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


def test_returns_all_four_populated_partitions_for_the_crs_shape():
    index = get_index()
    axes = get_measure_index().axes

    partitions = measure_family_partitions(_crs_shape(), index, axes, query_for(_crs_shape(), {}))

    assert len(partitions) == 4


def test_returns_an_empty_tuple_for_a_shape_the_index_does_not_carry():
    index = get_index()
    axes = get_measure_index().axes
    shape = ShapeDraft(
        shape_id="unindexed",
        label="unindexed",
        pop_type_dcid="FinancialFlow",
        meas_prop_dcid="amount",
        stat_type_dcid="noSuchStatType",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=(),
    )

    assert measure_family_partitions(shape, index, axes, query_for(shape, {})) == ()


def test_partition_for_values_finds_each_populated_partition_by_its_own_tuple():
    index = get_index()
    axes = get_measure_index().axes
    partitions = measure_family_partitions(_crs_shape(), index, axes, query_for(_crs_shape(), {}))

    for partition in partitions:
        found = partition_for_values(partitions, dict(partition.values))
        assert found is partition


def test_partition_for_values_returns_none_for_a_tuple_no_partition_holds():
    index = get_index()
    axes = get_measure_index().axes
    partitions = measure_family_partitions(_crs_shape(), index, axes, query_for(_crs_shape(), {}))
    axis_names = tuple(axis.axis for axis in axes)
    bogus = dict.fromkeys(axis_names, "NoSuchValue")

    assert partition_for_values(partitions, bogus) is None


def test_partition_for_values_distinguishes_none_from_a_value_in_both_directions():
    index = get_index()
    axes = get_measure_index().axes
    partitions = measure_family_partitions(_crs_shape(), index, axes, query_for(_crs_shape(), {}))

    # Flow partitions omit this axis; commitment partitions declare a value.
    none_partition = next(
        p for p in partitions if dict(p.values)["financialObligationType"] is None
    )
    none_values = dict(none_partition.values)
    assert partition_for_values(partitions, none_values) is none_partition

    valued_partition = next(
        p for p in partitions if dict(p.values)["financialObligationType"] is not None
    )
    valued_values = dict(valued_partition.values)
    assert none_values["financialObligationType"] != valued_values["financialObligationType"]

    # Adding the commitment value to a flow tuple yields no partition.
    swapped = {**none_values, "financialObligationType": valued_values["financialObligationType"]}
    assert partition_for_values(partitions, swapped) is None

    # Clearing the commitment value from its obligation tuple also matches nothing.
    forced_none = {**valued_values, "financialObligationType": None}
    assert partition_for_values(partitions, forced_none) is None


@pytest.mark.parametrize(
    ("population_type", "measured_property"),
    [
        ("FinancialFlow", "amount"),
        ("FinancialFlow", "grantEquivalent"),
        ("FinancialObligation", "amount"),
    ],
)
@pytest.mark.parametrize(
    "role_keys", [(), ("origin",), ("destination",), ("origin", "destination")]
)
def test_a_crs_shape_reads_every_crs_row_of_its_measure_siblings(
    monkeypatch, population_type, measured_property, role_keys
):
    """Each sibling five-tuple elects its rows apart, and every CRS shape still reads the
    CRS rows of all four siblings whole, whatever places the query binds, and no DAC1 row
    the same five-tuples carry: CRS flows, net and gross, grant equivalents and
    commitments. The rows come in index order, and each distinct five-tuple and role
    declaration among them is tested once."""
    index = get_index()
    shape = ShapeDraft(
        shape_id="crs",
        label="crs",
        pop_type_dcid=population_type,
        meas_prop_dcid=measured_property,
        stat_type_dcid="measuredValue",
        meas_qual_dcid="Nominal",
        meas_denom_dcid=None,
        slot_keys=index_slot_keys(
            population_type=population_type,
            measured_property=measured_property,
            measurement_qualifier="Nominal",
        ),
        declared_roles=("financingProvider", "financingRecipient"),
    )
    query = shape_query(shape, [], role_keys)

    partitions = measure_family_partitions(shape, index, get_measure_index().axes, query)

    expected = [
        row.dcid
        for row in index.statvars
        if _CRS in row.datasets
        and row.measured_property in ("amount", "grantEquivalent")
        and row.measurement_denominator is None
    ]
    assert len(partitions) == 4
    assert {dcid for partition in partitions for dcid in partition.members} == set(expected)

    tested = []
    holds_fields = measure_families._holds_fields

    def counted(facts, held):
        tested.append((facts.read_five_tuple(), facts.row.observation_properties))
        return holds_fields(facts, held)

    monkeypatch.setattr(measure_families, "_holds_fields", counted)
    rows = measure_families._measure_family_rows(shape, index, get_measure_index().axes, query)
    assert [row.dcid for row in rows] == expected
    assert tested
    assert len(tested) == len(set(tested))


def test_a_row_declaring_other_roles_is_left_out_beside_rows_of_its_five_tuple(monkeypatch):
    """Every second row declares its first role alone, which the shape does not admit."""
    index = get_index()
    shape = replace(_crs_shape(), declared_roles=("financingProvider", "financingRecipient"))
    query = query_for(shape, {})
    axes = get_measure_index().axes
    whole = [row.dcid for row in measure_families._measure_family_rows(shape, index, axes, query)]
    one_role: set[str] = set()
    read = CodeIndex.filter

    def filtered(self, constraints):
        rows = list(read(self, constraints))
        one_role.update(row.dcid for row in rows[1::2])
        return [
            replace(row, observation_properties=row.observation_properties[:1])
            if row.dcid in one_role
            else row
            for row in rows
        ]

    monkeypatch.setattr(CodeIndex, "filter", filtered)
    rows = measure_families._measure_family_rows(shape, index, axes, query)

    assert one_role.intersection(whole)
    assert [row.dcid for row in rows] == [dcid for dcid in whole if dcid not in one_role]
