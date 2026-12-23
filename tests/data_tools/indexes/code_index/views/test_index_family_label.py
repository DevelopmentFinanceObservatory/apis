"""Test `index_family_label` over every family of the fixture index.

An index family's label names only what every one of its rows shares, so the code of a slot
the family spans never enters it, whichever row a sample happens to hold."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence

import pytest

from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.code_index.views import labels
from dfo_data_tools.indexes.code_index.views.labels import index_family_label, rows_held_codes
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_INDEX = load_index(INDEX_FIXTURE)
_FAMILIES = [family for families in _INDEX.families_by_five_tuple.values() for family in families]


def _family_id(family: IndexFamily) -> str:
    five_tuple = family.five_tuple
    ratio = "/ratio" if five_tuple.measurement_denominator else ""
    return f"{five_tuple.measured_property}/{five_tuple.population_type}{ratio}/{family.datasets}"


def _label(family: IndexFamily) -> str:
    return index_family_label(
        family,
        index=_INDEX,
        measure_index=get_measure_index(),
        denominator_noun="GNI",
        population_type_label="unlabelled population",
    )


@pytest.mark.parametrize("family", _FAMILIES, ids=_family_id)
def test_a_family_label_names_no_code_its_rows_differ_on(family):
    label = _label(family).lower()
    for prop in family.properties:
        values = {row.constraint_properties.get(prop) for row in family.rows}
        if len(values) == 1:
            continue
        for value in values - {None}:
            row = _INDEX.code_by_dcid(value)
            if row is None:
                continue
            assert not re.search(rf"\b{re.escape(row.label.lower())}\b", label), (
                f"{label!r} names {prop}={value}, which the family's rows differ on"
            )


@pytest.mark.parametrize("family", _FAMILIES, ids=_family_id)
def test_every_family_leads_with_its_population_and_a_declared_measure_label(family):
    """Each family's label names its population type, then the declared partition label
    over the measure axes its rows share, so none falls back to its population type alone."""
    head = _label(family).split(", ")[0].removesuffix(" as a share of GNI")
    assert head.startswith("Unlabelled population ")
    assert head != "Unlabelled population"


@pytest.mark.parametrize("family", _FAMILIES, ids=_family_id)
def test_a_familys_kept_reads_are_those_of_its_rows(family):
    """`IndexFamily.values` keeps the order rows first state a property and a value in,
    which a shape's slot keys and slot taxonomy follow."""
    stated = [
        (prop, value) for row in family.rows for prop, value in row.constraint_properties.items()
    ]

    assert list(family.values) == list(dict.fromkeys(prop for prop, _ in stated))
    for prop, values in family.values.items():
        assert values == tuple(dict.fromkeys(value for named, value in stated if named == prop))
    assert family.common_properties == {
        prop
        for prop in family.values
        if all(prop in row.constraint_properties for row in family.rows)
    }
    assert family.roles == {role for row in family.rows for role in row.observation_properties}


def test_a_partition_label_reads_the_codes_every_row_holds(monkeypatch):
    """The codes a partition label may name are those of the properties every row states, so
    a property one row leaves open adds none, though the others share its code."""
    offered = []

    def recorded(pairs, partition_labels, *, held_codes):
        offered.append(held_codes)

    monkeypatch.setattr(labels, "label_for_pairs", recorded)
    whole, prop = next(
        (family, prop)
        for family in _FAMILIES
        if len(family.rows) > 1
        for prop, _code in sorted(rows_held_codes(_INDEX, _constraints(family.rows)))
    )
    first, *rest = whole.rows
    kept = {p: value for p, value in first.constraint_properties.items() if p != prop}
    rows = (dataclasses.replace(first, constraint_properties=kept), *rest)
    partial = dataclasses.replace(
        whole, rows=rows, key_sets=frozenset(map(frozenset, _constraints(rows)))
    )

    for family in (whole, partial):
        _label(family)

    assert offered == [
        rows_held_codes(_INDEX, _constraints(family.rows)) for family in (whole, partial)
    ]
    assert prop in dict(offered[0])
    assert prop not in dict(offered[1])


def _constraints(rows: Sequence[StatVarRow]) -> list[Mapping[str, str]]:
    return [row.constraint_properties for row in rows]
