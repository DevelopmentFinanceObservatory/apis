"""The taxonomy builder gives every five-tuple a release serves its families, from the code
index and from the graph's arcs alike."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from dfo_apis.stores.specs.v2 import FIVE_TUPLE_FIELDS, Taxonomy
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.five_tuples import families_by_five_tuple
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc
from scripts.identity_taxonomy import export_taxonomy, served_rows

_INDEX = Path(__file__).resolve().parents[1] / "fixtures" / "code_index" / "index.json.gz"


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(gzip.decompress(_INDEX.read_bytes()))


def _arcs(row: StatVarRow) -> tuple[UnArc, ...]:
    """`row` as the `->*` arcs the graph answers for its variable."""
    arcs = [
        UnArc(property=prop, dcid=value)
        for prop, value in (
            ("populationType", row.population_type),
            ("measuredProperty", row.measured_property),
            ("statType", row.stat_type),
            ("measurementQualifier", row.measurement_qualifier),
            ("measurementDenominator", row.measurement_denominator),
        )
        if value
    ]
    arcs += [UnArc(property="observationProperties", dcid=r) for r in row.observation_properties]
    for prop, value in row.constraint_properties.items():
        arcs += [
            UnArc(property="constraintProperties", dcid=prop),
            UnArc(property=prop, dcid=value),
        ]
    return tuple(arcs)


def _families(taxonomy: Taxonomy, five_tuple: str) -> list:
    return [family for family in taxonomy.families if family.five_tuple == five_tuple]


def test_served_variables_outside_the_index_get_families(payload):
    listed = parse_index(payload).listed_statvars[0]
    arcs = {
        "undata/x/A": (
            UnArc(property="populationType", dcid="undata/sdg/SERIES-X"),
            UnArc(property="measuredProperty", dcid="value"),
            UnArc(property="statType", dcid="measuredValue"),
            UnArc(property="constraintProperties", dcid="undataSex"),
            UnArc(property="undataSex", dcid="undata/SEX-F"),
        ),
        "Count_Thing": (
            UnArc(property="populationType", dcid="Thing"),
            UnArc(property="measuredProperty", dcid="count"),
            UnArc(property="statType", dcid="measuredValue"),
        ),
        "Amount_Emissions_PerCapita": (
            UnArc(property="populationType", dcid="Emissions"),
            UnArc(property="measuredProperty", dcid="amount"),
            UnArc(property="statType", dcid="measuredValue"),
            UnArc(property="measurementDenominator", dcid="PerCapita", types=("ProvisionalNode",)),
        ),
        "Absent_From_Graph": (),
        # The graph gives a listed variable no provenance; the index does.
        listed.dcid: _arcs(listed),
    }
    rows = served_rows(arcs, {"Count_Thing": ["dc/base/Things"]})
    assert "Absent_From_Graph" not in {row.dcid for row in rows}
    taxonomy = Taxonomy.model_validate(export_taxonomy(payload, "fixture", served=rows))

    (mixer,) = _families(taxonomy, "undata/sdg/SERIES-X|value|measuredValue||")
    assert mixer.properties == {"undataSex"}
    assert not mixer.datasets
    (empty,) = _families(taxonomy, "Thing|count|measuredValue||")
    assert empty.properties == frozenset()
    assert empty.key_sets == (frozenset(),)
    assert empty.datasets == {"dc/base/Things"}
    unresolved = {
        "kind": "statvar_schema",
        "population_type": "Emissions",
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_denominator": {"unresolved": True},
    }
    assert taxonomy.families_for(unresolved)
    listed_key = "|".join(
        getattr(listed, field) or ""
        for field in (
            "population_type",
            "measured_property",
            "stat_type",
            "measurement_qualifier",
            "measurement_denominator",
        )
    )
    assert any(
        family.datasets == set(listed.datasets) for family in _families(taxonomy, listed_key)
    )


def test_index_and_graph_reads_give_one_five_tuple_the_same_families(payload):
    index = parse_index(payload)
    graph = served_rows(
        {row.dcid: _arcs(row) for row in index.statvars},
        {row.dcid: row.datasets for row in index.statvars},
    )
    from_graph = families_by_five_tuple(graph, index.datasets)

    def placed(families):
        return sorted(
            (sorted(f.datasets), sorted(f.properties), sorted(map(sorted, f.key_sets)))
            for f in families
        )

    assert from_graph.keys() == index.families_by_five_tuple.keys()
    for five_tuple, families in index.families_by_five_tuple.items():
        assert placed(from_graph[five_tuple]) == placed(families)


def test_families_sharing_a_five_tuple_record_their_variables_and_code_readings(payload):
    exported = export_taxonomy(payload, "fixture")
    taxonomy = Taxonomy.model_validate(exported)
    index = parse_index(payload)
    rows = {}
    for row in index.statvars:
        rows.setdefault(row.dcid, row)
    built = families_by_five_tuple(rows.values(), index.datasets)
    key = "FinancialFlow|amount|measuredValue|Nominal|"
    (flows,) = (
        group
        for shape, group in built.items()
        if "|".join(getattr(shape, field) or "" for field in FIVE_TUPLE_FIELDS) == key
    )
    assert len(flows) > 1
    recorded = {family.id: family for family in _families(taxonomy, key)}
    for family in flows:
        (stored,) = (f for f in recorded.values() if f.datasets == set(family.datasets))
        assert {tuple(sorted(v.items())) for v in stored.variables} == {
            tuple(sorted(row.constraint_properties.items())) for row in family.rows
        }
    (crs,) = (
        f for f in recorded.values() if "provenance/OECDCreditorReportingSystem" in f.datasets
    )
    purposes = {
        values["crsPurpose"]
        for family in taxonomy.families
        for values in family.variables
        if "crsPurpose" in values
    }
    read = set(crs.expansions["CRSPurposeCode110"])
    assert read == set(index.expansion("CRSPurposeCode110")) & purposes - {"CRSPurposeCode110"}
    assert read & {v.get("crsPurpose") for v in crs.variables}
    # A five-tuple with one family records nothing.
    assert all(
        not family.variables
        for family in taxonomy.families
        if sum(f.five_tuple == family.five_tuple for f in taxonomy.families) == 1
    )
