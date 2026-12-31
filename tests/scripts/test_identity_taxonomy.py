"""The taxonomy builder gives every five-tuple a release serves its families, from the code
index and from the graph's arcs alike."""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

from dfo_apis.stores.specs.v2 import FIVE_TUPLE_FIELDS, Taxonomy
from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
from dfo_data_tools.indexes.code_index.model.five_tuples import taxonomy_families_by_five_tuple
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc
from scripts.identity_taxonomy import (
    catalogue_rows,
    declared_datasets,
    export_taxonomy,
    release_observers,
    served_rows,
    write_taxonomy,
)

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


def test_a_un_variable_carries_its_agency_provenances_into_its_family(payload):
    """A five-tuple whose variables come from a base provenance and from a UN agency: the
    family of undeclared rows lists the agency's admitted provenances beside the base one, so
    a definition of it admits the UN facets the graph serves under them."""
    shared = (
        UnArc(property="populationType", dcid="Person"),
        UnArc(property="measuredProperty", dcid="lifeExpectancy"),
        UnArc(property="statType", dcid="measuredValue"),
    )
    provenances = {
        "dc/base/WorldDevelopmentIndicators": SimpleNamespace(segment=None),
        "undata/prov/who": SimpleNamespace(segment="who"),
        "undata/prov/unicef": SimpleNamespace(segment="unicef"),
        "undata/prov/withdrawn": SimpleNamespace(segment="who"),
    }
    catalogue = SimpleNamespace(
        arcs=SimpleNamespace(dfo={}, base={"LifeExpectancy_Person": shared}),
        un=SimpleNamespace(
            mirror=SimpleNamespace(
                variables={"undata/who/LIFE_EXP": SimpleNamespace(series="LIFE", arcs=shared)}
            )
        ),
        un_system_enabled=True,
        tables=SimpleNamespace(
            base_variables={
                "LifeExpectancy_Person": SimpleNamespace(
                    provenances=("dc/base/WorldDevelopmentIndicators",)
                )
            },
            provenances=provenances,
        ),
        is_admitted=lambda provenance: provenance != "undata/prov/withdrawn",
    )
    rows = {row.dcid: row for row in catalogue_rows(catalogue)}
    assert rows["undata/who/LIFE_EXP"].datasets == ("undata/prov/who",)
    taxonomy = Taxonomy.model_validate(export_taxonomy(payload, "fixture", served=rows.values()))
    (family,) = _families(taxonomy, "Person|lifeExpectancy|measuredValue||")
    assert family.datasets == {"dc/base/WorldDevelopmentIndicators", "undata/prov/who"}


def test_index_and_graph_reads_give_one_five_tuple_the_same_families(payload):
    index = parse_index(payload)
    graph = served_rows(
        {row.dcid: _arcs(row) for row in index.statvars},
        {row.dcid: row.datasets for row in index.statvars},
    )
    declared = index.datasets.keys()
    from_graph = taxonomy_families_by_five_tuple(graph, index.datasets, declared=declared)
    from_index = taxonomy_families_by_five_tuple(index.statvars, index.datasets, declared=declared)

    def placed(families):
        return sorted(
            (sorted(f.datasets), sorted(f.properties), sorted(map(sorted, f.key_sets)))
            for f in families
        )

    assert from_graph.keys() == from_index.keys()
    for five_tuple, families in from_index.items():
        assert placed(from_graph[five_tuple]) == placed(families)


def test_families_sharing_a_five_tuple_record_their_variables_and_code_readings(payload):
    exported = export_taxonomy(payload, "fixture")
    taxonomy = Taxonomy.model_validate(exported)
    index = parse_index(payload)
    rows = {}
    for row in index.statvars:
        rows.setdefault(row.dcid, row)
    built = taxonomy_families_by_five_tuple(
        rows.values(), index.datasets, declared=index.datasets.keys()
    )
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
    # IATI is opt-in, so a query reads its family only when it names it or alone.
    (iati,) = (
        f
        for f in recorded.values()
        if "dataset/InternationalAidTransparencyInitiative" in f.datasets
    )
    assert iati.opt_in
    assert not crs.opt_in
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


def test_a_dfo_provenance_observing_a_base_variable_joins_the_variables_family(payload):
    index = parse_index(payload)
    declared = min(index.datasets)
    (provenance, *_) = index.provenances_of(declared)
    rows = [
        _person("Count_Person", {}, ("dc/base/Census",)),
        _person("Count_Person_Female", {"gender": "Female"}, ("dc/base/Census",)),
    ]
    before = export_taxonomy(payload, "fixture", served=rows)
    after = export_taxonomy(
        payload, "fixture", served=rows, observers={"Count_Person": (provenance, "provenance/New")}
    )
    old = {family["id"]: family for family in before["families"]}
    new = {family["id"]: family for family in after["families"]}
    people = "@Person|count|measuredValue||"
    assert set(new.pop(people)["datasets"]) == {"dc/base/Census", declared, "provenance/New"}
    old.pop(people)
    assert new == old
    Taxonomy.model_validate(after).check_extension(Taxonomy.model_validate(before))
    with pytest.raises(ValueError, match="Count_Nobody"):
        export_taxonomy(
            payload, "fixture", served=rows, observers={"Count_Nobody": ("provenance/New",)}
        )


def test_the_releases_series_name_the_provenances_observing_a_variable():
    release = SimpleNamespace(
        manifest=SimpleNamespace(release_id="r"),
        tables={
            "series": pa.table(
                {
                    "variable_measured": ["Count_Person", "Count_Person", "Other"],
                    "facet_id": ["1", "1", "2"],
                }
            ),
            "facets": pa.table({"facet_id": ["1", "2"], "provenance": ["provenance/A", "p/B"]}),
        },
    )
    assert release_observers(release, ["Count_Person"]) == {"Count_Person": ("provenance/A",)}
    with pytest.raises(ValueError, match="Unobserved"):
        release_observers(release, ["Unobserved"])


def _person(dcid: str, constraints: dict[str, str], datasets: tuple[str, ...]) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="Person",
        measured_property="count",
        stat_type="measuredValue",
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=(),
        constraint_properties=constraints,
        datasets=datasets,
    )


def test_undeclared_provenances_share_one_family_and_declared_datasets_split(payload):
    listed = parse_index(payload).listed_statvars[0]
    (ids,) = listed.datasets
    rows = [
        _person("Count_Person_Female", {"gender": "Female"}, ("dc/base/Census",)),
        _person(
            "Count_Person_Female_Urban",
            {"gender": "Female", "placeOfResidenceClassification": "Urban"},
            ("dc/base/Census", "dc/base/Survey"),
        ),
        _person("Count_Person_Upto5Years", {"age": "Upto5Years"}, ("dc/base/Survey",)),
        # A UN series row has no provenance.
        _person("Count_Person_Disabled", {"disabilityStatus": "Disabled"}, ()),
        _person("Count_Person_Listed", {"educationalAttainment": "Primary"}, (ids,)),
    ]
    taxonomy = Taxonomy.model_validate(export_taxonomy(payload, "fixture", served=rows))

    families = {family.id: family for family in _families(taxonomy, "Person|count|measuredValue||")}
    assert families.keys() == {
        "@Person|count|measuredValue||",
        f"{ids}@Person|count|measuredValue||",
    }
    union = families["@Person|count|measuredValue||"]
    assert union.properties == {
        "age",
        "disabilityStatus",
        "gender",
        "placeOfResidenceClassification",
    }
    assert union.datasets == {"dc/base/Census", "dc/base/Survey"}
    assert families[f"{ids}@Person|count|measuredValue||"].properties == {"educationalAttainment"}
    # A base-only five-tuple has the one family, so it records no variables.
    only_base = rows[:3]
    alone = Taxonomy.model_validate(export_taxonomy(payload, "fixture", served=only_base))
    (family,) = _families(alone, "Person|count|measuredValue||")
    assert family.id == "@Person|count|measuredValue||"
    assert not family.variables


def test_a_row_a_declared_and_an_undeclared_provenance_publish_sits_in_the_declared_family(
    payload,
):
    listed = parse_index(payload).listed_statvars[0]
    (ids,) = listed.datasets
    rows = [
        _person("Count_Person_Mixed", {"gender": "Female"}, tuple(sorted((ids, "dc/base/X")))),
        _person("Count_Person_Base", {"age": "Upto5Years"}, ("dc/base/X",)),
    ]
    index = parse_index(payload)

    (families,) = taxonomy_families_by_five_tuple(
        rows, index.datasets, declared=declared_datasets(index)
    ).values()

    placed = {family.datasets: {row.dcid for row in family.rows} for family in families}
    assert placed == {(ids,): {"Count_Person_Mixed"}, ("dc/base/X",): {"Count_Person_Base"}}


_PERSON_SHAPE = {
    "kind": "statvar_schema",
    "population_type": "Person",
    "measured_property": "count",
    "stat_type": "measuredValue",
}
_FEMALE = {"property": "gender", "binding": {"state": "value", "ref": "Female"}}


@pytest.fixture
def base_rules(payload, monkeypatch):
    """Identity version 2 rules over a taxonomy where two base provenances publish one
    variable of a five-tuple and carry different properties beside it, so a split by
    provenance would place that variable in two families."""
    from dfo_apis.stores.specs import runtime

    rows = [
        _person("Count_Person_Female", {"gender": "Female"}, ("dc/base/Census", "dc/base/Survey")),
        _person(
            "Count_Person_Female_Urban",
            {"gender": "Female", "placeOfResidenceClassification": "Urban"},
            ("dc/base/Census",),
        ),
        _person("Count_Person_Upto5Years", {"age": "Upto5Years"}, ("dc/base/Survey",)),
        _person("Count_Person_Female_Upto5Years", {"age": "Upto5Years", "gender": "Female"}, ()),
    ]
    taxonomy = Taxonomy.model_validate(export_taxonomy(payload, "fixture", served=rows))
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    monkeypatch.setattr(runtime, "opens_new_definitions", lambda: True)
    monkeypatch.setattr(runtime, "runtime_rules", lambda: rules)
    return rules, [dict(row.constraint_properties) for row in rows]


def test_a_base_five_tuple_mints_and_imports_with_its_one_family(base_rules):
    """A fresh mint states the five-tuple's one family with no sources and keeps an
    unbound slot unbound. The importer writes every family property a version 1 definition
    leaves out as absent, so the legacy member query read back from the imported
    definition admits the variables the version 1 definition admitted."""
    from dfo_spec_kit import identity

    from dfo_apis.datasets.identities.import_v1 import Reference, import_v1
    from dfo_apis.stores.specs import runtime
    from dfo_apis.stores.specs.v2 import admitted_variables, project_v1

    rules, variables = base_rules
    family = "@Person|count|measuredValue||"
    fresh = {
        "identity_version": 2,
        "shape": _PERSON_SHAPE,
        "slots": [_FEMALE, {"property": "age", "binding": {"state": "unbound"}}],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    minted = runtime.import_search_query(fresh)
    assert minted["family"] == family
    assert {slot["property"]: slot["binding"]["state"] for slot in minted["slots"]} == {
        "gender": "value",
        "placeOfResidenceClassification": "absent",
    }
    read = runtime.legacy_member_document(minted)
    assert {slot["property"]: slot["binding"]["state"] for slot in read["slots"]} == {
        "age": "unbound",
        "gender": "value",
    }
    query = project_v1(dict(fresh, identity_version="spec1"), rules)
    assert admitted_variables(read, variables, {}) == admitted_variables(query, variables, {})

    legacy = dict(fresh, identity_version="spec1", slots=[_FEMALE])
    imported = import_v1(
        Reference(key="k", definition=legacy, spec_id=identity.spec_id_from_value(legacy)),
        rules.baseline,
        rules,
    )
    assert imported["family"] == family
    assert {slot["property"]: slot["binding"]["state"] for slot in imported["slots"]} == {
        "age": "absent",
        "gender": "value",
        "placeOfResidenceClassification": "absent",
    }
    before = admitted_variables(project_v1(legacy, rules), variables, {})
    after = admitted_variables(runtime.legacy_member_document(imported), variables, {})
    assert before == after == ({"gender": "Female"},)


def test_a_later_write_adds_to_the_working_file_alone(payload, tmp_path: Path):
    """The cutover file is frozen and the alias table keeps its rows, so a write over files
    that exist only adds to the working taxonomy: a source, a family and a variable the graph
    has dropped stay, beside the source it has added."""

    def exported(release: str, source: str, *dropped: str) -> dict:
        count = {
            "populationType": "Thing",
            "measuredProperty": "count",
            "statType": "measuredValue",
        }
        arcs = {
            dcid: tuple(UnArc(property=prop, dcid=value) for prop, value in shape.items())
            for dcid, shape in {
                "Count_Thing": count,
                "Area_Thing": {**count, "measuredProperty": "area"},
            }.items()
            if dcid not in dropped
        }
        served = served_rows(arcs, dict.fromkeys(arcs, (source,)))
        return export_taxonomy(payload, release, served=served)

    first = exported("first", "dc/base/Old")
    write_taxonomy(first, tmp_path)
    (tmp_path / "aliases.json").write_text('{"country/SEN_NEW": "country/SEN"}\n')

    second = exported("second", "dc/base/New", "Area_Thing")
    # The release reads one variable fewer of a five-tuple with several families.
    split = next(family for family in second["families"] if family.get("variables"))
    del split["variables"][0]
    broader = next(iter(second["expansions"]))
    second["expansions"][broader] = [*second["expansions"][broader], "CodeAddedLater"]
    write_taxonomy(second, tmp_path)

    cutover, working = (
        json.loads(gzip.decompress((tmp_path / name).read_bytes()))
        for name in ("cutover.json.gz", "working.json.gz")
    )
    assert cutover == first
    assert working["release"] == "second"
    assert working["variables"] == first["variables"]
    assert working["expansions"] == first["expansions"]
    assert {
        family["five_tuple"]: family["datasets"]
        for family in working["families"]
        if family["five_tuple"].startswith("Thing|")
    } == {
        "Thing|count|measuredValue||": ["dc/base/New", "dc/base/Old"],
        "Thing|area|measuredValue||": ["dc/base/Old"],
    }
    kept = {family["id"]: family.get("variables") for family in first["families"]}
    assert {family["id"]: family.get("variables") for family in working["families"]} == kept
    assert json.loads((tmp_path / "aliases.json").read_text()) == {"country/SEN_NEW": "country/SEN"}


def test_a_later_write_refuses_a_changed_binding(payload, tmp_path: Path):
    first = export_taxonomy(payload, "first")
    write_taxonomy(first, tmp_path)
    second = export_taxonomy(payload, "second")
    second["families"][0]["composite_sources"] = ["provenance/Other"]

    with pytest.raises(ValueError, match=re.escape(second["families"][0]["id"])):
        write_taxonomy(second, tmp_path)
