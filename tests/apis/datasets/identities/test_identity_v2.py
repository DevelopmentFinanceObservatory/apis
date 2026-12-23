"""Contract checks for the pure identity-v2 definition."""

import json
import os
from pathlib import Path
from types import MappingProxyType

import pytest
from dfo_spec_kit import identity
from dfo_spec_kit.identity import IdentityError, mint_spec_id
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from dfo_apis.datasets.identities import import_v1
from dfo_apis.datasets.identities.import_v1 import Reference, import_base
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.v2 import (
    Family,
    IdentityRules,
    Taxonomy,
    canonical_projection,
    canonicalize,
    prepare_definition,
)

CONTRACT = Path(__file__).resolve().parents[4] / "contract" / "identity-v2"
TAXONOMY = Taxonomy.model_validate_json((CONTRACT / "taxonomy.fixture.json").read_bytes())
DEFINITION: dict = {
    "identity_version": 2,
    "shape": {
        "kind": "statvar_schema",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
    },
    "slots": [],
    "entities": {},
    "requested_window": {"kind": "all"},
}


def rules_for(taxonomy=TAXONOMY, aliases=None, baseline=TAXONOMY):
    return IdentityRules(baseline=baseline, working=taxonomy, aliases=aliases or {})


def canonical(definition, *, taxonomy=TAXONOMY, aliases=None):
    if "slots" in definition:
        projection = canonical_projection(definition, rules=rules_for(taxonomy, aliases))
        definition = public_definition(projection)
    return canonicalize(definition, rules=rules_for(taxonomy, aliases))


def test_published_vectors():
    vectors = json.loads((CONTRACT / "vectors.json").read_bytes())
    schema = json.loads((CONTRACT / "vector.schema.json").read_bytes())
    definition = json.loads((CONTRACT / "definition.schema.json").read_bytes())
    registry = Registry().with_resource(
        "definition.schema.json", Resource.from_contents(definition)
    )
    derived = json.loads((CONTRACT / "derived.schema.json").read_bytes())
    registry = registry.with_resource("derived.schema.json", Resource.from_contents(derived))
    Draft202012Validator(schema, registry=registry).validate(vectors)
    for vector in vectors:
        expected = vector["canonical"].encode("utf-8")
        actual = canonical(vector["definition"])
        assert actual == expected, vector["name"]
        assert mint_spec_id(actual) == vector["id"], vector["name"]
        assert canonical(json.loads(actual)) == expected, vector["name"]


def test_family_requirement_applies_only_to_new_definitions():
    public = public_definition(DEFINITION)
    absent_taxonomy = Taxonomy(families=())
    dataset_id, original_bytes = prepare_definition(
        public, rules=rules_for(absent_taxonomy, baseline=absent_taxonomy)
    )
    restored = prepare_definition(
        json.loads(original_bytes), rules=rules_for(), supplied_id=dataset_id
    )
    assert restored == (dataset_id, original_bytes)
    with pytest.raises(IdentityError, match="Choose a family"):
        prepare_definition(public, rules=rules_for())
    with pytest.raises(IdentityError, match="stated id"):
        prepare_definition(
            {**public, "family": "test-flow"},
            rules=rules_for(),
            supplied_id=dataset_id,
        )


def test_append_only_changes_keep_existing_bytes():
    family = TAXONOMY.families[0]
    extra_family = Family(
        id="another-family", five_tuple=family.five_tuple, datasets=[], properties=[]
    )
    expanded_taxonomy = Taxonomy(
        families=(
            family.model_copy(update={"properties": family.properties | {"aidType"}}),
            *TAXONOMY.families[1:],
            extra_family,
        )
    )
    original = {
        **DEFINITION,
        "family": family.id,
        "slots": [{"property": "sector", "binding": {"state": "absent"}}],
    }
    expected = canonical(original)
    aliases = {"subSector": "sector", "moneyAmount": "amount"}
    renamed = {
        **original,
        "shape": {**DEFINITION["shape"], "measured_property": "moneyAmount"},
        "slots": [{"property": "subSector", "binding": {"state": "absent"}}],
    }
    assert canonical(original, taxonomy=expanded_taxonomy, aliases=aliases) == expected
    assert canonical(renamed, taxonomy=expanded_taxonomy, aliases=aliases) == expected


def test_new_provenance_members_preserve_invariant_free_family_bytes():
    family = TAXONOMY.families[0].model_copy(
        update={"invariants": {}, "members": {"first": "provenance/testFlow"}}
    )
    frozen = Taxonomy(families=(family,))
    expanded = Taxonomy(
        families=(
            family.model_copy(
                update={"members": {**family.members, "later": "provenance/testFlow"}}
            ),
        )
    )
    for source in ("first", "later"):
        doc = {
            **public_definition(DEFINITION),
            "family": family.id,
            "facets": {"provenance": source},
        }
        sid, data = prepare_definition(doc, rules=rules_for(frozen, baseline=frozen))
        assert prepare_definition(
            json.loads(data), supplied_id=sid, rules=rules_for(expanded, baseline=frozen)
        ) == (sid, data)
    legacy = dict(
        DEFINITION,
        identity_version="spec1",
        facets={"provenance": {"state": "value", "ref": "first"}},
    )
    ref = Reference(key="first", definition=legacy, spec_id=identity.spec_id_from_value(legacy))
    assert import_base(ref, frozen, expanded, {}) == import_base(ref, frozen, frozen, {})
    with pytest.raises(ValueError, match="rewrites family"):
        frozen.check_extension(expanded)


def test_imports_build_the_rules_once_for_one_taxonomy_and_alias_table(monkeypatch):
    built = []

    def counted(**fields):
        built.append(fields)
        return IdentityRules(**fields)

    monkeypatch.setattr(import_v1, "IdentityRules", counted)
    refs = []
    for kind in ("all", "latest"):
        legacy = {**DEFINITION, "identity_version": "spec1", "requested_window": {"kind": kind}}
        spec_id = identity.spec_id_from_value(legacy)
        refs.append(Reference(key=kind, definition=legacy, spec_id=spec_id))
    taxonomy = TAXONOMY.model_copy()

    # Each import takes its own copy of the alias table, as the callers pass one.
    for ref in refs:
        import_base(ref, taxonomy, taxonomy, {"later": "first"})
    assert len(built) == 1

    # A reload parses a new taxonomy, and a changed alias table is another import too.
    reloaded = TAXONOMY.model_copy()
    import_base(refs[0], reloaded, reloaded, {"later": "first"})
    import_base(refs[0], reloaded, reloaded, {"later": "second"})
    assert len(built) == 3
    assert built[1]["baseline"] is reloaded
    assert built[2]["aliases"] == {"later": "second"}


@pytest.mark.parametrize(
    "members",
    [
        {"first": "other"},
        {"first": "provenance/testFlow", "other": "provenance/testFlow"},
    ],
)
def test_member_additions_cannot_retarget_members_or_dataset_names(members):
    family = TAXONOMY.families[0].model_copy(
        update={
            "invariants": {},
            "datasets": frozenset({"other", "provenance/testFlow"}),
            "members": {"first": "provenance/testFlow"},
        }
    )
    with pytest.raises(ValueError, match="rewrites family"):
        Taxonomy(families=(family.model_copy(update={"members": members}),)).check_extension(
            Taxonomy(families=(family,))
        )


def test_a_base_provenance_joining_an_invariant_free_family_keeps_its_ids():
    """A later release whose base provenance `later` joins an invariant-free family, as the
    family of undeclared rows grows (`scripts/identity_taxonomy.py`): the working taxonomy
    extends the frozen one, keeps every stored id's bytes and places a definition pinning
    `later` in the family."""
    family = TAXONOMY.families[0].model_copy(update={"id": "@flow", "invariants": {}})
    frozen = Taxonomy(families=(family,))
    grown = family.model_copy(update={"datasets": family.datasets | {"later"}})
    working = Taxonomy(families=(grown,))
    working.check_extension(frozen)
    stored = {**public_definition(DEFINITION), "family": family.id}
    sid, data = prepare_definition(stored, rules=rules_for(frozen, baseline=frozen))
    assert prepare_definition(
        json.loads(data), supplied_id=sid, rules=rules_for(working, baseline=frozen)
    ) == (sid, data)
    pinned = {**stored, "facets": {"provenance": "later"}}
    assert prepare_definition(pinned, rules=rules_for(working, baseline=frozen))


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"datasets": frozenset({"provenance/testFlow"})}, id="dataset-removed"),
        pytest.param(
            {"datasets": frozenset({"provenance/testFlow", "other", "later"}), "opt_in": True},
            id="opt-in-flipped",
        ),
        pytest.param(
            {"datasets": frozenset({"provenance/testFlow", "other", "first"})},
            id="dataset-named-a-member",
        ),
    ],
)
def test_dataset_growth_cannot_rewrite_a_family(change):
    family = TAXONOMY.families[0].model_copy(
        update={
            "invariants": {},
            "datasets": frozenset({"provenance/testFlow", "other"}),
            "members": {"first": "provenance/testFlow"},
        }
    )
    with pytest.raises(ValueError, match="rewrites family"):
        Taxonomy(families=(family.model_copy(update=change),)).check_extension(
            Taxonomy(families=(family,))
        )


def test_a_family_with_invariants_cannot_gain_a_dataset():
    family = TAXONOMY.families[0]
    grown = family.model_copy(update={"datasets": family.datasets | {"later"}})
    with pytest.raises(ValueError, match="rewrites family"):
        Taxonomy(families=(grown,)).check_extension(Taxonomy(families=(family,)))


def test_unbound_and_absent_have_different_bytes():
    base = {**DEFINITION, "family": "test-flow"}
    unbound = {**base, "slots": [{"property": "sector", "binding": {"state": "unbound"}}]}
    absent = {**base, "slots": [{"property": "sector", "binding": {"state": "absent"}}]}
    assert canonical(base) == canonical(unbound)
    assert canonical(base) != canonical(absent)


def test_invariant_requires_the_named_provenance():
    base = {**DEFINITION, "family": "test-flow"}
    exact = [{"property": "nettingBasis", "binding": {"state": "exact", "ref": "Net"}}]
    assert canonical({**base, "slots": exact}) != canonical(base)
    pinned = {**base, "facets": {"provenance": {"state": "value", "ref": "provenance/testFlow"}}}
    assert canonical({**pinned, "slots": exact}) == canonical(pinned)


def test_party_totals_only_affects_open_party_roles():
    assert canonical({**DEFINITION, "party_totals": "kept"}) == canonical(DEFINITION)
    opened = {**DEFINITION, "open_roles": ["origin"]}
    assert canonical(opened) == canonical({**opened, "party_totals": "left_out"})
    assert canonical(opened) != canonical({**opened, "party_totals": "kept"})


@pytest.mark.parametrize(
    "change",
    [
        {"identity_version": "spec2"},
        {"party_totals": None},
        {"family": None},
        {"family": "other-flow"},
        {"family": "test-flow", "slots": [{"property": "aidType", "binding": {"state": "absent"}}]},
        {"slots": [{"property": "sector", "binding": {"state": "absent", "ref": "A"}}]},
        {"slots": [{"property": "sector", "binding": {"state": "absent"}}] * 2},
        {"slots": [{"property": "sector", "binding": {"state": "absent"}, "other": 1}]},
        {"open_roles": ["origin"], "entities": {"creditor": ["country/FRA"]}},
    ],
)
def test_malformed_definition_is_refused(change):
    with pytest.raises(IdentityError):
        canonical({**DEFINITION, **change})


def test_legacy_vectors():
    directory = Path(os.environ.get("DFO_SPEC_KIT_DIR", CONTRACT.parent)) / "vectors" / "identity"
    expected = json.loads((CONTRACT / "legacy.json").read_bytes())
    if not directory.exists() and not os.getenv("DFO_SPEC_KIT_REQUIRED"):
        pytest.skip("Set DFO_SPEC_KIT_DIR to the pinned contract checkout")
    assert set(expected) == {path.stem for path in directory.glob("*.json")}
    schema = Draft202012Validator(json.loads((CONTRACT / "definition.schema.json").read_bytes()))
    ids = {}
    for name, target in expected.items():
        vector = json.loads((directory / f"{name}.json").read_bytes())
        try:
            if "input_bytes" in vector:
                doc = identity.parse_identity_bytes(bytes.fromhex(vector["input_bytes"]))
            else:
                doc = vector["input"]
            old = identity.spec_id_from_value(doc)
        except IdentityError:
            assert vector["classification"] == "negative" and target is None, name
            continue
        assert vector["classification"] == "positive" and vector["spec_id"] == old
        assert isinstance(doc, dict)
        ref = Reference(key=name, definition=doc, spec_id=old)
        data = import_base(ref, TAXONOMY, TAXONOMY, {})
        schema.validate(json.loads(data))
        assert mint_spec_id(data) == ids.setdefault(old, target) == target, name
        assert prepare_definition(json.loads(data), supplied_id=target, rules=rules_for()) == (
            target,
            data,
        )
    assert len(set(ids.values())) == len(ids) == 48


def test_public_roles_and_slots():
    doc = {
        "identity_version": 2,
        "shape": {"measure": "oda", "slots": {"sector": None}},
        "roles": {"provider": ["country/DEU"]},
        "open_roles": ["sector", "recipient"],
    }
    stored = json.loads(canonical(doc))
    assert stored["shape"] == {"measure": "oda"}
    assert stored["party_totals"] == "left_out"
    assert canonical(stored) == canonical(doc)
    with pytest.raises(IdentityError):
        canonical(doc, aliases={"a": "b", "b": "c"})


def test_grouped_import():
    from dfo_apis.datasets.identities.import_v1 import grouped_definition

    data = grouped_definition(
        "spec_" + "0" * 32, {"op": "sum", "by": ["sector"], "levels": {"sector": 1}}
    )
    assert data["steps"] == [
        {
            "as": "total",
            "input": "base",
            "op": "aggregate",
            "by": [{"role": "sector", "level": 1}],
            "operation": "sum",
        }
    ]


def test_growth_cannot_rewrite_invariants():
    changed = TAXONOMY.families[0].model_copy(update={"invariants": {}})
    with pytest.raises(ValueError, match="rewrites"):
        Taxonomy(families=(changed, *TAXONOMY.families[1:])).check_extension(TAXONOMY)


def test_legacy_grouping_order_does_not_change_the_id():
    from dfo_apis.datasets.identities.import_v1 import grouped_definition

    def grouped(by):
        return grouped_definition("spec_" + "0" * 32, {"op": "sum", "by": by})

    assert grouped(["sector", "time_period"]) == grouped(["time_period", "sector"])


def test_null_provenance_is_a_binding():
    doc = {"identity_version": 2, "shape": {"measure": "aid"}}
    stated = {**doc, "facets": {"provenance": None}}
    assert canonical(stated) != canonical(doc)
    assert canonical(json.loads(canonical(stated))) == canonical(stated)


@pytest.mark.parametrize(
    ("recipe", "table"),
    [
        ("ONEBilateralAndImputedMultilateral", "OECDCreditorReportingSystem"),
        ("ONEDAC2aBilateralAndImputedMultilateral", "OECDDAC2A"),
        ("ONEDAC2aBilateral", "OECDDAC2A"),
        ("ONEOECDHeadlineODA", "OECDDAC1"),
    ],
)
def test_fresh_composite_uses_its_anchor_without_rewriting_provenance(recipe, table):
    """A fresh definition naming a composite, and its version 1 original as the cutover
    import reads it, place in the family of the composite's anchor table."""
    import gzip

    from dfo_apis.datasets.identities.import_v1 import import_v1
    from dfo_apis.stores.specs.v2 import select_family
    from scripts.identity_taxonomy import export_taxonomy

    fixture = CONTRACT.parents[1] / "tests/fixtures/code_index/index.json.gz"
    taxonomy = Taxonomy.model_validate(
        export_taxonomy(json.loads(gzip.decompress(fixture.read_bytes())), "fixture")
    )
    rules = rules_for(taxonomy, baseline=taxonomy)
    doc = {
        "identity_version": 2,
        "shape": {
            "kind": "statvar_schema",
            "population_type": "FinancialFlow",
            "measured_property": "amount",
            "stat_type": "measuredValue",
            "measurement_qualifier": "Nominal",
        },
        "requested_window": {"kind": "all"},
        "slots": [],
        "entities": {},
        "facets": {"provenance": {"state": "value", "ref": "provenance/" + recipe}},
    }
    result = canonical_projection(doc, rules=rules, choose_family=True)
    assert result["family"].startswith("provenance/" + table + "@")
    assert result["facets"] == doc["facets"]
    assert canonical_projection(result, rules=rules) == result
    with pytest.raises(IdentityError, match="Ambiguous family"):
        select_family(doc, taxonomy.families_for(doc["shape"]))
    legacy = dict(doc, identity_version="spec1")
    ref = Reference(key="k", definition=legacy, spec_id=identity.spec_id_from_value(legacy))
    imported = import_v1(ref, taxonomy, rules)
    assert (imported["family"], imported["facets"]) == (result["family"], doc["facets"])


def test_release_taxonomy_export():
    import gzip

    from scripts.identity_taxonomy import export_taxonomy

    fixture = CONTRACT.parents[1] / "tests/fixtures/code_index/index.json.gz"
    with gzip.open(fixture, "rt", encoding="utf-8") as file:
        payload = json.load(file)
    exported = export_taxonomy(payload, "fixture")
    taxonomy = Taxonomy.model_validate(exported)
    assert exported["content_hash"] == payload["stamp"]["content_hash"]
    assert exported["release"] == "fixture"
    assert len({family.five_tuple for family in taxonomy.families}) == 9
    assert any(
        family.invariants.get("crsTypeOfFlow") == "CRSTypeOfFlow10" for family in taxonomy.families
    )


@pytest.mark.parametrize(
    ("dataset", "prop", "value", "change"),
    [
        (
            "newMember",
            "nettingBasis",
            "Net",
            {"members": {"provenance/newMember": "provenance/testFlow"}},
        ),
        (
            "newFlow",
            "nettingBasis",
            "Net",
            {"datasets": ["provenance/testFlow", "provenance/newFlow"]},
        ),
        (
            "testFlow",
            "sector",
            "Health",
            {"invariants": {"nettingBasis": "Net", "sector": "Health"}},
        ),
    ],
)
def test_invariant_scope_cannot_change_after_minting(dataset, prop, value, change):
    document = {
        **public_definition(DEFINITION),
        "family": "test-flow",
        "shape": {**public_definition(DEFINITION)["shape"], "slots": {prop: {"exact": value}}},
        "facets": {"provenance": "provenance/" + dataset},
    }
    original = rules_for()
    dataset_id, data = prepare_definition(document, rules=original)
    stored = json.loads(data)
    assert stored["shape"]["slots"] == {prop: {"exact": value}}
    edited = TAXONOMY.model_dump()
    edited["families"][0].update(change)
    with pytest.raises(ValueError, match="rewrites family test-flow"):
        rules_for(Taxonomy.model_validate(edited))
    assert prepare_definition(stored, rules=original, supplied_id=dataset_id) == (dataset_id, data)
    assert isinstance(TAXONOMY.families[0].invariants, MappingProxyType)


@pytest.mark.parametrize("with_family", [True, False])
def test_second_rename_points_to_first_name(with_family):
    doc = public_definition(DEFINITION)
    doc["shape"]["slots"] = {"s2": {"absent": True}}
    if with_family:
        doc["family"] = "test-flow"
    with pytest.raises(IdentityError, match="directly"):
        canonical(doc, aliases={"s2": "s1", "s1": "sector"})
    aliases = {"s2": "sector", "s1": "sector"}
    rules = rules_for(aliases=aliases)
    aliases["s2"] = "s1"
    encoded = canonicalize(doc, rules=rules)
    stored = json.loads(encoded)
    assert stored["shape"]["slots"] == {"sector": {"absent": True}}
    assert canonicalize(stored, rules=rules) == encoded
    assert prepare_definition(stored, rules=rules, supplied_id=mint_spec_id(encoded))[1] == encoded


def test_non_nfc_alias_cannot_silently_drop_absent():
    doc = {"identity_version": 2, "shape": {"measure": "test", "slots": {"x": {"absent": True}}}}
    with pytest.raises(IdentityError, match="NFC"):
        canonical(doc, aliases={"x": "secte\u0301"})
    encoded = canonical(doc, aliases={"x": "secté"})
    assert json.loads(encoded)["shape"]["slots"] == {"secté": {"absent": True}}


@pytest.mark.parametrize(
    ("role", "party"),
    [("creditor", "provider"), ("debtor", "recipient"), ("financingProvider", "provider")],
)
def test_open_party_axes_are_canonical_and_cannot_also_be_bound(role, party):
    doc = {"identity_version": 2, "shape": {"measure": "amount"}, "open_roles": [role]}
    assert canonical(doc) == canonical(dict(doc, open_roles=[party]))
    assert json.loads(canonical(doc))["party_totals"] == "left_out"
    with pytest.raises(IdentityError):
        canonical(dict(doc, roles={party: ["country/FRA"]}))
    with pytest.raises(IdentityError):
        canonical(dict(doc, roles={role: ["country/FRA"]}, open_roles=[party]))


@pytest.mark.parametrize("role", ["sector", "provider", "creditor", "place"])
def test_pinned_shape_refuses_all_open_roles(role):
    with pytest.raises(IdentityError):
        canonical(
            {"identity_version": 2, "shape": {"variable": "Count_Person"}, "open_roles": [role]}
        )


def test_open_property_rename_restores_and_checks_bound_names():
    doc = {"identity_version": 2, "shape": {"measure": "amount"}, "open_roles": ["sector"]}
    dataset_id, data = prepare_definition(doc, rules=rules_for())
    renamed = rules_for(aliases={"subSector": "sector"})
    later = dict(doc, open_roles=["subSector"])
    assert prepare_definition(later, rules=renamed, supplied_id=dataset_id) == (dataset_id, data)
    with pytest.raises(IdentityError):
        canonicalize(dict(later, roles={"sector": ["Health"]}), rules=renamed)
    with pytest.raises(IdentityError):
        canonicalize(dict(doc, roles={"subSector": ["Health"]}), rules=renamed)


def test_unpublished_family_keeps_properties_and_no_fixed_values():
    import gzip

    from scripts.identity_taxonomy import export_taxonomy

    fixture = CONTRACT.parents[1] / "tests/fixtures/code_index/index.json.gz"
    with gzip.open(fixture, "rt", encoding="utf-8") as file:
        payload = json.load(file)
    row = dict(
        payload["statvars"][0], dcid="Unpublished", measured_property="unpublished", datasets=[]
    )
    payload["statvars"].append(row)
    exported = export_taxonomy(payload, "fixture")
    (family,) = (
        f for f in Taxonomy.model_validate(exported).families if "|unpublished|" in f.five_tuple
    )
    assert not family.datasets
    assert family.properties == frozenset(row["constraint_properties"])
    assert family.invariants == {}
    assert export_taxonomy(payload, "fixture") == exported


def test_partial_index_does_not_infer_invariants_for_undeclared_provenance(monkeypatch):
    from types import SimpleNamespace

    from dfo_data_tools.indexes.code_index.model.types import StatVarRow
    from scripts import identity_taxonomy

    rows = tuple(
        StatVarRow(
            dcid=f"Flow_{dataset}",
            population_type="FinancialFlow",
            measured_property="amount",
            stat_type="measuredValue",
            measurement_qualifier=None,
            measurement_denominator=None,
            observation_properties=(),
            constraint_properties={"sector": "Health"},
            datasets=(dataset,),
        )
        for dataset in ("provenance/Undeclared", "known")
    )
    index = SimpleNamespace(
        composite=lambda ref: None,
        provenances_of=lambda name: (name,),
        statvars=rows,
        listed_statvars=(),
        codes=(),
        datasets={"known": SimpleNamespace(invariants={"sector": "Health"}, rank=0, opt_in=False)},
    )
    monkeypatch.setattr(identity_taxonomy, "parse_index", lambda payload: index)
    result = identity_taxonomy.export_taxonomy({"stamp": {"content_hash": "fixture"}}, "fixture")
    taxonomy = Taxonomy.model_validate(result)
    # An undeclared provenance forms its own family, which proves no fixed value.
    known, undeclared = sorted(
        taxonomy.families, key=lambda family: not family.id.startswith("known")
    )
    assert known.datasets == {"known"}
    assert known.invariants == {"sector": "Health"}
    assert undeclared.id.startswith("@")
    assert undeclared.datasets == {"provenance/Undeclared"}
    assert not undeclared.invariants
    assert not undeclared.dataset_invariants
    rules = rules_for(taxonomy, baseline=taxonomy)
    for family in (known, undeclared):
        (dataset,) = family.datasets
        doc = {
            "identity_version": 2,
            "family": family.id,
            "shape": {
                "population_type": "FinancialFlow",
                "measure": "amount",
                "stat_type": "measuredValue",
                "slots": {"sector": "Health"},
            },
            "facets": {"provenance": dataset},
        }
        stored = json.loads(canonicalize(doc, rules=rules))
        assert ("slots" in stored["shape"]) == (dataset != "known")


def test_bound_graph_role_remains_exact_and_open_names_are_stable():
    doc = {"identity_version": 2, "shape": {"measure": "amount"}}
    bound = dict(doc, roles={"creditor": ["country/FRA"]})
    assert json.loads(canonical(bound))["roles"] == bound["roles"]
    rules = rules_for(
        aliases={"provider": "aidProvider", "observationLocation": "observationAbout"}
    )
    data = canonicalize(dict(doc, open_roles=["creditor", "observationLocation"]), rules=rules)
    assert json.loads(data)["open_roles"] == ["place", "provider"]
    assert canonicalize(json.loads(data), rules=rules) == data


@pytest.mark.parametrize(
    "changes",
    [
        {"window": {"kind": "range"}},
        {"window": {"kind": "all", "from": 2015}},
        {"roles": {"origin": ["country/FRA"]}},
        {"shape": {"variable": "Count_Person"}, "open_roles": ["sector"]},
        {"unit": {"currency": "USD", "prices": "current"}, "facets": {"unit": "USD"}},
    ],
)
def test_closed_schema_and_canonicalizer_refuse_the_same_shapes(changes):
    doc = {"identity_version": 2, "shape": {"measure": "amount"}, **changes}
    schema = Draft202012Validator(json.loads((CONTRACT / "definition.schema.json").read_bytes()))
    assert not schema.is_valid(doc)
    with pytest.raises(IdentityError):
        canonical(doc)


def test_release_manifest_pins_the_index(tmp_path):
    import hashlib

    from dfo_data_tools.release.format import Manifest, PartRef
    from scripts.identity_taxonomy import export_release

    fixture = CONTRACT.parents[1] / "tests/fixtures/code_index/index.json.gz"
    data = fixture.read_bytes()
    part = PartRef(
        name="code_index_blocks",
        layer="dfo",
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
        rows=None,
        columns=(),
        source="fixture",
        produced_by_execution="test",
        suffix=".json.gz",
    )
    release = Manifest(
        import_execution_id="test",
        import_completed_at="today",
        ingested_imports=(),
        read_timestamp="today",
        dc_serving_revision="test",
        builder_code_hash="test",
        declarations_hash="test",
        parts=(part,),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(release.to_json())
    assert export_release(fixture, manifest)["release"] == release.release_id
    changed = tmp_path / "other.gz"
    changed.write_bytes(data + b"x")
    with pytest.raises(ValueError, match="does not match"):
        export_release(changed, manifest)


@pytest.mark.parametrize(
    "role",
    ["bad\x01name", "a\u200bb", "sector\n", "a\u202eb", "dcid:sector", "two words", "a" * 1025],
)
def test_open_property_checks_bare_dcid_before_and_after_aliases(role):
    doc = {"identity_version": 2, "shape": {"measure": "amount"}, "open_roles": [role]}
    schema = Draft202012Validator(json.loads((CONTRACT / "definition.schema.json").read_bytes()))
    assert not schema.is_valid(doc)
    assert not schema.is_valid(
        {"identity_version": 2, "shape": doc["shape"], "roles": {role: ["Health"]}}
    )
    with pytest.raises(IdentityError):
        canonical(doc)
    with pytest.raises(IdentityError):
        canonical(doc, aliases={role: "sector"})
    with pytest.raises(IdentityError):
        canonical(dict(doc, open_roles=["sector"]), aliases={"sector": role})


def test_malformed_property_refused_before_open_role_comparison():
    with pytest.raises(IdentityError):
        canonical(
            {
                "identity_version": 2,
                "shape": {"measure": "amount", "slots": {1: "Health"}},
                "open_roles": ["sector"],
            }
        )


def test_open_property_limits_before_deduplication():
    doc = {
        "identity_version": 2,
        "shape": {"measure": "amount"},
        "open_roles": ["a" * 1024] + [f"role{i}" for i in range(15)],
    }
    assert len(json.loads(canonical(doc))["open_roles"]) == 16
    for extra in ("provider", "role0"):
        with pytest.raises(IdentityError):
            canonical(dict(doc, open_roles=[*doc["open_roles"], extra]))


@pytest.mark.parametrize(
    "binding", ["Health", {"set": ["Health", "Education"]}, {"exact": "Health"}, {"absent": True}]
)
def test_open_property_refuses_constrained_slots_after_aliases(binding):
    for slot, role in (
        ("sector", "sector"),
        ("subSector", "sector"),
        ("sector", "subSector"),
        ("creditor", "creditor"),
        ("financingProvider", "provider"),
        ("observationAbout", "place"),
    ):
        doc = {
            "identity_version": 2,
            "shape": {"measure": "amount", "slots": {slot: binding}},
            "open_roles": [role],
        }
        with pytest.raises(IdentityError):
            canonical(doc, aliases={"subSector": "sector"})


def test_open_property_conflict_precedes_invariant_elision():
    doc = {
        "identity_version": 2,
        "family": "test-flow",
        "shape": {
            "measure": "amount",
            "population_type": "FinancialFlow",
            "stat_type": "measuredValue",
            "slots": {"nettingBasis": "Net"},
        },
        "facets": {"provenance": "provenance/testFlow"},
        "open_roles": ["nettingBasis"],
    }
    with pytest.raises(IdentityError):
        canonical(doc)


def _flow_families(*, crs_flows=("Disbursement",), ids_properties=()) -> Taxonomy:
    """Two families on one five-tuple: CRS variables carry a purpose code beneath
    `CRSPurposeCode110`, IDS variables carry only a flow type, and the IDS schema holds
    `ids_properties` besides."""
    five_tuple = "FinancialFlow|amount|measuredValue||"
    return Taxonomy(
        families=(
            Family(
                id="crs",
                five_tuple=five_tuple,
                properties=frozenset({"crsPurpose", "flowType"}),
                datasets=frozenset({"provenance/CRS"}),
                key_sets=(frozenset({"crsPurpose", "flowType"}),),
                variables=tuple(
                    {"crsPurpose": "CRSPurposeCode11110", "flowType": flow} for flow in crs_flows
                ),
                expansions={"CRSPurposeCode110": frozenset({"CRSPurposeCode11110"})},
            ),
            Family(
                id="ids",
                five_tuple=five_tuple,
                properties=frozenset({"flowType", *ids_properties}),
                datasets=frozenset({"provenance/IDS"}),
                key_sets=(frozenset({"flowType"}),),
                variables=({"flowType": "Disbursement"}, {"flowType": "Commitment"}),
            ),
        )
    )


def _legacy(*slots: tuple[str, dict], provenance: str | None = None) -> dict:
    legacy = dict(
        DEFINITION,
        identity_version="spec1",
        slots=[{"property": prop, "binding": binding} for prop, binding in slots],
    )
    if provenance is not None:
        legacy["facets"] = {"provenance": {"state": "value", "ref": provenance}}
    return legacy


_PURPOSE = ("crsPurpose", {"state": "value", "ref": "CRSPurposeCode110"})
_OPEN_PURPOSE = ("crsPurpose", {"state": "unbound"})


@pytest.mark.parametrize(
    ("legacy", "family"),
    [
        # A broader purpose code reads the CRS variables beneath it; the IDS variables
        # carry no purpose, so the bound purpose excludes them.
        (_legacy(_PURPOSE, ("flowType", {"state": "value", "ref": "Disbursement"})), "crs"),
        # An open purpose admits both kinds of variable, but no CRS variable is a commitment.
        (_legacy(_OPEN_PURPOSE, ("flowType", {"state": "value", "ref": "Commitment"})), "ids"),
        # Both families admit a disbursement, and the open purpose slot names the CRS, the
        # one whose schema holds it.
        (_legacy(_OPEN_PURPOSE, ("flowType", {"state": "value", "ref": "Disbursement"})), "crs"),
    ],
)
def test_import_elects_the_family_of_the_variables_a_definition_admits(legacy, family):
    from dfo_apis.datasets.identities.import_v1 import import_v1

    taxonomy = _flow_families()
    ref = Reference(key="k", definition=legacy, spec_id=identity.spec_id_from_value(legacy))
    assert import_v1(ref, taxonomy, rules_for(taxonomy, baseline=taxonomy))["family"] == family


@pytest.mark.parametrize(
    "legacy",
    [
        # The admitted variables fall in both families, and the open purpose and creditor
        # slots name one each.
        _legacy(
            _OPEN_PURPOSE,
            ("idsCreditorType", {"state": "unbound"}),
            ("flowType", {"state": "value", "ref": "Disbursement"}),
        ),
        # No variable carries a refugee flow.
        _legacy(_OPEN_PURPOSE, ("flowType", {"state": "value", "ref": "Refugee"})),
        # A provenance no family publishes, such as an unverified composite, places nothing
        # even where the admitted variables would.
        _legacy(_PURPOSE, ("flowType", {"state": "unbound"}), provenance="provenance/Composite"),
    ],
)
def test_import_holds_a_definition_whose_variables_span_families_or_none(legacy):
    from dfo_apis.datasets.identities.import_v1 import Held, import_v1

    taxonomy = _flow_families(ids_properties=("idsCreditorType",))
    ref = Reference(key="k", definition=legacy, spec_id=identity.spec_id_from_value(legacy))
    with pytest.raises(Held, match="placement_error"):
        import_v1(ref, taxonomy, rules_for(taxonomy, baseline=taxonomy))


def _opt_in_families() -> Taxonomy:
    """CRS and opt-in IATI families on one five-tuple: both publish commitments, and only
    IATI variables carry a transaction type."""
    five_tuple = "FinancialFlow|amount|measuredValue||"
    commitment = {"flowType": "Commitment"}
    return Taxonomy(
        families=(
            Family(
                id="crs",
                five_tuple=five_tuple,
                properties=frozenset({"flowType"}),
                datasets=frozenset({"provenance/CRS"}),
                key_sets=(frozenset({"flowType"}),),
                variables=(commitment,),
            ),
            Family(
                id="iati",
                five_tuple=five_tuple,
                properties=frozenset({"flowType", "iatiTransactionType"}),
                datasets=frozenset({"dataset/IATI"}),
                key_sets=(frozenset({"flowType"}), frozenset({"flowType", "iatiTransactionType"})),
                opt_in=True,
                variables=(commitment, {**commitment, "iatiTransactionType": "Outgoing"}),
            ),
        )
    )


_COMMITMENT = ("flowType", {"state": "value", "ref": "Commitment"})


@pytest.mark.parametrize(
    ("legacy", "family"),
    [
        # Both families hold the variable, and no slot names one; a query naming no dataset
        # reads the CRS.
        (_legacy(_COMMITMENT), "crs"),
        # An open transaction type names IATI, the one family whose schema holds it, as a
        # version 1 IATI source row states it.
        (_legacy(_COMMITMENT, ("iatiTransactionType", {"state": "unbound"})), "iati"),
        # Only IATI carries a transaction type, so no other family serves the query.
        (
            _legacy(_COMMITMENT, ("iatiTransactionType", {"state": "value", "ref": "Outgoing"})),
            "iati",
        ),
        # A definition naming the opt-in dataset reads it.
        (_legacy(_COMMITMENT, provenance="dataset/IATI"), "iati"),
    ],
)
def test_import_reads_an_opt_in_family_only_where_named_or_alone(legacy, family):
    from dfo_apis.datasets.identities.import_v1 import import_v1

    taxonomy = _opt_in_families()
    ref = Reference(key="k", definition=legacy, spec_id=identity.spec_id_from_value(legacy))
    assert import_v1(ref, taxonomy, rules_for(taxonomy, baseline=taxonomy))["family"] == family


def test_sources_an_engine_read_elect_among_admitted_families():
    from dfo_apis.stores.specs.v2 import project_v1, select_family

    taxonomy = _flow_families()
    legacy = _legacy(_OPEN_PURPOSE, ("flowType", {"state": "value", "ref": "Disbursement"}))
    doc = project_v1(legacy, rules_for(taxonomy, baseline=taxonomy))
    families = taxonomy.families_for(doc["shape"])
    assert select_family(doc, families, sources=frozenset({"provenance/IDS"})).id == "ids"
    assert select_family(doc, families, sources=frozenset({"provenance/CRS"})).id == "crs"
    # With no sources, the open purpose slot names the CRS.
    assert select_family(doc, families).id == "crs"


def test_variable_records_must_stay_within_their_family():
    family = Family(
        id="x",
        five_tuple="A|b|c||",
        properties=frozenset({"p"}),
        datasets=frozenset(),
        variables=({"q": "v"},),
    )
    with pytest.raises(ValueError, match="undeclared properties"):
        Taxonomy(families=(family,))
