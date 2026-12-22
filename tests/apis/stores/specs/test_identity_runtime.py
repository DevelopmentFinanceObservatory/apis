"""Cross-service checks for the deployment switch and packaged identity rules."""

import gzip
import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pytest
from dfo_spec_kit.identity import IdentityError

from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.v2 import select_family

CONTRACT = Path(__file__).resolve().parents[4] / "contract" / "identity-v2"


def test_release_requires_separate_working_and_cutover_files(tmp_path):
    fixture = gzip.compress((CONTRACT / "taxonomy.fixture.json").read_bytes())
    (tmp_path / "cutover.json.gz").write_bytes(fixture)
    (tmp_path / "aliases.json").write_text('{"later":"amount"}')
    with pytest.raises(FileNotFoundError):
        runtime.load_rules(tmp_path)
    (tmp_path / "working.json.gz").write_bytes(fixture)
    rules = runtime.load_rules(tmp_path)
    assert rules.working == rules.baseline
    assert rules.aliases["later"] == "amount"
    # The import digest reads the decompressed cutover, so a gzip header's timestamp leaves it.
    (tmp_path / "cutover.json.gz").write_bytes(
        gzip.compress((CONTRACT / "taxonomy.fixture.json").read_bytes(), mtime=1)
    )
    assert runtime.load_rules(tmp_path).import_digest == rules.import_digest
    # The digest reads the parsed taxonomy, so the exporting commit leaves it.
    for commit in ("a" * 40, "b" * 40):
        exported = json.loads((CONTRACT / "taxonomy.fixture.json").read_bytes())
        (tmp_path / "cutover.json.gz").write_bytes(
            gzip.compress(json.dumps({**exported, "exporter_commit": commit}).encode())
        )
        assert runtime.load_rules(tmp_path).import_digest == rules.import_digest
    (tmp_path / "aliases.json").write_text('{"later":"value"}')
    assert runtime.load_rules(tmp_path).import_digest != rules.import_digest
    (tmp_path / "working.json.gz").write_bytes(gzip.compress(b'{"families":[]}'))
    with pytest.raises(ValueError, match="rewrites family"):
        runtime.load_rules(tmp_path)


def test_import_digest_is_the_same_in_every_process():
    """Two processes with different hash seeds load one import digest."""
    script = (
        "from dfo_apis.stores.specs import runtime; print(runtime.runtime_rules().import_digest)"
    )
    digests = {
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed},
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        for seed in ("1", "2")
    }
    assert len(digests) == 1
    assert len(digests.pop()) == 64


def test_a_cold_load_of_the_packaged_rules_stays_within_its_cpu_allowance():
    """The session loads the rules before any test, so only a fresh process shows what a new
    instance spends on them. CPU time leaves out the wait for a busy runner."""
    script = (
        "import time\n"
        "from dfo_apis.stores.specs import runtime\n"
        "started = time.process_time()\n"
        "runtime.runtime_rules()\n"
        "print(time.process_time() - started)\n"
    )
    seconds = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    ).stdout
    assert float(seconds) < 10


def test_packaged_taxonomy_names_its_release_and_covers_served_five_tuples():
    runtime.runtime_rules.cache_clear()
    rules = runtime.runtime_rules()
    assert rules.baseline.release and rules.baseline.release == rules.working.release
    assert rules.baseline.catalogue_build
    shape = {
        "kind": "statvar_schema",
        "population_type": "undata/sdg/SERIES-SP_DYN_ADKL",
        "measured_property": "value",
        "stat_type": "measuredValue",
    }
    assert rules.working.families_for(shape)
    # Every UN family lists the provenances publishing it, so a definition pinned to one
    # selects it.
    un = [f for f in rules.baseline.families if f.five_tuple.startswith("undata/")]
    assert un and all(f.datasets for f in un)
    pinned = {"shape": shape, "facets": {"provenance": {"state": "value", "ref": "undata/p/SDG"}}}
    selected = select_family(pinned, rules.baseline.families_for(shape))
    assert selected.id == "@undata/sdg/SERIES-SP_DYN_ADKL|value|measuredValue||"
    # Base and UN variables form one family per five-tuple, whatever their provenances.
    people = {**shape, "population_type": "Person", "measured_property": "count"}
    (family,) = rules.working.families_for(people)
    assert family.id == "@Person|count|measuredValue||"
    undeclared = Counter(f.five_tuple for f in rules.working.families if f.id.startswith("@"))
    assert undeclared and max(undeclared.values()) == 1


def test_wheel_ships_the_packaged_taxonomy(tmp_path):
    uv = shutil.which("uv")
    assert uv is not None, "building the wheel needs uv on PATH"
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(tmp_path), str(CONTRACT.parents[1])],
        check=True,
        capture_output=True,
    )
    (wheel,) = tmp_path.glob("*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    for name in (*runtime.TAXONOMY_FILES, "aliases.json"):
        assert f"dfo_apis/stores/specs/taxonomy/{name}" in names


def test_registry_refuses_version_disagreement():
    with pytest.raises(IdentityError, match="disagree"):
        runtime.registry_projection({"identity_version": 2}, "spec1")


def test_enabled_service_round_trip():
    # The switch controls Search's wire schema at process startup.
    subprocess.run(
        [sys.executable, "-m", __name__], check=True, env={**os.environ, "DFO_V2_IDENTITY": "true"}
    )


def _check_services():
    from unittest.mock import patch

    from dfo_apis.datasets.identities.adapter import build_identity_document
    from dfo_apis.datasets.identities.shape import StatVarShape
    from dfo_apis.search.families.identity_edit import validate_edited_identity
    from dfo_apis.search.models.spec.spec_id import (
        build_spec_identity,
        compute_spec_id,
        identity_spec_id,
    )
    from dfo_apis.search.models.terms.identity import BaseIdentity
    from dfo_apis.stores.specs.identity import recompute_identity

    taxonomy = runtime.Taxonomy.model_validate_json(
        (CONTRACT / "taxonomy.fixture.json").read_bytes()
    )
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={"later": "amount"})
    shape = {
        "kind": "statvar_schema",
        "measured_property": "later",
        "stat_type": "measuredValue",
        "population_type": "FinancialFlow",
    }
    with (
        patch.object(runtime, "runtime_rules", return_value=rules),
        patch(
            "dfo_apis.search.models.spec.spec_id.get_index",
            side_effect=AssertionError("graph read"),
        ),
    ):
        import rfc8785
        from dfo_spec_kit.identity import mint_spec_id
        from fastapi import FastAPI
        from jsonschema import Draft202012Validator

        from dfo_apis.search.models.doors.schema import schema_payload
        from dfo_apis.search.models.spec.scope import CompiledScope, Component
        from dfo_apis.search.models.terms.definition import SpecDefinition

        app = FastAPI()

        @app.post("/definition")
        def echo(body: SpecDefinition) -> SpecDefinition:
            return body

        components = app.openapi()["components"]
        definitions = [
            Draft202012Validator({"components": components, "$ref": f"#/components/schemas/{name}"})
            for name in components["schemas"]
            if name.split("-")[0] == "SpecDefinition"
        ]
        assert definitions
        payload = schema_payload()
        for vector in json.loads((CONTRACT / "vectors.json").read_bytes()):
            public = json.loads(vector["canonical"])
            restored = recompute_identity(public)
            assert restored.spec_id == vector["id"]
            assert recompute_identity(restored.identity) == restored
            if "shape" not in public:
                continue
            projection = runtime.registry_projection(public, "2")
            model = BaseIdentity.model_validate(projection)

            response = SpecDefinition(spec_id=identity_spec_id(model), identity=model)
            wire = response.model_dump_json(exclude_none=True)
            served = json.loads(wire)
            assert mint_spec_id(rfc8785.dumps(served["identity"])) == served["spec_id"]
            assert SpecDefinition.model_validate_json(wire) == response

            scope = CompiledScope(
                spec_id=response.spec_id,
                identity=model,
                components=[Component(role="whole", identity=model)],
            )
            compiled = scope.model_dump(mode="json", exclude_none=True)
            assert compiled["identity"] == compiled["components"][0]["identity"] == public
            assert CompiledScope.model_validate(compiled) == scope
            for validator in definitions:
                validator.validate(served)
            for side in ("request", "response"):
                defs = payload[side]["$defs"]
                Draft202012Validator({"$defs": defs, "$ref": "#/$defs/BaseIdentity"}).validate(
                    public
                )
            assert (
                "$ref" in payload["response"]["$defs"]["SpecDefinition"]["properties"]["identity"]
            )
            validate_edited_identity(model)
            assert identity_spec_id(model) == vector["id"]
            assert recompute_identity(projection).identity_bytes == vector["canonical"].encode()
        spec_id, document = build_spec_identity(shape, [], open_roles=["origin"])
        assert spec_id == compute_spec_id(shape, [], open_roles=["origin"])
        assert spec_id == identity_spec_id(document)
        stored = recompute_identity(document.model_dump(exclude_none=True))
        assert stored.spec_id == spec_id
        from dfo_apis.search.models.doors.request import ResubmitIdentityPayload
        from dfo_apis.search.models.terms.identity import legacy_read_identity
        from search.engine.region.resubmit import _member_query_payload

        read = _member_query_payload(ResubmitIdentityPayload(identity=document, entity_groups=None))
        assert read.identity == legacy_read_identity(document)
        assert read.identity.identity_version == "spec1"
        assert read.minted_as == document
        assert stored.identity["family"] == "test-flow"
        assert stored.identity["party_totals"] == "left_out"
        assert stored.identity["slots"] == [
            {"property": prop, "binding": {"state": "absent"}}
            for prop in ("nettingBasis", "sector")
        ]
        legacy_query = {
            "identity_version": 2,
            "shape": shape,
            "entities": {},
            "requested_window": {"kind": "all"},
            "slots": [],
        }
        excluded = runtime.import_search_query(legacy_query)
        unbound = runtime.import_search_query(
            {**legacy_query, "slots": [{"property": "sector", "binding": {"state": "unbound"}}]}
        )
        assert recompute_identity(excluded).spec_id != recompute_identity(unbound).spec_id
        assert runtime.search_projection(legacy_query)["slots"] == []
        from dfo_apis.search.models.terms.identity import legacy_read_identity
        from search.engine.sources.mint import _identity as source_identity

        assert (
            identity_spec_id(source_identity(None, legacy_query))
            == recompute_identity(excluded).spec_id
        )
        for projected, expected in [(excluded, []), (unbound, ["sector"])]:
            model = BaseIdentity.model_validate(projected)
            dense = legacy_read_identity(model)
            assert dense.identity_version == "spec1"
            assert [slot.property for slot in dense.slots] == expected
            assert runtime.legacy_member_document(projected)["slots"] == dense.model_dump()["slots"]
            assert runtime.import_search_query(dense.model_dump(exclude_none=True)) == projected
        assert json.loads(stored.identity_bytes)["shape"]["measure"] == "amount"
        assert recompute_identity(stored.identity) == stored
        from dfo_apis.datasets.identities.adapter import (
            SpecNotExportable,
            resolve_definition_members,
        )
        from dfo_apis.search.models.spec.scope import ShapeBinding
        from dfo_apis.search.scope.edits import _edit_shape

        with pytest.raises(SpecNotExportable, match="v2 data path"):
            resolve_definition_members(
                stored.identity,
                spec_id=spec_id,
                graph=None,
                enumerator=None,
                code_index=None,
                bounds=None,
            )
        with pytest.raises(IdentityError, match="Exact graph role"):
            recompute_identity(
                {
                    "identity_version": 2,
                    "shape": shape,
                    "requested_window": {"kind": "all"},
                    "slots": [],
                    "entities": {"provider": ["country/FRA"]},
                }
            )
        binding = ShapeBinding(measured_property="other", netting_basis=None, provenance=None)
        edited = _edit_shape(document, binding, [])
        assert edited.family is None
        assert edited.slots == []
        _check_measure_reads(legacy_query, rules)
        legacy = BaseIdentity.model_validate(
            {
                "identity_version": "spec1",
                "shape": shape,
                "requested_window": {"kind": "all"},
                "slots": [],
                "entities": {},
            }
        )
        assert _edit_shape(legacy, binding, []).identity_version == "spec1"
        families = [
            {
                "id": key,
                "five_tuple": "FinancialFlow|amount|measuredValue||",
                "properties": [key],
                "key_sets": [[key]],
                "datasets": [],
            }
            for key in ("sector", "type")
        ]
        split = runtime.Taxonomy.model_validate({"families": families})
        with patch.object(
            runtime,
            "runtime_rules",
            return_value=runtime.IdentityRules(
                baseline=split, working=split, aliases={"later": "amount"}
            ),
        ):
            result = runtime.search_projection(
                {
                    "identity_version": 2,
                    "shape": shape,
                    "requested_window": {"kind": "all"},
                    "entities": {},
                    "slots": [{"property": "sector", "binding": {"state": "unbound"}}],
                }
            )
            assert result["family"] == "sector"
            assert result["slots"] == []
            from dfo_apis.search.families.series.facts import FiveTuple
            from dfo_apis.search.models.terms.grammar import GraphRef
            from dfo_apis.search.retrieval.graph_reads import related

            member = related.RelatedMember(
                dcids=("other",),
                stat_var=GraphRef(ref="other", label="Other measure"),
                five_tuple=FiveTuple("FinancialFlow", "amount", "measuredValue", None, None),
                constraints={"type": "Grant"},
            )
            group = related.Related(
                group=GraphRef(ref="group", label="Measures"), members=(member,)
            )
            (measure,) = related.related_measures(group, BaseIdentity.model_validate(result))
            assert measure.definition.identity.family == "type"
        _check_composite_queries()
        pin = build_identity_document(
            StatVarShape(
                stat_var="dcid:MalariaGrantDisbursements",
                declared_roles=(),
                slots=(),
                measured_property="amount",
                population_type="FinancialFlow",
                stat_type=None,
                measurement_denominator=None,
            ),
            scope=None,
        )
        assert pin["identity_version"] == 2
        pinned = recompute_identity(pin)
        assert recompute_identity(pinned.identity) == pinned
        assert json.loads(pinned.identity_bytes)["shape"] == {
            "variable": "MalariaGrantDisbursements"
        }


def _check_measure_reads(query, rules):
    from unittest.mock import patch

    from dfo_apis.search.families.values.measure_election import mint_sibling_identity
    from dfo_apis.search.families.values.measure_families import MeasurePartition
    from dfo_apis.search.models.spec.scope import ShapeBinding
    from dfo_apis.search.models.spec.spec_id import identity_spec_id
    from dfo_apis.search.models.terms.identity import BaseIdentity, legacy_read_identity
    from dfo_apis.search.scope.edits import _edit_shape
    from dfo_data_tools.indexes.code_index.model.types import MeasureAxis

    fresh = BaseIdentity.model_validate(runtime.import_search_query(query))
    axis = MeasureAxis(axis="nettingBasis", kind="constraint", role="basis", prefer=("Net",))
    with patch(
        "dfo_apis.search.families.values.measure_election.label_for_partition", return_value="Net"
    ):
        sibling = mint_sibling_identity(
            fresh,
            MeasurePartition(values=(("nettingBasis", None),), members=("sample",)),
            [axis],
            [],
        )
    assert sibling.spec_id == identity_spec_id(fresh)
    net = {"property": "nettingBasis", "binding": {"state": "value", "ref": "Net"}}
    pinned = dict(query, facets={"provenance": {"state": "value", "ref": "provenance/testFlow"}})
    fixed = BaseIdentity.model_validate(runtime.import_search_query(dict(pinned, slots=[net])))
    assert [s.property for s in fixed.slots] == ["sector"]
    assert legacy_read_identity(fixed).model_dump()["slots"] == [net]
    binding = ShapeBinding(measured_property="amount", netting_basis=None, provenance=None)
    from types import SimpleNamespace

    from dfo_apis.search.scope.axes import basis

    with patch.object(basis, "table_document", return_value=None) as preview:
        option = basis._availability(
            fixed, binding, [binding], dataset="testFlow", facts=SimpleNamespace(index=None)
        )
        assert option.status == "unavailable"
        assert preview.call_args.args[0].identity_version == "spec1"
    family = rules.baseline.families[0]
    later = family.model_copy(
        update={"id": "later-family", "datasets": family.datasets | {"provenance/newFlow"}}
    )
    other = family.model_copy(
        update={
            "id": "other-family",
            "five_tuple": "FinancialFlow|other|measuredValue||",
            "properties": frozenset(),
            "invariants": {},
        }
    )
    obligation = family.model_copy(
        update={
            "id": "obligation",
            "five_tuple": "FinancialObligation|amount|measuredValue||",
            "invariants": {},
        }
    )
    working = runtime.Taxonomy(families=(*rules.baseline.families, later, other, obligation))
    with patch.object(
        runtime,
        "runtime_rules",
        return_value=runtime.IdentityRules(
            baseline=rules.baseline, working=working, aliases=rules.aliases
        ),
    ):
        assert runtime.import_search_query(query) == fresh.model_dump(exclude_none=True)
        assert runtime.search_projection(query)["family"] == family.id
        assert runtime.import_search_query(pinned)["family"] == family.id
        new_pin = dict(
            query, facets={"provenance": {"state": "value", "ref": "provenance/newFlow"}}
        )
        assert runtime.import_search_query(new_pin)["family"] == later.id
        assert runtime.search_projection(new_pin)["family"] == later.id
        # A fresh read whose engine chose a source no cutover family publishes states the
        # working family that publishes it, and one a cutover family publishes keeps that.
        assert runtime.import_search_query(query, sources=["provenance/newFlow"])["family"] == (
            later.id
        )
        assert runtime.import_search_query(query, sources=["provenance/testFlow"]) == (
            fresh.model_dump(exclude_none=True)
        )
        # A read mixing a known source with a new one has no cutover family for the new one.
        assert runtime.import_search_query(
            query, sources=["provenance/testFlow", "provenance/newFlow"]
        )["family"] == (later.id)
        # No family publishes both an old and an unknown source, so the read is refused.
        with pytest.raises(IdentityError, match="serves every source"):
            runtime.import_search_query(
                query, sources=["provenance/testFlow", "provenance/unknownFlow"]
            )
        removed = _edit_shape(fixed, binding, [])
        expected = dict(pinned, shape=dict(query["shape"], population_type="FinancialObligation"))
        assert removed.model_dump(exclude_none=True) == runtime.import_search_query(expected)
        assert [s.binding.state for s in removed.slots] == ["absent", "absent"]
        changed = _edit_shape(fresh, binding.model_copy(update={"measured_property": "other"}), [])
        assert changed.family == "other-family"
        assert changed.slots == []


def _check_composite_queries():
    import gzip
    from types import SimpleNamespace
    from unittest.mock import patch

    from dfo_apis.search.scope import composite
    from dfo_data_tools.indexes.code_index.exchange.loader import parse_index
    from scripts.identity_taxonomy import export_taxonomy

    fixture = CONTRACT.parents[1] / "tests/fixtures/code_index/index.json.gz"
    payload = json.loads(gzip.decompress(fixture.read_bytes()))
    index = parse_index(payload)
    taxonomy = runtime.Taxonomy.model_validate(export_taxonomy(payload, "fixture"))
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    with patch.object(runtime, "runtime_rules", return_value=rules):
        for recipe in (
            "ONEBilateralAndImputedMultilateral",
            "ONEDAC2aBilateralAndImputedMultilateral",
            "ONEOECDHeadlineODA",
        ):
            query = {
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
            parent = runtime.import_search_query(query)
            before = runtime.engine_bytes(parent)
            with patch.object(composite, "_served", return_value=[]) as served:
                composite.served_components(parent, facts=SimpleNamespace(index=index))
                components = served.call_args.args[1]
                assert len(components) == 2
                assert all(item.identity["identity_version"] == "spec1" for item in components)
                assert all("family" not in item.identity for item in components)
            assert runtime.engine_bytes(parent) == before


_COMMITMENTS = "FinancialObligation|amount|measuredValue|Nominal|"
_GDP = "EconomicActivity|amount|measuredValue|Nominal|"
_CRS = "provenance/OECDCreditorReportingSystem"
_DAC1 = "provenance/OECDDAC1"


def _mint_taxonomy():
    """A taxonomy as the builder writes one: the CRS and DAC1 families of a declared
    shape, both publishing total commitments beside their own breakdowns, and the one
    family of a base shape whose provenances carry different breakdowns."""
    from dfo_apis.stores.specs.v2 import Family

    total = {"financialObligationType": "Commitment"}

    def declared(dataset: str, breakdown: str) -> Family:
        properties = frozenset({"financialObligationType", breakdown})
        return Family(
            id=f"{dataset}@{_COMMITMENTS}",
            five_tuple=_COMMITMENTS,
            properties=properties,
            datasets=frozenset({dataset}),
            key_sets=(frozenset({"financialObligationType"}), properties),
            variables=(total, {**total, breakdown: "X"}),
        )

    base = Family(
        id=f"@{_GDP}",
        five_tuple=_GDP,
        properties=frozenset({"activitySource", "economicSector", "naics", "schoolGradeLevel"}),
        datasets=frozenset({"dc/base/BEA", "dc/base/Kenya_Census", "dc/base/WDI"}),
        key_sets=(
            frozenset({"activitySource"}),
            frozenset({"activitySource", "naics"}),
            frozenset({"activitySource", "economicSector", "schoolGradeLevel"}),
        ),
    )
    families = (declared(_CRS, "crsPurpose"), declared(_DAC1, "dac1AidType"), base)
    return runtime.Taxonomy(families=families)


def _shape(population_type: str) -> dict:
    return {
        "kind": "statvar_schema",
        "population_type": population_type,
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
    }


def _slots(bound: tuple[str, str], *unbound: str) -> list:
    from dfo_apis.search.models.terms.grammar import (
        BindingUnbound,
        BindingValue,
        GraphRef,
        Slot,
        SlotKey,
        SlotValue,
    )

    def key(prop: str) -> SlotKey:
        return SlotKey(axis="what", property=GraphRef(ref=prop, label=prop), label=prop)

    prop, ref = bound
    value = SlotValue(ref=GraphRef(ref=ref, label=ref), value_kind="enum_value")
    return [
        Slot(key=key(prop), binding=BindingValue(value=value)),
        *(Slot(key=key(other), binding=BindingUnbound()) for other in unbound),
    ]


def _check_fresh_mint_keeps_open_slots_of_the_elected_family():
    """A fresh query whose variables span several families of a declared shape states the
    family of the dataset the engine read; on a base shape it states the shape's one family
    with no sources. Either way it keeps the slots it left open unbound and writes no slot
    it left open as absent."""
    from unittest.mock import patch

    from dfo_apis.search.models.spec.spec_id import build_spec_identity

    rules = runtime.IdentityRules(baseline=_mint_taxonomy(), working=_mint_taxonomy(), aliases={})
    commitments = _shape("FinancialObligation")
    commitment_slots = _slots(
        ("financialObligationType", "Commitment"), "crsPurpose", "dac1AidType", "dac2aAidType"
    )
    gdp = _shape("EconomicActivity")
    gdp_slots = _slots(
        ("activitySource", "GrossDomesticProduction"), "economicSector", "naics", "schoolGradeLevel"
    )
    with patch.object(runtime, "runtime_rules", return_value=rules):
        with pytest.raises(IdentityError, match="Ambiguous family"):
            build_spec_identity(commitments, commitment_slots, open_roles=())
        for shape, slots, sources, family, read_back in (
            (
                commitments,
                commitment_slots,
                [_DAC1],
                f"{_DAC1}@{_COMMITMENTS}",
                {"financialObligationType": "value", "dac1AidType": "unbound"},
            ),
            (
                gdp,
                gdp_slots,
                [],
                f"@{_GDP}",
                {
                    "activitySource": "value",
                    "economicSector": "unbound",
                    "naics": "unbound",
                    "schoolGradeLevel": "unbound",
                },
            ),
        ):
            _, minted = build_spec_identity(shape, slots, open_roles=(), sources=sources)
            document = minted.model_dump(exclude_none=True)
            assert document["family"] == family
            assert [slot["property"] for slot in document["slots"]] == [slots[0].key.property.ref]
            read = runtime.legacy_member_document(document)["slots"]
            assert {slot["property"]: slot["binding"]["state"] for slot in read} == read_back
            _check_derived_mints_read_the_base_family(shape, slots[:1], sources, family)


def _check_derived_mints_read_the_base_family(shape, slots, sources, family):
    """An edit, a related measure and a sibling measure of a definition state `family`,
    the family the base states: on a declared shape they read the datasets of that family
    where the variable they read sits in several families, and on a base shape they take
    the shape's one family."""
    from unittest.mock import patch

    from dfo_apis.search.families.series.facts import FiveTuple
    from dfo_apis.search.families.values.measure_election import mint_sibling_identity
    from dfo_apis.search.families.values.measure_families import MeasurePartition
    from dfo_apis.search.models.spec.scope import ShapeBinding
    from dfo_apis.search.models.spec.spec_id import build_spec_identity
    from dfo_apis.search.models.terms.grammar import GraphRef
    from dfo_apis.search.retrieval.graph_reads.related import (
        Related,
        RelatedMember,
        related_measures,
    )
    from dfo_apis.search.scope.edits import _edit_shape
    from dfo_data_tools.indexes.code_index.model.types import MeasureAxis

    _, base = build_spec_identity(shape, slots, open_roles=(), sources=sources)
    assert base.family == family
    binding = ShapeBinding(measured_property="amount", netting_basis=None, provenance=None)
    assert _edit_shape(base, binding, []).family == family
    (slot,) = slots
    prop, ref = slot.key.property.ref, slot.binding.value.ref.ref
    member = RelatedMember(
        dcids=("Member",),
        stat_var=GraphRef(ref="Member", label="Member"),
        five_tuple=FiveTuple(shape["population_type"], "amount", "measuredValue", "Nominal", None),
        constraints={prop: ref},
    )
    related = Related(group=GraphRef(ref="group", label="group"), members=(member,))
    (measure,) = related_measures(related, base)
    assert measure.definition.identity.family == family
    axis = MeasureAxis(axis=prop, kind="constraint", role="basis", prefer=())
    with patch(
        "dfo_apis.search.families.values.measure_election.label_for_partition", return_value=ref
    ):
        sibling = mint_sibling_identity(
            base, MeasurePartition(values=((prop, ref),), members=("sample",)), [axis], []
        )
    assert sibling.identity.family == family


def _check_related_base_measure_takes_its_one_family():
    """A related measure on a base five-tuple takes the five-tuple's one family, though the
    datasets the elected measure read publish none of its variables. Two base provenances
    publish the member's variable and carry different properties beside it."""
    from unittest.mock import patch

    from dfo_apis.search.families.series.facts import FiveTuple
    from dfo_apis.search.models.terms.grammar import GraphRef
    from dfo_apis.search.models.terms.identity import BaseIdentity
    from dfo_apis.search.retrieval.graph_reads.related import (
        Related,
        RelatedMember,
        related_measures,
    )
    from dfo_data_tools.indexes.code_index.model.types import StatVarRow
    from scripts.identity_taxonomy import export_taxonomy

    def row(dcid, measured, stat, constraints, datasets):
        return StatVarRow(
            dcid=dcid,
            population_type="Person",
            measured_property=measured,
            stat_type=stat,
            measurement_qualifier=None,
            measurement_denominator=None,
            observation_properties=(),
            constraint_properties=constraints,
            datasets=datasets,
        )

    rows = [
        row(
            "Count_Person_Female",
            "count",
            "measuredValue",
            {"gender": "Female"},
            ("dc/base/A", "dc/base/B"),
        ),
        row(
            "Count_Person_Female_Urban",
            "count",
            "measuredValue",
            {"gender": "Female", "placeOfResidenceClassification": "Urban"},
            ("dc/base/A",),
        ),
        row(
            "Count_Person_Upto5Years",
            "count",
            "measuredValue",
            {"age": "Upto5Years"},
            ("dc/base/B",),
        ),
        row("Median_Age_Person", "age", "medianValue", {}, ("dc/base/C",)),
    ]
    fixture = CONTRACT.parents[1] / "tests/fixtures/code_index/index.json.gz"
    payload = json.loads(gzip.decompress(fixture.read_bytes()))
    taxonomy = runtime.Taxonomy.model_validate(export_taxonomy(payload, "fixture", served=rows))
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    with patch.object(runtime, "runtime_rules", return_value=rules):
        elected = BaseIdentity.model_validate(
            runtime.import_search_query(
                {
                    "identity_version": 2,
                    "shape": {
                        "kind": "statvar_schema",
                        "population_type": "Person",
                        "measured_property": "age",
                        "stat_type": "medianValue",
                    },
                    "slots": [],
                    "entities": {},
                    "requested_window": {"kind": "all"},
                }
            )
        )
        member = RelatedMember(
            dcids=("Count_Person_Female",),
            stat_var=GraphRef(ref="Count_Person_Female", label="Women"),
            five_tuple=FiveTuple("Person", "count", "measuredValue", None, None),
            constraints={"gender": "Female"},
        )
        related = Related(group=GraphRef(ref="group", label="People"), members=(member,))
        (measure,) = related_measures(related, elected)
    assert measure.definition.identity.family == "@Person|count|measuredValue||"


if __name__ == "__main__":
    _check_services()
    _check_fresh_mint_keeps_open_slots_of_the_elected_family()
    _check_related_base_measure_takes_its_one_family()
