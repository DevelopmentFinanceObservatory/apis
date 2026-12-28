"""Private offline snapshot tests for the identity pilot."""

import json
from collections import Counter
from dataclasses import replace

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.identities.id_map import reduce_outcomes
from dfo_apis.maintenance.identity_parts import REQUIRED_SOURCES
from scripts import identity_pilot
from scripts.identity_pilot import (
    Family,
    Reference,
    Snapshot,
    Taxonomy,
    Trials,
    canonical,
    pilot,
    rehearse,
    rehearse_public,
)


def reference(key: str, **fields) -> Reference:
    doc = {
        "identity_version": "spec1",
        "shape": {"kind": "statvar_schema", "measured_property": "amount"},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
        **fields,
    }
    return Reference(key=key, definition=doc, spec_id=identity.spec_id_from_value(doc))


def snapshot(*refs: Reference) -> Snapshot:
    family = Family(
        id="flow", five_tuple="|amount|||", properties=frozenset({"sector"}), datasets=frozenset()
    )
    inventory = dict.fromkeys(REQUIRED_SOURCES, 0)
    inventory["spec_registry"] = len(refs)
    for ref in refs:
        ref.source = "spec_registry"
    return Snapshot(
        inventory=inventory,
        release="test",
        aliases={"laterAmount": "amount"},
        taxonomy=Taxonomy(families=[family], release="test", content_hash="a" * 64),
        references=list(refs),
    )


def test_omission_is_absent_only_at_import():
    bare = reference("bare")
    unbound = reference("open", slots=[{"property": "sector", "binding": {"state": "unbound"}}])
    data = snapshot(bare, unbound)
    excluded = json.loads(rehearse(bare, data))
    assert excluded["slots"] == [{"property": "sector", "binding": {"state": "absent"}}]
    assert excluded["family"] == "flow"
    assert canonical(dict(excluded, slots=[]), data.taxonomy, data.aliases) == rehearse(
        unbound, data
    )
    assert pilot(data)["collisions"] == []


def test_an_older_snapshot_does_not_say_that_nothing_is_absent():
    data = snapshot(reference("one"))
    assert pilot(data)["absent"] is None
    assert pilot(data.model_copy(update={"absent": {}}))["absent"] == {}


def test_totals_change_only_open_party_roles():
    ref = reference("original", open_roles=["origin"], entities={"destination": ["country/KEN"]})
    cut = ref.model_copy(update={"key": "cut", "options": {"without_party_totals": True}})
    closed = reference("closed")
    data = snapshot(ref, cut, closed)
    assert json.loads(rehearse(ref, data))["party_totals"] == "kept"
    assert json.loads(rehearse(cut, data))["party_totals"] == "left_out"
    closed_bytes = rehearse(closed, data)
    assert (
        canonical(dict(json.loads(closed_bytes), party_totals="kept"), data.taxonomy, data.aliases)
        == closed_bytes
    )
    assert len({v["candidate"] for v in pilot(data)["references"].values()}) == 3


def test_a_table_named_in_many_places_is_rehearsed_once(monkeypatch):
    ref = reference("one")
    held = ref.model_copy(update={"options": {"without_party_totals": True}})
    copies = [each.model_copy(update={"key": f"{i}"}) for i, each in enumerate([ref, held] * 3)]
    data = snapshot(*copies)
    calls = []
    monkeypatch.setattr(
        identity_pilot,
        "rehearse_public",
        lambda ref, trials: calls.append(ref.key) or rehearse_public(ref, trials),
    )
    results = pilot(data)["references"]
    assert calls == ["0", "1"]
    assert [results[f"{i}"]["status"] for i in range(6)] == ["publishable", "held"] * 3


def test_more_references_build_no_more_rules(monkeypatch):
    """Building rules reads every family, which a snapshot of thousands of tables cannot repeat."""
    refs = [
        reference("all"),
        reference("one", entities={"destination": ["country/KEN"]}),
        reference("open", open_roles=["origin", "destination"]),
    ]
    built = Counter()
    check = Taxonomy.check_extension
    monkeypatch.setattr(
        Taxonomy, "check_extension", lambda self, frozen: built.update("n") or check(self, frozen)
    )

    def rules_for(*refs: Reference) -> int:
        data = snapshot(*refs)
        built.clear()
        assert pilot(data)["held"] == {}
        return built["n"]

    assert rules_for(*refs) == rules_for(refs[0])


@pytest.mark.parametrize("fields", [{}, {"open_roles": ["origin"]}])
def test_a_name_that_changes_the_id_stops_the_rehearsal(fields):
    ref = reference("one", **fields)
    trials = Trials.of(snapshot(ref))
    later = trials.later | {"amount" if not fields else "provider": "elsewhere"}
    with pytest.raises(ValueError):
        rehearse_public(ref, replace(trials, later=later))


@pytest.mark.parametrize(
    ("graph_walk", "hashes", "support"),
    [
        (True, [None, None], None),
        (True, ["a" * 64, "a" * 64], "rows_equal"),
        (False, [None, None], "bytes_equal"),
        (False, ["a" * 64, "b" * 64], None),
    ],
)
def test_merges_need_evidence_for_both_old_ids(graph_walk, hashes, support):
    old = reference("one")
    renamed = reference("two", shape={"kind": "statvar_schema", "measured_property": "laterAmount"})
    for ref, digest in zip([old, renamed], hashes, strict=True):
        ref.graph_walk = graph_walk
        ref.rows_sha256 = digest
        ref.rows_release = "test"
    report = pilot(snapshot(old, renamed))
    assert report["collisions"] == [sorted([old.spec_id, renamed.spec_id])]
    for result in report["references"].values():
        if support:
            assert result["status"] == "publishable"
            assert result["support"] == support
        else:
            assert result == {"status": "held", "reason": "merge_unverified"}


@pytest.mark.parametrize(
    "fields",
    [
        {"options_unknown": True},
        {"options": {"groupby": {"by": ["origin"]}}},
        {"source": "identity_quarantine"},
    ],
    ids=["unknown", "grouped", "quarantined"],
)
def test_an_id_with_no_imported_bare_reference_still_holds_the_id_it_merges_with(fields):
    renamed = reference("two", shape={"kind": "statvar_schema", "measured_property": "laterAmount"})
    data = snapshot(reference("one"), renamed)
    data.references[0] = data.references[0].model_copy(update=fields)
    data.inventory = data.inventory | dict(Counter(ref.source for ref in data.references))

    report = pilot(data)

    assert report["references"]["two"] == {"status": "held", "reason": "merge_unverified"}
    assert report["collisions"] == [sorted(ref.spec_id for ref in data.references)]
    assert reduce_outcomes(data.references, report["references"]).mapped == {}


def test_quarantine_keeps_every_reference_and_omits_candidate_ids():
    pinned = reference("pinned", shape={"kind": "stat_var", "id": "Count_Person"})
    unknown = reference("unknown", shape={"kind": "statvar_schema", "population_type": "Person"})
    grouped = reference("grouped")
    grouped.options = {"groupby": {"sector": 1}}
    report = pilot(snapshot(pinned, unknown, grouped, reference("good")))
    assert report["held_share"] == 0.75
    assert report["held"] == {"placement_error": 1, "no_family": 1, "pinned_variable": 1}
    assert [key for key, result in report["references"].items() if "candidate" in result] == [
        "good"
    ]


def test_rehearsal_requires_complete_inventory_and_fixed_release_evidence():
    doc = snapshot(reference("a")).model_dump()
    doc["inventory"] = {"spec_registry": 1}
    with pytest.raises(ValueError, match="Missing inventory"):
        Snapshot.model_validate(doc)
    doc["inventory"] = snapshot(reference("a")).inventory
    doc["references"][0]["source"] = "turn_specs"
    with pytest.raises(ValueError, match="Reference counts"):
        Snapshot.model_validate(doc)
    doc["references"][0].update(source="spec_registry", rows_sha256="b" * 64, rows_release="other")
    with pytest.raises(ValueError, match="rehearsal release"):
        Snapshot.model_validate(doc)
    doc["references"][0].update(rows_release="test")
    report = pilot(Snapshot.model_validate(doc))
    assert report["total"] == 1
    assert report["references"]["a"]["support"] == "single"


def test_release_comparison_needs_two_full_banks_and_verified_mappings():
    from scripts.identity_replay import compare

    original = reference("original")
    renamed = reference(
        "renamed", shape={"kind": "statvar_schema", "measured_property": "laterAmount"}
    )
    data = snapshot(original, renamed)

    def bank(release, ref):
        return {
            "scope": "full",
            "requests_sha256": "same",
            "files": {f"graph-release-head/manifests/{release}.json": release},
            "answers": {"question": {"answer": {"parts": [{"spec_id": ref.spec_id}]}}},
        }

    first, second = bank("A", original), bank("B", renamed)
    with pytest.raises(ValueError, match="different graph"):
        compare(first, first, data)
    with pytest.raises(ValueError, match="different graph"):
        compare(first, dict(first, files={"graph-release-head/manifests/A.json": "other"}), data)
    with pytest.raises(ValueError, match="held"):
        compare(first, second, data)
    original.rows_release = renamed.rows_release = "test"
    original.rows_sha256 = renamed.rows_sha256 = "a" * 64
    assert compare(first, second, data) == {"cases": 1, "references": 1, "changed_cases": 0}
    changed = reference("changed", entities={"origin": ["country/FRA"]})
    data = snapshot(original, renamed, changed)
    with pytest.raises(ValueError, match="changed in 1"):
        compare(first, bank("B", changed), data)


def test_code_selected_groups_stay_held_before_sum_checks():
    ref = reference("grouped")
    ref.options = {
        "groupby": {
            "op": "sum",
            "by": ["sector"],
            "levels": {"sector": 1},
            "codes": {"sector": ["A"]},
        }
    }
    assert pilot(snapshot(ref))["references"]["grouped"] == {
        "status": "held",
        "reason": "placement_error",
    }
    del ref.options["groupby"]["codes"]
    base = reference("bare")
    data = snapshot(base, ref)
    assert pilot(data)["references"]["grouped"]["status"] == "held"
    ref.rows_release = "test"
    ref.rows_sha256 = ref.derived_rows_sha256 = "b" * 64
    ref.derived_id = identity.mint_spec_id(rehearse(ref, data))
    assert pilot(data)["references"]["grouped"]["status"] == "publishable"
    assert pilot(snapshot(ref))["references"]["grouped"]["status"] == "held"
    other = reference(
        "renamed", shape={"kind": "statvar_schema", "measured_property": "laterAmount"}
    )
    assert pilot(snapshot(base, other, ref))["references"]["grouped"] == {
        "status": "held",
        "reason": "merge_unverified",
    }


def test_cut_with_no_explicit_axes_is_held():
    old = reference("bare", entities={"destination": ["country/KEN"]})
    cut = old.model_copy(update={"key": "cut", "options": {"without_party_totals": True}})
    report = pilot(snapshot(old, cut))["references"]
    assert report["bare"]["status"] == "publishable"
    assert report["cut"] == {"status": "held", "reason": "placement_error"}


def test_evidence_must_match_the_release_and_inventory():
    data = snapshot(reference("bare")).model_dump()
    with pytest.raises(ValueError, match="inventory"):
        Snapshot.model_validate({k: v for k, v in data.items() if k != "inventory"})
    data["taxonomy"]["release"] = "another"
    with pytest.raises(ValueError, match="stamped taxonomy"):
        Snapshot.model_validate(data)
    data["taxonomy"]["release"] = "test"
    data["references"][0]["rows_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="rehearsal release"):
        Snapshot.model_validate(data)


def test_totals_spelling_and_partial_axes():
    bare = reference("bare", open_roles=["origin", "destination"])
    cut = bare.model_copy(update={"key": "cut", "options": {"party_totals": False}})
    old = cut.model_copy(update={"key": "old", "options": {"without_party_totals": True}})
    partial = reference("partial", open_roles=["origin"])
    partial.options = {"party_totals": False}
    conflict = old.model_copy(
        update={"key": "conflict", "options": {"party_totals": True, "without_party_totals": True}}
    )
    results = pilot(snapshot(bare, cut, old, partial, conflict))["references"]
    assert (
        results["cut"]["candidate"] == results["old"]["candidate"] != results["bare"]["candidate"]
    )
    assert results["partial"]["status"] == results["conflict"]["status"] == "held"


@pytest.mark.parametrize("role", ["provider", "recipient", "place"])
def test_exact_role_with_reserved_name_stays_held(role):
    ref = reference("exact", entities={role: ["country/KEN"]})
    assert pilot(snapshot(ref))["references"]["exact"]["status"] == "held"


def test_member_provenance_selects_its_logical_dataset_without_broadening_scope():
    ref = reference("member", facets={"provenance": {"state": "value", "ref": "provenance/member"}})
    data = snapshot(ref)
    family = Family(
        id="A",
        five_tuple="|amount|||",
        properties={"sector"},
        datasets={"dataset/logical"},
        members={"provenance/member": "dataset/logical"},
    )
    other = Family(id="B", five_tuple="|amount|||", properties=set(), datasets={"other"})
    data.taxonomy = data.taxonomy.model_copy(update={"families": (family, other)})
    result = json.loads(rehearse(ref, data))
    assert result["family"] == "A"
    assert result["facets"]["provenance"]["ref"] == "provenance/member"


@pytest.mark.parametrize(
    ("role", "target"),
    [("provider", "aidProvider"), ("creditor", "origin"), ("aidProvider", "provider")],
)
def test_role_aliases_cannot_turn_exact_bindings_into_axes(role, target):
    data = snapshot(reference("exact", entities={role: ["country/KEN"]}))
    data.aliases = {role: target}
    assert pilot(data)["references"]["exact"]["status"] == "held"


def test_single_family_must_also_cover_the_provenance():
    ref = reference("foreign", facets={"provenance": {"state": "value", "ref": "other"}})
    assert pilot(snapshot(ref))["references"]["foreign"]["status"] == "held"


@pytest.mark.parametrize("later", ["sector", "amount"])
def test_snapshot_refuses_noncanonical_taxonomy(later):
    data = snapshot(reference("one")).model_dump()
    data["aliases"] = {later: "oldName"}
    with pytest.raises(ValueError, match="later node name"):
        Snapshot.model_validate(data)
