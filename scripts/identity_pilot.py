"""Rehearse spec1 imports offline. This script never opens a registry.

Run `python -m scripts.identity_pilot SNAPSHOT.json` in a private workspace.
The snapshot names one release, the frozen taxonomy (E1 families format),
aliases (later node to first node), and a list of references. Each reference
has a unique opaque key, its spec_id and definition. Supply rendering options
under options. For a merge, supply graph_walk=false only for a verified index
placement, or supply rows_sha256 from rows built on that same release.
Unmapped groupby renderings stay held. The report goes to stdout.

The candidate grammar adapts experiments/identity-v2/idv2.py at cb46eafd.
It is private to the pilot until step 3 freezes the byte grammar.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Self

from dfo_spec_kit import identity
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    key: str = Field(min_length=1)
    spec_id: str
    definition: dict | None
    options: dict = Field(default_factory=dict)
    graph_walk: bool = True
    rows_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class Family(BaseModel):
    id: str
    five_tuple: str
    properties: frozenset[str]
    datasets: frozenset[str]
    invariants: dict[str, str] = Field(default_factory=dict)
    key_sets: list[frozenset[str]] = Field(default_factory=list)


class Taxonomy(BaseModel):
    families: list[Family]

    def matching(self, shape: dict) -> list[Family]:
        return [f for f in self.families if f.five_tuple == five_key(shape)]


class Snapshot(BaseModel):
    release: str = Field(min_length=1)
    taxonomy: Taxonomy
    aliases: dict[str, str]
    references: list[Reference] = Field(min_length=1)

    @model_validator(mode="after")
    def check_keys(self) -> Self:
        if len({r.key for r in self.references}) != len(self.references):
            raise ValueError("Reference keys must be unique")
        if self.aliases.keys() & set(self.aliases.values()):
            raise ValueError("Every alias must point directly to the first node")
        if len({f.id for f in self.taxonomy.families}) != len(self.taxonomy.families):
            raise ValueError("Family ids must be unique")
        return self


class Held(Exception):
    """A reference cannot be safely placed."""


FIVE = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)


def five_key(shape: dict) -> str:
    fields = []
    for key in FIVE:
        value = shape.get(key, "")
        if isinstance(value, dict):
            value = value.get("ref", "<unresolved>")
        fields.append(value or "")
    return "|".join(fields)


def project(doc: dict, aliases: dict[str, str]) -> dict:
    """Normalise node aliases before family placement, then re-sort sets."""
    projection = identity.build_projection(doc)
    shape = projection["shape"]
    for key in FIVE:
        value = shape.get(key)
        if isinstance(value, str):
            shape[key] = aliases.get(value, value)
    for slot in projection["slots"]:
        slot["property"] = aliases.get(slot["property"], slot["property"])
    bindings = [s["binding"] for s in projection["slots"]]
    bindings.extend(projection.get("facets", {}).values())
    if isinstance(shape.get("measurement_denominator"), dict):
        bindings.append(shape["measurement_denominator"])
    for binding in bindings:
        if "ref" in binding:
            binding["ref"] = aliases.get(binding["ref"], binding["ref"])
        if "refs" in binding:
            binding["refs"] = [aliases.get(ref, ref) for ref in binding["refs"]]
    for role, refs in projection["entities"].items():
        projection["entities"][role] = [aliases.get(ref, ref) for ref in refs]
    return identity.build_projection(projection)


def provenance(doc: dict) -> set[str]:
    binding = doc.get("facets", {}).get("provenance", {})
    return {binding["ref"]} if "ref" in binding else set(binding.get("refs", []))


def place(doc: dict, families: list[Family]) -> Family:
    if len(families) == 1:
        return families[0]
    pinned = [f for f in families if provenance(doc) & f.datasets]
    if len(pinned) == 1:
        return pinned[0]
    declared = set().union(*(f.properties for f in families))
    keys = {
        s["property"]
        for s in doc["slots"]
        if s["binding"]["state"] != "unbound" or s["property"] in declared
    }
    covered = [f for f in families if any(key_set <= keys for key_set in f.key_sets)]
    if len(covered) == 1:
        return covered[0]
    holding = [f for f in covered or families if keys <= f.properties]
    smallest = [f for f in holding if not any(other.properties < f.properties for other in holding)]
    if len(smallest) != 1:
        raise Held("placement_error")
    return smallest[0]


def import_v1(ref: Reference, frozen: Taxonomy, aliases: dict[str, str]) -> dict:
    """Only import infers absent properties and elects a family."""
    if ref.definition is None or identity.spec_id_from_value(ref.definition) != ref.spec_id:
        raise Held("placement_error")
    doc = project(ref.definition, aliases)
    if doc["shape"]["kind"] == "stat_var":
        raise Held("pinned_variable")
    if ref.options.get("groupby") is not None or not isinstance(
        ref.options.get("without_party_totals", False), bool
    ):
        raise Held("placement_error")
    doc["identity_version"] = 2
    if doc.get("open_roles"):
        doc["party_totals"] = "left_out" if ref.options.get("without_party_totals") else "kept"
    families = frozen.matching(doc["shape"])
    if families:
        family = place(doc, families)
        doc["family"] = family.id
        missing = family.properties - {slot["property"] for slot in doc["slots"]}
        doc["slots"].extend({"property": prop, "binding": {"state": "absent"}} for prop in missing)
    return doc


def canonical(doc: dict, working: Taxonomy, aliases: dict[str, str]) -> bytes:
    """Return canonical bytes of a pilot document, including explicit exclusions."""
    raw = doc.copy()
    if raw["identity_version"] != 2:
        raise ValueError("Expected a candidate definition")
    raw["identity_version"] = "spec1"
    family_id = raw.pop("family", None)
    totals = raw.pop("party_totals", "left_out")
    absent = [s for s in raw["slots"] if s["binding"]["state"] == "absent"]
    raw["slots"] = [s for s in raw["slots"] if s["binding"]["state"] != "absent"]
    out = project(raw, aliases)
    out["identity_version"] = 2
    if out.get("open_roles"):
        if totals not in ("kept", "left_out"):
            raise Held("placement_error")
        out["party_totals"] = totals
    bound = [s for s in out["slots"] if s["binding"]["state"] != "unbound"]
    if family_id is not None:
        family = next((f for f in working.matching(out["shape"]) if f.id == family_id), None)
        if family is None or not {s["property"] for s in bound + absent} <= family.properties:
            raise Held("placement_error")
        out["family"] = family_id
        if provenance(out) & family.datasets:
            bound = [
                s
                for s in bound
                if not (
                    s["binding"]["state"] in ("value", "exact")
                    and s["property"] in family.invariants
                    and s["binding"]["ref"] == family.invariants[s["property"]]
                )
            ]
    out["slots"] = sorted(bound + absent, key=lambda s: s["property"])
    return identity.canonicalize(out)


def rehearse(ref: Reference, snapshot: Snapshot) -> bytes:
    """Re-import from the frozen snapshot after independently growing the working rules."""
    frozen, aliases = snapshot.taxonomy, snapshot.aliases
    draft = import_v1(ref, frozen, aliases)
    expected = canonical(draft, frozen, aliases)
    stored = json.loads(expected)
    shape = stored["shape"]
    appended = Family(
        id="pilot/newFamily",
        five_tuple=five_key(shape),
        properties=frozenset(),
        datasets=frozenset(),
    )
    expanded = Taxonomy(
        families=[
            f.model_copy(update={"properties": f.properties | {"pilot/newProperty"}})
            if f.id == stored.get("family")
            else f
            for f in frozen.families
        ]
    )
    key = next((k for k in FIVE if isinstance(shape.get(k), str)), None)
    old = shape[key] if key else shape["measurement_denominator"].get("ref", "pilot/first")
    renamed = {**aliases, "pilot/later": old}
    if key:
        later = {**stored, "shape": {**shape, key: "pilot/later"}}
        if canonical(later, frozen, renamed) != expected:
            raise ValueError(f"Node rename changed identity for reference {ref.key}")
    for working, names in (
        (frozen, aliases),
        (expanded, aliases),
        (Taxonomy(families=[appended, *frozen.families]), aliases),
        (frozen, renamed),
    ):
        restored = canonical(stored, working, names)
        reimported = canonical(import_v1(ref, frozen, names), working, names)
        if restored != expected or reimported != expected:
            raise ValueError(f"Unstable pilot identity for reference {ref.key}")
    if "family" not in stored:
        raise Held("no_family")
    return expected


def pilot(snapshot: Snapshot) -> dict:
    groups: dict[str, list[tuple[Reference, bytes]]] = defaultdict(list)
    results = {}
    collisions = []
    for ref in snapshot.references:
        try:
            candidate = rehearse(ref, snapshot)
        except (Held, identity.IdentityError) as error:
            reason = str(error) if isinstance(error, Held) else "placement_error"
            results[ref.key] = {"status": "held", "reason": reason}
        else:
            groups[identity.mint_spec_id(candidate)].append((ref, candidate))
    for candidate_id, group in groups.items():
        old = {ref.spec_id for ref, _ in group}
        support = "single"
        if len({data for _, data in group}) != 1:
            raise ValueError("Distinct canonical documents have the same digest")
        if len(old) > 1:
            collisions.append(sorted(old))
            hashes = {ref.rows_sha256 for ref, _ in group}
            if len(hashes) == 1 and None not in hashes:
                support = "rows_equal"
            elif not any(ref.graph_walk for ref, _ in group) and len(hashes - {None}) <= 1:
                support = "bytes_equal"
            else:
                for ref, _ in group:
                    results[ref.key] = {"status": "held", "reason": "merge_unverified"}
                continue
        for ref, _ in group:
            results[ref.key] = {
                "status": "publishable",
                "support": support,
                "candidate": candidate_id,
            }
    held = Counter(item["reason"] for item in results.values() if item["status"] == "held")
    return {
        "release": snapshot.release,
        "references": results,
        "held": dict(held),
        "held_share": held.total() / len(snapshot.references),
        "collisions": collisions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    snapshot = Snapshot.model_validate_json(parser.parse_args().snapshot.read_bytes())
    print(json.dumps(pilot(snapshot), sort_keys=True))
