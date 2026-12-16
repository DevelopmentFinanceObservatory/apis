"""Rehearse spec1 imports offline. This script never opens a registry.

Run `python -m scripts.identity_pilot SNAPSHOT.json` in a private workspace.
The snapshot names one release, the frozen taxonomy (E1 families format),
aliases (later node to first node), and a list of references. Each reference
has a unique opaque key, its spec_id and definition. Supply rendering options
under options. For a merge, supply graph_walk=false only for a verified index
placement, or supply rows_sha256 from rows built on that same release.
A groupby also needs a publishable base and the candidate derived_id and
derived_rows_sha256 on that release. Unverified renderings stay held.

The rehearsal uses the same canonicaliser as the published vectors. An `ops_`
reference has no definition and stays held, unless `--ops-outcomes` names the
report `datasets-maintenance admin prove-ops` printed for the same snapshot,
whose outcomes replace those of the `ops_` references. The report names the
snapshot by the SHA-256 of its bytes (`snapshot_sha256`), which
`admin load-id-map` checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Self

from dfo_spec_kit import identity
from pydantic import BaseModel, Field, model_validator

from dfo_apis.datasets.identities.import_v1 import Held, Reference, grouped_definition, import_base
from dfo_apis.stores.specs.definition import engine_definition
from dfo_apis.stores.specs.v2 import (
    Family,
    IdentityRules,
    Taxonomy,
    canonical_projection,
    canonicalize,
    prepare_definition,
)


class Snapshot(BaseModel):
    release: str = Field(min_length=1, pattern=r"\S")
    taxonomy: Taxonomy
    working_taxonomy: Taxonomy | None = None
    aliases: dict[str, str]
    inventory: dict[str, int]
    references: list[Reference] = Field(min_length=1)

    @model_validator(mode="after")
    def check_keys(self) -> Self:
        self.check_evidence()
        return self

    def check_evidence(self) -> None:
        if len({r.key for r in self.references}) != len(self.references):
            raise ValueError("Reference keys must be unique")
        if self.aliases.keys() & set(self.aliases.values()):
            raise ValueError("Every alias must point directly to the first node")
        if self.taxonomy.release != self.release or not self.taxonomy.content_hash:
            raise ValueError("A stamped taxonomy from the rehearsal release is required")
        required = {
            "spec_registry",
            "spec_definition",
            "version_records",
            "rendering_name",
            "frame_spec_id",
            "collection_member",
            "collection_registry",
            "identity_quarantine",
            "share_ref",
            "conversation.data",
            "share.data",
            "conversation_card_lineage",
            "turn_specs",
            "mint_records",
            "anchors",
        }
        if missing := required - self.inventory.keys():
            raise ValueError(f"Missing inventory counts for {sorted(missing)}")
        if Counter(ref.source for ref in self.references) != Counter(self.inventory):
            raise ValueError("Reference counts differ from the source inventory")
        if any(ref.rows_sha256 and ref.rows_release != self.release for ref in self.references):
            raise ValueError("Every row comparison must name the rehearsal release")
        IdentityRules(
            baseline=self.taxonomy,
            working=self.working_taxonomy or self.taxonomy,
            aliases=self.aliases,
        )


def canonical(doc: dict, working: Taxonomy, aliases: dict[str, str]) -> bytes:
    """Keep the original pilot interface for engine-shaped fixtures."""
    return identity.canonicalize(
        canonical_projection(
            doc, rules=IdentityRules(baseline=working, working=working, aliases=aliases)
        )
    )


def rehearse(ref: Reference, snapshot: Snapshot) -> bytes:
    """Return the pilot's engine projection for callers inspecting slot placement."""
    wire = json.loads(rehearse_public(ref, snapshot))
    if "inputs" in wire:
        return identity.canonicalize(wire)
    return canonical(engine_definition(wire), snapshot.taxonomy, snapshot.aliases)


def rehearse_public(ref: Reference, snapshot: Snapshot) -> bytes:
    frozen, aliases = snapshot.taxonomy, snapshot.aliases
    if ref.source in {"identity_quarantine", "collection_registry"}:
        raise Held("placement_error")
    expected = import_base(ref, frozen, frozen, aliases)
    stored = json.loads(expected)
    if "variable" in stored["shape"]:
        raise Held("pinned_variable")
    if "family" not in stored:
        raise Held("no_family")
    family = next(f for f in frozen.families if f.id == stored["family"])
    extra = Family(
        id="pilot/newFamily",
        five_tuple=family.five_tuple,
        properties=frozenset(),
        datasets=frozenset(),
    )
    expanded = Taxonomy(
        families=tuple(
            f.model_copy(update={"properties": f.properties | {"pilot/newProperty"}})
            if f.id == family.id
            else f
            for f in frozen.families
        )
    )
    renamed = dict(aliases)
    shape = stored["shape"]
    key = next(
        (
            k
            for k in ("measure", "population_type", "stat_type", "measurement_qualifier")
            if k in shape
        ),
        None,
    )
    if key:
        renamed["pilot/later"] = shape[key]
        later = {**stored, "shape": {**shape, key: "pilot/later"}}
        if (
            canonicalize(
                later, rules=IdentityRules(baseline=frozen, working=frozen, aliases=renamed)
            )
            != expected
        ):
            raise ValueError("A node rename changed identity")
    for i, role in enumerate(stored.get("open_roles", [])):
        later_name = f"pilot/laterRole{i}"
        renamed[later_name] = role
        opened = list(stored["open_roles"])
        opened[i] = later_name
        rules = IdentityRules(baseline=frozen, working=frozen, aliases=renamed)
        if canonicalize(dict(stored, open_roles=opened), rules=rules) != expected:
            raise ValueError("An open role rename changed identity")
    for working, names in (
        (snapshot.working_taxonomy or frozen, aliases),
        (expanded, aliases),
        (Taxonomy(families=(extra, *frozen.families)), aliases),
        (frozen, renamed),
    ):
        if (
            canonicalize(
                stored, rules=IdentityRules(baseline=frozen, working=working, aliases=names)
            )
            != expected
            or import_base(ref, frozen, working, names) != expected
        ):
            raise ValueError("Stored or re-imported identity changed")
    if ref.options.get("groupby") is not None:
        derived = grouped_definition(
            identity.mint_spec_id(expected), ref.options["groupby"], aliases=aliases
        )
        rules = IdentityRules(
            baseline=frozen, working=snapshot.working_taxonomy or frozen, aliases=aliases
        )
        try:
            dataset_id, data = prepare_definition(derived, rules=rules)
        except identity.IdentityError as error:
            raise Held("placement_error") from error
        if prepare_definition(json.loads(data), supplied_id=dataset_id, rules=rules)[1] != data:
            raise ValueError("Stored derived identity changed")
        return data
    return expected


def pilot(snapshot: Snapshot, ops_outcomes: dict[str, dict] | None = None) -> dict:
    snapshot.check_evidence()
    groups: dict[str, list[tuple[Reference, bytes]]] = defaultdict(list)
    results = {}
    collisions = []
    for ref in snapshot.references:
        try:
            candidate = rehearse_public(ref, snapshot)
        except (Held, identity.IdentityError) as error:
            reason = str(error) if isinstance(error, Held) else "placement_error"
            results[ref.key] = {"status": "held", "reason": reason}
        else:
            groups[identity.mint_spec_id(candidate)].append((ref, candidate))
    dependencies = {}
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
        for ref, data in group:
            if ref.options.get("groupby") is not None:
                # The legacy renderer retains implicit grain columns. Check the
                # candidate output against the actual rendering, even for one id.
                if (
                    ref.derived_id != candidate_id
                    or not ref.rows_sha256
                    or ref.derived_rows_sha256 != ref.rows_sha256
                ):
                    results[ref.key] = {"status": "held", "reason": "placement_error"}
                    continue
                dependencies[ref.key] = (ref.spec_id, json.loads(data)["inputs"]["base"])
            results[ref.key] = {
                "status": "publishable",
                "support": support,
                "candidate": candidate_id,
            }
    bases = {
        (ref.spec_id, results[ref.key]["candidate"])
        for ref in snapshot.references
        if ref.options.get("groupby") is None and results[ref.key]["status"] == "publishable"
    }
    for key, base in dependencies.items():
        if base not in bases:
            results[key] = {"status": "held", "reason": "merge_unverified"}
    if set(results) != {ref.key for ref in snapshot.references}:
        raise ValueError("Rehearsal left references unaccounted for")
    ops_keys = {ref.key for ref in snapshot.references if ref.spec_id.startswith("ops_")}
    for key, outcome in (ops_outcomes or {}).items():
        if key not in ops_keys:
            raise ValueError(f"A proof outcome names {key!r}, which is no ops_ reference")
        results[key] = outcome
    held = Counter(item["reason"] for item in results.values() if item["status"] == "held")
    return {
        "release": snapshot.release,
        "references": results,
        "inventory": snapshot.inventory,
        "taxonomy_hash": snapshot.taxonomy.content_hash,
        "total": len(results),
        "held": dict(held),
        "held_share": held.total() / len(snapshot.references),
        "collisions": collisions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--ops-outcomes", type=Path)
    args = parser.parse_args()
    data = args.snapshot.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    ops_outcomes = None
    stamp: dict[str, object] = {}
    if args.ops_outcomes is not None:
        proved = json.loads(args.ops_outcomes.read_bytes())
        if proved.get("snapshot_sha256") != digest:
            raise SystemExit("The proof outcomes are of another snapshot")
        ops_outcomes = proved["references"]
        # `admin load-id-map` maps an `ops_` id only from a report of the current proof checks
        # made on the graph release it serves.
        for key in ("proof_checks", "graph_release"):
            if key in proved:
                stamp[key] = proved[key]
    report = pilot(Snapshot.model_validate_json(data), ops_outcomes)
    print(json.dumps({**report, **stamp, "snapshot_sha256": digest}, sort_keys=True))
