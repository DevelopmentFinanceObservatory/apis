"""Rehearse spec1 imports offline. This script never opens a registry.

Run `python -m scripts.identity_pilot SNAPSHOT.json` in a private workspace.
The snapshot names one release, the frozen taxonomy (E1 families format),
aliases (later node to first node), and a list of references. Each reference
has a unique opaque key, its spec_id and definition. Supply rendering options
under options. `scripts/identity_assemble.py` writes the snapshot from the part
files of the services' stores, and the inventory must count every source of
`dfo_apis.maintenance.identity_parts.SOURCES`. For a merge, supply
graph_walk=false only for a verified index placement, or supply rows_sha256
from rows built on that same release.
`collisions` in the report lists each set of old ids that import to one dataset.
No command writes graph_walk or the row digests, so such ids are held as
merge_unverified. Compare the rows of the ids of each set before the map is
loaded.
A groupby also needs a publishable base and the candidate derived_id and
derived_rows_sha256 on that release. No command writes these either, so a
grouped reference stays held. The id map has one target for an old id and leaves
grouped references out, so no grouped link carries over. The report counts them
and the distinct versions they name under `grouped`, by source, and the run
prints a line with both counts to stderr. `identity_assemble.py` gives the
versions (`grouped_versions`), since the snapshot's references have none.
Unverified renderings stay held. A
reference with options_unknown has the outcome options_unknown: it is neither
held nor publishable, and leaves the other references to its id alone. An id
with a definition counts in the merge check even when every reference to it is a
rendering or has unknown options, so another id with its target is held.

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
import sys
from collections import Counter, defaultdict
from collections.abc import Collection
from pathlib import Path
from typing import Self

from dfo_spec_kit import identity
from pydantic import BaseModel, Field, model_validator

from dfo_apis.datasets.identities.id_map import names_bare_id
from dfo_apis.datasets.identities.import_v1 import (
    Held,
    Reference,
    grouped_definition,
    import_base,
    import_publishable,
)
from dfo_apis.maintenance.identity_parts import REQUIRED_SOURCES
from dfo_apis.stores.specs.definition import engine_definition
from dfo_apis.stores.specs.v2 import (
    Family,
    IdentityRules,
    Taxonomy,
    canonical_projection,
    canonicalize,
    prepare_definition,
)

_NEVER_PLACED = frozenset({"identity_quarantine", "collection_registry"})
"""The sources whose references are held whatever they name."""


class GroupedVersions(BaseModel):
    """The distinct versions a snapshot's grouped references name, and those of each source."""

    distinct: int = Field(ge=0)
    by_source: dict[str, int]


class Snapshot(BaseModel):
    release: str = Field(min_length=1, pattern=r"\S")
    taxonomy: Taxonomy
    working_taxonomy: Taxonomy | None = None
    aliases: dict[str, str]
    inventory: dict[str, int]
    references: list[Reference] = Field(min_length=1)
    grouped_versions: GroupedVersions | None = None
    absent: dict[str, str] | None = None
    """Each source the inventory counts as 0 because its table does not exist, with the reason, or
    `None` for a snapshot that does not state them."""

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
        if missing := REQUIRED_SOURCES - self.inventory.keys():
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
    if ref.source in _NEVER_PLACED:
        raise Held("placement_error")
    expected = import_publishable(ref, frozen, aliases)
    stored = json.loads(expected)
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


def unlisted_imports(
    snapshot: Snapshot, *, listed: Collection[str]
) -> dict[str, list[tuple[Reference, bytes]]]:
    """The plain import of each `spec_` id that has a definition and is not in `listed`, by the id
    it imports to. No reference of such an id was imported bare, and it can share a target with an
    id that was."""
    unlisted = {
        ref.spec_id: ref
        for ref in snapshot.references
        if ref.definition is not None and ref.spec_id not in listed
    }
    imports: dict[str, list[tuple[Reference, bytes]]] = defaultdict(list)
    for ref in unlisted.values():
        plain = Reference(
            key=ref.key,
            spec_id=ref.spec_id,
            definition=ref.definition,
            graph_walk=ref.graph_walk,
        )
        try:
            data = import_publishable(plain, snapshot.taxonomy, snapshot.aliases)
        except (Held, identity.IdentityError):
            continue
        imports[identity.mint_spec_id(data)].append((plain, data))
    return imports


def grouped(snapshot: Snapshot) -> dict:
    """The snapshot's grouped references and the distinct versions they name, in all and by
    source. The versions are `None` for a snapshot that does not count them."""
    counts = Counter(
        ref.source for ref in snapshot.references if ref.options.get("groupby") is not None
    )
    stated = snapshot.grouped_versions
    return {
        "references": counts.total(),
        "versions": None if stated is None else stated.distinct,
        "by_source": {
            source: {
                "references": count,
                "versions": None if stated is None else stated.by_source.get(source or "", 0),
            }
            for source, count in counts.items()
        },
    }


def grouped_line(counts: dict) -> str:
    """The line the run prints of `grouped`."""

    def words(stated: dict) -> str:
        versions = "an uncounted number of" if stated["versions"] is None else stated["versions"]
        return f"{stated['references']} grouped references to {versions} distinct versions"

    sources = "".join(
        f"; {source}: {words(stated)}" for source, stated in counts["by_source"].items()
    )
    return f"no grouped link carries over: {words(counts)}{sources}"


def _asked(ref: Reference) -> str:
    """All of `ref` that `rehearse_public` reads. A snapshot names one table in many places, and a
    rehearsal builds the rules of every family several times."""
    refused = ref.source in _NEVER_PLACED
    return json.dumps([ref.spec_id, ref.definition, ref.options, refused], sort_keys=True)


def pilot(snapshot: Snapshot, ops_outcomes: dict[str, dict] | None = None) -> dict:
    snapshot.check_evidence()
    groups: dict[str, list[tuple[Reference, bytes]]] = defaultdict(list)
    results = {}
    collisions = []
    rehearsed: dict[str, bytes | Held | identity.IdentityError] = {}
    for ref in snapshot.references:
        if ref.options_unknown:
            results[ref.key] = {"status": "options_unknown"}
            continue
        if (asked := _asked(ref)) not in rehearsed:
            try:
                rehearsed[asked] = rehearse_public(ref, snapshot)
            except (Held, identity.IdentityError) as error:
                rehearsed[asked] = error
        match rehearsed[asked]:
            case bytes() as candidate:
                groups[identity.mint_spec_id(candidate)].append((ref, candidate))
            case error:
                reason = str(error) if isinstance(error, Held) else "placement_error"
                results[ref.key] = {"status": "held", "reason": reason}
    dependencies = {}
    listed = {ref.spec_id for group in groups.values() for ref, _ in group if names_bare_id(ref)}
    unlisted = unlisted_imports(snapshot, listed=listed)
    for candidate_id, group in groups.items():
        compared = [*group, *unlisted.get(candidate_id, ())]
        old = {ref.spec_id for ref, _ in compared}
        support = "single"
        if len({data for _, data in compared}) != 1:
            raise ValueError("Distinct canonical documents have the same digest")
        if len(old) > 1:
            collisions.append(sorted(old))
            hashes = {ref.rows_sha256 for ref, _ in compared}
            if len(hashes) == 1 and None not in hashes:
                support = "rows_equal"
            elif not any(ref.graph_walk for ref, _ in compared) and len(hashes - {None}) <= 1:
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
    ops_keys = {
        ref.key
        for ref in snapshot.references
        if ref.spec_id.startswith("ops_") and not ref.options_unknown
    }
    for key, outcome in (ops_outcomes or {}).items():
        if key not in ops_keys:
            raise ValueError(f"A proof outcome names {key!r}, which is no ops_ reference it proves")
        results[key] = outcome
    held = Counter(item["reason"] for item in results.values() if item["status"] == "held")
    return {
        "release": snapshot.release,
        "references": results,
        "inventory": snapshot.inventory,
        "absent": snapshot.absent,
        "taxonomy_hash": snapshot.taxonomy.content_hash,
        "total": len(results),
        "held": dict(held),
        "grouped": grouped(snapshot),
        "options_unknown": sum(ref.options_unknown for ref in snapshot.references),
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
    if args.ops_outcomes is not None:
        proved = json.loads(args.ops_outcomes.read_bytes())
        if proved.get("snapshot_sha256") != digest:
            raise SystemExit("The proof outcomes are of another snapshot")
        ops_outcomes = proved["references"]
    report = pilot(Snapshot.model_validate_json(data), ops_outcomes)
    print(json.dumps({**report, "snapshot_sha256": digest}, sort_keys=True))
    print(grouped_line(report["grouped"]), file=sys.stderr)
