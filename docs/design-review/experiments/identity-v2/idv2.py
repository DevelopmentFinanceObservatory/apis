"""Prototype of identity version 2: definition in, id out.

Two functions, kept apart.

`canonicalise` is pure. It takes a version 2 definition and reads only the checked-in
taxonomy (`taxonomy.json`) and alias table (`aliases.json`). A family property the
definition omits is unbound, and exclusion is an explicit `absent` slot. A definition
without `family` has no family constraint. Canonicalising a canonical document returns the
same bytes.

`import_v1` turns a version 1 definition into version 2 once. It is the only function that
elects a family and infers `absent` from omission, and it reads one frozen import taxonomy
snapshot, passed in by the caller (`load_import_snapshot` loads the one this experiment
names). A definition it cannot place in one family raises `FamilyUndecided`, the
quarantine reason.

`v2_identity` dispatches on `identity_version`. No function reads a graph, a code index or
a release. Validation and spec1 normalisation reuse the pure `dfo_spec_kit.identity`
functions (NFC, sorting, singleton-set collapse, limits), which import nothing but
`rfc8785`.

The canonicaliser, in order:
1. Parse and normalise with the spec1 grammar. A version 2 document is the same grammar
   with `identity_version` "spec2", an optional `family` member and an `absent` binding
   state.
2. Map every node id through the alias table. Each row maps a later name of a node to the
   first id DFO hashed for it, so the first id stays canonical.
3. Drop every `unbound` slot: unbound and omitted mean the same.
4. Check a stated `family` against the taxonomy, and refuse a bound property outside it.
5. Drop a slot bound (`value` or `exact`) to an invariant value of a dataset of the stated
   family that the provenance facet names.
6. Hash `identity_version` "spec2" as the domain separator: "spec_" plus the first 32 hex
   of SHA-256 over the RFC 8785 bytes.

The importer, before handing its draft to the canonicaliser:
1. Elect the family from the snapshot: the five-tuple's only family, else the one the
   provenance facet names, else the one the slot keys (bound and unbound) decide, as
   `CodeIndex.family_of` and `_deciding_keys` do today.
2. Write an `absent` slot for each property of that family the definition does not name.
   Today's code admits only rows whose properties the slots name.
3. State `family` whenever the five-tuple is in the snapshot.

Use:
  from idv2 import v2_identity
  doc, notes = v2_identity(definition)   # notes say which rule fired
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import rfc8785
from dfo_spec_kit import identity as spec1

HERE = Path(__file__).resolve().parent
TAXONOMY_PATH = HERE / "taxonomy.json"
# The import snapshot is named once and never moves. In this experiment it is the same
# file as the working taxonomy; a grown working taxonomy is passed separately.
IMPORT_SNAPSHOT_PATH = HERE / "taxonomy.json"
ALIASES_PATH = HERE / "aliases.json"
FIVE = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)
IDENTITY_VERSION = "spec2"


class FamilyUndecided(Exception):
    """The taxonomy cannot place the definition in one family. The importer quarantines
    such a definition with this reason."""


@dataclass
class Notes:
    dropped_unbound: list[str] = field(default_factory=list)
    dropped_invariant: list[str] = field(default_factory=list)
    family: str | None = None
    # "stated", "unstated", "single", "provenance", "keys", "not_in_taxonomy",
    # "pinned_stat_var"
    family_source: str | None = None
    aliased: list[tuple[str, str]] = field(default_factory=list)
    outside_taxonomy: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)


def index_taxonomy(raw: dict) -> dict:
    """A taxonomy document with its families grouped by five-tuple under `by_five`."""
    tax = copy.deepcopy(raw)
    by_five: dict[str, list[dict]] = {}
    for fam in tax["families"]:
        by_five.setdefault(fam["five_tuple"], []).append(fam)
    for fams in by_five.values():
        fams.sort(key=lambda f: f["rank"])
    tax["by_five"] = by_five
    return tax


@cache
def load_taxonomy(path: Path = TAXONOMY_PATH) -> dict:
    """The working taxonomy the canonicaliser reads. Callers must not mutate it."""
    return index_taxonomy(json.loads(path.read_text()))


def load_import_snapshot(path: Path = IMPORT_SNAPSHOT_PATH) -> dict:
    """The frozen taxonomy every version 1 import reads."""
    return load_taxonomy(path)


def check_aliases(table: dict[str, str]) -> dict[str, str]:
    """Every row maps a later name to the first id, so no target is itself a later name."""
    chained = sorted(set(table) & set(table.values()))
    if chained:
        raise ValueError(f"alias targets must be first ids, not later names: {chained}")
    return table


@cache
def load_aliases(path: Path = ALIASES_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    return check_aliases(json.loads(path.read_text())["aliases"])


def five_key(shape: dict) -> str | None:
    if shape.get("kind") != "statvar_schema":
        return None
    parts = []
    for f in FIVE:
        v = shape.get(f)
        if isinstance(v, dict):  # denominator {ref} or {unresolved}
            v = v.get("ref", "<unresolved>")
        parts.append(v or "")
    return "|".join(parts)


def _pinned(facets: dict) -> set[str]:
    prov = facets.get("provenance", {})
    if isinstance(prov.get("ref"), str):
        return {prov["ref"]}
    return set(prov.get("refs", []))


def _project(doc: dict, aliases: dict[str, str], notes: Notes) -> dict:
    """The spec1 projection of `doc` with every node id mapped through `aliases`."""

    def alias(ref):
        if isinstance(ref, str) and ref in aliases:
            notes.aliased.append((ref, aliases[ref]))
            return aliases[ref]
        return ref

    def alias_binding(binding: dict) -> dict:
        b = dict(binding)
        if "ref" in b:
            b["ref"] = alias(b["ref"])
        if "refs" in b:
            b["refs"] = [alias(r) for r in b["refs"]]
        return b

    proj = spec1.build_projection(doc)
    shape = dict(proj["shape"])
    for k, v in list(shape.items()):
        if (k in FIVE or k == "id") and isinstance(v, str):
            shape[k] = alias(v)
        elif k == "measurement_denominator" and isinstance(v, dict) and "ref" in v:
            shape[k] = {"ref": alias(v["ref"])}
    out = dict(proj, shape=shape)
    out["slots"] = [
        {"property": alias(s["property"]), "binding": alias_binding(s["binding"])}
        for s in proj["slots"]
    ]
    out["entities"] = {r: [alias(x) for x in xs] for r, xs in proj["entities"].items()}
    if "facets" in proj:
        out["facets"] = {a: alias_binding(b) for a, b in proj["facets"].items()}
    return out


def _with_absent(slots: list[dict], absent: list[str]) -> list[dict]:
    extra = [{"property": p, "binding": {"state": "absent"}} for p in absent]
    return sorted(slots + extra, key=lambda s: s["property"])


def _canonicalise(
    definition: dict, *, taxonomy: dict, aliases: dict[str, str], notes: Notes
) -> dict:
    if definition.get("identity_version") != IDENTITY_VERSION:
        raise spec1.IdentityError(
            "unsupported_identity_version", "the canonicaliser takes version 2 definitions only"
        )
    doc = copy.deepcopy(definition)
    family_id = doc.pop("family", None)
    slots_in = doc.get("slots", [])
    absent_in = [s["property"] for s in slots_in if s.get("binding", {}).get("state") == "absent"]
    doc["slots"] = [s for s in slots_in if s.get("binding", {}).get("state") != "absent"]
    doc["identity_version"] = "spec1"  # the same grammar otherwise
    proj = _project(doc, aliases, notes)
    absent = sorted({aliases.get(p, p) for p in absent_in})
    stated = sorted(set(absent) & {s["property"] for s in proj["slots"]})
    if stated:
        raise spec1.IdentityError(
            "invalid_binding_shape", f"properties {stated} are both absent and stated"
        )

    shape = proj["shape"]
    family = None
    if family_id is not None:
        fams = taxonomy["by_five"].get(five_key(shape) or "", [])
        family = next((f for f in fams if f["id"] == family_id), None)
        if family is None:
            raise FamilyUndecided(f"family {family_id!r} is not in the taxonomy")
        notes.family = family_id
        notes.family_source = notes.family_source or "stated"
    elif notes.family_source is None:
        notes.family_source = (
            "pinned_stat_var" if shape.get("kind") != "statvar_schema" else "unstated"
        )

    bound = [s for s in proj["slots"] if s["binding"]["state"] != "unbound"]
    notes.dropped_unbound += [
        s["property"] for s in proj["slots"] if s["binding"]["state"] == "unbound"
    ]
    invariants: dict[str, str] = {}
    if family is not None:
        outside = {s["property"] for s in bound} - set(family["properties"])
        if outside:
            raise FamilyUndecided(
                f"bound properties {sorted(outside)} lie outside family {family['id']}"
            )
        if _pinned(proj.get("facets", {})) & set(family["datasets"]):
            invariants = family.get("invariants", {})
    kept = []
    for s in bound:
        b = s["binding"]
        if b["state"] in ("value", "exact") and invariants.get(s["property"]) == b.get("ref"):
            notes.dropped_invariant.append(s["property"])
            continue
        kept.append(s)

    # re-normalise after aliasing and dropping (sorting, de-duplication, singleton collapse)
    renorm = spec1.build_projection(dict(proj, slots=kept, identity_version="spec1"))
    renorm["identity_version"] = IDENTITY_VERSION
    if family is not None:
        renorm["family"] = family["id"]
    notes.absent = absent
    if absent:
        renorm["slots"] = _with_absent(renorm["slots"], absent)
    return renorm


def canonicalise(
    definition: dict, *, taxonomy: dict | None = None, aliases: dict[str, str] | None = None
) -> tuple[dict, Notes]:
    """The canonical version 2 document of a version 2 definition.

    Raises `dfo_spec_kit.identity.IdentityError` for a document the grammar refuses and
    `FamilyUndecided` for a stated family the taxonomy does not hold or a bound property
    outside it.
    """
    notes = Notes()
    doc = _canonicalise(
        definition,
        taxonomy=load_taxonomy() if taxonomy is None else taxonomy,
        aliases=load_aliases() if aliases is None else aliases,
        notes=notes,
    )
    return doc, notes


def _choose_family(fams: list[dict], keys: set[str]) -> dict:
    """`CodeIndex.family_of` over the taxonomy's fixed data: the one family a row of which
    declares only properties among `keys`; else, of those or of all families, the one
    whose properties hold every key and are fewest."""
    covered = [f for f in fams if any(set(k) <= keys for k in f.get("key_sets", []))]
    if len(covered) == 1:
        return covered[0]
    holding = [f for f in (covered or fams) if keys <= set(f["properties"])]
    if not holding:
        raise FamilyUndecided(f"slot keys {sorted(keys)} lie in no single taxonomy family")
    fewest = [
        f for f in holding if not any(set(o["properties"]) < set(f["properties"]) for o in holding)
    ]
    if len(fewest) != 1:
        raise FamilyUndecided(
            f"slot keys {sorted(keys)} fit {len(fewest)} families: {[f['id'] for f in fewest]}"
        )
    return fewest[0]


def import_v1(
    definition: dict,
    *,
    snapshot: dict,
    taxonomy: dict | None = None,
    aliases: dict[str, str] | None = None,
) -> tuple[dict, Notes]:
    """The version 2 document of a version 1 definition, placed against `snapshot`.

    `snapshot` is the frozen import taxonomy. The draft it yields goes through
    `canonicalise` with the working `taxonomy`, so the result is canonical. Raises
    `FamilyUndecided` for a definition the snapshot cannot place in one family.
    """
    if definition.get("identity_version") != "spec1":
        raise spec1.IdentityError(
            "unsupported_identity_version", "the importer takes version 1 definitions only"
        )
    aliases = load_aliases() if aliases is None else aliases
    notes = Notes()
    proj = _project(definition, aliases, notes)
    shape = proj["shape"]
    slots = proj["slots"]
    keys = {s["property"] for s in slots}
    bound_keys = {s["property"] for s in slots if s["binding"]["state"] != "unbound"}
    fams = snapshot["by_five"].get(five_key(shape) or "", [])

    family = None
    if shape.get("kind") != "statvar_schema":
        notes.family_source = "pinned_stat_var"
    elif not fams:
        notes.family_source = "not_in_taxonomy"
    elif len(fams) == 1:
        family, notes.family_source = fams[0], "single"
    else:
        by_pin = [f for f in fams if _pinned(proj.get("facets", {})) & set(f["datasets"])]
        if len(by_pin) == 1:
            family, notes.family_source = by_pin[0], "provenance"
        else:
            # `code_index.members._deciding_keys`: bound keys, and the unbound keys some
            # family of the five-tuple declares
            declared = set().union(*(set(f["properties"]) for f in fams))
            family = _choose_family(fams, bound_keys | (keys & declared))
            notes.family_source = "keys"

    draft = {k: v for k, v in proj.items() if k != "slots"}
    draft["identity_version"] = IDENTITY_VERSION
    draft["slots"] = [s for s in slots if s["binding"]["state"] != "unbound"]
    notes.dropped_unbound = sorted(keys - {s["property"] for s in draft["slots"]})
    if family is not None:
        notes.outside_taxonomy = sorted(keys - set(family["properties"]))
        draft["family"] = family["id"]
        absent = sorted(set(family["properties"]) - keys)
        draft["slots"] = _with_absent(draft["slots"], absent)
    doc = _canonicalise(
        draft,
        taxonomy=load_taxonomy() if taxonomy is None else taxonomy,
        aliases=aliases,
        notes=notes,
    )
    return doc, notes


def v2_identity(definition: dict) -> tuple[dict, Notes]:
    """The canonical version 2 document of `definition`: a version 1 definition goes
    through the importer against the named snapshot, a version 2 one through the
    canonicaliser."""
    if definition.get("identity_version") == "spec1":
        return import_v1(definition, snapshot=load_import_snapshot())
    return canonicalise(definition)


def canonical_bytes(document: dict) -> bytes:
    return rfc8785.dumps(document)


def v2_id_of(document: dict) -> str:
    return "spec_" + hashlib.sha256(canonical_bytes(document)).hexdigest()[:32]


def v2_id(definition: dict) -> str:
    return v2_id_of(v2_identity(definition)[0])


if __name__ == "__main__":
    import sys

    d = json.load(sys.stdin)
    doc, notes = v2_identity(d)
    print(json.dumps({"id": v2_id_of(doc), "document": doc, "notes": notes.__dict__}, indent=1))
