"""Prototype of identity version 2: definition in, id out.

Reads only the definition, `taxonomy.json` and `aliases.json` beside this file. No graph
read, no code index, no release input. Validation and spec1 normalisation reuse the pure
`dfo_spec_kit.identity` functions (NFC, sorting, singleton-set collapse, limits), which
import nothing but `rfc8785`.

The rule, in order:
1. Parse and normalise the document with the spec1 grammar. A spec2 document is the same
   grammar with `identity_version` "spec2" and an optional `family` member.
2. Map every node id (shape members, pinned StatVar, slot properties and refs, entity ids,
   facet refs) through the node-alias table, then normalise again.
3. Drop every `unbound` slot. Unbound denotes no constraint (spec-kit
   `docs/identity-v1.md` line 17), so it carries no intent, and the set of declared
   unbound slots is exactly the part of today's id that comes from the graph.
4. Family. When the taxonomy lists two or more families for the shape's five-tuple and the
   provenance facet does not name one of their datasets, the definition's family is
   chosen from its slot keys (bound and, for a version 1 input, unbound) against the
   taxonomy's fixed property sets: the families holding every key, fewest properties first.
   The family is written as `family` unless it is the five-tuple's first (default) family.
   Keys no family holds, or two minimal families, give `FamilyUndecided`.
5. A slot bound (`value` or `exact`) to an invariant value of a dataset the provenance
   facet names is dropped: every row of that dataset has the value.
6. A property of the definition's taxonomy family that the definition does not mention
   is written as an explicit `absent` slot (rows asserting it are excluded, as today).
7. The id is "spec_" + the first 32 hex of SHA-256 over the RFC 8785 bytes of the result,
   with `identity_version` "spec2" hashed as the domain separator.

Use:
  from idv2 import v2_identity
  doc, notes = v2_identity(definition)   # notes say which rule fired
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import rfc8785
from dfo_spec_kit import identity as spec1

HERE = Path(__file__).resolve().parent
FIVE = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)
IDENTITY_VERSION = "spec2"


class FamilyUndecided(Exception):
    """The taxonomy cannot say which family of a multi-family five-tuple a definition
    names. Today's code would ask the release's code index or the graph walk."""


@dataclass
class Notes:
    dropped_unbound: list[str] = field(default_factory=list)
    dropped_invariant: list[str] = field(default_factory=list)
    family: str | None = None
    family_source: str | None = None  # "single", "provenance", "keys", "not_in_taxonomy"
    aliased: list[tuple[str, str]] = field(default_factory=list)
    outside_taxonomy: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def _taxonomy() -> dict:
    tax = json.loads((HERE / "taxonomy.json").read_text())
    by_five: dict[str, list[dict]] = {}
    for fam in tax["families"]:
        by_five.setdefault(fam["five_tuple"], []).append(fam)
    for fams in by_five.values():
        fams.sort(key=lambda f: f["rank"])
    tax["by_five"] = by_five
    return tax


@lru_cache(maxsize=1)
def _aliases() -> dict[str, str]:
    path = HERE / "aliases.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())["aliases"]


def _alias(ref, notes: Notes):
    if not isinstance(ref, str):
        return ref
    seen = set()
    out = ref
    while out in _aliases() and out not in seen:
        seen.add(out)
        out = _aliases()[out]
    if out != ref:
        notes.aliased.append((ref, out))
    return out


def _alias_binding(binding: dict, notes: Notes) -> dict:
    b = dict(binding)
    if "ref" in b:
        b["ref"] = _alias(b["ref"], notes)
    if "refs" in b:
        b["refs"] = [_alias(r, notes) for r in b["refs"]]
    return b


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


def _pinned(doc: dict) -> list[str]:
    prov = doc.get("facets", {}).get("provenance", {})
    if "ref" in prov and isinstance(prov["ref"], str):
        return [prov["ref"]]
    return list(prov.get("refs", []))


def v2_identity(definition: dict) -> tuple[dict, Notes]:
    """The canonical version 2 document of `definition` (a spec1 or spec2 document).
    Raises `dfo_spec_kit.identity.IdentityError` for a document the grammar refuses and
    `FamilyUndecided` as described in the module docstring."""
    notes = Notes()
    doc = copy.deepcopy(definition)
    family_in = None
    absent_in: list[str] = []
    if doc.get("identity_version") == IDENTITY_VERSION:
        family_in = doc.pop("family", None)
        doc["identity_version"] = "spec1"  # same grammar otherwise
        absent_in = [s["property"] for s in doc.get("slots", [])
                     if s.get("binding", {}).get("state") == "absent"]
        doc["slots"] = [s for s in doc.get("slots", [])
                        if s.get("binding", {}).get("state") != "absent"]
    proj = spec1.build_projection(doc)

    # 2. aliases
    shape = dict(proj["shape"])
    for k, v in list(shape.items()):
        if k in FIVE and isinstance(v, str):
            shape[k] = _alias(v, notes)
        elif k == "measurement_denominator" and isinstance(v, dict) and "ref" in v:
            shape[k] = {"ref": _alias(v["ref"], notes)}
        elif k == "id":
            shape[k] = _alias(v, notes)
    slots = [
        {"property": _alias(s["property"], notes), "binding": _alias_binding(s["binding"], notes)}
        for s in proj["slots"]
    ]
    entities = {r: [_alias(x, notes) for x in xs] for r, xs in proj["entities"].items()}
    facets = {a: _alias_binding(b, notes) for a, b in proj.get("facets", {}).items()}

    # 4. family, from all slot keys before the unbound ones go
    keys = {s["property"] for s in slots}
    fams = _taxonomy()["by_five"].get(five_key(shape) or "", [])
    family = None
    if shape.get("kind") != "statvar_schema":
        notes.family_source = "pinned_stat_var"
    elif not fams:
        notes.family_source = "not_in_taxonomy"
    elif family_in is not None:
        family = next((f for f in fams if f["id"] == family_in), None)
        if family is None:
            raise FamilyUndecided(f"family {family_in!r} is not in the taxonomy")
        notes.family_source = "stated"
    elif len(fams) == 1:
        family = fams[0]
        notes.family_source = "single"
    else:
        pinned = set(_pinned({"facets": facets}))
        by_pin = [f for f in fams if pinned & set(f["datasets"])]
        if len(by_pin) == 1:
            family = by_pin[0]
            notes.family_source = "provenance"
        else:
            # `code_index.members._deciding_keys`: bound keys, and the unbound keys some
            # family of the five-tuple declares
            declared = set().union(*(set(f["properties"]) for f in fams))
            bound_keys = {s["property"] for s in slots if s["binding"]["state"] != "unbound"}
            deciding = bound_keys | (keys & declared)
            family = _choose_family(fams, deciding)
            notes.family_source = "keys"
    if family is not None:
        notes.family = family["id"]
        notes.outside_taxonomy = sorted(keys - set(family["properties"]))
        bound_outside = {
            s["property"] for s in slots if s["binding"]["state"] != "unbound"
        } - set(family["properties"])
        if bound_outside:
            raise FamilyUndecided(
                f"bound properties {sorted(bound_outside)} lie outside family {family['id']}"
            )

    # 3. drop unbound; 5. drop invariant bindings of a named dataset
    pinned = set(_pinned({"facets": facets}))
    invariants: dict[str, str] = {}
    if family is not None and pinned & set(family["datasets"]):
        invariants = family.get("invariants", {})
    kept = []
    for s in slots:
        b = s["binding"]
        if b["state"] == "unbound":
            notes.dropped_unbound.append(s["property"])
            continue
        if b["state"] in ("value", "exact") and invariants.get(s["property"]) == b.get("ref"):
            notes.dropped_invariant.append(s["property"])
            continue
        kept.append(s)

    out: dict = {
        "identity_version": IDENTITY_VERSION,
        "shape": shape,
        "slots": kept,
        "entities": entities,
        "requested_window": proj["requested_window"],
    }
    if family is not None and family["rank"] != 0 and notes.family_source != "provenance":
        out["family"] = family["id"]
    if proj.get("open_roles"):
        out["open_roles"] = proj["open_roles"]
    if facets:
        out["facets"] = facets
    # re-normalise after aliasing (sorting, de-duplication, singleton collapse)
    check = dict(out, identity_version="spec1")
    check.pop("family", None)
    renorm = spec1.build_projection(check)
    renorm["identity_version"] = IDENTITY_VERSION
    if "family" in out:
        renorm["family"] = out["family"]
    # 7. A property of the family the definition does not mention is excluded: today's
    # code admits only rows whose properties the slots name
    # (`code_index.members._matching_rows`), and a breakdown decision leaves a property
    # out on purpose (`ShapeDraft.omitted_slots`). Version 2 states it as `absent`, so an
    # unbound slot can leave the hash and a later taxonomy addition defaults to unbound.
    if family is not None:
        mentioned = keys | set(absent_in)
        absent = sorted(set(family["properties"]) - mentioned) + sorted(absent_in)
        notes.absent = sorted(set(absent))
        if notes.absent:
            renorm["slots"] = sorted(
                renorm["slots"]
                + [{"property": p, "binding": {"state": "absent"}} for p in notes.absent],
                key=lambda s: s["property"],
            )
    elif absent_in:
        notes.absent = sorted(absent_in)
        renorm["slots"] = sorted(
            renorm["slots"]
            + [{"property": p, "binding": {"state": "absent"}} for p in notes.absent],
            key=lambda s: s["property"],
        )
    return renorm, notes


def v2_id_of(document: dict) -> str:
    digest = hashlib.sha256(rfc8785.dumps(document)).hexdigest()
    return "spec_" + digest[:32]


def v2_id(definition: dict) -> str:
    return v2_id_of(v2_identity(definition)[0])


if __name__ == "__main__":
    import sys

    d = json.load(sys.stdin)
    doc, notes = v2_identity(d)
    print(json.dumps({"id": v2_id_of(doc), "document": doc, "notes": notes.__dict__}, indent=1))
