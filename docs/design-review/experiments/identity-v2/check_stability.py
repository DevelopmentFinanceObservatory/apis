"""Round-trip and growth checks of the identity version 2 prototype over the population.

Reads the same harvested population as `run_experiment.py` and writes `stability.json`
beside this script. Every check compares RFC 8785 bytes of the canonical document, so a
pass means the same bytes and therefore the same id.

Checks:
- round trip: the imported document canonicalised a second and a third time;
- omitted and unbound: the canonical document with every unbound family property stated
  as an `unbound` slot;
- property appended: a new property appended to the document's family;
- family appended: a new family placed first on the document's five-tuple;
- five-tuple appended: a family added for a five-tuple the taxonomy does not hold;
- alias row added: a later name for a node the document names, with the row pointing the
  later name at the first id, and the same row reversed for contrast;
- importer: the version 1 document imported against the frozen snapshot with the working
  taxonomy as it is and grown, and imported against the grown taxonomy instead;
- invariant appended: an invariant equal to a binding the document states, on a dataset
  its provenance names.

Run (from /home/user/apis):
  uv run python docs/design-review/experiments/identity-v2/check_stability.py SCRATCH
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dfo_spec_kit import identity as spec1  # noqa: E402
from idv2 import (  # noqa: E402
    FamilyUndecided,
    canonical_bytes,
    canonicalise,
    check_aliases,
    five_key,
    import_v1,
    index_taxonomy,
    load_import_snapshot,
    load_taxonomy,
)
from run_experiment import load_population  # noqa: E402

NEW_PROPERTY = "idv2Check/appendedProperty"
LATER_PREFIX = "idv2Check/laterName/"
ERRORS = (FamilyUndecided, spec1.IdentityError)


def grown(base: dict, *, five: str, family_id: str | None, prop: bool, fam: bool) -> dict:
    """`base` with a property appended to `family_id` and, or, a family placed first on
    `five`."""
    families = []
    for f in base["families"]:
        f = dict(f)
        if prop and f["id"] == family_id:
            f["properties"] = [*f["properties"], NEW_PROPERTY]
        families.append(f)
    if fam:
        first = min((f["rank"] for f in families if f["five_tuple"] == five), default=0)
        props = next((f["properties"] for f in families if f["id"] == family_id), [])
        families.append(
            {
                "five_tuple": five,
                "rank": first - 1,
                "id": "idv2Check/appendedFamily@" + five,
                "properties": sorted({*props, NEW_PROPERTY}),
                "key_sets": [],
                "datasets": [],
                "invariants": {},
            }
        )
    return index_taxonomy(dict(base, families=families))


def with_invariant(base: dict, *, family_id: str, prop: str, value: str) -> dict:
    families = []
    for f in base["families"]:
        f = dict(f)
        if f["id"] == family_id:
            f["invariants"] = {**f.get("invariants", {}), prop: value}
        families.append(f)
    return index_taxonomy(dict(base, families=families))


def renamed(obj, old: str, new: str):
    """`obj` with every string value equal to `old` replaced by `new`."""
    if isinstance(obj, dict):
        return {k: renamed(v, old, new) for k, v in obj.items()}
    if isinstance(obj, list):
        return [renamed(v, old, new) for v in obj]
    return new if obj == old else obj


def named_node(doc: dict) -> str:
    """A node the document names: a bound ref, else a slot property, else a node of the
    shape."""
    for s in doc["slots"]:
        b = s["binding"]
        if isinstance(b.get("ref"), str):
            return b["ref"]
        if b.get("refs"):
            return b["refs"][0]
    if doc["slots"]:
        return doc["slots"][0]["property"]
    shape = doc["shape"]
    return next(v for k, v in shape.items() if k != "kind" and isinstance(v, str))


def canonicalises_to(doc: dict, expected: dict, **kwargs) -> str:
    """Whether `doc` canonicalises to the bytes of `expected`."""
    try:
        out, _ = canonicalise(doc, **kwargs)
    except ERRORS:
        return "raised"
    return "same" if canonical_bytes(out) == canonical_bytes(expected) else "changed"


def same(doc: dict, **kwargs) -> str:
    return canonicalises_to(doc, doc, **kwargs)


def main(scratch: Path) -> None:
    docs, *_ = load_population(scratch)
    snapshot = load_import_snapshot()
    working = load_taxonomy()
    raw = {k: v for k, v in working.items() if k != "by_five"}

    imported: dict[str, tuple[dict, object]] = {}  # v1 id -> (v2 document, notes)
    not_imported = 0
    for sid, doc in docs.items():
        try:
            imported[sid] = import_v1(doc, snapshot=snapshot, taxonomy=working)
        except ERRORS:
            not_imported += 1
    canon: dict[bytes, tuple[dict, str]] = {}  # bytes -> (v2 document, first v1 id)
    for sid, (d2, _n) in imported.items():
        canon.setdefault(canonical_bytes(d2), (d2, sid))
    with_family = {b: v for b, v in canon.items() if "family" in v[0]}

    # 1. round trip
    trip = collections.Counter()
    for b, (d2, _) in canon.items():
        try:
            second, _ = canonicalise(d2)
            third, _ = canonicalise(second)
        except ERRORS:
            trip["raised"] += 1
            continue
        trip["second_pass_same_bytes"] += canonical_bytes(second) == b
        trip["third_pass_same_bytes"] += canonical_bytes(third) == b

    # 2. omitted and unbound read alike
    unbound_alike = collections.Counter()
    for d2, _ in with_family.values():
        fam = next(f for f in working["families"] if f["id"] == d2["family"])
        named = {s["property"] for s in d2["slots"]}
        extra = [
            {"property": p, "binding": {"state": "unbound"}}
            for p in fam["properties"]
            if p not in named
        ]
        if not extra:
            unbound_alike["no_unbound_property"] += 1
            continue
        stated = dict(d2, slots=d2["slots"] + extra)
        unbound_alike[canonicalises_to(stated, d2)] += 1

    # 3. to 5. taxonomy growth
    growth = collections.Counter()
    for d2, _ in with_family.values():
        five = five_key(d2["shape"])
        t_prop = grown(raw, five=five, family_id=d2["family"], prop=True, fam=False)
        t_fam = grown(raw, five=five, family_id=d2["family"], prop=False, fam=True)
        growth["property_appended:" + same(d2, taxonomy=t_prop)] += 1
        growth["family_appended:" + same(d2, taxonomy=t_fam)] += 1
    for d2, _ in canon.values():
        five = five_key(d2["shape"])
        if "family" in d2 or five is None or five in working["by_five"]:
            continue
        t_new = grown(raw, five=five, family_id=None, prop=False, fam=True)
        growth["five_tuple_appended:" + same(d2, taxonomy=t_new)] += 1

    # 6. alias rows
    alias = collections.Counter()
    for b, (d2, sid) in canon.items():
        node = named_node(d2)
        # a short later name, so a node near the grammar's length limit stays inside it
        later = LATER_PREFIX + hashlib.sha256(node.encode()).hexdigest()[:12]
        table = {later: node}
        alias["first_name_same:" + same(d2, aliases=table)] += 1
        alias[
            "later_name_same:" + canonicalises_to(renamed(d2, node, later), d2, aliases=table)
        ] += 1
        try:
            v1_later, _ = import_v1(
                renamed(docs[sid], node, later), snapshot=snapshot, aliases=table
            )
            v1_result = "same" if canonical_bytes(v1_later) == b else "changed"
        except ERRORS:
            v1_result = "raised"
        alias["v1_later_name_imported:" + v1_result] += 1
        alias["reversed_row_first_name:" + same(d2, aliases={node: later})] += 1

    try:
        check_aliases({"idv2Check/b": "idv2Check/a", "idv2Check/c": "idv2Check/b"})
        alias["chained_table_refused"] = 0
    except ValueError:
        alias["chained_table_refused"] = 1

    # 7. importer against the frozen snapshot and against a grown taxonomy
    importer = collections.Counter()
    for sid, (d2, notes) in imported.items():
        if notes.family is None:
            continue
        five = five_key(d2["shape"])
        b = canonical_bytes(d2)
        for label, prop, fam in (
            ("property_appended", True, False),
            ("family_appended", False, True),
        ):
            t = grown(raw, five=five, family_id=notes.family, prop=prop, fam=fam)
            for reader, snap in (("frozen_snapshot", snapshot), ("grown_taxonomy", t)):
                try:
                    out, _ = import_v1(docs[sid], snapshot=snap, taxonomy=t)
                    result = "same" if canonical_bytes(out) == b else "changed"
                except ERRORS:
                    result = "raised"
                importer[f"{label}:{reader}:{result}"] += 1

    # 8. an invariant appended to the family of a document that binds the value
    invariant = collections.Counter()
    for d2, _ in with_family.values():
        fam = next(f for f in working["families"] if f["id"] == d2["family"])
        prov = d2.get("facets", {}).get("provenance", {})
        pinned = {prov["ref"]} if isinstance(prov.get("ref"), str) else set(prov.get("refs", []))
        if not pinned & set(fam["datasets"]):
            continue
        slot = next(
            (
                s
                for s in d2["slots"]
                if s["binding"]["state"] in ("value", "exact")
                and isinstance(s["binding"].get("ref"), str)
            ),
            None,
        )
        if slot is None:
            continue
        t = with_invariant(
            raw, family_id=fam["id"], prop=slot["property"], value=slot["binding"]["ref"]
        )
        invariant[same(d2, taxonomy=t)] += 1

    results = {
        "population": {
            "distinct_v1_documents": len(docs),
            "imported": len(imported),
            "not_imported": not_imported,
            "distinct_canonical_documents": len(canon),
            "distinct_canonical_documents_with_family": len(with_family),
            "imported_v1_documents_with_family": sum(
                1 for _, n in imported.values() if n.family is not None
            ),
        },
        "round_trip": dict(trip),
        "omitted_and_unbound_read_alike": dict(unbound_alike),
        "taxonomy_growth": dict(sorted(growth.items())),
        "alias_row_added": dict(sorted(alias.items())),
        "importer_frozen_snapshot": dict(sorted(importer.items())),
        "invariant_appended": dict(invariant),
    }
    (HERE / "stability.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
