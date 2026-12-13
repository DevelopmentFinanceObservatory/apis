"""Experiment E1: run the identity version 2 prototype over the population and report.

Inputs (built by the two harvesters, kept in the scratch directory):
- json_docs.jsonl from harvest_json.py (vectors and JSON fixtures),
- py_docs.jsonl.* from harvest_plugin.py (documents the apis code hashed or
  canonicalised while a focused test selection ran).

Outputs beside this script: results.json (summary numbers), population_summary.csv
(documents by origin and family source), merges_testable_and_crossing.json (merges the
data check could test, and graph-walk merges whose unbound sets cross). The full
population.csv and merges.json go to the scratch directory.

The data check of a merge reads the dev code index fixture with the repository's own
`code_index.members` functions: for each old document, its served (canonical) form, the
family the index elects, and the antichain-minimal member StatVars. Two old ids whose
members and elected provenance are equal select the same rows on that release. A document
whose membership the index does not decide is left to the graph walk and is marked
`graph_walk`, not testable here.

Run (from /home/user/apis):
  uv run python docs/design-review/experiments/identity-v2/run_experiment.py SCRATCH
"""

from __future__ import annotations

import collections
import csv
import glob
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APIS = Path("/home/user/apis")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(APIS / "tests" / "code_index"))

from dfo_spec_kit import identity as spec1  # noqa: E402
from idv2 import (  # noqa: E402
    FamilyUndecided,
    five_key,
    import_v1,
    index_taxonomy,
    load_taxonomy,
    v2_id_of,
    v2_identity,
)


def origin_group(origin: str) -> str:
    parts = origin.split("/")
    if parts[0] == "spec-kit" and parts[1] == "vectors":
        return "spec-kit vectors"
    if parts[0] == "apis-pytest":
        return "apis tests (runtime)"
    if parts[0] == "apis":
        return "apis " + "/".join(parts[1:3])
    if parts[0] == "ai":
        return "ai " + "/".join(parts[1:3])
    return " ".join(parts[:2])


def load_population(scratch: Path):
    """Distinct version 1 documents keyed by their spec1 id, with origins."""
    docs: dict[str, dict] = {}
    origins: dict[str, set] = collections.defaultdict(set)
    kinds: dict[str, set] = collections.defaultdict(set)
    vector_names: dict[str, list] = collections.defaultdict(list)
    negative = []
    refused = collections.Counter()

    def add(doc, origin, kind):
        try:
            proj = spec1.build_projection(doc)
        except spec1.IdentityError as exc:
            refused[(kind, exc.category if hasattr(exc, "category") else "refused")] += 1
            return None
        sid = spec1.mint_spec_id(spec1.canonicalize(proj))
        docs.setdefault(sid, proj)
        origins[sid].add(origin)
        kinds[sid].add(kind)
        return sid

    with open(scratch / "json_docs.jsonl") as fh:
        json_records = [json.loads(line) for line in fh]
    for rec in json_records:
        doc = rec["document"]
        if doc is None and rec.get("input_bytes") is not None:
            raw = rec["input_bytes"]
            try:
                doc = spec1.parse_identity_bytes(
                    bytes.fromhex(raw)
                    if all(c in "0123456789abcdef" for c in raw)
                    else raw.encode()
                )
            except spec1.IdentityError:
                doc = None
        if rec["kind"] == "vector_negative":
            negative.append((rec["origin"], doc, rec.get("failure_category")))
            continue
        if doc is None:
            continue
        sid = add(doc, rec["origin"], rec["kind"])
        if rec["kind"] == "vector_positive":
            name = Path(rec["origin"]).stem
            vector_names[sid].append(name)
            if sid != rec["published_spec_id"]:
                raise SystemExit(f"installed kit disagrees with vector {name}")

    canon_records = []
    for path in sorted(glob.glob(str(scratch / "py_docs.jsonl.*"))):
        with open(path) as fh:
            for line in fh:
                rec = json.loads(line)
                test = rec.get("test") or "?"
                origin = "apis-pytest/" + test.split("::")[0]
                if rec["hook"] == "canonical_identity":
                    canon_records.append(rec)
                doc = rec.get("document")
                if isinstance(doc, dict) and doc.get("identity_version") == "spec1":
                    add(doc, origin, "test_runtime")
                if rec["hook"] == "canonical_identity" and isinstance(rec.get("canonical"), dict):
                    add(rec["canonical"], origin, "test_runtime")
    return docs, origins, kinds, vector_names, negative, refused, canon_records


def load_index():
    from support import INDEX_FIXTURE
    from support import load_index as _load

    return _load(INDEX_FIXTURE)


def members_on_index(index, doc):
    """(status, provenance, frozenset of member dcids) for `doc` on `index`."""
    from code_index import members as m

    try:
        served = m.canonical_identity(index, doc)
        query = m.identity_family_query(index, served)
        fam = m.index_family(index, query)
    except Exception as exc:
        return f"refused:{type(exc).__name__}", None, None
    if fam is None:
        return "graph_walk", None, None
    rows = m.antichain_minimal_rows(index, fam.rows)
    return "index", fam.provenance, frozenset(r.dcid for r in rows)


def diff_kind(a: dict, b: dict) -> list[str]:
    out = []
    for key in sorted(set(a) | set(b)):
        if key == "slots":
            sa = {s["property"]: s["binding"] for s in a.get("slots", [])}
            sb = {s["property"]: s["binding"] for s in b.get("slots", [])}
            bound_a = {p: v for p, v in sa.items() if v["state"] != "unbound"}
            bound_b = {p: v for p, v in sb.items() if v["state"] != "unbound"}
            if set(sa) - set(bound_a) != set(sb) - set(bound_b):
                out.append("unbound_slot_set")
            if bound_a != bound_b:
                out.append("bound_slots")
        elif a.get(key) != b.get(key):
            out.append(key)
    return out


def main(scratch: Path) -> None:
    docs, origins, kinds, vector_names, negative, refused, canon = load_population(scratch)
    index = load_index()

    # version 2 over every distinct document
    new_of: dict[str, str | None] = {}
    notes_of: dict[str, object] = {}
    undecided: dict[str, str] = {}
    for sid, doc in docs.items():
        try:
            d2, notes = v2_identity(doc)
            new_of[sid] = v2_id_of(d2)
            notes_of[sid] = notes
        except FamilyUndecided as exc:
            new_of[sid] = None
            undecided[sid] = str(exc)
        except spec1.IdentityError as exc:
            new_of[sid] = None
            undecided[sid] = f"refused: {exc}"

    # negative vectors must stay refused
    neg_accepted = []
    for origin, doc, _cat in negative:
        if doc is None:
            continue
        try:
            v2_identity(doc)
            neg_accepted.append(origin)
        except (spec1.IdentityError, FamilyUndecided):
            pass

    groups: dict[str, list[str]] = collections.defaultdict(list)
    for sid, nid in new_of.items():
        if nid is not None:
            groups[nid].append(sid)
    merges = {nid: olds for nid, olds in groups.items() if len(olds) > 1}

    # data check of each merge on the dev code index
    member_cache: dict[str, tuple] = {}

    def mem(sid):
        if sid not in member_cache:
            member_cache[sid] = members_on_index(index, docs[sid])
        return member_cache[sid]

    merge_out = []
    verdicts = collections.Counter()
    relations = collections.Counter()
    diff_counter = collections.Counter()
    for nid, olds in sorted(merges.items(), key=lambda kv: -len(kv[1])):
        base = olds[0]
        diffs = sorted({d for o in olds[1:] for d in diff_kind(docs[base], docs[o])})
        for d in diffs:
            diff_counter[d] += 1
        checks = {o: mem(o) for o in olds}
        statuses = {c[0] for c in checks.values()}
        if statuses == {"index"}:
            sigs = {(c[1], c[2]) for c in checks.values()}
            verdict = "same_rows_on_fixture_release" if len(sigs) == 1 else "different_rows"
        elif "index" in statuses:
            verdict = "mixed_index_and_graph_walk"
        else:
            verdict = "graph_walk_not_testable_here"
        verdicts[verdict] += 1
        unbound_sets = [
            frozenset(
                sl["property"] for sl in docs[o]["slots"] if sl["binding"]["state"] == "unbound"
            )
            for o in olds
        ]
        nested = all(a <= b or b <= a for a in unbound_sets for b in unbound_sets)
        relation = "nested" if nested else "crossing"
        relations[(verdict, relation)] += 1
        merge_out.append(
            {
                "new_id": nid,
                "old_ids": olds,
                "vectors": {o: vector_names.get(o, []) for o in olds if vector_names.get(o)},
                "differences": diffs,
                "measure": docs[base]["shape"].get("measured_property")
                or docs[base]["shape"].get("id"),
                "family_source": notes_of[base].family_source,
                "data_check": verdict,
                "unbound_sets_relation": relation,
                "unbound_sets": [sorted(u) for u in unbound_sets],
                "members": {
                    o: {
                        "status": c[0],
                        "provenance": c[1],
                        "member_count": None if c[2] is None else len(c[2]),
                        "members_sample": None if c[2] is None else sorted(c[2])[:5],
                    }
                    for o, c in checks.items()
                },
                "origins": {o: sorted(origins[o])[:4] for o in olds},
            }
        )

    # Release dependence of today's served id: canonical_identity on the dev index
    from code_index import members as cim

    served_changed = []
    for sid, doc in docs.items():
        try:
            served = cim.canonical_identity(index, doc)
        except Exception:
            continue
        if served is not doc and served != doc:
            served_changed.append(sid)

    # Does the unbound slot set carry data today? For each document the index decides
    # and the taxonomy places, compare its members with (B) every family property left
    # unbound, the reading a fixed taxonomy gives, (C) no unbound slot at all, and (D) the
    # version 2 document read back.
    sens = collections.Counter()
    sens_examples = []
    for sid, doc in docs.items():
        n = notes_of.get(sid)
        if n is None or n.family is None or doc["shape"].get("kind") != "statvar_schema":
            continue
        a = mem(sid)
        if a[0] != "index":
            sens["v1_not_index_decided"] += 1
            continue
        fam = next(
            f
            for f in json.loads((HERE / "taxonomy.json").read_text())["families"]
            if f["id"] == n.family
        )
        bound = [s for s in doc["slots"] if s["binding"]["state"] != "unbound"]
        bound_props = {s["property"] for s in bound}
        full = dict(
            doc,
            slots=bound
            + [
                {"property": p, "binding": {"state": "unbound"}}
                for p in fam["properties"]
                if p not in bound_props
            ],
        )
        none = dict(doc, slots=bound)
        # (D) the version 2 reading: its bound slots, `absent` left out, every other
        # family property unbound, the version 1 grammar spelling it for today's code
        v2doc, _n = v2_identity(doc)
        v2_bound = [s for s in v2doc["slots"] if s["binding"]["state"] != "absent"]
        v2_absent = {s["property"] for s in v2doc["slots"] if s["binding"]["state"] == "absent"}
        v2_props = {s["property"] for s in v2_bound}
        reading = {k: v for k, v in v2doc.items() if k != "family"}
        reading["identity_version"] = "spec1"
        reading["slots"] = v2_bound + [
            {"property": p, "binding": {"state": "unbound"}}
            for p in fam["properties"]
            if p not in v2_props and p not in v2_absent
        ]
        d = members_on_index(index, reading)
        same_d = d[0] == "index" and (d[1], d[2]) == (a[1], a[2])
        sens[f"v2_reading_{'same' if same_d else 'differs'}"] += 1
        b = members_on_index(index, full)
        c = members_on_index(index, none)
        same_b = b[0] == "index" and (b[1], b[2]) == (a[1], a[2])
        same_c = c[0] == "index" and (c[1], c[2]) == (a[1], a[2])
        sens[f"taxonomy_reading_{'same' if same_b else 'differs'}"] += 1
        sens[f"no_unbound_reading_{'same' if same_c else 'differs'}"] += 1
        if not same_b and len(sens_examples) < 8:
            sens_examples.append(
                {
                    "v1_id": sid,
                    "measure": doc["shape"].get("measured_property"),
                    "unbound_v1": sorted(
                        p["property"] for p in doc["slots"] if p["binding"]["state"] == "unbound"
                    ),
                    "v1": [a[1], None if a[2] is None else len(a[2])],
                    "taxonomy_reading": [b[0], b[1], None if b[2] is None else len(b[2])],
                }
            )

    # Alias claim: node ids the population binds, in two recorded code-index snapshots
    dev_codes = collections.defaultdict(set)
    for row in json.loads(
        gzip.decompress((APIS / "tests/fixtures/code_index/index.json.gz").read_bytes())
    )["codes"]:
        dev_codes[row["code_system"]].add(row["dcid"])
    prod = json.loads((APIS / "tests/fixtures/code_index/production_codes.json").read_text())
    prod_codes = {cs: set(v) for cs, v in prod["codes"].items()}
    shared_systems = sorted(set(dev_codes) & set(prod_codes))
    dev_all = set().union(*(dev_codes[c] for c in shared_systems))
    prod_all = set().union(*(prod_codes[c] for c in shared_systems))
    used = collections.Counter()
    for doc in docs.values():
        refs = set()
        for sl in doc["slots"]:
            b = sl["binding"]
            refs.update([b["ref"]] if isinstance(b.get("ref"), str) else b.get("refs", []))
        used.update(refs)
    in_scope = {r for r in used if r in dev_all or r in prod_all}
    alias = {
        "snapshots": {
            "dev_code_index": "tests/fixtures/code_index/index.json.gz, exported 2026-10-13",
            "production_code_index": "tests/fixtures/code_index/production_codes.json, "
            + prod["release"]["read_timestamp"],
        },
        "code_systems_in_both": shared_systems,
        "ids_in_dev_not_prod": len(dev_all - prod_all),
        "ids_in_prod_not_dev": len(prod_all - dev_all),
        "population_ref_ids_in_scope": len(in_scope),
        "population_ref_ids_in_both": len(in_scope & dev_all & prod_all),
        "population_ref_ids_dev_only": sorted(in_scope - prod_all),
        "population_ref_ids_prod_only": sorted(in_scope - dev_all),
        "definitions_binding_a_dev_only_id": sum(
            1
            for doc in docs.values()
            if any(
                (sl["binding"].get("ref") in (dev_all - prod_all))
                or set(sl["binding"].get("refs", [])) & (dev_all - prod_all)
                for sl in doc["slots"]
            )
        ),
    }

    # vectors: old to new cardinality
    vec_sids = [s for s in docs if "vector_positive" in kinds[s]]
    vec_new = {s: new_of[s] for s in vec_sids}
    vec_merges = {
        nid: [s for s in olds if s in vec_new]
        for nid, olds in merges.items()
        if len([s for s in olds if s in vec_new]) > 1
    }

    # The vectors again, with the one family the vector suite itself describes
    # (DevelopmentFinancePurpose and DevelopmentFinanceScheme on developmentFinanceFlow),
    # as published version 2 vectors would carry it in a test taxonomy.
    suite_key = "|developmentFinanceFlow|||"
    suite_family = {
        "five_tuple": suite_key,
        "rank": 0,
        "id": "vector-suite@" + suite_key,
        "properties": sorted(
            {
                sl["property"]
                for sid in vec_sids
                for sl in docs[sid]["slots"]
                if five_key(docs[sid]["shape"]) == suite_key
            }
        ),
        "key_sets": [],
        "datasets": [],
        "invariants": {},
    }
    suite_tax = index_taxonomy(
        dict(load_taxonomy(), families=[*load_taxonomy()["families"], suite_family])
    )
    suite_new = {}
    for sid in vec_sids:
        try:
            suite_doc, _ = import_v1(docs[sid], snapshot=suite_tax, taxonomy=suite_tax)
            suite_new[sid] = v2_id_of(suite_doc)
        except (FamilyUndecided, spec1.IdentityError):
            suite_new[sid] = None
    suite_groups = collections.defaultdict(list)
    for sid, nid in suite_new.items():
        suite_groups[nid].append(sid)
    suite_merges = {n: o for n, o in suite_groups.items() if len(o) > 1}

    # canonical_identity: how often the release rewrote a document in tests
    canon_changed = sum(1 for r in canon if r.get("changed"))

    # skew of the population
    def group_of(sid):
        return sorted({origin_group(o) for o in origins[sid]})

    by_group = collections.Counter(g for s in docs for g in group_of(s))
    by_measure = collections.Counter(
        docs[s]["shape"].get("measured_property") or "stat_var:" + str(docs[s]["shape"].get("id"))
        for s in docs
    )
    in_tax = collections.Counter(
        "pinned_stat_var"
        if docs[s]["shape"].get("kind") == "stat_var"
        else (
            "in_taxonomy"
            if notes_of.get(s) and notes_of[s].family_source not in (None, "not_in_taxonomy")
            else ("undecided" if s in undecided else "not_in_taxonomy")
        )
        for s in docs
    )
    unbound_hist = collections.Counter(
        sum(1 for sl in docs[s]["slots"] if sl["binding"]["state"] == "unbound") for s in docs
    )
    fam_src = collections.Counter(notes_of[s].family_source for s in docs if s in notes_of)
    with_unbound = sum(
        1 for s in docs if any(sl["binding"]["state"] == "unbound" for sl in docs[s]["slots"])
    )
    invariant_drops = sum(1 for n in notes_of.values() if n.dropped_invariant)
    absent_docs = sum(1 for n in notes_of.values() if n.absent)
    family_stated = sum(1 for n in notes_of.values() if n.family)
    synthetic_measures = {"measuredProp", "MP", "testMeasuredProperty", "developmentFinanceFlow"}

    def synthetic(doc):
        props = [sl["property"] for sl in doc["slots"]]
        return doc["shape"].get("measured_property") in synthetic_measures or any(
            p.startswith(("test/", "prop/")) for p in props
        )

    classes = collections.Counter()
    for sid, doc in docs.items():
        n = notes_of.get(sid)
        if sid in undecided:
            classes["needs_graph:keys_outside_code_taxonomy"] += 1
        elif n.family_source == "pinned_stat_var":
            classes["computable:pinned_stat_var"] += 1
        elif n.family_source == "not_in_taxonomy":
            classes[
                "needs_graph:five_tuple_not_in_code_taxonomy"
                + (":synthetic_test_shape" if synthetic(doc) else ":data_commons_shape")
            ] += 1
        else:
            classes["computable:family_from_taxonomy" + (":with_absent" if n.absent else "")] += 1
    outside = sum(1 for n in notes_of.values() if n.outside_taxonomy)

    results = {
        "population": {
            "distinct_v1_documents": len(docs),
            "by_origin_group": dict(by_group.most_common()),
            "positive_vectors_distinct_v1_ids": len(vec_sids),
            "negative_vectors": len(negative),
            "taxonomy_position": dict(in_tax),
            "family_source": dict(fam_src),
            "documents_with_unbound_slots": with_unbound,
            "unbound_slots_per_document": dict(sorted(unbound_hist.items())),
            "top_measures": dict(by_measure.most_common(15)),
            "refused_while_harvesting": {f"{k[0]}:{k[1]}": v for k, v in refused.items()},
        },
        "mapping": {
            "mapped": sum(1 for v in new_of.values() if v is not None),
            "not_mapped": len(undecided),
            "not_mapped_reasons": dict(
                collections.Counter(
                    r.split(":")[0]
                    if r.startswith("refused")
                    else (
                        "keys_in_no_family"
                        if "no single" in r
                        else ("keys_fit_two_families" if "fit" in r else r)
                    )
                    for r in undecided.values()
                )
            ),
            "distinct_v2_ids": len(groups),
            "merge_groups": len(merges),
            "old_ids_in_merges": sum(len(v) for v in merges.values()),
            "merge_differences": dict(diff_counter),
            "merge_data_check": dict(verdicts),
            "merge_unbound_relation": {f"{k[0]}:{k[1]}": v for k, v in relations.items()},
            "invariant_bindings_dropped": invariant_drops,
            "documents_given_absent_slots": absent_docs,
            "documents_stating_family": family_stated,
            "criterion_a_classes": dict(sorted(classes.items())),
            "documents_with_unbound_properties_outside_their_family": outside,
        },
        "vectors": {
            "positive_vectors": sum(len(v) for v in vector_names.values()),
            "positive_distinct_v1_ids": len(vec_sids),
            "mapped_to_one_v2_id": sum(1 for v in vec_new.values() if v is not None),
            "mapped_to_none": sum(1 for v in vec_new.values() if v is None),
            "distinct_v2_ids": len({v for v in vec_new.values() if v}),
            "merges": {nid: {s: vector_names[s] for s in olds} for nid, olds in vec_merges.items()},
            "with_vector_suite_family": {
                "distinct_v2_ids": len({v for v in suite_new.values() if v}),
                "mapped_to_none": sum(1 for v in suite_new.values() if v is None),
                "merges": {n: {s_: vector_names[s_] for s_ in o} for n, o in suite_merges.items()},
            },
            "negative_vectors_refused_by_v2": len(negative) - len(neg_accepted),
            "negative_vectors_accepted_by_v2": neg_accepted,
        },
        "alias_claim": alias,
        "served_id_differs_on_dev_index": {
            "documents": len(served_changed),
            "examples": served_changed[:5],
        },
        "unbound_sensitivity_on_dev_index": dict(sens),
        "unbound_sensitivity_examples": sens_examples,
        "canonical_identity_in_tests": {
            "calls": len(canon),
            "calls_that_changed_the_document": canon_changed,
            "distinct_documents_changed": len(
                {json.dumps(r["document"], sort_keys=True) for r in canon if r.get("changed")}
            ),
        },
        "undecided_examples": dict(list(undecided.items())[:10]),
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (scratch / "merges.json").write_text(json.dumps(merge_out, indent=1) + "\n")
    kept = [
        g
        for g in merge_out
        if g["data_check"] != "graph_walk_not_testable_here"
        or g["unbound_sets_relation"] == "crossing"
    ]
    for g in kept:
        g["origins"] = {o: v[:2] for o, v in g["origins"].items()}
    (HERE / "merges_testable_and_crossing.json").write_text(json.dumps(kept, indent=1) + "\n")
    summary = collections.Counter()
    for sid in docs:
        n = notes_of.get(sid)
        cls = "not_mapped" if sid in undecided else n.family_source
        for g in group_of(sid):
            summary[(g, cls)] += 1
    with open(HERE / "population_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["origin_group", "family_source_or_not_mapped", "distinct_v1_documents"])
        for (g, cls), k in sorted(summary.items()):
            w.writerow([g, cls, k])
    with open(scratch / "population.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "v1_id",
                "v2_id",
                "origin_groups",
                "shape_kind",
                "measure",
                "five_tuple",
                "family_source",
                "family",
                "unbound_dropped",
                "bound_slots",
                "not_mapped_reason",
            ]
        )
        for s, doc in sorted(docs.items()):
            n = notes_of.get(s)
            w.writerow(
                [
                    s,
                    new_of[s] or "",
                    ";".join(group_of(s)),
                    doc["shape"].get("kind"),
                    doc["shape"].get("measured_property") or doc["shape"].get("id"),
                    five_key(doc["shape"]) or "",
                    n.family_source if n else "",
                    (n.family or "") if n else "",
                    len(n.dropped_unbound) if n else "",
                    sum(1 for sl in doc["slots"] if sl["binding"]["state"] != "unbound"),
                    undecided.get(s, ""),
                ]
            )
    print(json.dumps(results, indent=1)[:6000])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
