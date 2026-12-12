import json, csv, re, collections, sys, os
M = os.path.dirname(os.path.abspath(__file__))
o = json.load(open(f"{M}/openapi.json"))
rows = json.load(open(f"{M}/app_routes.json"))
S = o["components"]["schemas"]
def surf(p):
    m = re.match(r"/api/([^/]+)", p)
    return m.group(1) if m else "platform"
def ref(n): return n.split("/")[-1]
def refs(node, acc=None):
    acc = set() if acc is None else acc
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "$ref" and isinstance(v, str): acc.add(ref(v))
            else: refs(v, acc)
    elif isinstance(node, list):
        for v in node: refs(v, acc)
    return acc
def closure(names):
    seen = set(); st = list(names)
    while st:
        n = st.pop()
        if n in seen or n not in S: continue
        seen.add(n); st.extend(refs(S[n]))
    return seen
csvrows = []; surf_schemas = collections.defaultdict(set); resp_roots = {}
for p, item in o["paths"].items():
    for m, op in item.items():
        if m == "parameters": continue
        rb = op.get("requestBody", {})
        req = sorted({ref(r) for r in refs(rb)}) if rb else []
        reqct = sorted({ct for ct in rb.get("content", {})}) if rb else []
        resp = op.get("responses", {})
        ok = sorted(c for c in resp if c[0] in "23")
        err = sorted(c for c in resp if c[0] in "45" or c == "default")
        rsch = sorted({ref(r) for c in ok for r in refs(resp[c])})
        s = surf(p)
        surf_schemas[s] |= closure(set(req) | set(rsch) | {ref(r) for c in err for r in refs(resp[c])})
        resp_roots[(s, m, p)] = rsch
        pnames = [x.get("name") for x in op.get("parameters", [])] + [x.get("name") for x in item.get("parameters", [])]
        csvrows.append(dict(surface=s, method=m.upper(), path=p, operationId=op.get("operationId"),
            tags="|".join(op.get("tags", [])), request_schema="|".join(req), request_content_types="|".join(reqct),
            success_statuses="|".join(ok), error_statuses="|".join(err), success_response_schemas="|".join(rsch),
            parameters="|".join(map(str, pnames)), deprecated=bool(op.get("deprecated", False)), in_schema=True))
inschema = {(r["path"], mm) for r in csvrows for mm in [r["method"]]}
for r in rows:
    if r["include_in_schema"] is False:
        for mm in r["methods"]:
            csvrows.append(dict(surface=surf(r["path"]) if r["path"].startswith("/api/") else "platform", method=mm, path=r["path"],
              operationId=r.get("operation_id") or r.get("name") or "", tags="|".join(r.get("tags", [])), request_schema="", request_content_types="",
              success_statuses="", error_statuses="", success_response_schemas="", parameters="", deprecated=bool(r.get("deprecated")), in_schema=False))
with open(f"{M}/routes.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(csvrows[0])); w.writeheader(); w.writerows(csvrows)
# schema stats
def props(sc):
    n = len(sc.get("properties", {}))
    for k in ("allOf", "anyOf", "oneOf"):
        for sub in sc.get(k, []):
            if "$ref" not in sub: n += props(sub)
    return n
def depth(name, stack=()):
    if name in stack or name not in S: return 0
    sc = S[name]; best = 0
    for r in refs(sc):
        best = max(best, 1 + depth(r, stack + (name,)))
    return best
owner = collections.defaultdict(set)
for s, names in surf_schemas.items():
    for n in names: owner[n].add(s)
sch = [(n, props(S[n]), depth(n), sorted(owner.get(n, []))) for n in S]
with open(f"{M}/schemas.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["schema", "property_count", "max_ref_depth", "surfaces"])
    for n, p, d, ss in sorted(sch, key=lambda x: -x[1]): w.writerow([n, p, d, "|".join(ss)])
out = {}
out["paths"] = len(o["paths"]); out["operations"] = sum(1 for r in csvrows if r["in_schema"])
out["ops_per_surface"] = collections.Counter(r["surface"] for r in csvrows if r["in_schema"])
out["excluded_routes_per_surface"] = collections.Counter(r["surface"] for r in csvrows if not r["in_schema"])
out["schemas_total"] = len(S)
out["schemas_reachable_per_surface"] = {k: len(v) for k, v in surf_schemas.items()}
sole = collections.Counter(next(iter(v)) if len(v) == 1 else ("shared" if v else "unreachable") for v in (owner.get(n, set()) for n in S))
out["schemas_by_owner"] = sole
out["deprecated_ops"] = sum(1 for r in csvrows if r["deprecated"] is True)
out["top20_schemas_by_props"] = [(n, p, d) for n, p, d, _ in sorted(sch, key=lambda x: -x[1])[:20]]
out["top10_depth"] = [(n, p, d) for n, p, d, _ in sorted(sch, key=lambda x: -x[2])[:10]]
# depth of response roots
rd = sorted(((max([depth(n) for n in v] or [0]), s, m, p) for (s, m, p), v in resp_roots.items()), reverse=True)[:12]
out["deepest_response_roots"] = rd
print(json.dumps(out, indent=1, default=lambda x: dict(x)))
json.dump(out, open(f"{M}/openapi_stats.json", "w"), indent=1, default=lambda x: dict(x))
