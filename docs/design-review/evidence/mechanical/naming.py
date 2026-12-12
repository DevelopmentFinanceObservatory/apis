import json, re, os, collections, csv
M = os.path.dirname(os.path.abspath(__file__))
o = json.load(open(f"{M}/openapi.json")); S = o["components"]["schemas"]
def case(n):
    if re.fullmatch(r"[a-z][a-z0-9]*", n): return "single"
    if re.fullmatch(r"[a-z][a-z0-9]*(_[a-z0-9]+)+", n): return "snake"
    if re.fullmatch(r"[a-z][a-z0-9]*([A-Z][a-z0-9]*)+", n): return "camel"
    if re.fullmatch(r"[A-Z][a-zA-Z0-9]*", n): return "Pascal"
    if "-" in n: return "kebab"
    if re.fullmatch(r"[A-Z0-9_]+", n): return "UPPER"
    if n.startswith("@") or ":" in n or "." in n: return "special"
    return "other"
out = []
pc = collections.Counter(); ex = collections.defaultdict(list)
mixed = []
for sn, sc in S.items():
    cs = collections.defaultdict(list)
    def collect(x):
        for k in x.get("properties", {}): cs[case(k)].append(k)
        for kk in ("allOf", "anyOf", "oneOf"):
            for sub in x.get(kk, []): collect(sub)
    collect(sc)
    for c, l in cs.items():
        pc[c] += len(l); ex[c] += [f"{sn}.{k}" for k in l]
    nonsingle = {c for c in cs if c != "single"}
    if len(nonsingle) > 1: mixed.append((sn, {c: l[:5] for c, l in cs.items() if c != "single"}))
    if "snake" in cs and "single" in cs and False: pass
out.append("## property name casing (across all component schemas)")
out.append(str(dict(pc)))
for c in ("camel", "kebab", "UPPER", "special", "other", "Pascal"): out.append(f"{c} examples: {ex[c][:25]}")
out.append(f"\n## schemas mixing casings: {len(mixed)}")
for sn, d in mixed: out.append(f"  {sn}: {d}")
# schema name styles
out.append("\n## schema names")
nm = collections.Counter("module-qualified(__)" if "__" in n else ("Pascal" if re.fullmatch(r"[A-Z][A-Za-z0-9]*", n) else "other") for n in S)
out.append(str(dict(nm)))
out.append("module-qualified: " + str([n for n in S if "__" in n]))
out.append("non-Pascal: " + str([n for n in S if "__" not in n and not re.fullmatch(r"[A-Z][A-Za-z0-9]*", n)]))
# duplicated stems
stems = collections.defaultdict(list)
for n in S: stems[n.split("__")[-1]].append(n)
out.append("same-stem different module (name collisions disambiguated by FastAPI): " + str({k: v for k, v in stems.items() if len(v) > 1}))
# params
pn = collections.defaultdict(list)
for p, item in o["paths"].items():
    for m, op in item.items():
        if m == "parameters": continue
        for prm in op.get("parameters", []) + item.get("parameters", []):
            pn[(prm["in"], prm["name"])].append(f"{m.upper()} {p}")
out.append("\n## parameters by (in,name): count")
for (i, n), l in sorted(pn.items(), key=lambda x: (x[0][0], -len(x[1]))): out.append(f"  {i:7} {n:28} {case(n):7} x{len(l)}  e.g. {l[0]}")
# path segments
seg = collections.Counter(); lits = collections.defaultdict(list)
for p in o["paths"]:
    for s in p.split("/"):
        if s and not s.startswith("{") : seg[s] += 1; lits[s].append(p)
out.append("\n## path literal segments")
for s, c in sorted(seg.items(), key=lambda x: -x[1]): out.append(f"  {s} x{c} [{case(s) if '-' not in s else 'kebab'}]")
pathvars = collections.Counter(re.findall(r"\{([^}]+)\}", " ".join(o["paths"])))
out.append("path variable names: " + str(dict(pathvars)))
# operationId
ops = [(op["operationId"], m, p) for p, it in o["paths"].items() for m, op in it.items() if m != "parameters"]
pat = collections.Counter()
for oid, m, p in ops:
    verb = oid.split("_")[1] if "_" in oid else oid
    pat[verb] += 1
out.append("\n## operationId second token (verb) counts: " + str(dict(pat.most_common())))
out.append("operationIds: all unique? " + str(len({a for a,_,_ in ops}) == len(ops)))
# method vs verb mismatch
mm = [(oid, m, p) for oid, m, p in ops if (m == "get" and oid.split("_")[1] in ("post", "put", "create", "revise", "replace", "delete", "refresh", "mint", "register", "resolve")) or (m in ("post", "put", "patch") and oid.split("_")[1] in ("get", "read", "list"))]
out.append("operationId verb vs method mismatches: " + str(mm))
# verbs in paths
verbs = ("resolve","refresh","publish","pin","check","search","register","render","snapshot","import","recipe","anchor","options","table","members","stated-scope","mint","table")
out.append("\n## action-like (verb/RPC) path segments: " + str(sorted({s for s in seg if s in verbs or s in ("resolve","refresh","publish","pin","check","search","register","render","snapshot","import","anchor","stated-scope")})))
out.append("POST non-resource endpoints: " + str([f"{m.upper()} {p}" for p, it in o["paths"].items() for m in it if m == "post"]))
# plural/singular collection names
out.append("\n## plural vs singular top-level resource segments per surface")
tops = collections.defaultdict(set)
for p in o["paths"]:
    parts = p.split("/")
    if len(parts) > 3: tops[parts[2]].add(parts[3])
for s, v in tops.items(): out.append(f"  {s}: {sorted(v)}")
# id naming
idn = {k: v for k, v in collections.Counter(n for (i, n) in pn if True).items()}
idprops = collections.defaultdict(list)
for sn, sc in S.items():
    for k in sc.get("properties", {}):
        if re.search(r"(^|_)(id|ids|dcid|key|slug|digest|uri|urn|version|revision)$", k, re.I) or k in ("id", "dcid", "spec_id"): idprops[k].append(sn)
out.append("\n## identifier-like property names (count of schemas)")
for k, v in sorted(idprops.items(), key=lambda x: -len(x[1])): out.append(f"  {k}: {len(v)} schemas e.g. {v[:3]}")
# pagination-like
out.append("\n## pagination-like parameters/properties")
pg = re.compile(r"(page|limit|offset|cursor|next|prev|size|count|top|skip|max_|per_|token|after|before)", re.I)
for (i, n), l in sorted(pn.items()):
    if pg.search(n): out.append(f"  param {i} {n} x{len(l)}: {l[:4]}")
pgprops = collections.defaultdict(list)
for sn, sc in S.items():
    for k in sc.get("properties", {}):
        if pg.search(k) and not re.search(r"(accounting|county|account|country|contact|discount)", k): pgprops[k].append(sn)
for k, v in sorted(pgprops.items(), key=lambda x: -len(x[1])): out.append(f"  prop {k}: {len(v)} schemas e.g. {v[:4]}")
# error/status codes by route
open(f"{M}/naming-findings.txt", "w").write("\n".join(out))
print("\n".join(out))
