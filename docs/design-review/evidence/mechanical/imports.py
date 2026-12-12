import ast, os, csv, collections, json, sys
R = "/home/user/apis"; M = os.path.dirname(os.path.abspath(__file__))
roots = {}  # package name -> (dir, origin)
for d in sorted(os.listdir(f"{R}/src")):
    if os.path.isdir(f"{R}/src/{d}") and not d.startswith((".", "__")): roots[d] = (f"{R}/src/{d}", "src")
for pk in sorted(os.listdir(f"{R}/packages")):
    sd = f"{R}/packages/{pk}/src"
    if os.path.isdir(sd):
        for d in sorted(os.listdir(sd)):
            if os.path.isdir(f"{sd}/{d}") and not d.startswith((".", "__")): roots[d] = (f"{sd}/{d}", f"packages/{pk}")
pkgs = set(roots)
files = []  # (pkg, modname, path)
for p, (d, _) in roots.items():
    for dp, dn, fn in os.walk(d):
        dn[:] = [x for x in dn if x != "__pycache__"]
        for f in fn:
            if f.endswith(".py"):
                path = os.path.join(dp, f)
                rel = os.path.relpath(path, os.path.dirname(d))[:-3].replace(os.sep, ".")
                if rel.endswith(".__init__"): rel = rel[:-9]
                files.append((p, rel, path))
modset = {m for _, m, _ in files}
edges = collections.Counter(); kinds = collections.defaultdict(collections.Counter); mod_edges = collections.Counter(); mod_top = collections.Counter()
class V(ast.NodeVisitor):
    def __init__(s, pkg, mod, ispkg): s.pkg, s.mod, s.ispkg = pkg, mod, ispkg; s.tc = 0; s.fn = 0; s.out = []
    def visit_If(s, n):
        t = n.test; is_tc = (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING")
        if is_tc:
            s.tc += 1
            for b in n.body: s.visit(b)
            s.tc -= 1
            for b in n.orelse: s.visit(b)
        else: s.generic_visit(n)
    def _f(s, n): s.fn += 1; s.generic_visit(n); s.fn -= 1
    visit_FunctionDef = visit_AsyncFunctionDef = _f
    def kind(s): return "type_checking" if s.tc else ("lazy" if s.fn else "top")
    def visit_Import(s, n):
        for a in n.names: s.out.append((a.name, s.kind()))
    def visit_ImportFrom(s, n):
        if n.level:
            parts = s.mod.split("."); base = parts if s.ispkg else parts[:-1]
            base = base[: len(base) - (n.level - 1)]
            name = ".".join(base + ([n.module] if n.module else []))
        else: name = n.module or ""
        if not name: return
        s.out.append((name, s.kind()))
        for a in n.names: s.out.append((name + "." + a.name, s.kind()))
for pkg, mod, path in files:
    try: tree = ast.parse(open(path, encoding="utf-8").read())
    except SyntaxError as e: print("syntax", path, e); continue
    v = V(pkg, mod, path.endswith("__init__.py")); v.visit(tree)
    seen = set()
    for name, k in v.out:
        top = name.split(".")[0]
        if top in pkgs and top != pkg:
            # resolve to module if possible (for module-level)
            tgt = name if name in modset else ".".join(name.split(".")[:-1]) if ".".join(name.split(".")[:-1]) in modset else top
            key = (pkg, top, k, mod, tgt)
            if (mod, top, name.split(".")[0], tgt, k) in seen: continue
            seen.add((mod, top, name.split(".")[0], tgt, k))
            edges[(pkg, top, k)] += 1
        if top == pkg or top in pkgs:
            tgt = name if name in modset else (".".join(name.split(".")[:-1]) if ".".join(name.split(".")[:-1]) in modset else None)
            if tgt and tgt != mod:
                mod_edges[(mod, tgt)] += 1
                if k == 'top': mod_top[(mod, tgt)] += 1
# imports.csv
agg = collections.defaultdict(lambda: collections.Counter())
for (a, b, k), c in edges.items(): agg[(a, b)][k] += c
with open(f"{M}/imports.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["from_pkg", "from_origin", "to_pkg", "to_origin", "total", "top_level", "lazy_in_function", "type_checking_only"])
    for (a, b), c in sorted(agg.items(), key=lambda x: (x[0][0], -sum(x[1].values()))):
        w.writerow([a, roots[a][1], b, roots[b][1], sum(c.values()), c["top"], c["lazy"], c["type_checking"]])
# graph + cycles (use all edges and top/lazy)
def cycles(edge_filter):
    g = collections.defaultdict(set)
    for (a, b), c in agg.items():
        if edge_filter(c): g[a].add(b)
    idx = {}; low = {}; st = []; on = set(); res = []; i = [0]
    sys.setrecursionlimit(10000)
    def sc(v):
        idx[v] = low[v] = i[0]; i[0] += 1; st.append(v); on.add(v)
        for w in g[v]:
            if w not in idx: sc(w); low[v] = min(low[v], low[w])
            elif w in on: low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            comp = []
            while True:
                w = st.pop(); on.discard(w); comp.append(w)
                if w == v: break
            if len(comp) > 1: res.append(sorted(comp))
    for v in list(g) + [x for x in pkgs if x not in g]:
        if v not in idx: sc(v)
    return res
out = {}
out["packages"] = {p: roots[p][1] for p in sorted(pkgs)}
out["sccs_all_imports"] = cycles(lambda c: True)
out["sccs_top_level_only"] = cycles(lambda c: c["top"] > 0)
out["sccs_excluding_type_checking"] = cycles(lambda c: c["top"] + c["lazy"] > 0)
surfaces = ["search", "datasets_api", "graph_api", "presentation_api", "skills_api"]
out["surface_to_surface"] = [(a, b, dict(agg[(a, b)])) for a in surfaces for b in surfaces if a != b and (a, b) in agg]
out["packages_importing_src"] = [(a, b, dict(c)) for (a, b), c in agg.items() if roots[a][1].startswith("packages") and roots[b][1] == "src"]
# who imports each surface
out["importers_of_each_src_pkg"] = {b: {a: dict(c) for (a, bb), c in agg.items() if bb == b} for b in pkgs if roots[b][1] == "src"}
# fan-in/out per package
fin = collections.Counter(); fout = collections.Counter()
for (a, b), c in agg.items(): fout[a] += 1; fin[b] += 1
out["pkg_fan_in"] = dict(fin.most_common()); out["pkg_fan_out"] = dict(fout.most_common())
json.dump(out, open(f"{M}/import_graph_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
# module-level pass
def mpass(prefixes, name):
    sel = {m for m in modset if any(m == p or m.startswith(p + ".") for p in prefixes)}
    inn = collections.Counter(); outc = collections.Counter(); inw = collections.defaultdict(set); outw = collections.defaultdict(set)
    for (a, b), c in mod_edges.items():
        if a in sel and b in sel:
            outw[a].add(b); inw[b].add(a)
    with open(f"{M}/module_imports_{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["module", "imported_by_distinct_modules", "imports_distinct_modules"])
        for m in sorted(sel, key=lambda m: -len(inw[m])): w.writerow([m, len(inw[m]), len(outw[m])])
    print(f"\n== {name}: {len(sel)} modules; top 20 most imported")
    for m in sorted(sel, key=lambda m: -len(inw[m]))[:20]: print(f"  {len(inw[m]):4} {m}")
    print(f"== {name}: top 20 most importing (within group)")
    for m in sorted(sel, key=lambda m: -len(outw[m]))[:20]: print(f"  {len(outw[m]):4} {m}")
mpass(["search.engine"], "search_engine"); mpass(["datasets_api"], "datasets_api")

# module-level strongly connected components over top-level (import-time) edges
g = collections.defaultdict(set)
for (a, b) in mod_top: g[a].add(b)
idx = {}; low = {}; st = []; on = set(); comps = []; i = [0]
def sc(v):
    idx[v] = low[v] = i[0]; i[0] += 1; st.append(v); on.add(v)
    for w in g[v]:
        if w not in idx: sc(w); low[v] = min(low[v], low[w])
        elif w in on: low[v] = min(low[v], idx[w])
    if low[v] == idx[v]:
        comp = []
        while True:
            w = st.pop(); on.discard(w); comp.append(w)
            if w == v: break
        if len(comp) > 1: comps.append(sorted(comp))
for v in list(g): 
    if v not in idx: sc(v)
comps.sort(key=lambda c: -len(c))
json.dump(comps, open(f"{M}/module_cycles_top_level.json", "w"), indent=1)
print("MODULE SCCs (import-time edges):", len(comps), [len(c) for c in comps])
for c in comps[:6]: print(len(c), c[:8])
