import ast, os, sys, re, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pkgpaths import roots
M = os.path.dirname(os.path.abspath(__file__))
res = collections.defaultdict(set)
for pkg, d in roots().items():
    for dp, dn, fn in os.walk(d):
        for f in fn:
            if not f.endswith(".py"): continue
            src = open(os.path.join(dp, f)).read(); tree = ast.parse(src)
            pre = re.findall(r'env_prefix\s*=\s*"([^"]*)"', src); prefix = pre[0] if pre else ""
            consts = {}
            for n in ast.walk(tree):
                if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                    consts[n.targets[0].id] = n.value.value
            for n in ast.walk(tree):
                if isinstance(n, ast.ClassDef) and any(re.search(r"Settings", ast.unparse(b)) for b in n.bases):
                    for st in n.body:
                        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                            name = st.target.id; alias = None
                            for sub in ast.walk(st.value) if st.value is not None else []:
                                if isinstance(sub, ast.keyword) and sub.arg in ("validation_alias", "alias"):
                                    v = sub.value
                                    alias = v.value if isinstance(v, ast.Constant) else consts.get(getattr(v, "id", ""), None) or (v.args[0].value if isinstance(v, ast.Call) and v.args and isinstance(v.args[0], ast.Constant) else None)
                            res[pkg].add(alias or (prefix + name).upper())
                if isinstance(n, ast.Call):
                    fnm = ast.unparse(n.func)
                    if fnm in ("os.getenv", "getenv", "os.environ.get", "environ.get") and n.args:
                        a = n.args[0]
                        v = a.value if isinstance(a, ast.Constant) else consts.get(getattr(a, "id", ""), f"<{ast.unparse(a)}>")
                        res[pkg].add(v)
                if isinstance(n, ast.Subscript) and ast.unparse(n.value) == "os.environ":
                    a = n.slice; res[pkg].add(a.value if isinstance(a, ast.Constant) else consts.get(getattr(a, "id", ""), f"<{ast.unparse(a)}>"))
out = {k: sorted(v) for k, v in res.items()}
json.dump(out, open(f"{M}/env_vars_by_package.json", "w"), indent=1)
for k, v in sorted(out.items(), key=lambda x: -len(x[1])): print(len(v), k)
print("total distinct", len(set().union(*res.values())))
