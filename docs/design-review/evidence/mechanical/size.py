import ast, os, sys, csv, re, json, collections, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pkgpaths import roots
M = os.path.dirname(os.path.abspath(__file__))
rows = []; fnrows = []; envrows = collections.defaultdict(lambda: collections.Counter())
envnames = collections.defaultdict(set)
for pkg, d in roots().items():
    files = lines = 0; lens = []; big_mod = []; envn = set()
    for dp, dn, fn in os.walk(d):
        dn[:] = [x for x in dn if x != "__pycache__"]
        for f in fn:
            if not f.endswith(".py"): continue
            path = os.path.join(dp, f); src = open(path, encoding="utf-8").read()
            files += 1; n = src.count("\n") + 1; lines += n
            if n > 1000: big_mod.append((path, n))
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    L = node.end_lineno - node.lineno + 1; lens.append(L)
                    fnrows.append((pkg, os.path.relpath(path, "/home/user/apis"), node.name, node.lineno, L))
                # env var reads
                if isinstance(node, ast.Call):
                    fnm = ast.unparse(node.func)
                    if fnm in ("os.getenv", "getenv", "os.environ.get", "environ.get", "os.environ.setdefault") and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                        envn.add(node.args[0].value); envrows[pkg]["call"] += 1
                elif isinstance(node, ast.Subscript) and ast.unparse(node.value) in ("os.environ", "environ") and isinstance(node.slice, ast.Constant):
                    envn.add(node.slice.value); envrows[pkg]["subscript"] += 1
                elif isinstance(node, ast.ClassDef):
                    bases = [ast.unparse(b) for b in node.bases]
                    if any("BaseSettings" in b for b in bases):
                        for st in node.body:
                            if isinstance(st, ast.AnnAssign): envrows[pkg]["settings_fields"] += 1
    envnames[pkg] = envn
    rows.append(dict(package=pkg, files=files, lines=lines, functions=len(lens),
        mean_fn_len=round(statistics.mean(lens), 1) if lens else 0, max_fn_len=max(lens) if lens else 0,
        fn_over_100=sum(1 for x in lens if x > 100), modules_over_1000=len(big_mod),
        env_distinct_names_literal=len(envn), env_read_sites=envrows[pkg]["call"] + envrows[pkg]["subscript"], pydantic_settings_fields=envrows[pkg]["settings_fields"]))
with open(f"{M}/size_by_package.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(sorted(rows, key=lambda r: -r["lines"]))
with open(f"{M}/functions_longest.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["package", "file", "function", "line", "length"])
    for r in sorted(fnrows, key=lambda r: -r[4])[:200]: w.writerow(r)
json.dump({k: sorted(v) for k, v in envnames.items()}, open(f"{M}/env_vars_by_package.json", "w"), indent=1)
tot = {k: sum(r[k] for r in rows) for k in ("files", "lines", "functions", "fn_over_100", "modules_over_1000", "env_read_sites", "pydantic_settings_fields")}
print(tot)
for r in sorted(rows, key=lambda r: -r["lines"]): print(r)
allenv = set().union(*envnames.values()); print("distinct env names total", len(allenv))
