"""Roll `-X importtime` output up to top-level packages. A package's cumulative time is the sum of its
outermost imports (an entry whose importer is not in the same package), so nested modules are not
counted twice. Cumulative time of a library imported first by another package is charged to the first
importer only once (importtime itself does that). usage: import_rollup.py RAW.txt OUT.csv"""
import re, sys, csv
raw, out = sys.argv[1], sys.argv[2]
rows = []
for l in open(raw):
    m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (\s*)(\S+)", l)
    if m: rows.append((int(m[1]), int(m[2]), len(m[3]) // 2, m[4]))
# importtime prints children before the parent; rebuild parents by depth with a stack scan from the end
parent_pkg = [None] * len(rows)
stack = []  # (depth, top)
for i in range(len(rows) - 1, -1, -1):
    s, c, d, n = rows[i]
    while stack and stack[-1][0] >= d: stack.pop()
    parent_pkg[i] = stack[-1][1] if stack else None
    stack.append((d, n.split(".")[0]))
agg = {}
for i, (s, c, d, n) in enumerate(rows):
    top = n.split(".")[0]
    a = agg.setdefault(top, [0, 0])
    a[1] += s
    if parent_pkg[i] != top: a[0] += c
import os
proj = set()
for root in ("/home/user/apis/src", "/home/user/apis/packages/dfo-data-tools/src", "/home/user/apis/packages/dfo-analysis-engine/src"):
    proj |= {x for x in os.listdir(root) if not x.startswith((".", "_"))}
w = csv.writer(open(out, "w")); w.writerow(["package", "group", "cumulative_outermost_ms", "self_ms"])
tot = {"project": 0, "third-party/stdlib": 0}
for top, (cum, slf) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
    g = "project" if top in proj else "third-party/stdlib"
    w.writerow([top, g, round(cum / 1000, 1), round(slf / 1000, 1)])
    tot[g] += slf
print({k: round(v / 1e6, 2) for k, v in tot.items()})
for g in ("third-party/stdlib", "project"):
    print("\n" + g)
    k = 0
    for top, (cum, slf) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        if (("project" if top in proj else "third-party/stdlib") == g) and k < 20:
            print(f"  {cum/1000:8.1f} ms cum (outermost)  {slf/1000:7.1f} ms self  {top}"); k += 1
