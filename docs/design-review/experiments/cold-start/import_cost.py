"""Run `python -X importtime -c 'import <module...>'` N times, report wall time and the
top cumulative imports grouped into project and third-party packages.
usage: import_cost.py OUTDIR RUNS module [module...]   (env decides nothing; modules imported in order)"""
import subprocess, sys, time, re, os, statistics, json
PY = "/home/user/apis/.venv/bin/python"
out, runs, mods = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
PROJECT = {"dfo_apis","search","datasets_api","graph_api","presentation_api","skills_api","dataset_store",
 "presentation_store","artifact_store","spec_registry","dfo_platform","dfo_data_tools","dfo_analysis_engine",
 "materialise","graph_release","origin_catalogue","entity_resolution","series_coverage","dc_sdmx","code_index"}
# discover project top-level names from source trees
for root in ("/home/user/apis/src","/home/user/apis/packages/dfo-data-tools/src","/home/user/apis/packages/dfo-analysis-engine/src"):
    if os.path.isdir(root): PROJECT |= {d for d in os.listdir(root) if not d.startswith((".","_"))}
code = "; ".join(f"import {m}" for m in mods)
rows_all, walls = [], []
for i in range(runs):
    t = time.perf_counter()
    p = subprocess.run([PY, "-X", "importtime", "-c", code], capture_output=True, text=True)
    walls.append(time.perf_counter() - t)
    if p.returncode: print(p.stderr[-2000:]); sys.exit(1)
    rows = []
    for l in p.stderr.splitlines():
        m = re.match(r"import time:\s+(\d+) \|\s+(\d+) \| (\s*)(\S+)", l)
        if m: rows.append((int(m[1]), int(m[2]), len(m[3])//2, m[4]))
    rows_all.append(rows)
    open(f"{out}/raw{i+1}.txt","w").write(p.stderr)
def total(rows): return sum(c for s,c,d,n in rows if d==0)/1e6
tots = [total(r) for r in rows_all]
print("wall s per run:", [round(w,2) for w in walls], "median", round(statistics.median(walls),2))
print("importtime top-level cumulative total s:", [round(t,2) for t in tots], "median", round(statistics.median(tots),2))
# median run
k = sorted(range(runs), key=lambda i: tots[i])[runs//2]
rows = rows_all[k]
def grp(n):
    top = n.split(".")[0]
    return "project" if top in PROJECT else "third-party"
# top-level package aggregate: cumulative of the outermost import of each package = max cumulative among entries of that package at lowest depth
agg = {}
for s,c,d,n in rows:
    top = n.split(".")[0]
    a = agg.setdefault(top, {"self":0,"first":None})
    a["self"] += s
res = []
print(f"\nTop 20 individual module imports by cumulative time (run {k+1}, median total):")
modrows = sorted(rows, key=lambda r: -r[1])
lines = ["group,kind,module,cumulative_ms,self_ms"]
for g in ("third-party","project"):
    sel = [r for r in modrows if grp(r[3])==g][:20]
    print(f"\n[{g}]")
    for s,c,d,n in sel:
        print(f"  {c/1000:8.1f} ms cum {s/1000:7.1f} ms self  {n}")
        lines.append(f"{g},module,{n},{c/1000:.1f},{s/1000:.1f}")
# package-level: sum of self time per top-level package (no double counting)
print("\nSelf time summed per top-level package (no double counting), top 25:")
pk = sorted(agg.items(), key=lambda kv: -kv[1]["self"])[:25]
for n,a in pk:
    print(f"  {a['self']/1000:8.1f} ms  {grp(n):12s} {n}")
    lines.append(f"{grp(n)},package_self,{n},,{a['self']/1000:.1f}")
tp = sum(a["self"] for n,a in agg.items() if grp(n)=="third-party")/1e6
pj = sum(a["self"] for n,a in agg.items() if grp(n)=="project")/1e6
print(f"\nself-time sum: third-party {tp:.2f} s, project {pj:.2f} s, total {tp+pj:.2f} s")
open(f"{out}/import_table.csv","w").write("\n".join(lines)+"\n")
json.dump({"wall":walls,"importtime_total":tots,"third_party_self_s":tp,"project_self_s":pj,"modules":mods},open(f"{out}/import_summary.json","w"))
