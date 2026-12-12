import re, os, sys, csv, collections, datetime, subprocess, json
M = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, M)
commits = []
cur = None
for line in open(f"{M}/gitlog_numstat.txt", encoding="utf-8", errors="replace"):
    line = line.rstrip("\n")
    if line.startswith("@@"):
        h, d, s = line[2:].split("|", 2); cur = dict(h=h, d=d, s=s, files=[]); commits.append(cur)
    elif line and cur is not None:
        a, b, p = line.split("\t", 2)
        if "=>" in p: p = re.sub(r"\{(.*) => (.*)\}", r"\2", p).replace("//", "/") if "{" in p else p.split(" => ")[1]
        cur["files"].append((0 if a == "-" else int(a), 0 if b == "-" else int(b), p))
bulk = re.compile(r"^(Snapshot of|Sync ONEcampaign|Seed dev from)")
def pkg(p):
    m = re.match(r"src/([^/]+)/", p) or re.match(r"packages/[^/]+/src/([^/]+)/", p)
    if m: return m.group(1)
    m = re.match(r"(tests|docs|deploy|scripts|corpus|baselines|promptlab|\.github)/", p)
    return "other:" + (m.group(1) if m else "root")
def ctype(s):
    m = re.match(r"^([a-z]+)(\(.*?\))?!?:", s); return m.group(1) if m else "other"
nb = [c for c in commits if not bulk.match(c["s"])]
out = {"commits_nonmerge": len(commits), "bulk_import_commits_excluded": len(commits) - len(nb), "bulk": [(c["d"], c["s"][:60], sum(a + b for a, b, _ in c["files"])) for c in commits if bulk.match(c["s"])]}
# weekly
wk = collections.Counter()
for c in nb:
    d = datetime.date.fromisoformat(c["d"]); wk[(d - datetime.timedelta(days=d.weekday())).isoformat()] += 1
out["commits_per_week_nonmerge_nonbulk"] = dict(sorted(wk.items()))
# merges per week (all commits)
allm = subprocess.run(["git", "-C", "/home/user/apis", "log", "FETCH_HEAD", "--format=%ad", "--date=short"], capture_output=True, text=True).stdout.split()
wk2 = collections.Counter()
for x in allm:
    d = datetime.date.fromisoformat(x); wk2[(d - datetime.timedelta(days=d.weekday())).isoformat()] += 1
out["commits_per_week_all_incl_merges"] = dict(sorted(wk2.items()))
# per package
pc = collections.defaultdict(lambda: collections.Counter()); pl = collections.Counter()
fcount = collections.Counter(); flines = collections.Counter(); ffix = collections.Counter(); ffeat = collections.Counter()
for c in nb:
    t = ctype(c["s"]); pk_seen = set()
    for a, b, p in c["files"]:
        k = pkg(p); pl[k] += a + b
        if k not in pk_seen: pk_seen.add(k); pc[k]["commits"] += 1; pc[k][t] += 1
        if re.match(r"(src|packages/[^/]+/src)/.*\.py$", p):
            fcount[p] += 1; flines[p] += a + b
            if t == "fix": ffix[p] += 1
            if t == "feat": ffeat[p] += 1
# current size
size = {}
for p in fcount:
    fp = f"/home/user/apis/{p}"
    if os.path.exists(fp): size[p] = sum(1 for _ in open(fp, errors="replace"))
with open(f"{M}/churn_by_package.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["package", "commits_touching", "feat", "fix", "perf", "refactor", "test", "docs", "chore", "other", "fix_to_feat_ratio", "lines_changed"])
    for k, c in sorted(pc.items(), key=lambda x: -x[1]["commits"]):
        oth = c["commits"] - sum(c[x] for x in ("feat", "fix", "perf", "refactor", "test", "docs", "chore"))
        w.writerow([k, c["commits"], c["feat"], c["fix"], c["perf"], c["refactor"], c["test"], c["docs"], c["chore"], oth, round(c["fix"] / c["feat"], 2) if c["feat"] else "", pl[k]])
with open(f"{M}/churn_by_file.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "commits", "fix_commits", "feat_commits", "lines_changed", "current_lines", "hotspot_commits_x_lines"])
    for p, n in fcount.most_common(400):
        w.writerow([p, n, ffix[p], ffeat[p], flines[p], size.get(p, "deleted"), n * size.get(p, 0)])
with open(f"{M}/hotspots.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "commits", "current_lines", "score_commits_x_lines", "fix_commits"])
    for p, s in sorted(((p, fcount[p] * size[p]) for p in size), key=lambda x: -x[1])[:100]: w.writerow([p, fcount[p], size[p], s, ffix[p]])
types = collections.Counter(ctype(c["s"]) for c in nb)
out["types_nonmerge_nonbulk"] = dict(types)
out["top40_files_by_commits"] = [(p, n, size.get(p), ffix[p]) for p, n in fcount.most_common(40)]
out["top20_hotspots"] = [(p, fcount[p], size[p], fcount[p] * size[p]) for p, _ in sorted(((p, fcount[p] * size[p]) for p in size), key=lambda x: -x[1])[:20]]
out["per_package"] = {k: dict(v) | {"lines_changed": pl[k]} for k, v in sorted(pc.items(), key=lambda x: -x[1]["commits"])}
# scope in conventional commits
sc = collections.Counter()
for c in nb:
    m = re.match(r"^[a-z]+\((.*?)\)", c["s"]);
    if m: sc[m.group(1)] += 1
out["top_scopes"] = sc.most_common(25)
json.dump(out, open(f"{M}/churn_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
