#!/usr/bin/env python3
"""Summarise GitHub Actions runs and closed PRs (read-only gh api REST).  python3 gh_summary.py -> gh_summary.json"""
import json, subprocess, statistics, collections, datetime as dt, os
R = "repos/DevelopmentFinanceObservatory/apis"
HERE = os.path.dirname(os.path.abspath(__file__))
def api(p): return json.loads(subprocess.run(["gh", "api", p], capture_output=True, text=True, check=True).stdout)
def t(s): return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
def q(xs, p):
    xs = sorted(xs); k = (len(xs) - 1) * p; f = int(k); c = min(f + 1, len(xs) - 1); return xs[f] + (xs[c] - xs[f]) * (k - f)
out = {}
for w in ("ci", "eval-gate"):
    runs = api(f"{R}/actions/workflows/{w}.yml/runs?per_page=100")["workflow_runs"]
    d = []; conc = collections.Counter(); ev = collections.Counter()
    for r in runs:
        conc[r["conclusion"]] += 1; ev[r["event"]] += 1
        if r["conclusion"] in ("success", "failure"):
            d.append((t(r["updated_at"]) - t(r["run_started_at"])).total_seconds() / 60)
    out[w] = dict(n=len(runs), oldest=runs[-1]["created_at"], newest=runs[0]["created_at"], conclusions=dict(conc), events=dict(ev),
                  duration_min=dict(median=round(statistics.median(d), 1), p90=round(q(d, .9), 1), max=round(max(d), 1)) if d else None)
    # success-only durations
    s = [(t(r["updated_at"]) - t(r["run_started_at"])).total_seconds() / 60 for r in runs if r["conclusion"] == "success"]
    if s: out[w]["success_duration_min_median"] = round(statistics.median(s), 1)
prs = api(f"{R}/pulls?state=closed&per_page=100")
merged = [p for p in prs if p["merged_at"]]
h = [(t(p["merged_at"]) - t(p["created_at"])).total_seconds() / 3600 for p in merged]
out["pulls"] = dict(closed=len(prs), merged=len(merged), oldest=prs[-1]["created_at"], newest=prs[0]["created_at"],
                    open_to_merge_h=dict(median=round(statistics.median(h), 2), p90=round(q(h, .9), 2), mean=round(statistics.mean(h), 2)),
                    share_merged_under_1h=round(sum(x < 1 for x in h) / len(h), 2), share_over_24h=round(sum(x > 24 for x in h) / len(h), 2))
json.dump(out, open(os.path.join(HERE, "gh_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
