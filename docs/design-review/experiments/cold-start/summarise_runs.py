"""Min, median and max of each stage over the run JSONs written by startup_stages.py. A stage name
that repeats in one run is keyed by its occurrence number. usage: summarise_runs.py OUT.csv RUN.json..."""
import json, sys, statistics, csv
from collections import defaultdict
out, files = sys.argv[1], sys.argv[2:]
vals, order = defaultdict(list), []
for f in files:
    seen = defaultdict(int)
    for s in json.load(open(f))["stages"]:
        key = (s["stage"], seen[s["stage"]]); seen[s["stage"]] += 1
        if key not in vals: order.append(key)
        vals[key].append(s["s"])
w = csv.writer(open(out, "w")); w.writerow(["stage", "occurrence", "runs", "min_s", "median_s", "max_s"])
for key in order:
    v = vals[key]
    w.writerow([key[0], key[1] + 1, len(v), min(v), round(statistics.median(v), 3), max(v)])
    print(f"{key[0]:70s} #{key[1]+1} n={len(v)} min {min(v):6.3f} med {statistics.median(v):6.3f} max {max(v):6.3f}")
