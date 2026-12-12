"""Serialisation cost of recorded Search envelopes (SDK fixtures and ai eval recordings), offline.
Validates each envelope into the service's response model, dumps it as the buffered route does
(model_dump(mode='json', exclude_none=True) then json), and gzips at level 1 as the platform does."""
import os, sys, json, time, gzip, glob, statistics
os.environ.setdefault("SEARCH_GRAPH_BASE", "https://graph.offline.invalid")
sys.path.insert(0, "/home/user/apis/src")
from pydantic import TypeAdapter
from search.models.response import ResolveResponse  # noqa
ta = TypeAdapter(ResolveResponse)
envs = []
for f in glob.glob("/home/user/developmentfinanceobservatory/sdk/python/tests/data/search-*.json"):
    d = json.load(open(f))
    if isinstance(d, dict) and "kind" in d: envs.append((os.path.basename(f), d))
for f in glob.glob("/home/user/developmentfinanceobservatory/ai/evals/src/evals/planner_entry/cases/*/*/recording.json"):
    for i, s in enumerate(json.load(open(f)).get("searches", [])):
        if s.get("envelope"): envs.append((f.split("/")[-2] + f"#{i}", s["envelope"]))
rows = []
for name, e in envs:
    raw = json.dumps(e).encode()
    try:
        t = time.perf_counter(); m = ta.validate_python(e); tv = time.perf_counter() - t
    except Exception as exc:
        rows.append((name, len(raw), None, None, None, None, type(exc).__name__)); continue
    reps = 5
    t = time.perf_counter()
    for _ in range(reps): body = json.dumps(m.model_dump(mode="json", exclude_none=True), separators=(",", ":")).encode()
    td = (time.perf_counter() - t) / reps
    t = time.perf_counter()
    for _ in range(reps): z = gzip.compress(body, 1)
    tz = (time.perf_counter() - t) / reps
    rows.append((name, len(body), round(tv*1000,1), round(td*1000,1), round(tz*1000,2), len(z), "ok"))
ok = [r for r in rows if r[-1] == "ok"]
ok.sort(key=lambda r: r[1])
print("validated", len(ok), "of", len(rows))
def pct(xs, p): xs = sorted(xs); return xs[min(len(xs)-1, int(p*len(xs)))]
for col, label in [(1,"body bytes"),(3,"dump ms"),(4,"gzip1 ms"),(5,"gzip bytes")]:
    xs=[r[col] for r in ok]; print(label, "p50", pct(xs,.5), "p90", pct(xs,.9), "max", max(xs))
for r in ok[-5:]: print(r)
print("compression ratio median", round(statistics.median(r[1]/r[5] for r in ok),1))
