#!/usr/bin/env python3
"""Item 4: three past changes measured from git history.  python3 changes.py -> changes.json (and a commit list per case)."""
import json, os, re, sys, datetime as dt, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import history as H

def ts(s): return int(dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp())

CASES = {
 "graph_release_cutover": dict(
    desc="Serve every read from a published graph release instead of live coverage/origin builds; flags introduced then removed",
    start="2026-10-15 00:00", end="2026-10-24 23:00",
    pat=r"graph.release|GRAPH_RELEASE|release swap|bound release|served release|code index per request|release-derived|release-owned|session release|swapped-out|graph-release"),
 "engine_move_and_share_import": dict(
    desc="Move the analysis engine from dfo-ai into dfo-apis, serve cards and shares here, import website shares (PUT shares/{id}/import)",
    shas=["822036e7","0254f576","c1d9d186","307ad61b"]),
 "recipe_v2_cutover": dict(
    desc="Store recipes in canonical schema version 2, sweep stored rows, gate on frame references, write fence, deploy ordering with dfo-ai",
    start="2026-11-29 16:00", end="2026-12-04 12:00",
    pat=r"recipe|replay verdict|frame reference|cutover|sweep|reference.gate|reference list|reference gate|moved-period|scoped rows|live share slot|move_facts"),
}

def main():
    cs = [c for c in H.load() if not H.is_design_only(c)]
    human = [c for c in cs if not c["an"].endswith("[bot]") and not c["h"].startswith(H.SNAPSHOT)]
    nm = [c for c in human if not c["merge"]]
    ss = H.sessions([c["t"] for c in human]); lens = [(e - s + H.PAD) / 3600 for s, e in ss]
    out = {}
    for name, cf in CASES.items():
        if "shas" in cf:
            sel = [c for c in nm if any(c["h"].startswith(s) for s in cf["shas"])]
        else:
            a, b = ts(cf["start"]), ts(cf["end"])
            sel = [c for c in nm if a <= c["t"] <= b and re.search(cf["pat"], c["subj"], re.I)]
        sel.sort(key=lambda c: c["t"])
        first_feat = next((c for c in sel if c["subj"].startswith("feat")), sel[0])
        fixes_after = [c for c in sel if c["subj"].lower().startswith("fix") and c["t"] > first_feat["t"]]
        tot = collections.Counter()
        for c in sel:
            for p, a_, d_ in c["files"]:
                k = H.klass(p)
                tot[k + "_add"] += a_; tot[k + "_del"] += d_
        touch = [i for i, (s, e) in enumerate(ss) if any(s <= c["t"] <= e for c in sel)]
        hrs_touch = sum(lens[i] for i in touch)
        # prorate each touching session by the share of its non-merge commits that belong to the case
        selset = {c["h"] for c in sel}
        pr = 0
        for i in touch:
            s, e = ss[i]
            inside = [c for c in nm if s <= c["t"] <= e]
            pr += lens[i] * sum(c["h"] in selset for c in inside) / max(1, len(inside))
        other = [c["h"][:8] + " " + c["subj"][:90] for c in sel if re.search(r"dfo-ai|spec-kit|website|pin spec", c["subj"], re.I)]
        out[name] = dict(desc=cf["desc"], first=dt.datetime.fromtimestamp(sel[0]["t"], dt.timezone.utc).isoformat(),
            last=dt.datetime.fromtimestamp(sel[-1]["t"], dt.timezone.utc).isoformat(),
            elapsed_days=round((sel[-1]["t"] - sel[0]["t"]) / 86400, 1), commits=len(sel),
            src_add=tot["src_add"], src_del=tot["src_del"], test_add=tot["test_add"], test_del=tot["test_del"],
            fix_commits_after_first_feat=len(fixes_after), first_feat=first_feat["h"][:8],
            sessions_touching=len(touch), active_hours_touching_sessions=round(hrs_touch, 1),
            active_hours_prorated_by_commit_share=round(pr, 1),
            cross_repo_subject_hits=other[:6], commits_list=[c["h"][:8] + " " + dt.datetime.fromtimestamp(c["t"], dt.timezone.utc).strftime("%m-%d %H:%M") + " " + c["subj"][:100] for c in sel])
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "changes.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, {a: b for a, b in v.items() if a != "commits_list"})
if __name__ == "__main__": main()
