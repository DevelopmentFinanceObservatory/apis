#!/usr/bin/env python3
"""Calibration measurements from git history of origin/main (read-only).

Usage: python3 history.py [--blame]   -> writes history.json next to this file.
Items 1-3 of the calibration brief. --blame adds the per-file blame survival (slow).
"""

import collections
import datetime as dt
import json
import os
import re
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = "/home/user/apis"
REF = "origin/main"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history.json")
GAP, PAD = 90 * 60, 30 * 60
SNAPSHOT = "c2a32cbd"  # bulk import of the pre-existing system


def git(*a):
    return subprocess.run(
        ["git", "-C", REPO, *a], capture_output=True, text=True, check=True
    ).stdout


def is_test(p):
    return (
        p.startswith("tests/")
        or "/tests/" in p
        or re.search(r"(^|/)test_[^/]*\.py$", p) is not None
        or p.endswith("_test.py")
    )


def klass(p):
    if is_test(p):
        return "test"
    if p.startswith("src/") or p.startswith("packages/"):
        return "src"
    return "other"


def load():
    fmt = "\x01%H\x02%P\x02%an\x02%at\x02%s"
    raw = git("log", REF, "--numstat", "-M", f"--format={fmt}", "--no-renames")
    commits = []
    for chunk in raw.split("\x01")[1:]:
        head, _, body = chunk.partition("\n")
        h, parents, an, at, subj = head.split("\x02")
        files = []
        for ln in body.splitlines():
            if not ln.strip():
                continue
            a, d, p = ln.split("\t", 2)
            if a == "-":
                a = d = 0
            files.append((p, int(a), int(d)))
        commits.append(
            dict(h=h, merge=len(parents.split()) > 1, an=an, t=int(at), subj=subj, files=files)
        )
    return commits


def is_design_only(c):
    return c["files"] and all(p.startswith("docs/design-review/") for p, _, _ in c["files"])


def sessions(times):
    times = sorted(times)
    out, start, prev = [], None, None
    for t in times:
        if start is None:
            start = prev = t
        elif t - prev > GAP:
            out.append((start, prev))
            start = prev = t
        else:
            prev = t
    if start is not None:
        out.append((start, prev))
    return out


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def isoweek(t):
    y, w, _ = dt.datetime.fromtimestamp(t, dt.UTC).isocalendar()
    return f"{y}-W{w:02d}"


def session_stats(times):
    ss = sessions(times)
    lens = [(e - s + PAD) / 3600 for s, e in ss]
    byweek = collections.defaultdict(float)
    for (s, e), l in zip(ss, lens):
        byweek[isoweek(s)] += l
    days = {dt.datetime.fromtimestamp(t, dt.UTC).date().isoformat() for t in times}
    return (
        dict(
            sessions=len(ss),
            total_hours=round(sum(lens), 1),
            median_session_h=round(statistics.median(lens), 2),
            p90_session_h=round(pct(lens, 0.9), 2),
            active_days=len(days),
            hours_by_week={k: round(v, 1) for k, v in sorted(byweek.items())},
        ),
        ss,
        lens,
    )


def main():
    commits = load()
    kept = [c for c in commits if not is_design_only(c)]
    res = dict(
        ref=REF,
        head=git("rev-parse", REF).strip(),
        total_commits=len(commits),
        excluded_design_only=len(commits) - len(kept),
    )
    bots = [c for c in kept if c["an"].endswith("[bot]")]
    human = [c for c in kept if not c["an"].endswith("[bot]") and not c["h"].startswith(SNAPSHOT)]
    nm = [c for c in human if not c["merge"]]
    res["authors"] = collections.Counter(c["an"] for c in kept if not c["merge"]).most_common()
    res["bot_commits"] = len(bots)
    res["merge_commits"] = sum(c["merge"] for c in kept)
    top = res["authors"][0]
    res["top_author_share_nonmerge"] = round(top[1] / sum(n for _, n in res["authors"]), 3)

    # 1. sessions. primary: all non-bot commits incl. merges (merges mark real human activity); variant: non-merge only
    st, ss, lens = session_stats([c["t"] for c in human])
    res["sessions_all_human_commits"] = st
    res["sessions_nonmerge_only"] = session_stats([c["t"] for c in nm])[0]
    res["sessions_hours_if_each_session_capped_at_12h"] = round(sum(min(l, 12) for l in lens), 1)
    res["longest_sessions_h"] = [round(l, 1) for l in sorted(lens)[-3:]]
    perauthor = 0
    for a in {c["an"] for c in human}:
        perauthor += session_stats([c["t"] for c in human if c["an"] == a])[0]["total_hours"]
    res["sessions_sum_per_author_hours"] = round(perauthor, 1)
    cal_days = (max(c["t"] for c in human) - min(c["t"] for c in human)) / 86400
    res["calendar_days_span"] = round(cal_days, 1)
    # commits per session
    # 2. throughput (non-merge, non-bot, non-snapshot)
    tot = collections.Counter()
    sizes = []
    for c in nm:
        s = collections.Counter()
        for p, a, d in c["files"]:
            if p.startswith("docs/design-review/"):
                continue
            k = klass(p)
            s[k + "_add"] += a
            s[k + "_del"] += d
        tot.update(s)
        sizes.append(s["src_add"] + s["src_del"] + s["test_add"] + s["test_del"])
    res["lines"] = dict(tot)
    H, D = st["total_hours"], st["active_days"]
    res["per_active_hour"] = {k: round(v / H, 1) for k, v in tot.items()}
    res["per_active_day"] = {k: round(v / D, 1) for k, v in tot.items()}
    res["commit_size_src_plus_test_lines_changed"] = {
        q: round(pct(sizes, v), 1)
        for q, v in [
            ("p10", 0.1),
            ("p25", 0.25),
            ("p50", 0.5),
            ("p75", 0.75),
            ("p90", 0.9),
            ("p99", 0.99),
        ]
    }
    res["commit_size_mean"] = round(statistics.mean(sizes), 1)
    res["nonmerge_commits_measured"] = len(nm)
    res["commits_per_session"] = round(len(human) / st["sessions"], 1)

    # 3. rework: commit type counts and weekly fix:feat
    wk = collections.defaultdict(collections.Counter)
    pat = re.compile(r"^([a-z]+)(\([^)]*\))?!?:")
    allsubj = collections.Counter()
    for c in nm:
        m = pat.match(c["subj"])
        typ = m.group(1) if m else "other"
        wk[isoweek(c["t"])][typ] += 1
        wk[isoweek(c["t"])]["_n"] += 1
        low = c["subj"].lower()
        if low.startswith("fix"):
            allsubj["fix"] += 1
        if low.startswith("revert") or low.startswith('revert "'):
            allsubj["revert"] += 1
        if "follow-up" in low or "follow up" in low or "followup" in low:
            allsubj["follow-up"] += 1
    res["subject_counts"] = dict(allsubj)
    res["fix_feat_by_week"] = {
        w: dict(
            fix=v["fix"],
            feat=v["feat"],
            total=v["_n"],
            ratio=(round(v["fix"] / v["feat"], 2) if v["feat"] else None),
        )
        for w, v in sorted(wk.items())
    }
    res["fix_total"] = sum(v["fix"] for v in wk.values())
    res["feat_total"] = sum(v["feat"] for v in wk.values())

    # file-level survival: added vs deleted-at-HEAD for files added in W41-W48 (by commits measured)
    head_files = set(git("ls-tree", "-r", "--name-only", REF).splitlines())
    W = {f"2026-W{n}" for n in range(41, 49)}
    added = collections.Counter()
    files_added = set()
    for c in nm:
        if isoweek(c["t"]) in W:
            for p, a, d in c["files"]:
                if klass(p) in ("src", "test"):
                    added[p] += a
                    files_added.add(p)
    gone = {p for p in added if p not in head_files}
    bydir = collections.defaultdict(lambda: [0, 0])
    for p, a in added.items():
        d = "/".join(p.split("/")[:2]) if p.split("/")[0] != "tests" else "tests"
        bydir[d][0] += a
        if p in gone:
            bydir[d][1] += a
    res["file_survival_W41_W48"] = dict(
        lines_added=sum(added.values()),
        lines_in_files_gone_from_main=sum(added[p] for p in gone),
        files_touched=len(added),
        files_gone=len(gone),
        by_dir={
            k: dict(added=v[0], in_gone_files=v[1])
            for k, v in sorted(bydir.items(), key=lambda kv: -kv[1][0])[:15]
        },
    )

    if "--blame" in sys.argv:
        res["blame_survival_W41_W48"] = blame_survival(nm, W)
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


def blame_survival(nm, W):
    """Full blame of every text file in src/packages/tests at origin/main. Lines at HEAD attributed
    to a W41-W48 commit, divided by lines those commits added (src+test classes)."""
    shas = {c["h"] for c in nm if isoweek(c["t"]) in W}
    added = collections.Counter()
    for c in nm:
        if c["h"] in shas:
            for p, a, d in c["files"]:
                if klass(p) in ("src", "test"):
                    added[dirkey(p)] += a
    files = [f for f in git("ls-tree", "-r", "--name-only", REF, "--", "src", "packages", "tests").splitlines()
             if f.endswith((".py", ".sql", ".yml", ".yaml", ".md", ".json", ".toml", ".csv"))]

    def one(f):
        out = subprocess.run(["git", "-C", REPO, "blame", "-M", "--line-porcelain", REF, "--", f], capture_output=True, text=True).stdout
        n = 0
        for ln in out.splitlines():
            m = re.match(r"^([0-9a-f]{40}) \d+ \d+", ln)
            if m and m.group(1) in shas:
                n += 1
        return f, n
    surv = collections.Counter()
    with ThreadPoolExecutor(4) as ex:
        for f, n in ex.map(one, files):
            surv[dirkey(f)] += n
    rows = {k: dict(added=added[k], surviving=surv[k], share=round(surv[k] / added[k], 3)) for k in added if added[k] > 500}
    return dict(files_blamed=len(files), total_added=sum(added.values()), total_surviving=sum(surv.values()),
                overall_share=round(sum(surv.values()) / sum(added.values()), 3), by_dir=rows)


def dirkey(p):
    parts = p.split("/")
    return "tests" if parts[0] == "tests" else "/".join(parts[:2])


if __name__ == "__main__":
    main()
