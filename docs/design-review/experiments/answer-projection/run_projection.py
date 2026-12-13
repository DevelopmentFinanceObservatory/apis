"""Run the mapper over every recorded resolve response and write the results.

Input: the corpus written by collect_corpus.py and the v1 path table written by v1_paths.py.
Output (in this directory): projection-results.json and projection-cases.csv.
"""

from __future__ import annotations

import collections
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fields import classify  # noqa: E402
from mapper import CUT_STEPS, MCP_LIMIT, render_mcp, size, to_v2  # noqa: E402

SCRATCH = Path("/tmp/claude-0/s/798083557427/scratchpad/answer-projection")
CORPUS = SCRATCH / "corpus.jsonl"
PATHS = SCRATCH / "v1_paths.csv"

path_models: dict[str, set[str]] = collections.defaultdict(set)
with PATHS.open() as fh:
    for row in csv.DictReader(fh):
        if row["surface"] == "response":
            path_models[row["path"]].add(row["model"])
prefixes = set()
for p in path_models:
    for i, ch in enumerate(p):
        if ch in ".[{":
            prefixes.add(p[:i])
    prefixes.add(p)


def present_fields(env: dict) -> tuple[set[str], set[str]]:
    """Model.field pairs with a non-empty value, and paths not in today's schema."""
    found: set[str] = set()
    unknown: set[str] = set()

    def walk(o, path: str) -> None:
        if isinstance(o, dict):
            is_map = (path + "{}") in prefixes
            for k, v in o.items():
                if v in (None, "", [], {}, False):
                    continue
                child = f"{path}.{k}" if path else k
                if child not in prefixes and is_map:
                    walk(v, path + "{}")
                    continue
                if child not in prefixes:
                    unknown.add(child)
                    continue
                for m in path_models.get(child, ()):
                    found.add(f"{m}.{k}")
                walk(v, child)
        elif isinstance(o, list):
            for v in o:
                walk(v, path + "[]")

    walk(env, "")
    return found, unknown


BIG_ISSUES = {
    "publisher series codes",
    "group facts",
    "name ambiguity without datasets",
    "alternative is a new question, no base",
    "candidates share a sentence",
}

# Members the v2 answer carries that the mapper fills from v1, counted per part and per answer.
PART_MEMBERS = (
    "tokens",
    "steps",
    "alternatives",
    "open_axes",
    "licence",
    "candidates_total",
    "members",
)


def short(source: str) -> str:
    for prefix in (
        "ai/evals/src/evals/planner_entry/cases/",
        "ai/services/harness/tests/fixtures/",
    ):
        source = source.replace(prefix, "ai:")
    return source.replace("#.searches", "#s").replace("/recording.json", "")[:110]


def kind_of(env: dict) -> list[str]:
    kinds = []
    k = env.get("kind")
    if k == "catalogue":
        return ["catalogue"]
    if k == "declined":
        return [env.get("reason") or "declined"]
    parts = env.get("parts") or []
    statuses = [p.get("status") for p in parts]
    for s in ("definite", "candidates", "no_data", "unsupported"):
        if s in statuses:
            kinds.append(s)
    if len(parts) > 1:
        kinds.append("multi-part")
    if any(p.get("operations") for p in parts):
        kinds.append("operations")
    return kinds


def main() -> None:
    rows = []
    by_kind = collections.Counter()
    by_group = collections.Counter()
    by_door = collections.Counter()
    issue_count = collections.Counter()
    issue_example: dict[str, str] = {}
    gap_fields = collections.Counter()
    dropped_fields = collections.Counter()
    route_fields = collections.Counter()
    unclassified = collections.Counter()
    unknown_paths = collections.Counter()
    carried = collections.Counter()
    alt_relations = collections.Counter()
    lens_rule, lens_cut, steps = [], [], collections.Counter()
    before_b, before_k, after_b, after_k = [], [], [], []
    largest = []
    for line in CORPUS.open():
        rec = json.loads(line)
        env = rec["envelope"]
        group = rec["group"]
        by_group[group] += 1
        door = rec.get("door") or (env.get("query_echo") or {}).get("entry_path") or "unknown"
        by_door[door] += 1
        kinds = kind_of(env)
        for k in kinds:
            by_kind[k] += 1
        answer, issues = to_v2(env)
        for p in answer["parts"]:
            for m in PART_MEMBERS:
                carried[m] += bool(p.get(m))
            carried["alternatives_truncated"] += bool(p.get("alternatives_truncated"))
            carried["warnings_with_severity"] += any(w.get("severity") for w in p["warnings"])
            carried["assumptions_with_detail"] += any(a.get("detail") for a in p["assumptions"])
            carried["departures_with_detail"] += any(d.get("detail") for d in p["departures"])
            carried["coverage_rows_exact"] += bool((p.get("coverage") or {}).get("rows_exact"))
            carried["tokens_with_about"] += any(t.get("about") for t in p["tokens"])
            for a in p.get("alternatives") or []:
                alt_relations[a["relation"]] += 1
        carried["answers_with_route"] += bool(answer.get("route"))
        fields, unknown = present_fields(env)
        for u in unknown:
            unknown_paths[u] += 1
        gaps = set()
        for f in fields:
            model, _, name = f.partition(".")
            cls, _, _ = classify(model, name)
            if cls in ("G", "g"):
                gaps.add(f)
                gap_fields[f] += 1
            elif cls == "D":
                dropped_fields[f] += 1
            elif cls == "R":
                route_fields[f] += 1
            elif cls == "?":
                unclassified[f] += 1
        for cls_name, detail in set(issues):
            issue_count[cls_name] += 1
            issue_example.setdefault(cls_name, f"{rec['source']} ({detail})")
        b = size(env)
        a = size(answer)
        before_b.append(b[0])
        before_k.append(b[1])
        after_b.append(a[0])
        after_k.append(a[1])
        text_rule, _ = render_mcp(answer, cut=False)
        text_cut, step = render_mcp(answer, cut=True)
        lens_rule.append(len(text_rule))
        lens_cut.append(len(text_cut))
        steps[step] += 1
        largest.append((len(text_rule), rec["source"], len(text_cut), step, len(answer["parts"])))
        rows.append(
            {
                "group": group,
                "source": short(rec["source"]),
                "door": door,
                "kinds": "+".join(kinds),
                "no_loss": not gaps and not issues,
                "no_loss_with_small_members": not any(
                    classify(*f.split(".", 1))[0] == "G" for f in gaps
                )
                and not ({i[0] for i in issues} & BIG_ISSUES),
                "gap_fields": ";".join(sorted(gaps)),
                "issues": ";".join(sorted({i[0] for i in issues})),
                "v1_bytes": b[0],
                "v1_keys": b[1],
                "v2_bytes": a[0],
                "v2_keys": a[1],
                "mcp_chars_rule": len(text_rule),
                "mcp_chars_cut": len(text_cut),
                "cut_step": step,
            }
        )

    def dist(xs: list[int]) -> dict:
        xs = sorted(xs)
        return {
            "n": len(xs),
            "min": xs[0],
            "median": statistics.median(xs),
            "p90": xs[int(0.9 * (len(xs) - 1))],
            "max": xs[-1],
        }

    n = len(rows)
    no_loss = sum(r["no_loss"] for r in rows)
    small = sum(r["no_loss_with_small_members"] for r in rows)
    no_gap_field = sum(not r["gap_fields"] for r in rows)
    non_offline = [r for r in rows if r["group"] != "offline"]
    largest.sort(reverse=True)
    result = {
        "envelopes": n,
        "by_group": by_group,
        "by_door": by_door,
        "by_kind": by_kind,
        "no_loss": no_loss,
        "no_loss_share": round(no_loss / n, 3),
        "no_loss_share_if_small_members_added": round(small / n, 3),
        "envelopes_losing_each_gap_field": {
            k: round(v / n, 3) for k, v in gap_fields.most_common()
        },
        "no_gap_field_share": round(no_gap_field / n, 3),
        "no_loss_share_excluding_offline": round(
            sum(r["no_loss"] for r in non_offline) / len(non_offline), 3
        ),
        "issues": {
            k: {"envelopes": v, "example": issue_example[k]} for k, v in issue_count.most_common()
        },
        "gap_fields_present": gap_fields.most_common(),
        "dropped_fields_present": dropped_fields.most_common(),
        "route_fields_present": route_fields.most_common(40),
        "unclassified_present": unclassified.most_common(),
        "paths_not_in_todays_schema": unknown_paths.most_common(30),
        "parts_carrying_member": carried,
        "alternatives_by_relation": alt_relations,
        "size_v1_bytes": dist(before_b),
        "size_v1_keys": dist(before_k),
        "size_v2_bytes": dist(after_b),
        "size_v2_keys": dist(after_k),
        "mcp_chars_stated_rule": dist(lens_rule),
        "mcp_over_limit_stated_rule": sum(x > MCP_LIMIT for x in lens_rule),
        "mcp_chars_with_cut": dist(lens_cut),
        "mcp_over_limit_with_cut": sum(x > MCP_LIMIT for x in lens_cut),
        "cut_steps_used": {CUT_STEPS[k]: v for k, v in sorted(steps.items())},
        "largest_mcp": largest[:8],
    }
    (HERE / "projection-results.json").write_text(json.dumps(result, indent=1, default=str))
    with (HERE / "projection-cases.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k: result[k] for k in list(result)[:9]}, indent=1, default=str))


if __name__ == "__main__":
    main()
