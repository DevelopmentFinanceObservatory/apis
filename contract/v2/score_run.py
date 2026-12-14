"""Summarise one trial run from its two logs, as JSON.

Usage: python score_run.py <world>

Reads runs/<world>/tools.jsonl and runs/<world>/http.jsonl and prints: tool calls, HTTP
calls per tool call, problems met by code with the call that came next, retries after a
`stop`, retries sooner than `retry_after`, mock_miss count, the largest text, cut events,
and every number and date the tool texts showed, so stated figures can be checked.

Time is the trial's simulated time: tool calls take no time except the waits the tool
simulates (`sim_elapsed_s`). An agent that cannot sleep therefore retries early whenever it
repeats a request between two calls with no wait in them. Wall-clock gaps are reported too.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REGISTRY = {
    k: v
    for k, v in yaml.safe_load((HERE / "openapi.yaml").read_text())["x-problem-registry"].items()
    if isinstance(v, dict)
}
REGISTRY.update({"mock_miss": {"action": "stop"}, "share_of_key_unmatched": {"action": "fix"}})
ID = re.compile(r"\b(?:spec|cv|job|comp)_[0-9A-Za-z]+|rel-\d{8}-\d{3}|https?://\S+")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}Z)?")
NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def when(record: dict) -> datetime:
    return datetime.strptime(record["time"], "%Y-%m-%dT%H:%M:%S.%fZ")


def figures(texts: list[str]) -> tuple[list[str], list[str]]:
    numbers, dates = set(), set()
    for text in texts:
        text = ID.sub(" ", text)
        dates.update(DATE.findall(text))
        text = DATE.sub(" ", text)
        numbers.update(n.replace(",", "") for n in NUMBER.findall(text))
    return sorted(numbers, key=float), sorted(dates)


def main(world: str) -> dict:
    tools = load(HERE / "runs" / world / "tools.jsonl")
    http = load(HERE / "runs" / world / "http.jsonl")
    per_call = [len(t["http"]) for t in tools]
    problems, after_stop, too_soon = [], [], []
    for i, t in enumerate(tools):
        if t.get("tool_problem"):
            nxt = tools[i + 1] if i + 1 < len(tools) else None
            problems.append(
                {
                    "call": i + 1,
                    "tool": t["tool"],
                    "code": t["tool_problem"],
                    "action": (t["structuredContent"] or {}).get("action"),
                    "request": "tool validation after HTTP"
                    if t["http"]
                    else "tool arguments (no HTTP call)",
                    "next_call": {"tool": nxt["tool"], "arguments": nxt["arguments"]}
                    if nxt
                    else None,
                }
            )
        for h in t["http"]:
            code = h.get("code")
            if not code:
                continue
            nxt = tools[i + 1] if i + 1 < len(tools) else None
            action = REGISTRY.get(code, {}).get("action")
            problems.append(
                {
                    "call": i + 1,
                    "tool": t["tool"],
                    "code": code,
                    "action": action,
                    "retry_after": h.get("retry_after"),
                    "request": f"{h['method']} {h['path']}",
                    "next_call": {"tool": nxt["tool"], "arguments": nxt["arguments"]}
                    if nxt
                    else None,
                }
            )
            waited = 0.0
            for j in range(i + 1, len(tools)):
                same = [
                    x
                    for x in tools[j]["http"]
                    if x["method"] == h["method"] and x["path"] == h["path"]
                ]
                if same:
                    entry = {
                        "problem_call": i + 1,
                        "retry_call": j + 1,
                        "code": code,
                        "request": f"{h['method']} {h['path']}",
                        "simulated_wait_s": waited,
                        "wall_gap_s": round((when(tools[j]) - when(t)).total_seconds(), 1),
                    }
                    if action == "stop":
                        after_stop.append(entry)
                    elif action == "retry" and h.get("retry_after") and waited < h["retry_after"]:
                        too_soon.append({**entry, "retry_after": h["retry_after"]})
                    break
                waited += tools[j].get("sim_elapsed_s", 0)
    faults = []
    observed = [
        (h["method"], h["path"], h["status"], h.get("code")) for t in tools for h in t["http"]
    ]
    recorded = [
        (
            h["method"],
            h["path"] + ("?" + h["query"] if h.get("query") else ""),
            h["status"],
            h.get("code"),
        )
        for h in http
    ]
    if not tools or observed != recorded:
        faults.append("Missing or incomplete tool log")
    for h in http:
        code = h.get("code")
        if code == "internal_error" or (
            h["status"] >= 500
            and not (
                (
                    h["status"] == 503
                    and code in {"capacity_exhausted", "model_unavailable"}
                    and world.startswith("J-")
                )
                or (h["status"] == 501 and code == "mock_miss")
                or (
                    world.startswith("T10-")
                    and h["method"] == "GET"
                    and re.fullmatch(
                        r"/v2/datasets/spec_[0-9a-f]{32}/versions/cv_[0-9a-f]{32}/data", h["path"]
                    )
                    and h.get("query") == "format=xlsx"
                    and h["status"] == 503
                    and code == "service_unavailable"
                    and h.get("body", {}).get("cause") == "file_pending"
                )
            )
        ):
            faults.append(f"Unexpected response {h['status']} {code}")
    sizes = []
    for t in tools:
        size = len(json.dumps(t["structuredContent"], ensure_ascii=False, separators=(",", ":")))
        sizes.append(size)
        if size > 6000 or (t["tool"] != "get_skill" and len(t["text"]) > 2000):
            faults.append("Response exceeds the contract limit")
        if t.get("tool_problem") in {"internal_error", "transport_error"}:
            faults.append(t["tool_problem"])
    numbers, dates = figures([t["text"] for t in tools])
    texts = [t["text_length"] for t in tools if t["tool"] != "get_skill"]
    return {
        "world": world,
        "eligible": not faults and not any(h.get("code") == "mock_miss" for h in http),
        "faults": faults,
        "largest_structured": max(sizes, default=0),
        "tool_calls": len(tools),
        "tools": dict(Counter(t["tool"] for t in tools)),
        "http_calls": len(http),
        "http_calls_per_tool_call": per_call,
        "http_calls_per_tool_call_median": statistics.median(per_call) if per_call else 0,
        "problems_by_code": dict(Counter(p["code"] for p in problems)),
        "problems": problems,
        "retries_after_stop": len(after_stop),
        "retries_after_stop_detail": after_stop,
        "retries_sooner_than_retry_after": len(too_soon),
        "retries_sooner_than_retry_after_detail": too_soon,
        "mock_miss": sum(h.get("code") == "mock_miss" for h in http),
        "largest_text": max(texts, default=0),
        "largest_text_note": "get_skill is exempt from the cap and not counted",
        "texts_over_2000": sum(t["text_length"] > 2000 for t in tools if t["tool"] != "get_skill"),
        "cut_events": [
            {"call": i + 1, "tool": t["tool"], **t["cut"]}
            for i, t in enumerate(tools)
            if t.get("cut")
        ],
        "numbers_in_texts": numbers,
        "dates_in_texts": dates,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: score_run.py <world>")
    result = main(sys.argv[1])
    print(json.dumps(result, indent=1, ensure_ascii=False))
    sys.exit(0 if result["eligible"] else 1)
