"""Check the model-request keys of captured runs.

Usage: python check_keys.py RUN1.prompts.jsonl [RUN2.prompts.jsonl]

1. For every Extraction call, whether the key the live recorder writes
   (`tests/fixtures/record.py:211`, `fixture_key` over the system prompt as sent, with the
   year filled in) is in the bank, against the key the replayer reads
   (`tests/fixtures/__init__.py:347`, the system prompt with the year put back to `[[YEAR]]`).
2. Scans prompts and system prompts for dates, years, uuids, long hex ids, epoch times and
   clock times.
3. With two files: the key sequence of each case in each run, and keys present in one run only.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import sys

BANK = "/home/user/apis/tests/fixtures/llm_responses.json"
PATTERNS = {
    "iso_date": r"\b20\d\d-\d\d-\d\d\b",
    "year_2026": r"\b2026\b",
    "year_2025": r"\b2025\b",
    "uuid": r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    "hex32+": r"\b[0-9a-f]{32,}\b",
    "epoch_s": r"\b1[6-9]\d{8}\b",
    "clock_time": r"\b\d\d:\d\d:\d\d\b",
}


def load(path: str):
    systems: dict[str, str] = {}
    rows = []
    for line in open(path, encoding="utf-8"):
        record = json.loads(line)
        if record["system"] is not None:
            systems[record["system_sha1"]] = record["system"]
        rows.append(record)
    return systems, rows


def main() -> None:
    bank = json.load(open(BANK, encoding="utf-8"))
    systems, rows = load(sys.argv[1])
    out: dict[str, object] = {"calls": len(rows), "distinct_system_prompts": len(systems)}
    extraction = [r for r in rows if r["key"].startswith("Extraction@")]
    recorder_hits = 0
    for r in extraction:
        sent = systems[r["system_sha1"]]
        prefix = r["key"].split(":")[0]
        recorder_key = (
            prefix + ":" + hashlib.sha1((sent + "\x01" + r["prompt"]).encode()).hexdigest()
        )
        recorder_hits += recorder_key in bank
    out["extraction_calls"] = len(extraction)
    out["extraction_replay_key_in_bank"] = sum(r["key"] in bank for r in extraction)
    out["extraction_recorder_key_in_bank"] = recorder_hits
    out["extraction_system_sent_contains_2026"] = sum(
        "2026" in systems[r["system_sha1"]] for r in extraction
    )
    scan = {}
    for name, pattern in PATTERNS.items():
        scan[name] = {
            "prompts": sum(1 for r in rows if re.search(pattern, r["prompt"])),
            "system_prompts": sum(1 for s in systems.values() if re.search(pattern, s)),
        }
    out["volatile_token_scan"] = scan
    examples = {}
    for name in ("iso_date", "year_2026", "uuid", "hex32+"):
        for r in rows:
            m = re.search(PATTERNS[name], r["prompt"])
            if m:
                start = max(0, m.start() - 80)
                examples[name] = {
                    "key": r["key"][:40],
                    "context": r["prompt"][start : m.end() + 40],
                }
                break
    out["examples"] = examples
    if len(sys.argv) > 2:
        _, rows2 = load(sys.argv[2])
        by_case1 = collections.defaultdict(list)
        by_case2 = collections.defaultdict(list)
        for r in rows:
            by_case1[r["nodeid"]].append(r["key"])
        for r in rows2:
            by_case2[r["nodeid"]].append(r["key"])
        out["cases_key_sequence_differs"] = sorted(
            c for c in by_case1 if by_case1[c] != by_case2.get(c)
        )
        out["cases_key_multiset_differs"] = sorted(
            c for c in by_case1 if sorted(by_case1[c]) != sorted(by_case2.get(c, []))
        )
        k1 = {r["key"] for r in rows}
        k2 = {r["key"] for r in rows2}
        out["keys_only_in_run1"] = len(k1 - k2)
        out["keys_only_in_run2"] = len(k2 - k1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
