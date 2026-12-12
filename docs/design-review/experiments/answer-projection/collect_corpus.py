"""Collect every recorded v1 resolve response into one de-duplicated corpus.

Sources:
- `offline`: the eval corpus answered offline by `dump_offline_test.py` (scratchpad `offline/`).
- `website`: the website's search test fixtures, printed by `website_fixtures.ts` (bun).
- `ai`: every JSON file under the `ai` clone, searched for resolve envelopes at any depth
  (eval recordings keep them under `searches[].envelope` and `_meta`).
- `sdk`: every JSON file under the `sdk` clone.
- `apis-tests`: every JSON or JSONL file under `apis/tests`.

An envelope is an object whose `kind` is `resolution`, `declined` or `catalogue` and which has
`diagnostics` or `schema_version`. Envelopes are de-duplicated on their canonical JSON with the
volatile diagnostics (trace id, timings, build) removed; the first source wins.

Run from the repo root after the dump and the bun step:
    .venv/bin/python docs/design-review/experiments/answer-projection/collect_corpus.py
Writes `corpus.jsonl` to the scratchpad and prints counts by source.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

SCRATCH = Path("/tmp/claude-0/s/798083557427/scratchpad/answer-projection")
CONSUMERS = Path("/home/user/developmentfinanceobservatory")
APIS = Path(__file__).resolve().parents[4]
KINDS = {"resolution", "declined", "catalogue"}


def envelopes(value: object, at: str):
    if isinstance(value, list):
        for i, item in enumerate(value):
            yield from envelopes(item, f"{at}[{i}]")
    elif isinstance(value, dict):
        if isinstance(value.get("kind"), str) and value["kind"] in KINDS and ("diagnostics" in value or "schema_version" in value):
            yield at, value
            return
        for k, v in value.items():
            yield from envelopes(v, f"{at}.{k}")


def key(env: dict) -> str:
    env = copy.deepcopy(env)
    diag = env.get("diagnostics")
    if isinstance(diag, dict):
        for k in ("trace_id", "timing_ms", "engine_build", "llm_usage"):
            diag.pop(k, None)
    return hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()


def load_json(path: Path) -> list[object]:
    opener = gzip.open if path.suffix == ".gz" else open
    try:
        with opener(path, "rt") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError):
        return []
    if path.name.endswith((".jsonl", ".jsonl.gz")):
        out = []
        for line in text.splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out
    try:
        return [json.loads(text)]
    except json.JSONDecodeError:
        return []


def main() -> None:
    seen: dict[str, dict] = {}
    found: Counter[str] = Counter()

    def add(group: str, source: str, env: dict, extra: dict | None = None) -> None:
        found[group] += 1
        k = key(env)
        if k not in seen:
            seen[k] = {"group": group, "source": source, "envelope": env, **(extra or {})}

    for path in sorted((SCRATCH / "offline").glob("*.json")):
        rec = json.loads(path.read_text())
        if rec.get("response"):
            add(
                "offline",
                f"corpus/{rec['case']}",
                rec["response"],
                {"events": rec["events"], "door": rec["door"]},
            )
        else:
            found["offline-refused-before-answer"] += 1

    for line in (SCRATCH / "website_envelopes.jsonl").read_text().splitlines():
        rec = json.loads(line)
        add("website", rec["source"], rec["envelope"])

    for group, root in (
        ("ai", CONSUMERS / "ai"),
        ("sdk", CONSUMERS / "sdk"),
        ("apis-tests", APIS / "tests"),
    ):
        for path in sorted(root.rglob("*")):
            if "node_modules" in path.parts or not path.is_file():
                continue
            if not path.name.endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz")):
                continue
            for doc in load_json(path):
                for at, env in envelopes(doc, ""):
                    add(group, f"{path.relative_to(root.parent)}#{at}", env)

    with (SCRATCH / "corpus.jsonl").open("w") as fh:
        for rec in seen.values():
            fh.write(json.dumps(rec) + "\n")
    unique = Counter(rec["group"] for rec in seen.values())
    print("envelopes found (with duplicates):", dict(found))
    print("unique envelopes by first source:", dict(unique), "total", len(seen))


if __name__ == "__main__":
    main()
