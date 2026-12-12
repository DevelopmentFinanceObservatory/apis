"""Harvest spec1 identity documents from JSON fixtures and the spec-kit vectors.

Walks the given roots for .json, .jsonl and .json.gz files, finds every object that
looks like a spec1 identity document (an `identity_version` of "spec1" beside `shape`),
and writes one JSON line per occurrence to the output file:
{"origin": <repo-relative path>, "pointer": <JSON pointer>, "kind": "fixture",
 "document": <the object>}.

Vectors are written with kind "vector_positive" or "vector_negative", and the vector's
published spec_id where it has one.

Run:
  /home/user/apis/.venv/bin/python harvest_json.py OUT.jsonl
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

ROOTS = {
    "apis": Path("/home/user/apis"),
    "ai": Path("/home/user/developmentfinanceobservatory/ai"),
    "sdk": Path("/home/user/developmentfinanceobservatory/sdk"),
    "website": Path("/home/user/developmentfinanceobservatory/website"),
    "spec-kit": Path("/home/user/developmentfinanceobservatory/spec-kit"),
}
APIS_SUBDIRS = ("tests", "corpus")
SKIP_DIRS = {"node_modules", ".git", ".venv", "__pycache__", "dist", "build", ".next"}
VECTORS = ROOTS["spec-kit"] / "vectors" / "identity"


def _walk(obj, pointer=""):
    if isinstance(obj, dict):
        if obj.get("identity_version") == "spec1" and "shape" in obj:
            yield pointer, obj
        for k, v in obj.items():
            yield from _walk(v, f"{pointer}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{pointer}/{i}")


def _load(path: Path):
    name = path.name
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        text = fh.read()
    if "spec1" not in text:
        return []
    if name.endswith(".jsonl") or name.endswith(".jsonl.gz"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return [json.loads(text)]


def _files(repo: str, root: Path):
    starts = [root / s for s in APIS_SUBDIRS] if repo == "apis" else [root]
    for start in starts:
        for dirpath, dirnames, filenames in os.walk(start):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            if repo == "spec-kit" and Path(dirpath).resolve() == VECTORS.resolve():
                continue
            for f in filenames:
                if f.endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz")):
                    yield Path(dirpath) / f


def main(out: str) -> None:
    n = 0
    with open(out, "w", encoding="utf-8") as fh:
        for vf in sorted(VECTORS.glob("*.json")):
            v = json.loads(vf.read_text())
            doc = v.get("input")
            raw = v.get("input_bytes")
            fh.write(
                json.dumps(
                    {
                        "origin": f"spec-kit/vectors/identity/{vf.name}",
                        "pointer": "/input" if doc is not None else "/input_bytes",
                        "kind": f"vector_{v['classification']}",
                        "document": doc,
                        "input_bytes": raw,
                        "published_spec_id": v.get("spec_id"),
                        "failure_category": v.get("failure_category"),
                    }
                )
                + "\n"
            )
            n += 1
        for repo, root in ROOTS.items():
            for path in _files(repo, root):
                try:
                    values = _load(path)
                except (ValueError, UnicodeDecodeError, OSError):
                    continue
                for i, value in enumerate(values):
                    for pointer, doc in _walk(value):
                        rel = f"{repo}/{path.relative_to(root)}"
                        if len(values) > 1:
                            pointer = f"[line {i + 1}]{pointer}"
                        fh.write(
                            json.dumps(
                                {
                                    "origin": rel,
                                    "pointer": pointer,
                                    "kind": "fixture",
                                    "document": doc,
                                }
                            )
                            + "\n"
                        )
                        n += 1
    print(f"wrote {n} records to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
