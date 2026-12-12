"""Find the resolve-response members that untyped consumer code reads, by name.

The SDK (both languages) and `ai` read the resolve envelope as plain JSON, so a type checker
cannot see which members they use. This pass lists every string literal that names a member of
today's resolve response or its stream events, in a key position:

- Python (AST): `x["name"]`, `x.get("name")`, `"name" in x`, and a string literal passed to any
  call (the consumers read through helpers such as `text(block, "name")`).
- TypeScript (tokens): `x.name`, `x["name"]`, `'name' in x`, and a quoted literal passed to a
  call.

Only files that read the envelope are scanned: a file must contain at least two of the anchor
names below, which occur nowhere but in a resolve response. Test files are skipped.

Run from the repo root:
    SEARCH_GRAPH_BASE=https://graph.offline.invalid \
      .venv/bin/python docs/design-review/experiments/answer-projection/grep_reads.py

Reads the path catalogue `v1_paths.py` writes, and writes `grep_reads.json` to the scratchpad.
"""

from __future__ import annotations

import ast
import csv
import json
import re
from collections import Counter
from pathlib import Path

SCRATCH = Path("/tmp/claude-0/s/798083557427/scratchpad/answer-projection")
CONSUMERS = Path("/home/user/developmentfinanceobservatory")

ANCHORS = {
    "rendered_sentence",
    "restatement",
    "sentence_plan",
    "entity_refs",
    "reading_entries",
    "reading_assumptions",
    "query_echo",
    "no_data",
    "unsupported",
    "resolved",
    "departures",
    "assumptions",
    "candidates",
}

# Consumer -> source roots to scan.
ROOTS = {
    "sdk-python": [CONSUMERS / "sdk/python/src/dfo"],
    "sdk-typescript": [CONSUMERS / "sdk/typescript/src"],
    "ai": [CONSUMERS / "ai/services", CONSUMERS / "ai/packages"],
    "website": [CONSUMERS / "website/src"],
}

SKIP_PARTS = {
    "tests",
    "test",
    "__tests__",
    "node_modules",
    "_sync",
    "generated",
    "_generated",
    "testkit",
}


def v1_names() -> set[str]:
    names: set[str] = set()
    with (SCRATCH / "v1_paths.csv").open() as fh:
        for row in csv.DictReader(fh):
            names.add(row["path"].rsplit(".", 1)[-1].replace("[]", "").replace("{}", ""))
    return names


def python_reads(path: Path, names: set[str]) -> list[tuple[str, int, str]]:
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError:
        return []
    out: list[tuple[str, int, str]] = []

    def lit(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in names:
            return node.value
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            if (name := lit(node.slice)) is not None:
                out.append((name, node.lineno, "subscript"))
        elif isinstance(node, ast.Call):
            for arg in node.args:
                if (name := lit(arg)) is not None:
                    out.append((name, node.lineno, "call-arg"))
        elif isinstance(node, ast.Compare) and any(
            isinstance(o, (ast.In, ast.NotIn)) for o in node.ops
        ):
            if (name := lit(node.left)) is not None:
                out.append((name, node.lineno, "in"))
        elif isinstance(node, ast.Tuple) and node.elts and (name := lit(node.elts[0])) is not None:
            # require_members(obj, (("name", "type"), ...))
            if len(node.elts) == 2 and isinstance(node.elts[1], ast.Constant):
                out.append((name, node.lineno, "member-spec"))
    return out


TS_ACCESS = re.compile(r"(?:\?\.|\.)([a-z_][a-z0-9_]*)\b")
TS_INDEX = re.compile(r"\[\s*['\"]([a-z_][a-z0-9_]*)['\"]\s*\]")
TS_IN = re.compile(r"['\"]([a-z_][a-z0-9_]*)['\"]\s+in\s")
TS_ARG = re.compile(r"[(,]\s*['\"]([a-z_][a-z0-9_]*)['\"]\s*[,)]")


def ts_reads(path: Path, names: set[str]) -> list[tuple[str, int, str]]:
    out: list[tuple[str, int, str]] = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith(("//", "*", "/*", "import ")):
            continue
        for how, rx in (
            ("access", TS_ACCESS),
            ("index", TS_INDEX),
            ("in", TS_IN),
            ("call-arg", TS_ARG),
        ):
            for m in rx.finditer(line):
                if m.group(1) in names:
                    out.append((m.group(1), lineno, how))
    return out


def scan() -> list[dict[str, object]]:
    names = v1_names()
    rows: list[dict[str, object]] = []
    for consumer, roots in ROOTS.items():
        for root in roots:
            for path in sorted(root.rglob("*")):
                if path.suffix not in {".py", ".ts", ".tsx"} or SKIP_PARTS & set(path.parts):
                    continue
                if re.search(r"\.(test|spec)\.tsx?$", path.name):
                    continue
                text = path.read_text(errors="replace")
                if sum(1 for a in ANCHORS if a in text) < 2:
                    continue
                reads = python_reads(path, names) if path.suffix == ".py" else ts_reads(path, names)
                for name, line, how in reads:
                    rows.append(
                        {
                            "consumer": consumer,
                            "name": name,
                            "file": str(path.relative_to(CONSUMERS)),
                            "line": line,
                            "how": how,
                        }
                    )
    return rows


def main() -> None:
    rows = scan()
    (SCRATCH / "grep_reads.json").write_text(json.dumps(rows))
    for consumer in ROOTS:
        mine = [r for r in rows if r["consumer"] == consumer]
        files = {r["file"] for r in mine}
        print(
            f"{consumer}: {len(mine)} reads, {len({r['name'] for r in mine})} names, {len(files)} files"
        )
    print(Counter(r["name"] for r in rows if r["consumer"] == "ai").most_common(30))


if __name__ == "__main__":
    main()
