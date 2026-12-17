# /// script
# requires-python = ">=3.12"
# dependencies = ["jsonschema>=4.23"]
# [tool.uv]
# exclude-newer = "7 days"
# ///
"""Check invariant statements and pytest node ids without importing the application."""

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[2]
REGISTER = Path("contract/registries/invariants.json")
SCHEMA = ROOT / "contract/schemas/registry/invariant-register.schema.json"


def baseline_rows(ref: str) -> list[dict]:
    """A first publication has no register. A missing commit is an error."""

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    sha = git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
    if not git("ls-tree", "--name-only", sha, "--", REGISTER.as_posix()):
        return []
    return json.loads(git("show", f"{sha}:{REGISTER.as_posix()}"))


def definitions(path: Path) -> set[str]:
    """Read module-level tests and methods of pytest test classes."""
    tests = set()
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.parse(path.read_bytes(), filename=str(path)).body:
        if isinstance(node, functions) and node.name.startswith("test_"):
            tests.add(node.name)
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for method in node.body:
                if isinstance(method, functions) and method.name.startswith("test_"):
                    tests.add(f"{node.name}::{method.name}")
    return tests


def validate(rows: list[dict], baseline: list[dict], *, root: Path = ROOT) -> None:
    schema = json.loads(SCHEMA.read_text())
    jsonschema.Draft202012Validator(schema).validate(rows)
    previous = {row["id"]: row for row in baseline}
    ids = [row["id"] for row in rows]
    if ids != [f"I-{i:02d}" for i in range(1, len(ids) + 1)] or previous.keys() - set(ids):
        raise ValueError("Keep every published id in order, starting at I-01")
    modules = {}
    for row in rows:
        key = row["id"]
        if row != previous.get(key) and not row["tests"]:
            raise ValueError(f"{key} needs a test id for a new or changed invariant")
        for test in row["tests"]:
            name, node = test.split("::", 1)
            path = root / name
            if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError(f"{key} names a missing test module {name}")
            if path not in modules:
                modules[path] = definitions(path)
            if node not in modules[path]:
                raise ValueError(f"{key} names a missing test function {test}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline")
    args = parser.parse_args()
    try:
        baseline = baseline_rows(args.baseline) if args.baseline else []
        rows = json.loads((ROOT / REGISTER).read_text())
        validate(rows, baseline)
    except (
        OSError,
        ValueError,
        SyntaxError,
        subprocess.CalledProcessError,
        jsonschema.ValidationError,
    ) as error:
        print(f"Invariant register failed. {error}", file=sys.stderr)
        return 1
    print(f"{len(rows)} invariants validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
