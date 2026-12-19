"""Every live test file runs in some workflow step that gives it a database.

A live test file reads a live DSN environment variable (`os.environ.get`, `os.environ[...]`
or `os.getenv` with a name ending `_LIVE_DSN`) or imports the `live_database` helper, which
reads `DFO_DATASET_STORE_LIVE_DSN`. Without its DSN each such file skips, so `pytest tests`
in ci.yml passes it without running it. A step covers a file when its `run` passes pytest the
file or a directory holding it, and the step's or its job's `env` sets every DSN the file
and the `tests` modules it imports read, since a file can take another's `pytestmark`.
"""

from __future__ import annotations

import ast
import re
import shlex
from collections.abc import Iterator
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = _ROOT / ".github" / "workflows"
_HELPER = "tests.apis.stores.database.live_database"
_HELPER_DSN = "DFO_DATASET_STORE_LIVE_DSN"
_DSN_NAME = re.compile(r"[A-Z][A-Z0-9_]*_LIVE_DSN")


def _environ_name(node: ast.AST) -> str | None:
    """The constant name a call or subscript reads from the environment, or `None`."""
    if isinstance(node, ast.Call) and node.args:
        function = ast.unparse(node.func)
        if function in {"os.environ.get", "environ.get", "os.getenv", "getenv"}:
            argument = node.args[0]
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                return argument.value
    if isinstance(node, ast.Subscript) and ast.unparse(node.value) in {"os.environ", "environ"}:
        key = node.slice
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            return key.value
    return None


def _imports_helper(node: ast.AST) -> bool:
    if isinstance(node, ast.ImportFrom) and node.module is not None:
        return node.module == _HELPER or any(
            f"{node.module}.{alias.name}" == _HELPER for alias in node.names
        )
    if isinstance(node, ast.Import):
        return any(alias.name == _HELPER for alias in node.names)
    return False


def _direct_dsns(path: Path) -> frozenset[str]:
    """The live DSNs the file reads itself or through the `live_database` helper."""
    text = path.read_text()
    # Parsing is the slow part, and a file naming neither the helper nor a DSN reads none.
    if "live_database" not in text and "_LIVE_DSN" not in text:
        return frozenset()
    names: set[str] = set()
    for node in ast.walk(ast.parse(text, filename=str(path))):
        if _imports_helper(node):
            names.add(_HELPER_DSN)
        elif (name := _environ_name(node)) is not None and _DSN_NAME.fullmatch(name):
            names.add(name)
    return frozenset(names)


def _test_imports(path: Path) -> Iterator[Path]:
    """The files of the `tests` modules the file imports from."""
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("tests."):
            base = _ROOT.joinpath(*node.module.split("."))
            candidates = [base.with_suffix(".py"), base / "__init__.py"]
            candidates += [base / f"{alias.name}.py" for alias in node.names]
            yield from (candidate for candidate in candidates if candidate.is_file())


def _dsns_needed(path: Path, seen: set[Path] | None = None) -> frozenset[str]:
    """The live DSNs the file and the `tests` modules it imports read. A file that takes
    another live file's `pytestmark` skips on that file's DSNs too."""
    seen = set() if seen is None else seen
    seen.add(path)
    names = set(_direct_dsns(path))
    for imported in _test_imports(path):
        if imported not in seen:
            names |= _dsns_needed(imported, seen)
    return frozenset(names)


def _live_test_files() -> dict[str, frozenset[str]]:
    """Each live test file, relative to the repository root, with the DSNs it needs. A file
    is live when it reads a DSN or imports the helper itself."""
    found = [*_ROOT.glob("tests/**/test_*.py"), *_ROOT.glob("packages/*/tests/**/test_*.py")]
    return {
        path.relative_to(_ROOT).as_posix(): _dsns_needed(path)
        for path in sorted(found)
        if _direct_dsns(path)
    }


def _pytest_paths(run: str) -> Iterator[str]:
    """The path arguments of each `pytest` call in a step's `run` script."""
    script = run.replace("\\\n", " ")
    for line in script.splitlines():
        try:
            tokens = shlex.split(line, comments=True)
        except ValueError:
            continue
        if "pytest" not in tokens:
            continue
        for token in tokens[tokens.index("pytest") + 1 :]:
            if token in {"|", "||", "&&", ";"}:
                break
            if not token.startswith("-"):
                yield token.split("::", 1)[0].rstrip("/")


def _covering_steps() -> list[tuple[str, frozenset[str], tuple[str, ...]]]:
    """Each workflow step that runs pytest: its name, the env names it sets, and its paths."""
    steps = []
    for workflow in sorted(_WORKFLOWS.glob("*.yml")):
        jobs = yaml.safe_load(workflow.read_text()).get("jobs", {})
        for job_name, job in jobs.items():
            job_env = set(job.get("env", {}))
            for step in job.get("steps", []):
                paths = tuple(_pytest_paths(step.get("run", "")))
                if paths:
                    env = frozenset(job_env | set(step.get("env", {})))
                    steps.append((f"{workflow.name}:{job_name}:{step.get('name')}", env, paths))
    return steps


def _covers(paths: tuple[str, ...], file: str) -> bool:
    return any(file == path or file.startswith(path + "/") for path in paths)


def test_every_live_test_file_runs_in_a_step_that_sets_its_dsns():
    files = _live_test_files()
    steps = _covering_steps()

    uncovered = sorted(
        file
        for file, dsns in files.items()
        if not any(dsns <= env and _covers(paths, file) for _, env, paths in steps)
    )

    assert files, "no live test file found"
    assert uncovered == []
