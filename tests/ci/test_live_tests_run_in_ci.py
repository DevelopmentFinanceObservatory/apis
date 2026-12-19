"""Every live test file runs in some workflow step that gives it a database, and every
path-filtered workflow starts on a change to the live files it runs.

A test without its DSN skips, so `pytest tests` in ci.yml passes a live file without running
it. A skip reaches a test through a mark or a fixture, so a file is live when:

- it reads a live DSN environment variable (`os.environ.get`, `os.environ[...]` or
  `os.getenv` with a name ending `_LIVE_DSN`, given as a string or as a module-level name
  bound to one), or imports the `live_database` helper, which reads
  `DFO_DATASET_STORE_LIVE_DSN`;
- it imports, absolutely or relatively, `pytestmark` or a fixture from a live `tests`
  module, or a live module itself, so a file that takes another's `pytestmark` is live;
- one of its functions takes, by parameter name, a fixture that a live `conftest.py` above
  it defines.

A file that imports only a plain helper from a live module is not live: no live mark or
fixture reaches its tests, so without a database they fail or pass, and never skip.

A step covers a file when its `run` passes pytest the file or a directory holding it, no
`--ignore` drops it, neither the step nor its job is `if: false`, and the step's or its
job's `env` sets every DSN the file and the `tests` modules it imports read. A workflow with
a `paths` filter must match each live file one of its steps runs, so a change to that file
alone starts the run.

The check parses about 1,400 test modules, which takes about 5 s, once per run. It does
not collect the tests: collecting the whole tree is slower, and a fixture's skip only shows
when the fixture runs. It does not see a DSN
named other than `*_LIVE_DSN`, a DSN name built at run time, a skip a plain helper raises,
a fixture taken through `usefixtures` or `request.getfixturevalue`, a module reached by a
plain `import tests...` statement, or a step that drops a file with `-k` or `--deselect`.
"""

from __future__ import annotations

import ast
import functools
import re
import shlex
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_HELPER = "tests.apis.stores.database.live_database"
_HELPER_DSN = "DFO_DATASET_STORE_LIVE_DSN"
_DSN_NAME = re.compile(r"[A-Z][A-Z0-9_]*_LIVE_DSN")
_ENVIRON_CALLS = {"os.environ.get", "environ.get", "os.getenv", "getenv"}


@dataclass(frozen=True)
class _Import:
    """One import from a `tests` module, resolved to its file. `whole` marks a submodule
    imported by name (`from tests.a import b`)."""

    path: Path
    names: frozenset[str]
    whole: bool


@dataclass(frozen=True)
class _Module:
    dsns: frozenset[str]
    marked: bool
    fixtures: frozenset[str]
    parameters: frozenset[str]
    imports: tuple[_Import, ...]


def _is_fixture(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        "fixture" in ast.unparse(decorator).split("(")[0] for decorator in function.decorator_list
    )


def _module_files(root: Path, dotted: str) -> Iterator[Path]:
    base = root.joinpath(*dotted.split("."))
    yield from (path for path in (base.with_suffix(".py"), base / "__init__.py") if path.is_file())


def _imports(root: Path, path: Path, nodes: list[ast.ImportFrom]) -> Iterator[_Import]:
    for node in nodes:
        if node.level:
            package = path.parents[node.level - 1]
            dotted = ".".join(package.relative_to(root).parts)
            module = f"{dotted}.{node.module}" if node.module else dotted
        elif (node.module or "").startswith("tests."):
            module = node.module
        else:
            continue
        names = frozenset(alias.name for alias in node.names)
        for found in _module_files(root, module):
            yield _Import(found, names, whole=False)
        for name in names:
            for found in _module_files(root, f"{module}.{name}"):
                yield _Import(found, frozenset(), whole=True)


def _environ_key(node: ast.AST) -> ast.Constant | ast.Name | None:
    """The first argument of an environment read, or the key of an `os.environ` subscript."""
    key = None
    if isinstance(node, ast.Call) and node.args and ast.unparse(node.func) in _ENVIRON_CALLS:
        key = node.args[0]
    elif isinstance(node, ast.Subscript) and ast.unparse(node.value) in {"os.environ", "environ"}:
        key = node.slice
    return key if isinstance(key, (ast.Constant, ast.Name)) else None


def _imports_helper(node: ast.AST) -> bool:
    if isinstance(node, ast.ImportFrom) and node.module is not None:
        return node.module == _HELPER or any(
            f"{node.module}.{alias.name}" == _HELPER for alias in node.names
        )
    if isinstance(node, ast.Import):
        return any(alias.name == _HELPER for alias in node.names)
    return False


def _binds_pytestmark(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        return any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in node.targets
        )
    if isinstance(node, ast.ImportFrom):
        return any(alias.name == "pytestmark" for alias in node.names)
    return False


@functools.cache
def _module(root: Path, path: Path) -> _Module:
    text = path.read_text()
    nodes = list(ast.walk(ast.parse(text, filename=str(path))))
    # A DSN read names the DSN in the file, as the read's argument or a name bound to it.
    reads_dsn = "_LIVE_DSN" in text
    bound = {
        target.id: node.value.value
        for node in nodes
        if reads_dsn and isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    dsns: set[str] = set()
    marked = False
    fixtures: set[str] = set()
    parameters: set[str] = set()
    for node in nodes:
        if _imports_helper(node):
            dsns.add(_HELPER_DSN)
        if _binds_pytestmark(node):
            marked = True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            parameters.update(argument.arg for argument in node.args.args + node.args.kwonlyargs)
            if _is_fixture(node):
                fixtures.add(node.name)
        elif reads_dsn and (key := _environ_key(node)) is not None:
            name = bound.get(key.id) if isinstance(key, ast.Name) else key.value
            if isinstance(name, str) and _DSN_NAME.fullmatch(name):
                dsns.add(name)
    imports = [node for node in nodes if isinstance(node, ast.ImportFrom)]
    return _Module(
        dsns=frozenset(dsns),
        marked=marked,
        fixtures=frozenset(fixtures),
        parameters=frozenset(parameters),
        imports=tuple(_imports(root, path, imports)),
    )


def _reachable(root: Path, path: Path) -> set[Path]:
    """The file and every `tests` module it imports, directly or through another."""
    seen, stack = set(), [path]
    while stack:
        current = stack.pop()
        if current not in seen:
            seen.add(current)
            stack.extend(imported.path for imported in _module(root, current).imports)
    return seen


def _dsns_needed(root: Path, path: Path) -> frozenset[str]:
    """The live DSNs the file and the `tests` modules it imports read."""
    return frozenset(name for found in _reachable(root, path) for name in _module(root, found).dsns)


def _live_modules(root: Path, paths: list[Path]) -> set[Path]:
    """The live modules among `paths` and the modules they import. A module is live when it
    reads a live DSN, imports a live module, or imports a name that carries a live skip:
    `pytestmark` or a fixture of a live module, or such a name that module imports."""
    modules = set().union(*(_reachable(root, path) for path in paths)) if paths else set()
    live = {path for path in modules if _module(root, path).dsns}
    carried: dict[Path, frozenset[str]] = {path: frozenset() for path in modules}
    changed = True
    while changed:
        changed = False
        for path in modules:
            module = _module(root, path)
            names = set()
            if path in live:
                names |= module.fixtures | ({"pytestmark"} if module.marked else set())
            for imported in module.imports:
                if not imported.whole:
                    names |= imported.names & carried[imported.path]
            becomes_live = path in live or any(
                imported.path in live if imported.whole else imported.names & carried[imported.path]
                for imported in module.imports
            )
            if becomes_live and path not in live:
                live.add(path)
                changed = True
            if names != carried[path]:
                carried[path] = frozenset(names)
                changed = True
    return live


@functools.cache
def _live_test_files(root: Path = _ROOT) -> dict[str, frozenset[str]]:
    """Each live test file, relative to `root`, with the DSNs it needs."""
    found = [*root.glob("tests/**/test_*.py"), *root.glob("packages/*/tests/**/test_*.py")]
    conftests = [*root.glob("tests/**/conftest.py"), *root.glob("packages/*/tests/**/conftest.py")]
    live_conftests = _live_modules(root, conftests) & set(conftests)
    # Parsing is the slow part: a file that names no DSN, imports no `tests` module and sits
    # under no live conftest cannot be live.
    words = ("_LIVE_DSN", "live_database", "from tests", "from .")
    candidates = [
        path
        for path in found
        if any(word in path.read_text() for word in words)
        or any(conftest.parent in path.parents for conftest in live_conftests)
    ]
    live_modules = _live_modules(root, candidates)
    live = {}
    for path in sorted(candidates):
        above = [
            conftest
            for conftest in live_conftests
            if conftest.parent in path.parents
            and _module(root, conftest).fixtures & _module(root, path).parameters
        ]
        if path in live_modules or above:
            needed = _dsns_needed(root, path).union(*(_dsns_needed(root, c) for c in above))
            live[path.relative_to(root).as_posix()] = needed
    return live


def _pytest_arguments(run: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The path arguments of each `pytest` call in a step's `run` script, and the paths its
    `--ignore` options drop."""
    paths: list[str] = []
    ignored: list[str] = []
    for line in run.replace("\\\n", " ").splitlines():
        try:
            tokens = shlex.split(line, comments=True)
        except ValueError:
            continue
        if "pytest" not in tokens:
            continue
        rest = iter(tokens[tokens.index("pytest") + 1 :])
        for token in rest:
            if token in {"|", "||", "&&", ";"}:
                break
            if token == "--ignore":
                ignored.append(next(rest, "").rstrip("/"))
            elif token.startswith("--ignore="):
                ignored.append(token.split("=", 1)[1].rstrip("/"))
            elif not token.startswith("-"):
                paths.append(token.split("::", 1)[0].rstrip("/"))
    return tuple(paths), tuple(ignored)


@dataclass(frozen=True)
class _Step:
    name: str
    workflow: str
    env: frozenset[str]
    paths: tuple[str, ...]
    ignored: tuple[str, ...]


def _disabled(condition: object) -> bool:
    if condition is False:
        return True
    return isinstance(condition, str) and condition.strip() in {"false", "${{ false }}"}


def _covering_steps(root: Path = _ROOT) -> list[_Step]:
    """Each enabled workflow step that runs pytest."""
    steps = []
    for workflow in sorted((root / ".github" / "workflows").glob("*.yml")):
        jobs = yaml.safe_load(workflow.read_text()).get("jobs", {})
        for job_name, job in jobs.items():
            if _disabled(job.get("if")):
                continue
            job_env = set(job.get("env", {}))
            for step in job.get("steps", []):
                paths, ignored = _pytest_arguments(step.get("run", ""))
                if paths and not _disabled(step.get("if")):
                    steps.append(
                        _Step(
                            name=f"{workflow.name}:{job_name}:{step.get('name')}",
                            workflow=workflow.name,
                            env=frozenset(job_env | set(step.get("env", {}))),
                            paths=paths,
                            ignored=ignored,
                        )
                    )
    return steps


def _under(paths: tuple[str, ...], file: str) -> bool:
    return any(file == path or file.startswith(path + "/") for path in paths)


def _covers(step: _Step, file: str) -> bool:
    return _under(step.paths, file) and not _under(step.ignored, file)


def _glob(pattern: str) -> re.Pattern[str]:
    """A GitHub Actions `paths` pattern as a regular expression."""
    wildcards = {"**/": "(?:.*/)?", "**": ".*", "*": "[^/]*", "?": "[^/]"}
    parts = re.split(r"(\*\*/?|\*|\?)", pattern)
    return re.compile("".join(wildcards.get(part, re.escape(part)) for part in parts))


def _filters(root: Path, workflow: str) -> dict[str, list[str]]:
    """Each event's `paths` list in a workflow, for the events that filter by path."""
    document = yaml.safe_load((root / ".github" / "workflows" / workflow).read_text())
    # YAML 1.1 reads a bare `on` key as true.
    events = document.get("on", document.get(True))
    if not isinstance(events, dict):
        return {}
    return {
        event: config["paths"]
        for event, config in events.items()
        if isinstance(config, dict) and "paths" in config
    }


def _matches(patterns: list[str], file: str) -> bool:
    """Whether a `paths` list starts a run on a change to `file`: the last pattern that
    matches decides, and a `!` pattern excludes."""
    matched = False
    for pattern in patterns:
        if _glob(pattern.removeprefix("!")).fullmatch(file):
            matched = not pattern.startswith("!")
    return matched


def _uncovered(root: Path) -> list[str]:
    steps = _covering_steps(root)
    return sorted(
        file
        for file, dsns in _live_test_files(root).items()
        if not any(dsns <= step.env and _covers(step, file) for step in steps)
    )


def _unfiltered(root: Path) -> list[str]:
    files = _live_test_files(root)
    return sorted(
        f"{step.workflow} {event} paths miss {file}"
        for step in _covering_steps(root)
        for event, patterns in _filters(root, step.workflow).items()
        for file in files
        if _covers(step, file) and not _matches(patterns, file)
    )


def test_every_live_test_file_runs_in_a_step_that_sets_its_dsns():
    assert _live_test_files(), "no live test file found"
    assert _uncovered(_ROOT) == []


def test_each_path_filtered_workflow_starts_on_the_live_files_it_runs():
    assert _unfiltered(_ROOT) == []


_LIVE = (
    "import os\nimport pytest\n"
    'pytestmark = pytest.mark.skipif(not os.environ.get("A_LIVE_DSN"), reason="no DSN")\n'
)
_CONFTEST = (
    'import os\nimport pytest\n@pytest.fixture\ndef db():\n    return os.environ["A_LIVE_DSN"]\n'
)


def _workflow(root: Path, step: dict, paths: list[str]) -> None:
    workflow = {"on": {"push": {"paths": paths}}, "jobs": {"live": {"steps": [step]}}}
    (root / ".github" / "workflows").mkdir(parents=True)
    (root / ".github" / "workflows" / "live.yml").write_text(yaml.safe_dump(workflow))


@pytest.mark.parametrize(
    ("files", "step", "uncovered"),
    [
        ({"tests/x/test_a.py": _LIVE}, {"run": "pytest tests/x"}, []),
        ({"tests/x/test_a.py": _LIVE}, {"run": "pytest tests/y"}, ["tests/x/test_a.py"]),
        (
            {"tests/x/test_a.py": _LIVE, "tests/x/test_b.py": "from .test_a import pytestmark\n"},
            {"run": "pytest tests/x/test_a.py"},
            ["tests/x/test_b.py"],
        ),
        (
            {"tests/x/test_a.py": _LIVE, "tests/x/test_b.py": "from .test_a import helper\n"},
            {"run": "pytest tests/x/test_a.py"},
            [],
        ),
        (
            {
                "tests/x/conftest.py": _CONFTEST,
                "tests/x/test_c.py": "def test_c(db):\n    pass\n",
                "tests/x/test_d.py": "def test_d(tmp_path):\n    pass\n",
            },
            {"run": "pytest tests/y"},
            ["tests/x/test_c.py"],
        ),
        (
            {"tests/x/test_e.py": 'import os\nNAME = "A_LIVE_DSN"\nDSN = os.getenv(NAME)\n'},
            {"run": "pytest tests/y"},
            ["tests/x/test_e.py"],
        ),
        (
            {"tests/x/test_a.py": _LIVE},
            {"run": "pytest tests --ignore=tests/x"},
            ["tests/x/test_a.py"],
        ),
        (
            {"tests/x/test_a.py": _LIVE},
            {"run": "pytest tests/x", "if": False},
            ["tests/x/test_a.py"],
        ),
    ],
    ids=[
        "covered",
        "uncovered",
        "relative-pytestmark",
        "relative-plain-helper",
        "conftest-fixture",
        "dsn-name-in-a-variable",
        "ignored",
        "if-false-step",
    ],
)
def test_the_check_finds_a_live_file_each_way_it_escapes(
    tmp_path: Path, files: dict[str, str], step: dict, uncovered: list[str]
):
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    _workflow(tmp_path, {"name": "live", "env": {"A_LIVE_DSN": "x"}} | step, ["tests/**"])
    assert _uncovered(tmp_path) == uncovered


@pytest.mark.parametrize(
    ("patterns", "missed"),
    [
        (["tests/**"], []),
        (["tests/x/test_a.py"], []),
        (["tests/x/*.py"], []),
        (["src/**"], ["live.yml push paths miss tests/x/test_a.py"]),
        (["tests/**", "!tests/x/**"], ["live.yml push paths miss tests/x/test_a.py"]),
    ],
    ids=["globstar", "exact", "star", "other-tree", "negated"],
)
def test_a_paths_filter_must_match_each_live_file_its_steps_run(
    tmp_path: Path, patterns: list[str], missed: list[str]
):
    (tmp_path / "tests" / "x").mkdir(parents=True)
    (tmp_path / "tests" / "x" / "test_a.py").write_text(_LIVE)
    _workflow(tmp_path, {"env": {"A_LIVE_DSN": "x"}, "run": "pytest tests/x"}, patterns)
    assert _unfiltered(tmp_path) == missed
