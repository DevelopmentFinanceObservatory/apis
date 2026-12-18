"""Every direct ``read_path`` call with a literal path goes through ``answer_view``."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import search.eval.checks as checks_package

CHECKS_DIR = Path(checks_package.__file__).parent
ALLOWED = {"answer_view.py", "base.py"}


def _is_reader(node: ast.expr) -> bool:
    return (isinstance(node, ast.Name) and node.id == "read_path") or (
        isinstance(node, ast.Attribute) and node.attr == "read_path"
    )


def _reader_names(tree: ast.AST) -> set[str]:
    """Every local name bound to ``read_path`` by an import (with or without ``as``) or a plain assignment."""
    names = {"read_path"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names |= {a.asname for a in node.names if a.name == "read_path" and a.asname}
        elif isinstance(node, ast.Assign) and _is_reader(node.value):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


def _path_argument(call: ast.Call) -> ast.expr | None:
    if len(call.args) > 1:
        return call.args[1]
    return next((k.value for k in call.keywords if k.arg == "path"), None)


def _literal_reads_in(source: str) -> list[int]:
    tree = ast.parse(source)
    names = _reader_names(tree)
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        if not ((isinstance(callee, ast.Name) and callee.id in names) or _is_reader(callee)):
            continue
        arg = _path_argument(node)
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            lines.append(node.lineno)
    return lines


def _literal_reads(path: Path) -> list[int]:
    return _literal_reads_in(path.read_text())


@pytest.mark.parametrize(
    "source",
    [
        "read_path(n, 'asked', ctx)",
        "base.read_path(n, 'asked', ctx)",
        "read_path(n, path='asked', ctx=ctx)",
        "base.read_path(n, path='asked', ctx=ctx)",
        "from search.eval.checks.base import read_path as rp\nrp(n, 'asked', ctx)",
        "from search.eval.checks.base import read_path as rp\nrp(n, path='asked', ctx=ctx)",
        "reader = read_path\nreader(n, 'asked', ctx)",
        "import search.eval.checks.base as b\nb.read_path(n, 'asked', ctx)",
    ],
)
def test_the_guard_flags_every_literal_read_form(source: str) -> None:
    assert _literal_reads_in(source) == [source.count("\n") + 1]


def test_the_guard_ignores_a_path_chosen_at_run_time() -> None:
    assert _literal_reads_in("read_path(n, chosen, ctx)\nb.read_path(n, path=chosen)") == []


@pytest.mark.parametrize(
    "path",
    sorted(p for p in CHECKS_DIR.glob("*.py") if p.name not in ALLOWED),
    ids=lambda p: p.name,
)
def test_checks_read_literal_paths_through_the_view(path: Path) -> None:
    assert _literal_reads(path) == []
