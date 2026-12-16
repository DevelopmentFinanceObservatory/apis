"""Every direct ``read_path`` call with a literal path goes through ``answer_view``."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import search.eval.checks as checks_package

CHECKS_DIR = Path(checks_package.__file__).parent
ALLOWED = {"answer_view.py", "base.py"}


def _literal_reads(path: Path) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "read_path"
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    ]


@pytest.mark.parametrize(
    "path",
    sorted(p for p in CHECKS_DIR.glob("*.py") if p.name not in ALLOWED),
    ids=lambda p: p.name,
)
def test_checks_read_literal_paths_through_the_view(path: Path) -> None:
    assert _literal_reads(path) == []
