"""Checks where each skills-index warning helper is called.

The AST sweep records direct helper calls by enclosing function and pins the current call-site set.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
_SEARCH_SRC = _REPO_ROOT / "src" / "search"
# Search's source sits in both trees while it moves into dfo_apis.search; the sweep walks both.
_SEARCH_SRCS = (_SEARCH_SRC, _REPO_ROOT / "src" / "dfo_apis" / "search")

_UNAVAILABLE = "skills_index_unavailable_warning"
_INCOMPLETE = "skills_index_incomplete_warning"
_PAIRED_HELPER_NAMES = frozenset({_UNAVAILABLE, _INCOMPLETE})


class _EnclosingFunctionCallCollector(ast.NodeVisitor):
    """Walks one module's AST, tracking the stack of enclosing function
    names, and records each direct call to a name in `_PAIRED_HELPER_NAMES`
    against the dotted function-name stack it was called from. A call
    outside any function (module level) is never recorded -- neither
    helper is ever called there today, and there is no "enclosing function"
    to key it against.
    """

    def __init__(self) -> None:
        self.calls_by_function: dict[str, set[str]] = {}
        self._stack: list[str] = []

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._stack.append(node.name)
        self.generic_visit(node)
        self._stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name: str | None = None
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
        if name in _PAIRED_HELPER_NAMES and self._stack:
            qualname = ".".join(self._stack)
            self.calls_by_function.setdefault(qualname, set()).add(name)
        self.generic_visit(node)


def _sweep_paired_skills_warning_calls() -> dict[str, set[str]]:
    """Every "relpath::qualname" function anywhere under src/search or src/dfo_apis/search that
    calls skills_index_unavailable_warning and/or
    skills_index_incomplete_warning directly, mapped to the subset of
    {_UNAVAILABLE, _INCOMPLETE} it calls. A function calling neither is
    absent from the map."""
    calls_by_site: dict[str, set[str]] = {}
    for path in sorted(path for root in _SEARCH_SRCS for path in root.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        collector = _EnclosingFunctionCallCollector()
        collector.visit(tree)
        rel_path = path.relative_to(_REPO_ROOT / "src").as_posix().removeprefix("search/")
        for qualname, names in collector.calls_by_function.items():
            calls_by_site[f"{rel_path}::{qualname}"] = names
    return calls_by_site


def test_each_skills_index_warning_is_raised_where_its_response_is_built():
    """`skills_index_unavailable` is raised by every handler that builds a response, and
    `skills_index_incomplete` only by `envelope.make_response`, which reads the response's
    skill matches. Pinning the exact set keeps a sweep that found no call site from passing,
    and makes a new response path a deliberate addition."""
    calls_by_site = _sweep_paired_skills_warning_calls()

    assert calls_by_site == {
        "dfo_apis/search/service/core.py::_quick_no_data": {_UNAVAILABLE},
        "dfo_apis/search/resolve/parts/conjoin.py::assemble_region": {_UNAVAILABLE},
        "dfo_apis/search/resolve/parts/conjoin.py::combine_collapsed": {_UNAVAILABLE},
        "dfo_apis/search/service/entry/raw_text.py::_empty_query_response": {_UNAVAILABLE},
        "dfo_apis/search/service/entry/raw_text.py::_no_variables_response": {_UNAVAILABLE},
        "dfo_apis/search/resolve/records/envelope.py::make_response": {_INCOMPLETE},
    }
