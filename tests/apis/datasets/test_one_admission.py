"""The byte ledger is the one admission for frame memory in `dfo_apis.datasets` and
`dfo_apis.maintenance`.

A `threading` semaphore or condition built anywhere else could bound a frame holder a second
time, as the groupby fold permit did before the ledger priced every fold. Only the ledger
(`ledger.py`) and the work executor's seats (`class_executor.py`) build one, and the operation
task-create pool (`operations/task_create_pool.py`) builds the condition that bounds its queued
creates, which hold no frame.
"""

from __future__ import annotations

import ast
from pathlib import Path

import dfo_apis

_SOURCE = Path(dfo_apis.__file__).parent
# The packages the guard reads, below `_SOURCE`.
_PACKAGES = ("datasets", "maintenance")
_ALLOWED = {
    "datasets/admission/ledger.py",
    "datasets/admission/class_executor.py",
    "datasets/serving/operations/task_create_pool.py",
}
_PRIMITIVES = {"Semaphore", "BoundedSemaphore", "Condition"}


def _primitive_names(tree: ast.Module) -> set[str]:
    """The bare names `tree` imports from `threading` for a primitive."""
    return {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "threading"
        for alias in node.names
        if alias.name in _PRIMITIVES
    }


def _is_primitive(node: ast.expr, *, names: set[str]) -> bool:
    if isinstance(node, ast.Attribute):
        return node.attr in names or (
            node.attr in _PRIMITIVES
            and isinstance(node.value, ast.Name)
            and node.value.id == "threading"
        )
    return isinstance(node, ast.Name) and node.id in names


def _subclasses(trees: dict[str, ast.Module]) -> set[str]:
    """The names of the classes in the package that subclass a primitive."""
    found: set[str] = set()
    for tree in trees.values():
        names = _primitive_names(tree)
        found |= {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef)
            and any(_is_primitive(base, names=names) for base in node.bases)
        }
    return found


def _constructions(source: Path) -> list[str]:
    """`path:line` of each call in `_PACKAGES` under `source` that builds a `threading` semaphore or
    condition, or a class of the package that subclasses one."""
    trees = {
        path.relative_to(source).as_posix(): ast.parse(path.read_text(), filename=str(path))
        for package in _PACKAGES
        for path in sorted((source / package).rglob("*.py"))
    }
    subclasses = _subclasses(trees)
    built: list[str] = []
    for module, tree in trees.items():
        names = _primitive_names(tree) | subclasses
        built += [
            f"{module}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and _is_primitive(node.func, names=names)
        ]
    return built


def test_only_the_ledger_and_the_work_seats_build_a_semaphore_or_condition() -> None:
    built = _constructions(_SOURCE)
    outside = [site for site in built if site.rpartition(":")[0] not in _ALLOWED]

    assert outside == []
    # The scan finds the constructions it allows, so it reads the package it guards.
    assert {site.rpartition(":")[0] for site in built} >= {
        "datasets/admission/class_executor.py",
        "datasets/serving/operations/task_create_pool.py",
    }
