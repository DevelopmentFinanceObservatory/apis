"""Every module that honours a takedown, a withdrawal, or a deleted account is known to the
rollback check: by a migration that shipped with it, or by the `HONOURS` line it holds."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database import migrate

_SRC = Path(migrate.__file__).parents[2]

_MARKERS = re.compile(
    r"\b(datasets\.(withdrawal|version_revocation)"
    r"|presentation\.(component_withdrawal|component_subject))\b"
)
"""The tables whose rows say that something was taken down, withdrawn, or deleted."""

_WRITERS = ("maintenance/", "stores/", "datasets/versions/storage/", "presentation/store/")
"""Operator tasks and the stores themselves. What reads through a store is what honours."""

_BY_MIGRATION = {
    "datasets/analysis/published.py",
    "datasets/doors/stored/description.py",
    "datasets/doors/worker/v2_jobs.py",
    "datasets/serving/builds/component_retention.py",
    "datasets/serving/builds/frame_record.py",
    "datasets/serving/builds/keeping.py",
    "datasets/serving/builds/publication.py",
    "datasets/serving/builds/share_holds.py",
    "datasets/serving/builds/takedown.py",
    "datasets/serving/operations/jobs.py",
    "presentation/components/accounts.py",
    "presentation/components/component_pass.py",
    "presentation/components/mapping.py",
    "presentation/components/withdraw.py",
    "presentation/components/write.py",
    "presentation/reads/retention.py",
    "presentation/shares/search_parts.py",
    "presentation/shares/slot_pass.py",
    "v2/builds.py",
    "v2/citation_links.py",
    "v2/component_render.py",
    "v2/component_writes.py",
    "v2/components.py",
    "v2/datasets.py",
    "v2/derive.py",
    "v2/mount.py",
    "v2/versions.py",
}
"""The modules that read a marker and that the check knows by the marker's migration
(`V2_STATE`). Add one only when it ships with the migration that creates what it reads. A module
that starts to read an older marker states a protection in a `HONOURS` line, since an image can
hold the migration and lack the module."""


def _strings(node: ast.AST) -> list[str]:
    """The string literals under `node` but for docstrings and other bare strings."""
    bare = {id(each.value) for each in ast.walk(node) if isinstance(each, ast.Expr)}
    return [
        each.value
        for each in ast.walk(node)
        if isinstance(each, ast.Constant) and isinstance(each.value, str) and id(each) not in bare
    ]


def _marker_readers(trees: dict[str, ast.Module]) -> set[str]:
    """The modules outside `_WRITERS` that name a marker table in a query, or use a public
    function that does."""
    named = {
        node.name
        for tree in trees.values()
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and not node.name.startswith("_")
        and any(_MARKERS.search(text) for text in _strings(node))
    }

    def reads(tree: ast.Module) -> bool:
        used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        used |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        return bool(used & named) or any(_MARKERS.search(text) for text in _strings(tree))

    return {path for path, tree in trees.items() if not path.startswith(_WRITERS) and reads(tree)}


def _stated(tree: ast.Module) -> set[str]:
    return {
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "HONOURS" for target in node.targets)
    }


def _imported(tree: ast.Module) -> set[str]:
    """The paths of the modules `tree` imports names from."""
    return {
        node.module.removeprefix("dfo_apis.").replace(".", "/") + ".py"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }


def test_every_module_that_honours_a_marker_is_known_to_the_rollback_check():
    trees = {
        path.relative_to(_SRC).as_posix(): ast.parse(path.read_text())
        for path in _SRC.rglob("*.py")
    }
    stating = {path: names for path, tree in trees.items() if (names := _stated(tree))}

    # The check's own queries name every table, so they prove no reader of one.
    del trees["stores/database/migrate.py"]
    named = {
        found[0]
        for tree in trees.values()
        for text in _strings(tree)
        for found in _MARKERS.findall(text)
    }
    assert len(named) == 4
    readers = _marker_readers(trees)
    assert readers - stating.keys() == _BY_MIGRATION
    # A module that states a protection reads a marker, itself or through another that states one.
    for path in stating.keys() - readers:
        assert _imported(trees[path]) & readers & stating.keys(), path

    triggers = {check.trigger for checks in migrate.V2_STATE.values() for check in checks}
    files = {
        *migrate.migration_manifest(),
        *migrate.migration_manifest(presentation_migrate.MIGRATIONS_DIR),
    }
    assert set().union(*stating.values()) == triggers - files
