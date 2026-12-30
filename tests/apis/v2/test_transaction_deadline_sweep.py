"""Static checks on where a store transaction's borrow deadline comes from.

Every store transaction that `/v2`, the component code and the build steps they call
(`datasets.serving.builds`: keeping, component retention, share holds) open names the deadline
its connection borrow ends by (`deadline=`), and none names a literal `None` outside
`_UNBOUNDED`. A named deadline bounds the borrow only where the route binds a request
deadline: route 4 (`/v2/answer`), route 7 (options) and the component reads, routes 17 and 18.
The dataset, definition, derive, build, job and account routes bind none, so their
`bounded_deadline(None)` is `None` and the borrow waits the pool's configured timeout.

The stores those routes share with v1 (`_SHARED_STORES`) read no ambient deadline outside
`_AMBIENT_READERS`: a caller names it, or the `/v2` mount reads them through
`component_render.RequestBoundStore`."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[3] / "src" / "dfo_apis"
_PACKAGES = (
    _ROOT / "v2",
    _ROOT / "presentation" / "components",
    _ROOT / "datasets" / "serving" / "builds",
)
_SHARED_STORES = (
    _ROOT / "datasets" / "serving" / "operations" / "jobs.py",
    _ROOT / "stores" / "specs",
    _ROOT / "stores" / "dataset_records",
    _ROOT / "presentation" / "store",
    _ROOT / "datasets" / "versions" / "storage",
    _ROOT / "stores" / "database",
)
_BORROWS = frozenset({"transaction", "borrow"})
_AMBIENT = frozenset({"bounded_deadline", "request_deadline", "until_deadline"})
_UNBOUNDED = {
    # The lease heartbeat runs on its own thread for as long as the batch runs.
    ("presentation/components/write.py", "renew"),
}
_AMBIENT_READERS = {
    # Search's definition-row writer runs only while `DFO_V2_DEFINITION_ROWS` is on, and its
    # worker thread reads the deadline the answer route binds.
    ("stores/database/definition_rows.py", "_write"),
    ("stores/database/definition_rows.py", "_confirm"),
}


def _sources(*roots: Path) -> list[Path]:
    paths = sorted(
        path for root in roots for path in ([root] if root.is_file() else root.rglob("*.py"))
    )
    assert paths, roots
    return paths


def _site(path: Path, node: ast.AST) -> str:
    return f"{path.relative_to(_ROOT.parent.parent)}:{getattr(node, 'lineno', 0)}"


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _calls_without_deadline(path: Path) -> list[str]:
    """Each borrow in `path` that names no deadline, or a literal `None` outside
    `_UNBOUNDED`."""
    tree = ast.parse(path.read_text(), filename=str(path))
    relative = path.relative_to(_ROOT).as_posix()
    missing: list[str] = []

    def visit(node: ast.AST, function: str | None) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node.name
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _BORROWS
        ):
            named = [k for k in node.keywords if k.arg in {"deadline", "timeout"}]
            if not named or (
                any(_is_none(k.value) for k in named) and (relative, function) not in _UNBOUNDED
            ):
                missing.append(_site(path, node))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, None)
    return missing


def _ambient_reads(path: Path) -> list[str]:
    """Each read of an ambient deadline in `path` outside `_AMBIENT_READERS`."""
    tree = ast.parse(path.read_text(), filename=str(path))
    relative = path.relative_to(_ROOT).as_posix()
    reads: list[str] = []

    def visit(node: ast.AST, function: str | None) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node.name
        if (
            isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id in _AMBIENT)
                or (isinstance(node.func, ast.Attribute) and node.func.attr in _AMBIENT)
            )
            and (relative, function) not in _AMBIENT_READERS
        ):
            reads.append(_site(path, node))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, None)
    return reads


def test_every_v2_transaction_names_its_deadline():
    missing = [site for path in _sources(*_PACKAGES) for site in _calls_without_deadline(path)]

    assert missing == []


def test_the_stores_v2_shares_with_v1_read_no_ambient_deadline():
    reads = [site for path in _sources(*_SHARED_STORES) for site in _ambient_reads(path)]

    assert reads == []


@pytest.mark.parametrize(
    ("relative", "source", "found"),
    [
        ("v2/probe.py", "with store.transaction() as tx:\n    pass\n", 1),
        ("v2/probe.py", "with store.transaction(deadline=None) as tx:\n    pass\n", 1),
        ("v2/probe.py", "with store.transaction(deadline=cut) as tx:\n    pass\n", 0),
        (
            "presentation/components/write.py",
            "def renew():\n    with store.transaction(deadline=None) as tx:\n        pass\n",
            0,
        ),
    ],
    ids=["unnamed", "literal-none", "named", "allowed-unbounded"],
)
def test_the_sweep_finds_a_transaction_without_a_deadline(
    tmp_path: Path, monkeypatch, relative, source, found
):
    module = tmp_path / "src" / "dfo_apis" / relative
    module.parent.mkdir(parents=True)
    module.write_text(source)
    monkeypatch.setattr(f"{__name__}._ROOT", tmp_path / "src" / "dfo_apis")

    assert len(_calls_without_deadline(module)) == found


@pytest.mark.parametrize(
    ("relative", "source", "found"),
    [
        ("stores/specs/probe.py", "deadline = bounded_deadline(None)\n", 1),
        ("stores/specs/probe.py", "with request_deadline(cut):\n    pass\n", 1),
        (
            "stores/specs/probe.py",
            "async def read():\n    async with until_deadline(cut):\n        pass\n",
            1,
        ),
        ("stores/specs/probe.py", "with store.transaction(deadline=cut) as tx:\n    pass\n", 0),
        (
            "stores/database/definition_rows.py",
            "def _write():\n    return bounded_deadline(None)\n",
            0,
        ),
    ],
    ids=["bounded", "bound", "bound-until", "named", "allowed-reader"],
)
def test_the_sweep_finds_an_ambient_read(tmp_path: Path, monkeypatch, relative, source, found):
    module = tmp_path / "src" / "dfo_apis" / relative
    module.parent.mkdir(parents=True)
    module.write_text(source)
    monkeypatch.setattr(f"{__name__}._ROOT", tmp_path / "src" / "dfo_apis")

    assert len(_ambient_reads(module)) == found
