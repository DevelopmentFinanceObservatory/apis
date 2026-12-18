"""Every store transaction that `/v2`, the component code and the build steps they call
(`datasets.serving.builds`: keeping, component retention, share holds) open names the deadline
its connection borrow ends by (`deadline=`), so a route that binds a request deadline gives up
a borrow the pool cannot serve by then, and a new call site cannot leave the argument out
unseen."""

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
_BORROWS = frozenset({"transaction", "borrow"})


def _calls_without_deadline(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    return [
        f"{path.relative_to(_ROOT.parent.parent)}:{node.lineno}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _BORROWS
        and not any(keyword.arg in {"deadline", "timeout"} for keyword in node.keywords)
    ]


def test_every_transaction_names_its_deadline():
    sources = sorted(path for package in _PACKAGES for path in package.rglob("*.py"))
    assert sources, _PACKAGES

    missing = [site for path in sources for site in _calls_without_deadline(path)]

    assert missing == []


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("with store.transaction() as tx:\n    pass\n", 1),
        ("with store.transaction(deadline=None) as tx:\n    pass\n", 0),
    ],
    ids=["unnamed", "named"],
)
def test_the_sweep_finds_a_transaction_without_a_deadline(
    tmp_path: Path, monkeypatch, source, found
):
    module = tmp_path / "src" / "dfo_apis" / "v2" / "probe.py"
    module.parent.mkdir(parents=True)
    module.write_text(source)
    monkeypatch.setattr(f"{__name__}._ROOT", tmp_path / "src" / "dfo_apis")

    assert len(_calls_without_deadline(module)) == found
