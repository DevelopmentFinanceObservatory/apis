"""Every write of a slot's check or served frame by the slot pass or the shares door's kept
write runs inside a dataset store transaction fenced by `slot_pass.unservable`.

The guard reads the source of `presentation/shares` and `presentation/store`. A call of a
fenced writer must sit inside a `with <store>.transaction() as <tx>:` block that calls
`unservable(<tx>, ...)` on an earlier line. The fenced writers are the share store's two slot
pass check writes, and the `write` callable `_kept_write` runs, which stores a replace's checks
(`ShareStore.replace_share` with `held`) and its revision's served frames. The read-time check
writes (`record_slot_check`, `claim_slot_check`, `record_served`) are outside the rule: no read
writes a check for a slot the pass keeps."""

from __future__ import annotations

import ast
from pathlib import Path

import dfo_apis.presentation as presentation

# The writer each function may call only under the fence, by enclosing function; `None`
# applies in every function.
_FENCED: dict[str, str | None] = {
    "set_slot_check": None,
    "switch_slot_check": None,
    "write": "_kept_write",
}


def _name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _fenced_tx(node: ast.With, before: int) -> bool:
    """Whether `node` opens a `transaction()` as a name it passes to `unservable` before
    line `before`."""
    names = {
        item.optional_vars.id
        for item in node.items
        if isinstance(item.context_expr, ast.Call)
        and _name(item.context_expr) == "transaction"
        and isinstance(item.optional_vars, ast.Name)
    }
    return any(
        isinstance(inner, ast.Call)
        and _name(inner) == "unservable"
        and inner.args
        and isinstance(inner.args[0], ast.Name)
        and inner.args[0].id in names
        and inner.lineno < before
        for inner in ast.walk(node)
    )


def unfenced_writes(source: str, *, path: str = "<source>") -> list[str]:
    """Each call of a fenced writer in `source` outside a fenced transaction, as
    `path:line function -> writer`."""
    found: list[str] = []

    def visit(node: ast.AST, stack: list[ast.AST]) -> None:
        if isinstance(node, ast.Call) and (writer := _name(node)) in _FENCED:
            functions = [
                n.name for n in stack if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            ]
            scope = _FENCED[writer]
            if (scope is None or scope in functions) and not any(
                isinstance(n, ast.With) and _fenced_tx(n, node.lineno) for n in stack
            ):
                where = functions[-1] if functions else "<module>"
                found.append(f"{path}:{node.lineno} {where} -> {writer}")
        for child in ast.iter_child_nodes(node):
            visit(child, [*stack, node])

    visit(ast.parse(source), [])
    return found


def _sources() -> list[Path]:
    root = Path(presentation.__file__).parent
    return sorted([*(root / "shares").glob("*.py"), *(root / "store").glob("*.py")])


def test_every_slot_check_write_runs_under_the_fence():
    sources = _sources()
    assert any(path.name == "slot_pass.py" for path in sources)

    found = [
        violation
        for path in sources
        for violation in unfenced_writes(path.read_text(), path=path.name)
    ]

    assert found == []


def test_the_guard_finds_a_check_written_outside_the_fence():
    source = """
def settle(store, share_store, holder, version):
    with store.transaction() as tx:
        if unservable(tx, {holder: version}):
            return
        share_store.set_slot_check(share_id="s", slot=1)
    share_store.switch_slot_check(share_id="s", slot=1)
    with store.transaction() as other:
        share_store.set_slot_check(share_id="s", slot=1)
        unservable(other, {holder: version})


def _kept_write(store, write):
    with store.transaction() as tx:
        return write({})
"""

    assert unfenced_writes(source) == [
        "<source>:7 settle -> switch_slot_check",
        "<source>:9 settle -> set_slot_check",
        "<source>:15 _kept_write -> write",
    ]
