"""Every warning code the engine can emit is one the v2 contract declares or one
`served_warnings.DROPPED` leaves out with a reason, and every param the engine sends with a
declared code is one the contract lists for it."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import pytest

from dfo_apis.contract import warning_codes, warning_params
from dfo_apis.v2.answer.served_warnings import DROPPED, NOT_EMITTED, PUBLIC_DETAIL
from dfo_data_tools.assembler.mint.provenance import WARNING_KIND_BY_CODE
from search.engine.codes import WARNING_CODES
from tests.apis.search.guards.test_codes_registry import (
    _MINTED_WARNING_CODES,
    _WARNING_CLASS_TARGETS,
    _module_string_constants,
    _resolve_dotted_target,
    _search_source_paths,
    _warning_import_bindings,
)
from tests.apis.v2.support import contract

type _Function = ast.FunctionDef | ast.AsyncFunctionDef


def test_every_engine_warning_code_is_declared_or_dropped() -> None:
    assert sorted(WARNING_CODES - warning_codes() - DROPPED.keys()) == []


def test_a_dropped_code_is_an_engine_code_the_contract_does_not_declare() -> None:
    assert sorted(DROPPED.keys() - WARNING_CODES) == []
    assert sorted(DROPPED.keys() & warning_codes()) == []
    assert all(reason.strip() for reason in DROPPED.values())
    assert sorted(PUBLIC_DETAIL.keys() - warning_codes()) == []


def test_the_codes_dropped_as_not_emitted_are_the_dropped_codes_no_engine_path_emits() -> None:
    not_emitted = {code for code, reason in DROPPED.items() if reason == NOT_EMITTED}
    assert sorted(not_emitted) == sorted(DROPPED.keys() - _MINTED_WARNING_CODES)


def _codes_of_built_warnings() -> set[str]:
    """The code of each warning the materialiser and Datasets make: a dict display or a call
    with a `code` and a `severity`, a `code_warning` call, or the `code` of a `Finding` class. A
    code held in a variable that is no module constant is one passed on from such a place."""
    root = Path(__file__).parents[4]
    sources = [
        path
        for folder in (
            "packages/dfo-data-tools/src/dfo_data_tools/materialise",
            "src/dfo_apis/datasets",
        )
        for path in (root / folder).rglob("*.py")
    ]
    trees = [ast.parse(path.read_text(encoding="utf-8")) for path in sources]
    constants = {
        target.id: node.value.value
        for tree in trees
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    found: set[str] = set()
    for node in (node for tree in trees for node in ast.walk(tree)):
        members: dict[object, ast.expr]
        match node:
            case ast.Dict():
                members = {
                    key.value: value
                    for key, value in zip(node.keys, node.values, strict=True)
                    if isinstance(key, ast.Constant)
                }
            case ast.ClassDef(bases=[ast.Name(id="Finding")], body=body):
                members = {
                    target.id: statement.value
                    for statement in body
                    if isinstance(statement, ast.Assign)
                    for target in statement.targets
                    if isinstance(target, ast.Name)
                }
                members |= {"severity": members["code"]} if "code" in members else {}
            case ast.Call(func=ast.Name(id="code_warning"), args=[code]):
                members = {"code": code, "severity": code}
            case ast.Call():
                members = {word.arg: word.value for word in node.keywords}
            case _:
                continue
        if {"code", "severity"} <= members.keys():
            match members["code"]:
                case ast.Constant(value=str(code)):
                    found.add(code)
                case ast.Name(id=name) if name.isupper():
                    found.add(constants[name])
    return found


def test_every_warning_code_a_build_can_write_is_declared() -> None:
    """A version's facts have the warnings its build made, and an imported version's those of
    its stored manifest, whose codes `WARNING_KIND_BY_CODE` lists."""
    built = _codes_of_built_warnings()
    assert {"members_left_out", "places_or_donors_overlap", "empty_result"} <= built
    declared = contract()["x-warning-codes"].keys()
    assert sorted((built | WARNING_KIND_BY_CODE.keys()) - declared) == []


class _ParamNames:
    """The keys an expression for a warning's `params` can hold, read from the source: a dict
    display, a conditional, a comprehension over a tuple of names, a name's assignments in its
    function, a call's returned expressions, or an object's `params` property. Any other form
    fails the sweep."""

    def __init__(self, trees: list[ast.Module]) -> None:
        self._functions: dict[str, list[_Function]] = defaultdict(list)
        self._properties: dict[str, list[_Function]] = defaultdict(list)
        for tree in trees:
            for node in ast.walk(tree):
                if isinstance(node, _Function.__value__):
                    decorators = [ast.unparse(d) for d in node.decorator_list]
                    kind = self._properties if "property" in decorators else self._functions
                    kind[node.name].append(node)

    def of(self, expr: ast.expr | None, within: _Function) -> set[str]:
        match expr:
            case ast.Constant(value=None):
                return set()
            case ast.Dict(keys=keys, values=values):
                names: set[str] = set()
                for key, value in zip(keys, values, strict=True):
                    if key is None:
                        names |= self.of(value, within)
                    else:
                        assert isinstance(key, ast.Constant), ast.unparse(expr)
                        names.add(str(key.value))
                return names
            case ast.IfExp(body=body, orelse=orelse):
                return self.of(body, within) | self.of(orelse, within)
            case ast.Call(func=ast.Name(id=name)):
                return self._returned(self._functions[name])
            case ast.Attribute(attr="params"):
                return self._returned(self._properties["params"])
            case ast.DictComp(
                key=ast.Name(id=key),
                generators=[
                    ast.comprehension(target=ast.Name(id=target), iter=ast.Tuple(elts=elts))
                ],
            ) if key == target:
                assert all(isinstance(e, ast.Constant) for e in elts), ast.unparse(expr)
                return {str(e.value) for e in elts}  # ty: ignore[unresolved-attribute]
            case ast.Name(id=name):
                return self._assigned(name, within)
        raise AssertionError(f"cannot read the params {ast.unparse(expr) if expr else expr!r}")

    def _returned(self, functions: list[_Function]) -> set[str]:
        (function,) = functions
        returns = [n.value for n in ast.walk(function) if isinstance(n, ast.Return)]
        assert returns, function.name
        return set().union(*(self.of(value, function) for value in returns))

    def _assigned(self, name: str, within: _Function) -> set[str]:
        """The keys the assignments of `name` and of its items in `within` give it. Its other
        uses may only pass it on as a `params` argument or test it: any other could add a key."""
        names: set[str] = set()
        found = False
        read: set[int] = set()
        for node in ast.walk(within):
            targets = node.targets if isinstance(node, ast.Assign) else []
            if isinstance(node, ast.AnnAssign):
                targets = [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id == name:
                    names |= self.of(node.value, within)  # ty: ignore[unresolved-attribute]
                    found = True
                    read.add(id(target))
                elif (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == name
                ):
                    assert isinstance(target.slice, ast.Constant), ast.unparse(target)
                    names.add(str(target.slice.value))
                    read.add(id(target.value))
            if isinstance(node, ast.keyword) and node.arg == "params":
                read |= {id(part) for part in _branches(node.value)}
        assert found, f"{name} is not assigned in {within.name}"
        for node in ast.walk(within):
            assert not (isinstance(node, ast.Name) and node.id == name) or id(node) in read, (
                f"cannot read the use of {name} at line {node.lineno} in {within.name}"
            )
        return names


def _branches(expr: ast.expr) -> list[ast.expr]:
    """`expr`, or the parts of the conditional it is."""
    return [expr.test, expr.body, expr.orelse] if isinstance(expr, ast.IfExp) else [expr]


_COPIED_WITH_PARAMS = {
    "_dedupe_merged_warnings": "elected_shape_no_data",
    "state_reelected_reading": "elected_shape_no_data",
}
"""The code of the warning each engine function copies with other params, by function name."""


def _params_displays(tree: ast.Module) -> set[int]:
    """The dict displays of `tree` with a `params` key, by id."""
    return {
        id(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        and any(isinstance(key, ast.Constant) and key.value == "params" for key in node.keys)
    }


def _copied_params(function: _Function, names: _ParamNames) -> tuple[set[str], set[int]]:
    """The keys `function` gives the params of a warning it copies
    (`model_copy(update={"params": ...})`), leaving out those the warning already has, and the
    `update` displays read, by id."""
    keys: set[str] = set()
    read: set[int] = set()
    for call in ast.walk(function):
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and call.func.attr == "model_copy"
        ):
            continue
        for update in (k.value for k in call.keywords if k.arg == "update"):
            if not isinstance(update, ast.Dict):
                continue
            for key, value in zip(update.keys, update.values, strict=True):
                if not (isinstance(key, ast.Constant) and key.value == "params"):
                    continue
                read.add(id(update))
                if isinstance(value, ast.Dict):
                    own = f"{ast.unparse(call.func.value)}.params or {{}}"
                    added = [
                        (k, v)
                        for k, v in zip(value.keys, value.values, strict=True)
                        if k is not None or ast.unparse(v) != own
                    ]
                    value = ast.Dict(keys=[k for k, _ in added], values=[v for _, v in added])
                keys |= names.of(value, function)
    return keys, read


def _emitted_params() -> dict[str, set[str]]:
    """The params each warning code is built with, or copied with, across the engine's sources."""
    trees = [ast.parse(path.read_text(), filename=str(path)) for path in _search_source_paths()]
    constants: dict[str, str] = {}
    for tree in trees:
        constants |= _module_string_constants(tree)
    names = _ParamNames(trees)
    emitted: dict[str, set[str]] = defaultdict(set)
    for tree in trees:
        bindings = _warning_import_bindings(tree)
        assert bindings is not None
        unread = _params_displays(tree)
        for function in ast.walk(tree):
            if not isinstance(function, _Function.__value__):
                continue
            copied, read = _copied_params(function, names)
            if read:
                emitted[_COPIED_WITH_PARAMS[function.name]] |= copied
                unread -= read
            for call in ast.walk(function):
                if (
                    not isinstance(call, ast.Call)
                    or _resolve_dotted_target(call.func, bindings) not in _WARNING_CLASS_TARGETS
                ):
                    continue
                keywords = {k.arg: k.value for k in call.keywords}
                if "params" not in keywords:
                    continue
                code = keywords["code"]
                value = code.value if isinstance(code, ast.Constant) else constants[code.id]  # ty: ignore[unresolved-attribute]
                emitted[str(value)] |= names.of(keywords["params"], function)
        assert not unread, "a dict with a `params` key is no `model_copy` update the sweep reads"
    return emitted


@pytest.mark.parametrize(
    "body",
    [
        "params.update(build='b')",
        "params |= {'build': 'b'}",
        "params.setdefault('build', 'b')",
        "params[name] = 'b'",
        "_fill(params)",
    ],
)
def test_the_params_sweep_fails_on_a_way_of_adding_a_key_it_cannot_read(body: str) -> None:
    source = (
        "def f(name):\n    params = {'axis': 'origin'}\n    %s\n    return Warning(params=params)"
    )
    for line, readable in (("params['why'] = 'w'", True), (body, False)):
        tree = ast.parse(source % line)
        (function,) = tree.body
        assert isinstance(function, ast.FunctionDef)
        names = _ParamNames([tree])
        params = ast.Name(id="params", ctx=ast.Load())
        if readable:
            assert names.of(params, function) == {"axis", "why"}
        else:
            with pytest.raises(AssertionError):
                names.of(params, function)


def test_the_contract_lists_exactly_the_params_the_engine_sends_with_each_declared_code() -> None:
    emitted = _emitted_params()
    assert emitted["whole_total_available"], "the sweep found no params"
    # A code a build writes too has the params of a version's warning, which no answer sends.
    built = _codes_of_built_warnings()
    codes = (WARNING_CODES & warning_codes()) - {code for code in built if not emitted[code]}
    rows = contract()["x-warning-codes"]
    listed = {c: set(warning_params()[c]) for c in codes}
    # The contract describes under `x-` a param that a version alone has.
    for code in codes & built:
        listed[code] -= {p for p in listed[code] - emitted[code] if f"x-{p}" in rows[code]}
    assert {c: sorted(emitted[c]) for c in codes if emitted[c]} == {
        c: sorted(params) for c, params in listed.items() if params
    }
