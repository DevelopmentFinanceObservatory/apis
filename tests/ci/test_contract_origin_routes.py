"""The v2 contract lists exactly the routes whose handlers refuse a foreign Origin.

A handler refuses one when it calls `_check_origin` or reads its body through a `json_body`
dependency built without `check_origin=False`, directly or through a helper defined beside it.
"""

import ast
import re
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_V2_SOURCE = _ROOT / "src" / "dfo_apis" / "v2"
DOCUMENT = yaml.safe_load((_ROOT / "contract" / "v2" / "openapi.yaml").read_text(encoding="utf-8"))
# Documented and served by the MCP servers, outside this repository.
_SERVED_ELSEWHERE = {("post", "/v2/mcp")}
_METHODS = {"get", "post", "put", "patch", "delete"}


def _template(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "{}", path)


def _origin_checkers(factory: ast.FunctionDef) -> set[str]:
    """The names in `factory` bound to a `json_body(...)` that checks Origin."""
    names = set()
    for node in ast.walk(factory):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "json_body"
        ):
            skips = any(
                k.arg == "check_origin"
                and isinstance(k.value, ast.Constant)
                and k.value.value is False
                for k in node.value.keywords
            )
            if not skips:
                names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _path(node: ast.expr, constants: dict[str, str]) -> str:
    """The string `node` spells from literals, module constants and `+`, refused otherwise."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _path(node.left, constants) + _path(node.right, constants)
    raise AssertionError(f"cannot read a route path from {ast.dump(node)}")


def _route(decorator: ast.expr, constants: dict[str, str]) -> tuple[str, str] | None:
    """The (method, path) a `@router.<method>(path)` decorator declares, or None for any other
    decorator and for a route left out of the schema."""
    if not (
        isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr in _METHODS
    ):
        return None
    if any(
        k.arg == "include_in_schema" and isinstance(k.value, ast.Constant) and not k.value.value
        for k in decorator.keywords
    ):
        return None
    (target,) = decorator.args
    return decorator.func.attr, _template(_path(target, constants))


def _code_routes() -> set[tuple[str, str]]:
    found = set()
    for module in sorted(_V2_SOURCE.rglob("*.py")):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        constants = {
            t.id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
            for t in node.targets
            if isinstance(t, ast.Name) and isinstance(node.value.value, str)
        }
        for factory in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
            checkers = _origin_checkers(factory)
            nested = {
                n.name: n
                for n in factory.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            # A nested helper that reads a checking body, or calls one that does, refuses too.
            refusing = set(checkers) | {"_check_origin"}
            grew = True
            while grew:
                grew = False
                for name, helper in nested.items():
                    if name not in refusing and _names(helper) & refusing:
                        refusing.add(name)
                        grew = True
            for handler in nested.values():
                if not _names(handler) & refusing:
                    continue
                for decorator in handler.decorator_list:
                    if route := _route(decorator, constants):
                        found.add(route)
    return found


def _documented() -> dict[tuple[str, str], dict]:
    return {
        (method, _template(path)): operation
        for path, item in DOCUMENT["paths"].items()
        for method, operation in item.items()
        if method in _METHODS
    }


def test_the_document_lists_every_route_that_refuses_a_foreign_origin() -> None:
    documented = _documented()
    refusing = _code_routes()
    assert refusing, "no route refuses a foreign Origin, so the scan found nothing"
    reading = {
        key
        for key, operation in documented.items()
        if "Origin" in operation.get("x-reads-headers", [])
    }
    assert refusing <= documented.keys(), refusing - documented.keys()
    assert reading - _SERVED_ELSEWHERE == refusing
    listed = {
        int(n)
        # The route numbers before the condition, not the 2 of /v2.
        for n in re.findall(
            r"(?<![\w/])\d+", DOCUMENT["x-request-checks"]["origin"].split(" whose ")[0]
        )
    }
    assert listed == {documented[key]["x-route"] for key in refusing}
