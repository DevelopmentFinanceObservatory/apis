"""The v2 contract lists exactly the routes whose handlers refuse a foreign Origin.

Every Origin check under `src/dfo_apis/v2` is found: a `check_request_origin` call, or a `json_body`
built without `check_origin=False`, in any shape. Each is attributed to the route handlers that
reach it, directly or through a function or a name defined in the same module. A check no
handler reaches fails the test with its file and line.
"""

import ast
import re
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_V2_SOURCE = _ROOT / "src" / "dfo_apis" / "v2"
DOCUMENT = yaml.safe_load((_ROOT / "contract" / "v2" / "openapi.yaml").read_text(encoding="utf-8"))
# Documented and served by the MCP servers, outside this repository.
_SERVED_ELSEWHERE = {("post", "/v2/mcp")}
# What stands between the phrases of the text on the Origin check that each name routes.
_PHRASES = re.compile(r"^A request to |, | or ")
_METHODS = {"get", "post", "put", "patch", "delete"}
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
# `json_body` itself calls `check_request_origin` for every body it checks.
_CHECK_IMPLEMENTATION = ("checks.py", "json_body")


@dataclass
class Scan:
    """The documented routes whose handlers refuse a foreign Origin, and each check no handler
    reaches, as `file:line`."""

    routes: set[tuple[str, str]] = field(default_factory=set)
    unattributed: list[str] = field(default_factory=list)


def _template(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "{}", path)


def _path(node: ast.expr, constants: dict[str, str]) -> str:
    """The string `node` spells from literals, module constants and `+`, refused otherwise."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _path(node.left, constants) + _path(node.right, constants)
    raise AssertionError(f"cannot read a route path from {ast.dump(node)}")


def _call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        func = node.func
        return func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
    return None


def _checks_origin(node: ast.AST) -> bool:
    """Whether `node` is an Origin check: `check_request_origin(...)`, or `json_body(...)` without
    `check_origin=False`."""
    name = _call_name(node)
    if name == "check_request_origin":
        return True
    if name != "json_body":
        return False
    return not any(
        k.arg == "check_origin" and isinstance(k.value, ast.Constant) and k.value.value is False
        for k in node.keywords
    )


def _in_schema(call: ast.Call) -> bool:
    return not any(
        k.arg == "include_in_schema" and isinstance(k.value, ast.Constant) and not k.value.value
        for k in call.keywords
    )


def _handlers(tree: ast.Module) -> dict[ast.AST, set]:
    """Each route handler in `tree`, with the documented (method, path node) pairs it serves:
    a function under `@<router>.<method>(path)`, or one `add_api_route(path, f, methods=...)`
    registers. A route left out of the schema is a handler with no pair."""
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, _FUNCTIONS)}
    handlers: dict[ast.AST, set] = {}
    for node in ast.walk(tree):
        if isinstance(node, _FUNCTIONS):
            for decorator in node.decorator_list:
                method = getattr(getattr(decorator, "func", None), "attr", None)
                if isinstance(decorator, ast.Call) and method in _METHODS:
                    routes = handlers.setdefault(node, set())
                    if _in_schema(decorator):
                        (target,) = decorator.args
                        routes.add((method, target))
        elif _call_name(node) == "add_api_route":
            path, endpoint = node.args[:2]
            assert isinstance(endpoint, ast.Name) and endpoint.id in functions, ast.dump(node)
            routes = handlers.setdefault(functions[endpoint.id], set())
            if _in_schema(node):
                methods = next(k.value for k in node.keywords if k.arg == "methods")
                for verb in methods.elts:
                    routes.add((verb.value.lower(), path))
    return handlers


def scan(source: str, filename: str) -> Scan:
    """The Origin checks in one module's `source`, attributed to its route handlers."""
    tree = ast.parse(source)
    constants = {
        t.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for t in node.targets
        if isinstance(t, ast.Name) and isinstance(node.value.value, str)
    }
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, _FUNCTIONS)}
    handlers = _handlers(tree)

    def reached(handler: ast.AST) -> tuple[set[ast.AST], set[str]]:
        """The functions and names `handler` reaches through same-module functions."""
        seen, names, todo = {handler}, set(), [handler]
        while todo:
            for node in ast.walk(todo.pop()):
                if isinstance(node, ast.Name):
                    names.add(node.id)
                    target = functions.get(node.id)
                    if target is not None and target not in seen:
                        seen.add(target)
                        todo.append(target)
        return seen, names

    reach = {handler: reached(handler) for handler in handlers}
    result = Scan()
    for node in ast.walk(tree):
        if not _checks_origin(node):
            continue
        enclosing, parent = [], parents.get(node)
        while parent is not None:
            if isinstance(parent, _FUNCTIONS):
                enclosing.append(parent)
            parent = parents.get(parent)
        if any((filename, f.name) == _CHECK_IMPLEMENTATION for f in enclosing):
            continue
        owner = enclosing[0] if enclosing else None
        bound = parents.get(node)
        name = (
            bound.targets[0].id
            if isinstance(bound, ast.Assign) and isinstance(bound.targets[0], ast.Name)
            else None
        )
        serving = [
            handler
            for handler, (seen, names) in reach.items()
            if owner in seen or (name is not None and name in names)
        ]
        if not serving:
            result.unattributed.append(f"{filename}:{node.lineno}")
        for handler in serving:
            result.routes |= {
                (method, _template(_path(path, constants))) for method, path in handlers[handler]
            }
    return result


def _code_scan() -> Scan:
    total = Scan()
    for module in sorted(_V2_SOURCE.rglob("*.py")):
        found = scan(module.read_text(encoding="utf-8"), module.name)
        total.routes |= found.routes
        where = module.relative_to(_ROOT).parent
        total.unattributed += [f"{where}/{line}" for line in found.unattributed]
    return total


def _documented() -> dict[tuple[str, str], dict]:
    return {
        (method, _template(path)): operation
        for path, item in DOCUMENT["paths"].items()
        for method, operation in item.items()
        if method in _METHODS
    }


def _named(phrase: str, documented: Collection[tuple[str, str]]) -> set[tuple[str, str]]:
    """The documented routes that `phrase` of the document's text on the Origin check names."""
    if phrase == "a version request":
        return {("post", "/v2/datasets/{}/versions")} & set(documented)
    if phrase == "a component write":
        return {
            (method, path)
            for method, path in documented
            if method != "get" and path.startswith("/v2/components")
        }
    method, _, path = phrase.rpartition(" ")
    return {
        (verb, each) for verb, each in documented if each == path and method.lower() in ("", verb)
    }


def test_the_document_lists_every_route_that_refuses_a_foreign_origin() -> None:
    documented = _documented()
    found = _code_scan()
    assert not found.unattributed, f"Origin checks no route handler reaches: {found.unattributed}"
    refusing = found.routes
    assert refusing, "no route refuses a foreign Origin, so the scan found nothing"
    reading = {
        key
        for key, operation in documented.items()
        if "Origin" in operation.get("x-reads-headers", [])
    }
    assert refusing <= documented.keys(), refusing - documented.keys()
    assert reading - _SERVED_ELSEWHERE == refusing
    sentence = DOCUMENT["x-request-checks"]["origin"].split(" whose ")[0]
    named = [_named(phrase, documented) for phrase in _PHRASES.split(sentence)[1:]]
    assert all(named), f"a phrase of the origin check names no route: {sentence}"
    assert set().union(*named) == refusing | _SERVED_ELSEWHERE


_SYNTHETIC = """
checked = json_body(allowed_origins=ORIGINS)
skipped = json_body(check_origin=False)
unused = json_body(allowed_origins=ORIGINS)


@router.post("/v2/served")
async def served(body=Depends(checked)): ...


async def added(body=Depends(json_body(allowed_origins=ORIGINS))): ...


async def unrouted(request):
    check_request_origin(request, ORIGINS)


def factory(router):
    router.add_api_route("/v2/added/{id}", added, methods=["PUT"])
"""


def test_an_origin_check_no_handler_reaches_is_reported_with_its_line() -> None:
    found = scan(_SYNTHETIC, "synthetic.py")
    assert found.routes == {("post", "/v2/served"), ("put", "/v2/added/{}")}
    assert found.unattributed == ["synthetic.py:4", "synthetic.py:15"]
