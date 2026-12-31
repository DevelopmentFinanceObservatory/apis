"""Served-answer conformance: whether one response matches its operation in the strict contract.

`check` finds the operation by path template (the template with the most literal segments wins),
then checks the status against the operation's declared responses, the content type against
that status's `content`, a JSON body (`application/json` or any `+json` type) against the
declared schema under JSON Schema 2020-12 with its `format`s (`_FORMATS`), and the declared response headers: present when the
document marks them `required`, and matching their schema when present. A header the response does
not declare is a violation too, but for those of `_ANY_RESPONSE_HEADERS`. Bodies of other media
types (event streams, CSV, PNG, HTML) are left unvalidated. A `default` response covers only
statuses of 400 and above, since every operation's `default` is a problem.

A problem body's `status` equals the HTTP status, and its `code` is one the operation lists in
`x-problem-codes` or one of the document's `x-common-problem-codes`. A response from the
composed app (`composed=True`, see `is_composed`) also carries each of `COMPOSED_HEADERS` its
response declares, since the composed app's outer layer sets them and the `/v2` app alone does
not. That layer leaves `x-dfo-trace-id` off a response a shared cache may store, one whose
`Cache-Control` holds `public`.

The conftest beside this module applies `check` to every response a test receives.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import httpx
import jsonschema

from dfo_data_tools.platform.web import app as web_app
from tests.apis.v2.support import STRICT_CONTRACT

# A path under one of these prefixes that matches no template is itself a violation.
SCOPED_PREFIXES = ("/v2", "/internal/presentation", "/internal/graph")
_METHODS = frozenset({"get", "put", "post", "delete", "patch", "head", "options", "trace"})
_MAX_SCHEMA_ERRORS = 5
COMPOSED_HEADERS = frozenset({"x-dfo-commit", "x-dfo-trace-id"})
_TRACE_ID = "x-dfo-trace-id"
# Headers any response can have undeclared: those of HTTP and CORS, the three whose component in the
# document says every origin response has them, `Cache-Tag` and
# `X-Accel-Buffering`, which the edge and a proxy read, `Allow`, which the document's description
# gives every 405, and `X-Robots-Tag`, which every response at a public address has
# (`dfo_apis.public_edge`).
_ANY_RESPONSE_HEADERS = COMPOSED_HEADERS | {
    "allow",
    "cache-tag",
    "content-encoding",
    "content-length",
    "content-type",
    "server-timing",
    "strict-transport-security",
    "transfer-encoding",
    "vary",
    "x-accel-buffering",
    "x-robots-tag",
}
# `create_app` replaces the app's `build_middleware_stack` with this function's closure, which
# adds the layer that sets `COMPOSED_HEADERS`.
_COMPOSED_STACK = f"{web_app._install_trace_id_outermost_middleware_stack.__qualname__}.<locals>."


def is_composed(app: object) -> bool:
    """Whether `app` is an app `create_app` composed, whose outer layer sets
    `COMPOSED_HEADERS`."""
    stack = getattr(app, "build_middleware_stack", None)
    return getattr(stack, "__qualname__", "").startswith(_COMPOSED_STACK)


MODES = frozenset({"off", "report", "enforce"})


def mode(environ: Mapping[str, str]) -> str:
    """The check's mode, `DFO_V2_CONFORMANCE` in `environ`: `enforce` when it is unset.

    Raises:
        ValueError: the variable holds a value outside `MODES`.
    """
    value = environ.get("DFO_V2_CONFORMANCE", "enforce")
    if value not in MODES:
        raise ValueError(f"DFO_V2_CONFORMANCE must be off, report or enforce, not {value!r}")
    return value


@dataclass(frozen=True)
class Violation:
    operation: str
    status: int
    kind: str
    detail: str
    method: str = ""
    path: str = ""

    def record(self) -> dict[str, Any]:
        return asdict(self)


@functools.cache
def _strict_document() -> dict[str, Any]:
    return json.loads(STRICT_CONTRACT.read_text(encoding="utf-8"))


_FORMATS = jsonschema.FormatChecker()
"""The formats `jsonschema` checks with no further package, and `date-time`, which it leaves
unchecked without one."""
_RFC_3339 = re.compile(
    r"\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})", re.ASCII
)


@_FORMATS.checks("date-time", raises=ValueError)
def _is_date_time(value: object) -> bool:
    """Whether a string is an RFC 3339 date-time. Any other value is the type's to refuse."""
    if not isinstance(value, str):
        return True
    if not _RFC_3339.fullmatch(value):
        return False
    datetime.fromisoformat(value.upper())
    return True


class _Contract:
    """One document's compiled path templates and cached validators."""

    def __init__(self, document: Mapping[str, Any]) -> None:
        self.document = document
        templates = []
        for template, item in document.get("paths", {}).items():
            segments = template.strip("/").split("/") if template != "/" else []
            literal = sum(1 for s in segments if not s.startswith("{"))
            pattern = re.sub(r"\\\{[^/]+?\\\}", "[^/]+", re.escape(template))
            templates.append(
                (-literal, -len(segments), template, re.compile(f"{pattern}\\Z"), item)
            )
        templates.sort(key=lambda entry: entry[:3])
        self._templates = [(template, regex, item) for _, _, template, regex, item in templates]
        # The first path segments any template or scoped prefix starts with, so a path under
        # none of them is out of scope without a match.
        self.roots = frozenset(
            path.split("/")[1] for path in (*document.get("paths", {}), *SCOPED_PREFIXES)
        )
        self._validators: dict[int, jsonschema.Draft202012Validator] = {}
        self.common_codes = frozenset(document.get("x-common-problem-codes", {}).get("codes", ()))

    @functools.lru_cache(maxsize=4096)  # noqa: B019 - one instance per document, kept for the run
    def match(self, path: str) -> tuple[str, Mapping[str, Any]] | None:
        for template, regex, item in self._templates:
            if regex.match(path):
                return template, item
        return None

    def resolve(self, node: Mapping[str, Any]) -> Mapping[str, Any]:
        while isinstance(ref := node.get("$ref"), str) and ref.startswith("#/"):
            target: Any = self.document
            for part in ref[2:].split("/"):
                target = target[part.replace("~1", "/").replace("~0", "~")]
            node = target
        return node

    def validator(self, schema: Mapping[str, Any]) -> jsonschema.Draft202012Validator:
        key = id(schema)
        if (found := self._validators.get(key)) is None:
            root = {**schema, "components": self.document.get("components", {})}
            found = jsonschema.Draft202012Validator(root, format_checker=_FORMATS)
            self._validators[key] = found
        return found


@functools.cache
def _strict_contract() -> _Contract:
    return _Contract(_strict_document())


_contracts: dict[int, _Contract] = {}


def _contract(document: Mapping[str, Any] | None) -> _Contract:
    if document is None:
        return _strict_contract()
    key = id(document)
    if (found := _contracts.get(key)) is None or found.document is not document:
        found = _contracts[key] = _Contract(document)
    return found


def in_scope(path: str, *, document: Mapping[str, Any] | None = None) -> bool:
    """Whether a response to `path` is checked: the path matches a template or sits under one of
    `SCOPED_PREFIXES`."""
    contract = _contract(document)
    root = path.split("/", 2)[1] if path.startswith("/") else ""
    if root not in contract.roots:
        return False
    if contract.match(path) is not None:
        return True
    return any(path.startswith(f"{p}/") for p in SCOPED_PREFIXES)


def check(
    method: str,
    path: str,
    response: httpx.Response,
    *,
    document: Mapping[str, Any] | None = None,
    composed: bool = False,
) -> list[Violation]:
    """Every way `response` to `method path` breaks the contract `document`, by default the
    strict one. The body is validated only when `response` has been read."""
    try:
        body: bytes | None = response.content
    except httpx.ResponseNotRead:
        body = None
    return check_parts(
        method,
        path,
        response.status_code,
        response.headers,
        body,
        document=document,
        composed=composed,
    )


def check_parts(
    method: str,
    path: str,
    status: int,
    headers: httpx.Headers | Mapping[str, str],
    body: bytes | None,
    *,
    document: Mapping[str, Any] | None = None,
    composed: bool = False,
) -> list[Violation]:
    """`check` over a response's parts; `body` is None when it was not read. `composed` says
    the response came from the composed app, which sets `COMPOSED_HEADERS`."""
    contract = _contract(document)
    method = method.lower()
    headers = httpx.Headers(headers)

    def violation(operation: str, kind: str, detail: str) -> Violation:
        return Violation(operation, status, kind, detail, method.upper(), path)

    matched = contract.match(path)
    if matched is None:
        if status in (404, 405) or not in_scope(path, document=document):
            return []
        return [violation("", "undeclared_path", f"no template matches {path}")]
    template, item = matched
    operation = item.get(method)
    if operation is None and method == "head":
        operation = item.get("get")
    if not isinstance(operation, Mapping):
        # The document declares no CORS preflights, so an undeclared OPTIONS goes unchecked.
        if status == 405 or method == "options":
            return []
        return [violation(f"{method.upper()} {template}", "undeclared_method", method.upper())]
    operation_id = operation.get("operationId") or f"{method.upper()} {template}"

    declared = operation.get("responses", {})
    entry = declared.get(str(status)) or declared.get(f"{status // 100}XX")
    if entry is None and status >= 400:
        entry = declared.get("default")
    if entry is None:
        keys = ", ".join(declared)
        return [violation(operation_id, "undeclared_status", f"declared: {keys}")]
    entry = contract.resolve(entry)

    found = _header_violations(contract, entry, headers, composed=composed)
    found += _content_violations(
        contract, operation, status, entry, headers, body, head=method == "head"
    )
    return [violation(operation_id, kind, detail) for kind, detail in found]


def _header_violations(
    contract: _Contract, entry: Mapping[str, Any], headers: httpx.Headers, *, composed: bool
) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    shared = "public" in (t.strip().lower() for t in headers.get("cache-control", "").split(","))
    declared = entry.get("headers", {})
    known = _ANY_RESPONSE_HEADERS | {name.lower() for name in declared}
    found.extend(
        ("undeclared_header", name)
        for name in headers
        if name not in known and not name.startswith("access-control-")
    )
    for name, raw in declared.items():
        spec = contract.resolve(raw)
        value = headers.get(name)
        if value is None:
            outer = name.lower() in COMPOSED_HEADERS and not (shared and name.lower() == _TRACE_ID)
            if spec.get("required") or (composed and outer):
                found.append(("missing_header", name))
            continue
        schema = spec.get("schema")
        if not isinstance(schema, Mapping):
            continue
        instance: object = value
        if contract.resolve(schema).get("type") == "integer":
            try:
                instance = int(value)
            except ValueError:
                found.append(("header_value", f"{name}: {value!r} is not an integer"))
                continue
        if error := jsonschema.exceptions.best_match(
            contract.validator(schema).iter_errors(instance)
        ):
            found.append(("header_value", f"{name}: {value!r} fails {_explain(error)}"))
    return found


def _explain(error: jsonschema.ValidationError) -> str:
    """The failing keyword and its expectation, with each `oneOf` or `anyOf` alternative's
    closest error, kept short where the message would quote a large instance."""
    if error.context:
        branches: dict[int, list[jsonschema.ValidationError]] = {}
        for sub in error.context:
            branches.setdefault(sub.schema_path[0], []).append(sub)
        parts = []
        for branch, errors in sorted(branches.items()):
            closest = jsonschema.exceptions.best_match(errors)
            if closest is not None:
                parts.append(f"[{branch}] {closest.json_path}: {_explain(closest)}")
        return f"{error.validator}: " + " | ".join(parts)
    if len(error.message) <= 200:
        return error.message
    return f"{error.validator} {str(error.validator_value)[:120]}"


def _media_type(headers: httpx.Headers) -> str | None:
    value = headers.get("content-type")
    return value.split(";", 1)[0].strip().lower() if value else None


def _declared_media(content: Mapping[str, Any], media: str) -> Mapping[str, Any] | None:
    if media in content:
        return content[media]
    kind = media.split("/", 1)[0]
    return content.get(f"{kind}/*") or content.get("*/*")


def _is_json(media: str) -> bool:
    return media == "application/json" or media.endswith("+json")


def _content_violations(
    contract: _Contract,
    operation: Mapping[str, Any],
    status: int,
    entry: Mapping[str, Any],
    headers: httpx.Headers,
    body: bytes | None,
    *,
    head: bool,
) -> list[tuple[str, str]]:
    content = entry.get("content") or {}
    media = _media_type(headers)
    if not content:
        if body:
            return [("undeclared_content", f"{media or 'no content type'}, {len(body)} bytes")]
        return []
    if media is None:
        if body == b"" or head:
            return []
        return [("content_type", f"none sent; declared: {', '.join(content)}")]
    declared = _declared_media(content, media)
    if declared is None:
        return [("content_type", f"{media}; declared: {', '.join(content)}")]
    schema = declared.get("schema")
    if head or body is None or not _is_json(media) or not isinstance(schema, Mapping):
        return []
    try:
        instance = json.loads(body)
    except ValueError as error:
        return [("body_not_json", str(error))]
    errors = sorted(contract.validator(schema).iter_errors(instance), key=lambda e: e.json_path)
    found = [
        ("body_schema", f"{error.json_path}: {_explain(error)}")
        for error in errors[:_MAX_SCHEMA_ERRORS]
    ]
    if status >= 400 and media == "application/problem+json" and isinstance(instance, dict):
        found += _problem_violations(contract, operation, status, instance)
    return found


def _problem_violations(
    contract: _Contract, operation: Mapping[str, Any], status: int, problem: Mapping[str, Any]
) -> list[tuple[str, str]]:
    """A problem whose `status` is not the HTTP status, or whose `code` the operation does not
    list in `x-problem-codes` and the document does not list as common."""
    found: list[tuple[str, str]] = []
    if problem.get("status") != status:
        found.append(("problem_status", f"body status {problem.get('status')!r}"))
    code = problem.get("code")
    listed = contract.common_codes | frozenset(operation.get("x-problem-codes", ()))
    if code not in listed:
        found.append(("problem_code", f"{code!r} is not in x-problem-codes"))
    return found
