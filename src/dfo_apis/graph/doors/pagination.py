"""Version 1 pagination query parsing and OpenAPI."""

from typing import Any

from fastapi import Request
from pydantic import TypeAdapter, ValidationError

from dfo_apis.graph.operations.members import ListRequestInvalid
from dfo_data_tools.platform.web.examples import openapi_example

_LIMIT_INT = TypeAdapter(int)


def page_limit(request: Request, *, default: int, maximum: int) -> int:
    """The `limit` query parameter, `default` where the request names none. It accepts what a
    declared `int` query parameter accepts, through pydantic's lax int coercion: surrounding
    whitespace, a sign, leading zeros, `_` between digits and a zero fraction such as `1.0`.
    The handler reads it from the query string, so a value that is no whole number refuses
    `ListRequestInvalid` at `/limit` as one outside 1 to `maximum` does. A declared `int`
    parameter would refuse through the platform's query validation, which names no pointer."""
    raw = request.query_params.get("limit")
    if raw is None:
        return default
    try:
        value = _LIMIT_INT.validate_python(raw)
    except ValidationError:
        value = None
    if value is not None and 1 <= value <= maximum:
        return value
    raise ListRequestInvalid("/limit", f"limit must be a whole number from 1 to {maximum}")


def limit_openapi(*, default: int, maximum: int) -> dict[str, Any]:
    """The `openapi_extra` documenting the `limit` parameter `page_limit` reads, with its
    bounds."""
    return {
        "parameters": [
            {
                "name": "limit",
                "in": "query",
                "required": False,
                "description": f"items per page, 1 to {maximum}",
                "examples": openapi_example(f"{default} items, the default", default),
                "schema": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": maximum,
                    "default": default,
                    "title": "Limit",
                },
            }
        ]
    }
