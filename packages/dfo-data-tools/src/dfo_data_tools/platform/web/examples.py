"""Request examples for the OpenAPI document.

Every operation that takes a JSON body or path or query parameters includes one named example for
each, which the API reference sends from its "Try it" box. `openapi_example` builds one in the
form FastAPI's `openapi_examples` takes on `Body`, `Path` and `Query`, and in the form an
`openapi_extra` parameter object has under `examples`.
`tests/apis/app/openapi/test_openapi_examples.py` sends each operation's examples as one request and
checks that they pass request validation.
"""

from __future__ import annotations

from fastapi.openapi.models import Example


def _holds_none(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, dict):
        return any(_holds_none(item) for item in value.values())
    if isinstance(value, list | tuple):
        return any(_holds_none(item) for item in value)
    return False


def openapi_example(summary: str, value: object) -> dict[str, Example]:
    """One named example: `summary` says what it asks for, `value` is the body or parameter
    value.

    Raises:
        ValueError: `value` has a `None`. FastAPI writes the document with `exclude_none`,
            which would drop it, so a field set to null would reach the document absent.
    """
    if _holds_none(value):
        raise ValueError(f"the example {summary!r} holds a null, which the document would drop")
    return {"example": Example(summary=summary, value=value)}
