"""Request examples for the OpenAPI document, sent by the API reference's "Try it" box."""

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
    """Raises:
    ValueError: `value` has a `None`, which FastAPI's `exclude_none` would drop from the
        document.
    """
    if _holds_none(value):
        raise ValueError(f"the example {summary!r} holds a null, which the document would drop")
    return {"example": Example(summary=summary, value=value)}
