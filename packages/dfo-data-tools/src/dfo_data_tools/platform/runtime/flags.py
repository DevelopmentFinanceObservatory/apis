"""Boolean env flags, as Pydantic rejects an empty string and accepts spellings such as "yes"."""

from __future__ import annotations

from collections.abc import Callable


def lenient_bool(*, truthy: frozenset[str], strip: bool = True) -> Callable[[object], object]:
    """A `mode="before"` validator: a string is true only when in `truthy`; non-strings pass
    through.
    """

    def _parse(value: object) -> object:
        if isinstance(value, str):
            raw = value.strip().lower() if strip else value.lower()
            return raw in truthy
        return value

    return _parse
