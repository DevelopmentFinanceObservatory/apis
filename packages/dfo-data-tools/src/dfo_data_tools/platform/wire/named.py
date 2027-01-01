"""Name values in a refusal or warning without printing a whole list or string."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final

MAX_NAMED: Final = 5
MAX_VALUE_CHARS: Final = 256


def cut(value: str, *, max_chars: int = MAX_VALUE_CHARS) -> str:
    """`value`, or its first `max_chars` characters marked with `...` when it is longer.

    A message identifies a string a caller posted through this, so it echoes none whole. A lone
    surrogate, which JSON allows and UTF-8 cannot encode, prints as its `\\udXXX` escape, so the
    result always encodes as UTF-8 and counts against `max_chars` as written."""
    text = value.encode("utf-8", "backslashreplace").decode("utf-8")
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}..."


def named_capped(values: Iterable[str], *, max_chars: int = MAX_VALUE_CHARS) -> str:
    listed = list(values)
    named = ", ".join(cut(value, max_chars=max_chars) for value in listed[:MAX_NAMED])
    if len(listed) > MAX_NAMED:
        named = f"{named} and {len(listed) - MAX_NAMED} more"
    return named
