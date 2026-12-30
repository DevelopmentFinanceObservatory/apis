"""Parse JSON a caller sent, refusing text the store cannot hold.

JSON can write two kinds of text that Postgres refuses in `text` and `jsonb`. Half of a surrogate
pair alone, such as `"\\ud800"`, has no UTF-8 form, so an HTTP client or a response handed the
string raises too. The zero character, `"\\u0000"`, has one, and only the store refuses it. `loads`
refuses both where the text is parsed, with the place the text stands at.

A request body, a page token and a cursor are each parsed through `loads`. FastAPI parses the
body of a route that declares a model itself, so such a route takes
`dfo_data_tools.platform.web.json_body.CheckedBodyRoute` as its route class, or a subclass of it.
"""

from __future__ import annotations

import json
import re
from typing import Any

from dfo_data_tools.platform.wire.validation import pointer_segment

_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")
_UNSTORABLE_WRITTEN = re.compile("\\\\u(?:0000|[dD][89a-fA-F])|[\ud800-\udfff]")
"""An unstorable character in JSON text: the zero character, which JSON takes only escaped, or a
surrogate, escaped or as itself. A whole escaped pair matches too, and so does the text after an
escaped backslash."""


class UnstorableTextError(ValueError):
    """A string or a member name of the parsed JSON holds text the store cannot hold. The message
    says which: a lone surrogate or the zero character.

    `path` is the member names and list positions that lead to the string in `value`, the whole
    parsed JSON. For a bad member name, `path` leads to the object that holds it, since a lone
    surrogate cannot be printed."""

    def __init__(self, value: object, path: tuple[str | int, ...], *, character: str) -> None:
        held = "the zero character U+0000" if character == "\x00" else "a lone surrogate"
        super().__init__(f"a text holds {held}, which cannot be stored")
        self.value = value
        self.path = path

    @property
    def pointer(self) -> str:
        """`path` as a JSON Pointer (RFC 6901)."""
        return "".join(f"/{pointer_segment(segment)}" for segment in self.path)


def loads(raw: bytes) -> Any:
    """The value of the JSON `raw`, as `json.loads` gives it.

    Raises:
        UnstorableTextError: a string or a member name of the value holds a lone surrogate or the
            zero character.
        ValueError: what `json.loads` raises for `raw`.
    """
    # `json.loads` reads bytes as this text.
    text = raw.decode(json.detect_encoding(raw), "surrogatepass")
    value = json.loads(text)
    if _UNSTORABLE_WRITTEN.search(text):
        _refuse_unstorable(value)
    return value


def _refuse_unstorable(value: object) -> None:
    """Raise for the first unstorable text of `value`, parsed JSON. The parser joins an escaped
    pair into one character, so a surrogate left in a string is alone."""
    left: list[tuple[tuple[str | int, ...], object]] = [((), value)]
    while left:
        path, current = left.pop()
        texts: list[str] = []
        if isinstance(current, str):
            texts = [current]
        elif isinstance(current, dict):
            texts = list(current)
            left.extend(((*path, name), member) for name, member in reversed(current.items()))
        elif isinstance(current, list):
            left.extend(((*path, i), current[i]) for i in reversed(range(len(current))))
        for text in texts:
            if bad := _UNSTORABLE.search(text):
                raise UnstorableTextError(value, path, character=bad[0])


__all__ = ["UnstorableTextError", "loads"]
