"""Parse JSON a caller sent, refusing text the store cannot hold.

JSON can write two kinds of text that Postgres refuses in `text` and `jsonb`. Half of a surrogate
pair alone, such as `"\\ud800"`, has no UTF-8 form, so an HTTP client or a response handed the
string raises too. The zero character, `"\\u0000"`, has one, and only the store refuses it. `loads`
refuses both where the text is parsed, with the place the text stands at.

Every body of `/v2`, a page token and a cursor are each parsed through `loads`. FastAPI parses the
body of a route that declares a model itself, so such a route takes
`dfo_data_tools.platform.web.json_body.CheckedBodyRoute` as its route class, or a subclass of it.
A route without that class does not refuse such text.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from dfo_data_tools.platform.wire.validation import pointer_segment

_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")
_UNSTORABLE_WRITTEN = re.compile(rb"\\u(?:0000|[dD][89a-fA-F])")
"""The zero character appears in JSON only escaped, and in UTF-8 so does a surrogate."""


class UnstorableTextError(ValueError):
    """Text the store cannot hold: a lone surrogate or the zero character.

    For a bad member name, `path` leads to the object holding it, since a lone surrogate cannot be
    printed.
    """

    def __init__(self, value: object, path: tuple[str | int, ...], *, character: str) -> None:
        held = "the zero character U+0000" if character == "\x00" else "a lone surrogate"
        super().__init__(f"a text holds {held}, which cannot be stored")
        self.value = value
        self.path = path

    @property
    def pointer(self) -> str:
        return "".join(f"/{pointer_segment(segment)}" for segment in self.path)


def loads(raw: bytes) -> Any:
    """The value of the UTF-8 JSON `raw`, skipping a byte order mark.

    Raises:
        UnstorableTextError: a string or member name has a lone surrogate or the zero character.
        ValueError: `raw` is not UTF-8 or not JSON, or nests too deeply.
    """
    try:
        value = json.loads(raw.decode("utf-8-sig"))
    except RecursionError:
        raise ValueError("the JSON nests deeper than the parser reads") from None
    if _UNSTORABLE_WRITTEN.search(raw):
        _refuse_unstorable(value)
    return value


def _refuse_unstorable(value: object) -> None:
    """The parser joins an escaped pair into one character, so a surrogate left in a string is
    alone. The walk is iterative and keeps one iterator a level.
    """
    names: list[str | int] = []
    levels: list[Iterator[tuple[str | int, object]]] = [iter((("", value),))]
    while levels:
        for name, current in levels[-1]:
            texts = (current,) if isinstance(current, str) else ()
            inside: Iterator[tuple[str | int, object]] | None = None
            if isinstance(current, dict):
                texts, inside = current, iter(current.items())
            elif isinstance(current, list):
                inside = iter(enumerate(current))
            for text in texts:
                if bad := _UNSTORABLE.search(text):
                    raise UnstorableTextError(value, (*names, name)[1:], character=bad[0])
            if inside is not None:
                names.append(name)
                levels.append(inside)
                break
        else:
            levels.pop()
            if names:
                names.pop()


__all__ = ["UnstorableTextError", "loads"]
