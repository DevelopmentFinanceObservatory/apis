"""Decode a publish body's JSON a slice of rows at a time, so the rows of a body never live as
Python objects all at once.

`decode_publish_body` walks the top-level object of the body's text with the standard
library's scanner (`json.JSONDecoder.scan_once` for each member's value, `scanstring` for
each key), following `json.decoder.JSONObject` and `JSONArray` step for step, so a body that
`json.loads` refuses is refused with the same message at the same position. Every member other
than `rows` is decoded whole, once the walk has found that it ends within what is left of
`MEMBERS_MAX_CHARS` (`PublishMembersTooLong` past it), a top-level array's members and a
top-level value that is no object included. `rows` is decoded one row at a time and handed on in slices of at
most `ROW_SLICE_CHARS` characters of JSON text or `ROW_SLICE_ROWS` rows, whichever comes first,
or of one row alone when it spans more: a slice is checked before a row that would include it past
`ROW_SLICE_CHARS` is decoded. The row bound keeps a slice of short rows from containing more objects
than a slice of long ones. A slice's decoded rows have at most `SLICE_DECODED_MAX_BYTES`, and the
members other than rows at most `MEMBERS_DECODED_MAX_BYTES`, which together fit the 128 MiB base
of `pricing.publish_charge`.

Each row is bounded before it is decoded (`PublishRowTooLong` past its bound). A row shaped as
`publish_models.PublishRow` allows, an object of at most `MAX_ROW_WIDTH` members whose values
are scalars or objects of at most `MAX_UNIT_ENTRIES` members, nested at most two levels below
the row and with no array (`ROW_SHAPE`), decodes when it spans at most `ROW_MAX_CHARS`
characters, the widest row the schema admits. Its decode has at most four bytes for each
of its characters, a string's widest, beside at most 111 objects and 814 strings. Any other
row, which the model refuses, decodes only when it ends within `OFF_SHAPE_ROW_MAX_CHARS`
characters, so its decode has at most 32 times that (2 MiB), and its slice is checked at once,
so no slice has two of them.

Each slice is checked as `PublishFrameRequest` checks its rows: the raw-key bounds
(`publish_models.check_row_keys`), each row against `publish_models.PublishRow` with its
index offset by the rows before the slice, then the unit bounds
(`publish_models.check_row_units`). Every other member is validated by the route's body
field with an empty `rows` in place of the posted one. The first error and any `schema_version`
error are all `dfo_data_tools.platform.wire.validation.validation_problem` reads, so the refusal gives the code,
pointer and detail the whole-body model gives: errors of members before `rows` in the model's
field order, then the rows' first error by the model's precedence (a raw-key refusal, then more
than `MAX_ROWS` rows, then the first row that fails its type, then the unit bounds), then the
rest. A syntax error anywhere in the body outranks every validation error, as with `json.loads`,
so validation errors are raised only once the walk has reached the body's end.

A slice that validates is built with `Frame.build`, and only its Arrow table is kept. Once the
walk ends the tables are concatenated and `build_frame_from_arrow` sorts the rows and checks
their grains once over the whole frame, as `dfo_data_tools.materialise.output.formats.read_frame1` does. A grammar
refusal is kept, not raised: the first cell a slice refuses is the first the whole frame's
`Frame.build` would refuse, a slice's duplicate grain gives way to a cell refusal in a later
slice, and the caller raises it after the checks `publish_frame` makes before its build. No
slice is built once a validation error is found or the rows pass `ceiling`.

`Frame.build` takes the role keys, which a body may post after its rows. The slices are built
during the walk with the `role_keys` member decoded before `rows`, and when that differs from
the validated `role_keys`, as when the body posts `role_keys` after `rows` or posts it twice,
the rows are walked a second time from their recorded start and built with the validated ones.

One difference from `json.loads` stays: the walker takes the top-level object and the `rows`
array off the C scanner's recursion, so a member nested within two levels of the scanner's
recursion limit decodes here where `json.loads` raises `RecursionError`. The model then refuses
any such member.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, TypeGuard

import pyarrow as pa
from dfo_descriptions import MAX_STEPS_BYTES
from dfo_frame_grammar import (
    REPORTING_ORGANISATION_COLUMN,
    STATUS_COLUMN,
    UNIT_COLUMN,
    Frame,
    FrameError,
    canonical_frame_schema,
    derive_columns,
    widen_frame_table,
)
from dfo_frame_grammar.arrow import build_frame_from_arrow
from fastapi.exceptions import RequestValidationError
from pydantic import AfterValidator, BeforeValidator, TypeAdapter, ValidationError
from pydantic_core import InitErrorDetails

from dfo_apis.datasets.models.recipe import MAX_CELL_CHARS, MAX_RECIPE_BYTES, MAX_ROWS
from dfo_apis.datasets.wire.models.publish import (
    MAX_ROW_WIDTH,
    MAX_UNIT_ENTRIES,
    PublishFrameRequest,
    PublishRow,
    check_row_keys,
    check_row_units,
)

ROW_SLICE_CHARS = 1 << 20
"""The most characters of JSON text one slice of two or more rows spans, the rows' separators
included."""

ROW_SLICE_ROWS = 8_192
"""The most rows one slice holds."""

_ROWS_KEY = "rows"

MEMBERS_MAX_CHARS = MAX_RECIPE_BYTES + MAX_STEPS_BYTES + 65_536
"""The most characters of JSON text the members of a body other than `rows` span together,
1,131,072. Presentation MCP writes a body as compact UTF-8 JSON and keeps a recipe within
`MAX_RECIPE_BYTES` and steps within `MAX_STEPS_BYTES` (65,536), and the other members at their
schema bounds take under 36,000 characters: 16 role keys of 1,024 characters and 256 input
content versions of up to 68. A member decodes to up to 32 times its text, as `[]`, `{}` and
`{"":[]}` repeated do (21 to 31 times measured), so the members of a body at this bound hold
at most 34.5 MiB, within the 37.4 MiB that `pricing.publish_charge`'s 128 MiB base leaves
above the largest measured publish overshoot of six times its body (90.6 MiB)."""

MEMBERS_DECODED_MAX_BYTES = 32 * MEMBERS_MAX_CHARS
"""The most bytes the members other than `rows` decode to, 32 bytes a character of
`MEMBERS_MAX_CHARS`: 34.5 MiB."""

# A JSON string, or a lone quote where a string does not close within the scanned span, or a
# bracket: the tokens that decide where a container ends.
_SPAN_TOKEN = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|["\[\]{}]', re.DOTALL)

# Every number the scanner reads and more: the characters it reads one from.
_NUMBER_SPAN = re.compile(r"-?[0-9]*+(?:\.[0-9]*+)?+(?:[eE][-+]?[0-9]*+)?+")

_JSON_CHARS_PER_CHAR = 12
"""The most characters of JSON text one character of a string takes: a character past the
Basic Multilingual Plane escaped as a surrogate pair, `\\ud83d\\ude00`."""

_STRING_MAX_CHARS = 2 + _JSON_CHARS_PER_CHAR * MAX_CELL_CHARS
"""The widest string a row holds, 12,290 characters: `MAX_CELL_CHARS` characters, each escaped
at its widest, and its quotes. It is a row's widest scalar too: Python writes no wider number,
since an integer past 4,300 digits does not read and a float's shortest form is at most 24
characters."""


def _object_chars(members: int, value_chars: int) -> int:
    """The widest object of `members` members, each a key at `_STRING_MAX_CHARS` and a value at
    `value_chars`, with its colons, commas and braces."""
    return 2 + members * (_STRING_MAX_CHARS + value_chars + 2)


ROW_MAX_CHARS = _object_chars(
    MAX_ROW_WIDTH,
    _object_chars(2, _object_chars(MAX_UNIT_ENTRIES, _STRING_MAX_CHARS)),
)
"""The most characters of JSON text a row shaped as `PublishRow` allows decodes within,
5,137,838: `MAX_ROW_WIDTH` (22) members, each as wide as the widest cell the schema admits, a
composed unit of two sides, each a mapping of `MAX_UNIT_ENTRIES` (4) members, with every key and
string at `_STRING_MAX_CHARS`. Every row the model accepts fits, whitespace between tokens
aside, which compact JSON leaves out."""

OFF_SHAPE_ROW_MAX_CHARS = 65_536
"""The most characters of JSON text a row not shaped as `PublishRow` allows decodes within. The
model refuses such a row, and decoding it gives the refusal the whole-body path gives."""

_WS = r"[ \t\n\r]*+"
_STRING = r'"[^"\\]*+(?:\\.[^"\\]*+)*+"'
_SCALAR = (
    r"(?>" + _STRING + r"|-?(?:0|[1-9][0-9]*+)(?:\.[0-9]++)?+(?:[eE][-+]?[0-9]++)?+"
    r"|true|false|null|NaN|-?Infinity)"
)


def _object_pattern(value: str, most: int) -> str:
    """An object of at most `most` members whose values match `value`, matched without
    backtracking."""
    member = _STRING + _WS + ":" + _WS + value + _WS
    return r"\{" + _WS + "(?:" + member + "(?:," + _WS + member + "){0," + str(most - 1) + "}+)?+}"


_UNIT_SIDE = _object_pattern(_SCALAR, MAX_UNIT_ENTRIES)
_CELL_MAPPING = _object_pattern("(?>" + _SCALAR + "|" + _UNIT_SIDE + ")", MAX_UNIT_ENTRIES)
ROW_SHAPE = re.compile(_object_pattern("(?>" + _SCALAR + "|" + _CELL_MAPPING + ")", MAX_ROW_WIDTH))
"""A row shaped as `PublishRow` allows (module docstring). It matches every row the model
accepts, and a row it matches holds no array, at most 111 objects and at most 814 strings: 22
members, each value a mapping of four members whose values are mappings of four."""

SHAPED_ROW_BYTES = 1_024
SHAPED_ROW_BYTES_PER_CHAR = 24
"""A row `ROW_SHAPE` matches decodes to at most `SHAPED_ROW_BYTES` and
`SHAPED_ROW_BYTES_PER_CHAR` a character of its text, its separator included. Each object or
string it decodes to takes at least two characters, and a member at least six. The widest
measured were members of one-character strings past Latin-1, 20.5 bytes a character, which
`tests/apis/datasets/doors/computed/test_publish_body.py` pins with the other worst shapes."""

SHAPED_ROW_OBJECT_BYTES = 128 * 1_024
"""A row `ROW_SHAPE` matches decodes to at most `SHAPED_ROW_OBJECT_BYTES` beside four bytes a
character of its text, a string's widest: its 111 objects and the headers of its 814 strings,
measured at 37,524 bytes at their widest."""

SLICE_DECODED_MAX_BYTES = max(
    ROW_SLICE_ROWS * SHAPED_ROW_BYTES
    + SHAPED_ROW_BYTES_PER_CHAR * ROW_SLICE_CHARS
    + 32 * OFF_SHAPE_ROW_MAX_CHARS,
    SHAPED_ROW_OBJECT_BYTES + 4 * ROW_MAX_CHARS,
)
"""The most bytes one slice's decoded rows hold, 34 MiB: up to `ROW_SLICE_ROWS` rows spanning
up to `ROW_SLICE_CHARS` characters and one row off the shape closing it, at 32 bytes a
character, or one row alone, up to `ROW_MAX_CHARS` characters."""

# The standard library's scanner, string reader and whitespace rule, which `json.loads`
# uses and the type stubs leave out, so they are read from the module and decoder by name.
_DECODER = json.JSONDecoder()
scan: Callable[[str, int], tuple[object, int]] = vars(_DECODER)["scan_once"]
_scanstring: Callable[[str, int, bool], tuple[str, int]] = vars(json.decoder)["scanstring"]
_whitespace: Callable[[str, int], re.Match[str]] = vars(json.decoder)["WHITESPACE"].match
_WHITESPACE_CHARS: str = vars(json.decoder)["WHITESPACE_STR"]


def _passing(check: Callable[[Any], None]) -> Callable[[Any], Any]:
    def validate(value: Any) -> Any:
        check(value)
        return value

    return validate


_ROW_KEYS = TypeAdapter(Annotated[Any, BeforeValidator(_passing(check_row_keys))])
_ROW_ITEMS = TypeAdapter(list[PublishRow])
_ROW_UNITS = TypeAdapter(Annotated[Any, AfterValidator(_passing(check_row_units))])


class PublishMembersTooLong(Exception):
    """The members of the body other than `rows` span more than `MEMBERS_MAX_CHARS`
    characters of JSON. `chars` is how many they span, or `MEMBERS_MAX_CHARS` + 1 when the walk
    stopped inside the member that passes it. Has no part of the body."""

    def __init__(self, chars: int) -> None:
        super().__init__(
            f"the members other than rows span more than {MEMBERS_MAX_CHARS} characters"
        )
        self.chars = chars


class PublishRowTooLong(Exception):
    """Row `row` of the body spans more characters of JSON than it may decode within, `cap`:
    `ROW_MAX_CHARS` for a row shaped as `PublishRow` allows, `OFF_SHAPE_ROW_MAX_CHARS` for any
    other. `chars` is how many it spans, or `cap` + 1 when the bound was found before its end.
    Found before any of the row is decoded. Has no part of the body."""

    def __init__(self, *, row: int, chars: int, cap: int) -> None:
        super().__init__(f"row {row} spans more than {cap} characters")
        self.row = row
        self.chars = chars
        self.cap = cap


class PublishBodyUndecodable(Exception):
    """The body's text raised something other than `json.JSONDecodeError` while it was scanned,
    as a number past Python's integer digit limit does, which `json.loads` raises too. Has no
    part of the body."""


Validate = Callable[[object], tuple[Any, list[dict[str, Any]]]]
"""The route's body field validation: a body, then its value and its errors, each located from
`body` (`doors.publish._validate_body_field`)."""


@dataclass(frozen=True)
class DecodedPublish:
    """A publish body that decoded and validated.

    `request` has every member but `rows`, which it sets to an empty list. `rows` is how many rows the
    body posted. `frame` is the frame they build, `None` past `ceiling` or when the grammar
    refused them, and `frame_error` that refusal."""

    request: PublishFrameRequest
    rows: int
    frame: Frame | None
    frame_error: FrameError | None


def decode_publish_body(texts: list[str], *, validate: Validate, ceiling: int) -> DecodedPublish:
    """Decode and validate the publish body whose text `texts` contains (module docstring), which
    this call takes out of it, building the frame of at most `ceiling` rows. The text goes
    before the slices' tables are joined into the frame, so both are never in memory together.

    Raises:
        json.JSONDecodeError: What `json.loads` raises for the text.
        PublishMembersTooLong: The members other than `rows` span more than
            `MEMBERS_MAX_CHARS` characters, found before the member that passes it is decoded.
        PublishRowTooLong: A row passes its bound (module docstring), found before it is
            decoded.
        PublishBodyUndecodable: Scanning the text raised another error, a `MemoryError` aside.
        RequestValidationError: The errors the route's body field gives for the body, located
            from a stand-in body that has every member but `rows` and, under `rows`, the row
            the first error names.
    """
    text = texts.pop()
    top, rows, rows_start = walk_body(text, ceiling=ceiling)
    if not isinstance(top, dict):
        _, errors = validate(top)
        assert errors, "no model validates a body that is no JSON object"
        raise RequestValidationError(errors, body=top)
    request, errors = validate(top)
    rows_error = None if rows is None else rows.first_error()
    if rows_error is not None:
        assert rows is not None
        order = list(PublishFrameRequest.model_fields)
        before = order.index(_ROWS_KEY)

        def precedes(error: dict[str, Any]) -> bool:
            field = error["loc"][1] if len(error["loc"]) > 1 else None
            return field in order and order.index(field) < before

        errors = [
            *(error for error in errors if precedes(error)),
            rows_error,
            *(error for error in errors if not precedes(error)),
        ]
        top = {**top, _ROWS_KEY: rows.pointer_rows()}
    if errors:
        raise RequestValidationError(errors, body=top)
    # Validation refuses a body whose `rows` is absent or no list.
    assert isinstance(request, PublishFrameRequest) and rows is not None
    role_keys = list(request.role_keys)
    if rows.count <= ceiling and rows.role_keys != role_keys:
        rows = Rows(role_keys=role_keys, ceiling=ceiling, validated=True)
        _walk_array(text, rows_start + 1, rows.take, value=rows.value)
        rows.end()
    del text
    frame, frame_error = rows.frame()
    return DecodedPublish(request=request, rows=rows.count, frame=frame, frame_error=frame_error)


def walk_body(text: str, *, ceiling: int) -> tuple[object, Rows | None, int]:
    """`text`'s top-level value, a top-level object's `rows` replaced by an empty list and its
    rows walked by the returned `Rows`, and where that `rows` array starts. A top-level array
    is walked a member at a time and returned empty, since validation refuses any array."""
    at = _whitespace(text, 0).end()
    rows: Rows | None = None
    rows_start = -1
    members = _Members()
    head = text[at : at + 1]
    if head == "{":
        top, rows, rows_start, end = _walk_object(text, at + 1, ceiling=ceiling, members=members)
    elif head == "[":
        top, end = [], _walk_array(text, at + 1, _discard, value=members.value)
    else:
        top, end = members.value(text, at)
    end = _whitespace(text, end).end()
    if end != len(text):
        raise json.JSONDecodeError("Extra data", text, end)
    return top, rows, rows_start


def _discard(_row: object, _end: int) -> None:
    return None


def _value(text: str, at: int) -> tuple[object, int]:
    """The JSON value starting at `at` and where it ends, as `json.decoder.JSONObject` and
    `JSONArray` scan each member's value. The refusals are raised outside the `except` blocks,
    so none chains an error whose frames have the text."""
    try:
        return scan(text, at)
    except StopIteration as err:
        position: int | None = err.value
    except (json.JSONDecodeError, MemoryError):
        raise
    except Exception:
        position = None
    if position is None:
        raise PublishBodyUndecodable("the publish body's JSON could not be scanned")
    raise json.JSONDecodeError("Expecting value", text, position)


class _Members:
    """What is left of `MEMBERS_MAX_CHARS` for the values a body decodes whole."""

    def __init__(self) -> None:
        self.left = MEMBERS_MAX_CHARS

    def value(self, text: str, at: int) -> tuple[object, int]:
        """The value at `at` and where it ends, as `_value` reads it. A value is decoded only
        once it ends within what is left, and every value's span is taken from it.

        Raises:
            PublishMembersTooLong: The value passes what is left.
        """
        if not _ends_within(text, at, left=self.left):
            raise PublishMembersTooLong(MEMBERS_MAX_CHARS + 1)
        value, end = _value(text, at)
        self.left -= end - at
        if self.left < 0:
            raise PublishMembersTooLong(MEMBERS_MAX_CHARS - self.left)
        return value, end


def _ends_within(text: str, at: int, *, left: int) -> bool:
    """Whether the value starting at `at` ends within `left` characters, reading only a
    container's or string's strings and brackets, or a number's characters. A value the text
    ends inside counts as ending, and is left to the scanner, which refuses it as `json.loads`
    does. The scanner tracks strings and brackets as this does and reads a number from no more
    characters than `_NUMBER_SPAN` takes, so it never reads a value past where this finds it
    ends."""
    stop = min(len(text), at + left)
    if text[at : at + 1] not in ("[", "{", '"'):
        number = _NUMBER_SPAN.match(text, at, min(len(text), at + left + 1))
        return number is None or number.end() - at <= left
    depth = 0
    for match in _SPAN_TOKEN.finditer(text, at, stop):
        start = match.start()
        if text[start] == '"':
            if match.end() - start == 1:
                break
            if depth == 0:
                return True
            continue
        depth += 1 if text[start] in "[{" else -1
        if depth == 0:
            return True
    return stop == len(text)


def _walk_object(
    text: str, end: int, *, ceiling: int, members: _Members
) -> tuple[dict[str, object], Rows | None, int, int]:
    """The object whose `{` is immediately before `end`, following `json.decoder.JSONObject`. A
    `rows` member with an array is walked by a `Rows` and kept as an empty list, and every
    other member is read within `members`. Returns
    the object, the `Rows` of its last `rows` member (`None` when that has no array), where
    that array starts, and where the object ends."""
    found: dict[str, object] = {}
    rows: Rows | None = None
    rows_start = -1
    nextchar = text[end : end + 1]
    if nextchar != '"':
        if nextchar in _WHITESPACE_CHARS:
            end = _whitespace(text, end).end()
            nextchar = text[end : end + 1]
        if nextchar == "}":
            return found, rows, rows_start, end + 1
        if nextchar != '"':
            raise json.JSONDecodeError(
                "Expecting property name enclosed in double quotes", text, end
            )
    end += 1
    while True:
        key, end = _scanstring(text, end, True)
        if text[end : end + 1] != ":":
            end = _whitespace(text, end).end()
            if text[end : end + 1] != ":":
                raise json.JSONDecodeError("Expecting ':' delimiter", text, end)
        end += 1
        try:
            if text[end] in _WHITESPACE_CHARS:
                end += 1
                if text[end] in _WHITESPACE_CHARS:
                    end = _whitespace(text, end + 1).end()
        except IndexError:
            pass
        if key == _ROWS_KEY and text[end : end + 1] == "[":
            role_keys = found.get("role_keys")
            rows = Rows(
                role_keys=role_keys if _strings(role_keys) else None,
                ceiling=ceiling,
                validated=False,
            )
            rows_start = end
            end = _walk_array(text, end + 1, rows.take, value=rows.value)
            rows.end()
            found[key] = []
        else:
            value, end = members.value(text, end)
            if key == _ROWS_KEY:
                rows = None
            found[key] = value
        try:
            nextchar = text[end]
            if nextchar in _WHITESPACE_CHARS:
                end = _whitespace(text, end + 1).end()
                nextchar = text[end]
        except IndexError:
            nextchar = ""
        end += 1
        if nextchar == "}":
            break
        if nextchar != ",":
            raise json.JSONDecodeError("Expecting ',' delimiter", text, end - 1)
        end = _whitespace(text, end).end()
        nextchar = text[end : end + 1]
        end += 1
        if nextchar != '"':
            raise json.JSONDecodeError(
                "Expecting property name enclosed in double quotes", text, end - 1
            )
    return found, rows, rows_start, end


def _walk_array(
    text: str,
    end: int,
    take: Callable[[object, int], None],
    *,
    value: Callable[[str, int], tuple[object, int]] = _value,
) -> int:
    """Hand each member of the array whose `[` is immediately before `end`, read by `value`, to `take`
    with where it ends, keeping none, following `json.decoder.JSONArray`, and return where the
    array ends."""
    nextchar = text[end : end + 1]
    if nextchar in _WHITESPACE_CHARS:
        end = _whitespace(text, end + 1).end()
        nextchar = text[end : end + 1]
    if nextchar == "]":
        return end + 1
    while True:
        member, end = value(text, end)
        take(member, end)
        del member
        nextchar = text[end : end + 1]
        if nextchar in _WHITESPACE_CHARS:
            end = _whitespace(text, end + 1).end()
            nextchar = text[end : end + 1]
        end += 1
        if nextchar == "]":
            break
        if nextchar != ",":
            raise json.JSONDecodeError("Expecting ',' delimiter", text, end - 1)
        try:
            if text[end] in _WHITESPACE_CHARS:
                end += 1
                if text[end] in _WHITESPACE_CHARS:
                    end = _whitespace(text, end + 1).end()
        except IndexError:
            pass
    return end


def _strings(value: object) -> TypeGuard[list[str]]:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


class Rows:
    """The rows of one `rows` array, taken a member at a time and checked and built a slice at a
    time (module docstring). With `validated` the rows were validated by an earlier walk and are
    only built."""

    def __init__(self, *, role_keys: list[str] | None, ceiling: int, validated: bool) -> None:
        self.role_keys = role_keys
        self.count = 0
        self._ceiling = ceiling
        self._validated = validated
        self._pending: list[object] = []
        self._pending_from: int | None = None
        self._off_shape = False
        self._key_error: dict[str, Any] | None = None
        self._item_error: dict[str, Any] | None = None
        self._item_error_row: object = None
        self._unit_error: dict[str, Any] | None = None
        self._building = role_keys is not None
        self._tables: list[pa.Table] = []
        self._frame_error: FrameError | None = None
        self._duplicate: FrameError | None = None

    def value(self, text: str, at: int) -> tuple[object, int]:
        """The row starting at `at` and where it ends, as `_value` reads it, once it is found
        within its bound (module docstring): `ROW_MAX_CHARS` for a row `ROW_SHAPE` matches,
        `OFF_SHAPE_ROW_MAX_CHARS` for any other. A row it does not match is marked for `take`
        to check at once.

        Raises:
            PublishRowTooLong: The row passes its bound.
        """
        row = self.count + len(self._pending)
        shaped = ROW_SHAPE.match(text, at)
        if shaped is not None:
            if shaped.end() - at > ROW_MAX_CHARS:
                raise PublishRowTooLong(row=row, chars=shaped.end() - at, cap=ROW_MAX_CHARS)
            if self._pending_from is not None and shaped.end() - self._pending_from > (
                ROW_SLICE_CHARS
            ):
                self._slice()
        else:
            if not _ends_within(text, at, left=OFF_SHAPE_ROW_MAX_CHARS):
                raise PublishRowTooLong(
                    row=row, chars=OFF_SHAPE_ROW_MAX_CHARS + 1, cap=OFF_SHAPE_ROW_MAX_CHARS
                )
            self._off_shape = True
        if self._pending_from is None:
            self._pending_from = at
        return _value(text, at)

    def take(self, row: object, end: int) -> None:
        """Add `row`, which `value` read and which ends at `end` in the text, and check the
        slice it fills. A slice with a row `value` found off the row shape is checked at
        once, so it has no other such row."""
        self._pending.append(row)
        assert self._pending_from is not None, "`value` reads every row `take` adds"
        if (
            self._off_shape
            or len(self._pending) >= ROW_SLICE_ROWS
            or end - self._pending_from >= ROW_SLICE_CHARS
        ):
            self._off_shape = False
            self._slice()

    def end(self) -> None:
        """Check the last slice, once the array has ended."""
        if self._pending:
            self._slice()

    def _slice(self) -> None:
        rows, self._pending, self._pending_from = self._pending, [], None
        offset = self.count
        self.count += len(rows)
        if self._validated:
            self._build(rows)
            return
        if self._key_error is None:
            try:
                _ROW_KEYS.validate_python(rows)
            except ValidationError as exc:
                self._key_error = _at_rows(exc.errors(include_url=False)[0])
                self._stop_building()
        if self._key_error is not None or self._item_error is not None or self.count > MAX_ROWS:
            # These refusals outrank every later row's, so the later rows are only counted.
            self._stop_building()
            return
        try:
            checked = _ROW_ITEMS.validate_python(rows, from_attributes=True)
        except ValidationError as exc:
            first = exc.errors(include_url=False)[0]
            index, *within = first["loc"]
            assert isinstance(index, int)
            self._item_error = _at_rows({**first, "loc": (offset + index, *within)})
            self._item_error_row = rows[index]
            self._stop_building()
            return
        del rows
        if self._unit_error is None:
            try:
                _ROW_UNITS.validate_python(checked)
            except ValidationError as exc:
                self._unit_error = _at_rows(exc.errors(include_url=False)[0])
        if self._unit_error is not None:
            self._stop_building()
            return
        self._build(checked)

    def _build(self, rows: list[Any]) -> None:
        if not self._building:
            return
        if self.count > self._ceiling:
            self._stop_building()
            return
        assert self.role_keys is not None
        try:
            table = Frame.build(role_keys=self.role_keys, rows=rows).table
        except FrameError as exc:
            if exc.category != "duplicate_row_key":
                self._frame_error = exc
                self._stop_building()
                return
            # A cell a later slice refuses outranks the duplicate, so the later slices are still
            # built, and none is kept.
            self._duplicate = self._duplicate or exc
            self._tables.clear()
            return
        if self._duplicate is None:
            self._tables.append(table)

    def _stop_building(self) -> None:
        self._building = False
        self._tables.clear()

    def first_error(self) -> dict[str, Any] | None:
        """The error the whole-body model reports first for these rows, `None` when they
        validate."""
        if self._key_error is not None:
            return self._key_error
        if self.count > MAX_ROWS:
            return _at_rows(_too_many_rows(self.count))
        return self._item_error or self._unit_error

    def pointer_rows(self) -> list[object]:
        """A stand-in for the rows that resolves the first error's pointer: the row it names at
        its index, and `None` before it."""
        error = self.first_error()
        if error is None or error is not self._item_error:
            return []
        index = error["loc"][2]
        return [*([None] * index), self._item_error_row]

    def frame(self) -> tuple[Frame | None, FrameError | None]:
        """The frame the rows build, or the grammar's refusal of them. Neither past the
        ceiling."""
        if self.count > self._ceiling:
            return None, None
        refusal = self._frame_error or self._duplicate
        if refusal is not None:
            return None, refusal
        assert self.role_keys is not None
        try:
            if self.count == 0:
                return Frame.build(role_keys=self.role_keys, rows=()), None
            return _joined(self._tables, role_keys=self.role_keys), None
        except FrameError as exc:
            return None, exc
        finally:
            self._tables.clear()


def _at_rows(error: Mapping[str, Any]) -> dict[str, Any]:
    """`error` of the rows array located from the body, as the route's body field locates it."""
    return {**error, "loc": ("body", _ROWS_KEY, *error["loc"])}


def _too_many_rows(count: int) -> dict[str, Any]:
    """The error the model gives a `rows` list of `count` members, more than `MAX_ROWS`."""
    error = ValidationError.from_exception_data(
        _ROWS_KEY,
        [
            InitErrorDetails(
                type="too_long",
                loc=(),
                input=[],
                ctx={"field_type": "List", "max_length": MAX_ROWS, "actual_length": count},
            )
        ],
    )
    return dict(error.errors(include_url=False)[0])


def _joined(tables: list[pa.Table], *, role_keys: list[str]) -> Frame:
    """One frame of the slices' tables, sorted and checked by `build_frame_from_arrow`. Every
    slice takes the `reporting_organisation` column when one has it, null where it included none,
    and the `unit` layout that has every slice's cells."""
    with_organisation = any(REPORTING_ORGANISATION_COLUMN in table.column_names for table in tables)
    columns = derive_columns(role_keys, reporting_organisation=with_organisation)
    recipe_unit = canonical_frame_schema(columns, recipe=True).field(UNIT_COLUMN).type
    recipe = any(table.schema.field(UNIT_COLUMN).type == recipe_unit for table in tables)
    shaped = []
    for table in tables:
        if with_organisation and REPORTING_ORGANISATION_COLUMN not in table.column_names:
            table = table.append_column(
                REPORTING_ORGANISATION_COLUMN, pa.nulls(table.num_rows, type=pa.string())
            ).select(list(columns))
        shaped.append(widen_frame_table(table, recipe=recipe))
    combined = pa.concat_tables(shaped).drop_columns([STATUS_COLUMN])
    return build_frame_from_arrow(combined, role_keys=role_keys)


__all__ = [
    "MEMBERS_DECODED_MAX_BYTES",
    "MEMBERS_MAX_CHARS",
    "OFF_SHAPE_ROW_MAX_CHARS",
    "ROW_MAX_CHARS",
    "ROW_SLICE_CHARS",
    "ROW_SLICE_ROWS",
    "SHAPED_ROW_BYTES",
    "SHAPED_ROW_BYTES_PER_CHAR",
    "SHAPED_ROW_OBJECT_BYTES",
    "SLICE_DECODED_MAX_BYTES",
    "DecodedPublish",
    "PublishBodyUndecodable",
    "PublishMembersTooLong",
    "PublishRowTooLong",
    "decode_publish_body",
]
