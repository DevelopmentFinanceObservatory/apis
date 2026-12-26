"""Tests `publish_body.decode_publish_body`, the publish door's sliced decoder, against the
whole-body path it replaces: `json.loads`, the route's body field over the whole body, then
`Frame.build` over every row.

Slices are shrunk to a few rows, so small bodies cross many slice boundaries.
"""

from __future__ import annotations

import json
import tracemalloc
from collections.abc import Iterator
from typing import Any

import pytest
from dfo_frame_grammar import Frame, FrameError
from fastapi import APIRouter, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from dfo_apis.datasets.doors.computed import publish_body
from dfo_apis.datasets.doors.computed.publish import BodyReader, publish_charge
from dfo_apis.datasets.models.recipe import MAX_ROWS
from dfo_apis.datasets.wire.models.publish import PublishFrameRequest
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.wire.validation import validation_problem

_CEILING = 40


def _reader() -> BodyReader:
    router = APIRouter()

    @router.post("/publish")
    async def endpoint(body: PublishFrameRequest) -> None:
        raise NotImplementedError(body)

    [route] = router.routes
    assert isinstance(route, APIRoute)
    return BodyReader(field=route.dependant.body_params[0], strict_content_type=True)


_READER = _reader()


def _problem(errors: list[Any], body: object) -> tuple[object, ...]:
    """What the door answers for `errors` of `body`: status, code, pointer, detail, issues."""
    spec = validation_problem(RequestValidationError(errors, body=body), model=_READER.body_model)
    return ("invalid", spec.status, spec.code, spec.pointer, spec.detail, spec.issues)


def _whole_body(sent: bytes) -> tuple[object, ...]:
    """The outcome of the whole-body path: `json.loads`, the body field over the whole body,
    the row ceiling, then `Frame.build` over every row."""
    try:
        body = json.loads(sent) if sent else None
    except json.JSONDecodeError as exc:
        return ("json", exc.pos, exc.msg)
    except Exception:
        return ("undecodable",)
    request, errors = _READER.validate(body)
    if errors:
        return _problem(errors, body)
    if len(request.rows) > _CEILING:
        return ("ceiling", len(request.rows))
    try:
        frame = Frame.build(role_keys=request.role_keys, rows=request.rows)
    except FrameError as exc:
        return ("frame_error", exc.category, str(exc))
    return ("frame", request.model_copy(update={"rows": []}), frame)


def _sliced(sent: bytes) -> tuple[object, ...]:
    """The outcome of the door's decoder (`BodyReader.decoded`)."""
    try:
        decoded = _READER.decoded([sent], content_type="application/json", ceiling=_CEILING)
    except HTTPException:
        return ("undecodable",)
    except RequestValidationError as exc:
        errors = exc.errors()
        if errors and errors[0]["type"] == "json_invalid":
            return ("json", errors[0]["loc"][1], errors[0]["ctx"]["error"])
        return _problem(list(errors), exc.body)
    if decoded.rows > _CEILING:
        return ("ceiling", decoded.rows)
    if decoded.frame_error is not None:
        return ("frame_error", decoded.frame_error.category, str(decoded.frame_error))
    return ("frame", decoded.request, decoded.frame)


@pytest.fixture(autouse=True)
def _small_slices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(publish_body, "ROW_SLICE_ROWS", 3)
    monkeypatch.setattr(publish_body, "ROW_SLICE_CHARS", 400)


def _row(index: int, **cells: object) -> dict[str, object]:
    return {
        "stat_var": f"dcid:Var{index % 3}",
        "time_period": str(2000 + index // 3),
        "value": index + 0.5,
        "provider": f"country/P{index % 2}",
        "recipient": "country/KEN",
        **cells,
    }


def _rows(count: int) -> list[dict[str, object]]:
    return [_row(index) for index in range(count)]


def _members(rows: object = None, **members: object) -> dict[str, object]:
    return {
        "schema_version": 1,
        "spec_id": "ops_abc123",
        "content_version": "ocv_abc123",
        "role_keys": ["provider", "recipient"],
        "rows": _rows(10) if rows is None else rows,
        "input_content_versions": ["cv_00000000000000000000000000abc123"],
        **members,
    }


def _encoded(document: object) -> bytes:
    return json.dumps(document).encode()


def _with_row(index: int, row: object, count: int = 12) -> list[object]:
    rows: list[object] = list(_rows(count))
    rows[index] = row
    return rows


_BAD_ROW = {"stat_var": ["x"]}
"""A row the model refuses: a cell holding a list."""

_CONVERTED = {"currency": "USD", "prices": "constant", "base_year": 2015}
_RECIPE_UNIT = {**_CONVERTED, "deflation_basis": "donor"}
_COMPOSED = {"numerator": "USD", "denominator": {"stat_var": "dcid:Count_Person"}}

_BODIES: dict[str, bytes] = {
    "valid": _encoded(_members()),
    "valid-pretty": json.dumps(_members(), indent=2).encode(),
    "valid-padded": b"  \n" + _encoded(_members()) + b" \t\n",
    "valid-utf8-bom": b"\xef\xbb\xbf" + _encoded(_members()),
    "valid-utf16": json.dumps(_members()).encode("utf-16"),
    "valid-units": _encoded(
        _members(
            [
                _row(index, unit=unit)
                for index, unit in enumerate(
                    ["USD", None, _CONVERTED, _COMPOSED, "USD", _RECIPE_UNIT, "USD", _CONVERTED]
                )
            ]
        )
    ),
    "valid-organisation-in-a-later-slice": _encoded(
        _members(_with_row(8, _row(8, reporting_organisation="org/DAC")))
    ),
    "valid-facets": _encoded(
        _members(
            [
                _row(index, measurementMethod=f"m{index % 2}", provenance="dc/base/OECD")
                for index in range(9)
            ]
        )
    ),
    "valid-at-the-ceiling": _encoded(_members(_rows(_CEILING))),
    "valid-subject-only": _encoded(
        _members(
            [
                {"stat_var": "dcid:Var", "time_period": str(2000 + index), "value": 1}
                for index in range(7)
            ],
            role_keys=[],
        )
    ),
    "empty-rows": _encoded(_members([])),
    "empty-rows-bad-role-key": _encoded(_members([], role_keys=["status"])),
    "rows-absent": _encoded({key: value for key, value in _members().items() if key != "rows"}),
    "rows-null": _encoded({**_members(), "rows": None}),
    "rows-object": _encoded(_members() | {"rows": {"0": _row(0)}}),
    "rows-before-role-keys": (
        b'{"rows": '
        + _encoded(_rows(10))
        + b', "role_keys": ["provider", "recipient"], "schema_version": 1, '
        b'"spec_id": "ops_abc123", "content_version": "ocv_abc123", '
        b'"input_content_versions": ["cv_00000000000000000000000000abc123"]}'
    ),
    "role-keys-twice": _encoded(_members(role_keys=["provider"]))[:-1]
    + b', "role_keys": ["provider", "recipient"]}',
    "rows-twice-last-valid": b'{"rows": [{"stat_var": 5}], ' + _encoded(_members())[1:],
    "rows-twice-last-invalid": _encoded(_members())[:-1] + b', "rows": [{"stat_var": [1]}]}',
    "rows-twice-last-null": _encoded(_members(_with_row(4, _BAD_ROW)))[:-1] + b', "rows": null}',
    "cell-refusal-by-the-grammar": _encoded(_members(_with_row(7, {"value": "x"}))),
    "spec-id-twice": _encoded(_members())[:-1] + b', "spec_id": "not_ops"}',
    "bad-top-level-member": _encoded(_members(spec_id="not_ops")),
    "bad-member-after-rows": _encoded(_members(input_content_versions=[])),
    "bad-member-and-bad-row": _encoded(_members(_with_row(7, _BAD_ROW), content_version="ocv_XYZ")),
    "extra-member": _encoded(_members(unexpected=True)),
    "extra-member-and-bad-row": _encoded(_members(_with_row(7, _BAD_ROW), unexpected=True)),
    "schema-version-2": _encoded(_members(schema_version=2)),
    "schema-version-2-and-bad-row": _encoded(_members(_with_row(1, 5), schema_version=2)),
    "bad-steps": _encoded(_members(steps=[{"id": "s1"}])),
    "bad-row-after-good-slices": _encoded(_members(_with_row(10, {"stat_var": ["x"]}))),
    "bad-row-type-after-good-slices": _encoded(_members(_with_row(9, "not a row"))),
    "wide-row": _encoded(_members(_with_row(5, {f"k{index}": 1 for index in range(30)}))),
    "row-key-refusal-after-a-bad-row": _encoded(
        _members([*_rows(2), _BAD_ROW, *_rows(10)[3:], _row(10, provider={"a": 1})])
    ),
    "long-row-key-in-a-later-slice": _encoded(_members(_with_row(8, _row(8, **{"k" * 1100: 1})))),
    "unit-bound-then-bad-row": _encoded(
        _members(
            [
                *_rows(4),
                _row(4, unit={**_CONVERTED, "base_year": 1800}),
                *[_row(index) for index in range(5, 9)],
                _BAD_ROW,
            ]
        )
    ),
    "unit-bound-in-a-later-slice": _encoded(
        _members(_with_row(7, _row(7, unit={**_CONVERTED, "base_year": 1800})))
    ),
    "cell-refusal-after-a-duplicate-slice": _encoded(
        _members([_row(0), _row(0), *[_row(index) for index in range(2, 9)], _row(9, value=True)])
    ),
    "duplicate-across-slices": _encoded(_members([*_rows(8), _row(1)])),
    "duplicate-within-a-slice": _encoded(_members([_row(0), _row(0), *_rows(9)[1:]])),
    "missing-column-in-a-later-slice": _encoded(
        _members(_with_row(8, {k: v for k, v in _row(8).items() if k != "provider"}))
    ),
    "non-finite-value": b'{"schema_version": 1, "spec_id": "ops_abc123", '
    b'"content_version": "ocv_abc123", "role_keys": [], "input_content_versions": '
    b'["cv_00000000000000000000000000abc123"], "rows": [{"stat_var": "dcid:V", '
    b'"time_period": "2000", "value": NaN}]}',
    "past-the-ceiling": _encoded(_members(_rows(_CEILING + 5))),
    "past-the-ceiling-with-a-cell-refusal": _encoded(
        _members(_with_row(2, _row(2, value=True), count=_CEILING + 5))
    ),
    "past-the-ceiling-with-a-bad-row": _encoded(
        _members(_with_row(_CEILING + 3, _BAD_ROW, count=_CEILING + 5))
    ),
    "integer-past-the-digit-limit": _encoded(_members())[:-1] + b', "x": ' + b"1" * 5000 + b"}",
    "undecodable-bytes": _encoded(_members()).replace(b"KEN", b"K\xffN", 1),
    "top-level-array": _encoded([_members(), 1]),
    "top-level-string": b'"rows"',
    "top-level-null": b"null",
    "top-level-number": b"12",
    "empty": b"",
    "whitespace-only": b"  \n ",
    "extra-data": _encoded(_members()) + b" {}",
    "trailing-comma-in-rows": _encoded(_members()).replace(b'}], "input', b'},], "input', 1),
    "unterminated-rows": _encoded(_members())[:300],
}


@pytest.mark.parametrize("name", list(_BODIES))
def test_the_sliced_decoder_answers_as_the_whole_body_path(name: str) -> None:
    """Every body, valid or refused, gets the outcome the whole-body path gives it: the same
    JSON error at the same position, the same refusal code, pointer and detail, the same
    ceiling or grammar refusal, or the same members and an equal frame."""
    sent = _BODIES[name]

    assert _sliced(sent) == _whole_body(sent)


def _variants(document: bytes) -> Iterator[bytes]:
    """`document` cut short at every position, and with each position changed to each of a few
    JSON delimiters, so the walk's every syntax branch meets a malformed member."""
    for end in range(len(document)):
        yield document[:end]
    for at in range(len(document)):
        for replacement in (b",", b"]", b"}", b":", b'"', b" "):
            yield document[:at] + replacement + document[at + 1 :]


def test_every_cut_and_changed_delimiter_answers_as_the_whole_body_path() -> None:
    """Over about 2,000 malformed variants of a small body, the decoder refuses each as
    `json.loads` does, at the same position with the same message, and decodes the rest as the
    whole-body path does."""
    document = _encoded(_members(_rows(4), role_keys=["provider", "recipient"]))
    mismatched = [
        variant for variant in _variants(document) if _sliced(variant) != _whole_body(variant)
    ]

    assert mismatched == []


def test_more_than_max_rows_refuses_at_rows_as_the_model_does() -> None:
    """A body of `MAX_ROWS` + 1 rows, each an empty object, refuses `too_long` at `/rows`, which
    outranks the rows' own errors. The million rows take about a second."""
    sent = _encoded(_members([0])).replace(
        b'"rows": [0]', b'"rows": [' + b",".join([b"{}"] * (MAX_ROWS + 1)) + b"]"
    )

    outcome = _sliced(sent)

    assert outcome == _whole_body(sent)
    assert outcome[3] == "/rows"


class _CountedRow(dict):
    """A decoded row that counts how many like it are alive."""

    alive = 0
    most = 0

    def __init__(self, row: dict[str, object]) -> None:
        super().__init__(row)
        _CountedRow.alive += 1
        _CountedRow.most = max(_CountedRow.most, _CountedRow.alive)

    def __del__(self) -> None:
        _CountedRow.alive -= 1


def test_the_decoder_holds_no_more_than_one_slice_of_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over 2,000 rows in slices of 64, no more than one slice of decoded rows is alive at
    once, and the frame holds every row."""
    monkeypatch.setattr(publish_body, "ROW_SLICE_ROWS", 64)
    monkeypatch.setattr(publish_body, "ROW_SLICE_CHARS", 1 << 30)
    scan = publish_body.scan

    def counting_scan(text: str, at: int) -> tuple[object, int]:
        value, end = scan(text, at)
        if isinstance(value, dict) and "time_period" in value:
            return _CountedRow(value), end
        return value, end

    monkeypatch.setattr(publish_body, "scan", counting_scan)
    _CountedRow.alive = _CountedRow.most = 0
    rows = [
        {"stat_var": f"dcid:V{index}", "time_period": "2000", "value": index, "provider": "p"}
        for index in range(2_000)
    ]

    decoded = publish_body.decode_publish_body(
        [json.dumps(_members(rows, role_keys=["provider"]))],
        validate=_READER.validate,
        ceiling=10_000,
    )

    assert decoded.frame is not None and decoded.frame.num_rows == 2_000
    assert _CountedRow.most <= 64
    assert _CountedRow.alive == 0


def _empty_lists(span: int) -> str:
    """A JSON array of empty arrays, `span` characters long, the shape that decodes to the
    most bytes per character."""
    count = (span - 2) // 3
    return "[" + ",".join(["[]"] * count) + " " * (span - 2 - max(0, 3 * count - 1)) + "]"


@pytest.mark.parametrize("member", ["recipe", "steps", "unknown", "number", "top-level-array"])
@pytest.mark.parametrize("past", [0, 1], ids=["at-the-bound", "one-past"])
def test_members_other_than_rows_past_their_bound_refuse_before_they_decode(
    monkeypatch: pytest.MonkeyPatch, member: str, past: int
) -> None:
    """The members other than `rows` may span `MEMBERS_MAX_CHARS` characters together. One
    character past it refuses `over_ceiling` before the member that passes it is scanned; at it
    the body decodes and the model refuses the member."""
    scan = publish_body.scan
    scanned: list[int] = []

    def recording_scan(text: str, at: int) -> tuple[object, int]:
        scanned.append(at)
        return scan(text, at)

    monkeypatch.setattr(publish_body, "scan", recording_scan)
    if member == "top-level-array":
        others = 0
        prefix = "["
    else:
        members = _members(rows=[])
        others = sum(len(json.dumps(value)) for key, value in members.items() if key != "rows")
        prefix = json.dumps(members)[:-1] + f', "{member}": '
    span = publish_body.MEMBERS_MAX_CHARS - others + past
    filler = "0." + "0" * (span - 2) if member == "number" else _empty_lists(span)
    sent = (prefix + filler + ("]" if member == "top-level-array" else "}")).encode()

    if past:
        with pytest.raises(OverCeilingError) as refused:
            _READER.decoded([sent], content_type="application/json", ceiling=_CEILING)
        assert (refused.value.ceiling_kind, refused.value.cap) == (
            "publish_members_chars",
            publish_body.MEMBERS_MAX_CHARS,
        )
        assert refused.value.count is not None
        assert refused.value.count > publish_body.MEMBERS_MAX_CHARS
        assert len(prefix) not in scanned
    else:
        with pytest.raises(RequestValidationError):
            _READER.decoded([sent], content_type="application/json", ceiling=_CEILING)
        assert len(prefix) in scanned


def _row_spanning(shape: str, span: int) -> str:
    """A row of `span` characters of JSON: with `shape` `"off-shape"` one cell holding a list
    of empty lists, the shape that decodes to the most bytes per character, with `"number"` a
    float in place of an object, and with `"flat"` one cell holding a string past the cell
    bound the model holds it to."""
    if shape == "off-shape":
        return '{"value": ' + _empty_lists(span - len('{"value": }')) + "}"
    if shape == "number":
        return "0." + "0" * (span - 2)
    return '{"value": "' + "x" * (span - len('{"value": ""}')) + '"}'


@pytest.mark.parametrize(
    ("shape", "cap"),
    [
        ("off-shape", publish_body.OFF_SHAPE_ROW_MAX_CHARS),
        ("number", publish_body.OFF_SHAPE_ROW_MAX_CHARS),
        ("flat", publish_body.ROW_MAX_CHARS),
    ],
)
@pytest.mark.parametrize("past", [0, 1], ids=["at-the-bound", "one-past"])
def test_a_row_past_its_bound_refuses_before_it_decodes(
    monkeypatch: pytest.MonkeyPatch, shape: str, cap: int, past: int
) -> None:
    """A row not shaped as `PublishRow` allows decodes within `OFF_SHAPE_ROW_MAX_CHARS`
    characters, and one shaped as it allows within `ROW_MAX_CHARS`, the widest row the schema
    admits. One character past its bound refuses `over_ceiling` with the scanner never started
    on the row; at it the row decodes and the model refuses it."""
    scan = publish_body.scan
    scanned: list[int] = []

    def recording_scan(text: str, at: int) -> tuple[object, int]:
        scanned.append(at)
        return scan(text, at)

    monkeypatch.setattr(publish_body, "scan", recording_scan)
    placeholder = '"ROW"'
    document = json.dumps(_members([*_rows(2), "ROW"]))
    start = document.index(placeholder)
    sent = document.replace(placeholder, _row_spanning(shape, cap + past)).encode()

    if past:
        with pytest.raises(OverCeilingError) as refused:
            _READER.decoded([sent], content_type="application/json", ceiling=_CEILING)
        assert (refused.value.ceiling_kind, refused.value.cap) == (
            "publish_row_chars",
            cap,
        )
        assert refused.value.count is not None
        assert refused.value.count > cap
        assert start not in scanned
    else:
        with pytest.raises(RequestValidationError) as invalid:
            _READER.decoded([sent], content_type="application/json", ceiling=_CEILING)
        assert invalid.value.errors()[0]["loc"][:3] == ("body", "rows", 2)
        assert start in scanned


def test_a_slice_of_two_or_more_rows_spans_no_more_than_its_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows of uneven widths are sliced so that a slice of two or more rows spans at most
    `ROW_SLICE_CHARS` characters, the rows' separators included: a slice is checked before the
    row that would carry it past the bound is decoded. A row wider than the bound is a slice of
    its own."""
    monkeypatch.setattr(publish_body, "ROW_SLICE_ROWS", 1_000)
    monkeypatch.setattr(publish_body, "ROW_SLICE_CHARS", 1_000)
    spans: list[tuple[int, int]] = []
    slice_rows = publish_body.Rows._slice

    def recording_slice(rows: Any) -> None:
        pending = rows._pending
        spans.append((len(pending), sum(len(json.dumps(row)) + 2 for row in pending) - 2))
        slice_rows(rows)

    monkeypatch.setattr(publish_body.Rows, "_slice", recording_slice)
    rows = [_row(index, recipient="country/" + "K" * (index * 37 % 1_000)) for index in range(40)]

    decoded = _READER.decoded(
        [_encoded(_members(rows))], content_type="application/json", ceiling=_CEILING
    )

    assert decoded.frame is not None and decoded.frame.num_rows == 40
    assert sum(count for count, _ in spans) == 40
    assert any(span > 1_000 for _, span in spans)
    assert all(span <= 1_000 for count, span in spans if count > 1)


def _shaped_rows() -> dict[str, str]:
    """Rows `_ROW_SHAPE` matches, at the shapes that decode to the most bytes a character."""
    keys = [chr(97 + index) for index in range(22)]
    astral = [chr(0x1F600 + index) for index in range(400)]

    def mapping(pairs: Any) -> str:
        return "{" + ",".join(f"{key}:{value}" for key, value in pairs) + "}"

    def text(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    return {
        "empty": "{}",
        "integers": mapping((text(key), "1000") for key in keys),
        "floats": mapping((text(key), "1.5") for key in keys),
        "empty-mappings": mapping((text(key * 2), "{}") for key in keys),
        "nested-integers": mapping(
            (
                text(key),
                mapping(
                    (text(side), mapping((text(m), "1000") for m in "abcd")) for side in "abcd"
                ),
            )
            for key in keys
        ),
        "one-character-past-bmp": mapping(
            (text(astral[index]), text(astral[index])) for index in range(22)
        ),
        "one-character-past-latin1": mapping(
            (text(chr(0x400 + index)), text(chr(0x500 + index))) for index in range(22)
        ),
        "nested-past-bmp": mapping(
            (
                text(astral[index]),
                mapping(
                    (
                        text(astral[index * 4 + side]),
                        mapping(
                            (text(astral[(index * 16 + side * 4 + m) % 400]), text(astral[m]))
                            for m in range(4)
                        ),
                    )
                    for side in range(4)
                ),
            )
            for index in range(22)
        ),
        "long-past-bmp": mapping([(text("v"), text("\U0001f600" * 5_000))]),
    }


@pytest.mark.parametrize("name", list(_shaped_rows()))
def test_a_shaped_row_decodes_within_its_stated_bytes(name: str) -> None:
    """Each worst shape decodes, by tracemalloc, to no more than `SHAPED_ROW_BYTES` and
    `SHAPED_ROW_BYTES_PER_CHAR` a character, nor than `SHAPED_ROW_OBJECT_BYTES` and four bytes
    a character, the bounds `SLICE_DECODED_MAX_BYTES` is computed from."""
    row = _shaped_rows()[name]
    shaped = publish_body.ROW_SHAPE.match(row)
    assert shaped is not None and shaped.end() == len(row)
    chars = len(row) + 1

    tracemalloc.start()
    try:
        decoded = publish_body.scan(row, 0)
        held, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert decoded[1] == len(row)
    assert held <= publish_body.SHAPED_ROW_BYTES + publish_body.SHAPED_ROW_BYTES_PER_CHAR * chars
    assert held <= publish_body.SHAPED_ROW_OBJECT_BYTES + 4 * chars


def test_a_slice_and_the_members_fit_the_publish_base_charge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decoded rows of one slice and the members decoded whole together fit the base every
    publish reserves, 68.5 of its 128 MiB, from the constants alone."""
    monkeypatch.undo()
    rows = max(
        publish_body.ROW_SLICE_ROWS * publish_body.SHAPED_ROW_BYTES
        + publish_body.SHAPED_ROW_BYTES_PER_CHAR * publish_body.ROW_SLICE_CHARS
        + 32 * publish_body.OFF_SHAPE_ROW_MAX_CHARS,
        publish_body.SHAPED_ROW_OBJECT_BYTES + 4 * publish_body.ROW_MAX_CHARS,
    )

    assert rows == publish_body.SLICE_DECODED_MAX_BYTES
    assert publish_body.MEMBERS_DECODED_MAX_BYTES == 32 * publish_body.MEMBERS_MAX_CHARS
    assert rows + publish_body.MEMBERS_DECODED_MAX_BYTES <= publish_charge(0)
