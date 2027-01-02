"""The canonical Arrow form of the `unit` cell and its conversions to and from `grammar.UnitCell`."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, cast

import pyarrow as pa
from dfo_spec_kit.identity import canonicalize

from dfo_frame_grammar import grammar
from dfo_frame_grammar.grammar import FrameError

_CONVERSION_MEMBERS = ("recipe", "deflation_basis")


def _unit_request_type(
    *, recipe: bool, members: tuple[str, ...] = _CONVERSION_MEMBERS
) -> pa.StructType:
    fields = [
        pa.field("currency", pa.string()),
        pa.field("prices", pa.string()),
        pa.field("base_year", pa.int64()),
    ]
    if recipe:
        fields.extend(pa.field(member, pa.string()) for member in members)
    return pa.struct(fields)


def _unit_type(*, recipe: bool) -> pa.StructType:
    """Exactly one member of a non-null cell is non-null.

    The `recipe` and `deflation_basis` children appear only when some cell needs them, so a frame
    without either stores as under grammar `1.0.0`.
    """
    return pa.struct(
        [
            pa.field("ref", pa.string()),
            pa.field("request", _unit_request_type(recipe=recipe)),
            pa.field("composed", pa.string()),
        ]
    )


# Every layout of the `unit` struct a release stored.
_TWO_MEMBER_UNIT_TYPE = pa.struct(
    [
        pa.field("ref", pa.string()),
        pa.field("request", _unit_request_type(recipe=False)),
    ]
)
_RECIPE_ONLY_UNIT_TYPE = pa.struct(
    [
        pa.field("ref", pa.string()),
        pa.field("request", _unit_request_type(recipe=True, members=("recipe",))),
        pa.field("composed", pa.string()),
    ]
)
_STORED_UNIT_TYPES = (
    _TWO_MEMBER_UNIT_TYPE,
    _unit_type(recipe=False),
    _RECIPE_ONLY_UNIT_TYPE,
    _unit_type(recipe=True),
)


def _holds_recipe(unit: pa.Array | pa.ChunkedArray) -> bool:
    if unit.type not in (_RECIPE_ONLY_UNIT_TYPE, _unit_type(recipe=True)):
        return False
    chunks = unit.chunks if isinstance(unit, pa.ChunkedArray) else [unit]
    for chunk in chunks:
        # `flatten` folds parent validity into children, so a member under a null does not count.
        request = cast(pa.StructArray, chunk).flatten()[1]
        members = cast(pa.StructArray, request).flatten()[3:]
        if any(member.null_count < len(member) for member in members):
            return True
    return False


def _conform_unit(unit: pa.Array, *, recipe: bool) -> pa.Array:
    target = _unit_type(recipe=recipe or _holds_recipe(unit))
    if unit.type == target:
        return unit
    struct = cast(pa.StructArray, unit)
    request = cast(pa.StructArray, struct.field("request"))
    request_type = cast(pa.StructType, target.field("request").type)
    widened_request = pa.StructArray.from_arrays(
        [
            request.field(field.name)
            if field.name in request.type.names
            else pa.nulls(len(request), type=field.type)
            for field in request_type
        ],
        fields=list(request_type),
        mask=request.is_null(),
    )
    return pa.StructArray.from_arrays(
        [
            struct.field("ref"),
            widened_request,
            struct.field("composed")
            if "composed" in struct.type.names
            else pa.nulls(len(struct), type=pa.string()),
        ],
        fields=list(target),
        mask=struct.is_null(),
    )


def _unit_array(cells: list[dict[str, object] | None]) -> pa.Array:
    return _conform_unit(pa.array(cells, _unit_type(recipe=True)), recipe=False)


def _unit_to_arrow(cell: grammar.UnitCell | None) -> dict[str, object] | None:
    if cell is None:
        return None
    if isinstance(cell, str):
        return {"ref": cell}
    if isinstance(cell, grammar.UnitRequest):
        return {"request": cell.as_json()}
    return {"composed": canonicalize(cell.as_json()).decode("utf-8")}


def _without_nulls(struct: Mapping[Any, object]) -> dict[str, object]:
    return {key: value for key, value in struct.items() if value is not None}


def _wrong_unit_type(value: object) -> FrameError:
    return FrameError(
        "schema_violation",
        f"unit must be a string, mapping, or null, got {type(value)!r}",
    )


def _unit_request_from_mapping(raw: object) -> grammar.UnitRequest | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise _wrong_unit_type(raw)
    return grammar.unit_request_from_json(_without_nulls(raw))


def _unique_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    members = dict(pairs)
    if len(members) != len(pairs):
        raise FrameError("invalid_unit", "composed unit text repeats a member name")
    return members


def _composed_unit_from_text(text: str) -> grammar.ComposedUnit:
    try:
        parsed = json.loads(text, object_pairs_hook=_unique_members)
    # `ValueError` covers an integer past Python's digit limit, `RecursionError` deep nesting.
    except (ValueError, RecursionError) as exc:
        raise FrameError(
            "invalid_unit", f"composed unit text is not JSON: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise FrameError(
            "invalid_unit",
            f"composed unit text must hold a JSON object, got {type(parsed)!r}",
        )
    return grammar._composed_unit_from_json(parsed)


def _canonical_unit_from_mapping(raw: object) -> grammar.UnitCell | None:
    """The validated cell of one tagged struct value.

    Raises:
        FrameError: `schema_violation` for a struct without exactly one member of the right
            type, `invalid_unit` for a request or composed member outside its form.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise _wrong_unit_type(raw)
    variants = _without_nulls(raw)
    if len(variants) != 1:
        raise FrameError(
            "schema_violation", "unit tagged struct must carry one variant"
        )
    ((member, value),) = variants.items()
    if member == "request":
        return _unit_request_from_mapping(value)
    if member == "composed":
        if not isinstance(value, str):
            raise _wrong_unit_type(value)
        return _composed_unit_from_text(value)
    if not isinstance(value, str):
        raise _wrong_unit_type(value)
    return grammar.unit_cell_from_json(value)
