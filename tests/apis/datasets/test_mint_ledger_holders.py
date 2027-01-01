"""What a build hands on once its ledger reservation ends."""

from __future__ import annotations

import dataclasses
import types
import typing

import pyarrow as pa
from dfo_frame_grammar import Frame
from pydantic import BaseModel

from dfo_apis.datasets.serving.builds import publication
from dfo_apis.stores.artifacts.store import Tier
from dfo_data_tools.materialise.frames.frame_build import ParquetFrameChunks
from dfo_data_tools.materialise.run.request import ConcatenatedFrameChunks, MaterialisationResult

# What holds a frame's rows: a frame, its table or batches, a result that holds its chunks, and
# the chunk sources themselves.
_FRAME_HOLDERS = (
    Frame,
    pa.Table,
    pa.RecordBatch,
    MaterialisationResult,
    ParquetFrameChunks,
    ConcatenatedFrameChunks,
)


# Names a dataclass's module imports for type checking alone (`dfo_apis.stores.artifacts.inventory`).
_TYPE_CHECKING_NAMES = {"Tier": Tier}


def _held_types(annotation: object, *, seen: set[object]) -> set[type]:
    """Every class `annotation` names, through generic arguments and the fields of the
    dataclasses it names."""
    if isinstance(annotation, list):
        # A `Callable`'s parameter list.
        return set().union(*(_held_types(arg, seen=seen) for arg in annotation))
    if annotation in seen:
        return set()
    seen.add(annotation)
    found: set[type] = set()
    for arg in typing.get_args(annotation):
        found |= _held_types(arg, seen=seen)
    origin = typing.get_origin(annotation)
    if origin is not None and origin is not types.UnionType and origin is not typing.Union:
        found |= _held_types(origin, seen=seen)
    if isinstance(annotation, type):
        found.add(annotation)
        if dataclasses.is_dataclass(annotation):
            hints = typing.get_type_hints(annotation, localns=_TYPE_CHECKING_NAMES)
            for field in dataclasses.fields(annotation):
                found |= _held_types(hints[field.name], seen=seen)
        elif issubclass(annotation, BaseModel):
            for model_field in annotation.model_fields.values():
                found |= _held_types(model_field.annotation, seen=seen)
    return found


def test_a_built_version_holds_no_frame():
    """`publication.BuiltVersion` names no type that holds a frame's rows, in any field or any
    field of the dataclasses its fields name, while `MaterialisationResult`, which it is built
    from, does."""
    built = _held_types(publication.BuiltVersion, seen=set())
    result = _held_types(MaterialisationResult, seen=set())

    assert Frame in result
    assert set(_FRAME_HOLDERS) & (built - {publication.BuiltVersion}) == set()
