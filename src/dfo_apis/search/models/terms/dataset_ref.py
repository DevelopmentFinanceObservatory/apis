"""`DatasetRef`, the type of a field that names a dataset by its `spec_` id, and
`dataset_refs`, which lists the ids a model names through such fields.

A string names a dataset only when it is the value of a field typed `DatasetRef`. Free text
with the form of an id, such as the question a client asked, names nothing.
"""

from __future__ import annotations

import re
import typing
from collections.abc import Mapping
from functools import cache
from typing import Annotated

from pydantic import BaseModel

SPEC_ID = re.compile(r"spec_[0-9a-f]{32}")


class DatasetRefMarker:
    """The metadata that marks a `str` field as naming a dataset."""

    def __repr__(self) -> str:
        return "DatasetRefMarker()"


DATASET_REF = DatasetRefMarker()

DatasetRef = Annotated[str, DATASET_REF]
"""A dataset's `spec_` id in a field of a model an answer sends."""


def _marked(annotation: object) -> bool:
    """Whether `annotation` is `DatasetRef` or contains it, as in `DatasetRef | None` or
    `list[DatasetRef]`."""
    if DATASET_REF in getattr(annotation, "__metadata__", ()):
        return True
    return any(_marked(arg) for arg in typing.get_args(annotation))


@cache
def marked_fields(model: type[BaseModel]) -> frozenset[str]:
    """The fields of `model` typed `DatasetRef`, alone or inside a union or container."""
    return frozenset(
        name
        for name, field in model.model_fields.items()
        if DATASET_REF in field.metadata or _marked(field.annotation)
    )


def _ids(value: object, into: set[str]) -> None:
    """Add every `spec_` id in `value`, a marked field's value."""
    if isinstance(value, str):
        if SPEC_ID.fullmatch(value):
            into.add(value)
    elif isinstance(value, Mapping):
        for member in value.values():
            _ids(member, into)
    elif isinstance(value, list | tuple | set | frozenset):
        for member in value:
            _ids(member, into)


def dataset_refs(value: object) -> set[str]:
    """The `spec_` ids `value` names: the values of every `DatasetRef` field of any model it
    contains, at any depth of nested models, lists and mappings."""
    named: set[str] = set()

    def visit(item: object) -> None:
        if isinstance(item, BaseModel):
            marked = marked_fields(type(item))
            for name in type(item).model_fields:
                member = getattr(item, name)
                if name in marked:
                    _ids(member, named)
                else:
                    visit(member)
        elif isinstance(item, Mapping):
            for member in item.values():
                visit(member)
        elif isinstance(item, list | tuple | set | frozenset):
            for member in item:
                visit(member)

    visit(value)
    return named
