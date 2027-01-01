"""Fields a content hash covers once they are set.

A hash over a serialised model moves for every saved record when the model gains a field, since an
old record reloads with the default. `HASHED_WHEN_SET` marks such a field, and `revision_content`
leaves it out while it has its default.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, override

from pydantic import BaseModel


class _HashedWhenSet:
    __slots__ = ()

    @override
    def __repr__(self) -> str:
        return "HASHED_WHEN_SET"


# Marks a field, which needs a default, added to a hashed model after its base format: `limit:
# Annotated[int | None, HASHED_WHEN_SET] = Field(default=None)`.
HASHED_WHEN_SET: Final = _HashedWhenSet()


def revision_content(
    model: BaseModel, *, include: set[str] | None = None, exclude: set[str] | None = None
) -> dict[str, Any]:
    content = model.model_dump(mode="json", include=include, exclude=exclude)
    _drop_unset(model, content)
    return content


def _drop_unset(value: object, dumped: Any) -> None:
    if isinstance(value, BaseModel):
        for name, field in type(value).model_fields.items():
            if name not in dumped:
                continue
            held = getattr(value, name)
            added = any(isinstance(item, _HashedWhenSet) for item in field.metadata)
            if added and held == field.get_default(call_default_factory=True):
                del dumped[name]
            else:
                _drop_unset(held, dumped[name])
    elif isinstance(value, Mapping):
        for held, dumped_item in zip(value.values(), dumped.values(), strict=True):
            _drop_unset(held, dumped_item)
    elif isinstance(value, (tuple, list)):
        for held, dumped_item in zip(value, dumped, strict=True):
            _drop_unset(held, dumped_item)
