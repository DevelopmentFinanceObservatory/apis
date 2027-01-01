"""Base model and field types for stored description types, safe to keep as Postgres jsonb.

- Unknown members are refused.
- U+0000 is stripped, which jsonb refuses and which would roll back the version row.
- Counts are strict non-negative integers.
- Mapping keys are sorted, since jsonb reorders them, so a record reads back as the same bytes.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    Strict,
    StringConstraints,
)

NAME_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
SPEC_ID_PATTERN = r"^spec_[0-9a-f]{32}$"
OPS_ID_PATTERN = r"^ops_[0-9a-f]{6,64}$"
VERSION_ID_PATTERN = r"^(spec_[0-9a-f]{32}|ops_[0-9a-f]{6,64})$"
CONTENT_VERSION_PATTERN = r"^(cv_[0-9a-f]{32}|ocv_[0-9a-f]{6,64})$"
TEXT_MAX_LENGTH = 512
LONG_TEXT_MAX_LENGTH = 8192
DEFINITION_MAX_LENGTH = 4096


def clipped(text: str, *, limit: int = TEXT_MAX_LENGTH) -> str:
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def strip_nul(value: object) -> object:
    return value.replace("\x00", "") if isinstance(value, str) else value


def canonical_json(value: JsonValue) -> JsonValue:
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        stripped = {key.replace("\x00", ""): item for key, item in value.items()}
        return {key: canonical_json(stripped[key]) for key in sorted(stripped)}
    if isinstance(value, list):
        return [canonical_json(item) for item in value]
    return value


def sorted_keys[V](value: dict[str, V]) -> dict[str, V]:
    return {key: value[key] for key in sorted(value)}


def same_version_family(*, id: str, content_version: str) -> bool:
    if id.startswith("spec_"):
        return content_version.startswith("cv_")
    return content_version.startswith("ocv_")


Text = Annotated[
    str, BeforeValidator(strip_nul), StringConstraints(min_length=1, max_length=TEXT_MAX_LENGTH)
]
LongText = Annotated[
    str,
    BeforeValidator(strip_nul),
    StringConstraints(min_length=1, max_length=LONG_TEXT_MAX_LENGTH),
]
Period = Annotated[str, BeforeValidator(strip_nul), StringConstraints(min_length=1, max_length=32)]
PartialDate = Annotated[str, StringConstraints(pattern=r"^[0-9]{4}(-[0-9]{2}(-[0-9]{2})?)?$")]
Name = Annotated[str, StringConstraints(pattern=NAME_PATTERN)]
FieldPath = Annotated[
    str,
    StringConstraints(
        pattern=r"^[a-z][a-z0-9_]*(\.([a-z][a-z0-9_]*|0|[1-9][0-9]*))*$", max_length=200
    ),
]
"""A dotted path to a field, with a list item named by position, such as `computed.inputs.0.id`."""

VersionId = Annotated[str, StringConstraints(pattern=VERSION_ID_PATTERN)]
ContentVersion = Annotated[str, StringConstraints(pattern=CONTENT_VERSION_PATTERN)]
Count = Annotated[int, Strict(), Field(ge=0)]
"""An unrecorded count is `None`, never 0."""

Canonical = Annotated[JsonValue, AfterValidator(canonical_json)]


class Stored(BaseModel):
    """A stored description type: refuses unknown members and is immutable once built."""

    model_config = ConfigDict(extra="forbid", frozen=True)
