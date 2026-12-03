"""Pin requests name exact artifact bytes by digest. The subject and version come from the path."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from datasets_api.models import _require_schema_version_int


class PinRequest(BaseModel):
    """The body of a pin request: the file to hold without expiry, named by its digest."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = Field(
        default=1, description="contract schema version; exactly 1 for v1"
    )
    _validate_schema_version = field_validator("schema_version", mode="before")(
        _require_schema_version_int
    )
    artifact_digest: str = Field(
        pattern=r"^sha256:", description="the exact bytes to pin, e.g. 'sha256:3e7a...'"
    )


class PinnedCoordinates(BaseModel):
    """A file held without expiry."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        description="the dataset id from the path, possibly an alias. Cite `url`, which names "
        "the id the version is stored under"
    )
    content_version: str = Field(
        description="the identifier of the version in the path, `cv_` plus a digest of its content"
    )
    artifact_digest: str = Field(description="the file's digest, prefixed `sha256:`")
    pinned_at: str = Field(description="the RFC 3339 instant the file was pinned")
    url: str = Field(
        description="the permanent link to this version on the public site, to cite; it names "
        "the dataset id the version is stored under, which an alias in the path resolves to"
    )


class PinResponse(BaseModel):
    """The file a pin request holds without expiry."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = Field(default=1, description="the contract schema version, `1`")
    pinned: PinnedCoordinates = Field(description="the file that was pinned")
