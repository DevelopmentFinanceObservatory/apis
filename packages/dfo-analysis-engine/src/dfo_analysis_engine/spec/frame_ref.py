from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


# `spec_id` and `content_version` are not checked against each other: an inconsistent pair matches
# no stored key, so a caller gets `frame_not_held`.
class FrameRef(BaseModel):
    """Names one frame by the `{spec_id, content_version}` pair a tool reply gives.

    A data or analysis tool's reply gives both values. `spec_id` is a dataset's
    `spec_` id or an analysis result's `ops_` id, and `content_version` is the
    matching `cv_` or `ocv_` value.
    """

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(pattern=r"^(?:spec|ops)_[0-9a-f]{32}$")
    content_version: str = Field(pattern=r"^(?:cv|ocv)_[0-9a-f]{32}$")
