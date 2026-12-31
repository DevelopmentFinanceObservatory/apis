"""Wire models of a registration, which the capability version hashes.

The request registers one canonical definition. Scope and rendering options belong to mint
requests. Identity schema validation and hash checks run in `spec_registry`. This module
validates the request shape.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from dfo_apis.datasets.models.definition import CanonicalDefinition, require_schema_version_int
from dfo_data_tools.platform.wire.response_model import ResponseModel


class RegisterRequest(BaseModel):
    """A registration request: one canonical `definition`.
    `unsupported_schema_version` (the top-level `schema_version` field's own
    refusal) and any other shape failure surface through the platform's
    generic `RequestValidationError` handling.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = Field(description="contract schema version; exactly 1 for v1")
    _validate_schema_version = field_validator("schema_version", mode="before")(
        require_schema_version_int
    )
    definition: CanonicalDefinition = Field(description="the canonical definition to register")


class DefinitionResponse(ResponseModel):
    """A registration's response: the verified
    identity, echoed back whole."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    definition: CanonicalDefinition
