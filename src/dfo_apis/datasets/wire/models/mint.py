"""Wire models for dataset mint inputs, scope, and rendering options.

The published mint schema and runtime validation use these same model definitions.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from dfo_apis.datasets.models.definition import CanonicalDefinition, require_schema_version_int
from dfo_apis.datasets.models.options import MintOptions, Scope
from dfo_data_tools.platform.wire.named import cut


class StatVarSetInput(BaseModel):
    """`kind: "statvar_set"` -- resolves one `dcid:`-prefixed StatVar to its
    registered shape and mints a fully pinned spec for it. `statvars` holds
    exactly one StatVar.
    """

    model_config = ConfigDict(extra="forbid")
    kind: Literal["statvar_set"] = "statvar_set"
    statvars: list[Annotated[str, Field(pattern=r"^dcid:")]] = Field(min_length=1, max_length=1)
    scope: Scope | None = None


class SpecIdInput(BaseModel):
    """`kind: "spec_id"` -- an id already in the registry, with an optional
    canonical `definition` sidecar. `definition.spec_id`, when supplied,
    must equal the outer `spec_id`; the sidecar is required only when the
    registry does not already hold `spec_id`.
    """

    # The mint door handles this kind. A supplied identity must hash to `spec_id` on hits and
    # misses.
    model_config = ConfigDict(extra="forbid")
    kind: Literal["spec_id"] = "spec_id"
    spec_id: str = Field(pattern=r"^spec_")
    definition: CanonicalDefinition | None = None
    scope: Scope | None = None

    @model_validator(mode="after")
    def _sidecar_spec_id_matches_outer(self) -> SpecIdInput:
        if self.definition is not None and self.definition.spec_id != self.spec_id:
            raise ValueError(
                f"definition.spec_id {cut(self.definition.spec_id)!r} does not match "
                f"the outer spec_id {cut(self.spec_id)!r}"
            )
        return self


MintInput = Annotated[SpecIdInput | StatVarSetInput, Field(discriminator="kind")]


class DefinitionOptionsRequest(BaseModel):
    """Body of `POST /api/datasets/{id}/options`. It carries the canonical `definition` a search
    response gives for `id`, so the options route answers for an id no mint has registered.

    The route admits and registers the definition as a `spec_id` mint registers its sidecar.
    `definition.spec_id` must equal the path id, and the identity must hash to it.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    _validate_schema_version = field_validator("schema_version", mode="before")(
        require_schema_version_int
    )
    definition: CanonicalDefinition


class DefinitionMembersRequest(BaseModel):
    """Body of `POST /api/datasets/{id}/members`. It may carry the canonical `definition` a
    search response gives for `id`, so the route answers before any mint registers it.

    A registered id needs no `definition`. A supplied one is admitted as a mint admits a
    `spec_id` sidecar: `definition.spec_id` must equal the path id, and the identity must hash
    to it. Nothing is written.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    _validate_schema_version = field_validator("schema_version", mode="before")(
        require_schema_version_int
    )
    definition: CanonicalDefinition | None = None


class MintRequest(BaseModel):
    """Body of `POST /api/datasets`: one `input` and the render `options`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    _validate_schema_version = field_validator("schema_version", mode="before")(
        require_schema_version_int
    )
    input: MintInput
    options: MintOptions = Field(default_factory=MintOptions)
