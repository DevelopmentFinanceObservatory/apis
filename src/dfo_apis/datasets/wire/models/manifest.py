"""Runtime response models assembled by `dfo_apis.datasets.versions.manifests.manifest` and serialised by mint doors.

`dfo_apis.datasets.wire.schema.Manifest` remains the published open-dict schema.
"""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from dfo_apis.datasets.models.manifest import (
    CoverageModel,
    DefinitionModel,
    OutputOptionsModel,
    Trace,
    WarningModel,
)


class OptionsEnvelope(BaseModel):
    """`GET /api/datasets/{id}/options`'s response. It is the projection
    of a materialising door's manifest onto the fields this route's callers
    need (content_version, coverage, output_options, warnings, trace). The
    route serves with no rendering (`doors.definition._serve_spec_options`),
    so no reshape runs and `warnings` here excludes reshape-level warnings
    such as `enrichment_unavailable`.
    """

    model_config = ConfigDict(extra="forbid")
    schema_version: int = 1
    definition: DefinitionModel
    content_version: str
    coverage: CoverageModel
    output_options: OutputOptionsModel | None = None
    warnings: list[WarningModel] = Field(default_factory=list)
    trace: Trace
