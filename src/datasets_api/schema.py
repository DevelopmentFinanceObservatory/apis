"""`GET /api/datasets/json-schema` publishes contract-stable schemas with immutable `$id`s. Register,
mint, and members request schemas reuse their runtime models, and the members door serves
`MembersEnvelope` itself. The manifest, options, pin, operation, and description values page
schemas define the fields their doors enforce. A description refers to the `spec-kit` repository's schema. Nested graph-dependent shapes remain open.
Problem details embeds the platform-owned schema without a datasets `$id`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from datasets_api.manifest_models import MoveFactsModel
from datasets_api.mint_models import (
    DefinitionMembersRequest,
    DefinitionOptionsRequest,
    MintInput,
    MintOptions,
)
from datasets_api.models import DefinitionResponse, RegisterRequest
from dfo_platform.problem import ProblemDetails
from dfo_platform.wire import ResponseModel, is_none

_SCHEMA_BASE = "https://schemas.dfo.one.org/datasets/v1"


class MintRequest(BaseModel):
    # `options` is rendering-only and is never hashed into identity.
    """The body of a dataset request: one `input`, plus `options` that shape the output."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"$id": f"{_SCHEMA_BASE}/mint-request.json"}
    )

    schema_version: Literal[1] = 1
    input: MintInput = Field(description="what to build the dataset from")
    options: MintOptions = Field(
        default_factory=MintOptions,
        description="how to shape the output. Leaving it out keeps the defaults",
    )


class Retention(ResponseModel):
    """How long a version can still be fetched, as the retention of the stored frame every file
    of the version renders from. `held_until` is present when `pinned` is false."""

    model_config = ConfigDict(extra="forbid")

    pinned: bool = Field(
        description="whether the frame the version's files render from is in the pinned tier, "
        "which has no expiry"
    )
    held_until: AwareDatetime | None = Field(
        default=None,
        exclude_if=is_none,
        description="when the working-tier frame stops being guaranteed, 30 days after it was "
        "stored. A download of the frame after `held_until`, while its bytes survive, renews it "
        "for 30 days. After it, a file selector or download link request "
        "that must render its file again renews the frame for 30 days if the frame's bytes "
        "survive, and otherwise refuses `artifact_expired`. A rebuild of unchanged data through "
        "`GET /api/datasets/{id}` or `POST /api/datasets` stores the frame again. Absent when "
        "pinned. It can be in the past",
    )


class ArtifactEntry(ResponseModel):
    # Members other than `move_facts` stay open, as `manifest_models.ArtifactEntryModel` fixes them.
    """One file listed in a manifest."""

    model_config = ConfigDict(extra="allow")

    move_facts: MoveFactsModel | None = Field(
        default=None,
        exclude_if=is_none,
        description="the facts that guard analysis calls over the frame this frame-layout file "
        "holds stored with its link. Stated on each entry "
        "of `GET /api/datasets/{id}/{content_version}` whose file states them, and absent on "
        "every entry of the other doors",
    )


class Manifest(ResponseModel):
    # Maintainer notes (not published):
    # The manifest every materialising door returns: the `definition`, the immutable version
    # record (`content_version`, `coverage`, `citation`, `trace`, `warnings`), the response's
    # `diagnostics`, the live artifact inventory (`artifacts`), and the number of distinct
    # series this definition resolves (`series_count`, a series and the estimates continuing it
    # counting once, absent on a version record minted before this field existed). The per-series detail itself
    # is a `series-statistics/1` Parquet artifact listed in `artifacts`
    # whenever `series_count` is present, never inline on this shape.
    # Nested shapes (coverage/citation/trace, and an artifact entry's members
    # other than `move_facts`) are left as open objects here. Each door's own runtime models define their
    # frozen field sets separately, so fixing them in this schema risks a
    # second, competing shape. On definition retrieval, `trace` carries
    # `served_from` (`head` or `materialise`) and `confirmed_at` (conformance
    # clauses C150/C151, `docs/conformance-datasets-api-v1.md`), the
    # currency-facing pair a caller checks alongside `content_version`.
    # `series_coverage_stamp` is lineage only (C156): the
    # `series_coverage` artifact this request's sync-admission estimate ran
    # against, absent when a served-from-head response ran no estimate this
    # call. `content_version` does not fold it in. An artifact entry carries
    # `enrichment_stamp`, the digest of the code index's party kinds and
    # whole-total markers its party-kind cells were read under, when it holds
    # such cells read under the serving call's index
    # (`manifest_models.ArtifactEntryModel`). `prepared_at` is the
    # RFC 3339 instant the version was first minted. Every later mint and
    # re-render of the version reports the same instant. `retention` is
    # computed when the response is served and no stored body holds it.
    # `move_facts` is the one nested shape fixed here, since callers build analysis calls from
    # it: the facts over the frame a listed frame-layout file holds, stored with its link. On
    # `GET /api/datasets/{id}/{content_version}` each artifact entry states its own file's
    # `move_facts` in the same shape (`ArtifactEntry`).
    """The record a dataset request returns: the definition, the immutable version record (`content_version`, `coverage`, `citation`, `trace`, `warnings`), the response's `diagnostics`, the files listed in `artifacts`, and the number of series the definition resolves."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"$id": f"{_SCHEMA_BASE}/manifest.json"}
    )

    schema_version: Literal[1] = Field(
        default=1, description="contract schema version; exactly 1 for v1"
    )
    definition: dict[str, object] = Field(
        description="the definition this version was built from, as registered"
    )
    content_version: str = Field(
        pattern=r"^cv_",
        description="the identifier of this version, `cv_` plus a digest of its content. The "
        "same content always has the same identifier",
    )
    prepared_at: AwareDatetime = Field(
        description="an RFC 3339 instant: when the version was first built. Every later "
        "build or re-render of the version reports the same instant"
    )
    coverage: dict[str, object] = Field(
        description="the years, entities and series the version covers, and what the data "
        "holds back"
    )
    citation: dict[str, object] = Field(
        description="the sources to cite for the version, with the text to cite them by"
    )
    trace: dict[str, object] = Field(
        description="how the version was produced. `served_from` is `head` for a stored "
        "version or `materialise` for a fresh build, and `confirmed_at` is the instant the "
        "stored version was last confirmed current"
    )
    warnings: list[dict[str, object]] = Field(
        default_factory=list,
        description="notes on the data that the API still serves; an empty list when there are "
        "none",
    )
    diagnostics: list[dict[str, object]] = Field(
        default_factory=list,
        description="notes on this response alone, such as a shortcut taken to answer; an empty "
        "list when there are none",
    )
    artifacts: list[ArtifactEntry] = Field(
        description="the files that can be downloaded for this version"
    )
    series_count: int | None = Field(
        default=None,
        exclude_if=is_none,
        description="the number of distinct series the definition resolves, counting a series "
        "and the estimates that continue it once. Absent on a version built before the count "
        "was recorded. The detail per series is in a `series-statistics/1` file listed in "
        "`artifacts`",
    )
    output_options: dict[str, object] | None = Field(
        default=None,
        exclude_if=is_none,
        description="the ways the data can be shaped and downloaded. Absent when the response "
        "does not carry them",
    )
    series_coverage_stamp: str | None = Field(
        default=None,
        exclude_if=is_none,
        description="the identifier of the series-coverage file this response's size estimate "
        "ran against. Absent when the version was served from storage without an estimate. It "
        "does not change `content_version`",
    )
    retention: Retention = Field(
        description="how long this version can still be fetched: the retention of the frame "
        "every file renders from (a derived version's base frame)"
    )
    move_facts: MoveFactsModel | None = Field(
        default=None,
        exclude_if=is_none,
        description="the facts that guard analysis calls over the frame the listed "
        "frame-layout file holds stored with the file's "
        "link. Absent when no listed file states them and when two listed files state "
        "different ones; each artifact entry the snapshot route lists then states its own",
    )


class OptionsEnvelope(ResponseModel):
    # Maintainer notes (not published):
    # `GET /api/datasets/{id}/options`'s response, the projection of a
    # manifest onto `content_version`, `coverage`, `output_options`,
    # `warnings`, and `trace`. Nested shapes stay open objects here, the same
    # as `Manifest`'s. `trace` carries the same `served_from`/`confirmed_at`
    # currency pair a manifest's own `trace` does, under the same head rule:
    # a rebuild here records the version and advances the head as a GET
    # does. `confirmed_at` has the same meaning on both routes, the instant
    # the stored head was last confirmed.
    """The options a dataset offers: its definition, version, coverage, output options, warnings and trace."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"$id": f"{_SCHEMA_BASE}/options-envelope.json"}
    )

    schema_version: Literal[1] = Field(
        default=1, description="contract schema version; exactly 1 for v1"
    )
    definition: dict[str, object] = Field(
        description="the definition the options belong to, as registered"
    )
    content_version: str = Field(
        pattern=r"^cv_",
        description="the identifier of the version the options describe, `cv_` plus a digest "
        "of its content",
    )
    coverage: dict[str, object] = Field(
        description="the years, entities and series the version covers, and what the data "
        "holds back"
    )
    output_options: dict[str, object] | None = Field(
        default=None,
        exclude_if=is_none,
        description="the ways the data can be shaped and downloaded. Absent when the version "
        "offers none",
    )
    warnings: list[dict[str, object]] = Field(
        default_factory=list,
        description="notes on the data that the API still serves; an empty list when there are "
        "none",
    )
    trace: dict[str, object] = Field(
        description="how the version was produced. `served_from` is `head` for a stored "
        "version or `materialise` for a fresh build, and `confirmed_at` is the instant the "
        "stored version was last confirmed current"
    )


class ServedMember(ResponseModel):
    """One variable a definition serves."""

    model_config = ConfigDict(extra="forbid")

    ref: str = Field(
        pattern=r"^dcid:",
        description="the variable's identifier, prefixed `dcid:`, as the manifest trace lists it",
    )
    label: str | None = Field(description="the variable's name; null when the graph holds none")
    roles: list[str] = Field(
        description="the roles the variable declares; an empty list when it declares none"
    )
    constraints: dict[str, str | None] = Field(
        description="each property that narrows the variable, with its value; null when the "
        "variable leaves the property unbound"
    )


class MembersEnvelope(ResponseModel):
    # Maintainer notes (not published):
    # `POST /api/datasets/{id}/members`'s response: the members a mint of the spec serves,
    # resolved without materialising a frame.
    #
    # `members` lists them sorted by `ref`, and `served_count` counts them.
    # `family_member_count` and `family_member_digest` state the whole population the identity
    # admits, before a broader member's dominated members are dropped, as a mint's
    # `trace.family_member_count` and `trace.family_member_digest` state it; both are `null`
    # when member resolution cannot state that population.
    """The variables a build of a spec would serve, resolved without building the data."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"$id": f"{_SCHEMA_BASE}/members-envelope.json"}
    )

    schema_version: Literal[1] = Field(
        default=1, description="contract schema version; exactly 1 for v1"
    )
    spec_id: str = Field(pattern=r"^spec_", description="the spec the members were resolved for")
    members: list[ServedMember] = Field(
        description="the variables a build would serve, sorted by `ref`"
    )
    served_count: int = Field(description="the number of variables in `members`")
    family_member_count: int | None = Field(
        description="the number of variables the spec admits before a broader variable's "
        "dominated variables are dropped. Null when the population cannot be stated"
    )
    family_member_digest: str | None = Field(
        description="a digest of the variables counted in `family_member_count`. Null when "
        "the population cannot be stated"
    )


DESCRIPTION_SCHEMA_ID = (
    "https://developmentfinance.org/descriptions/schema/v1/description.schema.json"
)
"""The `$id` of the `spec-kit` repository's description schema, which
`GET /api/datasets/{id}/{content_version}/description` answers in."""

DESCRIPTION_OPENAPI_SCHEMA: dict[str, object] = {
    "type": "object",
    "description": f"A version's description, in the schema {DESCRIPTION_SCHEMA_ID}",
    "properties": {
        member: {}
        for member in (
            "describes",
            "title",
            "about",
            "sources",
            "freshness",
            "steps",
            "cite",
            "caveats",
            "gaps",
            "built_from",
        )
    },
}
"""The description route's OpenAPI response: its members, each shaped by the `spec-kit`
repository's schema."""


class DescribedProperty(BaseModel):
    """The open dimension a values page lists."""

    model_config = ConfigDict(extra="forbid")

    ref: str = Field(description="the dimension's identifier")
    label: str | None = Field(description="the dimension's name; null when none is known")


class DescribedValue(BaseModel):
    """One value of an open dimension."""

    model_config = ConfigDict(extra="forbid")

    ref: str = Field(description="the value's identifier")
    label: str | None = Field(description="the value's name; null when none is known")
    variables: int = Field(
        ge=0, description="the number of the version's variables with data that hold the value"
    )


class DescriptionValuesPage(BaseModel):
    """One page of the values a version holds for one open dimension, most variables first and
    ties in identifier order."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"$id": f"{_SCHEMA_BASE}/description-values-page.json"},
    )

    property: DescribedProperty = Field(description="the dimension the page lists")
    items: list[DescribedValue] = Field(description="the values on this page")
    next_cursor: str | None = Field(
        description="the cursor that continues the list after this page's last value. Null on "
        "the last page"
    )
    complete: bool = Field(
        description="true on the last page, where `next_cursor` is null, and false otherwise"
    )


class PinRequest(BaseModel):
    """`POST /api/datasets/{id}/{content_version}/pin`'s body: names the
    exact bytes to pin, not a rendering to re-derive.
    """

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"$id": f"{_SCHEMA_BASE}/pin-request.json"}
    )

    schema_version: Literal[1] = 1
    artifact_digest: str = Field(pattern=r"^sha256:")


class PinnedArtifact(ResponseModel):
    """A file now held without expiry."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(description="the identifier of the dataset the file belongs to")
    content_version: str = Field(
        pattern=r"^cv_", description="the identifier of the version the file belongs to"
    )
    artifact_digest: str = Field(
        pattern=r"^sha256:", description="the file's digest, prefixed `sha256:`"
    )
    pinned_at: str = Field(description="an RFC 3339 instant: when the file was pinned")


class PinResponse(ResponseModel):
    """The file a pin request now holds without expiry."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"$id": f"{_SCHEMA_BASE}/pin-response.json"}
    )

    schema_version: Literal[1] = 1
    pinned: PinnedArtifact = Field(description="the file that was pinned")


class OperationProgress(ResponseModel):
    # Maintainer notes (not published):
    # `rows_written` against `estimate_rows`, read live off
    # `datasets.operation` at poll time (`datasets_api.operation_store
    # .Operation`). Present on a `pending`/`running` operation's own
    # envelope; omitted from the `202` submit envelope (nothing has run
    # yet) and from a terminal (`done`/`failed`) operation's own envelope,
    # whose outcome the sibling `manifest` field, or the poll route's own
    # `operation_failed` refusal, already carries in full.
    """How far a running build has got. Present while the operation is `pending` or `running`."""

    model_config = ConfigDict(extra="forbid")

    rows_written: int = Field(description="the rows written so far")
    estimate_rows: int = Field(description="the estimated total rows of the build")


class OperationEnvelope(ResponseModel):
    """The state of a build that runs in the background."""

    model_config = ConfigDict(extra="forbid")

    operation_id: str = Field(
        pattern=r"^op_",
        description=(
            "`op_` plus the SHA-256 of the subject and its sorted member dcids, the origin "
            "catalogue build, and the rendering key. A repeat submission with the same "
            "identity joins the running operation and returns this id. Synchronous builds "
            "coalesce per API instance only."
        ),
    )
    status: Literal["pending", "running", "done", "failed"] = Field(
        description="`pending` before the build starts, `running` while it runs, `done` once "
        "it has finished, and `failed` when it could not finish"
    )
    poll: str | None = Field(
        default=None,
        exclude_if=is_none,
        description="the path to poll for the operation's state. Present on the submit "
        "response, absent on a poll",
    )
    retry_after_ms: int | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "Milliseconds to wait before the next poll. Present on the 202 submit response "
            "and on every pending or running poll. Absent on a done poll. It "
            "grows as the build runs, at a quarter of the time since the operation's current "
            "submission, from 1,500 to 8,000. The `Retry-After` response header carries the "
            "same value in whole seconds, rounded up."
        ),
    )
    progress: OperationProgress | None = Field(
        default=None,
        exclude_if=is_none,
        description="how far the build has got. Present while the operation is `pending` or "
        "`running`, and absent on the submit response and once the operation is `done` or "
        "`failed`",
    )


class OperationResource(ResponseModel):
    # Maintainer notes (not published):
    # `GET /api/datasets/operations/{operation_id}`'s poll response. The
    # capability document reports `operation_envelope_active: true`, and this
    # is the shape the route returns for a known operation id in `pending`,
    # `running`, or `done` state. A `failed` operation raises the platform's
    # ordinary refusal path instead (`operation_failed`), and an unknown or
    # unauthorized-`done` id answers 404 `operation_not_found` -- neither
    # returns this shape.
    #
    # `manifest` is set only once `operation.status == "done"`: the same
    # manifest a synchronous mint returns, read at poll time
    # (`datasets_api.doors.meta`'s operations route reuses `datasets_api
    # .doors.snapshot.read_snapshot_manifest` against the operation's own
    # stored `subject_id`/`content_version`). `error` models a `failed`
    # operation's outcome inline with this resource's own shape, but the
    # door never populates it: a `failed` operation raises the platform's
    # ordinary refusal path instead (`operation_failed`, a bare RFC 9457
    # body, the same pattern `operation_not_found` already uses on this
    # route -- see the registry's own `datasets.operations` mapping), so a
    # poll never reaches this model at all once the underlying operation
    # has failed. `error` stays declared for schema completeness -- this is
    # a contract-stable, immutable-`$id` shape -- but no code path fills it.
    """The answer to a poll of a background build: its state and, once it is `done`, the manifest."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"$id": f"{_SCHEMA_BASE}/operation-resource.json"}
    )

    operation: OperationEnvelope = Field(description="the state of the build")
    manifest: dict[str, object] | None = Field(
        default=None,
        exclude_if=is_none,
        description="the manifest the build produced, the same as a synchronous request "
        "returns. Present once `operation.status` is `done`",
    )
    error: dict[str, object] | None = Field(
        default=None,
        exclude_if=is_none,
        description="the outcome of a failed build. A failed build answers with the "
        "`operation_failed` problem instead, so the poll never sets this member",
    )

    @model_validator(mode="after")
    def _manifest_or_error_only_when_terminal(self) -> OperationResource:
        if self.manifest is not None and self.error is not None:
            raise ValueError("'manifest' and 'error' are mutually exclusive")
        return self


def build_schema_document() -> dict[str, object]:
    """Returns each contract schema and the capabilities URL.

    A request schema is built in validation mode, where a defaulted field is optional. A
    response schema is built in serialization mode, which describes the body the server emits:
    every field is required except one declared `exclude_if=is_none`, which the doors leave out
    of a body when it is `None`. Problem details stays in validation mode, since its
    optional members are left out of a body when `None`.
    """
    return {
        "schema_version": 1,
        "mint_request": MintRequest.model_json_schema(),
        "register_request": RegisterRequest.model_json_schema(),
        "register_response": DefinitionResponse.model_json_schema(mode="serialization"),
        "manifest": Manifest.model_json_schema(mode="serialization"),
        "definition_options_request": DefinitionOptionsRequest.model_json_schema(),
        "options_envelope": OptionsEnvelope.model_json_schema(mode="serialization"),
        "definition_members_request": DefinitionMembersRequest.model_json_schema(),
        "members_envelope": MembersEnvelope.model_json_schema(mode="serialization"),
        "pin_request": PinRequest.model_json_schema(),
        "pin_response": PinResponse.model_json_schema(mode="serialization"),
        "operation_resource": OperationResource.model_json_schema(mode="serialization"),
        "description": {"$ref": DESCRIPTION_SCHEMA_ID},
        "description_values_page": DescriptionValuesPage.model_json_schema(mode="serialization"),
        "problem_details_extensions": ProblemDetails.model_json_schema(),
        "capabilities": "/api/datasets/capabilities",
    }


def schema_document_response_schema() -> dict[str, object]:
    """Builds the OpenAPI response schema from `build_schema_document`'s actual value types."""
    document = build_schema_document()
    properties: dict[str, object] = {}
    for key, value in document.items():
        if isinstance(value, dict):
            properties[key] = {"type": "object", "description": f"JSON Schema for {key}"}
        elif isinstance(value, bool):
            properties[key] = {"type": "boolean", "const": value}
        elif isinstance(value, int):
            properties[key] = {"type": "integer", "const": value}
        elif isinstance(value, str):
            properties[key] = {"type": "string"}
        else:
            raise TypeError(
                f"schema document key {key!r} holds an unsupported value kind for the "
                f"OpenAPI response schema: {type(value)!r}"
            )
    return {
        "type": "object",
        "required": list(document),
        "properties": properties,
    }
