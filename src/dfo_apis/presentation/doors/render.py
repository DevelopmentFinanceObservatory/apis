"""The render routes draw one stored component revision on another frame, for a live share.

`POST .../components/{component_id}/revisions/{revision}/render` answers what a read of that
revision answers, built from the revision's stored intent on the frame the body names, through
`dfo_data_tools.assembler.pipeline.render.render_component`. Its envelope's `provenance.inputs` names that frame and
`provenance.refreshed_from` names the revision. `stored_intent` comes from the revision, so its
`frame_ref` names the frame the revision was stored on, and `retention` is the named frame's
(`dfo_apis.presentation.reads.retention.stated_retention`), `null` when it cannot be read, so a render
that drew answers 200 whatever the retention read meets. No revision is appended and
nothing is pinned, so a live render leaves the frame it draws in the working tier.

`GET .../render/data` serves the rows behind that rendering as the component data route serves
a stored revision's, through `export_component_data(target_frame=...)`. It pins nothing, and
the response is not cacheable, since the frame a caller names changes with the data.

Both routes belong to the components door, which registers them and lends its executor,
timeout, and stores. They are the only Presentation routes that take a caller: the route class
of `dfo_apis.datasets.admission.live_refresh.LiveRefreshPrincipal` admits the live-refresh principal alone,
before FastAPI validates the path or reads the body, and refuses every other caller
`refresh_not_permitted` (403). A door built with no principal refuses every caller.

The door accepts the target frame before it renders, in `_accept_target`:

- the frame the revision is stored on is always accepted.
- a dataset frame (`spec_`) is accepted for a revision stored on a frame of the same `spec_id`
  when it is a frame the refresh of the stored frame answers with
  (`dfo_apis.datasets.doors.minting.refresh.refresh_can_answer`). The stored frame's rendering is the one
  the revision recorded when the card was made (`RevisionRecord.frame_rendering`), so a file of
  another rendering linked later under the stored version changes nothing. A revision stored
  before renderings were recorded is read from the stored frame's records. A plain card accepts any raw version of
  its dataset, whatever files are linked under it. A card on a groupby sum accepts a collapse
  recording that groupby, and a raw version linking a file of it. A stored frame recorded
  under several renderings, raw or collapsed, accepts a version linking a file of each of
  their groupbys and cuts, and a raw version alone when the plain rendering is one of them;
- a derived frame (`ops_`) is accepted for a revision stored on a derived frame when the
  recipe store has a recipe for both frames under one `normal_form_hash`. The recipe rows
  have a derived frame's identity, so the hash a revision recorded is not read.

Any other target refuses `render_target_mismatch` (409): another dataset or rendering, a frame
of the other kind, a version or recipe absent from the stores, and a door with no reader for
the rule. A `note_narration` binds no frame, so no target can stand in for one, and it refuses
`render_target_mismatch` too.

A refusal of the render goes out at the status the code registry gives its code on
`presentation.render` (`RENDER_ENDPOINT`), which the platform binds while the surface classifies.
For five codes it differs from the status the write routes serve: `binding_invalid` and
`constraint_violation` answer 422, and `frame_unavailable`, `release_mismatch`, and
`resource_exhausted` 409. The caller replays a stored intent it cannot correct, so
`retryable` is the write routes' value read through `dfo_apis.presentation.wire.codes.replay_retryable`
(`replayed`, which wraps the components door's classifier): true only for a `retry_after_delay`
or `refresh_then_retry` code whose occurrence is retryable.

A refusal of the stored intent itself, an `AssemblerRefusal` the replay raises, leaves the route
as `StoredIntentRefused` (`dfo_apis.presentation.wire.stored_intent`), which states the `retry_mode` of
such a refusal (`dfo_apis.presentation.wire.refusals.retry_mode`): `do_not_retry` where the write routes
would answer `correct_and_retry`. A refusal of the render request itself, its body, path,
`schema_version` or headers, states the mode the write routes would.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, cast

from fastapi import APIRouter, Body, Query
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict

from dfo_apis.datasets.admission.live_refresh import (
    LiveRefreshPrincipal,
    RefreshNotPermitted,
    classify_live_refresh_exception,
)
from dfo_apis.datasets.analysis.recipes.store import RecipeReader
from dfo_apis.datasets.doors.minting.refresh import (
    RenderingNotRecorded,
    StoredRendering,
    refresh_can_answer,
    stored_rendering,
)
from dfo_apis.datasets.wire.records.artifact_delivery import artifact_content_disposition
from dfo_apis.presentation.doors.component_data import COMPONENT_DATA_MEDIA_TYPES
from dfo_apis.presentation.doors.models import ComponentReadResponse
from dfo_apis.presentation.reads.retention import stated_retention
from dfo_apis.presentation.wire.codes import replay_retryable, retryable_for
from dfo_apis.presentation.wire.openapi_examples import (
    BUNDLE,
    CONTENT_VERSION,
    FORMAT,
    RENDER_BODY,
    SPEC_ID,
    ComponentIdPath,
    RevisionPath,
)
from dfo_apis.presentation.wire.path_params import (
    require_component_id,
    require_content_version,
    require_spec_id,
)
from dfo_apis.presentation.wire.reply import serialize_read_reply
from dfo_apis.presentation.wire.routes import RENDER_DATA_PATH, RENDER_ENDPOINT, RENDER_PATH
from dfo_apis.presentation.wire.stored_intent import StoredIntentRefused, replaying_stored_intent
from dfo_apis.stores.dataset_records.snapshot import SnapshotNotFound, SnapshotReader
from dfo_data_tools.assembler.core.ports import (
    CompositionMembership,
    FrameRef,
    RevisionRecord,
    RevisionStore,
)
from dfo_data_tools.assembler.pipeline.export_component import export_component_data
from dfo_data_tools.assembler.pipeline.render import ComponentHoldsNoFrame, render_component
from dfo_data_tools.assembler.pipeline.stored_revision import read_stored_revision
from dfo_data_tools.platform.wire.codes import bound_endpoint
from dfo_data_tools.platform.wire.problem import ProblemSpec, refused

if TYPE_CHECKING:
    from dfo_apis.presentation.doors.components import ComponentsDeps

_DATASET_SPEC_PREFIX = "spec_"
_DERIVED_SPEC_PREFIX = "ops_"

# The header a door built with no principal reads. Its empty principal admits nobody, so the
# name decides nothing.
_NO_PRINCIPAL = LiveRefreshPrincipal(header="x-dfo-principal", principal="")


class RenderTargetMismatch(Exception):
    """The target frame may not stand in for the frame the revision is stored on. Maps to
    `render_target_mismatch` (409)."""

    def __init__(self, *, component_id: str, revision: int, detail: str) -> None:
        self.component_id = component_id
        self.revision = revision
        self.detail = detail
        super().__init__(f"{component_id} revision {revision}: {detail}")


def classify_render_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, RenderTargetMismatch):
        return refused(
            "render_target_mismatch",
            detail=str(exc),
            retryable=retryable_for("render_target_mismatch"),
        )
    if isinstance(exc, ComponentHoldsNoFrame):
        return refused(
            "render_target_mismatch",
            detail=exc.detail,
            retryable=retryable_for("render_target_mismatch"),
        )
    return classify_live_refresh_exception(exc)


def replayed(
    classify: Callable[[BaseException], ProblemSpec | None],
) -> Callable[[BaseException], ProblemSpec | None]:
    """`classify`, with a refusal on a render route restating `retryable` as its caller, who
    replays a stored intent, reads it (`replay_retryable`)."""

    def classify_replayed(exc: BaseException) -> ProblemSpec | None:
        spec = classify(exc)
        if spec is None or bound_endpoint() != RENDER_ENDPOINT:
            return spec
        return spec._replace(retryable=replay_retryable(spec.code, retryable=spec.retryable))

    return classify_replayed


RENDER_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    StoredIntentRefused,
    RenderTargetMismatch,
    ComponentHoldsNoFrame,
    RefreshNotPermitted,
)
RENDER_EXCEPTION_EXEMPLARS: tuple[BaseException, ...] = (
    RenderTargetMismatch(component_id="cmp_exemplar", revision=1, detail="exemplar"),
    ComponentHoldsNoFrame(component_id="cmp_exemplar", revision=1, detail="exemplar"),
    RefreshNotPermitted(presented=False),
)


class RenderFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str


class RenderBody(BaseModel):
    """The frame to draw the revision on."""

    model_config = ConfigDict(extra="forbid")

    frame: RenderFrame


def _target_frame(*, spec_id: str, content_version: str) -> FrameRef:
    return FrameRef(
        spec_id=require_spec_id(spec_id),
        content_version=require_content_version(content_version),
    )


def _same_dataset_rendering(
    *,
    stored: FrameRef,
    recorded: Mapping[str, object] | None,
    target: FrameRef,
    snapshot_reader: SnapshotReader | None,
) -> bool:
    """Whether `target` is a frame the refresh of `stored`, of the `recorded` rendering, answers
    with: one dataset, and the rendering `dfo_apis.datasets.doors.minting.refresh.refresh_can_answer`
    accepts. With no `recorded` rendering the stored frame's records give it."""
    if snapshot_reader is None or stored.spec_id != target.spec_id:
        return False
    try:
        stored_as = (
            StoredRendering.from_record(recorded)
            if recorded is not None
            else stored_rendering(
                spec_id=stored.spec_id,
                content_version=stored.content_version,
                snapshot_reader=snapshot_reader,
            )
        )
        target_as = stored_rendering(
            spec_id=target.spec_id,
            content_version=target.content_version,
            snapshot_reader=snapshot_reader,
        )
    except (SnapshotNotFound, RenderingNotRecorded, ValueError):
        return False
    return refresh_can_answer(stored=stored_as, target=target_as)


def _same_recipe(*, stored: FrameRef, target: FrameRef, recipe_reader: RecipeReader | None) -> bool:
    """Whether the recipe store has a recipe for both `stored` and `target` under one
    `normal_form_hash`."""
    if recipe_reader is None:
        return False
    stored_recipe = recipe_reader.read_recipe(
        spec_id=stored.spec_id, content_version=stored.content_version
    )
    if stored_recipe is None:
        return False
    target_recipe = recipe_reader.read_recipe(
        spec_id=target.spec_id, content_version=target.content_version
    )
    return (
        target_recipe is not None
        and target_recipe.normal_form_hash == stored_recipe.normal_form_hash
    )


def _accept_target(*, record: RevisionRecord, target: FrameRef, deps: ComponentsDeps) -> None:
    """Refuse `target` unless it may stand in for the frame `record` is stored on, by the
    rule the module docstring states.

    Raises:
        ComponentHoldsNoFrame: The revision is a note.
        RenderTargetMismatch: The target is not the stored frame, its dataset rendering, or a
            frame of its recipe.
    """
    stored_body = cast("Mapping[str, str] | None", record.stored_intent.get("frame_ref"))
    if stored_body is None:
        raise ComponentHoldsNoFrame(
            component_id=record.component_id,
            revision=record.revision,
            detail=(
                f"a {record.stored_intent['type']} binds no frame, so it has no rendering on "
                "another one"
            ),
        )
    stored = FrameRef(**stored_body)
    if target == stored:
        return
    prefixes = (stored.spec_id.split("_", 1)[0], target.spec_id.split("_", 1)[0])
    if prefixes == ("spec", "spec"):
        accepted = _same_dataset_rendering(
            stored=stored,
            recorded=record.frame_rendering,
            target=target,
            snapshot_reader=deps.snapshot_reader,
        )
        rule = "the same dataset and rendering as"
    elif prefixes == ("ops", "ops"):
        accepted = _same_recipe(stored=stored, target=target, recipe_reader=deps.recipe_reader)
        rule = "a recipe with the same normal_form_hash as"
    else:
        accepted = False
        rule = "a frame of the same kind as"
    if not accepted:
        raise RenderTargetMismatch(
            component_id=record.component_id,
            revision=record.revision,
            detail=(
                f"frame {target.spec_id!r} at content_version {target.content_version!r} is "
                f"not on record as {rule} the stored frame {stored.spec_id!r} at "
                f"content_version {stored.content_version!r}"
            ),
        )


@dataclass(frozen=True)
class _LoadedRevision:
    """The one revision a render request loaded, read again by the drawing without the store."""

    record: RevisionRecord
    store: RevisionStore

    def read_revision(self, *, component_id: str, revision: int) -> RevisionRecord:
        return self.record

    def composition_of(self, *, component_id: str) -> CompositionMembership | None:
        return self.store.composition_of(component_id=component_id)


def build_render_router(
    *,
    deps: ComponentsDeps,
    run: Callable[[Callable[[], Response]], Awaitable[Response]],
    live_refresh: LiveRefreshPrincipal | None,
) -> APIRouter:
    """The two render routes, run through the components door's `run` on its `deps`.
    `live_refresh=None` refuses every caller.
    """
    principal = live_refresh if live_refresh is not None else _NO_PRINCIPAL
    router = APIRouter(route_class=principal.route_class())

    def accepted_revision(*, component_id: str, revision: int, target: FrameRef) -> RevisionRecord:
        record = read_stored_revision(
            component_id=component_id, revision=revision, revision_store=deps.revision_store
        )
        _accept_target(record=record, target=target, deps=deps)
        return record

    @router.post(RENDER_PATH, responses={200: {"model": ComponentReadResponse}})
    async def render_component_revision(
        component_id: ComponentIdPath,
        body: Annotated[RenderBody, Body(openapi_examples=RENDER_BODY)],
        revision: RevisionPath,
    ) -> JSONResponse:
        """Draw one stored revision on the frame the body names. Appends no revision."""
        require_component_id(component_id)
        target = _target_frame(
            spec_id=body.frame.spec_id, content_version=body.frame.content_version
        )

        def job() -> JSONResponse:
            record = accepted_revision(component_id=component_id, revision=revision, target=target)
            with replaying_stored_intent():
                reply = render_component(
                    component_id=component_id,
                    revision=revision,
                    target_frame=target,
                    frame_store=deps.frame_store,
                    revision_store=cast(
                        RevisionStore, _LoadedRevision(record, deps.revision_store)
                    ),
                    release_registry=deps.release_registry,
                    vocabulary_source=deps.vocabulary_source,
                )
            retention = stated_retention(target, snapshot_reader=deps.snapshot_reader)
            return JSONResponse(
                {
                    **serialize_read_reply(reply, stored_intent=record.stored_intent),
                    "retention": retention,
                },
                headers={"Cache-Control": "no-store"},
            )

        return cast(JSONResponse, await run(job))

    @router.get(
        RENDER_DATA_PATH,
        response_class=Response,
        responses={
            200: {
                "description": "The rows behind every value the revision shows when drawn on "
                "the named frame, as the component data route serves a stored revision's.",
                "content": {media_type: {} for media_type in COMPONENT_DATA_MEDIA_TYPES},
            }
        },
    )
    async def read_rendered_component_data(
        component_id: ComponentIdPath,
        spec_id: Annotated[str, Query(openapi_examples=SPEC_ID)],
        content_version: Annotated[str, Query(openapi_examples=CONTENT_VERSION)],
        revision: RevisionPath,
        format_: Literal["csv", "xlsx", "parquet"] = Query(
            "csv", alias="format", openapi_examples=FORMAT
        ),
        bundle: bool = Query(True, openapi_examples=BUNDLE),
    ) -> Response:
        """The data export of one stored revision drawn on the frame the query names."""
        require_component_id(component_id)
        target = _target_frame(spec_id=spec_id, content_version=content_version)

        def job() -> Response:
            record = accepted_revision(component_id=component_id, revision=revision, target=target)
            with replaying_stored_intent():
                exported = export_component_data(
                    component_id=component_id,
                    revision=revision,
                    format=format_,
                    bundle=bundle,
                    revision_store=cast(
                        RevisionStore, _LoadedRevision(record, deps.revision_store)
                    ),
                    frame_store=deps.frame_store,
                    site_url=deps.site.public_site_url,
                    target_frame=target,
                    release_registry=deps.release_registry,
                )
            return Response(
                content=exported.data,
                media_type=exported.media_type,
                headers={
                    "Content-Disposition": artifact_content_disposition(exported.file_name),
                    "Cache-Control": "no-store",
                },
            )

        return await run(job)

    return router
