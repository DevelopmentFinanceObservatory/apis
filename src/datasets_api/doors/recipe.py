"""The recipe door writes and reads derived frames' recipes.

Routes:

- `PUT /api/datasets/frames/{spec_id}/{content_version}/recipe` stores the recipe of a
  published `ops_`/`ocv_` frame and indexes its `replay_key`. It is how a frame published
  without a recipe gains one. A repeat write with the same `normal_form_hash` and `replay_key`
  answers 200 with `created` false.
- `GET /api/datasets/frames/{spec_id}/{content_version}/recipe` returns the stored recipe.
- `GET /api/datasets/recipes/replays/{replay_key}` returns the frame stored under a replay key.
- `POST /api/datasets/recipes/replays/lookup` takes a stored frame pair and the current identity
  of each of its recipe's roots, and returns the replay key a run of that recipe on those roots
  would store its frame under, with the frame stored under it or null (`lookup_replay`). The key
  is the one the analysis route computes for such a run (`analysis._recipe_hashes`): the stored
  recipe's `normal_form_hash`, the roots' identities in the recipe's `roots` order
  (`dfo_analysis_engine.recipe.root_identity`), and this build's execution identity.

Every route requires the `publish` grant (`datasets_api.principals`), checked before FastAPI
validates the path or reads a body, so a caller lacking it gets `publish_not_permitted` (403)
whatever it sends.

`recipe_not_found` (404) answers a read or a lookup of a pair holding no recipe and a replay key
no recipe carries. `snapshot_not_found` (404) answers a recipe write for a pair with no version row.
`publish_conflict` (409) answers a write the recipe store refuses, with the `constraint_id`
values of `datasets_api.recipe_store`. `request_invalid` (400) answers a malformed path id or
body, and a lookup naming another number of roots than its recipe holds, at pointer `/roots`.
`service_unavailable` (503) answers a full executor.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Annotated, Protocol

from fastapi import APIRouter, Path
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from datasets_api.backpressure import Backpressure
from datasets_api.config import DatasetsBuildSettings
from datasets_api.deps import DepsCell
from datasets_api.doors.publish import classify_publish_exception, write_frame_recipe
from datasets_api.headers import no_store_headers
from datasets_api.principals import Grant, Principals, PublishNotPermitted, granted_route_class
from datasets_api.publish_models import (
    MAX_INPUT_CONTENT_VERSIONS,
    OcvContentVersion,
    OpsSpecId,
    Recipe,
    ReplayKey,
)
from datasets_api.recipe_store import (
    RecipeDiverges,
    RecipeFrameNotStored,
    RecipeReader,
    RecipeStore,
    ReplayedFrame,
    ReplayKeyHeld,
)
from datasets_api.timings import door_call, run_with_timings
from dfo_analysis_engine.execution_identity import current_execution_identity
from dfo_analysis_engine.recipe import replay_key, root_identity
from dfo_platform import ProblemSpec
from dfo_platform.doors import DoorContribution, route_registry_endpoints
from dfo_platform.problem import Refusal

logger = logging.getLogger(__name__)


class RecipeNotFound(Refusal):
    """The pair holds no recipe. Maps to `recipe_not_found` (404)."""

    code = "recipe_not_found"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        super().__init__(f"spec_id {spec_id!r} content_version {content_version!r} holds no recipe")


class ReplayNotFound(Refusal):
    """No recipe carries the replay key. Maps to `recipe_not_found` (404)."""

    code = "recipe_not_found"

    def __init__(self, *, replay_key: str) -> None:
        super().__init__(f"no frame is stored under replay_key {replay_key!r}")


class ReplayRootsMismatch(Refusal):
    """A replay lookup names another number of roots than the frame's recipe holds. Maps to
    `request_invalid` (400) at `/roots`."""

    code = "request_invalid"
    pointer = "/roots"

    def __init__(self, *, spec_id: str, content_version: str, named: int, held: int) -> None:
        super().__init__(
            f"the recipe of spec_id {spec_id!r} content_version {content_version!r} holds "
            f"{held} root(s); the lookup names {named}"
        )


class RecipeBackpressure(Backpressure):
    """A full recipe semaphore maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    detail = "the recipe door is at its concurrent-call capacity right now; retry"


def classify_recipe_exception(exc: BaseException) -> ProblemSpec | None:
    # Covers the recipe store's refusals.
    return classify_publish_exception(exc)


class RecipeWriteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str
    created: bool = Field(
        description=(
            "true when this call stored the recipe; false when the frame already held a "
            "recipe with the same normal_form_hash and replay_key"
        )
    )


class ReplayedFrameResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str


class ReplayFrame(BaseModel):
    """A derived frame's pair."""

    model_config = ConfigDict(extra="forbid")

    spec_id: OpsSpecId
    content_version: OcvContentVersion


class ReplayRoot(BaseModel):
    """A root's current identity (`dfo_analysis_engine.recipe.root_identity`): its dataset
    pair, and the enrichment stamp a run names its frame under when it has one."""

    model_config = ConfigDict(extra="forbid")

    spec_id: Annotated[str, Field(pattern=r"^spec_[0-9a-f]{32}$")]
    content_version: Annotated[str, Field(pattern=r"^cv_[0-9a-f]{32}$")]
    enrichment_stamp: Annotated[str, Field(min_length=1, max_length=200)] | None = Field(
        default=None,
        description="the stamp a run names the root's frame under; absent or null for none",
    )


class ReplayLookupRequest(BaseModel):
    """`POST /api/datasets/recipes/replays/lookup`: a stored frame and its roots now."""

    model_config = ConfigDict(extra="forbid")

    frame: ReplayFrame = Field(description="the derived frame whose stored recipe is replayed")
    roots: list[ReplayRoot] = Field(
        max_length=MAX_INPUT_CONTENT_VERSIONS,
        description="each root's current identity, one per root, in the recipe's roots order",
    )


class ReplayLookupResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    replay_key: ReplayKey = Field(
        description=(
            "the key a run of the frame's recipe on the named roots, under this build's "
            "execution identity, stores its frame under"
        )
    )
    frame: ReplayedFrameResponse | None = Field(
        description="the frame stored under replay_key, or null when no recipe carries it"
    )


class ReplayIndex(RecipeReader, Protocol):
    """The two reads a replay lookup makes of the recipe store."""

    def read_replay(self, *, replay_key: str) -> ReplayedFrame | None: ...


def lookup_replay(
    *,
    frame: ReplayFrame,
    roots: list[ReplayRoot],
    recipe_store: ReplayIndex,
) -> ReplayLookupResponse:
    """The replay key of `frame`'s stored recipe on `roots` and the frame stored under it.

    Raises:
        RecipeNotFound: `frame` holds no recipe.
        ReplayRootsMismatch: `roots` is not one entry for each of the recipe's roots.
    """
    record = recipe_store.read_recipe(spec_id=frame.spec_id, content_version=frame.content_version)
    if record is None:
        raise RecipeNotFound(spec_id=frame.spec_id, content_version=frame.content_version)
    held = record.body.get("roots")
    held_count = len(held) if isinstance(held, list) else 0
    if len(roots) != held_count:
        raise ReplayRootsMismatch(
            spec_id=frame.spec_id,
            content_version=frame.content_version,
            named=len(roots),
            held=held_count,
        )
    key = replay_key(
        normal_form_hash=record.normal_form_hash,
        root_datasets=[
            root_identity(
                {"spec_id": root.spec_id, "content_version": root.content_version},
                enrichment_stamp=root.enrichment_stamp,
            )
            for root in roots
        ],
        execution_identities=[current_execution_identity().canonical_string()],
    )
    stored = recipe_store.read_replay(replay_key=key)
    return ReplayLookupResponse(
        replay_key=key,
        frame=None
        if stored is None
        else ReplayedFrameResponse(spec_id=stored.spec_id, content_version=stored.content_version),
    )


def _read_recipe(
    *, spec_id: str, content_version: str, recipe_store: RecipeStore
) -> dict[str, object]:
    record = recipe_store.read_recipe(spec_id=spec_id, content_version=content_version)
    if record is None:
        raise RecipeNotFound(spec_id=spec_id, content_version=content_version)
    return dict(record.body)


def _read_replay(*, replay_key: str, recipe_store: RecipeStore) -> ReplayedFrameResponse:
    frame = recipe_store.read_replay(replay_key=replay_key)
    if frame is None:
        raise ReplayNotFound(replay_key=replay_key)
    return ReplayedFrameResponse(spec_id=frame.spec_id, content_version=frame.content_version)


def build_recipe_door(
    *,
    deps: DepsCell,
    settings: DatasetsBuildSettings,
    principal_header: str | None = None,
    allowed_principals: frozenset[str] | None = None,
) -> DoorContribution:
    """Build the recipe door over the surface's dependency cell. Calls run on the read
    executor against the surface's recipe store, the one the publish door writes to.

    Every route admits the `publish` grant, held by `allowed_principals`, which defaults to
    `settings.first_party_principal` as on the publish door.
    """
    require_publish = Principals.resolve(
        settings=settings, principal_header=principal_header, publish=allowed_principals
    ).require(Grant.publish)

    async def run[T](fn: Callable[..., T], /, **kwargs: object) -> tuple[T, str]:
        """Run a store call on the read executor. Return its result and `Server-Timing`."""
        with door_call("recipe", logger=logger) as call:
            result = await deps.get().read_executor.run(
                functools.partial(run_with_timings, fn, call.timings, **kwargs),
                refuse=RecipeBackpressure,
            )
        return result, call.server_timing

    router = APIRouter(route_class=granted_route_class(require_publish))

    @router.put(
        "/api/datasets/frames/{spec_id}/{content_version}/recipe",
        response_model=RecipeWriteResponse,
    )
    async def put_recipe(
        spec_id: Annotated[OpsSpecId, Path()],
        content_version: Annotated[OcvContentVersion, Path()],
        body: Recipe,
    ) -> JSONResponse:
        created, server_timing = await run(
            write_frame_recipe,
            recipe_store=deps.get().recipe_store,
            spec_id=spec_id,
            content_version=content_version,
            recipe=body,
        )
        response = RecipeWriteResponse(
            spec_id=spec_id, content_version=content_version, created=created
        )
        return JSONResponse(
            response.model_dump(mode="json"), headers={"Server-Timing": server_timing}
        )

    @router.get(
        "/api/datasets/frames/{spec_id}/{content_version}/recipe",
        response_model=Recipe,
    )
    async def get_recipe(
        spec_id: Annotated[OpsSpecId, Path()],
        content_version: Annotated[OcvContentVersion, Path()],
    ) -> JSONResponse:
        recipe, server_timing = await run(
            _read_recipe,
            spec_id=spec_id,
            content_version=content_version,
            recipe_store=deps.get().recipe_store,
        )
        return JSONResponse(recipe, headers=no_store_headers(server_timing=server_timing))

    @router.get(
        "/api/datasets/recipes/replays/{replay_key}",
        response_model=ReplayedFrameResponse,
    )
    async def get_replay(replay_key: Annotated[ReplayKey, Path()]) -> JSONResponse:
        frame, server_timing = await run(
            _read_replay, replay_key=replay_key, recipe_store=deps.get().recipe_store
        )
        return JSONResponse(
            frame.model_dump(mode="json"), headers=no_store_headers(server_timing=server_timing)
        )

    @router.post(
        "/api/datasets/recipes/replays/lookup",
        response_model=ReplayLookupResponse,
    )
    async def post_replay_lookup(body: ReplayLookupRequest) -> JSONResponse:
        looked_up, server_timing = await run(
            lookup_replay,
            frame=body.frame,
            roots=body.roots,
            recipe_store=deps.get().recipe_store,
        )
        return JSONResponse(
            looked_up.model_dump(mode="json"),
            headers=no_store_headers(server_timing=server_timing),
        )

    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.recipe"),
        classify=classify_recipe_exception,
        exception_types=(
            RecipeNotFound,
            ReplayNotFound,
            ReplayRootsMismatch,
            RecipeBackpressure,
            RecipeFrameNotStored,
            RecipeDiverges,
            ReplayKeyHeld,
            PublishNotPermitted,
        ),
        endpoint_exemplars={
            "datasets.recipe": (
                RecipeNotFound(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                ReplayNotFound(replay_key="rpk_exemplar"),
                ReplayRootsMismatch(
                    spec_id="ops_exemplar", content_version="ocv_exemplar", named=2, held=1
                ),
                RecipeBackpressure(),
                RecipeFrameNotStored(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                RecipeDiverges(
                    spec_id="ops_exemplar", content_version="ocv_exemplar", field="normal_form_hash"
                ),
                ReplayKeyHeld(
                    replay_key="rpk_exemplar",
                    spec_id="ops_exemplar",
                    content_version="ocv_exemplar",
                    holder_spec_id="ops_holder",
                    holder_content_version="ocv_holder",
                ),
                PublishNotPermitted(),
            )
        },
    )


__all__ = [
    "RecipeBackpressure",
    "RecipeNotFound",
    "ReplayFrame",
    "ReplayIndex",
    "ReplayLookupRequest",
    "ReplayLookupResponse",
    "ReplayNotFound",
    "ReplayRoot",
    "ReplayRootsMismatch",
    "build_recipe_door",
    "classify_recipe_exception",
    "lookup_replay",
]
