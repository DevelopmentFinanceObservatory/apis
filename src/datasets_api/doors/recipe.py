"""The recipe door writes and reads derived frames' recipes.

Routes:

- `PUT /api/datasets/frames/{spec_id}/{content_version}/recipe` stores the recipe of a
  published `ops_`/`ocv_` frame and indexes its `replay_key`. It is how a frame published
  without a recipe gains one. A repeat write with the same `normal_form_hash` and `replay_key`
  answers 200 with `created` false. The store keeps the recipe in the canonical form,
  `schema_version` 2: a body stating 1 is brought to it as `maintenance normalise-recipes`
  brings a stored row (`RecipeStore.normalised`), and a body stating 2 must be in it and give
  its own hashes (`recipe_store.form_faults`); a body stating 2 outside that form answers
  `request_invalid` (400) naming each fault. A body stating 1 that the rewrite cannot bring to
  2, as one holding a root that states a scope, is stored as sent at version 1 and logs one
  `datasets_recipe_stored_unnormalised` warning with its skip reasons, among them
  `periods_moved` for a body whose anchor hoist changes the roots its latest period is taken
  over. With `DATASETS_RECIPE_WRITE_FENCE` on, such a body answers `request_invalid` (400)
  naming its reasons and nothing is written. A later `normalise-recipes` run settles the
  version 1 rows these writes leave, where it can.
- `GET /api/datasets/frames/{spec_id}/{content_version}/recipe` returns the stored recipe as
  stored, its `schema_version` with it: 2 for a canonical row, 1 for one in its writer's form.
- `GET /api/datasets/recipes/replays/{replay_key}` returns the frame stored under a replay key.

Every route requires the `publish` grant (`datasets_api.principals`), checked before FastAPI
validates the path or reads a body, so a caller lacking it gets `publish_not_permitted` (403)
whatever it sends.

`recipe_not_found` (404) answers a read of a pair holding no recipe and a replay key no recipe
carries. `snapshot_not_found` (404) answers a recipe write for a pair with no version row.
`publish_conflict` (409) answers a write the recipe store refuses, with the `constraint_id`
values of `datasets_api.recipe_store`. `request_invalid` (400) answers a malformed path id or
body, and `service_unavailable` (503) a full executor.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Annotated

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
    OcvContentVersion,
    OpsSpecId,
    PostedRecipe,
    Recipe,
    ReplayKey,
)
from datasets_api.recipe_store import (
    FormFault,
    RecipeDiverges,
    RecipeFormRefused,
    RecipeFrameNotStored,
    RecipeStore,
    ReplayKeyHeld,
)
from datasets_api.timings import door_call, run_with_timings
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


class RecipeBackpressure(Backpressure):
    """A full recipe semaphore maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    detail = "the recipe door is at its concurrent-call capacity right now; retry"


def classify_recipe_exception(exc: BaseException) -> ProblemSpec | None:
    # Covers the recipe store's refusals.
    return classify_publish_exception(exc)


class RecipeWriteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(description="the id of the frame the recipe belongs to")
    content_version: str = Field(
        description="the content version of the frame the recipe belongs to"
    )
    created: bool = Field(
        description=(
            "true when this call stored the recipe; false when the frame already held a "
            "recipe with the same normal_form_hash and replay_key, or one naming the same "
            "recipe in canonical form"
        )
    )
    normal_form_hash: str = Field(
        description="the normal_form_hash the frame's stored recipe holds, which names its cards"
    )
    replay_key: str = Field(description="the replay_key the frame's stored recipe holds")


class ReplayedFrameResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(description="the id of the frame the replay key names")
    content_version: str = Field(
        description="the content version of the frame the replay key names"
    )


_PUT_RECIPE_DESCRIPTION = """\
Store the recipe of a published frame and index its replay key. Use it to give a frame published without a recipe one; \
`POST /api/datasets/frames/publish` stores the recipe of a frame as it publishes it.

The store keeps recipes in one canonical form. A body that states `schema_version` 1 is brought to that form when the \
rewrite can do so. A body that states 2 must already be in that form and give its own hashes. Writing the same \
recipe again answers `200` with `created` false.

The caller needs the `publish` grant.

An unknown frame answers `404` with code `snapshot_not_found`. A body outside the canonical form, naming each fault, \
answers `400` with code `request_invalid`. A recipe that differs from the one stored, or a replay key another frame \
holds, answers `409` with code `publish_conflict`. A caller without the grant answers `403` with code \
`publish_not_permitted`.
"""

_GET_RECIPE_DESCRIPTION = """\
Return the recipe stored for a published frame, as stored: `schema_version` 2 for a canonical recipe and 1 for one kept in \
its writer's form. The response is not cached.

The caller needs the `publish` grant. A frame with no recipe answers `404` with code `recipe_not_found`, and a caller \
without the grant answers `403` with code `publish_not_permitted`.
"""

_GET_REPLAY_DESCRIPTION = """\
Return the spec id and content version of the frame stored under a replay key. Use it to reach the frame a recipe \
replays to; `GET /api/datasets/frames/{spec_id}/{content_version}/recipe` goes the other way. The response is not cached.

The caller needs the `publish` grant. A key no recipe carries answers `404` with code `recipe_not_found`, and a \
caller without the grant answers `403` with code `publish_not_permitted`.
"""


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
        summary="Store a published frame's recipe",
        description=_PUT_RECIPE_DESCRIPTION,
        response_description="Whether this call stored the recipe, and the hashes that name it.",
    )
    async def put_recipe(
        spec_id: Annotated[
            OpsSpecId, Path(description="the id of the published frame, an `ops_` id")
        ],
        content_version: Annotated[
            OcvContentVersion,
            Path(description="the content version of the published frame, an `ocv_` id"),
        ],
        body: PostedRecipe,
    ) -> JSONResponse:
        written, server_timing = await run(
            write_frame_recipe,
            recipe_store=deps.get().recipe_store,
            spec_id=spec_id,
            content_version=content_version,
            recipe=body,
        )
        response = RecipeWriteResponse(
            spec_id=spec_id,
            content_version=content_version,
            created=written.created,
            normal_form_hash=written.normal_form_hash,
            replay_key=written.replay_key,
        )
        return JSONResponse(
            response.model_dump(mode="json"), headers={"Server-Timing": server_timing}
        )

    @router.get(
        "/api/datasets/frames/{spec_id}/{content_version}/recipe",
        response_model=Recipe,
        summary="Read a published frame's recipe",
        description=_GET_RECIPE_DESCRIPTION,
        response_description="The recipe as stored.",
    )
    async def get_recipe(
        spec_id: Annotated[
            OpsSpecId, Path(description="the id of the published frame, an `ops_` id")
        ],
        content_version: Annotated[
            OcvContentVersion,
            Path(description="the content version of the published frame, an `ocv_` id"),
        ],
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
        summary="Find a frame by its replay key",
        description=_GET_REPLAY_DESCRIPTION,
        response_description="The frame stored under the replay key.",
    )
    async def get_replay(
        replay_key: Annotated[
            ReplayKey,
            Path(description="the replay key a frame's recipe holds, an `rpk_` key"),
        ],
    ) -> JSONResponse:
        frame, server_timing = await run(
            _read_replay, replay_key=replay_key, recipe_store=deps.get().recipe_store
        )
        return JSONResponse(
            frame.model_dump(mode="json"), headers=no_store_headers(server_timing=server_timing)
        )

    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.recipe"),
        classify=classify_recipe_exception,
        exception_types=(
            RecipeNotFound,
            ReplayNotFound,
            RecipeBackpressure,
            RecipeFrameNotStored,
            RecipeFormRefused,
            RecipeDiverges,
            ReplayKeyHeld,
            PublishNotPermitted,
        ),
        endpoint_exemplars={
            "datasets.recipe": (
                RecipeNotFound(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                ReplayNotFound(replay_key="rpk_exemplar"),
                RecipeBackpressure(),
                RecipeFrameNotStored(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                RecipeFormRefused(
                    spec_id="ops_exemplar",
                    content_version="ocv_exemplar",
                    faults=[FormFault.TREE],
                ),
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
    "ReplayNotFound",
    "build_recipe_door",
    "classify_recipe_exception",
]
