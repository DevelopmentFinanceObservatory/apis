"""The recipe door writes and reads derived frames' recipes.

Routes:

- `PUT /api/datasets/frames/{spec_id}/{content_version}/recipe` stores the recipe of a
  published `ops_`/`ocv_` frame and indexes its `replay_key`. It is how a frame published
  without a recipe gains one. A repeat write with the same `normal_form_hash` and `replay_key`
  answers 200 with `created` false. The store keeps the recipe in the canonical form,
  `schema_version` 2: a body stating 1 is brought to it as `maintenance normalise-recipes`
  brings a stored row (`RecipeStore.normalised`), and a body stating 2 must be in it and give
  its hashes (`recipe_store.form_faults`). A body stating 2 outside that form answers
  `request_invalid` (400) naming each fault. A body stating 1 that the rewrite cannot bring to
  2, as one with a root that states a scope, is stored as sent at version 1 and logs one
  `datasets_recipe_stored_unnormalised` warning with its skip reasons, among them
  `periods_moved` for a body whose anchor hoist changes the roots its latest period is taken
  over. With `DATASETS_RECIPE_WRITE_FENCE` on, such a body answers `request_invalid` (400)
  naming its reasons and nothing is written. A later `normalise-recipes` run settles the
  version 1 rows these writes leave, where it can.
- `GET /api/datasets/frames/{spec_id}/{content_version}/recipe` returns the stored recipe as
  stored, its `schema_version` with it: 2 for a canonical row, 1 for one in its writer's form.
- `GET /api/datasets/recipes/replays/{replay_key}` returns the frame stored under a replay key.

Every route requires the `publish` grant (`dfo_apis.datasets.admission.principals`), checked before FastAPI
validates the path or reads a body, so a caller lacking it gets `publish_not_permitted` (403)
whatever it sends.

`recipe_not_found` (404) answers a read of a pair with no recipe and a replay key no recipe
includes. `snapshot_not_found` (404) answers a recipe write for a pair with no version row.
`publish_conflict` (409) answers a write the recipe store refuses, with the `constraint_id`
values of `dfo_apis.datasets.analysis.recipes.store`. `request_invalid` (400) answers a malformed path id or
body, and `service_unavailable` (503) a full executor.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Body, Path
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.datasets.admission.principals import (
    Grant,
    Principals,
    PublishNotPermitted,
    granted_route_class,
)
from dfo_apis.datasets.analysis.published import write_frame_recipe
from dfo_apis.datasets.analysis.recipes.forms import (
    FormFault,
    RecipeFormRefused,
)
from dfo_apis.datasets.analysis.recipes.store import (
    RecipeDiverges,
    RecipeFrameNotStored,
    RecipeStore,
    ReplayKeyHeld,
)
from dfo_apis.datasets.doors.computed.publish import classify_publish_exception
from dfo_apis.datasets.doors.computed.publish_examples import (
    PUBLISHED_CONTENT_VERSION,
    PUBLISHED_SPEC_ID,
)
from dfo_apis.datasets.doors.examples import (
    DERIVED_CONTENT_VERSION,
    DERIVED_SPEC_ID,
    RECIPE_BODY,
    REPLAY_KEY,
    OcvContentVersion,
    OpsSpecId,
)
from dfo_apis.datasets.doors.headers import no_store_headers
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.models.recipe import Recipe, ReplayKey
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.timings import door_call, run_with_timings
from dfo_apis.datasets.wire.models.publish import PostedRecipe
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints
from dfo_data_tools.platform.wire.problem import ProblemSpec, Refusal

logger = logging.getLogger(__name__)


class RecipeNotFound(Refusal):
    """The pair has no recipe. Maps to `recipe_not_found` (404)."""

    code = "recipe_not_found"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        super().__init__(f"spec_id {spec_id!r} content_version {content_version!r} holds no recipe")


class ReplayNotFound(Refusal):
    """No recipe includes the replay key. Maps to `recipe_not_found` (404)."""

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

    spec_id: str
    content_version: str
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

    spec_id: str
    content_version: str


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

    Every route admits the `publish` grant, granted to `allowed_principals`, which defaults to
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
        spec_id: Annotated[OpsSpecId, Path(openapi_examples=PUBLISHED_SPEC_ID)],
        content_version: Annotated[
            OcvContentVersion, Path(openapi_examples=PUBLISHED_CONTENT_VERSION)
        ],
        body: Annotated[PostedRecipe, Body(openapi_examples=RECIPE_BODY)],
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
    )
    async def get_recipe(
        spec_id: Annotated[OpsSpecId, Path(openapi_examples=DERIVED_SPEC_ID)],
        content_version: Annotated[
            OcvContentVersion, Path(openapi_examples=DERIVED_CONTENT_VERSION)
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
    )
    async def get_replay(
        replay_key: Annotated[ReplayKey, Path(openapi_examples=REPLAY_KEY)],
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
