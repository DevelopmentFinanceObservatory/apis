"""The search route group, mounted by `DFO_V2_MOUNT_SEARCH`.

The group's routes read Search's dependencies from the `SearchDepsCell` the Search surface's
lifespan fills. They bind every request through `bound_search_deps`: the surface's request scope,
a fresh generation stamp, and the same `SearchDeps` the v1 Search routes read.
The catalogue and the planner's scope reader run without a model.
The group also serves route 4, `POST /v2/search/resolve`, and route 7, `GET /v2/datasets/{id}/options`, both admitted
by the one `Admission` of route 4's services.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.search.models.stated_scope import StatedScopeRequest
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.scope_names import public_option, public_params
from dfo_apis.v2.service import first_party_route_class
from search.catalogue.artifact import CatalogueArtifact
from search.catalogue.response import catalogue_response, place_catalogue_response
from search.engine.deps import SearchDeps, SearchDepsCell
from search.engine.stated_scopes import read_scopes

if TYPE_CHECKING:
    # Route 4 imports `bound_search_deps` from this module.
    from dfo_apis.v2.answer.route import AnswerServices
    from dfo_apis.v2.edit_checks import EditChecks


@asynccontextmanager
async def bound_search_deps(cell: SearchDepsCell) -> AsyncGenerator[SearchDeps]:
    """Bind one `/v2` request to Search's dependencies (`SearchDepsCell.bound`).

    Raises:
        ProblemError: `service_unavailable` when the Search surface's lifespan has not set the
            cell, or has exited.
    """
    if not cell.is_set:
        raise ProblemError(
            "service_unavailable", detail="Search is starting or stopping. Retry shortly."
        )
    async with cell.bound() as deps:
        yield deps


STATED_SCOPE_PATH = "/internal/search/stated-scope"


def scope_router(principals: Callable[[], Principals]) -> APIRouter:
    """Check the planner's publish grant before reading any posted text."""

    router = APIRouter(route_class=first_party_route_class(principals, grant=Grant.publish))

    @router.post(STATED_SCOPE_PATH, include_in_schema=False)
    def stated_scope(body: StatedScopeRequest) -> Response:
        try:
            readings = read_scopes(body)
        except EngineInputError as exc:
            raise ProblemError("request_invalid", detail=str(exc), pointer=exc.pointer) from exc
        answer = readings.model_dump(mode="json")
        for reading in answer["readings"]:
            reading["mentions"] = [public_option(mention) for mention in reading["mentions"]]
            reading["entries"] = [
                public_params(entry, "axis", "option_id") for entry in reading["entries"]
            ]
        return JSONResponse(answer, headers={"Cache-Control": "no-store"})

    return router


def loaded_catalogue(cell: SearchDepsCell) -> CatalogueArtifact | None:
    """The published search catalogue Search has loaded, or `None` while it has none."""
    service = cell.get().search_catalogue if cell.is_set else None
    return service.current() if service is not None else None


def service_catalogue(cell: SearchDepsCell) -> dict[str, Any] | None:
    """The counts and example questions `GET /v2` states of the loaded catalogue."""
    artifact = loaded_catalogue(cell)
    if artifact is None:
        return None
    held, aid = artifact.counts, artifact.counts.aid
    counts: dict[str, Any] = {
        "indicators": held.indicators,
        "datasets": held.datasets,
        "publishers": held.publishers,
        "countries": held.countries,
        "donors": aid.donors,
        "recipients": aid.recipients,
    }
    if aid.years is not None:
        counts["aid_years"] = {"from": aid.years.first, "to": aid.years.last}
    return {
        "version": artifact.catalogue_version,
        "counts": counts,
        "examples": [{"question": e.text, "place": e.place} for e in artifact.examples],
    }


def search_router(
    cell: SearchDepsCell,
    *,
    store: Callable[[], DatasetStore],
    checks: Callable[[], EditChecks],
    principals: Callable[[], Principals],
    buckets: MinuteBuckets,
    answers: AnswerServices | None = None,
    allowed_origins: frozenset[str] = frozenset(),
) -> APIRouter:
    """The search group's routes, reading Search's dependencies from `cell`: route 4
    (`dfo_apis.v2.answer.route`) and route 7 (`dfo_apis.v2.options`). `store` returns the
    dataset store a `base` body's and an options read's stored definition is read from.
    `answers` is what route 4 reads besides them and the admission both routes take, its
    callers read from the environment and its per-minute buckets `buckets`, the app's, when
    omitted. `allowed_origins` is the first-party
    allow-list route 4's `Origin` check reads. `checks` returns the checks route 5 stores by,
    which both routes check every edit they offer by, unless `answers.checks` names others."""
    from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices, answer_router
    from dfo_apis.v2.options import options_router

    services = answers or AnswerServices(callers=AnswerCallers.from_env(), buckets=buckets)
    checks = services.checks or checks
    router = APIRouter()

    internal = APIRouter(route_class=first_party_route_class(principals))

    @internal.get("/internal/search/catalogue")
    async def catalogue(request: Request, place: str | None = None) -> Response:
        """Counts and examples from one published build, optionally scoped to a country."""
        for key in request.query_params:
            if key != "place" or len(request.query_params.getlist(key)) != 1:
                raise ProblemError(
                    "request_invalid", parameter=key, detail="Only one place is allowed."
                )
        if place is not None and (
            not place.startswith("country/")
            or len(place) == len("country/")
            or any(c.isspace() for c in place)
        ):
            raise ProblemError("request_invalid", parameter="place", detail="Use a country id.")
        artifact = loaded_catalogue(cell)
        if artifact is None:
            raise ProblemError("service_unavailable", detail="The search catalogue is unavailable.")
        catalogue = (
            catalogue_response(artifact)
            if place is None
            else place_catalogue_response(artifact, place)
        )
        if catalogue is None:
            raise ProblemError(
                "request_invalid",
                parameter="place",
                detail="The catalogue holds no data for this country.",
            )
        return cached_response(request, catalogue.model_dump_json().encode(), CacheClass.NO_STORE)

    router.include_router(internal)
    router.include_router(
        answer_router(cell, services, store=store, checks=checks, allowed_origins=allowed_origins)
    )
    router.include_router(
        options_router(cell, store=store, checks=checks, admission=services.admission)
    )
    return router
