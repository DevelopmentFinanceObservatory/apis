"""`GET /internal/refresh`: swaps the graph release and the origin catalogue inside a request,
and gives an instance's start-up builds CPU.

Cloud Run gives an instance CPU only while a request is open, so a swap on a background thread
starves on a quiet instance. A liveness probe calls this route on every instance, and the route
stays open while a due recheck runs (`ReleaseService.refresh`, `CatalogueService.refresh`).

The route reads the services the process already serves (`RefCountedSingleton.current`). It builds
none and does not take a lease, so it does nothing where no surface serves one. It answers 200 whatever
the recheck did, since a failed or slow one leaves the instance serving what it had, and a
liveness failure would restart it.

An app's first call also stays open for the first attempt of the builds that start beside
serving: the skills index (`SharedSkillsIndex`), and the Graph schema, UN terms and variables
(`STARTUP_BUILD_SLOT`). Cloud Run sends that call as the instance reports ready, so the builds
have CPU on an instance with no traffic. The call waits for them and the rechecks together, under
the one cap. Later calls wait for the rechecks alone. A failed build ends the wait like a
finished one.

One dedicated thread waits for the rechecks, whatever the number of callers, so a full shared
executor cannot delay the answer. A call that finds a wait running joins it, and every call
answers within `REFRESH_TIMEOUT_SECONDS`.

On the Graph surface a release swap pins the catalogue
(`CatalogueService.hold_for_release_swap`) and fails while a catalogue load is running, so the
two rechecks never overlap here. While the release's runs, requests start none for the catalogue
(`CatalogueService.hold_rechecks`), the catalogue's starts only once the release's has finished,
and one that outlasts its call is finished before the next release recheck. A process nobody calls
the route on goes back to rechecks that requests start, three recheck intervals after the
last call.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

from fastapi import FastAPI, Request, Response

from dfo_data_tools.indexes.origin_catalogue.serving import service as catalogue_serving
from dfo_data_tools.indexes.skills_index import shared as skills_serving
from dfo_data_tools.platform.web.state import STARTUP_BUILD_SLOT, StateNotSet
from dfo_data_tools.release.serving import service as release_serving

logger = logging.getLogger(__name__)

REFRESH_PATH = "/internal/refresh"

REFRESH_TIMEOUT_SECONDS = 50.0
"""The longest a call waits, for both rechecks and the start-up builds, under the probe's
60-second timeout."""


class _ServingRefresh:
    """Runs the two rechecks in turn. `run` is called from one thread at a time."""

    def __init__(self) -> None:
        self._catalogue_unfinished = False

    def run(self) -> None:
        """Waits for a due release recheck, then a due catalogue recheck, under one cap."""
        try:
            self._run(deadline=time.monotonic() + REFRESH_TIMEOUT_SECONDS)
        except Exception:
            logger.exception("serving refresh failed; the process serves what it had")

    def _run(self, *, deadline: float) -> None:
        catalogue = catalogue_serving.singleton.current
        release = release_serving.singleton.current
        with catalogue.hold_rechecks() if catalogue is not None else nullcontext():
            if (
                catalogue is not None
                and self._catalogue_unfinished
                and not self._refresh_catalogue(catalogue, deadline)
            ):
                return
            if release is not None and not release.refresh(timeout=_remaining(deadline)):
                return
        if catalogue is not None:
            self._refresh_catalogue(catalogue, deadline)

    def _refresh_catalogue(
        self, catalogue: catalogue_serving.CatalogueService, deadline: float
    ) -> bool:
        finished = catalogue.refresh(timeout=_remaining(deadline))
        self._catalogue_unfinished = not finished
        return finished


def _remaining(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


async def _startup_builds(request: Request) -> None:
    """Returns once the first attempt of each start-up build this process runs has ended."""
    index = skills_serving.singleton.current
    if index is not None:
        await index.wait_for_first_build_attempt()
    try:
        warming = STARTUP_BUILD_SLOT(request)
    except StateNotSet:
        return
    # `wait` leaves the builds running when this call is cancelled.
    await asyncio.wait({warming})


def install_serving_refresh(app: FastAPI) -> None:
    """Adds `GET /internal/refresh` to `app`, outside its OpenAPI document."""
    serving = _ServingRefresh()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="serving-refresh")
    running: asyncio.Future[None] | None = None
    called = False

    @app.get(REFRESH_PATH, include_in_schema=False)
    async def refresh(request: Request) -> Response:
        nonlocal running, called
        first, called = not called, True
        if running is None or running.done():
            running = asyncio.get_running_loop().run_in_executor(executor, serving.run)
        waits: set[asyncio.Future[None]] = {running}
        builds = asyncio.create_task(_startup_builds(request)) if first else None
        if builds is not None:
            waits.add(builds)
        try:
            # Neither a timeout nor a caller that goes away cancels the wait others have joined.
            await asyncio.wait(waits, timeout=REFRESH_TIMEOUT_SECONDS)
        finally:
            if builds is not None:
                builds.cancel()
        return Response(headers={"Cache-Control": "no-store"})
