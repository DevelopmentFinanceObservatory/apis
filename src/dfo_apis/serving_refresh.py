"""`GET /internal/refresh`: swaps the graph release and the origin catalogue inside a request.

Cloud Run gives an instance CPU only while a request is open, so a swap on a background thread
starves on a quiet instance. A liveness probe calls this route on every instance, and the route
stays open while a due recheck runs (`ReleaseService.refresh`, `CatalogueService.refresh`).

The route reads the services the process already serves (`RefCountedSingleton.current`). It builds
none and does not take a lease, so it does nothing where no surface serves one. It answers 200 whatever
the recheck did, since a failed or slow one leaves the instance serving what it had, and a
liveness failure would restart it.

One dedicated thread does the waiting, whatever the number of callers, so a full shared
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

from fastapi import FastAPI, Response

from dfo_data_tools.indexes.origin_catalogue.serving import service as catalogue_serving
from dfo_data_tools.release.serving import service as release_serving

logger = logging.getLogger(__name__)

REFRESH_PATH = "/internal/refresh"

REFRESH_TIMEOUT_SECONDS = 50.0
"""The longest a call waits for both rechecks, under the probe's 60-second timeout."""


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


def install_serving_refresh(app: FastAPI) -> None:
    """Adds `GET /internal/refresh` to `app`, outside its OpenAPI document."""
    serving = _ServingRefresh()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="serving-refresh")
    running: asyncio.Future[None] | None = None

    @app.get(REFRESH_PATH, include_in_schema=False)
    async def refresh() -> Response:
        nonlocal running
        if running is None or running.done():
            running = asyncio.get_running_loop().run_in_executor(executor, serving.run)
        # Neither a timeout nor a caller that goes away cancels the wait others have joined.
        await asyncio.wait({running}, timeout=REFRESH_TIMEOUT_SECONDS)
        return Response(headers={"Cache-Control": "no-store"})
