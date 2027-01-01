"""Process-wide skills index with a reference-counted refresh task.

Acquire and release run on the application event loop. The singleton lock guards only the refcount;
task cancellation and its await happen outside it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_release
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.skills_index.build import build_index
from dfo_data_tools.indexes.skills_index.config import (
    SKILLS_INDEX_FIRST_BUILD_RETRY_CEILING_SECONDS,
    SKILLS_INDEX_FIRST_BUILD_RETRY_INITIAL_SECONDS,
    SKILLS_INDEX_FIRST_BUILD_WAIT_SECONDS,
)
from dfo_data_tools.indexes.skills_index.graph import SkillsGraph
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.platform.runtime.singleton import RefCountedSingleton

if TYPE_CHECKING:
    from dfo_data_tools.release.serving.service import Release, ReleaseService

logger = logging.getLogger(__name__)


class SharedSkillsIndex:
    """Process-wide index and refresh task, managed by `acquire_shared_index` and
    `release_shared_index`.

    `index` is `None` until the first build succeeds. It rebuilds after each release swap, and
    retries with backoff after a failed build or failed reads. The swap callback only wakes the
    task, so builds never run on the recheck thread.
    """

    def __init__(
        self,
        *,
        graph: SkillsGraph,
        catalogue: Callable[[], Catalogue] | None = None,
        release: ReleaseService | None = None,
    ) -> None:
        self._graph = graph
        self._catalogue = catalogue
        self._release = release
        self.index: SkillsIndex | None = None
        self.build_attempts = 0
        self.first_build_deadline = (
            asyncio.get_running_loop().time() + SKILLS_INDEX_FIRST_BUILD_WAIT_SECONDS
        )
        # The event belongs to the running loop that constructs this instance.
        self._build_attempted = asyncio.Event()
        self._first_build_attempted = asyncio.Event()
        self._swapped = asyncio.Event()
        self._unregister_swap: Callable[[], None] | None = None
        if release is not None:
            loop = asyncio.get_running_loop()

            def wake(_release: Release) -> None:
                loop.call_soon_threadsafe(self._swapped.set)

            self._unregister_swap = release.on_swap(wake)
        self._task = asyncio.create_task(self._refresh_loop(), name="skills-index-refresh")

    async def wait_for_build_attempt(self) -> None:
        target = self.build_attempts + 1
        while self.build_attempts < target:
            await self._build_attempted.wait()
            self._build_attempted.clear()

    async def wait_for_first_build_attempt(self) -> None:
        await self._first_build_attempted.wait()

    async def ready(self, *, timeout_s: float) -> SkillsIndex | None:
        """The served index, or `None` when the first build has not finished in time or failed, so
        the caller refuses retryably or answers without skills.
        """
        if not self._first_build_attempted.is_set() and timeout_s > 0:
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(timeout_s):
                    await self._first_build_attempted.wait()
        return self.index

    async def _refresh_loop(self) -> None:
        retry_seconds = SKILLS_INDEX_FIRST_BUILD_RETRY_INITIAL_SECONDS
        while True:
            # Cleared before the build reads the served release, so a swap during the build triggers
            # another.
            self._swapped.clear()
            clean = await self._build_once()
            self.build_attempts += 1
            self._build_attempted.set()
            self._first_build_attempted.set()
            if clean:
                retry_seconds = SKILLS_INDEX_FIRST_BUILD_RETRY_INITIAL_SECONDS
                await self._swapped.wait()
            else:
                await asyncio.sleep(retry_seconds)
                retry_seconds = min(
                    retry_seconds * 2, SKILLS_INDEX_FIRST_BUILD_RETRY_CEILING_SECONDS
                )

    async def _build_once(self) -> bool:
        """Returns whether the build completed with no failed graph read."""
        started = time.monotonic()
        try:
            with (
                bound_catalogue(self._catalogue())
                if self._catalogue is not None
                else contextlib.nullcontext(),
                bound_release(self._release.snapshot())
                if self._release is not None
                else contextlib.nullcontext(),
            ):
                index = await asyncio.to_thread(build_index, graph=self._graph)
        except Exception:
            logger.exception("skills index build failed; the previous index keeps serving")
            return False
        self.index = index
        logger.info(
            "skills index built: %d skills in %.1f s, %d failed graph reads",
            len(index.skills),
            time.monotonic() - started,
            index.failed_reads,
        )
        if index.failed_reads:
            logger.warning(
                "skills index build had %d failed graph reads; it serves and is rebuilt",
                index.failed_reads,
            )
        return not index.failed_reads

    async def _close(self) -> None:
        if self._unregister_swap is not None:
            self._unregister_swap()
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._first_build_attempted.set()


def _build(
    graph: SkillsGraph | None,
    catalogue: Callable[[], Catalogue] | None,
    release: ReleaseService | None,
) -> SharedSkillsIndex:
    if graph is None:
        raise RuntimeError(
            "acquire_shared_index() needs a graph on the first call: no skills index "
            "has been built yet, and this acquirer passed graph=None"
        )
    return SharedSkillsIndex(graph=graph, catalogue=catalogue, release=release)


singleton: RefCountedSingleton[SharedSkillsIndex] = RefCountedSingleton(
    build=_build, label="skills index"
)


async def acquire_shared_index(
    *,
    graph: SkillsGraph | None = None,
    catalogue: Callable[[], Catalogue] | None = None,
    release: ReleaseService | None = None,
    wait_for_first_build: bool = True,
) -> SharedSkillsIndex:
    """Acquire the process-wide index, from a running event loop. Only the first call's `graph`,
    `catalogue` and `release` are used.

    Raises:
        RuntimeError: the first call passed no `graph`.
    """
    shared = singleton.acquire(graph, catalogue, release)
    if graph is not None and graph is not shared._graph:
        logger.info(
            "skills index already built; the existing index's graph is in use, this "
            "acquirer's graph is discarded"
        )
    if wait_for_first_build:
        await _wait_for_first_build(shared)
    return shared


async def _wait_for_first_build(shared: SharedSkillsIndex) -> None:
    try:
        async with asyncio.timeout_at(shared.first_build_deadline):
            await shared.wait_for_first_build_attempt()
    except TimeoutError:
        logger.warning(
            "skills index first build did not finish within %.0f s; serving starts and the "
            "doors answer 503 until it does",
            SKILLS_INDEX_FIRST_BUILD_WAIT_SECONDS,
        )
        return
    if shared.index is None:
        logger.warning(
            "skills index first build failed; serving starts and the doors answer 503 "
            "until a retry succeeds"
        )


async def release_shared_index(shared: SharedSkillsIndex) -> None:
    """Raises `RuntimeError` for a stale instance or an excess release."""
    # `begin_release` clears the instance under lock; await teardown after unlocking.
    closing = singleton.begin_release(shared)
    if closing is not None:
        await closing._close()
