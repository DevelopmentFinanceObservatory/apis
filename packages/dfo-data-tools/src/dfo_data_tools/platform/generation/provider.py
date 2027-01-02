"""Live generation provider over an injected source.

`stamp()` does no I/O. Polling is request-triggered because `cpu_idle=true` starves idle loops. With
a release, the token is its `dc_serving_revision` and never goes stale; a new revision clears caches
before the release serves, ahead of what its preparation seeds.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import httpx

from dfo_data_tools.platform.generation.protocol import (
    CatalogueBuilds,
    GenerationProvider,
    ReleaseRevisions,
)
from dfo_data_tools.platform.generation.registry import CacheRegistry, RegistrationHandle
from dfo_data_tools.platform.generation.source import GenerationReadResult, GenerationSource
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.runtime.heap import mark_refreeze_due

logger = logging.getLogger(__name__)

STALE_AFTER_SECONDS = 300.0

POLL_INTERVAL_SECONDS = 60.0

_STATS_LOG_INTERVAL_SECONDS = 900.0

# Warn on the first failure, then about once in this many.
_FAILURE_LOG_EVERY_N = 10


@dataclass(frozen=True, slots=True)
class _Snapshot:
    token: str | None
    read_at: float | None


class GraphGeneration:
    def __init__(
        self,
        *,
        source: GenerationSource | None,
        catalogue: CatalogueBuilds | None = None,
        release: ReleaseRevisions | None = None,
        expected_graph_base: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        stale_after: float = STALE_AFTER_SECONDS,
        poll_interval: float = POLL_INTERVAL_SECONDS,
    ) -> None:
        """Without a source, tokens stay unknown; the catalogue build id still joins every stamp."""
        self._source = source
        self._catalogue = catalogue
        self._expected_graph_base = expected_graph_base
        self._clock = clock
        self._stale_after = stale_after
        self._poll_interval = poll_interval
        self._registry = CacheRegistry()
        # Release before network reads and callbacks.
        self._refresh_lock = threading.Lock()
        self._in_flight: concurrent.futures.Future[bool] | None = None
        self._last_attempt_at: float | None = None
        # Replaced in one assignment, so lock-free readers see a whole snapshot.
        self._snapshot: _Snapshot = _Snapshot(token=None, read_at=None)
        # Tells a change from a same-token recovery.
        self._last_known_token: str | None = None
        self._consecutive_failures = 0
        self._last_stats_log_at: float | None = None
        # For staleness logs. A race can duplicate one warning.
        self._displayed_known = False
        if catalogue is not None:
            catalogue.on_swap(self._on_catalogue_swap)
        self._release = release
        self._unfollow_release: tuple[Callable[[], None], ...] = ()
        self._served_revision: str | None = None
        self._swapped_revision: str | None = None
        if release is not None:
            self._served_revision = self._swapped_revision = release.request_revision()
            self._unfollow_release = (
                release.before_serve(self._on_release_serve),
                release.on_swap(self._on_release_swapped),
            )

    @property
    def follows_release(self) -> bool:
        return self._release is not None

    def close(self) -> None:
        unfollow, self._unfollow_release = self._unfollow_release, ()
        for stop in unfollow:
            stop()

    def stamp(self) -> GenerationStamp:
        catalogue = None if self._catalogue is None else self._catalogue.request_build_id()
        if self._release is not None:
            return GenerationStamp(token=self._release.request_revision(), catalogue=catalogue)
        snapshot = self._snapshot
        now = self._clock()
        known = snapshot.read_at is not None and (now - snapshot.read_at) < self._stale_after
        if known:
            self._displayed_known = True
        elif self._displayed_known:
            self._displayed_known = False
            logger.warning(
                "graph generation: known -> unknown (last token %r, stale after %.0fs "
                "with no successful read)",
                snapshot.token,
                self._stale_after,
            )
        self._maybe_start_refresh(now=now, force=False)
        return GenerationStamp(token=snapshot.token if known else None, catalogue=catalogue)

    def mixer_token(self) -> str | None:
        """`None` when unknown or stale. Starts no read."""
        snapshot = self._snapshot
        if snapshot.read_at is None or (self._clock() - snapshot.read_at) >= self._stale_after:
            return None
        return snapshot.token

    async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
        if self._release is not None:
            return
        now = self._clock()
        snapshot = self._snapshot
        is_stale = snapshot.read_at is None or (now - snapshot.read_at) >= self._stale_after
        if not is_stale:
            return
        poll_due = (
            self._last_attempt_at is None or (now - self._last_attempt_at) >= self._poll_interval
        )
        future = self._maybe_start_refresh(now=now, force=poll_due)
        if future is None:
            return
        # A timeout does not cancel the refresh.
        with contextlib.suppress(TimeoutError):
            await asyncio.to_thread(future.result, timeout_s)

    def refresh_for_swap(self, *, timeout_s: float = 1.0) -> bool:
        """A token retained after a failed poll cannot authorise seeding new documents."""
        future = self._maybe_start_refresh(now=self._clock(), force=True)
        if future is None:
            return False
        try:
            return future.result(timeout_s)
        except TimeoutError:
            return False

    def register(
        self,
        name: str,
        *,
        stats: Callable[[], Mapping[str, int]],
        clear: Callable[[], None],
        clear_on_catalogue_swap: bool = True,
        after_release_serve: bool = False,
    ) -> RegistrationHandle:
        """Only bounded caches keyed by catalogue build may survive its swap. `after_release_serve`
        defers a release-driven clear until the release serves, for a clear that reloads from it.
        """
        handle = self._registry.register(
            name,
            stats=stats,
            clear=clear,
            clear_on_catalogue_swap=clear_on_catalogue_swap,
            after_release_serve=after_release_serve,
        )
        if self._release is not None:
            logger.info("graph generation: registered cache %r (token follows the release)", name)
            return handle
        snapshot = self._snapshot
        now = self._clock()
        known = snapshot.read_at is not None and (now - snapshot.read_at) < self._stale_after
        if known:
            logger.info("graph generation: registered cache %r (token=%r)", name, snapshot.token)
        else:
            logger.info("graph generation: registered cache %r (token unknown)", name)
        return handle

    def registered_names(self) -> tuple[str, ...]:
        return self._registry.registered_names()

    def refresh_now(self) -> None:
        if self._source is None:
            return
        with self._refresh_lock:
            self._last_attempt_at = self._clock()
        self._run_read()

    def _maybe_start_refresh(
        self, *, now: float, force: bool
    ) -> concurrent.futures.Future[bool] | None:
        if self._source is None:
            return None
        with self._refresh_lock:
            if self._in_flight is not None:
                return self._in_flight
            due = (
                force
                or self._last_attempt_at is None
                or (now - self._last_attempt_at) >= self._poll_interval
            )
            if not due:
                return None
            future: concurrent.futures.Future[bool] = concurrent.futures.Future()
            self._in_flight = future
            self._last_attempt_at = now
        threading.Thread(
            target=self._run_refresh_thread,
            args=(future,),
            daemon=True,
            name="graph-generation-refresh",
        ).start()
        return future

    def _on_catalogue_swap(self) -> None:
        logger.info("graph generation: origin catalogue build changed; clearing caches")
        self._registry.clear_all(catalogue_swap=True)

    def _on_release_serve(self, revision: str) -> None:
        """Only the release recheck thread writes `_served_revision`."""
        previous = self._served_revision
        if revision == previous:
            return
        self._served_revision = revision
        logger.info(
            "graph generation: release revision change (%r -> %r); clearing registered caches",
            previous,
            revision,
        )
        self._registry.clear_all(after_release_serve=False)
        mark_refreeze_due()

    def _on_release_swapped(self, revision: str) -> None:
        """Only the release recheck thread writes `_swapped_revision`."""
        if revision == self._swapped_revision:
            return
        self._swapped_revision = revision
        self._registry.clear_all(after_release_serve=True)

    def _run_refresh_thread(self, future: concurrent.futures.Future[bool]) -> None:
        success = False
        try:
            success = self._run_read()
        finally:
            with self._refresh_lock:
                self._in_flight = None
            future.set_result(success)

    def _run_read(self) -> bool:
        assert self._source is not None
        try:
            result = self._source.read()
        except Exception as exc:
            # Contain source, auth and network errors on startup and refresh threads.
            self._on_read_failure(exc)
            return False
        self._on_read_success(result)
        return True

    def _on_read_success(self, result: GenerationReadResult) -> None:
        now = self._clock()
        previous_known_token = self._last_known_token
        changed = previous_known_token is not None and previous_known_token != result.token
        recovered_from_unknown = not self._displayed_known
        self._snapshot = _Snapshot(token=result.token, read_at=now)
        self._last_known_token = result.token
        self._consecutive_failures = 0
        if changed and self._release is None:
            logger.info(
                "graph generation: token change (%r -> %r); clearing every registered cache",
                previous_known_token,
                result.token,
            )
            self._registry.clear_all()
            # The cleared caches may hold frozen cycles, which only a refreeze collects.
            mark_refreeze_due()
        elif recovered_from_unknown:
            logger.info("graph generation: unknown -> known (token=%r)", result.token)
        self._log_urls_and_check_host(result)
        self._maybe_log_stats(now, force=(changed or recovered_from_unknown))

    def _on_read_failure(self, exc: Exception) -> None:
        self._consecutive_failures += 1
        if (
            self._consecutive_failures == 1
            or self._consecutive_failures % _FAILURE_LOG_EVERY_N == 0
        ):
            logger.warning(
                "graph generation: read failed (%d consecutive failure(s)): %s",
                self._consecutive_failures,
                exc,
            )

    def _log_urls_and_check_host(self, result: GenerationReadResult) -> None:
        if not result.urls:
            return
        logger.info("graph generation: service urls %s", result.urls)
        if self._expected_graph_base is None:
            return
        expected_host = httpx.URL(self._expected_graph_base).host
        hosts = {httpx.URL(url).host for url in result.urls}
        if expected_host not in hosts:
            logger.warning(
                "graph generation: expected graph base %r (host %r) is not among this "
                "service's own urls %s -- DFO_GRAPH_GENERATION_SERVICE may name the "
                "wrong service, which would give a known token that never moves",
                self._expected_graph_base,
                expected_host,
                result.urls,
            )

    def _maybe_log_stats(self, now: float, *, force: bool) -> None:
        if (
            not force
            and self._last_stats_log_at is not None
            and (now - self._last_stats_log_at) < _STATS_LOG_INTERVAL_SECONDS
        ):
            return
        self._last_stats_log_at = now
        logger.info("graph generation: registered cache stats %s", self._registry.stats_summary())


class _NoopRegistration:
    def close(self) -> None:
        return None


class _UnknownGeneration:
    def stamp(self) -> GenerationStamp:
        return GenerationStamp(token=None)

    def register(
        self,
        name: str,
        *,
        stats: Callable[[], Mapping[str, int]],
        clear: Callable[[], None],
    ) -> RegistrationHandle:
        return _NoopRegistration()

    async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
        return None


UNKNOWN_GENERATION: GenerationProvider = _UnknownGeneration()
