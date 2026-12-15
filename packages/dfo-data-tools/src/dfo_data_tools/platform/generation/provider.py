"""Live generation provider backed by an injected source.

`stamp()` reads an immutable snapshot without I/O and starts at most one refresh thread per
60-second poll interval. With a catalogue, each stamp also includes the build id of the catalogue
the calling request is bound to, and a change of the loaded build clears registered caches by default.
A token change clears them too and marks a heap refreeze due (`dfo_data_tools.platform.runtime.heap`), so their
frozen cycles are collected.
Polling is request-triggered because `cpu_idle=true` starves idle loops. Requests can await `refresh_if_stale`. The default wait is 1 second.
A token becomes unknown after 300 seconds without a successful read. `UNKNOWN_GENERATION` is the
no-op default for unconfigured caches.

With a release (`DFO_GRAPH_GENERATION_FOLLOWS_RELEASE`), the stamp's token is the bound release's
`dc_serving_revision`, so it never goes stale, and `stamp()` and `refresh_if_stale` start no read.
A new release whose revision differs from the served one clears registered caches before it
serves, ahead of what the release's preparation seeds. A cache registered with
`after_release_serve`, one whose clear starts a reload that binds the served release, is
cleared once the new release serves instead, so the reload reads it. Reads still run at startup, for
`refresh_for_swap`, and from `verify_mixer_serves_release`. `mixer_token` reports them for the
mixer check of a release swap, and `verify_mixer_serves_release` compares them with the bound
release for values a live mixer read produced: it judges a read at most one poll interval old,
and otherwise awaits a poll, since Cloud Run throttles CPU between requests and no background
poll keeps the read fresh. A read token change then clears nothing."""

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

# Maximum age of a successfully read token before `stamp()` returns unknown.
STALE_AFTER_SECONDS = 300.0

POLL_INTERVAL_SECONDS = 60.0

# Maximum age of a successful read that `verify_mixer_serves_release` judges without awaiting a
# poll: one poll interval, so a mixer that splits or moves is caught within it.
MIXER_FRESH_SECONDS = POLL_INTERVAL_SECONDS

_STATS_LOG_INTERVAL_SECONDS = 900.0

# Backs off repeat read-failure WARNINGs to the first failure, then roughly
# once every this-many consecutive failures.
_FAILURE_LOG_EVERY_N = 10


@dataclass(frozen=True, slots=True)
class _Snapshot:
    """Lock-free snapshot of the last successful token and its read time.

    Both values start unknown."""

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
        mixer_fresh_for: float = MIXER_FRESH_SECONDS,
    ) -> None:
        """Without a source, tokens stay unknown and refreshes stop. The catalogue's build id
        still joins every stamp. Cache registration continues for stats. A release makes the
        stamp's token follow it. `close` ends that subscription."""
        self._source = source
        self._catalogue = catalogue
        self._expected_graph_base = expected_graph_base
        self._clock = clock
        self._stale_after = stale_after
        self._poll_interval = poll_interval
        self._mixer_fresh_for = mixer_fresh_for
        self._registry = CacheRegistry()
        # Protect refresh bookkeeping. Release before network reads and callbacks.
        self._refresh_lock = threading.Lock()
        self._in_flight: concurrent.futures.Future[bool] | None = None
        self._last_attempt_at: float | None = None
        # The poll a mixer check last waited out; later checks answer while it runs.
        self._outwaited_poll: concurrent.futures.Future[bool] | None = None
        # `stamp()` reads or replaces this snapshot in one assignment under the GIL.
        self._snapshot: _Snapshot = _Snapshot(token=None, read_at=None)
        # Preserve the last successful token to distinguish change from same-token recovery.
        self._last_known_token: str | None = None
        self._consecutive_failures = 0
        self._last_stats_log_at: float | None = None
        # Tracks staleness transitions for logs. A race can duplicate one warning.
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
        """Stop following the release. Repeated calls have no effect."""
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
        """The last token read from the source, or `None` when unknown or stale. Starts no
        read."""
        snapshot = self._snapshot
        if snapshot.read_at is None or (self._clock() - snapshot.read_at) >= self._stale_after:
            return None
        return snapshot.token

    async def verify_mixer_serves_release(self, *, timeout_s: float) -> bool:
        """Whether the live mixer serves the bound release's revision alone, for a value a live
        mixer read produced under a stamp that follows the release. With a release, a read
        less than `mixer_fresh_for` (one poll interval) old must equal the bound release's
        `dc_serving_revision`, so a split (`rev-a+rev-b`) or different read answers False. When
        the last read is older, or there is none, this joins the poll in flight, or starts one
        when the poll interval has passed since the last attempt, as `refresh_if_stale` does,
        and waits up to `timeout_s` for it off the event loop, then judges the read it produced;
        a failed or timed-out poll answers False. Inside the poll interval after a failed
        attempt, or while the poll a check already waited out is still running, this answers
        False at once, starting and waiting on nothing, so a failing or hanging Admin API costs
        one read and one wait per interval. A fresh read also starts the next poll once the
        poll interval has passed, without waiting for it. Without a release, the stamp's token
        is the read itself, and this answers True."""
        release = self._release
        if release is None:
            return True
        snapshot = self._snapshot
        now = self._clock()
        if self._fresh_for_mixer(snapshot, now):
            self._maybe_start_refresh(now=now, force=False)
        else:
            future = self._maybe_start_refresh(now=now, force=False)
            if future is None or future is self._outwaited_poll:
                return False
            # Bound this caller's wait without cancelling the poll, which keeps running.
            try:
                if not await asyncio.to_thread(future.result, timeout_s):
                    return False
            except TimeoutError:
                self._outwaited_poll = future
                return False
            snapshot = self._snapshot
            if not self._fresh_for_mixer(snapshot, self._clock()):
                return False
        token = snapshot.token
        return token is not None and "+" not in token and token == release.request_revision()

    def _fresh_for_mixer(self, snapshot: _Snapshot, now: float) -> bool:
        return snapshot.read_at is not None and (now - snapshot.read_at) < self._mixer_fresh_for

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
        # Join an in-flight read. Start a new read when the next poll is due.
        future = self._maybe_start_refresh(now=now, force=poll_due)
        if future is None:
            return
        # Bound this caller's wait without cancelling the refresh future, which keeps running.
        with contextlib.suppress(TimeoutError):
            await asyncio.to_thread(future.result, timeout_s)

    def refresh_for_swap(self, *, timeout_s: float = 1.0) -> bool:
        """Force or join a poll on a swap thread. A retained token after a
        failed or timed-out poll cannot authorise seeding new documents."""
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
        """Only bounded caches keyed and prepared by catalogue build may survive its swap.
        `after_release_serve` defers a release-driven clear until the new release serves, for a
        clear that starts a reload binding the served release; a token change clears it at
        once."""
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
        # Report current state without starting a refresh or staleness warning.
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
        """Read and publish synchronously for the initial startup token.

        Return immediately when no source is configured."""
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
        """Entries under the old build are unreachable from requests bound to the new one, so
        this clears them instead of waiting for their lifetime to end."""
        logger.info("graph generation: origin catalogue build changed; clearing caches")
        self._registry.clear_all(catalogue_swap=True)

    def _on_release_serve(self, revision: str) -> None:
        """Runs in the release recheck thread, the only writer of `_served_revision`."""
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
        """Runs in the release recheck thread once the new release serves, the only writer of
        `_swapped_revision`."""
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
            # Contain source, authentication, and network errors on startup and refresh threads.
            self._on_read_failure(exc)
            return False
        self._on_read_success(result)
        return True

    def _on_read_success(self, result: GenerationReadResult) -> None:
        now = self._clock()
        previous_known_token = self._last_known_token
        changed = previous_known_token is not None and previous_known_token != result.token
        # Track display-state recovery separately from changes to the token itself.
        recovered_from_unknown = not self._displayed_known
        # Atomic publication gives lock-free readers a complete old or new snapshot.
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
            # The cleared caches may contain frozen cycles, which the next refreeze collects.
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
    """Always-unknown provider with no-op registration and refresh.

    Its cache TTL is 3,600 seconds by default."""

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
