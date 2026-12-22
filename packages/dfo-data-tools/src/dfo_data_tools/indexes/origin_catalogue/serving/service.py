"""Process-wide origin catalogue loading and refresh, as `dfo_data_tools.indexes.series_coverage.shared`
does for the coverage index.

The service loads the published build at construction, so a surface that
builds it fails startup when no build can be loaded. It rechecks
`current.json` at most once per `ORIGIN_CATALOGUE_RECHECK_SECONDS` and
reloads only when `build_id` changes. The recheck runs on a daemon thread
started by a request, because background loops starve under
`cpu_idle=true`. The thread starves too once no request is open, so a caller
that can wait calls `refresh()`, which starts or joins the recheck and waits
for it inside the caller's request. `snapshot()` starts no recheck while a
`refresh()` runs or for `REFRESH_HOLD_INTERVALS` recheck intervals after it,
and none at all after `recheck_only_on_refresh()`. A failed reload, or a build over the memory budget, keeps
the last good snapshot serving. Each swap runs the `on_swap` callbacks.

The recheck thread collects the replaced build's cycles and refreezes the heap
(`dfo_data_tools.platform.runtime.heap.refreeze_heap`) after its swap and the `on_swap`
callbacks, and runs a refreeze that is due on each tick
(`dfo_data_tools.platform.runtime.heap.refreeze_if_due`). A swap through `snapshot_current`,
which a request awaits, marks the refreeze due for the next tick
(`dfo_data_tools.platform.runtime.heap.mark_refreeze_due`), since the collection keeps the GIL for
a few hundred milliseconds.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_data_tools.indexes.binding.catalogue import current_build_id
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import (
    load_catalogue,
)
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    DEFAULT_MAX_RESIDENT_BYTES,
    read_published_pointer,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.platform.runtime.heap import mark_refreeze_due, refreeze_heap, refreeze_if_due
from dfo_data_tools.platform.runtime.singleton import RefCountedSingleton

logger = logging.getLogger(__name__)

ARTIFACT_URI_ENV_VAR = "ORIGIN_CATALOGUE_URI"
DEFAULT_RECHECK_SECONDS = 300.0
# A process whose caller stops calling `refresh()` rechecks from `snapshot()` again after this
# many recheck intervals.
REFRESH_HOLD_INTERVALS = 3
# Logs the first reload failure and each tenth consecutive failure.
_FAILURE_LOG_EVERY_N = 10


class CatalogueSettings(BaseSettings):
    """The environment a surface loads its catalogue under, read by
    `get_catalogue_service()` and `dfo_data_tools.indexes.origin_catalogue.build.verify`. Construct one
    per use so a variable set after import is honoured."""

    model_config = SettingsConfigDict()

    artifact_uri: str | None = Field(default=None, alias=ARTIFACT_URI_ENV_VAR)
    recheck_seconds: float = Field(
        default=DEFAULT_RECHECK_SECONDS, alias="ORIGIN_CATALOGUE_RECHECK_SECONDS"
    )
    max_resident_bytes: int = Field(
        default=DEFAULT_MAX_RESIDENT_BYTES, alias="ORIGIN_CATALOGUE_MAX_RESIDENT_BYTES"
    )
    un_system_enabled: bool = Field(default=True, alias="ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED")
    warn_pair_stale: bool = Field(default=True, alias="ORIGIN_CATALOGUE_WARN_PAIR_STALE")
    """Whether a Search answer carries `artifact_pair_stale` when the catalogue and coverage
    builds it bound read different ingestions. `false` silences the warning; the log line
    stays."""
    warn_index_drift: bool = Field(default=True, alias="ORIGIN_CATALOGUE_WARN_INDEX_DRIFT")
    """Whether a Search answer carries `catalogue_index_drift` when the catalogue's arcs
    and the release's code index disagree on a StatVar it serves. `false` silences the
    warning; the log line stays."""


class CatalogueUriMissingError(RuntimeError):
    """Raised at surface construction when `ORIGIN_CATALOGUE_URI` is unset."""


type CatalogueLoader = Callable[[str], Catalogue]


@dataclass(frozen=True, slots=True)
class _Loaded:
    snapshot: Catalogue
    checked_at: float


class CatalogueService:
    """Has the loaded catalogue and reloads it on a recheck thread, which
    `snapshot()` starts and leaves running, or `refresh()` waits for.

    `recheck_seconds <= 0` disables refresh. `loader` defaults to
    `load_catalogue` under this service's memory budget and UN setting.
    """

    def __init__(
        self,
        *,
        artifact_uri: str,
        recheck_seconds: float = DEFAULT_RECHECK_SECONDS,
        max_resident_bytes: int = DEFAULT_MAX_RESIDENT_BYTES,
        un_system_enabled: bool = True,
        clock: Callable[[], float] = time.monotonic,
        loader: CatalogueLoader | None = None,
    ) -> None:
        self._artifact_uri = artifact_uri
        self._recheck_seconds = recheck_seconds
        self._clock = clock
        self._loader: CatalogueLoader = loader or (
            lambda uri: load_catalogue(
                uri, max_resident_bytes=max_resident_bytes, un_system_enabled=un_system_enabled
            )
        )
        self._refresh_lock = threading.Lock()
        # Serialises pointer reads and loads, avoiding duplicate full loads.
        self._load_lock = threading.Lock()
        self._in_flight: concurrent.futures.Future[None] | None = None
        # Set by `recheck_only_on_refresh()`.
        self._recheck_only_on_refresh = False
        # The `refresh()` calls running now, and the clock time `snapshot()` may start rechecks again.
        self._refreshing = 0
        self._refresh_hold_until = float("-inf")
        self._consecutive_failures = 0
        self._serve_callbacks: tuple[Callable[[Catalogue], None], ...] = ()
        self._swap_callbacks: list[Callable[[], None]] = []
        # Read lock-free, since the GIL makes this reference's assignment and read atomic.
        self._loaded = _Loaded(snapshot=self._loader(artifact_uri), checked_at=clock())

    def snapshot(self) -> Catalogue:
        """The loaded catalogue, without waiting for I/O. Starts a due
        recheck on a daemon thread, unless rechecks are left to `refresh()`.
        Bind the result for the whole request."""
        if self._recheck_due() and not self._held_for_refresh():
            self._join_or_start_recheck()
        return self._loaded.snapshot

    def recheck_only_on_refresh(self) -> None:
        """Stops `snapshot()` starting rechecks for the life of this service.
        For a process that calls `refresh()` before each piece of work, where a
        recheck started during the work would outlast its request."""
        self._recheck_only_on_refresh = True

    @contextmanager
    def hold_rechecks(self) -> Generator[None]:
        """Stops `snapshot()` starting rechecks for the block and `REFRESH_HOLD_INTERVALS` recheck
        intervals after it."""
        with self._refresh_lock:
            self._refreshing += 1
        try:
            yield
        finally:
            with self._refresh_lock:
                self._refresh_hold_until = (
                    self._clock() + REFRESH_HOLD_INTERVALS * self._recheck_seconds
                )
                self._refreshing -= 1

    def refresh(self, *, timeout: float) -> bool:
        """Waits up to `timeout` seconds for the recheck in flight, or for one
        it starts when one is due, so the reload runs while the caller's
        request is open. Returns at once when there is neither. `snapshot()`
        starts no recheck during the call or for `REFRESH_HOLD_INTERVALS`
        recheck intervals after it returns.

        Returns `False` when the recheck is still running after `timeout`, else
        `True`, which a failed reload gives too: it is logged and keeps the
        served snapshot. A recheck that outlasts `timeout` runs on, and the
        next call joins it."""
        with self.hold_rechecks():
            recheck = self._join_or_start_recheck()
            if recheck is None or concurrent.futures.wait([recheck], timeout=timeout).done:
                return True
        logger.warning(
            "origin catalogue: refresh stopped waiting after %.1f s, still serving build %r "
            "while the recheck runs on",
            timeout,
            self._loaded.snapshot.build_id,
        )
        return False

    def loaded_build_id(self) -> str:
        """The loaded catalogue's build id. Starts no recheck, so a cache
        generation can read it without driving reloads."""
        return self._loaded.snapshot.build_id

    def request_build_id(self) -> str:
        """The build id of the catalogue bound to the calling context, or the
        loaded one's where none is bound. Starts no recheck. Caches whose
        values depend on the catalogue key on it, so a request bound to one
        build never reads or writes another build's entries, a swap
        mid-request included."""
        return current_build_id(default=self.loaded_build_id)

    @contextmanager
    def hold_for_release_swap(self) -> Generator[None]:
        """Keep the local catalogue fixed until the release pointer flips.

        A release guard may already have locked the Datasets ledger. Never wait here
        for a catalogue load that might be blocked on remote I/O.
        """
        if not self._load_lock.acquire(blocking=False):
            raise RuntimeError("Catalogue reload in progress, retry release swap")
        try:
            yield
        finally:
            self._load_lock.release()

    def before_serve(self, callback: Callable[[Catalogue], None]) -> Callable[[], None]:
        """Run before a changed build becomes visible. A failure keeps the last good build."""
        with self._refresh_lock:
            self._serve_callbacks = (*self._serve_callbacks, callback)

        def unregister() -> None:
            with self._refresh_lock:
                self._serve_callbacks = tuple(c for c in self._serve_callbacks if c is not callback)

        return unregister

    def on_swap(self, callback: Callable[[], None]) -> None:
        """Runs `callback` on the reloading thread after each change of the
        loaded build. A failing callback is logged and the rest still run."""
        with self._refresh_lock:
            self._swap_callbacks.append(callback)

    def snapshot_current(self) -> Catalogue:
        """Reads `current.json` and returns a snapshot at least as recent as
        the build it names, waiting for any in-flight reload. Pointer and
        loader errors propagate and leave the served snapshot unchanged."""
        return self._load_if_moved(on_request_path=True)

    def close(self) -> None:
        """Waits for an in-flight background reload to finish."""
        with self._refresh_lock:
            future = self._in_flight
        if future is not None:
            future.result()

    def _held_for_refresh(self) -> bool:
        """Whether rechecks are left to `refresh()`, so `snapshot()` starts none."""
        return (
            self._recheck_only_on_refresh
            or self._refreshing > 0
            or self._clock() < self._refresh_hold_until
        )

    def _recheck_due(self) -> bool:
        if self._recheck_seconds <= 0:
            return False
        return self._clock() - self._loaded.checked_at >= self._recheck_seconds

    def _join_or_start_recheck(self) -> concurrent.futures.Future[None] | None:
        """The recheck in flight, or one started here when one is due, else
        `None`. When its thread cannot start, logs that and gives a finished
        future."""
        with self._refresh_lock:
            if self._in_flight is not None:
                return self._in_flight
            # Read under the lock, so a recheck that ended since the first check is not run again.
            if not self._recheck_due():
                return None
            future: concurrent.futures.Future[None] = concurrent.futures.Future()
            self._in_flight = future
        try:
            threading.Thread(
                target=self._run_refresh,
                args=(future,),
                daemon=True,
                name="origin-catalogue-recheck",
            ).start()
        except (RuntimeError, MemoryError) as exc:
            with self._refresh_lock:
                self._in_flight = None
            future.set_result(None)
            logger.warning(
                "origin catalogue: could not start the recheck thread, still serving build %r: %s",
                self._loaded.snapshot.build_id,
                exc,
            )
        return future

    def _run_refresh(self, future: concurrent.futures.Future[None]) -> None:
        try:
            try:
                self._load_if_moved(on_request_path=False)
            except Exception as exc:
                self._record_reload_failure(exc)
            else:
                self._consecutive_failures = 0
            refreeze_if_due()
        finally:
            with self._refresh_lock:
                self._in_flight = None
            future.set_result(None)

    def _load_if_moved(self, *, on_request_path: bool) -> Catalogue:
        """Loads the published build when it moved. On a change of build, runs the swap
        callbacks, then collects the replaced build's cycles here (`refreeze_heap`), or marks
        the refreeze due for the next tick when `on_request_path`."""
        with self._load_lock:
            old = self._loaded.snapshot
            published = read_published_pointer(self._artifact_uri)
            if published is not None and published.build_id == old.build_id:
                self._loaded = _Loaded(snapshot=old, checked_at=self._clock())
                return old
            loaded = self._loader(self._artifact_uri)
            if loaded.build_id != old.build_id:
                with self._refresh_lock:
                    callbacks = self._serve_callbacks
                for callback in callbacks:
                    callback(loaded)
            self._loaded = _Loaded(snapshot=loaded, checked_at=self._clock())
        old_build_id, old_built_at = old.build_id, old.built_at
        # The replaced build's cycles are collectable once this frame drops it.
        del old
        logger.info(
            "origin catalogue: published build changed (%r built %s -> %r built %s)",
            old_build_id,
            old_built_at.isoformat(),
            loaded.build_id,
            loaded.built_at.isoformat(),
        )
        if loaded.build_id != old_build_id:
            self._run_swap_callbacks()
            # After the callbacks, so the caches they drop are collected rather than frozen.
            if on_request_path:
                mark_refreeze_due()
            else:
                refreeze_heap()
        return loaded

    def _run_swap_callbacks(self) -> None:
        with self._refresh_lock:
            callbacks = list(self._swap_callbacks)
        for callback in callbacks:
            try:
                callback()
            except Exception:
                logger.exception("origin catalogue: a swap callback failed")

    def _record_reload_failure(self, exc: Exception) -> None:
        """Logs the first and every tenth consecutive failure and resets the
        check time, so a failing build is retried once per interval."""
        self._consecutive_failures += 1
        if (
            self._consecutive_failures == 1
            or self._consecutive_failures % _FAILURE_LOG_EVERY_N == 0
        ):
            logger.warning(
                "origin catalogue: recheck of %r failed (%d consecutive failure(s)), still "
                "serving build %r: %s",
                self._artifact_uri,
                self._consecutive_failures,
                self._loaded.snapshot.build_id,
                exc,
            )
        with self._load_lock:
            self._loaded = _Loaded(snapshot=self._loaded.snapshot, checked_at=self._clock())


def _build() -> CatalogueService:
    env = CatalogueSettings()
    if env.artifact_uri is None:
        raise CatalogueUriMissingError(
            f"{ARTIFACT_URI_ENV_VAR} is not set; a surface that admits upstream data requires "
            "it at startup"
        )
    return CatalogueService(
        artifact_uri=env.artifact_uri,
        recheck_seconds=env.recheck_seconds,
        max_resident_bytes=env.max_resident_bytes,
        un_system_enabled=env.un_system_enabled,
    )


singleton: RefCountedSingleton[CatalogueService] = RefCountedSingleton(
    build=_build, label="origin catalogue service"
)


def get_catalogue_service() -> CatalogueService:
    """The process-wide service, loading the catalogue on first call.

    Reads `ORIGIN_CATALOGUE_URI` (required), `ORIGIN_CATALOGUE_RECHECK_SECONDS`
    (default 300), `ORIGIN_CATALOGUE_MAX_RESIDENT_BYTES` (default 384 MiB)
    and `ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED` (default true). Raises
    `CatalogueUriMissingError` when the URI is unset. `load_catalogue`'s
    errors propagate for an unloadable build.
    """
    return singleton.acquire()


def release_catalogue_service(service: CatalogueService) -> None:
    """Gives back one have `get_catalogue_service()` took. Raises `RuntimeError` for a service
    it never returned or one released more often than acquired."""
    singleton.release(service)


def reset_catalogue_service() -> None:
    """Test-only: clears the singleton so the next access rebuilds it."""
    singleton.force_reset()


__all__ = [
    "DEFAULT_RECHECK_SECONDS",
    "CatalogueService",
    "CatalogueSettings",
    "CatalogueUriMissingError",
    "get_catalogue_service",
    "release_catalogue_service",
    "reset_catalogue_service",
]
