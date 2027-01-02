"""Process-wide origin catalogue loading and refresh.

Rechecks run on a thread started by a request, since background loops starve under `cpu_idle=true`;
a caller that can wait calls `refresh()` so the reload runs inside its request. A failed or
oversized build keeps the last good snapshot serving.

A swap inside a request (`snapshot_current`) only marks the heap refreeze due, since collecting
keeps the GIL for a few hundred milliseconds.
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
# A caller that stops calling `refresh()` gets `snapshot()` rechecks back after this many intervals.
REFRESH_HOLD_INTERVALS = 3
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
    """`false` silences the warning; the log line stays."""
    warn_index_drift: bool = Field(default=True, alias="ORIGIN_CATALOGUE_WARN_INDEX_DRIFT")
    """`false` silences the warning; the log line stays."""


class CatalogueUriMissingError(RuntimeError):
    """`ORIGIN_CATALOGUE_URI` is unset."""


type CatalogueLoader = Callable[[str], Catalogue]


@dataclass(frozen=True, slots=True)
class _Loaded:
    snapshot: Catalogue
    checked_at: float


class CatalogueService:
    """Keeps the loaded catalogue and reloads it. `recheck_seconds <= 0` disables refresh."""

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
        self._load_lock = threading.Lock()
        self._in_flight: concurrent.futures.Future[None] | None = None
        self._recheck_only_on_refresh = False
        self._refreshing = 0
        self._refresh_hold_until = float("-inf")
        self._consecutive_failures = 0
        self._serve_callbacks: tuple[Callable[[Catalogue], None], ...] = ()
        self._swap_callbacks: list[Callable[[], None]] = []
        # Read lock-free: the GIL makes assigning and reading this reference atomic.
        self._loaded = _Loaded(snapshot=self._loader(artifact_uri), checked_at=clock())

    def snapshot(self) -> Catalogue:
        """Never waits for I/O. Bind the result for the whole request."""
        if self._recheck_due() and not self._held_for_refresh():
            self._join_or_start_recheck()
        return self._loaded.snapshot

    def recheck_only_on_refresh(self) -> None:
        """For a process that calls `refresh()` before each piece of work, where a recheck started
        during the work would outlast its request.
        """
        self._recheck_only_on_refresh = True

    @contextmanager
    def hold_rechecks(self) -> Generator[None]:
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
        """Wait up to `timeout` seconds for a recheck that is due or in flight.

        `False` means it is still running. A failed reload returns `True`, as it keeps the served
        snapshot.
        """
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
        """Starts no recheck, so a cache generation can read it without driving reloads."""
        return self._loaded.snapshot.build_id

    def request_build_id(self) -> str:
        """The bound catalogue's build id, else the loaded one's. Caches key on it so a mid-request
        swap never mixes builds.
        """
        return current_build_id(default=self.loaded_build_id)

    @contextmanager
    def hold_for_release_swap(self) -> Generator[None]:
        """Keep the local catalogue fixed until the release pointer flips.

        A release guard may already have locked the Datasets ledger, so never wait here for a
        catalogue load that might be blocked on remote I/O.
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
        """Runs `callback` on the reloading thread after each swap. Failures are logged."""
        with self._refresh_lock:
            self._swap_callbacks.append(callback)

    def snapshot_current(self) -> Catalogue:
        """A snapshot at least as recent as `current.json`. Errors propagate and leave the served
        one unchanged.
        """
        return self._load_if_moved(on_request_path=True)

    def close(self) -> None:
        with self._refresh_lock:
            future = self._in_flight
        if future is not None:
            future.result()

    def _held_for_refresh(self) -> bool:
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
        with self._refresh_lock:
            if self._in_flight is not None:
                return self._in_flight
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
    """The process-wide service.

    Raises:
        CatalogueUriMissingError: `ORIGIN_CATALOGUE_URI` is unset.
    """
    return singleton.acquire()


def release_catalogue_service(service: CatalogueService) -> None:
    """Raises `RuntimeError` for a service released more often than acquired."""
    singleton.release(service)


def reset_catalogue_service() -> None:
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
