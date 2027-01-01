"""The process's graph release: loaded at start, rechecked on request, swapped under the surface's
guards.

The recheck is request-triggered and `refresh()` waits inside the caller's request, because with
`cpu_idle=true` a background thread starves once no request is open.

Parts download outside the guards. Views live on the heap, so they build inside them, never beside a
frame. A failed recheck keeps the served release. Parts are unlinked once no live release uses them.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import ctypes
import dataclasses
import fcntl
import functools
import hashlib
import json
import logging
import os
import resource
import shutil
import sys
import tempfile
import threading
import time
import weakref
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Protocol

import pyarrow as pa

from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, release_uri
from dfo_data_tools.indexes.code_index.model.composites import population_check
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.indexes.entity_resolution.pack.entities import ReleaseEntities
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.platform.runtime.heap import refreeze_heap, refreeze_if_due
from dfo_data_tools.platform.runtime.singleton import RefCountedSingleton
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.telemetry.request_metrics import INSTANCE_ID
from dfo_data_tools.release.format import (
    LoadedRelease,
    Manifest,
    Pointer,
    ReleaseFormatError,
    open_release,
    read_activated_pointer,
)
from dfo_data_tools.release.serving.origin import ReleaseOrigin, origin_view_build
from dfo_data_tools.release.serving.views import (
    ViewBuild,
    ViewRefused,
    code_indexes_view_build,
    coverage_view_build,
    entities_view_build,
    imported_data_digest,
    mint_view_inputs,
    release_exported_at,
    release_source_revisions,
    source_revision,
)

logger = logging.getLogger(__name__)

DEFAULT_RECHECK_SECONDS = 60.0

# `snapshot()` starts no recheck for this many intervals after a `refresh()`, then resumes in case
# the caller has stopped refreshing.
REFRESH_HOLD_INTERVALS = 3

# A ledger drain longer than this already turns waiting mints into `MintBackpressure`.
DRAIN_WARNING_SECONDS = 30.0

# Failures the same release raises on every load.
_DETERMINISTIC = (ReleaseFormatError, ViewRefused)


def _resolve_malloc_trim() -> Callable[[int], int] | None:
    if sys.platform != "linux":
        return None
    try:
        return ctypes.CDLL(None).malloc_trim
    except (OSError, AttributeError):
        return None


_malloc_trim = _resolve_malloc_trim()


def return_freed_memory() -> None:
    # Freed view memory otherwise stays in glibc arenas and the Arrow pool and counts against the
    # cgroup.
    pa.default_memory_pool().release_unused()
    if _malloc_trim is not None:
        _malloc_trim(0)


def _rss_bytes() -> int | None:
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
    except OSError:
        return None
    return resident_pages * os.sysconf("SC_PAGE_SIZE")


def _peak_rss_bytes() -> int:
    """`ru_maxrss` is bytes on macOS and KiB on Linux."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


_build_ms: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar(
    "graph_release_build_ms", default=None
)


@contextmanager
def _timed(name: str, into: dict[str, float] | None = None) -> Generator[None]:
    target = into if into is not None else _build_ms.get()
    started = time.perf_counter()
    try:
        yield
    finally:
        if target is not None:
            elapsed_ms = (time.perf_counter() - started) * 1000
            target[name] = round(target.get(name, 0.0) + elapsed_ms, 1)


def callback_names(callbacks: Sequence[Callable[[Release], None]]) -> list[str]:
    seen: dict[str, int] = {}
    names: list[str] = []
    for callback in callbacks:
        owner = callback if hasattr(callback, "__qualname__") else type(callback)
        key = f"{getattr(owner, '__module__', '?')}.{owner.__qualname__}"
        seen[key] = seen.get(key, 0) + 1
        names.append(key if seen[key] == 1 else f"{key}#{seen[key]}")
    return names


@contextmanager
def _warn_while_draining(*, served: str, pointer: str) -> Generator[None]:
    interval = DRAIN_WARNING_SECONDS
    started = time.monotonic()
    done = threading.Event()

    def watch() -> None:
        while not done.wait(interval):
            log_event(
                logger,
                logging.WARNING,
                "graph_release_drain_slow",
                served_release_id=served,
                pointer_release_id=pointer,
                drain_seconds=round(time.monotonic() - started, 3),
            )

    threading.Thread(target=watch, daemon=True, name="graph-release-drain-watch").start()
    try:
        yield
    finally:
        done.set()


class ReleaseUriMissingError(RuntimeError):
    """`GRAPH_RELEASE_URI` is unset or blank."""


class ReleaseLoader(Protocol):
    """Opens the release `release_id` names, or the pointer's when `None`."""

    def __call__(
        self, root_uri: str, *, local_dir: Path, release_id: str | None = None
    ) -> LoadedRelease: ...


@dataclass(frozen=True, eq=False)
class ReleaseViews:
    code_index: CodeIndex
    measure_index: MeasureIndex
    coverage: CoverageIndex
    entities: ReleaseEntities


class ViewReuse:
    """Reuses the served release's view where the two keys match, and builds it otherwise.

    A key digests every argument the build takes. A reused view uses no buffer mapped from a part
    file, so it does not keep the old release alive. Its memos survive with it.
    """

    def __init__(self, served: Release | None = None) -> None:
        self._served: Release | None = served
        self.inputs: dict[str, str] = {}
        self.reused: list[str] = []
        self.unkeyed: list[str] = []

    def view[T](
        self,
        name: str,
        loaded: LoadedRelease,
        view_build: Callable[[LoadedRelease], ViewBuild[T]],
        served_view: Callable[[Release], T],
    ) -> T:
        with _timed(name):
            build = view_build(loaded)
            if build.key is None:
                self.unkeyed.append(name)
            else:
                self.inputs[name] = build.key
                served = self._served
                if served is not None and served.inputs.get(name) == build.key:
                    self.reused.append(name)
                    return served_view(served)
            return build()

    def finish(self) -> None:
        """Drops the served release, so the opened one does not keep it alive."""
        self._served = None


def build_release_views(loaded: LoadedRelease, *, reuse: ViewReuse | None = None) -> ReleaseViews:
    """Raises `ViewRefused` when a view does not build.

    A destination population the coverage view cannot serve is logged and the release still serves,
    with the composites that read it refusing.
    """
    reuse = reuse if reuse is not None else ViewReuse()
    code_index, measure_index = reuse.view(
        "code_and_measure_index",
        loaded,
        code_indexes_view_build,
        lambda served: (served.views.code_index, served.views.measure_index),
    )
    coverage = reuse.view(
        "coverage",
        loaded,
        functools.partial(coverage_view_build, code_index=code_index),
        lambda served: served.views.coverage,
    )
    entities = reuse.view(
        "entities", loaded, entities_view_build, lambda served: served.views.entities
    )
    with _timed("population_check"):
        unavailable = population_check(code_index, coverage).unclassified
    for unclassified in unavailable.values():
        log_event(
            logger,
            logging.ERROR,
            "destination_population_unavailable",
            release_id=loaded.manifest.release_id,
            dataset=unclassified.dataset,
            found_in=unclassified.found_in,
            destinations=list(unclassified.destinations),
            unlisted=list(unclassified.unlisted),
        )
    return ReleaseViews(
        code_index=code_index, measure_index=measure_index, coverage=coverage, entities=entities
    )


@dataclass(frozen=True, eq=False)
class Release:
    """One mapped release with its views. Requests hold it for their lifetime through
    `dfo_data_tools.indexes.binding.release`.
    """

    loaded: LoadedRelease
    views: ReleaseViews
    origin: ReleaseOrigin
    service: ReleaseService | None = field(default=None, repr=False)
    inputs: Mapping[str, str] = field(default_factory=dict, repr=False)
    unkeyed: tuple[str, ...] = field(default=(), repr=False)
    activation: int | None = None
    """The pointer's storage epoch when bound. It orders releases by when the pointer named them, a
    hold to an older one included.
    """

    @property
    def served(self) -> bool:
        return self.service is None or self.service.serves(self)

    @property
    def manifest(self) -> Manifest:
        return self.loaded.manifest

    @property
    def release_id(self) -> str:
        return self.loaded.manifest.release_id

    @property
    def exported_at(self) -> str:
        return release_exported_at(self.loaded.manifest)

    @cached_property
    def content_key(self) -> str:
        """A digest of every view's key, or the release id where a view has none.

        A cache keyed on it must not contain manifest values outside the views, such as the read
        time, ingestion ids, DC serving revision or release id.
        """
        if self.unkeyed or not self.inputs:
            return self.release_id
        return hashlib.sha256(json.dumps(dict(self.inputs), sort_keys=True).encode()).hexdigest()

    @cached_property
    def imported_data(self) -> str:
        """What a mint reads from this release that only an import or a serving-view change moves."""
        return imported_data_digest(self.loaded)

    @cached_property
    def source_revisions(self) -> Mapping[str, str] | None:
        return release_source_revisions(self.loaded)

    @cached_property
    def _view_inputs(self) -> Mapping[str, object]:
        return mint_view_inputs(self.loaded)

    def source_revision(self, source: str) -> str:
        """The revision this release gives `source`, a provenance or declared dataset id.

        An import moves it only when it touches the source. A release without `source_revisions`, or
        a source with a member the part does not record, gets `imported_data` too, since the digest
        would otherwise never move on an import.
        """
        revisions = self.source_revisions
        if revisions is None:
            return self.imported_data
        index = self.views.code_index
        members = index.provenances_of(index.dataset_of(source))
        if not revisions.keys() >= set(members):
            return self.imported_data
        return source_revision(view_inputs=self._view_inputs, members=members, revisions=revisions)


_COMPUTED = frozenset({"content_key", "imported_data", "source_revisions", "_view_inputs"})
"""Values computed from parts and views, which a reactivated release takes over."""


def _read_pointer(uri: str) -> tuple[Pointer, int]:
    """Raises `FileNotFoundError` when no pointer is published."""
    read = read_activated_pointer(uri)
    if read is None:
        raise FileNotFoundError(f"no release pointer under {uri!r}")
    return read


class LocalFiles:
    def __init__(self, local_dir: Path) -> None:
        self._local_dir = local_dir
        # Reentrant: a cyclic collection inside a locked section can finalise a release.
        self._lock = threading.RLock()
        self._holders: Counter[str] = Counter()
        self._loading = False
        self._deferred: set[str] = set()

    def hold(self, names: Iterable[str]) -> None:
        with self._lock:
            self._holders.update(names)

    def drop(self, names: Iterable[str]) -> None:
        with self._lock:
            for name in names:
                self._holders[name] -= 1
                if self._holders[name] > 0:
                    continue
                del self._holders[name]
                if self._loading:
                    self._deferred.add(name)
                else:
                    self._unlink(name)

    @contextmanager
    def loading(self) -> Generator[None]:
        """Defers unlinks until the block ends, since a load may have found a file present and be
        about to map it.
        """
        with self._lock:
            self._loading = True
        try:
            yield
        finally:
            with self._lock:
                self._loading = False
                deferred, self._deferred = self._deferred, set()
                for name in deferred:
                    if name not in self._holders:
                        self._unlink(name)

    def unlink_unheld(self) -> None:
        with self._lock:
            if not self._local_dir.is_dir():
                return
            for path in self._local_dir.iterdir():
                if path.name not in self._holders:
                    self._unlink(path.name)

    def _unlink(self, name: str) -> None:
        # A table still mapped from the file stays readable after its unlink.
        (self._local_dir / name).unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class _Served:
    release: Release
    checked_at: float


@dataclass(frozen=True, slots=True)
class _Refusal:
    release_id: str
    exception_type: str


type SwapStage = Callable[[Manifest], Callable[[Release], None]]


class ReleaseService:
    """Opens the published release and swaps to newer ones. `recheck_seconds <= 0` disables
    rechecks.

    Raises:
        FileNotFoundError: No release is published.
        ViewRefused: The release's views do not build.
    """

    def __init__(
        self,
        *,
        uri: str,
        local_dir: Path,
        recheck_seconds: float = DEFAULT_RECHECK_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        loader: ReleaseLoader = open_release,
    ) -> None:
        self._uri = uri
        self._local_dir = local_dir
        self._recheck_seconds = recheck_seconds
        self._clock = clock
        self._loader = loader
        self._files = LocalFiles(local_dir)
        self._refresh_lock = threading.Lock()
        # So two rechecks never open one release twice.
        self._load_lock = threading.Lock()
        self._in_flight: concurrent.futures.Future[None] | None = None
        self._recheck_only_on_refresh = False
        self._refreshing = 0
        self._refresh_hold_until = float("-inf")
        self._hooks_lock = threading.Lock()
        self._swap_guards: tuple[Callable[[], AbstractContextManager[object]], ...] = ()
        self._swap_callbacks: tuple[Callable[[Release], None], ...] = ()
        self._stages: tuple[SwapStage, ...] = ()
        self._serve_callbacks: tuple[Callable[[Release], None], ...] = ()
        # Guarded by the load lock.
        self._refused: _Refusal | None = None
        self._swapped = False
        # `snapshot()` reads this lock-free. The GIL makes the assignment atomic.
        pointer, activation = _read_pointer(uri)
        loaded = self._load(release_id=pointer.release_id)
        build_ms: dict[str, float] = {}
        wall_started, cpu_started = time.monotonic(), time.process_time()
        thread_cpu_started = time.thread_time()
        release, _ = self._release(loaded, build_ms=build_ms, served=None, activation=activation)
        build_seconds = time.monotonic() - wall_started
        build_cpu_seconds = time.process_time() - cpu_started
        build_thread_cpu_seconds = time.thread_time() - thread_cpu_started
        self._served = _Served(release=release, checked_at=clock())
        return_freed_memory()
        log_event(
            logger,
            logging.INFO,
            "graph_release_opened",
            release_id=release.release_id,
            content_key=release.content_key,
            build_seconds=round(build_seconds, 3),
            build_cpu_seconds=round(build_cpu_seconds, 3),
            build_thread_cpu_seconds=round(build_thread_cpu_seconds, 3),
            build_ms_by_view=build_ms,
            rss_bytes=_rss_bytes(),
            peak_rss_bytes=_peak_rss_bytes(),
        )

    def snapshot(self) -> Release:
        """The served release, without waiting for I/O."""
        if self._recheck_due() and not self._held_for_refresh():
            self._join_or_start_recheck()
        return self._served.release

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
        """Wait up to `timeout` seconds for a recheck, so the swap runs while the caller's request
        is open.

        Returns `False` only when it is still running. The recheck enters the swap guards, so the
        caller must have released everything they wait for.
        """
        with self.hold_rechecks():
            recheck = self._join_or_start_recheck()
            if recheck is None or concurrent.futures.wait([recheck], timeout=timeout).done:
                return True
        log_event(
            logger,
            logging.WARNING,
            "graph_release_refresh_timed_out",
            service="graph_release",
            waited_seconds=round(timeout, 3),
            served_release_id=self._served.release.release_id,
        )
        return False

    def serves(self, release: Release) -> bool:
        return self._served.release.loaded is release.loaded

    def register_swap_guard(
        self, guard: Callable[[], AbstractContextManager[object]]
    ) -> Callable[[], None]:
        """Every later view build and flip runs inside `guard()`. Returns the unregister function."""
        with self._hooks_lock:
            self._swap_guards = (*self._swap_guards, guard)

        def unregister() -> None:
            with self._hooks_lock:
                self._swap_guards = tuple(g for g in self._swap_guards if g is not guard)

        return unregister

    def on_swap(self, callback: Callable[[Release], None]) -> Callable[[], None]:
        """Runs outside the guards under the load lock, so a slow callback delays the next recheck.
        Returns the unregister function.
        """
        with self._hooks_lock:
            self._swap_callbacks = (*self._swap_callbacks, callback)

        def unregister() -> None:
            with self._hooks_lock:
                self._swap_callbacks = tuple(c for c in self._swap_callbacks if c is not callback)

        return unregister

    def stage_swap(self, stage: SwapStage) -> Callable[[], None]:
        """Run I/O for the candidate before draining frames. The returned callback runs inside the
        guards before the flip. A failure in either keeps the served release.
        """
        with self._hooks_lock:
            self._stages = (*self._stages, stage)

        def unregister() -> None:
            with self._hooks_lock:
                self._stages = tuple(s for s in self._stages if s is not stage)

        return unregister

    def before_serve(self, callback: Callable[[Release], None]) -> Callable[[], None]:
        """Runs inside the guards before the flip. A callback that raises fails the recheck. Returns
        the unregister function.
        """
        with self._hooks_lock:
            self._serve_callbacks = (*self._serve_callbacks, callback)

        def unregister() -> None:
            with self._hooks_lock:
                self._serve_callbacks = tuple(c for c in self._serve_callbacks if c is not callback)

        return unregister

    def close(self) -> None:
        with self._refresh_lock:
            future = self._in_flight
        if future is not None:
            future.result()

    def _load(self, *, release_id: str | None) -> LoadedRelease:
        """Pass the result to `_release`, which drops the files again if the views do not build."""
        with self._files.loading():
            try:
                loaded = self._loader(self._uri, local_dir=self._local_dir, release_id=release_id)
            except Exception:
                self._files.unlink_unheld()
                raise
            self._files.hold(loaded.file_names)
        return loaded

    def _release(
        self,
        loaded: LoadedRelease,
        *,
        build_ms: dict[str, float],
        served: Release | None,
        activation: int,
    ) -> tuple[Release, ViewReuse]:
        names = loaded.file_names
        reuse = ViewReuse(served)
        token = _build_ms.set(build_ms)
        try:
            views = build_release_views(loaded, reuse=reuse)
            origin = reuse.view("origin", loaded, origin_view_build, lambda held: held.origin)
        except Exception:
            self._files.drop(names)
            raise
        finally:
            _build_ms.reset(token)
            reuse.finish()
        release = Release(
            loaded=loaded,
            views=views,
            origin=origin,
            service=self,
            inputs=reuse.inputs,
            unkeyed=tuple(reuse.unkeyed),
            activation=activation,
        )
        weakref.finalize(release, self._files.drop, names)
        return release, reuse

    def _reactivated(self, served: Release, activation: int) -> Release:
        """`served` under a later activation of a pointer that names it again."""
        release = dataclasses.replace(served, activation=activation)
        vars(release).update(
            {name: value for name, value in vars(served).items() if name in _COMPUTED}
        )
        self._files.hold(served.loaded.file_names)
        weakref.finalize(release, self._files.drop, served.loaded.file_names)
        return release

    def _held_for_refresh(self) -> bool:
        return (
            self._recheck_only_on_refresh
            or self._refreshing > 0
            or self._clock() < self._refresh_hold_until
        )

    def _recheck_due(self) -> bool:
        if self._recheck_seconds <= 0:
            return False
        return self._clock() - self._served.checked_at >= self._recheck_seconds

    def _join_or_start_recheck(self) -> concurrent.futures.Future[None] | None:
        with self._refresh_lock:
            if self._in_flight is not None:
                return self._in_flight
            # Read under the lock, so a recheck that just ended is not run again.
            if not self._recheck_due():
                return None
            future: concurrent.futures.Future[None] = concurrent.futures.Future()
            self._in_flight = future
        try:
            threading.Thread(
                target=self._run_recheck, args=(future,), daemon=True, name="graph-release-recheck"
            ).start()
        except (RuntimeError, MemoryError) as exc:
            with self._refresh_lock:
                self._in_flight = None
            future.set_result(None)
            log_event(
                logger,
                logging.WARNING,
                "graph_release_recheck_unstarted",
                served_release_id=self._served.release.release_id,
                exception_type=type(exc).__name__,
                detail=str(exc),
            )
        return future

    def _run_recheck(self, future: concurrent.futures.Future[None]) -> None:
        try:
            if self._swapped:
                # A request in flight at the swap held the old release through the refreeze, which
                # froze its cycles.
                self._swapped = False
                refreeze_heap()
                return_freed_memory()
            self._swap_if_moved()
            refreeze_if_due()
        finally:
            with self._refresh_lock:
                self._in_flight = None
            future.set_result(None)

    def _swap_if_moved(self) -> None:
        pointer_id: str | None = None
        try:
            with self._load_lock:
                served = self._served.release
                replaced = served.release_id
                pointer, activation = _read_pointer(self._uri)
                pointer_id = pointer.release_id
                if pointer_id == replaced:
                    if served.activation is None or activation > served.activation:
                        served = self._reactivated(served, activation)
                    self._served = _Served(release=served, checked_at=self._clock())
                    return
                refused = self._refused
                if refused is not None and refused.release_id == pointer_id:
                    self._served = _Served(release=served, checked_at=self._clock())
                    self._log_recheck_failed(
                        pointer_id=pointer_id,
                        exception_type=refused.exception_type,
                        deterministic=True,
                        skipped=True,
                    )
                    return
                loaded = self._load(release_id=pointer_id)
                with ExitStack() as guards:
                    with self._hooks_lock:
                        registered, callbacks = self._swap_guards, self._swap_callbacks
                        preparers = self._serve_callbacks
                        stages = self._stages
                    try:
                        preparers += tuple(stage(loaded.manifest) for stage in stages)
                        drain_started = time.monotonic()
                        with _warn_while_draining(served=replaced, pointer=pointer_id):
                            for guard in registered:
                                guards.enter_context(guard())
                    except Exception:
                        self._files.drop(loaded.file_names)
                        raise
                    build_started = time.monotonic()
                    cpu_started = time.process_time()
                    thread_cpu_started = time.thread_time()
                    build_ms: dict[str, float] = {}
                    # The views build inside the guards, so they are never resident beside a frame.
                    release, reuse = self._release(
                        loaded, build_ms=build_ms, served=served, activation=activation
                    )
                    del served
                    for prepare, name in zip(preparers, callback_names(preparers), strict=True):
                        with _timed(f"before_serve:{name}", build_ms):
                            prepare(release)
                    build_seconds = time.monotonic() - build_started
                    build_cpu_seconds = time.process_time() - cpu_started
                    build_thread_cpu_seconds = time.thread_time() - thread_cpu_started
                    self._served = _Served(release=release, checked_at=self._clock())
                    self._refused = None
                for callback in callbacks:
                    try:
                        callback(release)
                    except Exception:
                        logger.exception(
                            "graph release: swap callback %r failed for release %r",
                            callback,
                            release.release_id,
                        )
                # Nothing refers to the replaced release here, so its cycles are collectable.
                refreeze_heap()
                return_freed_memory()
                self._swapped = True
                log_event(
                    logger,
                    logging.INFO,
                    "graph_release_swapped",
                    instance_id=INSTANCE_ID,
                    from_release_id=replaced,
                    to_release_id=release.release_id,
                    content_key=release.content_key,
                    drain_seconds=round(build_started - drain_started, 3),
                    build_seconds=round(build_seconds, 3),
                    build_cpu_seconds=round(build_cpu_seconds, 3),
                    build_thread_cpu_seconds=round(build_thread_cpu_seconds, 3),
                    build_ms_by_view=build_ms,
                    reused_views=reuse.reused,
                    unkeyed_views=reuse.unkeyed,
                    rss_bytes=_rss_bytes(),
                    peak_rss_bytes=_peak_rss_bytes(),
                )
        except Exception as exc:
            self._record_recheck_failure(exc, pointer_id=pointer_id)

    def _record_recheck_failure(self, exc: Exception, *, pointer_id: str | None) -> None:
        """Also resets the check time, so the next recheck waits a full interval."""
        deterministic = isinstance(exc, _DETERMINISTIC)
        self._log_recheck_failed(
            pointer_id=pointer_id,
            exception_type=type(exc).__name__,
            deterministic=deterministic,
            skipped=False,
            detail=str(exc),
        )
        with self._load_lock:
            if deterministic and pointer_id is not None:
                self._refused = _Refusal(release_id=pointer_id, exception_type=type(exc).__name__)
                log_event(
                    logger,
                    logging.ERROR,
                    "graph_release_refused",
                    release_id=pointer_id,
                    served_release_id=self._served.release.release_id,
                    exception_type=type(exc).__name__,
                    reason=str(exc),
                )
            self._served = _Served(release=self._served.release, checked_at=self._clock())

    def _log_recheck_failed(
        self,
        *,
        pointer_id: str | None,
        exception_type: str,
        deterministic: bool,
        skipped: bool,
        detail: str | None = None,
    ) -> None:
        log_event(
            logger,
            logging.WARNING,
            "graph_release_recheck_failed",
            uri=self._uri,
            served_release_id=self._served.release.release_id,
            pointer_release_id=pointer_id,
            exception_type=exception_type,
            deterministic=deterministic,
            skipped=skipped,
            detail=detail,
        )


_LOCAL_DIR_PREFIX = "dfo-graph-release-"


def _lock_directory(path: Path) -> int | None:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(descriptor)
        return None
    return descriptor


def _remove_directory(path: Path, lock: int | None) -> None:
    shutil.rmtree(path, ignore_errors=True)
    if lock is not None:
        os.close(lock)


def _remove_abandoned_local_dirs() -> None:
    """A process ended by a signal runs no exit hooks, and the kernel drops its lock however it
    ends.
    """
    for path in Path(tempfile.gettempdir()).glob(f"{_LOCAL_DIR_PREFIX}*"):
        if (lock := _lock_directory(path)) is not None:
            _remove_directory(path, lock)


def _create_local_dir() -> tuple[Path, int | None]:
    """The directory takes the name the sweep looks for only once locked."""
    created = Path(tempfile.mkdtemp(prefix=f"new-{_LOCAL_DIR_PREFIX}"))
    lock = _lock_directory(created)
    return created.rename(created.with_name(created.name.removeprefix("new-"))), lock


def build() -> ReleaseService:
    uri = release_uri()
    if uri is None:
        raise ReleaseUriMissingError(f"{URI_ENV_VAR} is not set")
    _remove_abandoned_local_dirs()
    # On Cloud Run the temporary directory is in memory.
    local_dir, lock = _create_local_dir()
    try:
        service = ReleaseService(uri=uri, local_dir=local_dir)
    except BaseException:
        _remove_directory(local_dir, lock)
        raise
    weakref.finalize(service, _remove_directory, local_dir, lock)
    from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator

    shared_enumerator().follow_swaps(service)
    return service


def _close(service: ReleaseService) -> None:
    from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator

    shared_enumerator().unfollow(service)


singleton: RefCountedSingleton[ReleaseService] = RefCountedSingleton(
    build=build, close=_close, label="graph release service"
)


def get_release_service() -> ReleaseService:
    """The process-wide service, opened on first call, so a surface that takes it at startup fails
    there when no release can be served.

    Raises `ReleaseUriMissingError`, `FileNotFoundError` or `ViewRefused`.
    """
    return singleton.acquire()


def release_release_service(service: ReleaseService) -> None:
    """Raises `RuntimeError` for a service never returned or released too often."""
    singleton.release(service)


def reset_release_service() -> None:
    """Test-only: drop the singleton."""
    singleton.force_reset()


__all__ = [
    "DEFAULT_RECHECK_SECONDS",
    "Release",
    "ReleaseLoader",
    "ReleaseService",
    "ReleaseUriMissingError",
    "ReleaseViews",
    "ViewReuse",
    "build_release_views",
    "get_release_service",
    "release_release_service",
    "reset_release_service",
]
