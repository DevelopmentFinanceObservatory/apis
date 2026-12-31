"""The process's graph release: loaded at start, rechecked on request, swapped
under the surface's guard.

`ReleaseService` opens the release `GRAPH_RELEASE_URI`'s pointer names at
construction. `snapshot()` returns the served release without I/O and, at
most once per `recheck_seconds`, starts a daemon thread that reads the pointer.
The recheck is request-triggered because background loops starve when
`cpu_idle=true`. The thread starves too once no request is open, so a caller that can wait
calls `refresh()`, which starts or joins the recheck and waits for it inside the caller's
request. `snapshot()` starts no recheck while a `refresh()` runs or for `REFRESH_HOLD_INTERVALS`
recheck intervals after it, and none at all after `recheck_only_on_refresh()`. A wait that runs out logs
`graph_release_refresh_timed_out`, and a recheck whose thread cannot start logs
`graph_release_recheck_unstarted` and leaves the next call to try again. When the pointer has moved,
the thread downloads and maps the new release beside the old one, then
enters every registered swap guard to build its views and flip the served
release. The download does not need any guard, since the local directory is an
in-memory filesystem on Cloud Run and the files are resident whether or not a
guard is active. The views live on the heap, where they would otherwise sit
beside the old release's views and every frame being built. On the Datasets
surface and its worker the guard is `ByteLedger.exclusive`, so the
build and the flip wait for those frames to finish, and no frame starts until
the flip ends. A failed recheck keeps the served release, leaves the guards
and logs `graph_release_recheck_failed`. A release refused because of its contents
(`ReleaseFormatError`, which covers a part or manifest whose hash does not match, or
`ViewRefused`) is remembered by id and logged once at ERROR (`graph_release_refused`), and
later rechecks skip it while the pointer names it, so they download nothing and enter no
guard. Any other failure, such as an unreachable bucket, is retried at the next recheck. A
swap logs `graph_release_swapped` with the time spent entering the guards, the time spent
building (wall, process CPU and building-thread CPU, and the milliseconds each view, the
origin view and each `before_serve` callback took), the views it took from the replaced
release (`reused_views`), the views it built because they have no key (`unkeyed_views`), and
the process's memory after the build. The first load logs `graph_release_opened` with the
same build times and memory. A guard that takes longer than
`DRAIN_WARNING_SECONDS` to enter logs `graph_release_drain_slow` at each multiple of it.

Parts live in one `local_dir` by content hash, so consecutive releases share
the files they have in common. A release has the files its loader read
(`LoadedRelease.file_names`) and, once its last holder drops it
(`weakref.finalize`), unlinks files no live release uses. A drop that
lands while a load is running defers its unlinks to the end of that load,
since the load may have found the file present and be about to map it. A load
that fails unlinks every file no live release uses, so its downloads do not
stay resident. The process's service (`build`) keeps its `local_dir` locked. The directory is
removed with the service or at interpreter exit, and the next process to build a service removes
any that a process ended by a signal left unlocked.

Opening a release builds its serving views (`dfo_data_tools.release.serving.views`): the code index, the
measure index, the `CoverageIndex` and the entity records, and its origin view (`dfo_data_tools.release.serving.origin`). They are
built in the thread that opens the release, so at construction or in the recheck inside the
swap guards, and live on the `Release`, so they die with the last release with them. A
release whose views do not build is refused as an unreadable one is, and its files are
unlinked. Construction raises, and a recheck keeps the served release. A swap gives the new
release each view of the served release whose inputs match (`ViewReuse`): the
coverage view when its `series`, `edges` and `facets` parts, role axes and build year match,
the origin view when its `series`, `edges` and `nodes` parts match, and the entity records
when its `entities` part matches, and the code and measure indexes when the code index's
blocks match. After each swap and its `on_swap` callbacks, that thread collects the replaced
release's cycles and refreezes the heap (`dfo_data_tools.platform.runtime.heap.refreeze_heap`), and each recheck
runs a refreeze that is due (`dfo_data_tools.platform.runtime.heap.refreeze_if_due`). After the first load and
after each swap, that thread hands the memory the load freed back to the OS
(`return_freed_memory`). A cache whose values a request computes from the
release's views keys on the release's content key (`Release.content_key`), which a swap whose
every view the new release takes over leaves equal. The process's member enumerator drops the
member groups of every other content key once the service swaps
(`dfo_data_tools.indexes.statvar_members.cache.MemberEnumerator.follow_swaps`).

Callbacks registered with `before_serve` run with each new release after its views build and
before the flip, so what they build for it (the resolver pack of its entity records,
`dfo_data_tools.indexes.entity_resolution.shared.follow_swaps`) is ready for its first request; one that raises fails the
recheck.

A `Release` the service opened knows whether the service still serves it (`Release.served`),
so a request bound to a replaced release can refuse rather than build a frame beside both
releases' views (`dfo_data_tools.indexes.series_coverage.shared.ReleaseCoverage.serves`).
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

# A process whose caller stops calling `refresh()` rechecks from `snapshot()` again after this
# many recheck intervals.
REFRESH_HOLD_INTERVALS = 3

# A ledger drain longer than this already turns waiting mints into `MintBackpressure`.
DRAIN_WARNING_SECONDS = 30.0

# Failures the same release raises on every load, so a recheck does not load it again.
_DETERMINISTIC = (ReleaseFormatError, ViewRefused)


def _resolve_malloc_trim() -> Callable[[int], int] | None:
    """glibc's `malloc_trim`, or `None` off Linux or under a libc without it."""
    if sys.platform != "linux":
        return None
    try:
        return ctypes.CDLL(None).malloc_trim
    except (OSError, AttributeError):
        return None


_malloc_trim = _resolve_malloc_trim()


def return_freed_memory() -> None:
    """Hands the memory a view build freed back to the OS."""
    # Freed view memory stays in glibc arenas and the Arrow pool: ~1.6-2.4 GB vs ~1.2-1.4 GB
    # cgroup memory across six swaps in the deployed image.
    pa.default_memory_pool().release_unused()
    if _malloc_trim is not None:
        _malloc_trim(0)


def _rss_bytes() -> int | None:
    """The process's resident memory, or `None` off Linux."""
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
    except OSError:
        return None
    return resident_pages * os.sysconf("SC_PAGE_SIZE")


def _peak_rss_bytes() -> int:
    """`ru_maxrss` in bytes. macOS reports bytes and Linux KiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


# The view build records its steps in this variable while `_release` collects them. Elsewhere
# `_timed` records nothing.
_build_ms: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar(
    "graph_release_build_ms", default=None
)


@contextmanager
def _timed(name: str, into: dict[str, float] | None = None) -> Generator[None]:
    """Adds the milliseconds the block takes to `into`, or to the dict `_release` collects
    into, under `name`."""
    target = into if into is not None else _build_ms.get()
    started = time.perf_counter()
    try:
        yield
    finally:
        if target is not None:
            elapsed_ms = (time.perf_counter() - started) * 1000
            target[name] = round(target.get(name, 0.0) + elapsed_ms, 1)


def callback_names(callbacks: Sequence[Callable[[Release], None]]) -> list[str]:
    """One key per callback: `module.qualname`, with `#2`, `#3` after a key that repeats."""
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
    """Logs `graph_release_drain_slow` each `DRAIN_WARNING_SECONDS` the block runs."""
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
    """Raised by `get_release_service()` when `GRAPH_RELEASE_URI` is unset or blank."""


class ReleaseLoader(Protocol):
    """Opens the release `release_id` names, or the pointer's when it is `None`."""

    def __call__(
        self, root_uri: str, *, local_dir: Path, release_id: str | None = None
    ) -> LoadedRelease: ...


@dataclass(frozen=True, eq=False)
class ReleaseViews:
    """The serving views of one release, built when it opens or taken from the release it
    replaces (`ViewReuse`)."""

    code_index: CodeIndex
    measure_index: MeasureIndex
    coverage: CoverageIndex
    entities: ReleaseEntities


class ViewReuse:
    """Gives each view of a release opening the served release's view where the two views' keys
    match (`dfo_data_tools.release.serving.views.ViewBuild.key`), and builds it otherwise. `inputs` collects the
    key of each view that has one, for the opened release to include (`Release.inputs`),
    `reused` names the views taken from the served release, and `unkeyed` the views built
    because they have no key.

    A view's key digests every argument its build takes, so a view taken over has what its
    build would give. A view that reads the bound release when a request reaches it reads the
    release the request binds. The coverage index, for one, keeps the exclusion filter's dataset
    mapping per code index (`dfo_data_tools.indexes.series_coverage.reads.held_cut.HeldBackCut.held_facets`). Each view the service
    takes over uses Python objects and Arrow and numpy buffers, none mapped from a
    part file, so it keeps nothing of the served release alive. The views keep their memos
    (the coverage index's admitted facet sets, the origin view's base summaries of the last few
    catalogue builds), and the memos keyed by code index object (`dfo_data_tools.indexes.code_index.model.shared.per_index`)
    keep theirs, so a reused view retains those memo entries. The lineage a code index reports
    is its serving release's (`Release.exported_at`)."""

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
        """`served_view` of the served release when it includes the key `view_build` gives
        `loaded` under `name`, else that build's view. Times the key and the build under
        `name`, so a view taken over records its key's time alone."""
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
        """Drops the served release once the reuse decisions are made, so the opened release
        keeps the taken-over views and nothing of the release they came from."""
        self._served = None


def build_release_views(loaded: LoadedRelease, *, reuse: ViewReuse | None = None) -> ReleaseViews:
    """The serving views of `loaded`, each taken from the served release where `reuse` has one
    built from the same inputs. Raises `dfo_data_tools.release.serving.views.ViewRefused` when one does not
    build.

    Checks the destination populations of the code index against the coverage view
    (`dfo_data_tools.indexes.code_index.model.composites.population_check`) as they open, and logs
    `destination_population_unavailable` for each population that does not have every
    destination coverage serves, or whose variables' recipients coverage cannot list. The release still serves: the composites reading that
    population refuse until a release places every destination."""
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
    """One mapped release with its serving views and its origin view. Requests and operations
    have it for their lifetime through `dfo_data_tools.indexes.binding.release`. `service` is the service that
    opened it, `None` for a release built outside one."""

    loaded: LoadedRelease
    views: ReleaseViews
    origin: ReleaseOrigin
    service: ReleaseService | None = field(default=None, repr=False)
    inputs: Mapping[str, str] = field(default_factory=dict, repr=False)
    """The key of each view, by view name (`ViewReuse`), so the next release whose view has the
    same key takes this release's view."""
    unkeyed: tuple[str, ...] = field(default=(), repr=False)
    """The views built with no key (`ViewReuse.unkeyed`), which `inputs` leaves out."""
    activation: int | None = None
    """The storage epoch of the pointer the service read when it bound this release
    (`dfo_data_tools.release.format.read_activated_pointer`), `None` for a release built outside
    a service. A later move of the pointer has a higher one, a hold to an older release
    included, so it orders the releases a process served by when the pointer named them."""

    @property
    def served(self) -> bool:
        """Whether the service that opened this release still serves it. A release built
        outside a service is always served."""
        return self.service is None or self.service.serves(self)

    @property
    def manifest(self) -> Manifest:
        return self.loaded.manifest

    @property
    def release_id(self) -> str:
        return self.loaded.manifest.release_id

    @property
    def exported_at(self) -> str:
        """The read time of this release, as its code index's lineage reports it
        (`dfo_data_tools.release.serving.views.release_exported_at`). One code index serves every release whose
        blocks are equal, so the index has no separate lineage. `release_id` names the
        coverage its export joined."""
        return release_exported_at(self.loaded.manifest)

    @cached_property
    def content_key(self) -> str:
        """A digest of the key of every view (`Release.inputs`), or the release id when a view
        has no key (`Release.unkeyed`) or the release has no keys, as one built outside a
        service does. A view's key digests every argument its build takes, so the content key
        covers what the views decide. Two releases with the same content key serve the same
        code index, measure index, coverage, entities and origin views. A changed part a view
        reads, or a coverage build year, changes it.

        Manifest values outside the views differ between such releases, so a cache keyed on
        the content key has none of them: the read time (`Manifest.read_timestamp` and
        `Release.exported_at`), the import's ingestion ids and completion time
        (`import_execution_id`, `ingested_imports`, `import_completed_at`), the DC serving
        revision, and the release id with what keys on it, such as the word build
        (`dfo_data_tools.indexes.binding.catalogue.current_words_build`)."""
        if self.unkeyed or not self.inputs:
            return self.release_id
        return hashlib.sha256(json.dumps(dict(self.inputs), sort_keys=True).encode()).hexdigest()

    @cached_property
    def imported_data(self) -> str:
        """What a mint reads from this release that only an import or a serving-view change
        moves (`dfo_data_tools.release.serving.views.imported_data_digest`). A head keyed on it serves across
        releases that differ only in their builder, declarations text or DC serving
        revision."""
        return imported_data_digest(self.loaded)

    @cached_property
    def source_revisions(self) -> Mapping[str, str] | None:
        """The revision of each facet provenance the release's `source_revisions` part records
        (`dfo_data_tools.release.serving.views.release_source_revisions`), `None` for a release
        built without it."""
        return release_source_revisions(self.loaded)

    @cached_property
    def _view_inputs(self) -> Mapping[str, object]:
        return mint_view_inputs(self.loaded)

    def source_revision(self, source: str) -> str:
        """The revision this release gives `source`, a provenance or a declared dataset's id
        that a mint read: with the `source_revisions` part, the digest of the recorded
        revisions of the members of its dataset in this release's code index and of the view
        inputs (`dfo_data_tools.release.serving.views.source_revision`), so an import of a
        provenance with no variable in common with them leaves it. A release without the part
        gives every source its `imported_data`, which every import moves. The two kinds of
        digest never compare equal, so a source recorded under one release compares correctly
        with another of either kind. A source with a member the part records no revision for
        (a provenance without `series` files, or a spelling the part does not list) also gets its
        `imported_data`, since a missing member would otherwise leave the digest moving only with
        the view inputs and never with an import."""
        revisions = self.source_revisions
        if revisions is None:
            return self.imported_data
        index = self.views.code_index
        members = index.provenances_of(index.dataset_of(source))
        if not revisions.keys() >= set(members):
            return self.imported_data
        return source_revision(view_inputs=self._view_inputs, members=members, revisions=revisions)


_COMPUTED = frozenset({"content_key", "imported_data", "source_revisions", "_view_inputs"})
"""The `Release` values computed once from its parts and views, which a reactivated release
(`ReleaseService._reactivated`) takes over."""


def _read_pointer(uri: str) -> tuple[Pointer, int]:
    """The pointer under `uri` with its activation. Raises `FileNotFoundError` when none is
    published."""
    read = read_activated_pointer(uri)
    if read is None:
        raise FileNotFoundError(f"no release pointer under {uri!r}")
    return read


class LocalFiles:
    """Counts the live releases naming each part file in `local_dir` and unlinks
    a file once none does."""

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
        """Defers unlinks for the body of the `with` block, then unlinks the
        deferred files no release has taken up since."""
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
        """Unlinks every file in `local_dir` no live release names, such as the
        parts a failed load downloaded."""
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
    """A release a recheck refused for a deterministic reason."""

    release_id: str
    exception_type: str


type SwapStage = Callable[[Manifest], Callable[[Release], None]]


class ReleaseService:
    """Opens the published release at construction and swaps to a newer one on a
    recheck thread, which `snapshot()` starts and leaves running, or `refresh()` waits for.

    `recheck_seconds <= 0` disables the recheck. Each release builds its serving views and its
    origin view as it opens. Construction raises `FileNotFoundError` when no release is
    published, propagates the loader's errors for one that cannot be read, and raises
    `dfo_data_tools.release.serving.views.ViewRefused` for one whose views do not build. A recheck that refuses
    a release for a deterministic reason skips it while the pointer names it.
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
        # Serialises pointer reads and loads, so two rechecks never open one release twice.
        self._load_lock = threading.Lock()
        self._in_flight: concurrent.futures.Future[None] | None = None
        # Set by `recheck_only_on_refresh()`.
        self._recheck_only_on_refresh = False
        # The `refresh()` calls running now, and the clock time `snapshot()` may start rechecks again.
        self._refreshing = 0
        self._refresh_hold_until = float("-inf")
        self._hooks_lock = threading.Lock()
        self._swap_guards: tuple[Callable[[], AbstractContextManager[object]], ...] = ()
        self._swap_callbacks: tuple[Callable[[Release], None], ...] = ()
        self._stages: tuple[SwapStage, ...] = ()
        self._serve_callbacks: tuple[Callable[[Release], None], ...] = ()
        # Written and read under the load lock.
        self._refused: _Refusal | None = None
        self._swapped = False
        # `snapshot()` reads this reference lock-free. The GIL makes its assignment atomic.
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
        """The served release, without waiting for I/O. Starts a due pointer
        recheck in a daemon thread, unless rechecks are left to `refresh()`."""
        if self._recheck_due() and not self._held_for_refresh():
            self._join_or_start_recheck()
        return self._served.release

    def recheck_only_on_refresh(self) -> None:
        """Stops `snapshot()` starting rechecks for the life of this service. For a process that
        calls `refresh()` before each piece of work, where a recheck started during the work
        would outlast its request."""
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
        """Waits up to `timeout` seconds for the recheck in flight, or for one it starts when
        one is due, so the swap runs while the caller's request is open. Returns at once when
        there is neither. `snapshot()` starts no recheck during the call or for
        `REFRESH_HOLD_INTERVALS` recheck intervals after it returns.

        Returns `False` when the recheck is still running after `timeout`, else `True`, which a
        failed or refused recheck gives too: it is logged and keeps the served release. A recheck
        that outlasts `timeout` runs on, and the next call joins it. The recheck enters the swap
        guards, so the caller must have released everything they wait for."""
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
        """Whether `release` is the served release, or the same mapped release under an
        earlier activation (`_reactivated`), without starting a recheck."""
        return self._served.release.loaded is release.loaded

    def register_swap_guard(
        self, guard: Callable[[], AbstractContextManager[object]]
    ) -> Callable[[], None]:
        """Runs every later view build and flip inside a fresh `guard()`, entered
        once the new release's parts are mapped and left once the service serves
        it and has no reference to the old one, or once its views fail to
        build. Returns the function that unregisters it."""
        with self._hooks_lock:
            self._swap_guards = (*self._swap_guards, guard)

        def unregister() -> None:
            with self._hooks_lock:
                self._swap_guards = tuple(g for g in self._swap_guards if g is not guard)

        return unregister

    def on_swap(self, callback: Callable[[Release], None]) -> Callable[[], None]:
        """Calls `callback` with each new release once it is served, outside the
        swap guards, in the recheck thread and under its load lock, so a slow callback
        delays the next recheck. A callback that raises is logged and the others still
        run. Returns the function that unregisters it."""
        with self._hooks_lock:
            self._swap_callbacks = (*self._swap_callbacks, callback)

        def unregister() -> None:
            with self._hooks_lock:
                self._swap_callbacks = tuple(c for c in self._swap_callbacks if c is not callback)

        return unregister

    def stage_swap(self, stage: SwapStage) -> Callable[[], None]:
        """Run I/O for the candidate before draining frames. The returned local
        callback runs with the built views inside the guards before the flip.
        Failure in either phase keeps the served release."""
        with self._hooks_lock:
            self._stages = (*self._stages, stage)

        def unregister() -> None:
            with self._hooks_lock:
                self._stages = tuple(s for s in self._stages if s is not stage)

        return unregister

    def before_serve(self, callback: Callable[[Release], None]) -> Callable[[], None]:
        """Calls `callback` with each new release once its views build and before it is
        served, inside the swap guards, so whatever the callback prepares for the release is
        ready for the first request bound to it. A callback that raises fails the recheck,
        which keeps the served release and loads the new one again at the next recheck. Returns
        the function that unregisters it."""
        with self._hooks_lock:
            self._serve_callbacks = (*self._serve_callbacks, callback)

        def unregister() -> None:
            with self._hooks_lock:
                self._serve_callbacks = tuple(c for c in self._serve_callbacks if c is not callback)

        return unregister

    def close(self) -> None:
        """Waits for an in-flight recheck to finish."""
        with self._refresh_lock:
            future = self._in_flight
        if future is not None:
            future.result()

    def _load(self, *, release_id: str | None) -> LoadedRelease:
        """Downloads and maps a release's parts and has their files. Pass the result to
        `_release`, which drops them again when the views do not build."""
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
        """`loaded` with its views, with its files until the release dies, and the
        `ViewReuse` that names the views it took from `served` and those it built for want of
        a key. Adds the milliseconds each view and the origin view took to `build_ms`."""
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
        """`served` under the later `activation` of a pointer that names it again: a move back
        to it, or a replica that missed the moves between. It shares the mapped parts, views
        and computed keys, and keeps the files for its lifetime."""
        release = dataclasses.replace(served, activation=activation)
        vars(release).update(
            {name: value for name, value in vars(served).items() if name in _COMPUTED}
        )
        self._files.hold(served.loaded.file_names)
        weakref.finalize(release, self._files.drop, served.loaded.file_names)
        return release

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
        return self._clock() - self._served.checked_at >= self._recheck_seconds

    def _join_or_start_recheck(self) -> concurrent.futures.Future[None] | None:
        """The recheck in flight, or one started here when one is due, else `None`. When its
        thread cannot start, logs that and gives a finished future."""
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
                # A request in flight at the swap held the replaced release through the
                # refreeze, which froze any cycle in it.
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
        """Reads the pointer and swaps when it names another release that was not refused.
        Errors leave the served release in place and are logged."""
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
                    # The views build inside the guards, so they are never resident beside a
                    # frame.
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
                # The service has no reference to the replaced release here, and the
                # callbacks have dropped what they kept for it, so the cycles of both are
                # collectable.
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
        """Logs the failure, remembers a deterministic refusal of the pointer's release, and
        resets the check time, so the next recheck waits a full interval."""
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
    """Takes an exclusive `flock` on the directory and returns the descriptor that keeps it, or
    `None` when another process has the lock or the directory cannot be locked."""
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
    """Removes the local directories no process has locked. A process that a signal ends runs no
    exit hooks, and uvicorn re-raises SIGTERM after its shutdown, so a stopped server leaves its
    directory and every part in it. The kernel drops its lock however it ends."""
    for path in Path(tempfile.gettempdir()).glob(f"{_LOCAL_DIR_PREFIX}*"):
        if (lock := _lock_directory(path)) is not None:
            _remove_directory(path, lock)


def _create_local_dir() -> tuple[Path, int | None]:
    """Creates this process's local directory and locks it. It takes the name the sweep looks
    for once it is locked, so no other process finds it unlocked."""
    created = Path(tempfile.mkdtemp(prefix=f"new-{_LOCAL_DIR_PREFIX}"))
    lock = _lock_directory(created)
    return created.rename(created.with_name(created.name.removeprefix("new-"))), lock


def build() -> ReleaseService:
    uri = release_uri()
    if uri is None:
        raise ReleaseUriMissingError(f"{URI_ENV_VAR} is not set")
    _remove_abandoned_local_dirs()
    # On Cloud Run the temporary directory is the in-memory filesystem.
    local_dir, lock = _create_local_dir()
    try:
        service = ReleaseService(uri=uri, local_dir=local_dir)
    except BaseException:
        _remove_directory(local_dir, lock)
        raise
    # Runs when the service is collected or at interpreter exit. Tables still mapped from
    # the files stay readable.
    weakref.finalize(service, _remove_directory, local_dir, lock)
    # The process's member groups key on the release. A swap drops the replaced release's.
    from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator

    shared_enumerator().follow_swaps(service)
    return service


def _close(service: ReleaseService) -> None:
    """Ends the subscription `build` took out, so the last lease's release leaves nothing
    with `service`."""
    from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator

    shared_enumerator().unfollow(service)


singleton: RefCountedSingleton[ReleaseService] = RefCountedSingleton(
    build=build, close=_close, label="graph release service"
)


def get_release_service() -> ReleaseService:
    """Returns the process-wide service, opening the release on first call.

    Raises `ReleaseUriMissingError` when `GRAPH_RELEASE_URI` is unset or blank,
    `FileNotFoundError` when no release is published there, and
    `dfo_data_tools.release.serving.views.ViewRefused` when the release's views do not build, so a surface that
    asks for it fails at startup.
    """
    return singleton.acquire()


def release_release_service(service: ReleaseService) -> None:
    """Gives back one have `get_release_service()` took. The last one also stops the shared
    member enumerator following the service's swaps, so nothing the process keeps has it.
    Raises `RuntimeError` for a service it never returned or one released more often than
    acquired."""
    singleton.release(service)


def reset_release_service() -> None:
    """Test-only: clears the singleton so the next access rebuilds it."""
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
