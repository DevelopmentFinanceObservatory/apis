"""What the `/v2` datasets and jobs routes read and write: `DatasetsRuntime`.

The runtime has the dataset store and the job store on it, the build core's deps, the working
bucket a build writes to, the version files a route signs and reads, the task client a worker
build is dispatched through, and the request scope that binds one catalogue and one graph
release. It also counts three things per process: the inline build slots (`InlineSlots`), the
open waits (`OpenWaits`), per caller and in all, and among them the waits for a build seat
(`DatasetsRuntime.seat_waits`). It caps the JSON row pages it reads at once
(`PageReads`), and keeps every caller's per-minute token buckets (`minute.MinuteBuckets`),
which its admission (`admission.Admission`) takes from.

In the composed app the runtime is built from the Datasets surface's `Deps`
(`open_live_runtime`), once that surface's lifespan has set them, over a borrow of the shared
dataset-store pool. A test passes a runtime it builds.
"""

from __future__ import annotations

import asyncio
import threading
from collections import Counter
from collections.abc import AsyncGenerator, Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, asynccontextmanager, contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING, BinaryIO, Protocol

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.admission.allowance import LiveAllowanceLedger, allowance_limits
from dfo_apis.datasets.admission.classes import (
    PAGE_LIMIT,
    WAIT_CALLER_LIMIT,
    WAIT_LIMIT,
    instance_vcpus,
)
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.execution.build_rule import V2_BUILD_RULE
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.builds.build import BuildServices
from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.datasets.serving.operations.task_client import TaskClient
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.artifacts.signing import SIGNINGS_PER_INSTANCE, SignedMethod
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs.held_digests import report_stale_holds
from dfo_apis.v2.callers import Tier, V2Caller, address_caller, v2_caller
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import SpendLedger
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.limits.prices import SpendSettings
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.runtime.flags import lenient_bool

if TYPE_CHECKING:
    from fastapi import Request

    from dfo_apis.datasets.analysis.runner.verification import Verification
    from dfo_apis.stores.artifacts.store import Tier as StorageTier
    from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

OPEN_WAITS_PER_CALLER = WAIT_CALLER_LIMIT
# Open waits one instance allows. Provisional until the concurrency sweep sets the figure: at 50,
# the waits read about 200 job rows a second through the instance's 12 pooled connections.
OPEN_WAITS_PER_INSTANCE = WAIT_LIMIT
# JSON row pages one instance reads at once. Each decodes at most two row groups of a version's
# Parquet (`files.PARQUET_ROW_GROUP_ROWS`) on a thread of the shared pool of 40.
PAGE_READS_PER_INSTANCE = PAGE_LIMIT
# The requests that may wait for each build seat of an instance, as many as may wait for each
# analysis thread (`analysis_routes.RUN_QUEUE_PER_THREAD`).
SEAT_WAITS_PER_SEAT = 4
# The CSV streams of chosen columns (`selected_columns`). One that waits on its client or for its
# turn (`DatasetsRuntime.column_turn`) costs memory alone.
COLUMN_STREAMS_PER_CALLER = 1
COLUMN_STREAMS_PER_INSTANCE = 8
SIGNED_URL_TTL = timedelta(minutes=5)


class VersionFiles(Protocol):
    """The recorded files of versions, by object name in the bucket of `tier`
    (`dfo_apis.datasets.serving.builds.keeping.file_location` gives both)."""

    def signed_url(
        self,
        tier: StorageTier,
        object_name: str,
        *,
        sha256: str,
        content_type: str,
        filename: str,
        method: SignedMethod = "GET",
    ) -> str:
        """A URL for a `method` request of the object, signed for `SIGNED_URL_TTL`, that downloads as
        `filename`. The object's existence is read on every call, before any cached URL is
        reused.

        Raises:
            ObjectMissing: The bucket has no object under the name
                (`dfo_apis.stores.artifacts.named.ObjectMissing`).
        """
        ...

    def open(
        self, tier: StorageTier, object_name: str, size: int | None = None
    ) -> AbstractContextManager[BinaryIO]:
        """A seekable reader of the object for the block, which reads only the bytes asked
        for, or a small object whole at once when its recorded `size` is given
        (`dfo_apis.stores.artifacts.named.GcsNamedObjects.open_reader`).

        Raises:
            ObjectMissing: The bucket has no object under the name
                (`dfo_apis.stores.artifacts.named.ObjectMissing`).
        """
        ...


class InlineSlots:
    """The inline build slots of one instance: one per vCPU. With two slots or more one is kept
    for signed-in and first-party callers, so an anonymous build takes a slot only while two
    are free."""

    def __init__(self, slots: int | None = None) -> None:
        self.slots = slots if slots is not None else instance_vcpus()
        self.reserved = 1 if self.slots >= 2 else 0
        self._busy = 0
        self._lock = threading.Lock()

    def try_acquire(self, tier: Tier) -> bool:
        """Take a slot for a build of `tier`'s caller, or return `False` when none is free to
        it."""
        with self._lock:
            if not self.has_slot(tier):
                return False
            self._busy += 1
            return True

    def has_slot(self, tier: Tier) -> bool:
        """Whether a slot is free to a build of `tier`'s caller now. It takes none."""
        keep = self.reserved if tier is Tier.ANONYMOUS else 0
        return self.slots - self._busy > keep

    def release(self) -> None:
        with self._lock:
            self._busy -= 1

    @property
    def busy(self) -> int:
        return self._busy


class OpenWaits:
    """The open waits in this process: at most `limit` per caller and `instance_limit` in
    all."""

    def __init__(
        self, limit: int = OPEN_WAITS_PER_CALLER, instance_limit: int = OPEN_WAITS_PER_INSTANCE
    ) -> None:
        self.limit = limit
        self.instance_limit = instance_limit
        self._open: Counter[str] = Counter()
        # A garbage collection inside `holding` can end another wait on the same thread.
        self._lock = threading.RLock()

    @contextmanager
    def holding(self, caller: str) -> Generator[bool]:
        """Open a wait for `caller` for the block. Yields `False`, and counts nothing, when the
        caller already has `limit` open or the instance has `instance_limit`."""
        with self._lock:
            admitted = self._open[caller] < self.limit and self._open.total() < self.instance_limit
            if admitted:
                self._open[caller] += 1
        try:
            yield admitted
        finally:
            if admitted:
                with self._lock:
                    self._open[caller] -= 1
                    if not self._open[caller]:
                        del self._open[caller]

    @property
    def total(self) -> int:
        """The waits open in this process."""
        with self._lock:
            return self._open.total()


class PageReads:
    """The JSON row pages this process reads at once: at most `limit`."""

    def __init__(self, limit: int = PAGE_READS_PER_INSTANCE) -> None:
        self.limit = limit
        self._slots = threading.BoundedSemaphore(limit)

    @contextmanager
    def holding(self) -> Generator[bool]:
        """Take a read for the block. Yields `False`, and takes nothing, when `limit` are
        open."""
        admitted = self._slots.acquire(blocking=False)
        try:
            yield admitted
        finally:
            if admitted:
                self._slots.release()


@dataclass(frozen=True, kw_only=True)
class DatasetsRuntime:
    """What the routes read. `definition_deps` is called inside `request_scope`, under the
    bound release. `build_rule` is the build-rule revision in the join key."""

    store: DatasetStore
    job_store: LiveJobStore
    definition_deps: Callable[[], DefinitionDeps]
    build_services: BuildServices
    files: VersionFiles
    task_client: TaskClient
    request_scope: Callable[[], AbstractContextManager[object]]
    settings: DatasetsBuildSettings
    principals: Principals
    verify_record: Callable[..., Verification] | None = None
    enrichment: EnrichmentLookup | None = None
    build_rule: str = V2_BUILD_RULE
    slots: InlineSlots = field(default_factory=InlineSlots)
    waits: OpenWaits = field(default_factory=OpenWaits)
    seat_waits: OpenWaits = field(
        default_factory=lambda: OpenWaits(instance_limit=SEAT_WAITS_PER_SEAT * instance_vcpus())
    )
    page_reads: PageReads = field(default_factory=PageReads)
    # A large version's rows take a processor for up to 3 s to sort (`datasets.newest_page`).
    large_sorts: PageReads = field(default_factory=lambda: PageReads(2))
    sorting_turn: threading.Lock = field(default_factory=threading.Lock)
    column_streams: OpenWaits = field(
        default_factory=lambda: OpenWaits(COLUMN_STREAMS_PER_CALLER, COLUMN_STREAMS_PER_INSTANCE)
    )
    column_turn: asyncio.Lock = field(default_factory=asyncio.Lock)
    buckets: MinuteBuckets = field(default_factory=MinuteBuckets)

    def caller_of(self, request: Request) -> V2Caller:
        return v2_caller(request, principals=self.principals, caller=self.settings.caller)

    def address_of(self, request: Request) -> V2Caller:
        return address_caller(
            request, self.settings.caller, grants=self.principals.parse(request).grants
        )

    def ledger(self) -> SpendLedger:
        """The daily counts over this runtime's store."""
        return SpendLedger(store=self.store, settings=SpendSettings())

    def pin_allowances(self) -> LiveAllowanceLedger:
        """The daily pin limits and budgets over this runtime's store."""
        return LiveAllowanceLedger(store=self.store, limits=allowance_limits(self.settings))

    @property
    def admission(self) -> Admission:
        """The admission of routes 5, 8 and 11 over this runtime's callers, buckets and store."""
        return Admission(
            caller_of=self.caller_of,
            address_of=self.address_of,
            buckets=self.buckets,
            ledger=self.ledger,
        )


class _IdleSettings(BaseSettings):
    """The settings `idle_settings` reads. Only `1` and `true` turn one on."""

    model_config = SettingsConfigDict(env_prefix="DFO_")

    v2_component_writes: bool = False
    v2_live_slot_pass: bool = False
    v2_keeping: bool = False

    @field_validator("v2_component_writes", "v2_live_slot_pass", "v2_keeping", mode="before")
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=frozenset({"1", "true"}), strip=True)(value)


def idle_settings(*, components_mounted: bool) -> list[str]:
    """The settings of a service process that are on and do nothing, each with the setting it
    needs: `DFO_V2_COMPONENT_WRITES` without the components group mounted
    (`DFO_V2_MOUNT_COMPONENTS`), and `DFO_V2_LIVE_SLOT_PASS` without `DFO_V2_KEEPING`."""
    settings = _IdleSettings()
    idle = []
    if settings.v2_component_writes and not components_mounted:
        idle.append("DFO_V2_COMPONENT_WRITES is on without DFO_V2_MOUNT_COMPONENTS")
    if settings.v2_live_slot_pass and not settings.v2_keeping:
        idle.append("DFO_V2_LIVE_SLOT_PASS is on without DFO_V2_KEEPING")
    return idle


def refuse_idle_settings(*, components_mounted: bool) -> None:
    """Refuse to start a service process with a setting that does nothing (`idle_settings`).

    Raises:
        RuntimeError: a setting is on and does nothing, naming each.
    """
    if idle := idle_settings(components_mounted=components_mounted):
        raise RuntimeError("; ".join(idle))


class RuntimeNotStarted(Exception):
    """A route read the runtime before the `/v2` app's lifespan set it."""


class RuntimeCell:
    """The runtime of one `/v2` app, set for its lifespan, and the per-minute buckets every group
    of the app takes from (`buckets`), so a caller has one bucket of a class for all of them."""

    def __init__(self, runtime: DatasetsRuntime | None = None) -> None:
        self._runtime = runtime
        self.buckets = runtime.buckets if isinstance(runtime, DatasetsRuntime) else MinuteBuckets()

    @property
    def is_set(self) -> bool:
        return self._runtime is not None

    def get(self) -> DatasetsRuntime:
        if self._runtime is None:
            raise RuntimeNotStarted("the /v2 datasets runtime is read before its lifespan")
        return self._runtime

    def set(self, runtime: DatasetsRuntime | None) -> None:
        self._runtime = runtime


class _GcsVersionFiles:
    def __init__(self, *, artifact_store: object) -> None:
        from dfo_apis.stores.artifacts.store import LiveArtifactStore

        assert isinstance(artifact_store, LiveArtifactStore)
        self._store = artifact_store
        # One thread for each of the 40 threads of the shared pool the routes run on, so a request
        # waits for one only while signatures of missing objects, which no request awaits, run.
        self._signers = ThreadPoolExecutor(
            max_workers=SIGNINGS_PER_INSTANCE, thread_name_prefix="v2-sign"
        )

    def signed_url(
        self,
        tier: StorageTier,
        object_name: str,
        *,
        sha256: str,
        content_type: str,
        filename: str,
        method: SignedMethod = "GET",
    ) -> str:
        """The link is signed on another thread while this one reads the object's existence. A
        missing object raises without waiting for the signature, whose result is dropped."""
        named = self._store.named_objects(tier)
        signing = self._signers.submit(
            copy_context().run,
            self._store.signed_location_url,
            f"sha256:{sha256}",
            tier=tier,
            bucket=named.bucket,
            object_name=object_name,
            ttl=SIGNED_URL_TTL,
            response_type=content_type,
            response_disposition=f'attachment; filename="{filename}"',
            method=method,
        )
        if not named.exists(object_name):
            raise ObjectMissing(bucket=named.bucket, object_name=object_name)
        return signing.result()

    def open(
        self, tier: StorageTier, object_name: str, size: int | None = None
    ) -> AbstractContextManager[BinaryIO]:
        return self._store.named_objects(tier).open_reader(object_name, size=size)


@asynccontextmanager
async def open_live_runtime(cell: RuntimeCell, *, datasets: object) -> AsyncGenerator[None]:
    """Set `cell` to the runtime built from the Datasets surface's dependency cell `datasets`
    (`dfo_apis.datasets.execution.deps.DepsCell`) for the block, over a borrow of the shared
    dataset-store pool. Call it inside the composed app's lifespan, after the Datasets
    surface's has set its `Deps`. It keeps the process's catalogue and graph release services
    for the block, taken in a worker thread since a first take loads them, and gives both back
    on exit. It logs every `datasets.held_id` digest other than the
    packaged rules' (`held_digests.report_stale_holds`) before serving."""
    from dfo_apis.datasets.execution.definition import definition_deps
    from dfo_apis.datasets.execution.deps import DepsCell
    from dfo_apis.datasets.execution.verify import verify_record
    from dfo_apis.stores.artifacts.store import LiveArtifactStore
    from dfo_apis.stores.artifacts.store import Tier as StorageTier
    from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
    from dfo_apis.stores.database.store import LiveDatasetStore
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from dfo_data_tools.indexes.binding.release import bound_served_release
    from dfo_data_tools.indexes.origin_catalogue.serving.service import (
        get_catalogue_service,
        release_catalogue_service,
    )
    from dfo_data_tools.release.serving.service import (
        get_release_service,
        release_release_service,
    )

    assert isinstance(datasets, DepsCell)
    bundle = datasets.bundle()
    artifact_store = bundle.artifact_store
    if not isinstance(artifact_store, LiveArtifactStore):
        raise TypeError("the /v2 datasets routes need the live artefact store")
    objects = artifact_store.named_objects(StorageTier.working)
    with ExitStack() as held:
        catalogue = await asyncio.to_thread(get_catalogue_service)
        held.callback(release_catalogue_service, catalogue)
        release = await asyncio.to_thread(get_release_service)
        held.callback(release_release_service, release)
        store = LiveDatasetStore(connections=shared_pool())
        held.callback(close_shared_pool)
        await asyncio.to_thread(_report_stale_holds, store)
        held.callback(cell.set, None)

        @contextmanager
        def request_scope() -> Generator[None]:
            with bound_catalogue(catalogue.snapshot()), bound_served_release(release):
                yield

        job_store = LiveJobStore(store=store, settings=bundle.settings)
        task_client = bundle.task_client
        cell.set(
            DatasetsRuntime(
                store=store,
                job_store=job_store,
                definition_deps=lambda: definition_deps(datasets.get(), deadline=None),
                build_services=BuildServices(
                    store=store,
                    objects=objects,
                    reads={
                        StorageTier.working: objects,
                        StorageTier.pinned: artifact_store.named_objects(StorageTier.pinned),
                    },
                    copies=artifact_store.named_copies(
                        source=StorageTier.working, target=StorageTier.pinned
                    ),
                    dispatch=partial(
                        dispatch_job_if_due, job_store=job_store, task_client=task_client
                    ),
                ),
                files=_GcsVersionFiles(artifact_store=artifact_store),
                task_client=bundle.task_client,
                request_scope=request_scope,
                verify_record=lambda **kw: verify_record(current=datasets.get(), **kw),
                settings=bundle.settings,
                principals=Principals.resolve(settings=bundle.settings),
                enrichment=bundle.enrichment,
                buckets=cell.buckets,
            )
        )
        yield


def _report_stale_holds(store: DatasetStore) -> None:
    """`report_stale_holds` over `store`, logging any failure to read and going on: the
    check names stale records and refuses nothing at startup."""
    try:
        report_stale_holds(store)
    except Exception as exc:  # a startup report: no failure to read stops the service
        emit(
            "datasets_held_digests_unchecked",
            severity="WARNING",
            error=f"{type(exc).__name__}: {exc}",
        )


__all__ = [
    "OPEN_WAITS_PER_CALLER",
    "OPEN_WAITS_PER_INSTANCE",
    "PAGE_READS_PER_INSTANCE",
    "SEAT_WAITS_PER_SEAT",
    "SIGNED_URL_TTL",
    "DatasetsRuntime",
    "InlineSlots",
    "OpenWaits",
    "PageReads",
    "RuntimeCell",
    "RuntimeNotStarted",
    "VersionFiles",
    "idle_settings",
    "instance_vcpus",
    "open_live_runtime",
    "refuse_idle_settings",
]
