"""Process-wide resolvekit resolver, worker and pack cache shared across surfaces, and the group
registry and membership policy, which live for the whole process.

The resolver's `dfo_graph` pack has the entity records of a graph release (its `entities`
part). The shared resolver keeps one pack per part, and a request reads the pack of the release
bound to it (`SharedResolver.pack`). A release service builds the pack of each release before it
serves it (`follow_swaps`).

The registry and policy are read once from resolvekit's bundled geo modules
(`GEO_MODULE_IDS`), through a resolver opened for the read and closed after it, and kept for
the life of the process. A caller that has no shared resolver (a rendered sentence, an
options read, a resubmit, a surface built with an injected resolver) reads them without
building or closing one, and every shared resolver built in the process includes the same
snapshot."""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import shutil
import threading
import time
import weakref
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from resolvekit import Resolver
from resolvekit.core.api import RoutingMode
from resolvekit.core.module_registry import register_module

from dfo_data_tools.indexes.binding.release import bound_release_or_none, current_views
from dfo_data_tools.indexes.entity_resolution.group_wordings import (
    GroupWordings,
    build_group_wordings,
    load_query_aliases,
)
from dfo_data_tools.indexes.entity_resolution.pack import pack
from dfo_data_tools.indexes.entity_resolution.pack.entities import ReleaseEntities
from dfo_data_tools.indexes.entity_resolution.pack.groups import GroupRegistry, build_group_registry
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy
from dfo_data_tools.indexes.entity_resolution.pack.pack import PACKS_KEPT, AliasIndex
from dfo_data_tools.indexes.entity_resolution.pack.policy_build import (
    build_policy,
    with_region_places,
)
from dfo_data_tools.platform.runtime.singleton import RefCountedSingleton
from dfo_data_tools.platform.telemetry.cloud_logging import log_event

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.release.serving.service import Release, ReleaseService

GEO_MODULE_IDS: tuple[str, ...] = (
    "geo.countries",
    "geo.regions",
    "geo.continents",
    "geo.continental_unions",
)
"""Resolvekit's bundled geo modules, which hold every group's and region's membership."""

MODULE_IDS: tuple[str, ...] = (*GEO_MODULE_IDS, pack.MODULE_ID)

_CACHE_DIR_ENV = "RESOLVEKIT_CACHE_DIR"
_WORKER_PREFIX = "resolvekit"
_OFFLINE_ENV = "RESOLVEKIT_OFFLINE"

T = TypeVar("T")

logger = logging.getLogger(__name__)


class _ResolverEnv(BaseSettings):
    """Read the pack cache directory from the environment when `acquire_shared`
    receives no explicit path.
    """

    model_config = SettingsConfigDict()

    cache_dir: str | None = Field(default=None, alias=_CACHE_DIR_ENV)


@dataclass(frozen=True, slots=True)
class Memberships:
    """The group registry and the membership policy over it, immutable snapshots any thread
    can read."""

    groups: GroupRegistry
    policy: MembershipPolicy


def _build_memberships() -> Memberships:
    os.environ[_OFFLINE_ENV] = "1"
    resolver = Resolver.lite(
        module_ids=list(GEO_MODULE_IDS),
        routing_mode=RoutingMode.EXPLICIT,
        cache_size=0,
        warm=False,
    )
    # Resolvekit's stores are thread-affine, so the builders read on the thread that opened it.
    try:
        groups = build_group_registry(resolver)
        policy = build_policy(resolver, groups=groups)
        return Memberships(groups=with_region_places(groups, policy=policy), policy=policy)
    finally:
        resolver.close()


memberships: Memberships | None = None
_memberships_lock = threading.Lock()


def shared_memberships() -> Memberships:
    """The process's group registry and membership policy, read on the first call and kept
    for the life of the process."""
    global memberships
    with _memberships_lock:
        if memberships is None:
            memberships = _build_memberships()
        return memberships


def shared_membership_policy() -> MembershipPolicy:
    """The process's membership policy (`shared_memberships`), for any caller, including one
    that has no resolver: a resubmit, an options read, a rendered sentence."""
    return shared_memberships().policy


def listed_name(ref: str, *, index: CodeIndex) -> str | None:
    """The name that the process holds for `ref` without a graph read: that of its code or its party
    in `index`, else that of its group or region in the membership policy."""
    if (code := index.code_by_dcid(ref)) is not None:
        return code.label
    if (party := index.parties.get(ref)) is not None and party.label:
        return party.label
    policy = shared_membership_policy()
    return policy.get(ref).label if ref in policy else None


@dataclass(frozen=True, eq=False)
class ResolverPack:
    """The resolver over one `entities` part's `dfo_graph` pack and the geo modules, with the
    part's digest, the exact index of the pack's names and the wording aliases generated from
    every group's names. `groups` and `policy` are the process's (`shared_memberships`). A
    request reads the pack of the release bound to it (`SharedResolver.pack`) and hands it to the
    jobs it runs on the shared worker."""

    digest: str
    resolver: Resolver
    alias_index: AliasIndex
    group_wordings: GroupWordings
    pack_dir: Path

    @property
    def groups(self) -> GroupRegistry:
        return shared_memberships().groups

    @property
    def policy(self) -> MembershipPolicy:
        return shared_memberships().policy


class SharedResolver:
    """Composed resolvers with a dedicated single-worker executor and their pack cache
    directory: one `ResolverPack` per graph release `entities` part, so a request resolves names
    against the records of the release bound to it (`pack`). `groups` and `policy` are the
    process's (`shared_memberships`).

    The first pack has the records of the release bound when the resolver is built.
    `prepare` builds the pack of a release before a release service serves it
    (`follow_swaps`), so every request bound to a served release finds its pack built. A
    request bound to a release no service prepared builds that release's pack when it first
    asks, and waits for the build. It keeps `PACKS_KEPT` packs. An evicted pack's resolver
    closes once no request has the pack.

    Resolvekit's query cache requires serial calls. Use `acquire_shared` and `release_shared`
    for its reference-counted lifecycle."""

    def __init__(
        self, *, executor: ThreadPoolExecutor, cache_dir: Path, built: ResolverPack
    ) -> None:
        self.executor = executor
        self.cache_dir = cache_dir
        self._packs: dict[str, ResolverPack] = {built.digest: built}
        self._newest = built
        _close_when_dropped(built, executor)
        self._build_lock = threading.Lock()

    def pack(self) -> ResolverPack:
        """The pack of the bound release's entity records, built now when no release service
        prepared it, or the newest pack when no release is bound."""
        release = bound_release_or_none()
        if release is None:
            return self._newest
        entities = release.views.entities
        found = self._packs.get(entities.digest)
        if found is not None:
            return found
        log_event(
            logger,
            logging.WARNING,
            "entity_pack_built_on_request",
            entities_digest=entities.digest,
            release_id=release.release_id,
        )
        return self._ensure(entities, newest=False)

    def prepare(self, release: Release) -> None:
        """Build the pack of `release`'s entity records, unless it is built, and make it the
        newest. Raises what the build raises."""
        self._ensure(release.views.entities, newest=True)

    def _ensure(self, entities: ReleaseEntities, *, newest: bool) -> ResolverPack:
        with self._build_lock:
            found = self._packs.get(entities.digest)
            if found is None:
                found = _build_pack(
                    entities, executor=self.executor, source="before_serve" if newest else "request"
                )
                self._packs[entities.digest] = found
                _close_when_dropped(found, self.executor)
            if newest:
                self._newest = found
            # The newest pack and the one only asked for stay. The oldest of the rest go.
            while len(self._packs) > max(PACKS_KEPT, 2 if found is not self._newest else 1):
                oldest = next(
                    d for d, held in self._packs.items() if held not in (self._newest, found)
                )
                del self._packs[oldest]
            return found

    @property
    def resolver(self) -> Resolver:
        """The resolver of `pack`."""
        return self.pack().resolver

    @property
    def alias_index(self) -> AliasIndex:
        """The alias index of `pack`."""
        return self.pack().alias_index

    @property
    def group_wordings(self) -> GroupWordings:
        """The group wordings of `pack`."""
        return self.pack().group_wordings

    @property
    def groups(self) -> GroupRegistry:
        return shared_memberships().groups

    @property
    def policy(self) -> MembershipPolicy:
        return shared_memberships().policy

    def run(self, fn: Callable[..., T], *args: object) -> Future[T]:
        """Submit `fn(*args)` to the single worker and return its future."""
        return self.executor.submit(fn, *args)

    def close(self) -> None:
        # Drain queued and running jobs before closing the resolvers they use.
        self.executor.shutdown(wait=True)
        with self._build_lock:
            packs = list(self._packs.values())
        for held in packs:
            _discard(held.resolver, held.pack_dir)


def _close_when_dropped(held: ResolverPack, executor: ThreadPoolExecutor) -> None:
    """Close `held`'s resolver and delete its pack directory on the worker once nothing
    references the pack, after every job already queued. A closed worker does both on the
    collecting thread."""
    resolver, pack_dir = held.resolver, held.pack_dir

    def close() -> None:
        try:
            executor.submit(_discard, resolver, pack_dir)
        except RuntimeError:
            _discard(resolver, pack_dir)

    weakref.finalize(held, close)


def _discard(resolver: Resolver, pack_dir: Path) -> None:
    """Close `resolver`, then delete `pack_dir`, the pack directory it read."""
    resolver.close()
    shutil.rmtree(pack_dir, ignore_errors=True)


def follow_swaps(shared: SharedResolver, service: ReleaseService) -> Callable[[], None]:
    """Build the pack of each release `service` is about to serve before it serves it
    (`SharedResolver.prepare`, `ReleaseService.before_serve`). Returns the function that stops
    following."""
    return service.before_serve(shared.prepare)


def _resolve_cache_dir(cache_dir: Path | None) -> Path:
    if cache_dir is not None:
        return cache_dir
    env_value = _ResolverEnv().cache_dir
    if not env_value:
        raise RuntimeError(
            f"acquire_shared() needs a cache directory: pass cache_dir, or set "
            f"the {_CACHE_DIR_ENV} environment variable"
        )
    return Path(env_value)


cached_wordings: dict[tuple[str, str], GroupWordings] = {}
"""The last built wordings, keyed by `_wordings_key`. One entry bounds it. Builds run under the
singleton's lock or the resolver's follow lock, so builds do not race. The process's group
registry is fixed, so the key leaves it out."""


def wordings_key(entities: ReleaseEntities) -> tuple[str, str]:
    """What the wordings derive from: the pack (the entity records, named by their part's
    digest, and the packaged curated aliases) and the curated query aliases file."""
    digest = hashlib.sha256()
    for path in (pack.curated_path(), pack.query_aliases_path()):
        digest.update(path.read_bytes())
    return entities.digest, digest.hexdigest()


def _build_pack(
    entities: ReleaseEntities, *, executor: ThreadPoolExecutor, source: str
) -> ResolverPack:
    """The pack of `entities` and the curated aliases, a resolver over it and the geo modules,
    its alias index and the group wordings, built on `executor`'s worker. Logs
    `entity_pack_curated_unheld` at WARNING for curated aliases whose dcid `entities` lacks,
    which the pack leaves out. Logs `entity_pack_built` with the milliseconds of each step
    (`build_ms_by_step`) and the wall and process CPU seconds of the whole build, and what
    asked for it (`source`: `start`, `before_serve`, `request` or `gate`)."""
    wall_started, cpu_started = time.monotonic(), time.process_time()
    step_ms: dict[str, float] = {}
    step_started = time.perf_counter()

    def mark(step: str) -> None:
        nonlocal step_started
        now = time.perf_counter()
        step_ms[step] = round((now - step_started) * 1000, 1)
        step_started = now

    curated_aliases = pack.curated_aliases()
    if unheld := pack.dangling_curated(entities.records, curated_aliases):
        log_event(
            logger,
            logging.WARNING,
            "entity_pack_curated_unheld",
            entities_digest=entities.digest,
            dcids=unheld,
        )
    mark("curated_aliases")
    pack_dir = pack.build_pack(records=entities.records, curated=curated_aliases)
    mark("pack")
    try:
        alias_index = pack.build_alias_index(records=entities.records, curated=curated_aliases)
        mark("alias_index")
        pack.names_of(entities)
        mark("names")
        register_module(pack.MODULE_ID, pack_dir)
        resolver = Resolver.lite(
            module_ids=list(MODULE_IDS), routing_mode=RoutingMode.EXPLICIT, cache_size=0
        )
        mark("resolver")
    except BaseException:
        shutil.rmtree(pack_dir, ignore_errors=True)
        raise
    started = time.monotonic()
    key = wordings_key(entities)
    wordings_ms = 0.0
    queue_ms = 0.0
    try:
        group_wordings = cached_wordings.get(key)
        if group_wordings is None:
            build_wordings = functools.partial(
                build_group_wordings,
                resolver,
                alias_index,
                shared_memberships().groups,
                curated=load_query_aliases(),
                regions=tuple(
                    membership.entity_id
                    for membership in shared_memberships().policy
                    if membership.kind == "region"
                ),
            )

            submitted: float | None = None

            def build() -> GroupWordings:
                nonlocal wordings_ms, queue_ms
                build_started = time.perf_counter()
                if submitted is not None:
                    queue_ms = (build_started - submitted) * 1000
                try:
                    return build_wordings()
                finally:
                    wordings_ms = (time.perf_counter() - build_started) * 1000

            # The worker builds them, unless the build runs on the worker already. The queue
            # time spans submission to the worker's start, so an inline build has none.
            on_worker = threading.current_thread().name.startswith(_WORKER_PREFIX)
            if on_worker:
                group_wordings = build()
            else:
                submitted = time.perf_counter()
                group_wordings = executor.submit(build).result()
            cached_wordings.clear()
            cached_wordings[key] = group_wordings
    except BaseException:
        _discard(resolver, pack_dir)
        raise
    mark("group_wordings")
    step_ms["group_wordings"] = round(wordings_ms, 1)
    step_ms["group_wordings_queue"] = round(queue_ms, 1)
    logger.info(
        "group wordings ready in %.2f s: %d aliases, %d skipped, %d unnamed names",
        time.monotonic() - started,
        len(group_wordings.aliases),
        len(group_wordings.skipped),
        len(group_wordings.unnamed),
    )
    for unnamed in group_wordings.unnamed:
        logger.debug(
            "group wording left out %r of %s: %s", unnamed.name, unnamed.group, unnamed.reason
        )
    log_event(
        logger,
        logging.INFO,
        "entity_pack_built",
        entities_digest=entities.digest,
        source=source,
        build_seconds=round(time.monotonic() - wall_started, 3),
        build_cpu_seconds=round(time.process_time() - cpu_started, 3),
        build_ms_by_step=step_ms,
    )
    return ResolverPack(
        digest=entities.digest,
        resolver=resolver,
        alias_index=alias_index,
        group_wordings=group_wordings,
        pack_dir=pack_dir,
    )


def _prepare_process(cache_dir: Path | None) -> Path:
    """Read the memberships and point resolvekit at the cache directory, offline, as a pack
    build needs. Return the directory."""
    resolved = _resolve_cache_dir(cache_dir)
    # Read the memberships with the resolver, so no request is the one that reads them.
    shared_memberships()
    os.environ[_OFFLINE_ENV] = "1"
    # Resolvekit reads its bundled modules' composed store from here. Nothing is written to it.
    os.environ[_CACHE_DIR_ENV] = str(resolved)
    pack.warm_geo_forms()
    return resolved


class PackRefused(Exception):
    """The pack of a release's entity records, or the resolver over it, does not build."""


def check_pack(entities: ReleaseEntities, *, cache_dir: Path | None = None) -> None:
    """Build the pack of `entities`, its resolver, alias index and group wordings as a serving
    process builds them (`acquire_shared`, `SharedResolver.prepare`), then discard them, so the
    release gate refuses entity records serving cannot load. Raises `PackRefused` when the build
    fails, and `RuntimeError` when neither `cache_dir` nor `RESOLVEKIT_CACHE_DIR` names a cache
    directory."""
    _prepare_process(cache_dir)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_WORKER_PREFIX)
    try:
        built = _build_pack(entities, executor=executor, source="gate")
    except Exception as exc:
        raise PackRefused(
            f"the resolver pack of the entity records does not build: {exc!r}"
        ) from exc
    finally:
        executor.shutdown(wait=True)
    _discard(built.resolver, built.pack_dir)


def _build(cache_dir: Path | None) -> SharedResolver:
    resolved = _prepare_process(cache_dir)
    entities = current_views().entities
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=_WORKER_PREFIX)
    try:
        built = _build_pack(entities, executor=executor, source="start")
    except BaseException:
        executor.shutdown(wait=True)
        raise
    return SharedResolver(executor=executor, cache_dir=resolved, built=built)


singleton: RefCountedSingleton[SharedResolver] = RefCountedSingleton(
    build=_build, close=SharedResolver.close, label="resolver"
)


def acquire_shared(*, cache_dir: Path | None = None) -> SharedResolver:
    """Acquire the shared resolver, building it once and releasing it after the last user.

    The first acquire builds the `dfo_graph` pack from the bound release's entity records, so
    a release must be bound (`dfo_data_tools.indexes.binding.release`). Pass `cache_dir` or set
    `RESOLVEKIT_CACHE_DIR`. One is required."""
    return singleton.acquire(cache_dir)


def release_shared(shared: SharedResolver) -> None:
    """Release one reference. Close and discard the instance when the count reaches zero."""
    singleton.release(shared)
