"""Builds and publishes the search catalogue: `python -m search.catalogue.job`.

A run whose build key is already published or recently refused does nothing. A lease lets one run
build at a time, and a later run waits for it, so every run ends with the inputs its pointers name
published, refused or built by a later run. Runs are ordered by process start, read from the task's
clock. An old-image execution that starts after the deploy's run can still publish the old commit's
build, which the next run replaces. A run that still fails in the engine after a retry publishes
nothing and records no refusal. Fewer than `FLOOR` passing lines records a refusal and leaves the
last build serving.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from dfo_apis.search.models.request import ResolveRequest
from dfo_apis.search.models.response import ResolveResponse
from dfo_apis.search.runtime.clients.spend import unmetered
from dfo_apis.stores.specs.issued import IdentityVersion, admitting
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import (
    URI_ENV_VAR,
    ReleaseNotBound,
    bound_served_release,
    release_uri,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    CatalogueArtifactError as OriginArtifactError,
)
from dfo_data_tools.indexes.origin_catalogue.serving.artifact_tables import (
    read_published_pointer as read_origin_pointer,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueSettings
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot, get_coverage_service
from dfo_data_tools.platform.publication.jobs import (
    AliasOnlySettings,
    Lease,
    acquire_lease,
    emit,
    new_build_id,
    release_lease,
)
from dfo_data_tools.platform.publication.uri import ArtifactUriError
from dfo_data_tools.platform.runtime.build import build_commit
from search.catalogue.artifact import (
    FORMAT_VERSION,
    BuildInputs,
    CatalogueArtifact,
    CatalogueArtifactError,
    CatalogueExample,
    CataloguePlace,
    CataloguePointer,
    CatalogueRefusal,
    build_key,
    format_root,
    load_build,
    prune,
    publish,
    read_pointer,
    read_refusal,
    record_refusal,
)
from search.catalogue.check import INFRA_FAILURES, Resolve, check_example, check_places
from search.catalogue.counts import catalogue_counts
from search.catalogue.examples import Example, ExamplesError, ExampleSet, load_examples
from search.catalogue.presence import PresenceRefusal, example_places

if TYPE_CHECKING:
    from dfo_data_tools.release.serving.service import ReleaseService

logger = logging.getLogger(__name__)

IDENTITY_VERSION: Final = 2
"""The identity version the run's searches issue, as `/v2` answers do."""

FLOOR: Final[int] = 5
_MAX_RUN_SECONDS: Final[float] = 1800.0
"""The job's task timeout and the pruning grace period."""

LEASE_TTL_SECONDS: Final[float] = 600.0
"""A run drops its build if its lease lapsed, so a lease must outlast a build, which takes 80 to 95
seconds after loading.
"""

_LEASE_POLL_SECONDS: Final[float] = 15.0
_PUBLISH_MARGIN_SECONDS: Final[float] = 30.0
"""So the pointer write lands before another run can reclaim the lease and read the pointer."""

LEASE_WAIT_SECONDS: Final[float] = LEASE_TTL_SECONDS + _LEASE_POLL_SECONDS
"""One lease and one poll, so a dead holder's lease lapses within the wait."""

REFUSAL_RETRY_SECONDS: Final[float] = 6 * 3600.0
"""A refusal expires because an engine or graph outage can refuse inputs that would pass."""


class CatalogueFloorError(Exception):
    """Fewer than `FLOOR` lines passed, so nothing was published."""


class CatalogueEngineError(Exception):
    """A check run failed in the engine after its retry, so nothing was published or recorded."""


class ReleaseUnavailable(Exception):
    """The run has no graph release to bind. `reason` names why."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


class JobSettings(AliasOnlySettings):
    """Job settings from the environment. Each field's `alias` is the only
    variable read; construct by field name to override one."""

    model_config = SettingsConfigDict(frozen=True)

    artifact_uri: str = Field(min_length=1, alias="SEARCH_CATALOGUE_URI")
    origin_catalogue_uri: str = Field(min_length=1, alias="ORIGIN_CATALOGUE_URI")
    max_concurrency: int = Field(default=4, ge=1, alias="SEARCH_CATALOGUE_MAX_CONCURRENCY")


class CoverageSource(Protocol):
    def snapshot(self) -> CoverageSnapshot: ...


type PlaceNames = Callable[[Sequence[str]], Mapping[str, str]]
"""Names by place dcid, leaving out places the graph names nothing for."""


async def run(
    settings: JobSettings,
    *,
    examples: ExampleSet,
    catalogue: CatalogueSnapshot,
    coverage: CoverageSource,
    resolve: Resolve,
    place_names: PlaceNames,
    commit: str,
    identity_version: IdentityVersion,
    version: str,
    started_at: datetime,
    lease: Lease,
    clock: Callable[[], float] = time.time,
) -> None:
    """Run one build with an acquired `lease`. The caller binds `catalogue` for `resolve` to read.

    Raises `CatalogueFloorError` or `CatalogueEngineError`.
    """
    await _build(
        settings,
        examples=examples,
        catalogue=catalogue,
        coverage=coverage,
        resolve=resolve,
        place_names=place_names,
        commit=commit,
        identity_version=identity_version,
        version=version,
        started_at=started_at,
        lease=lease,
        clock=clock,
    )
    _heartbeat(settings, clock=clock)


def nothing_to_build(
    settings: JobSettings,
    *,
    inputs: BuildInputs,
    identity_version: IdentityVersion,
    clock: Callable[[], float] = time.time,
) -> bool:
    """Whether the published build has the key of `inputs`, or it was refused recently.

    Logs the no-op and heartbeat when so.
    """
    published, _ = read_pointer(settings.artifact_uri)
    key = build_key(inputs, identity_version=identity_version)
    if not _settled(settings, key, published=published, clock=clock):
        return False
    _heartbeat(settings, clock=clock)
    return True


def _settled(
    settings: JobSettings,
    key: str,
    *,
    published: CataloguePointer | None,
    clock: Callable[[], float],
) -> bool:
    if published is not None and published.key == key:
        emit(
            "search_catalogue_job_noop",
            key=key,
            catalogue_version=published.catalogue_version,
        )
    else:
        refusal = _refusal_of(settings, key, clock=clock)
        if refusal is None:
            return False
        emit(
            "search_catalogue_job_still_refused",
            severity="WARNING",
            key=key,
            refused_at=refusal.refused_at.isoformat(),
            passed=refusal.passed,
        )
    _prune(settings, clock)
    return True


def _refusal_of(
    settings: JobSettings, key: str, *, clock: Callable[[], float]
) -> CatalogueRefusal | None:
    refusal = read_refusal(settings.artifact_uri)
    if (
        refusal is None
        or refusal.key != key
        or clock() - refusal.refused_at.timestamp() >= REFUSAL_RETRY_SECONDS
    ):
        return None
    return refusal


def _take_lease(
    root: str,
    *,
    version: str,
    key: str | None,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> tuple[Lease | None, bool]:
    """`(None, True)` when another run's lease blocked for all of `LEASE_WAIT_SECONDS`."""
    lease = acquire_lease(root, build_id=version, ttl_seconds=LEASE_TTL_SECONDS, now=clock)
    if lease is not None:
        return lease, False
    emit("search_catalogue_job_waiting", key=key, wait_seconds=LEASE_WAIT_SECONDS)
    started = clock()
    while clock() - started < LEASE_WAIT_SECONDS:
        sleep(_LEASE_POLL_SECONDS)
        lease = acquire_lease(root, build_id=version, ttl_seconds=LEASE_TTL_SECONDS, now=clock)
        if lease is not None:
            return lease, True
    emit("search_catalogue_job_skipped", severity="WARNING", reason="lease_wait_exhausted", key=key)
    return None, True


def _skip_reason(
    settings: JobSettings,
    *,
    started_at: datetime,
    waited: bool,
    examples: ExampleSet,
    commit: str,
    identity_version: IdentityVersion,
    clock: Callable[[], float],
) -> str | None:
    published, _ = read_pointer(settings.artifact_uri)
    if published is not None and published.started_at > started_at:
        return "superseded"
    if not waited:
        return None
    pointed = _pointer_inputs(settings, examples=examples, commit=commit)
    if pointed is None:
        return None
    key = build_key(pointed, identity_version=identity_version)
    if (published is not None and published.key == key) or _refusal_of(settings, key, clock=clock):
        return "settled_while_waiting"
    return None


async def _build(
    settings: JobSettings,
    *,
    examples: ExampleSet,
    catalogue: CatalogueSnapshot,
    coverage: CoverageSource,
    resolve: Resolve,
    place_names: PlaceNames,
    commit: str,
    identity_version: IdentityVersion,
    version: str,
    started_at: datetime,
    lease: Lease,
    clock: Callable[[], float],
) -> None:
    covered = coverage.snapshot()
    inputs = BuildInputs(
        origin_catalogue_build_id=catalogue.build_id,
        coverage_build_id=covered.manifest.build_id,
        build_commit=commit,
        examples_digest=examples.digest,
        un_system_enabled=catalogue.un_system_enabled,
    )
    key = build_key(inputs, identity_version=identity_version)
    published, generation = read_pointer(settings.artifact_uri)
    if _settled(settings, key, published=published, clock=clock):
        return

    started = time.monotonic()
    artifact = await _assemble(
        settings,
        examples=examples,
        catalogue=catalogue,
        covered=covered,
        resolve=resolve,
        place_names=place_names,
        version=version,
        started_at=started_at,
        key=key,
        inputs=inputs,
        clock=clock,
    )
    # Includes catalogue loading.
    leased_seconds = round(clock() - (lease.expires_at - LEASE_TTL_SECONDS), 1)
    # A run whose lease lapsed may share the format root with the run that reclaimed it.
    if clock() >= lease.expires_at - _PUBLISH_MARGIN_SECONDS:
        emit(
            "search_catalogue_job_skipped",
            severity="WARNING",
            reason="lease_lost",
            key=key,
            leased_seconds=leased_seconds,
        )
        return
    if not publish(settings.artifact_uri, artifact, expected_generation=generation):
        emit("search_catalogue_job_lost_publish_race", key=key, catalogue_version=version)
        return
    emit(
        "search_catalogue_job_published",
        format_version=FORMAT_VERSION,
        key=key,
        catalogue_version=version,
        inputs=inputs.model_dump(),
        examples=[example.id for example in artifact.examples],
        counts=artifact.counts.model_dump(),
        build_seconds=round(time.monotonic() - started, 1),
        leased_seconds=leased_seconds,
    )
    _prune(settings, clock)


async def _assemble(
    settings: JobSettings,
    *,
    examples: ExampleSet,
    catalogue: CatalogueSnapshot,
    covered: CoverageSnapshot,
    resolve: Resolve,
    place_names: PlaceNames,
    version: str,
    started_at: datetime,
    key: str,
    inputs: BuildInputs,
    clock: Callable[[], float],
) -> CatalogueArtifact:
    presence: dict[int, frozenset[str]] = {}
    for example in examples.examples:
        try:
            presence[example.id] = example_places(
                example, catalogue=catalogue, coverage=covered.index
            )
        except PresenceRefusal as refusal:
            _drop(example, reason=refusal.reason, detail=refusal.detail)

    index = get_index()
    counted = catalogue_counts(
        catalogue=catalogue,
        coverage=covered.index,
        datasets=index.datasets,
        parties=index.parties,
    )
    names = place_names(sorted(counted.places))

    bounded = _bounded(resolve, limit=settings.max_concurrency)
    candidates = [example for example in examples.examples if example.id in presence]
    results = await asyncio.gather(
        *(
            check_example(
                example,
                places=check_places(example, presence[example.id]),
                names=names,
                resolve=bounded,
            )
            for example in candidates
        )
    )
    engine_failures = [
        {"example_id": example.id, **asdict(failure)}
        for example, failures in zip(candidates, results, strict=True)
        for failure in failures
        if failure.reason in INFRA_FAILURES
    ]
    if engine_failures:
        emit(
            "search_catalogue_job_failed",
            severity="ERROR",
            error="check runs failed in the engine after a retry",
            key=key,
            failures=engine_failures,
        )
        raise CatalogueEngineError(
            f"{len(engine_failures)} check run(s) failed in the engine after a retry"
        )

    passed: list[Example] = []
    for example, failures in zip(candidates, results, strict=True):
        if failures:
            _drop(
                example,
                reason="check_failed",
                failures=[asdict(failure) for failure in failures],
            )
        else:
            passed.append(example)

    if len(passed) < FLOOR:
        refusal = CatalogueRefusal(
            key=key,
            refused_at=datetime.fromtimestamp(clock(), UTC),
            passed=[example.id for example in passed],
        )
        emit(
            "search_catalogue_job_refused",
            severity="ERROR",
            key=key,
            passed=refusal.passed,
            floor=FLOOR,
        )
        record_refusal(settings.artifact_uri, refusal)
        raise CatalogueFloorError(f"{len(passed)} line(s) passed, under the floor of {FLOOR}")

    return CatalogueArtifact(
        catalogue_version=version,
        key=key,
        started_at=started_at,
        built_at=datetime.fromtimestamp(clock(), UTC),
        inputs=inputs,
        counts=counted.counts,
        provenances=counted.provenances,
        examples=[
            CatalogueExample(
                id=example.id,
                text=example.text(names[example.place]),
                template=example.template,
                stat_var=example.stat_var,
                place=example.place,
            )
            for example in passed
        ],
        places={
            country: CataloguePlace(
                name=names.get(country),
                counts=place_counts,
                examples=[example.id for example in passed if country in presence[example.id]]
                if country in names
                else [],
            )
            for country, place_counts in counted.places.items()
        },
    )


def _drop(example: Example, *, reason: str, **fields: object) -> None:
    emit(
        "search_catalogue_line_dropped",
        severity="WARNING",
        example_id=example.id,
        template=example.template,
        stat_var=example.stat_var,
        reason=reason,
        **fields,
    )


def _bounded(resolve: Resolve, *, limit: int) -> Resolve:
    gate = asyncio.Semaphore(limit)

    async def bounded(request: ResolveRequest) -> ResolveResponse:
        async with gate:
            return await resolve(request)

    return bounded


def _prune(settings: JobSettings, clock: Callable[[], float]) -> None:
    pruned = prune(settings.artifact_uri, grace_seconds=_MAX_RUN_SECONDS, now=clock)
    if pruned:
        emit("search_catalogue_job_pruned", builds=list(pruned))


def _heartbeat(settings: JobSettings, *, clock: Callable[[], float]) -> None:
    published, _ = read_pointer(settings.artifact_uri)
    if published is None:
        emit(
            "search_catalogue_job_heartbeat",
            catalogue_version=None,
            built_at=None,
            age_seconds=None,
        )
        return
    try:
        built_at = load_build(settings.artifact_uri, published.catalogue_version).built_at
    except CatalogueArtifactError as exc:
        emit(
            "search_catalogue_job_heartbeat",
            severity="WARNING",
            catalogue_version=published.catalogue_version,
            built_at=None,
            age_seconds=None,
            error=str(exc),
        )
        return
    emit(
        "search_catalogue_job_heartbeat",
        catalogue_version=published.catalogue_version,
        built_at=built_at.isoformat(),
        age_seconds=round(clock() - built_at.timestamp(), 1),
    )


def _pointer_inputs(
    settings: JobSettings, *, examples: ExampleSet, commit: str
) -> BuildInputs | None:
    """The build inputs the two pointers name, or None for a missing or malformed origin pointer.

    The release pointer is read first, so a run with no release raises `ReleaseUnavailable` whatever
    the origin pointer says. The loaded catalogue and bound release decide the key a build records;
    these only let an unchanged run skip loading them.
    """
    served = pointed_release_id()
    origin = read_origin_pointer(settings.origin_catalogue_uri)
    if origin is None:
        return None
    return BuildInputs(
        origin_catalogue_build_id=origin.build_id,
        coverage_build_id=served,
        build_commit=commit,
        examples_digest=examples.digest,
        un_system_enabled=CatalogueSettings().un_system_enabled,
    )


def pointed_release_id() -> str:
    """Reads the pointer alone, so an unchanged run opens no release.

    Raises `ReleaseUnavailable` when the variable is blank or no release is published.
    """
    uri = release_uri()
    if uri is None:
        raise ReleaseUnavailable("release_uri_missing", f"{URI_ENV_VAR} is not set")
    # The module imports NumPy and pyarrow, which only this path needs.
    from dfo_data_tools.release.format import read_pointer as read_release_pointer

    pointer = read_release_pointer(uri)
    if pointer is None:
        raise ReleaseUnavailable("no_release", f"no release pointer under {uri!r}")
    return pointer.release_id


def _release_service() -> ReleaseService:
    """Raises `ReleaseUnavailable` with the reason when there is no usable release."""
    # The modules import NumPy and pyarrow, which an unchanged run never needs.
    from dfo_data_tools.release.serving.service import ReleaseUriMissingError, get_release_service
    from dfo_data_tools.release.serving.views import ViewRefused

    try:
        return get_release_service()
    except ReleaseUriMissingError as exc:
        raise ReleaseUnavailable("release_uri_missing", str(exc)) from exc
    except FileNotFoundError as exc:
        raise ReleaseUnavailable("no_release", str(exc)) from exc
    except ViewRefused as exc:
        raise ReleaseUnavailable("views_refused", str(exc)) from exc


def _load_origin_catalogue(settings: JobSettings) -> CatalogueSnapshot:
    """Loaded under the serving surfaces' settings, so the engine admits what users' requests admit."""
    env = CatalogueSettings()
    return load_catalogue(
        settings.origin_catalogue_uri,
        max_resident_bytes=env.max_resident_bytes,
        un_system_enabled=env.un_system_enabled,
    )


@contextmanager
def _live_engine() -> Generator[tuple[Resolve, PlaceNames]]:
    # The engine's imports are heavy and only a live run needs them.
    from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
    from dfo_apis.search.retrieval.clients.materialise_bridge import build_materialise_sdmx_client
    from dfo_apis.search.retrieval.clients.sdmx import LiveSdmxClient
    from dfo_apis.search.runtime.answer_profile import V2, answering
    from dfo_apis.search.runtime.config import settings as engine_settings
    from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
    from dfo_data_tools.indexes.entity_resolution.shared import acquire_shared, release_shared
    from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
    from search.engine.core import resolve_async

    # `check.judge` reads the preview, which `/v2` leaves out of an answer with several indicators.
    profile = replace(V2, unshown_left_out=False)

    with ExitStack() as stack:
        shared = acquire_shared()
        stack.callback(release_shared, shared)
        graph = stack.enter_context(LiveGraphClient.from_search_settings(engine_settings()))
        sdmx = LiveSdmxClient()
        stack.callback(sdmx.close)
        materialise_sdmx = build_materialise_sdmx_client()
        stack.callback(materialise_sdmx.close)
        resolver = EntityResolver(graph=graph, shared=shared, code_index=get_index)
        rate_cache = RateTableCache()

        async def resolve(request: ResolveRequest) -> ResolveResponse:
            with admitting(IDENTITY_VERSION), answering(profile):
                return await resolve_async(
                    request,
                    identity_version=IDENTITY_VERSION,
                    graph=graph,
                    resolver=resolver,
                    sdmx=sdmx,
                    materialise_graph=graph,
                    materialise_sdmx=materialise_sdmx,
                    rate_cache=rate_cache,
                )

        def place_names(dcids: Sequence[str]) -> Mapping[str, str]:
            return graph.node_labels_batch(list(dcids))

        yield resolve, place_names


def main(
    argv: Sequence[str] | None = None,
    *,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    argparse.ArgumentParser(prog="python -m search.catalogue.job").parse_args(argv)
    started_at = datetime.fromtimestamp(clock(), UTC)
    version = new_build_id()
    logging.basicConfig(level=logging.INFO)
    settings = JobSettings()
    commit = build_commit()
    try:
        examples = load_examples()
        pointed = _pointer_inputs(settings, examples=examples, commit=commit)
        if pointed is not None and nothing_to_build(
            settings, inputs=pointed, identity_version=IDENTITY_VERSION, clock=clock
        ):
            return 0
        root = format_root(settings.artifact_uri)
        lease, waited = _take_lease(
            root,
            version=version,
            key=build_key(pointed, identity_version=IDENTITY_VERSION)
            if pointed is not None
            else None,
            clock=clock,
            sleep=sleep,
        )
        if lease is None:
            _heartbeat(settings, clock=clock)
            return 0
        try:
            reason = _skip_reason(
                settings,
                started_at=started_at,
                waited=waited,
                examples=examples,
                commit=commit,
                identity_version=IDENTITY_VERSION,
                clock=clock,
            )
            if reason is not None:
                emit(
                    "search_catalogue_job_skipped", reason=reason, started_at=started_at.isoformat()
                )
                _heartbeat(settings, clock=clock)
                return 0
            catalogue = _load_origin_catalogue(settings)
            # Bind the release before building the engine, whose construction reads the code index.
            with (
                bound_served_release(_release_service()),
                _live_engine() as (resolve, place_names),
                bound_catalogue(catalogue),
                unmetered(),
            ):
                asyncio.run(
                    run(
                        settings,
                        examples=examples,
                        catalogue=catalogue,
                        coverage=get_coverage_service(),
                        resolve=resolve,
                        place_names=place_names,
                        commit=commit,
                        identity_version=IDENTITY_VERSION,
                        version=version,
                        started_at=started_at,
                        lease=lease,
                        clock=clock,
                    ),
                    loop_factory=asyncio.SelectorEventLoop,
                )
        finally:
            if not release_lease(root, lease):
                logger.warning("search catalogue: lease for %s lapsed before release", version)
    except CatalogueFloorError as exc:
        logger.error("search catalogue job refused: %s", exc)
        return 1
    except CatalogueEngineError as exc:
        logger.error("search catalogue job failed: %s", exc)
        return 1
    except ReleaseUnavailable as exc:
        emit("search_catalogue_job_failed", severity="ERROR", reason=exc.reason, error=str(exc))
        logger.error("search catalogue job failed: %s", exc)
        return 1
    except (
        ArtifactUriError,
        CatalogueArtifactError,
        ExamplesError,
        GraphReadError,
        OriginArtifactError,
        ReleaseNotBound,
    ) as exc:
        emit("search_catalogue_job_failed", severity="ERROR", error=str(exc))
        logger.error("search catalogue job failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "FLOOR",
    "LEASE_WAIT_SECONDS",
    "REFUSAL_RETRY_SECONDS",
    "CatalogueEngineError",
    "CatalogueFloorError",
    "CoverageSource",
    "JobSettings",
    "PlaceNames",
    "ReleaseUnavailable",
    "main",
    "nothing_to_build",
    "pointed_release_id",
    "run",
]
