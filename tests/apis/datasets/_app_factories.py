"""Build datasets API apps and dependencies for tests.
`make_app` uses the platform app factory; `mint_deps` supports unit tests that bypass HTTP.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.allowance import (
    AllowanceLedger,
    LiveAllowanceLedger,
    allowance_limits,
)
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.doors.computed.analysis import RunningAnalyses
from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.heads.mint_deps import MintDeps
from dfo_apis.datasets.serving.operations.store import NullOperationStore, OperationStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient, TaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import TaskCreates
from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.versions.storage.export_store import LiveExportStore
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.datasets.wire.records.versions import NullHeadWriter, NullVersionRecordWriter
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.specs.reader import SpecReader
from dfo_apis.stores.specs.registry import SpecRegistry
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.platform.web.app import create_app
from tests.apis.datasets._deps_doubles import Unwired, settings_with
from tests.apis.datasets._snapshot_doubles import offline_version_pair
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore


def offline_recipe_stores() -> dict[str, object]:
    """Return `datasets_surface`'s `recipe_store`, `export_store`, `version_lister` and
    `description_store` keywords over one empty SQLite-backed store, so the lifespan opens no
    pool.
    """
    store = FakeVersionRecordDatasetStore()
    return {
        "recipe_store": LiveRecipeStore(store=store),
        "export_store": LiveExportStore(store=store),
        "version_lister": LiveVersionLister(store=store),
        "description_store": LiveDescriptionStore(store=store),
    }


def offline_allowances(settings: DatasetsBuildSettings | None = None) -> LiveAllowanceLedger:
    """An allowance ledger over its own empty SQLite-backed store, with `settings`' limits
    (the environment's by default), so the lifespan opens no pool for it."""
    resolved = settings if settings is not None else DatasetsBuildSettings.from_env()
    return LiveAllowanceLedger(
        store=FakeVersionRecordDatasetStore(), limits=allowance_limits(resolved)
    )


def ledger_sized(builds: int) -> dict[str, int]:
    """`DatasetsBuildSettings` fields for a byte ledger whose outside callers may hold `builds`
    default build charges, beside the one build the Studio reserve keeps, with a store pool
    that serves every holder (`config.check_pool_covers_holders`)."""
    charge = DatasetsBuildSettings.model_fields["materialise_build_charge_bytes"].default
    sizes = {
        "materialise_budget_bytes": (builds + 1) * charge,
        "materialise_studio_reserve_bytes": charge,
    }
    # A build per charge of the budget, and the holder the ledger keeps for Studio.
    holders = builds + 2
    if holders * 2 + 2 > DatasetsBuildSettings.model_fields["store_pool_size"].default:
        sizes["store_pool_size"] = holders * 2 + 2
    return sizes


def make_app(
    *,
    registry: SpecRegistry,
    settings: DatasetsBuildSettings | None = None,
    work_max_concurrency: int | None = None,
    read_max_concurrency: int | None = None,
    materialise_builds: int | None = None,
    spec_reader: SpecReader | None = None,
    graph=None,
    sdmx=None,
    artifact_store=None,
    version_writer=None,
    head_writer=None,
    snapshot_reader=None,
    reference_writer=None,
    allowances: AllowanceLedger | None = None,
    pin_allowed_principals: frozenset[str] | None = None,
    publish_allowed_principals: frozenset[str] | None = None,
    recipe_store=None,
    export_store=None,
    version_lister=None,
    description_store=None,
    code_index=None,
    rate_cache: RateTableCache | None = None,
    coverage=None,
    operation_store: OperationStore | None = None,
    task_client: TaskClient | None = None,
    task_creates: TaskCreates | None = None,
    catalogue: CatalogueService | None = None,
    release=None,
    now: Clock | None = None,
    deps_cell: DepsCell | None = None,
    running_analyses: RunningAnalyses | None = None,
) -> FastAPI:
    """Compose an app from injected dependencies, with offline stand-ins for the rest, so its
    lifespan builds no live client and opens no pool.

    The head store, the operation store and other omitted writers are the null implementations,
    and the version writer and snapshot reader follow `offline_version_pair`. An omitted reader
    reads nothing until a write, and an omitted writer records what it writes into a fake
    reader. `task_client` defaults to `FakeTaskClient`, and `task_creates` to the pool the
    lifespan builds, which creates head checks' tasks after the read answers.
    `recipe_store` and `version_lister` default to `offline_recipe_stores()`. A recipe test
    injects both over the store its version writer shares. `export_store` defaults to one over
    the recipe store's store when both default, else over an empty SQLite-backed store. `description_store` defaults to one
    over an empty SQLite-backed store, and `allowances` to `offline_allowances` under the
    resolved settings. Every other omitted client is
    `Unwired`. Publish verification under the null writer raises `PublishRecordMissing` (500),
    so a successful publish test injects a writer sharing the snapshot reader's store.
    The concurrency keywords replace the matching `settings` fields, and `materialise_builds`
    sizes the byte ledger at that many build charges with no Studio reserve. The updated
    settings are validated again (`settings_with`), so settings the service refuses are refused
    here too. `catalogue` replaces the process-wide catalogue service the request scope binds,
    and `release` the process-wide release service.
    `deps_cell` and `running_analyses` are shared with a live share slot check (`dfo_apis.presentation.reads.newest_frames`) as `dfo_apis.app`
    shares them.
    """
    resolved = settings if settings is not None else DatasetsBuildSettings.from_env()
    sizes = {
        name: value
        for name, value in (
            ("work_max_concurrency", work_max_concurrency),
            ("read_max_concurrency", read_max_concurrency),
        )
        if value is not None
    }
    if materialise_builds is not None:
        sizes |= ledger_sized(materialise_builds)
    if sizes:
        resolved = settings_with(resolved, update=sizes)
    recipe_stores = (
        offline_recipe_stores()
        if recipe_store is None and version_lister is None
        else {"recipe_store": recipe_store, "version_lister": version_lister}
    )
    if export_store is not None or "export_store" not in recipe_stores:
        recipe_stores["export_store"] = (
            export_store
            if export_store is not None
            else LiveExportStore(store=FakeVersionRecordDatasetStore())
        )
    if description_store is not None or "description_store" not in recipe_stores:
        recipe_stores["description_store"] = (
            description_store
            if description_store is not None
            else LiveDescriptionStore(store=FakeVersionRecordDatasetStore())
        )
    kwargs: dict[str, object] = {
        "settings": resolved,
        "registry": registry,
        "spec_reader": spec_reader if spec_reader is not None else Unwired("spec_reader"),
        "graph": graph if graph is not None else Unwired("graph"),
        "sdmx": sdmx if sdmx is not None else Unwired("sdmx"),
        "artifact_store": artifact_store
        if artifact_store is not None
        else Unwired("artifact_store"),
        **offline_version_pair(version_writer=version_writer, snapshot_reader=snapshot_reader),
        "head_writer": head_writer if head_writer is not None else NullHeadWriter(),
        "operation_store": operation_store if operation_store is not None else NullOperationStore(),
        "reference_writer": (
            reference_writer if reference_writer is not None else Unwired("reference_writer")
        ),
        "allowances": allowances if allowances is not None else offline_allowances(resolved),
        "task_client": task_client if task_client is not None else FakeTaskClient(),
        **recipe_stores,
    }
    optional = (
        ("pin_allowed_principals", pin_allowed_principals),
        ("publish_allowed_principals", publish_allowed_principals),
        ("code_index", code_index),
        ("rate_cache", rate_cache),
        ("coverage", coverage),
        ("task_creates", task_creates),
        ("catalogue", catalogue),
        ("release", release),
        ("now", now),
        ("deps_cell", deps_cell),
        ("running_analyses", running_analyses),
    )
    kwargs.update((name, value) for name, value in optional if value is not None)
    return create_app([datasets_surface(**kwargs)], caller_settings=resolved.caller)


class RunningClient(TestClient):
    """A `TestClient` whose app lifespan is already running. `with client:` adds nothing on
    entry and stops the lifespan on exit; the root conftest stops any still running after the
    test."""

    def start(self) -> RunningClient:
        TestClient.__enter__(self)
        _running_clients.append(self)
        return self

    def __enter__(self) -> RunningClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self in _running_clients:
            _running_clients.remove(self)
            TestClient.__exit__(self, *exc_info)


_running_clients: list[RunningClient] = []


def make_client(**kwargs) -> RunningClient:
    """A client over `make_app(**kwargs)` with the surface's lifespan running, which builds the
    doors' `Deps`."""
    return RunningClient(make_app(**kwargs), raise_server_exceptions=False).start()


def close_open_clients() -> None:
    """Stop every lifespan `make_client` started and no test stopped, newest first."""
    while _running_clients:
        _running_clients[-1].__exit__(None, None, None)


def mint_deps(
    *,
    registry: SpecRegistry,
    spec_reader: SpecReader,
    graph,
    sdmx,
    artifact_store,
    materialiser_build: str = "test-build",
    capability_version: str = "dset_test",
    ceiling: int = 50_000,
    member_concurrency: int = 4,
    version_writer=None,
    enumerator=None,
    enrichment=None,
    code_index=None,
    rate_cache=None,
    coverage=None,
) -> MintDeps:
    """Build `MintDeps` for unit tests that bypass HTTP.

    `enumerator` and `enrichment` wrap `graph`. Code index and coverage use shared services.
    Each call creates a rate cache and defaults to a null version writer. Coverage uses the recorded
    one-StatVar slice. Inject matching coverage for fake StatVars outside the slice.
    """
    from dfo_data_tools.indexes.code_index.model.shared import get_index
    from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
    from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
    from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
    from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

    index = code_index if code_index is not None else get_index()
    return MintDeps(
        registry=registry,
        spec_reader=spec_reader,
        sdmx=sdmx,
        graph=graph,
        artifact_store=artifact_store,
        materialiser_build=materialiser_build,
        capability_version=capability_version,
        ceiling=ceiling,
        member_concurrency=member_concurrency,
        enumerator=enumerator if enumerator is not None else MemberEnumerator(),
        enrichment=(enrichment if enrichment is not None else EnrichmentLookup(graph)),
        code_index=index,
        rate_cache=rate_cache if rate_cache is not None else RateTableCache(),
        coverage=coverage if coverage is not None else get_coverage_service(),
        version_writer=version_writer if version_writer is not None else NullVersionRecordWriter(),
    )
