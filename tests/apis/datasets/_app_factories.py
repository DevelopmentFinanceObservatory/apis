"""Build datasets API apps and dependencies for tests.
`make_app` uses the platform app factory.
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
from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient, TaskClient
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.specs.reader import SpecReader
from dfo_apis.stores.specs.registry import SpecRegistry
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.platform.web.app import create_app
from tests.apis.datasets._deps_doubles import Unwired, settings_with
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore


def offline_recipe_stores() -> dict[str, object]:
    """Return `datasets_surface`'s `recipe_store` and `version_lister` keywords over one empty
    SQLite-backed store, so the lifespan opens no pool.
    """
    store = FakeVersionRecordDatasetStore()
    return {
        "recipe_store": LiveRecipeStore(store=store),
        "version_lister": LiveVersionLister(store=store),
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
    materialise_builds: int | None = None,
    spec_reader: SpecReader | None = None,
    graph=None,
    sdmx=None,
    artifact_store=None,
    snapshot_reader=None,
    reference_writer=None,
    allowances: AllowanceLedger | None = None,
    recipe_store=None,
    version_lister=None,
    code_index=None,
    rate_cache: RateTableCache | None = None,
    coverage=None,
    task_client: TaskClient | None = None,
    catalogue: CatalogueService | None = None,
    release=None,
    now: Clock | None = None,
    deps_cell: DepsCell | None = None,
) -> FastAPI:
    """Compose an app from injected dependencies, with offline stand-ins for the rest, so its
    lifespan builds no live client and opens no pool.

    An omitted snapshot reader is an empty `FakeSnapshotReader`, and `task_client` defaults to
    `FakeTaskClient`.
    `recipe_store` and `version_lister` default to `offline_recipe_stores()`. `allowances`
    defaults to `offline_allowances` under the resolved settings. Every other omitted client is
    `Unwired`.
    `materialise_builds` sizes the byte ledger of `settings` at that many build charges beside the
    Studio reserve (`ledger_sized`). The updated settings are validated again (`settings_with`), so settings the service refuses are refused
    here too. `catalogue` replaces the process-wide catalogue service the request scope binds,
    and `release` the process-wide release service.
    `deps_cell` is shared with the Presentation surface as `dfo_apis.app` shares it.
    """
    resolved = settings if settings is not None else DatasetsBuildSettings.from_env()
    if materialise_builds is not None:
        resolved = settings_with(resolved, update=ledger_sized(materialise_builds))
    recipe_stores = (
        offline_recipe_stores()
        if recipe_store is None and version_lister is None
        else {"recipe_store": recipe_store, "version_lister": version_lister}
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
        "snapshot_reader": (
            snapshot_reader if snapshot_reader is not None else FakeSnapshotReader()
        ),
        "reference_writer": (
            reference_writer if reference_writer is not None else Unwired("reference_writer")
        ),
        "allowances": allowances if allowances is not None else offline_allowances(resolved),
        "task_client": task_client if task_client is not None else FakeTaskClient(),
        **recipe_stores,
    }
    optional = (
        ("code_index", code_index),
        ("rate_cache", rate_cache),
        ("coverage", coverage),
        ("catalogue", catalogue),
        ("release", release),
        ("now", now),
        ("deps_cell", deps_cell),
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
