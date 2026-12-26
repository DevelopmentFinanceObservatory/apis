"""Offline `Deps` for tests that build one door, and the stand-in for a dependency a test leaves
unwired."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from typing import override

import pytest

from dfo_apis.datasets.admission.admission import RebuildFlights
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.execution import deps as deps_module
from dfo_apis.datasets.execution.deps import (
    Deps,
    DepsCell,
    build_analysis_executor,
    build_analysis_key_executor,
    build_executors,
    build_ledger,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import NullOperationStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import InlineTaskCreates
from dfo_apis.datasets.wire.records.versions import NullHeadWriter
from dfo_apis.stores.database.clock import utc_now
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._snapshot_doubles import offline_version_pair


class Unwired:
    """A dependency the test did not wire. Any attribute read fails naming it."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attribute: str) -> object:
        raise AssertionError(f"the test wired no {self._name}, and the code read .{attribute}")


def fake_deps(**overrides: object) -> Deps:
    """A `Deps` of offline doubles. The head store, the operation store and the other writers
    are the null implementations, the version writer and snapshot reader follow
    `offline_version_pair`, the task client is a `FakeTaskClient` whose creates run inline (`InlineTaskCreates`), no keeping deps or v2 files are bound, and every other client or
    store is `Unwired` unless `overrides` names it. A `dfo_data_tools.indexes.code_index` override serves every read,
    and without one each read takes `get_index()`. No breadth reader is bound, `now` defaults to
    `utc_now`, and the executors and semaphore follow `settings`."""
    settings = overrides.pop("settings", None) or DatasetsBuildSettings.from_env()
    assert isinstance(settings, DatasetsBuildSettings)
    read_executor, work_executor = build_executors(settings)
    given_index = overrides.pop("code_index", None)
    index_source = get_index if given_index is None else lambda: given_index
    graph = overrides.get("graph", Unwired("graph"))
    defaults: dict[str, object] = {
        "settings": settings,
        "head_store": NullHeadWriter(),
        "operation_store": NullOperationStore(),
        "task_client": FakeTaskClient(),
        "task_creates": InlineTaskCreates(),
        "coverage": get_coverage_service(),
        "rate_cache": RateTableCache(),
        "code_index_source": index_source,
        "enrichment": EnrichmentLookup(graph),
        "materialiser_build": "test-build",
        "now": utc_now,
        "variable_breadth": None,
        "materialise_ledger": build_ledger(settings),
        "rebuilds": RebuildFlights(),
        "read_executor": read_executor,
        "work_executor": work_executor,
        "analysis_executor": build_analysis_executor(settings),
        "analysis_key_executor": build_analysis_key_executor(settings),
        "keeping": None,
        "v2_files": None,
    }
    defaults.update(
        offline_version_pair(
            version_writer=overrides.pop("version_writer", None),
            snapshot_reader=overrides.pop("snapshot_reader", None),
        )
    )
    values = {
        field.name: overrides.pop(field.name, defaults.get(field.name, Unwired(field.name)))
        for field in fields(Deps)
    }
    assert not overrides, f"Deps has no field(s) {sorted(overrides)}"
    return Deps(**values)


def fake_deps_cell(**overrides: object) -> DepsCell:
    """A `DepsCell` already holding `fake_deps(**overrides)`."""
    return DepsCell(fake_deps(**overrides))


_DERIVED = frozenset(
    {"frame1_decode_max_bytes", "groupby_fold_max_rows", "worker_groupby_fold_max_rows"}
)


def settings_with(
    base: DatasetsBuildSettings, update: Mapping[str, object]
) -> DatasetsBuildSettings:
    """`base` with `update` applied and every settings validator run again, so a test cannot run
    on settings the service refuses to load. `model_copy` applies an update without validating
    it. Fields read from another variable (`store_pool_size`'s `DATASET_STORE_POOL_SIZE`) are
    passed under it, as the settings read them. The bounds the settings derive when unset, and
    `base` left unset, are derived again unless `update` names them: `frame1_decode_max_bytes`
    and `groupby_fold_max_rows` from the updated ledger, and `worker_groupby_fold_max_rows` from
    the updated `async_max_rows`. A bound `base` set is kept. The worker's refusal of a fold
    ceiling below `async_max_rows` is no model validation (`one_holder_fold_max_rows`), so
    settings the worker refuses to start on load here.

    Raises:
        pydantic.ValidationError: The updated settings fail a field check or a validator.
    """
    fields = type(base).model_fields
    unknown = set(update) - set(fields)
    if unknown:
        raise TypeError(f"DatasetsBuildSettings has no field(s) {sorted(unknown)}")
    kept = {
        name: value
        for name, value in dict(base).items()
        if name not in _DERIVED or name in base.model_fields_set
    }
    values = {**kept, **update}
    keyed = {
        alias if isinstance(alias := fields[name].validation_alias, str) else name: value
        for name, value in values.items()
    }
    return type(base).model_validate(keyed)


# The default build charge, which `ledger_of` sizes a ledger in.
BUILD_CHARGE = DatasetsBuildSettings.model_fields["materialise_build_charge_bytes"].default


def ledger_of[L: ByteLedger](builds: int, kind: type[L] = ByteLedger, **kwargs: object) -> L:
    """A ledger of `kind` holding `builds` default build charges that any caller may fill, as
    a process-wide ledger with no Studio reserve."""
    return kind(
        budget_bytes=builds * BUILD_CHARGE,
        studio_reserve_bytes=0,
        background_cap_bytes=BUILD_CHARGE,
        build_charge=BUILD_CHARGE,
        flat_charge=BUILD_CHARGE,
        **kwargs,
    )


class ClosableLedger(ByteLedger):
    """A byte ledger that grants nothing once `closed` is set, as a ledger every frame holder
    fills does."""

    closed = False

    @override
    def reserve(self, ask, *, caller, timeout, keep_waiting=None, lift=None, poll_seconds=0.1):
        if self.closed:
            return None
        return super().reserve(
            ask,
            caller=caller,
            timeout=timeout,
            keep_waiting=keep_waiting,
            lift=lift,
            poll_seconds=poll_seconds,
        )

    @override
    def try_reserve(self, ask, *, caller):
        if self.closed:
            return None
        return super().try_reserve(ask, caller=caller)


def closable_ledgers(monkeypatch: pytest.MonkeyPatch) -> list[ClosableLedger]:
    """The byte ledgers each surface built from here on holds, in build order, each
    `ClosableLedger` sized as `deps.build_ledger` sizes it."""
    built: list[ClosableLedger] = []

    def build(settings: DatasetsBuildSettings) -> ClosableLedger:
        built.append(
            ClosableLedger(
                budget_bytes=settings.materialise_budget_bytes,
                studio_reserve_bytes=settings.materialise_studio_reserve_bytes,
                background_cap_bytes=settings.materialise_background_cap_bytes,
                build_charge=settings.materialise_build_charge_bytes,
                flat_charge=settings.materialise_flat_charge_bytes,
            )
        )
        return built[-1]

    monkeypatch.setattr(deps_module, "build_ledger", build)
    return built
