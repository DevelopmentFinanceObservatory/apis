"""Offline `Deps` for tests that build one door."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields

from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.execution.deps import (
    Deps,
    build_ledger,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.stores.database.clock import utc_now
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader


class Unwired:
    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attribute: str) -> object:
        raise AssertionError(f"the test wired no {self._name}, and the code read .{attribute}")


def fake_deps(**overrides: object) -> Deps:
    """Every client or store not overridden is an offline double or `Unwired`."""
    settings = overrides.pop("settings", None) or DatasetsBuildSettings.from_env()
    assert isinstance(settings, DatasetsBuildSettings)
    given_index = overrides.pop("code_index", None)
    index_source = get_index if given_index is None else lambda: given_index
    graph = overrides.get("graph", Unwired("graph"))
    defaults: dict[str, object] = {
        "settings": settings,
        "snapshot_reader": FakeSnapshotReader(),
        "task_client": FakeTaskClient(),
        "coverage": get_coverage_service(),
        "rate_cache": RateTableCache(),
        "code_index_source": index_source,
        "enrichment": EnrichmentLookup(graph),
        "materialiser_build": "test-build",
        "now": utc_now,
        "variable_breadth": None,
        "materialise_ledger": build_ledger(settings),
        "keeping": None,
    }
    values = {
        field.name: overrides.pop(field.name, defaults.get(field.name, Unwired(field.name)))
        for field in fields(Deps)
    }
    assert not overrides, f"Deps has no field(s) {sorted(overrides)}"
    return Deps(**values)


_DERIVED = frozenset(
    {"frame1_decode_max_bytes", "groupby_fold_max_rows", "worker_groupby_fold_max_rows"}
)


def settings_with(
    base: DatasetsBuildSettings, update: Mapping[str, object]
) -> DatasetsBuildSettings:
    """`base` with `update` applied and validated again, which `model_copy` does not do. Bounds
    `base` left unset are derived again, and an environment-read field is passed under its
    variable name. The worker's refusal of a low fold ceiling is no model validation, so such
    settings load here.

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


BUILD_CHARGE = DatasetsBuildSettings.model_fields["materialise_build_charge_bytes"].default


def ledger_of[L: ByteLedger](builds: int, kind: type[L] = ByteLedger, **kwargs: object) -> L:
    return kind(
        budget_bytes=builds * BUILD_CHARGE,
        studio_reserve_bytes=0,
        background_cap_bytes=BUILD_CHARGE,
        build_charge=BUILD_CHARGE,
        flat_charge=BUILD_CHARGE,
        **kwargs,
    )
