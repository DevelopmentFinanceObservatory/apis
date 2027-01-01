"""Each `/v2` store read that runs under a bound request deadline ends its connection borrow by
that deadline, so with the pool exhausted it gives up when its request answers 503 and frees
its worker thread. A transaction given no deadline borrows for the configured timeout even
inside a bound deadline (`tests/apis/stores/database/test_store.py::
test_a_bound_request_deadline_leaves_the_borrow_timeout_alone`)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, date, datetime
from typing import Any, cast
from uuid import uuid4

import pytest

from dfo_apis.datasets.serving.builds import component_retention
from dfo_apis.presentation.components import write
from dfo_apis.presentation.components.chart import chart_manifest
from dfo_apis.presentation.components.write import Edit, WriteResult, write_component
from dfo_apis.stores.database.definition_rows import DefinitionRow, DefinitionRows
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.withdrawn_datasets import WithdrawnDatasets
from dfo_apis.v2 import components
from dfo_apis.v2.answer.described import described_identity, described_part
from dfo_apis.v2.builds import stored_dataset
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from search.engine.core import RequestBudget
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.stores.database.conftest import RecordingConnection

_BORROW_TIMEOUT = 12.5
_CUT = 0.5
_DATASET = "spec_" + "a" * 64


class _ExhaustedSource:
    """Record each borrow timeout and refuse the borrow, as an exhausted pool does."""

    connect_timeout = 30.0

    def __init__(self) -> None:
        self.borrow_timeouts: list[float | None] = []

    @contextmanager
    def borrow(
        self, *, timeout: float | None = 30.0, deadline: float | None = None
    ) -> Generator[RecordingConnection]:
        self.borrow_timeouts.append(timeout)
        raise PoolTimeoutError("no connection")
        yield RecordingConnection()


def _store(source: _ExhaustedSource) -> LiveDatasetStore:
    return LiveDatasetStore(connections=cast(Any, source), borrow_timeout=_BORROW_TIMEOUT)


def _bound(read: Callable[[LiveDatasetStore], Any]) -> Callable[[LiveDatasetStore], Any]:
    """`read` inside a request deadline `_CUT` from now, as routes 4 and 7 bind it."""

    def run(store: LiveDatasetStore) -> Any:
        with request_deadline(time.monotonic() + _CUT):
            return read(store)

    return run


def _base_answer_describe(store: LiveDatasetStore) -> Any:
    """Route 4's base answer, which hands `described_part` its request budget."""
    now = time.monotonic()
    budget = RequestBudget(start_ms=0, soft=now + _CUT, hard=now + _CUT, day=date(2026, 12, 18))
    return asyncio.run(
        described_part(_DATASET, coverage=False, deps=cast(Any, None), store=store, budget=budget)
    )


def _definition_rows(write: bool) -> Callable[[LiveDatasetStore], Any]:
    """Search's definition-row writer inside the engine's request deadline."""

    def run(store: LiveDatasetStore) -> Any:
        rows = DefinitionRows()
        rows._store = store
        if write:
            row = DefinitionRow(identity_version=2, definition={})
            return asyncio.run(rows.write({_DATASET: row}))
        return asyncio.run(rows.confirm([_DATASET]))

    return run


def _withdrawn_datasets(store: LiveDatasetStore) -> Any:
    """The read of the withdrawn datasets, which `WithdrawnDatasets` starts with its budget."""
    reader = WithdrawnDatasets(named=lambda held: frozenset())
    reader._store = store
    return reader._read(time.monotonic() + _CUT)


def _withdrawal() -> Edit:
    return Edit(
        actor_key="user:" + "b" * 32,
        dedup_key="k",
        component_id="cmp_" + "c" * 26,
        operation="withdraw",
        base_seq=1,
    )


def _component_write(store: LiveDatasetStore) -> Any:
    """A component write hands `write_component` the deadline its route runs under, so the
    batch's Presentation transactions end their borrows by it."""
    return write_component(
        presentation=store,
        datasets=store,
        copies=cast(Any, None),
        edit=_withdrawal(),
        deadline=time.monotonic() + _CUT,
    )


def _chart_lineage(store: LiveDatasetStore) -> Any:
    """A chart's lineage read for a derived version (`chart.chart_manifest`), which route 18's
    drawing hands the deadline it runs under."""
    derived = cast(Any, version_stand_in(manifest=None, inputs=("cv_" + "d" * 26,)))
    return chart_manifest(derived, datasets=store, deadline=bounded_deadline(None))


def _component_read(store: LiveDatasetStore) -> Any:
    """Routes 17 and 18 run their reads under `run_read`'s timeout, bound as the deadline."""
    return asyncio.run(
        components.run_read(
            components._sample,
            store=store,
            limit=1,
            pages_only=False,
            created_after=None,
            created_before=None,
        )
    )


@pytest.mark.parametrize(
    ("read", "refusal"),
    [
        pytest.param(_base_answer_describe, PoolTimeoutError, id="route-4-base-describe-budget"),
        pytest.param(
            _bound(lambda store: asyncio.run(described_identity(_DATASET, store=store))),
            PoolTimeoutError,
            id="route-7-described-identity",
        ),
        pytest.param(
            _bound(lambda store: stored_dataset(store, _DATASET)),
            ProblemError,
            id="route-4-base-registry",
        ),
        pytest.param(
            _bound(_definition_rows(write=True)), PoolTimeoutError, id="search-definition-row-write"
        ),
        pytest.param(
            _bound(_definition_rows(write=False)),
            PoolTimeoutError,
            id="search-definition-row-confirm",
        ),
        pytest.param(_withdrawn_datasets, PoolTimeoutError, id="search-withdrawn-datasets"),
        pytest.param(_component_read, PoolTimeoutError, id="component-read"),
        pytest.param(_component_write, PoolTimeoutError, id="component-write-batch"),
        pytest.param(_bound(_chart_lineage), PoolTimeoutError, id="chart-lineage"),
    ],
)
def test_a_v2_read_under_a_bound_deadline_borrows_no_longer_than_it_leaves(
    read: Callable[[LiveDatasetStore], Any],
    refusal: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(components, "PRESENTATION_COMPONENTS_TIMEOUT_SECONDS", _CUT)
    source = _ExhaustedSource()

    with pytest.raises(refusal):
        read(_store(source))

    [timeout] = source.borrow_timeouts
    assert timeout is not None
    assert 0 < timeout <= _CUT


def test_a_committed_write_cut_at_its_settle_borrow_answers_as_written(
    monkeypatch: pytest.MonkeyPatch,
):
    """A write that commits and then finds the pool exhausted ends its Datasets settle borrow by
    its deadline and answers with the committed revision, its intent left committed for
    `recover_component_writes` to settle."""
    edit = _withdrawal()
    pending = write._Intent(
        intent_key="intent",
        batch_id=uuid4(),
        component_id=cast(str, edit.component_id),
        attempt=1,
        state="pending",
        failure=None,
        created_at=datetime.now(UTC),
        lease_expired=False,
        edit=edit,
        revision=None,
    )
    committed = replace(pending, state="committed", revision=2)
    reserved: list[float | None] = []
    deadline = time.monotonic() + _CUT
    monkeypatch.setattr(write, "_open_batch", lambda *args, **kwargs: ([pending], False))
    monkeypatch.setattr(write, "_heartbeat", lambda *args: nullcontext())
    monkeypatch.setattr(
        component_retention,
        "reserve",
        lambda *args, deadline, **kwargs: reserved.append(deadline),
    )
    monkeypatch.setattr(write, "_commit_batch", lambda *args: ([committed], True, None))
    source = _ExhaustedSource()
    store = _store(source)

    result = write_component(
        presentation=store, datasets=store, copies=cast(Any, None), edit=edit, deadline=deadline
    )

    assert result == WriteResult(committed.component_id, 2, 2, False)
    assert reserved == [deadline]
    [timeout] = source.borrow_timeouts
    assert timeout is not None
    assert 0 < timeout <= _CUT
