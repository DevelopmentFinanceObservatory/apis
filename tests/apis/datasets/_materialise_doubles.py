"""Materialisation test inputs, permit logs, and a swappable release."""

from __future__ import annotations

import gc
import threading
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest

import dfo_data_tools.release.serving.service as release_service_module
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    FacetMetadata,
    RoleNames,
)
from dfo_data_tools.release.serving.service import ReleaseService, ReleaseViews
from dfo_data_tools.release.serving.views import ViewBuild
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.release.support import build_test_release, sample_tables

_STAT_VAR_A = "SemaphoreGrantA"


_STAT_VAR_B = "SemaphoreGrantB"


_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


def _csv_row(*, stat_var: str) -> str:
    return (
        f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},country/KEN,USD,GrantEquivalent,"
        f"NotApplicable,OECD_DAC2A,2015,1000,,facet1\r\n"
    )


_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=1,
    earliest_date="2015",
    latest_date="2015",
)


def _coverage_index() -> CoverageIndex:
    return build_coverage_index(
        [
            (_STAT_VAR_A, "facet1", ABSENT_ENTITY, "country/KEN", [2015]),
            (_STAT_VAR_B, "facet1", ABSENT_ENTITY, "country/KEN", [2015]),
        ],
        role_names={
            _STAT_VAR_A: RoleNames(donor=None, recipient="recipient"),
            _STAT_VAR_B: RoleNames(donor=None, recipient="recipient"),
        },
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )


def _scope(*, statvar: str) -> dict:
    return {
        "schema_version": 1,
        "input": {
            "kind": "statvar_set",
            "statvars": [statvar],
            "scope": {
                "entities": {"recipient": ["country/KEN"]},
                "facets": {
                    "provenance": {"ref": "OECD_DAC2A"},
                    "measurementMethod": {"ref": "GrantEquivalent"},
                    "unit": {"ref": "USD"},
                },
            },
        },
        "options": {"bundle": False},
    }


class _PermitLog:
    """One ordered log of materialise permit acquires and releases, SDMX requests, artifact
    writes and coverage loads, each with the number of permits held when it happened."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.held = 0
        self.events: list[tuple[str, int]] = []

    def record(self, kind: str, *, delta: int = 0) -> None:
        with self._lock:
            self.held += delta
            self.events.append((kind, self.held))

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events]

    def held_at(self, kind: str) -> set[int]:
        return {held for event, held in self.events if event == kind}


class _CountedLedger(ByteLedger):
    """A `ByteLedger` that logs each reservation it grants and takes back, a swap's whole hold
    counted as the builds the ledger holds."""

    def __init__(self, *, log: _PermitLog, **kwargs) -> None:
        super().__init__(**kwargs)
        self._log = log

    def _reservation(self, waiter):
        self._log.record("acquire", delta=1)
        return super()._reservation(waiter)

    def _give(self, ask: int, *, caller: CallerClass, exclusive: bool) -> None:
        if not exclusive:
            self._log.record("release", delta=-1)
        super()._give(ask, caller=caller, exclusive=exclusive)

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        with super().exclusive():
            self._log.record("acquire", delta=self.budget // self.build_charge)
            try:
                yield
            finally:
                self._log.record("release", delta=-(self.budget // self.build_charge))


class _TrackedBytes(bytearray):
    """Frame bytes a test can hold a weak reference to, which `bytes` does not allow."""


class _FrameTrackingLedger(ByteLedger):
    """A ledger that says, at each release after a tracked frame read, whether anything still
    references the last frame read."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.read: list[weakref.ref[object]] = []
        self.freed_at_release: list[bool] = []

    def track(self, data: bytes) -> _TrackedBytes:
        """A copy of `data` this double watches, for an artifact store to return."""
        tracked = _TrackedBytes(data)
        self.watch(tracked)
        return tracked

    def watch(self, frame: object) -> None:
        """Watch `frame`, an object that holds a frame a request built."""
        self.read.append(weakref.ref(frame))

    def _give(self, ask: int, *, caller: CallerClass, exclusive: bool) -> None:
        if self.read and not exclusive:
            gc.collect()
            self.freed_at_release.append(self.read[-1]() is None)
        super()._give(ask, caller=caller, exclusive=exclusive)


class _SwapBeforePermit(_CountedLedger):
    """A ledger whose next `reserve` first runs `before_acquire` once in the caller's thread,
    where a test swaps the graph release between a request's entry and its reservation. It
    passes `keep_waiting` on, so the request's first look before the wait sees the swap."""

    before_acquire: Callable[[], None] | None = None

    def reserve(self, ask, *, caller, timeout, keep_waiting=None, lift=None, poll_seconds=0.1):
        before, self.before_acquire = self.before_acquire, None
        if before is not None:
            before()
        return super().reserve(
            ask,
            caller=caller,
            timeout=timeout,
            keep_waiting=keep_waiting,
            lift=lift,
            poll_seconds=poll_seconds,
        )

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Log the drain as `swap`, so `acquire` and `release` count requests alone."""
        with ByteLedger.exclusive(self):
            self._log.record("swap")
            yield


def _swapping_release(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> tuple[ReleaseService, Callable[[], None]]:
    """A graph release service serving the first of two published releases, and the function
    that swaps it to the second. Each release's views are the fixture code index and
    `_coverage_index()`, and each one's origin view is the session release's, so a request
    reads the same index and origin from either."""
    views = ReleaseViews(
        code_index=get_index(),
        measure_index=get_measure_index(),
        coverage=_coverage_index(),
        entities=current_release().views.entities,
    )
    origin = current_release().origin
    monkeypatch.setattr(release_service_module, "build_release_views", lambda _loaded, **_: views)
    monkeypatch.setattr(
        release_service_module,
        "origin_view_build",
        lambda _loaded: ViewBuild(build=lambda: origin, arguments={}, key=None),
    )
    root = (tmp_path / "releases").as_uri()
    build_test_release(root, tables=sample_tables())
    clock = [0.0]
    service = ReleaseService(
        uri=root,
        local_dir=tmp_path / "local",
        recheck_seconds=60,
        clock=lambda: clock[0],
    )
    second = build_test_release(root, tables=sample_tables(), dc_serving_revision="second")

    def swap() -> None:
        clock[0] += 60
        service.refresh(timeout=30)
        assert service.snapshot().release_id == second.release_id

    return service, swap
