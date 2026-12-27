"""Every graph read on the search paths sees the catalogue bound at request entry.

The origin client reads the bound catalogue on the calling thread and raises when none is
bound. A recording proxy stands in for it here: it reads the catalogue the same way before
each call and records what it saw and on which thread. The catalogue service serves a
permissive catalogue with its own build id, so a read that saw the test thread's fake
catalogue, or none, is told apart from one that saw the request's, and recall keeps the
candidates the answer needs.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pytest

import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service_module
from dfo_data_tools.indexes.binding.catalogue import CatalogueNotBound, current_catalogue
from tests.apis.search.support._reading import fallback_read, target
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    fake_catalogue_service,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_REQUEST_BUILD = "request-catalogue"

# Threads of the pools that request work fans out to, as opposed to the request's own
# `asyncio.to_thread` hops.
_POOL_THREAD_PREFIXES = ("obs-preview", "search-place-options", "ThreadPoolExecutor")


@dataclass(frozen=True)
class _Read:
    method: str
    build_id: str | None
    thread: str


class _CatalogueReadingGraph:
    """Forwards every call to `inner` after reading the bound catalogue on the calling thread."""

    def __init__(self, inner: object, reads: list[_Read]) -> None:
        self._inner = inner
        self._reads = reads

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._inner, name)
        if not callable(attribute):
            return attribute

        def call(*args: object, **kwargs: object) -> object:
            try:
                build_id: str | None = current_catalogue().build_id
            except CatalogueNotBound:
                build_id = None
            self._reads.append(_Read(name, build_id, threading.current_thread().name))
            return attribute(*args, **kwargs)

        return call


@pytest.fixture
def request_catalogue() -> Iterator[None]:
    """Serve a permissive catalogue with its own build id from the process-wide service."""
    service = fake_catalogue_service(FakeCatalogue(build_id=_REQUEST_BUILD))
    with catalogue_service_module.singleton.poisoned_for_test(service):
        yield


_place_less_read = fallback_read(target(measures=["fertility rate"]))
_fertility_in_kenya = fallback_read(target(measures=["fertility rate"], entities=["Kenya"]))


def _assert_every_read_saw_the_request_catalogue(reads: list[_Read]) -> None:
    assert reads, "the request made no graph read, so the binding went untested"
    unbound = [read for read in reads if read.build_id != _REQUEST_BUILD]
    assert unbound == [], f"reads that missed the request's catalogue: {unbound}"


def test_the_recording_proxy_reports_a_read_with_no_catalogue_bound() -> None:
    """Control: a read on a thread with no binding is recorded as unbound."""
    reads: list[_Read] = []
    proxy = _CatalogueReadingGraph(FakeGraph(), reads)
    call: Callable[[], object] = lambda: proxy.node_label("country/KEN")  # noqa: E731
    thread = threading.Thread(target=call)
    thread.start()
    thread.join()
    assert [read.build_id for read in reads] == [None]
