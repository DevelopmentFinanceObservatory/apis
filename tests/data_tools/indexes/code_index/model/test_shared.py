"""Test the `per_index` and `per_index_read` memos and the bound release's indexes, which
`get_index` and `get_measure_index` serve. Tests run with no release bound unless they bind one."""

from __future__ import annotations

import copy
import dataclasses
import gc
import weakref

import pytest

from dfo_data_tools.indexes.binding.release import ReleaseNotBound, bound_release, current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import (
    get_index,
    get_measure_index,
    per_index,
    per_index_read,
)
from dfo_data_tools.release.serving.service import Release
from tests.data_tools.indexes.code_index.conftest import FIXTURE_PATH
from tests.data_tools.indexes.code_index.support import load_index

pytestmark = pytest.mark.unbound_release


def test_per_index_reads_a_changed_copy_anew():
    index = load_index(FIXTURE_PATH)
    declared = per_index(lambda read: frozenset(read.declarations))
    declared(index)
    changed = copy.copy(index)
    changed.declarations = {}

    assert declared(changed) == frozenset()
    assert declared(index) == frozenset(index.declarations)


def test_per_index_builds_once_per_index():
    built: list[int] = []

    @per_index
    def stamp_hash(index: CodeIndex) -> str:
        built.append(id(index))
        return index.stamp.content_hash

    first, second = load_index(FIXTURE_PATH), load_index(FIXTURE_PATH)
    for index in (first, first, second, first, second):
        assert stamp_hash(index) == index.stamp.content_hash

    assert built == [id(first), id(second)]


@pytest.mark.parametrize(
    "build", [lambda index: index.stamp, lambda index: lambda: index], ids=["value", "index"]
)
def test_per_index_keeps_no_replaced_index_alive(build):
    replaced = load_index(FIXTURE_PATH)
    per_index(build)(replaced)
    held = weakref.ref(replaced)
    del replaced
    gc.collect()

    assert held() is None


@pytest.fixture
def served(request: pytest.FixtureRequest) -> Release:
    """The suite's session release, which carries its views (`tests.conftest`)."""
    return request.getfixturevalue("_fixture_index_release")


def test_a_bound_release_serves_its_indexes(served: Release):
    with bound_release(served):
        assert get_index() is served.views.code_index
        assert get_measure_index() is served.views.measure_index


def test_per_index_read_holds_each_draining_release_s_value(served: Release):
    """Requests bound to the releases of a swap drain alternate on one carried index, and
    each release's value is built once while the drain lasts."""
    built: list[str] = []

    @per_index_read
    def lineage(_index: CodeIndex) -> str:
        built.append(read_at := current_release().exported_at)
        return read_at

    def at(read_timestamp: str) -> Release:
        manifest = dataclasses.replace(served.loaded.manifest, read_timestamp=read_timestamp)
        return dataclasses.replace(
            served, loaded=dataclasses.replace(served.loaded, manifest=manifest)
        )

    old, new = at("2026-10-19T00:00:00+00:00"), at("2026-10-20T00:00:00+00:00")
    read = []
    for release in (old, new, old, new, old):
        with bound_release(release):
            read.append(lineage(served.views.code_index))

    assert read == [old.exported_at, new.exported_at] * 2 + [old.exported_at]
    assert built == [old.exported_at, new.exported_at]


@pytest.mark.parametrize("read", [get_index, get_measure_index])
def test_an_unbound_read_raises(read):
    with pytest.raises(ReleaseNotBound):
        read()
