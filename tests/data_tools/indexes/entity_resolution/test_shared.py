"""Each test isolates the process-wide singleton while owning its acquire/release lifecycle."""

from __future__ import annotations

import dataclasses
import gc
import logging
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import dfo_data_tools.indexes.entity_resolution.shared as shared_module
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.entity_resolution.pack.entities import ReleaseEntities
from dfo_data_tools.indexes.entity_resolution.pack.groups import build_group_registry
from dfo_data_tools.indexes.entity_resolution.pack.membership import Projection
from dfo_data_tools.indexes.entity_resolution.pack.policy_build import build_policy
from dfo_data_tools.indexes.entity_resolution.shared import (
    acquire_shared,
    follow_swaps,
    release_shared,
    shared_membership_policy,
    shared_memberships,
)
from dfo_data_tools.release.serving.service import Release


@pytest.fixture(autouse=True)
def _isolated_singleton():
    with shared_module.singleton.isolated():
        yield


def test_acquire_shared_twice_returns_the_same_object(tmp_path):
    first = acquire_shared(cache_dir=tmp_path)
    second = acquire_shared(cache_dir=tmp_path)
    try:
        assert first is second
    finally:
        release_shared(second)
        release_shared(first)


def test_release_shared_twice_then_acquire_builds_anew(tmp_path):
    first = acquire_shared(cache_dir=tmp_path)
    second = acquire_shared(cache_dir=tmp_path)
    assert first is second

    release_shared(second)
    release_shared(first)

    third = acquire_shared(cache_dir=tmp_path)
    try:
        assert third is not first
    finally:
        release_shared(third)


def _count_wording_builds(monkeypatch) -> list[int]:
    builds: list[int] = []
    real = shared_module.build_group_wordings

    def counting(*args, **kwargs):
        builds.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(shared_module, "build_group_wordings", counting)
    monkeypatch.setattr(shared_module, "cached_wordings", {})
    return builds


def test_sequential_acquires_build_the_wordings_once_until_an_input_changes(tmp_path, monkeypatch):
    builds = _count_wording_builds(monkeypatch)
    for _ in range(2):
        release_shared(acquire_shared(cache_dir=tmp_path))
    assert len(builds) == 1

    monkeypatch.setattr(
        shared_module, "wordings_key", lambda entities: (entities.digest, "changed")
    )
    release_shared(acquire_shared(cache_dir=tmp_path))
    assert len(builds) == 2


def test_the_wordings_queue_time_excludes_hashing_and_build_and_is_zero_for_a_cache_hit(
    tmp_path, monkeypatch, caplog
):
    step_seconds = 3600.0
    skew = [0.0]
    real_key, real_build = shared_module.wordings_key, shared_module.build_group_wordings

    def slow_key(entities):
        skew[0] += step_seconds
        return real_key(entities)

    def slow_build(*args, **kwargs):
        skew[0] += step_seconds
        return real_build(*args, **kwargs)

    # The hashing and the build each take an hour on the module's own clock, so a queue time
    # that counts either stands out from any wait for the worker.
    monkeypatch.setattr(
        shared_module,
        "time",
        SimpleNamespace(
            perf_counter=lambda: time.perf_counter() + skew[0],
            monotonic=time.monotonic,
            process_time=time.process_time,
        ),
    )
    monkeypatch.setattr(shared_module, "wordings_key", slow_key)
    monkeypatch.setattr(shared_module, "build_group_wordings", slow_build)
    monkeypatch.setattr(shared_module, "cached_wordings", {})
    queues: list[float] = []
    with caplog.at_level(logging.INFO, logger=shared_module.__name__):
        for _ in range(2):
            release_shared(acquire_shared(cache_dir=tmp_path))
    for record in caplog.records:
        fields = getattr(record, "json_fields", {})
        if fields.get("event") == "entity_pack_built":
            queues.append(fields["build_ms_by_step"]["group_wordings_queue"])
    # The first build misses the cache and queues briefly on an idle worker; the second hits it.
    assert len(queues) == 2
    assert queues[0] < step_seconds * 1000 / 2
    assert queues[1] == 0


def _set_writable(root: Path, *, writable: bool) -> None:
    for path in (root, *root.rglob("*")):
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IWUSR if writable else mode & ~WRITE_BITS)


WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


def test_the_pack_builds_over_a_read_only_cache_and_its_files_go_with_the_resolver(tmp_path):
    """The serving image bakes the composed geo store and mounts the resolvekit cache
    read-only. Acquiring over that cache builds the pack elsewhere; releasing the last holder
    deletes the pack's files."""
    release_shared(acquire_shared(cache_dir=tmp_path))  # composes the geo store, as the bake does
    _set_writable(tmp_path, writable=False)
    try:
        shared = acquire_shared(cache_dir=tmp_path)
    finally:
        _set_writable(tmp_path, writable=True)
    pack_dir = shared.pack().pack_dir
    try:
        assert not pack_dir.is_relative_to(tmp_path)
        assert shared.run(shared.resolver.resolve, "France").result(timeout=30) is not None
    finally:
        release_shared(shared)
    assert not pack_dir.exists()


def test_release_shared_refuses_an_object_it_never_returned(tmp_path):
    shared = acquire_shared(cache_dir=tmp_path)
    try:
        with pytest.raises(RuntimeError):
            release_shared(object())  # type: ignore[arg-type]
    finally:
        release_shared(shared)


def test_close_drains_the_worker_before_closing_the_resolver(tmp_path):
    shared = acquire_shared(cache_dir=tmp_path)
    started = threading.Event()
    finish = threading.Event()

    def blocking_job() -> None:
        started.set()
        finish.wait(timeout=5)

    shared.run(blocking_job)
    assert started.wait(timeout=5)

    closer = threading.Thread(target=shared.close)
    closer.start()
    try:
        # The blocked job keeps the resolver usable until close finishes.
        time.sleep(0.2)
        assert shared.resolver.resolve("France") is not None
    finally:
        finish.set()
        closer.join(timeout=5)

    assert shared.resolver._closed


def _without_imf(release: Release) -> Release:
    """`release` with entity records that lack the IMF, under a digest of their own."""
    entities = ReleaseEntities(
        records=tuple(
            r for r in release.views.entities.records if r.dcid != "InternationalMonetaryFund"
        ),
        digest="without-imf",
    )
    return dataclasses.replace(release, views=dataclasses.replace(release.views, entities=entities))


def test_a_request_resolves_with_the_pack_of_the_release_bound_to_it(tmp_path):
    """Two releases with other entity records each read their own pack: a request bound to the
    release without the IMF stores none of its names, while one bound to the served release
    still does. Preparing a release whose records the served one shares builds nothing."""
    release = current_release()
    shared = acquire_shared(cache_dir=tmp_path)
    try:
        served = shared.pack()
        shared.prepare(release)
        assert shared.pack() is served

        other = _without_imf(release)
        shared.prepare(other)
        with bound_release(other):
            assert shared.pack().digest == "without-imf"
            assert not shared.alias_index.owners_of("International Monetary Fund")
        assert shared.pack() is served
        assert shared.alias_index.owners_of("International Monetary Fund")
        assert shared.run(served.resolver.resolve, "France").result(timeout=30) is not None
    finally:
        release_shared(shared)


def test_a_release_no_service_prepared_builds_its_pack_on_first_request(tmp_path):
    shared = acquire_shared(cache_dir=tmp_path)
    try:
        with bound_release(_without_imf(current_release())):
            assert shared.pack().digest == "without-imf"
    finally:
        release_shared(shared)


def test_an_evicted_pack_closes_its_resolver_and_deletes_its_files_once_no_request_holds_it(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(shared_module, "PACKS_KEPT", 1)
    shared = acquire_shared(cache_dir=tmp_path)
    try:
        held = shared.pack()
        shared.prepare(_without_imf(current_release()))
        shared.run(lambda: None).result(timeout=30)
        assert not held.resolver._closed
        resolver, pack_dir = held.resolver, held.pack_dir
        del held
        gc.collect()
        shared.run(lambda: None).result(timeout=30)
        assert resolver._closed
        assert not pack_dir.exists()
    finally:
        release_shared(shared)


def test_follow_swaps_prepares_each_release_before_the_service_serves_it(tmp_path, caplog):
    release = current_release()
    callbacks = []

    class _Service:
        def before_serve(self, callback):
            callbacks.append(callback)
            return lambda: callbacks.remove(callback)

    with caplog.at_level(logging.INFO, logger=shared_module.__name__):
        shared = acquire_shared(cache_dir=tmp_path)
    try:
        # The first pack is built by `acquire_shared`, with one entry per build step.
        [first_build] = [
            fields
            for record in caplog.records
            if (fields := getattr(record, "json_fields", {})).get("event") == "entity_pack_built"
        ]
        assert set(first_build["build_ms_by_step"]) == {
            "curated_aliases",
            "pack",
            "alias_index",
            "names",
            "resolver",
            "group_wordings",
            "group_wordings_queue",
        }
        assert first_build["source"] == "start"
        assert isinstance(first_build["build_cpu_seconds"], float)
        stop = follow_swaps(shared, _Service())
        (callback,) = callbacks
        other = _without_imf(release)
        callback(other)
        with bound_release(other), caplog.at_level(logging.WARNING):
            assert shared.pack().digest == "without-imf"
        assert "entity_pack_built_on_request" not in caplog.text
        stop()
        assert callbacks == []
    finally:
        release_shared(shared)


def _refuse_to_build(*_args: object) -> None:
    raise AssertionError("a membership read built the shared resolver")


def test_the_policy_is_read_once_for_the_process_without_a_shared_resolver(monkeypatch):
    """A caller holding no resolver (`rerender_golden`, a surface built with an
    injected resolver) built and closed the whole resolver on every policy read, and raised
    without a cache directory. Reading the bundled geo modules takes about a second."""
    monkeypatch.delenv("RESOLVEKIT_CACHE_DIR", raising=False)
    monkeypatch.setattr(shared_module.singleton, "_build", _refuse_to_build)
    monkeypatch.setattr(shared_module, "memberships", None)

    policy = shared_membership_policy()

    assert shared_membership_policy() is policy
    assert policy.kind_of("africa") == "continent"
    assert policy.kind_of("GroupOfSeven") == "group"


def test_the_process_memberships_match_the_shared_resolvers_stores(tmp_path):
    """The bundled geo modules alone give the policy the composed resolver's stores give, and
    every shared resolver carries the process's snapshot."""
    shared = acquire_shared(cache_dir=tmp_path)
    try:
        groups = shared.run(build_group_registry, shared.resolver).result()
        composed = shared.run(lambda: build_policy(shared.resolver, groups=groups)).result()
        held = shared_memberships()
        assert shared.policy is held.policy
        assert shared.groups is held.groups
    finally:
        release_shared(shared)

    def answers(policy):
        return {
            m.ref: (m.kind, m.label, m.entity_id, m.region_class, m.members(Projection.COUNTRIES))
            for m in policy
        }

    assert answers(held.policy) == answers(composed)
    assert held.policy.omitted_regions == composed.omitted_regions
