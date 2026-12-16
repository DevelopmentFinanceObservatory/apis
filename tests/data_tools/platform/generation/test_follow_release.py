"""With `DFO_GRAPH_GENERATION_FOLLOWS_RELEASE`, a release swap moves the stamp and clears
registered caches, and no stamp or staleness check reads the Cloud Run Admin API. Without it, the
60-second poll and the 300-second staleness rule run as before."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import httpx
import pytest

import dfo_data_tools.platform.generation.config as config_module
import dfo_data_tools.release.serving.service as service_module
from dfo_data_tools.indexes.binding.release import ServedRevisions, bound_release
from dfo_data_tools.platform.generation.build import build_from_env
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.source import CloudRunGenerationSource
from dfo_data_tools.release.serving.service import ReleaseService
from dfo_data_tools.release.serving.views import ViewBuild
from tests.data_tools.platform.generation.conftest import FakeCatalogueBuilds, FakeCredentials
from tests.data_tools.release.support import build_test_release, sample_tables

_RECHECK = 60.0


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _Mixer:
    """A Cloud Run Admin API serving `revision`, counting the reads it answers."""

    def __init__(self, revision: str) -> None:
        self.revision = revision
        self.reads = 0
        self.failing = False
        # Set to hold each read until the event is set.
        self.held: threading.Event | None = None

    def source(self) -> CloudRunGenerationSource:
        def handler(request: httpx.Request) -> httpx.Response:
            self.reads += 1
            if self.held is not None:
                self.held.wait(5)
            if self.failing:
                return httpx.Response(503)
            return httpx.Response(
                200,
                json={
                    "trafficStatuses": [{"revision": self.revision, "percent": 100}],
                    "urls": [],
                },
            )

        return CloudRunGenerationSource(
            service="projects/p/locations/r/services/s",
            transport=httpx.MockTransport(handler),
            credentials_factory=lambda: FakeCredentials(),
        )


@pytest.fixture(autouse=True)
def _views_stubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The releases hold no view parts, and the provider reads only their manifests."""
    monkeypatch.setattr(service_module, "build_release_views", lambda _loaded, **_: object())
    monkeypatch.setattr(
        service_module,
        "origin_view_build",
        lambda _loaded: ViewBuild(build=object, arguments={}, key=None),
    )


def _recheck(service: ReleaseService, clock: _Clock) -> None:
    clock.now += _RECHECK
    service.snapshot()
    service.close()


@pytest.mark.unbound_release
@pytest.mark.parametrize("follows", [True, False], ids=["follows-release", "polls"])
def test_a_release_swap_moves_the_stamp_and_clears_caches_without_an_admin_read(
    tmp_path: Path, follows: bool
) -> None:
    root = (tmp_path / "releases").as_uri()
    first = build_test_release(root, tables=sample_tables(), dc_serving_revision="rev-a")
    release_clock = _Clock()
    releases = ReleaseService(
        uri=root, local_dir=tmp_path / "local", recheck_seconds=_RECHECK, clock=release_clock
    )
    mixer = _Mixer("rev-a")
    clock = _Clock()
    generation = GraphGeneration(
        source=mixer.source(),
        catalogue=FakeCatalogueBuilds("build-a"),
        release=ServedRevisions(releases) if follows else None,
        clock=clock,
    )
    generation.refresh_now()
    cleared: list[str] = []
    generation.register("cache", stats=dict, clear=lambda: cleared.append("cache"))
    assert generation.stamp().key == "rev-a@build-a"
    assert mixer.reads == 1

    # Past the poll interval and the staleness rule, with no release swap.
    clock.now += 600.0
    stamp = generation.stamp()
    asyncio.run(generation.refresh_if_stale(timeout_s=5.0))
    if not follows:
        assert stamp.token is None
        assert mixer.reads >= 2
        return
    assert stamp.key == "rev-a@build-a"
    assert mixer.reads == 1

    # The mixer redeploys and the release job publishes a release for its revision.
    mixer.revision = "rev-b"
    second = build_test_release(root, tables=sample_tables(), dc_serving_revision="rev-b")
    clock.now += 600.0
    assert generation.stamp().key == "rev-a@build-a"
    assert cleared == []
    _recheck(releases, release_clock)

    served = releases.snapshot()
    assert served.release_id == second.release_id
    assert generation.stamp().key == "rev-b@build-a"
    assert cleared == ["cache"]
    with bound_release(served):
        assert generation.stamp().token == "rev-b"
    assert mixer.reads == 1
    assert generation.mixer_token() is None
    assert first.release_id != second.release_id

    # A swap to a release at the same revision clears nothing.
    build_test_release(
        root,
        tables=sample_tables(),
        dc_serving_revision="rev-b",
        import_execution_id="other-import",
    )
    _recheck(releases, release_clock)
    assert cleared == ["cache"]

    generation.close()
    build_test_release(root, tables=sample_tables(), dc_serving_revision="rev-c")
    _recheck(releases, release_clock)
    assert cleared == ["cache"]


@pytest.mark.unbound_release
def test_the_setting_alone_decides_whether_the_token_follows_the_release(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(config_module, "DFO_GRAPH_GENERATION", "rev-fixed")
    monkeypatch.setattr(config_module, "DFO_GRAPH_GENERATION_SERVICE", "")
    root = (tmp_path / "releases").as_uri()
    build_test_release(root, tables=sample_tables(), dc_serving_revision="rev-a")
    releases = ServedRevisions(ReleaseService(uri=root, local_dir=tmp_path / "local"))
    catalogue = FakeCatalogueBuilds("build-a")

    monkeypatch.setattr(config_module, "DFO_GRAPH_GENERATION_FOLLOWS_RELEASE", False)
    polled = build_from_env(catalogue=catalogue, release=releases)
    polled.refresh_now()
    assert polled.stamp().token == "rev-fixed"

    monkeypatch.setattr(config_module, "DFO_GRAPH_GENERATION_FOLLOWS_RELEASE", True)
    followed = build_from_env(catalogue=catalogue, release=releases)
    followed.refresh_now()
    assert followed.stamp().token == "rev-a"
    assert followed.mixer_token() == "rev-fixed"
    with pytest.raises(ValueError, match="DFO_GRAPH_GENERATION_FOLLOWS_RELEASE"):
        build_from_env(catalogue=catalogue)


@pytest.mark.unbound_release
@pytest.mark.parametrize("after_release_serve", [True, False], ids=["reload", "evict"])
def test_a_reload_registered_after_release_serve_reads_the_new_release(
    tmp_path: Path, after_release_serve: bool
) -> None:
    """A clear that starts a reload binding the served release, as the conversion catalogue's
    does, runs once the new release serves, so it reads that release. A plain clear, such as
    Graph's staged cache eviction, still runs before the flip."""
    root = (tmp_path / "releases").as_uri()
    build_test_release(root, tables=sample_tables(), dc_serving_revision="rev-a")
    release_clock = _Clock()
    releases = ReleaseService(
        uri=root, local_dir=tmp_path / "local", recheck_seconds=_RECHECK, clock=release_clock
    )
    generation = GraphGeneration(
        source=None, catalogue=FakeCatalogueBuilds("build-a"), release=ServedRevisions(releases)
    )
    captured: list[str] = []
    generation.register(
        "cache",
        stats=dict,
        clear=lambda: captured.append(releases.snapshot().manifest.dc_serving_revision),
        after_release_serve=after_release_serve,
    )

    build_test_release(root, tables=sample_tables(), dc_serving_revision="rev-b")
    _recheck(releases, release_clock)

    assert captured == (["rev-b"] if after_release_serve else ["rev-a"])
    generation.close()


def _verify(generation: GraphGeneration, *, timeout_s: float = 5.0) -> bool:
    return asyncio.run(generation.verify_mixer_serves_release(timeout_s=timeout_s))


def _following(tmp_path: Path, mixer: _Mixer, clock: _Clock) -> GraphGeneration:
    """A generation following a release on rev-a, reading `mixer`."""
    root = (tmp_path / "releases").as_uri()
    build_test_release(root, tables=sample_tables(), dc_serving_revision="rev-a")
    releases = ServedRevisions(ReleaseService(uri=root, local_dir=tmp_path / "local"))
    return GraphGeneration(source=mixer.source(), release=releases, clock=clock)


@pytest.mark.unbound_release
@pytest.mark.parametrize(
    ("live", "serves"),
    [("rev-a", True), ("rev-a+rev-b", False), ("rev-b", False), (None, False)],
    ids=["matched", "split", "changed", "unknown"],
)
def test_the_mixer_serves_the_release_only_when_a_fresh_read_names_its_revision_alone(
    tmp_path: Path, live: str | None, serves: bool
) -> None:
    """The pointer stays on the rev-a release while the live mixer read varies. An unknown
    mixer is one whose every read fails."""
    mixer = _Mixer(live or "rev-a")
    mixer.failing = live is None
    generation = _following(tmp_path, mixer, _Clock())
    generation.refresh_now()

    assert generation.stamp().token == "rev-a"
    assert _verify(generation) is serves
    generation.close()


@pytest.mark.unbound_release
@pytest.mark.parametrize(
    ("polled", "serves"), [("rev-a", True), ("rev-a+rev-b", False)], ids=["matched", "split"]
)
def test_a_read_older_than_one_poll_interval_is_judged_after_an_awaited_poll(
    tmp_path: Path, polled: str, serves: bool
) -> None:
    """The bound is one poll interval (60 s), well inside the 300 s staleness rule the stamp
    keeps. Past it, the check waits for a poll and judges the read that poll produced, so an
    instance whose requests come more than a poll interval apart still verifies."""
    mixer = _Mixer("rev-a")
    clock = _Clock()
    generation = _following(tmp_path, mixer, clock)
    generation.refresh_now()
    assert _verify(generation)
    assert mixer.reads == 1

    mixer.revision = polled
    clock.now += 61.0
    assert generation.mixer_token() == "rev-a"
    assert _verify(generation) is serves
    assert mixer.reads == 2
    assert generation.mixer_token() == polled
    generation.close()


@pytest.mark.unbound_release
def test_a_failed_poll_refuses_and_leaves_the_read_aging(tmp_path: Path) -> None:
    """A mixer that splits while its polls fail keeps its last read naming rev-a; the check
    judges that read for one poll interval, then refuses once the poll it awaits fails. Until
    the next poll is due, checks refuse at once with no read; then one starts the next poll."""
    mixer = _Mixer("rev-a")
    clock = _Clock()
    generation = _following(tmp_path, mixer, clock)
    generation.refresh_now()
    mixer.revision, mixer.failing = "rev-a+rev-b", True

    clock.now += 59.0
    assert _verify(generation)
    assert mixer.reads == 1
    clock.now += 1.0
    assert not _verify(generation)
    assert mixer.reads == 2
    # The failed poll kept the rev-a token without refreshing its age.
    assert generation.mixer_token() == "rev-a"
    # A read started now would hold the check for its whole 5 s wait.
    mixer.held = threading.Event()
    started = time.monotonic()
    assert not _verify(generation)
    clock.now += 59.0
    assert not _verify(generation)
    assert mixer.reads == 2
    assert time.monotonic() - started < 4.0
    mixer.held = None
    clock.now += 1.0
    assert not _verify(generation)
    assert mixer.reads == 3
    generation.close()


@pytest.mark.unbound_release
def test_a_poll_that_outlasts_the_wait_refuses(tmp_path: Path) -> None:
    mixer = _Mixer("rev-a")
    clock = _Clock()
    generation = _following(tmp_path, mixer, clock)
    generation.refresh_now()
    mixer.held = threading.Event()

    clock.now += 61.0
    assert not _verify(generation, timeout_s=0.05)
    # The poll still runs; a later check refuses at once and waits on it no more.
    started = time.monotonic()
    assert not _verify(generation, timeout_s=5.0)
    assert time.monotonic() - started < 4.0
    assert mixer.reads == 2
    mixer.held.set()
    generation.close()


def test_without_a_release_the_polled_stamp_is_the_mixer_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With `DFO_GRAPH_GENERATION_FOLLOWS_RELEASE` off, as by default, the check adds nothing
    to the stamp's own token rules."""
    monkeypatch.delenv("DFO_GRAPH_GENERATION_FOLLOWS_RELEASE", raising=False)
    assert config_module.GraphGenerationSettings().generation_follows_release is False
    generation = GraphGeneration(source=_Mixer("rev-a+rev-b").source(), clock=_Clock())
    generation.refresh_now()
    assert generation.stamp().token == "rev-a+rev-b"
    assert _verify(generation)
