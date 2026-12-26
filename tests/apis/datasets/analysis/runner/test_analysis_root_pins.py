"""A dataset root that pins a file (`DatasetRoot.artifact_digest`): the frame-layout file its
version links for the rendering it names. It reads while that link holds the pinned file,
whatever file the run then reads, refuses `artifact_expired` once the link names another file or
none that is served, and keys its answer apart from the same root unpinned. An unpinned root
states no pin."""

from __future__ import annotations

import io
from collections.abc import Callable
from contextvars import Context
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.analysis.recipes.root_options import RootRendering
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.analysis.roots import heads, read_effects
from dfo_apis.datasets.analysis.roots import planning as roots_planning
from dfo_apis.datasets.analysis.roots import recorded as roots_recorded
from dfo_apis.datasets.analysis.roots import source as analysis_roots
from dfo_apis.datasets.analysis.roots.heads import RequestHeads
from dfo_apis.datasets.analysis.roots.planning import RootPlanner
from dfo_apis.datasets.analysis.roots.recorded import RecordedRenderings
from dfo_apis.datasets.analysis.roots.source import LiveRootSource
from dfo_apis.datasets.analysis.roots.version_facts import VersionFacts
from dfo_apis.datasets.analysis.runner.requests import (
    DatasetRoot,
    HeadFrameUnreadable,
    HeadsUnsettled,
    PinnedFileReplaced,
    PinnedRootRevoked,
    RenderNeeded,
    RootExpired,
    RootNotStored,
    RootPin,
    SpecRoot,
)
from dfo_apis.datasets.doors.computed import analysis_routes
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.store import LiveOperationStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.operations.task_create_pool import TaskCreatePool
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets import test_analysis_cut_sums as cut_sums
from tests.apis.datasets._deps_doubles import settings_with
from tests.apis.datasets._frame_doubles import (
    FRAME1_PAST_DECODE_CAP,
    link_frame1_only,
    record_frame1_size,
)
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.doors.minting.test_definition_door_currency import _FakeHeadStore
from tests.apis.datasets.doors.minting.test_definition_door_groupby_collapse import (
    _hierarchical_code_index,
    _RenderableArtifactStore,
)
from tests.apis.datasets.serving.reads.test_serve_groupby_collapse import (
    _MEMBER_A,
    _MEMBER_B,
    _coverage_service,
    _graph,
    _mint,
    _sdmx_transport,
    _spec_id_and_sidecar,
)
from tests.apis.datasets.test_analysis_summed_roots import _old_trace as old_traces
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_PROBE_SECRET = "probe-secret"
_PIN = RootPin(spec_id="s", content_version="cv", artifact_digest="sha256:" + "a" * 64)
_BARE = {"format": "parquet", "bundle": False, "layout": "frame"}
_COLUMNS = {"columns": ["recipient_type"]}
_PLAIN: dict[str, Any] = {"columns": []}


class _Rig:
    """A Datasets client over fakes, holding one minted version `content_version` of
    `spec_id`."""

    def __init__(self, *, verifies: bool = False) -> None:
        self.store = FakeVersionRecordDatasetStore()
        self.artifacts = _RenderableArtifactStore(inventory=LiveArtifactInventory(store=self.store))
        self.client: TestClient = _client(
            graph=_graph(),
            sdmx_transport=_sdmx_transport(),
            version_store=self.store,
            artifact_store=self.artifacts,
            code_index=_hierarchical_code_index(),
            coverage=_coverage_service(),
            recipe_store=LiveRecipeStore(store=self.store),
            version_lister=LiveVersionLister(store=self.store),
            head_writer=_FakeHeadStore(),
            operation_store=LiveOperationStore(store=self.store),
            task_client=FakeTaskClient(),
            task_creates=TaskCreatePool(),
            settings=settings_with(
                DatasetsBuildSettings.from_env(), update={"verify_principal": _PROBE_SECRET}
            )
            if verifies
            else None,
        )
        spec_id, sidecar = _spec_id_and_sidecar()
        self.spec_id = spec_id
        self.content_version = _mint(self.client, spec_id=spec_id, sidecar=sidecar, options=_BARE)[
            "content_version"
        ]

    def run(
        self,
        rendering: dict[str, Any],
        *,
        pin: str | None = None,
        read: str = "version",
        group_by: tuple[str, ...] = ("stat_var",),
        verify: bool = False,
    ) -> Any:
        """Run a sum by `group_by` over the root of `rendering` pinned to `pin`, read at its
        version, as a Spec root (`read="spec"`), under `latest` (`read="latest"`) or from its
        stored head (`read="stored"`). A
        `group_by` naming no `stat_var` sums the version's StatVars (`implied_groupby`)."""
        root: dict[str, Any] = {"spec_id": self.spec_id, "rendering": rendering}
        if read != "spec":
            root["content_version"] = self.content_version
        if pin is not None:
            root["artifact_digest"] = pin
        tree = {
            "verb": "aggregate",
            "arguments": {"aggregation": "sum", "group_by": list(group_by)},
            "inputs": {"data": root},
        }
        latest = {"latest": True, "stored": "stored"}.get(read, False)
        if verify:
            return self.client.post(
                "/api/datasets/analysis",
                json={"tree": tree, "latest": latest, "verify": True},
                headers={"x-dfo-principal": _PROBE_SECRET},
            )
        return self.client.post("/api/datasets/analysis", json={"tree": tree, "latest": latest})

    def linked(self, rendering: dict[str, Any]) -> str:
        """The digest of the file the version links under `rendering`."""
        with self.store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT artifact_digest, rendering FROM datasets.version_artifact "
                "WHERE subject_id = %s AND content_version = %s",
                (self.spec_id, self.content_version),
            )
        (digest,) = [row["artifact_digest"] for row in rows if row["rendering"] == rendering]
        return digest

    def replace_in_place(self, digest: str, *, content_version: str | None = None) -> str:
        """Link the same rows under a new file in place of `digest` on `content_version`, the
        rig's version unless given, as a render under a new decode rule does once the old file
        aged out, and return the new file's digest."""
        table = pq.read_table(
            io.BytesIO(self.artifacts.get(artifact_digest=digest, tier=Tier.working))
        )
        sink = io.BytesIO()
        # Uncompressed, so the new file's digest is the same on every platform: pyarrow's gzip
        # writes other bytes on Linux than on macOS.
        pq.write_table(table, sink, compression="none")
        stored = self.artifacts.put(sink.getvalue(), tier=Tier.working)
        assert stored.digest != digest
        with self.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.version_artifact SET artifact_digest = %s "
                "WHERE subject_id = %s AND content_version = %s AND artifact_digest = %s",
                (stored.digest, self.spec_id, content_version or self.content_version, digest),
            )
        return stored.digest

    def expire(self, digest: str) -> None:
        """Age the file `digest` out of working retention."""
        with self.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
                (datetime.now(UTC) - timedelta(days=31), digest),
            )


_CUT = {**_COLUMNS, "without_party_totals": True}


def _linked_rendering(rendering: dict[str, Any]) -> dict[str, Any]:
    """The rendering the version links the frame-layout file of `rendering` under."""
    return {**_BARE, **{key: value for key, value in rendering.items() if value != []}}


# The renderings a root names, with the step's `group_by`: as read, summed by the planner over
# the version's two StatVars, and cut of party totals and summed.
_NAMED = [
    pytest.param(_COLUMNS, ("stat_var",), id="columns"),
    pytest.param(_PLAIN, ("stat_var",), id="plain"),
    pytest.param(_COLUMNS, ("recipient",), id="columns-implied-sum"),
    pytest.param(_CUT, ("recipient",), id="cut-implied-sum"),
]


_READS = ["version", "spec", "latest", "stored"]


def _pinned(rig: _Rig, rendering: dict[str, Any]) -> str:
    """Read the root of `rendering` unsummed once, so the version links its file, and return
    that file's digest."""
    assert rig.run(rendering).status_code == 200
    return rig.linked(_linked_rendering(rendering))


@pytest.mark.parametrize(("rendering", "group_by"), _NAMED)
def test_a_pinned_root_reads_while_its_rendering_links_the_file_it_pins(
    rendering: dict, group_by: tuple[str, ...]
) -> None:
    rig = _Rig()
    pin = _pinned(rig, rendering)
    unpinned = rig.run(rendering, group_by=group_by)
    assert unpinned.status_code == 200, unpinned.text

    pinned = rig.run(rendering, pin=pin, group_by=group_by)

    assert pinned.status_code == 200, pinned.text
    assert pinned.json()["ref"] == unpinned.json()["ref"]


def _refused_newest(rig: _Rig, response: Any, *, status: int = 410) -> None:
    """The pin held but the read failed: the caller fetches the dataset's newest version and
    pins from that."""
    assert response.status_code == status, response.text
    problem = response.json()
    assert problem["retry_mode"] == "correct_and_retry"
    assert problem["fix"] == {
        "call": "fetch",
        "advice": "newest",
        "spec_id": rig.spec_id,
        "content_version": rig.content_version,
    }


def _refused_fix(
    rig: _Rig, response: Any, *, pin: str, linked: str | None, read: str = "version"
) -> None:
    """The link moved: a root reading the version it posts fetches that version, and one
    reading the version its dataset resolved to fetches the newest."""
    assert response.status_code == 410, response.text
    problem = response.json()
    assert (problem["code"], problem["retry_mode"]) == ("artifact_expired", "correct_and_retry")
    assert problem["fix"] == {
        "call": "fetch",
        "advice": "same_version" if read == "version" else "newest",
        "spec_id": rig.spec_id,
        "content_version": rig.content_version,
        "artifact_digest": pin,
        "linked": linked,
    }


@pytest.mark.parametrize("read", _READS)
@pytest.mark.parametrize(("rendering", "group_by"), _NAMED)
def test_a_root_pinned_to_a_file_replaced_in_place_refuses_unless_it_reads_the_stored_frame(
    rendering: dict, group_by: tuple[str, ...], read: str
) -> None:
    """The version links the same rows under a new file, so the frame the pin named is gone:
    a pinned root that reads the file refuses, naming both files, though its answer is
    stored, while the unpinned root and a root pinned to the new file read. A bare root
    naming no columns reads the version's stored frame, whose rows the version fixes, so it
    reads under either pin."""
    rig = _Rig()
    old = _pinned(rig, rendering)
    assert rig.run(rendering, pin=old, read=read, group_by=group_by).status_code == 200
    new = rig.replace_in_place(old)

    refused = rig.run(rendering, pin=old, read=read, group_by=group_by)

    if rendering is _PLAIN:
        assert refused.status_code == 200, refused.text
    else:
        _refused_fix(rig, refused, pin=old, linked=new, read=read)
    assert rig.run(rendering, read=read, group_by=group_by).status_code == 200
    assert rig.run(rendering, pin=new, read=read, group_by=group_by).status_code == 200


@pytest.mark.parametrize(
    ("passes", "group_by"),
    [
        pytest.param("prepared", ("stat_var",), id="run-after-a-prepared-keying"),
        pytest.param("count", ("stat_var",), id="after-a-count-pass"),
        pytest.param("count", ("recipient",), id="implied-sum-after-a-count-pass"),
        pytest.param("anchor", (), id="anchor-after-its-keying"),
        pytest.param("verify", ("stat_var",), id="verification-after-a-count-pass"),
    ],
)
def test_a_link_replaced_after_the_pin_is_checked_is_never_read_under_it(
    passes: str, group_by: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The version links a new file in place of the pinned one right after the request first
    looks the link up. Every later pass checks the link again and refuses for the pin, naming
    the new file, before it reads anything more: the run of a request keying prepared, the
    run of one keyed while the StatVars of a version minted before traces counted
    observations wait on a count from its stored frame, which it never counts, and an
    anchor's read of a Spec root after its keying. A verification names the root unavailable
    with the same fix. No read fetches the new file."""
    if passes in {"count", "verify"}:
        old_traces(monkeypatch)
        monkeypatch.setattr(LiveVersionLister, "record_frame_stat_vars", lambda *_, **__: None)
    rig = _Rig(verifies=passes == "verify")
    old = _pinned(rig, _COLUMNS)
    replaced: list[str] = []
    looked_up = analysis_roots.head_rendering

    def flipping(**kwargs: Any) -> Any:
        manifest = looked_up(**kwargs)
        if not replaced:
            replaced.append(rig.replace_in_place(old))
        return manifest

    monkeypatch.setattr(analysis_roots, "head_rendering", flipping)
    monkeypatch.setattr(roots_planning, "head_rendering", flipping)
    counted: list[str] = []
    stored_stat_vars = VersionFacts.stored_stat_vars

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        counted.append("count")
        return stored_stat_vars(self, *args, **kwargs)

    monkeypatch.setattr(VersionFacts, "stored_stat_vars", counting)
    fetched: list[str] = []
    get = rig.artifacts.get

    def fetching(*, artifact_digest: str, tier: Tier) -> bytes:
        fetched.append(artifact_digest)
        return get(artifact_digest=artifact_digest, tier=tier)

    monkeypatch.setattr(rig.artifacts, "get", fetching)

    if passes == "anchor":
        root = {"spec_id": rig.spec_id, "rendering": _COLUMNS, "artifact_digest": old}
        response = rig.client.post(
            "/api/datasets/analysis/anchor",
            json={"roots": [root], "populations": [{"spec_id": rig.spec_id, "bindings": {}}]},
        )
    else:
        response = rig.run(_COLUMNS, pin=old, group_by=group_by, verify=passes == "verify")

    (new,) = replaced
    if passes == "verify":
        assert response.status_code == 200, response.text
        (unavailable,) = response.json()["unavailable_roots"]
        assert unavailable["fix"]["linked"] == new
    else:
        _refused_fix(
            rig, response, pin=old, linked=new, read="spec" if passes == "anchor" else "version"
        )
    assert counted == []
    assert new not in fetched


def test_a_root_pinned_to_a_replaced_file_refuses_for_its_pin_before_its_frame_s_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sum the planner implies over a version minted before traces counted observations
    reads its StatVars from the stored frame, a frame1 document past its decode bound, which
    refuses `over_ceiling`. The pin is checked before that read, so a root pinned to a file the
    version no longer links refuses for its pin, with the fix that clears it."""
    old_traces(monkeypatch)
    monkeypatch.setattr(LiveVersionLister, "record_frame_stat_vars", lambda *_, **__: None)
    rig = _Rig()
    old = _pinned(rig, _COLUMNS)
    new = rig.replace_in_place(old)
    frame1 = link_frame1_only(
        rig.store, rig.artifacts, subject_id=rig.spec_id, content_version=rig.content_version
    )
    record_frame1_size(rig.store, digest=frame1, size_bytes=FRAME1_PAST_DECODE_CAP)

    unpinned = rig.run(_COLUMNS, group_by=("recipient",))
    refused = rig.run(_COLUMNS, pin=old, group_by=("recipient",))

    assert unpinned.status_code == 422, unpinned.text
    assert unpinned.json()["code"] == "over_ceiling"
    _refused_fix(rig, refused, pin=old, linked=new)


_CUT_GRAIN = ["stat_var", "provider", "recipient", "time_period", "unit", "provenance", "value"]


@pytest.mark.parametrize(
    "request_kind",
    [
        "rank-unsummed",
        "anchor",
        "rank-unsummed-stat-vars-in-the-frame",
        "sum-from-the-base-refused",
    ],
)
def test_a_root_of_a_cut_version_read_unsummed_refuses_for_its_pin_before_any_read(
    request_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root of the version a party-totals cut minted, pinned to a file that version does not
    link, refuses for its pin once it is known to read the cut's rows unsummed: ranked by
    StatVar, so the planner implies no sum; read by an anchor with no path words; ranked over
    a version minted before traces counted observations, whose StatVars only the stored frame
    names, which is never read; or summed from the base where a refusal recorded for that sum
    leaves it unsummed. Nothing reads or records StatVars from a frame first."""
    if request_kind == "rank-unsummed-stat-vars-in-the-frame":
        old_traces(monkeypatch)
    rig = _cut_rig()
    if request_kind == "sum-from-the-base-refused":
        recorded = VersionFacts.recorded_refusal

        def refused_at_the_base(self: Any, spec_id: str, version: str, options: Any) -> Any:
            if version != rig.content_version:
                return {"axis": "testAxis", "precondition": "summable"}
            return recorded(self, spec_id, version, options)

        monkeypatch.setattr(VersionFacts, "recorded_refusal", refused_at_the_base)
    made = _writes(monkeypatch)
    counted: list[str] = []
    stored_stat_vars = VersionFacts.stored_stat_vars

    def counting(self: Any, *args: Any, **kwargs: Any) -> Any:
        counted.append("count")
        return stored_stat_vars(self, *args, **kwargs)

    monkeypatch.setattr(VersionFacts, "stored_stat_vars", counting)
    root = {
        "spec_id": rig.spec_id,
        "content_version": rig.content_version,
        "rendering": {"columns": _CUT_GRAIN, "without_party_totals": True},
        "artifact_digest": "sha256:" + "0" * 64,
    }
    if request_kind == "anchor":
        response = rig.client.post(
            "/api/datasets/analysis/anchor",
            json={"roots": [root], "populations": [{"spec_id": rig.spec_id, "bindings": {}}]},
        )
    else:
        rank_by = ["provider"] if request_kind == "sum-from-the-base-refused" else []
        tree = {
            "verb": "rank",
            "arguments": {"rank_by": rank_by or ["stat_var", "provider"], "aggregation": "sum"},
            "inputs": {"data": root},
        }
        response = rig.client.post("/api/datasets/analysis", json={"tree": tree})

    assert (response.status_code, response.json()["code"]) == (410, "artifact_expired")
    assert response.json()["fix"]["linked"] is None
    assert counted == []
    assert "record_frame_stat_vars" not in made


@pytest.mark.parametrize(
    "rendering",
    [
        pytest.param({"columns": []}, id="frame-implied"),
        pytest.param({"columns": _CUT_GRAIN}, id="columns-implied"),
        pytest.param(
            {"columns": _CUT_GRAIN, "groupby": {"by": ["stat_var"], "op": "sum"}},
            id="columns-stated",
        ),
    ],
)
def test_a_root_of_a_cut_version_pinned_to_its_file_reads_the_cut_summed_from_its_base(
    rendering: dict[str, Any],
) -> None:
    """A rank over the version a party-totals cut minted sums its two StatVars, implied or
    stated, read with the cut from the cut's base (`RootPlanner.cut_base`). The pin names
    the cut version's file of the cut rendering, and the root reads no file of that version,
    only rows the cut version fixes, so the pin vouches for the version at resolution and the
    run reads as the unpinned one does, with columns or without, and still does once the
    version links another file in the pin's place."""
    store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=cut_sums._graph(),
        sdmx_transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                text=cut_sums._CSV,
                headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            )
        ),
        version_store=store,
        code_index=cut_sums._code_index(),
        coverage=cut_sums._coverage_service(),
        head_writer=_FakeHeadStore(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id = recompute_identity(cut_sums._IDENTITY).spec_id
    sidecar = {"schema_version": 1, "spec_id": spec_id, "identity": cut_sums._IDENTITY}
    cut_options = {**_BARE, "without_party_totals": True}
    cut = cut_sums._mint(client, spec_id=spec_id, sidecar=sidecar, options=cut_options)
    (pin,) = [
        artifact["artifact_digest"]
        for artifact in cut["artifacts"]
        if artifact["rendering"] == cut_options
    ]

    def ranked(**pinned: str) -> Any:
        root = {
            "spec_id": spec_id,
            "content_version": cut["content_version"],
            "rendering": {**rendering, "without_party_totals": True},
            **pinned,
        }
        tree = {
            "verb": "rank",
            "arguments": {"rank_by": ["provider"], "aggregation": "sum"},
            "inputs": {"data": root},
        }
        return client.post("/api/datasets/analysis", json={"tree": tree})

    unpinned = ranked()
    pinned = ranked(artifact_digest=pin)

    assert unpinned.status_code == 200, unpinned.text
    assert pinned.status_code == 200, pinned.text
    assert pinned.json()["ref"] == unpinned.json()["ref"]
    assert [summed["count"] for summed in pinned.json()["stat_vars_summed"]] == [2]
    with store.transaction() as tx:
        (other,) = [
            row["artifact_digest"]
            for row in tx.fetch_all(
                "SELECT artifact_digest, rendering FROM datasets.version_artifact "
                "WHERE content_version = %s",
                (cut["content_version"],),
            )
            if row["rendering"] == {"format": "frame"}
        ]
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_artifact SET artifact_digest = %s "
            "WHERE content_version = %s AND artifact_digest = %s",
            (other, cut["content_version"], pin),
        )
    relinked = ranked(artifact_digest=pin)
    assert relinked.status_code == 200, relinked.text
    assert relinked.json()["ref"] == unpinned.json()["ref"]


@pytest.mark.parametrize("read", _READS)
@pytest.mark.parametrize("rendering", [_COLUMNS, _PLAIN], ids=["columns", "plain"])
def test_a_root_pinned_to_a_file_that_aged_out_refuses_unless_it_reads_the_stored_frame(
    rendering: dict[str, Any], read: str
) -> None:
    """The rendering's file is no longer served. A root that reads the file refuses for its
    pin, though a render would make the same bytes again. A bare root naming no columns reads
    its version's stored frame, which the pin vouches for while the version links the pinned
    file, served or not, so it still answers."""
    rig = _Rig()
    pin = _pinned(rig, rendering)
    rig.expire(pin)

    response = rig.run(rendering, pin=pin, read=read)

    if rendering is _PLAIN:
        assert response.status_code == 200, response.text
    else:
        _refused_fix(rig, response, pin=pin, linked=None, read=read)


def test_a_root_pinned_to_a_sum_whose_file_aged_out_refuses_under_latest_stored() -> None:
    """Under `latest: "stored"` a recorded sum whose file is not served would be rendered when
    the root is located (`_deferred`). A root pinned to that file refuses instead, since no
    servable link holds the pin."""
    rig = _Rig()
    rendering = {"columns": ["recipient_type"], "groupby": {"by": ["time_period"], "op": "sum"}}
    assert rig.run(rendering, read="stored").status_code == 200
    with rig.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest, rendering FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version <> %s",
            (rig.spec_id, rig.content_version),
        )
    (pin,) = [row["artifact_digest"] for row in rows if "columns" in row["rendering"]]
    assert rig.run(rendering, pin=pin, read="stored").status_code == 200
    rig.expire(pin)

    refused = rig.run(rendering, pin=pin, read="stored")

    _refused_fix(rig, refused, pin=pin, linked=None, read="stored")


def _gone(rig: _Rig, digest: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Delete the object of `digest` while its location row persists."""
    get = rig.artifacts.get

    def missing(*, artifact_digest: str, tier: Tier) -> bytes:
        if artifact_digest == digest:
            raise ArtifactNotFoundError(digest=digest, tier=tier)
        return get(artifact_digest=artifact_digest, tier=tier)

    monkeypatch.setattr(rig.artifacts, "get", missing)


@pytest.mark.parametrize(
    ("rendering", "group_by", "lost", "read"),
    [
        pytest.param(_COLUMNS, ("stat_var",), "file", "version", id="file-gone"),
        pytest.param(_PLAIN, ("stat_var",), "frame-aged", "version", id="stored-frame-aged-out"),
        pytest.param(_COLUMNS, ("recipient",), "frame-aged", "version", id="sum-of-aged-out-frame"),
        pytest.param(_PLAIN, ("stat_var",), "frame-gone", "version", id="stored-frame-gone"),
        pytest.param(_PLAIN, ("stat_var",), "frame-gone", "spec", id="head-frame-gone"),
    ],
)
def test_a_pinned_root_whose_read_finds_its_file_or_frame_gone_names_the_pin_in_its_fix(
    rendering: dict,
    group_by: tuple[str, ...],
    lost: str,
    read: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The link still holds the pinned file, but the read cannot: the file's object is gone,
    or the stored frame the run reads, or sums, aged out or lost its object. A pinned root's
    refusal names a fetch of the dataset's newest version, since `latest` holds the same pin
    and the same version links the same file."""
    rig = _Rig()
    pin = _pinned(rig, rendering)
    frame = rig.linked({"format": "frame"})
    if lost == "file":
        _gone(rig, pin, monkeypatch)
    elif lost == "frame-aged":
        rig.expire(frame)
    else:
        _gone(rig, frame, monkeypatch)

    refused = rig.run(rendering, pin=pin, group_by=group_by, read=read)

    _refused_newest(rig, refused)
    assert refused.json()["code"] == "artifact_expired"


@pytest.mark.parametrize("lost", ["plan", "render"])
def test_a_verification_of_a_pinned_sum_whose_frame_is_gone_refuses_with_the_pin(
    lost: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A verification makes a sum the planner implies in memory from the version's stored
    frame (`render` false). With that frame aged out the plan finds none, and with its bytes
    gone the in-memory render makes nothing; either way the root is unavailable, refused with
    a pinned root's fix."""
    rig = _Rig(verifies=True)
    pin = _pinned(rig, _COLUMNS)
    if lost == "plan":
        rig.expire(rig.linked({"format": "frame"}))
    else:
        monkeypatch.setattr(analysis_roots, "render_unstored", lambda **_: None)

    verified = rig.run(_COLUMNS, pin=pin, group_by=("recipient",), verify=True)

    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert body["outcome"] == "roots_unavailable", body
    assert [(root["code"], root["fix"]) for root in body["unavailable_roots"]] == [
        (
            "artifact_expired",
            {
                "call": "fetch",
                "advice": "newest",
                "spec_id": rig.spec_id,
                "content_version": rig.content_version,
            },
        )
    ]


def test_a_verification_names_the_fix_of_a_pinned_root_whose_link_moved() -> None:
    """A verified root pinned to a file the version no longer links carries the fix that
    fetches the same version, with both digests; the same root unpinned carries none."""
    rig = _Rig(verifies=True)
    old = _pinned(rig, _COLUMNS)
    new = rig.replace_in_place(old)

    pinned = rig.run(_COLUMNS, pin=old, verify=True)
    unpinned = rig.run(_COLUMNS, verify=True)

    assert pinned.status_code == unpinned.status_code == 200, pinned.text
    assert [root["fix"] for root in pinned.json()["unavailable_roots"]] == [
        {
            "call": "fetch",
            "advice": "same_version",
            "spec_id": rig.spec_id,
            "content_version": rig.content_version,
            "artifact_digest": old,
            "linked": new,
        }
    ]
    assert unpinned.json()["unavailable_roots"] == []


def test_a_verification_names_a_pinned_and_an_unpinned_root_of_one_version_apart() -> None:
    """Two roots of one version, one pinned, both read the stored frame, which aged out. Each
    is named unavailable, the pinned one with its fix."""
    rig = _Rig(verifies=True)
    pin = _pinned(rig, _PLAIN)
    rig.expire(rig.linked({"format": "frame"}))
    root = {"spec_id": rig.spec_id, "content_version": rig.content_version, "rendering": _PLAIN}
    tree = {
        "verb": "sum_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {"data": {**root, "artifact_digest": pin}, "other": root},
    }

    verified = rig.client.post(
        "/api/datasets/analysis",
        json={"tree": tree, "verify": True},
        headers={"x-dfo-principal": _PROBE_SECRET},
    )

    assert verified.status_code == 200, verified.text
    assert [root.get("fix") for root in verified.json()["unavailable_roots"]] == [
        {
            "call": "fetch",
            "advice": "newest",
            "spec_id": rig.spec_id,
            "content_version": rig.content_version,
        },
        None,
    ]


def test_a_pinned_root_whose_version_is_not_stored_refuses_with_a_fetch_of_the_newest() -> None:
    rig = _Rig()
    pin = _pinned(rig, _COLUMNS)
    rig.content_version = "cv_" + "0" * 32

    refused = rig.run(_COLUMNS, pin=pin)

    _refused_newest(rig, refused, status=404)
    assert refused.json()["code"] == "snapshot_not_found"


def _renewed_once(made: list[str]) -> None:
    """Assert the request renewed at least one file and none twice (`_writes`)."""
    renewed = [write for write in made if write.startswith("renewed ")]
    assert renewed
    assert len(renewed) == len(set(renewed))


def _writes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Count every write a root's read makes: a read marked for render ahead, a file renewed,
    each renewal also listed as `renewed <digest>`, a version's StatVars recorded."""
    made: list[str] = []
    for name in ("mark_root_read", "mark_recorded_read", "renew_if_expiring"):
        write = getattr(read_effects, name)

        def counted(*args: Any, _write: Any = write, _name: str = name, **kwargs: Any) -> Any:
            made.append(_name)
            if _name == "renew_if_expiring":
                made.append(f"renewed {args[1].artifact_digest}")
            return _write(*args, **kwargs)

        monkeypatch.setattr(read_effects, name, counted)
    record = LiveVersionLister.record_frame_stat_vars

    def recorded(self: Any, *args: Any, **kwargs: Any) -> Any:
        made.append("record_frame_stat_vars")
        return record(self, *args, **kwargs)

    monkeypatch.setattr(LiveVersionLister, "record_frame_stat_vars", recorded)
    return made


_SUMMED = {"columns": ["recipient_type"], "groupby": {"by": ["time_period"], "op": "sum"}}
_SUMMED_FRAME = {"columns": [], "groupby": {"by": ["time_period"], "op": "sum"}}


@pytest.mark.parametrize(
    ("rendering", "group_by"),
    [
        pytest.param(_COLUMNS, ("stat_var",), id="linked"),
        pytest.param(_SUMMED, ("stat_var",), id="recorded"),
        pytest.param(_COLUMNS, ("recipient",), id="stat-vars-read-from-the-frame"),
    ],
)
def test_a_pinned_root_refused_for_a_replaced_file_writes_nothing(
    rendering: dict, group_by: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pin is checked against the link the read looks up before the read marks it or renews
    its files, and before a sum's StatVars are read from the version's stored frame, which
    records them: a version minted before traces counted observations, whose StatVars no
    read recorded. So a refused root writes nothing, where the same read unpinned writes. A
    root pinned to the file now linked makes the writes the same read unpinned makes."""
    old_trace = group_by != ("stat_var",)
    if old_trace:
        old_traces(monkeypatch)
        monkeypatch.setattr(LiveVersionLister, "record_frame_stat_vars", lambda *_, **__: None)
    rig = _Rig()
    assert rig.run(rendering).status_code == 200
    with rig.store.transaction() as tx:
        (version, old) = next(
            (row["content_version"], row["artifact_digest"])
            for row in tx.fetch_all(
                "SELECT content_version, artifact_digest, rendering "
                "FROM datasets.version_artifact WHERE subject_id = %s",
                (rig.spec_id,),
            )
            if row["rendering"].get("columns") == ["recipient_type"]
            and ("groupby" in row["rendering"]) == ("groupby" in rendering)
        )
    new = rig.replace_in_place(old, content_version=version)
    made = _writes(monkeypatch)

    refused = rig.run(rendering, pin=old, group_by=group_by)

    assert refused.status_code == 410, refused.text
    assert refused.json()["fix"]["linked"] == new
    assert made == []
    assert rig.run(rendering, group_by=group_by).status_code == 200
    assert made != []
    assert ("record_frame_stat_vars" in made) == old_trace
    made.clear()
    assert rig.run(rendering, pin=new, group_by=group_by).status_code == 200
    held = sorted(made)
    made.clear()
    assert rig.run(rendering, group_by=group_by).status_code == 200
    assert held == sorted(made)


def test_a_pinned_sum_rendered_again_under_latest_stored_from_an_aged_out_frame_fetches_newest() -> (
    None
):
    """Under `latest: "stored"` a recorded sum whose file is not served is rendered when the
    root is located (`_rendered`). The pin holds on the named rendering, but the stored frame
    the render reads aged out, so the root refuses with a fetch of the newest version."""
    rig = _Rig()
    pin = _pinned(rig, _COLUMNS)
    assert rig.run(_COLUMNS, group_by=("recipient",), read="stored").status_code == 200
    with rig.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest, rendering FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version <> %s",
            (rig.spec_id, rig.content_version),
        )
    (summed,) = [row["artifact_digest"] for row in rows if "columns" in row["rendering"]]
    rig.expire(summed)
    rig.expire(rig.linked({"format": "frame"}))

    refused = rig.run(_COLUMNS, pin=pin, group_by=("recipient",), read="stored")

    _refused_newest(rig, refused)


@pytest.mark.parametrize("read", ["version", "stored"])
def test_a_root_pinned_to_a_recorded_sum_whose_frame_aged_out_reads_its_served_file(
    read: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The version a stated sum recorded still links and serves its file, kept fresh, though
    its stored frame aged out. That file is the one the pin names, so the root reads it. The
    same root unpinned reads nothing of that version, so its manifest is never built."""
    built: list[str] = []
    narrowed = roots_recorded.servable_snapshot_manifest

    def building(*args: Any, **kwargs: Any) -> Any:
        built.append(kwargs["content_version"])
        return narrowed(*args, **kwargs)

    monkeypatch.setattr(roots_recorded, "servable_snapshot_manifest", building)
    rig = _Rig()
    assert rig.run(_SUMMED, read=read).status_code == 200
    with rig.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest, rendering FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version <> %s",
            (rig.spec_id, rig.content_version),
        )
    (pin,) = [row["artifact_digest"] for row in rows if "columns" in row["rendering"]]
    (frame,) = [row["artifact_digest"] for row in rows if row["rendering"] == {"format": "frame"}]
    rig.expire(frame)

    pinned = rig.run(_SUMMED, pin=pin, read=read)
    assert pinned.status_code == 200, pinned.text
    assert built != []
    built.clear()

    assert rig.run(_SUMMED, read=read).status_code == 200
    assert built == []


@pytest.mark.parametrize(
    ("refusal", "advice"),
    [
        pytest.param(PinnedFileReplaced(pin=_PIN, linked=None), "same_version", id="link-moved"),
        pytest.param(
            PinnedFileReplaced(pin=replace(_PIN, posted=False), linked=None),
            "newest",
            id="link-moved-under-a-resolved-version",
        ),
        pytest.param(
            RootExpired(spec_id="s", content_version="cv", reason="gone", pin=_PIN),
            "newest",
            id="read-failed",
        ),
        pytest.param(
            HeadFrameUnreadable(
                spec_id="s", content_version="cv", artifact_digest="d", reason="gone", pin=_PIN
            ),
            "newest",
            id="head-frame-unreadable",
        ),
        pytest.param(
            RootNotStored(spec_id="s", content_version="cv", reason="none", pin=_PIN),
            "newest",
            id="not-stored",
        ),
        pytest.param(
            PinnedRootRevoked(
                SnapshotRevoked(id="s", content_version="cv", reason=None),
                artifact_digest="d",
            ),
            "newest",
            id="revoked",
        ),
    ],
)
def test_a_pinned_refusal_says_what_its_fix_advises(refusal: Any, advice: str) -> None:
    assert refusal.fix["advice"] == advice
    assert refusal.fix["content_version"] == "cv"


_OTHER = "sha256:" + "f" * 64


@pytest.mark.parametrize(
    ("read", "decode"),
    [
        pytest.param("version", "same", id="rendered-again"),
        pytest.param("stored", "same", id="rendered-when-located"),
        pytest.param("verify", "same", id="made-in-memory"),
        pytest.param("version", "new", id="rendered-under-a-new-decode-rule"),
        pytest.param("stored", "new", id="rendered-under-a-new-decode-rule-when-located"),
    ],
)
def test_a_root_pinned_to_a_recorded_sum_of_the_stored_frame_reads_it_rendered_again(
    read: str, decode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stated sum that names no columns reads its recorded version's stored frame, which
    aged out. The pin vouches for the version at resolution, and the frame is rendered again
    as an unpinned root's is: on resolve, when the root is located under `latest: "stored"`,
    or in memory by a verification. A frame rendered again under a new decode rule, which
    links a file other than the pinned one, still answers, since the root reads rows the
    version fixes and no file."""
    rig = _Rig(verifies=read == "verify")
    assert (
        rig.run(_SUMMED_FRAME, read="stored" if read == "stored" else "version").status_code == 200
    )
    version, pin, frame = _recorded_sum(rig, _SUMMED_FRAME)
    rig.expire(frame)
    if decode == "new":
        rig.replace_in_place(pin, content_version=version)
    rendered: list[str] = []
    rendering = analysis_roots.head_rendering
    unstored = analysis_roots.render_unstored

    def rendering_again(**kwargs: Any) -> Any:
        if kwargs["render"]:
            rendered.append("stored")
        return rendering(**kwargs)

    def made_in_memory(**kwargs: Any) -> Any:
        rendered.append("in memory")
        return unstored(**kwargs)

    monkeypatch.setattr(analysis_roots, "head_rendering", rendering_again)
    monkeypatch.setattr(roots_planning, "head_rendering", rendering_again)
    monkeypatch.setattr(analysis_roots, "render_unstored", made_in_memory)

    pinned = rig.run(_SUMMED_FRAME, pin=pin, read=read, verify=read == "verify")

    assert pinned.status_code == 200, pinned.text
    assert pinned.json().get("unavailable_roots", []) == []
    assert rendered != []


def test_a_verification_names_a_pinned_root_whose_version_was_taken_down_with_its_fix() -> None:
    """A version taken down refuses `snapshot_revoked`. The pinned root is listed with the
    `newest` advice, apart from the same root unpinned."""
    rig = _Rig(verifies=True)
    pin = _pinned(rig, _COLUMNS)
    with rig.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, %s)",
            (rig.spec_id, rig.content_version, "takedown", "2026-01-01T00:00:00+00:00"),
        )
    root = {"spec_id": rig.spec_id, "content_version": rig.content_version, "rendering": _COLUMNS}
    tree = {
        "verb": "sum_of",
        "arguments": {"on": ["recipient"]},
        "inputs": {"data": {**root, "artifact_digest": pin}, "other": root},
    }

    verified = rig.client.post(
        "/api/datasets/analysis",
        json={"tree": tree, "verify": True},
        headers={"x-dfo-principal": _PROBE_SECRET},
    )

    assert verified.status_code == 200, verified.text
    assert [(root["code"], root.get("fix")) for root in verified.json()["unavailable_roots"]] == [
        (
            "snapshot_revoked",
            {
                "call": "fetch",
                "advice": "newest",
                "spec_id": rig.spec_id,
                "content_version": rig.content_version,
            },
        ),
        ("snapshot_revoked", None),
    ]


def test_an_unpinned_read_queues_its_renewal_before_the_link_is_looked_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unpinned root over a recorded sum whose file aged out, its frame served, renews the
    frame before it looks up the version's own link, so a lookup that fails leaves the renewal
    queued. Only a pinned root holds its writes until the link holds the pin."""
    rig = _Rig()
    assert rig.run(_SUMMED).status_code == 200
    with rig.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest, rendering FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version <> %s",
            (rig.spec_id, rig.content_version),
        )
    (summed,) = [row["artifact_digest"] for row in rows if "columns" in row["rendering"]]
    rig.expire(summed)
    made = _writes(monkeypatch)

    def failing(**_: Any) -> Any:
        raise RuntimeError("the link lookup failed")

    monkeypatch.setattr(analysis_roots, "head_rendering", failing)
    monkeypatch.setattr(roots_planning, "head_rendering", failing)

    # Another step over the root, so no stored answer serves it.
    failed = rig.run(_SUMMED, group_by=("time_period",))

    assert failed.status_code == 500, failed.text
    assert "renew_if_expiring" in made


def test_a_pinned_and_an_unpinned_root_share_no_stored_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unpinned run stores its answer under its request key. The same root pinned keys
    apart, so it computes, reading its root, and stores its own answer."""
    rig = _Rig()
    pin = _pinned(rig, _COLUMNS)
    reads: list[object] = []
    read = LiveRootSource.read

    def counted(self: LiveRootSource, root: Any) -> Any:
        reads.append(None if root.pinned is None else root.pinned.artifact_digest)
        return read(self, root)

    monkeypatch.setattr(LiveRootSource, "read", counted)

    assert rig.run(_COLUMNS).status_code == 200
    assert reads == []
    assert rig.run(_COLUMNS, pin=pin).status_code == 200
    assert reads == [pin]
    assert rig.run(_COLUMNS, pin=pin).status_code == 200
    assert reads == [pin]


@pytest.mark.parametrize(
    "root",
    [
        DatasetRoot(spec_id="spec_" + "a" * 32, content_version="cv_" + "1" * 32),
        SpecRoot(spec_id="spec_" + "a" * 32, rendering=RootRendering(columns=())),
    ],
    ids=["dataset", "spec"],
)
def test_an_unpinned_root_states_no_artifact_digest(root: DatasetRoot | SpecRoot) -> None:
    """A root's JSON form tells request roots apart (`analysis._root_key`), so an unpinned
    root's form holds no `artifact_digest` member."""
    assert "artifact_digest" not in root.model_dump()
    assert "artifact_digest" not in root.model_dump_json()


@pytest.mark.parametrize("digest", ["sha256:abc", "92d90fbe" * 8, "sha256:" + "G" * 64])
def test_a_pin_that_is_no_sha256_digest_is_refused(digest: str) -> None:
    rig = _Rig()

    refused = rig.run(_COLUMNS, pin=digest)

    assert refused.status_code == 400, refused.text
    assert refused.json()["code"] == "request_invalid"


def _between_keying_and_the_run(monkeypatch: pytest.MonkeyPatch) -> list[Callable[[], None]]:
    """Run each change queued on the list returned once a request is keyed, before its run
    starts. Called before the rig is made, whose door binds the run then."""
    queued: list[Callable[[], None]] = []
    run = analysis_routes.analysis_job

    def changed(**kwargs: Any) -> Any:
        while queued:
            queued.pop()()
        return run(**kwargs)

    monkeypatch.setattr(analysis_routes, "analysis_job", changed)
    return queued


def _revoke(rig: _Rig, content_version: str, *, under: str | None = None) -> None:
    """Take `content_version` down under `under`, the rig's own id unless given."""
    with rig.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, %s)",
            (under or rig.spec_id, content_version, "taken down", datetime.now(UTC)),
        )


def _recorded_sum(rig: _Rig, rendering: dict[str, Any]) -> tuple[str, str, str]:
    """The version a stated sum of `rendering` recorded, its file of `rendering` and its
    stored frame."""
    with rig.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT content_version, artifact_digest, rendering FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version <> %s",
            (rig.spec_id, rig.content_version),
        )
    (version, pin) = next(
        (row["content_version"], row["artifact_digest"])
        for row in rows
        if (
            "columns" in row["rendering"]
            if rendering["columns"]
            else row["rendering"].get("layout") == "frame"
        )
    )
    (frame,) = [row["artifact_digest"] for row in rows if row["rendering"] == {"format": "frame"}]
    return version, pin, frame


@pytest.mark.parametrize(
    ("change", "rendering"),
    [
        pytest.param("takedown", _SUMMED, id="version-taken-down"),
        pytest.param("frame-aged", _SUMMED_FRAME, id="recorded-frame-aged-out"),
    ],
)
def test_a_change_between_keying_and_the_run_is_read_as_the_unpinned_root_reads_it(
    change: str, rendering: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stated sum over a version minted before traces counted observations is keyed while
    its StatVars wait on a count from the stored frame, and run on a source of its own. Between
    the two the version is taken down, or the stored frame of the recorded sum a `columns: []`
    root reads ages out. The run checks the pin again and reads the versions' state again,
    so the pinned root answers as the unpinned one does: the takedown refuses, the
    pinned refusal with its fix, and the aged frame is rendered again."""
    old_traces(monkeypatch)
    monkeypatch.setattr(LiveVersionLister, "record_frame_stat_vars", lambda *_, **__: None)

    def answered(*, pinned: bool) -> tuple[_Rig, Any]:
        queued = _between_keying_and_the_run(monkeypatch)
        rig = _Rig()
        assert rig.run(rendering, group_by=("time_period",)).status_code == 200
        _, pin, frame = _recorded_sum(rig, rendering)
        if change == "takedown":
            queued.append(lambda: _revoke(rig, rig.content_version))
        else:
            queued.append(lambda: rig.expire(frame))
        response = rig.run(rendering, pin=pin if pinned else None)
        assert queued == []
        return rig, response

    _, unpinned = answered(pinned=False)
    rig, pinned = answered(pinned=True)

    if change == "takedown":
        assert (unpinned.status_code, unpinned.json()["code"]) == (410, "snapshot_revoked")
        assert "fix" not in unpinned.json()
        assert (pinned.status_code, pinned.json()["code"]) == (410, "snapshot_revoked")
        assert pinned.json()["retry_mode"] == "correct_and_retry"
        assert pinned.json()["fix"] == {
            "call": "fetch",
            "advice": "newest",
            "spec_id": rig.spec_id,
            "content_version": rig.content_version,
        }
    else:
        assert unpinned.status_code == pinned.status_code == 200, pinned.text
        assert pinned.json()["ref"]["members"] == unpinned.json()["ref"]["members"]


def test_a_link_replaced_between_a_prepared_keying_and_the_run_refuses_for_the_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stated sum read at its version is keyed and prepared from records, pinned to the
    recorded sum's file. Between keying and the run the version links another file in the
    pin's place. The run checks the pin again, so it refuses with a fetch of the same
    version naming the file linked now, where the stale keying would read the old file."""
    queued = _between_keying_and_the_run(monkeypatch)
    prepared: list[bool] = []
    run = analysis_routes.analysis_job

    def noted(**kwargs: Any) -> Any:
        prepared.append(kwargs["keyed"].prepared is not None)
        return run(**kwargs)

    monkeypatch.setattr(analysis_routes, "analysis_job", noted)
    rig = _Rig()
    assert rig.run(_SUMMED, group_by=("time_period",)).status_code == 200
    version, pin, _ = _recorded_sum(rig, _SUMMED)
    prepared.clear()
    replaced: list[str] = []
    queued.append(lambda: replaced.append(rig.replace_in_place(pin, content_version=version)))

    response = rig.run(_SUMMED, pin=pin, group_by=("time_period",))

    assert prepared == [True]
    assert (response.status_code, response.json()["code"]) == (410, "artifact_expired")
    assert response.json()["fix"] == {
        "call": "fetch",
        "advice": "same_version",
        "spec_id": rig.spec_id,
        "content_version": rig.content_version,
        "artifact_digest": pin,
        "linked": replaced[0],
    }


def test_a_pinned_run_prepared_again_reads_the_heads_keying_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request with a pinned dataset root and an unpinned Spec root is keyed and prepared
    from records, then prepared again by its run so the pin is checked again. Between the two
    a fresh head is recorded for the Spec root's dataset. The run reads the version keying
    read, so it never looks the head up again and answers as keyed."""
    queued = _between_keying_and_the_run(monkeypatch)
    rig = _Rig()
    assert rig.run(_SUMMED, group_by=("time_period",)).status_code == 200
    _, pin, _ = _recorded_sum(rig, _SUMMED)
    looked_up: list[str] = []
    fresh = heads.fresh_head_version

    def recorded_after_keying(served: Any, **kwargs: Any) -> Any:
        looked_up.append(served.spec_id)
        return "cv_" + "f" * 32

    def head_recorded() -> None:
        monkeypatch.setattr(heads, "fresh_head_version", recorded_after_keying)

    monkeypatch.setattr(heads, "fresh_head_version", fresh)
    queued.append(head_recorded)
    tree = {
        "verb": "sum_of",
        "arguments": {"on": ["recipient_type"]},
        "inputs": {
            "data": {
                "spec_id": rig.spec_id,
                "content_version": rig.content_version,
                "rendering": _SUMMED,
                "artifact_digest": pin,
            },
            "other": {"spec_id": rig.spec_id, "rendering": _SUMMED},
        },
    }

    response = rig.client.post("/api/datasets/analysis", json={"tree": tree})

    assert queued == []
    assert response.status_code == 200, response.text
    assert looked_up == []


def test_a_pinned_run_prepared_again_reads_no_stat_vars_keying_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sum the planner implies over a version minted before traces counted observations
    reads the StatVars an earlier read recorded. A pinned request is keyed and prepared, then
    prepared again by its run, which reads the StatVars keying read and none again."""
    old_traces(monkeypatch)
    prepared: list[bool] = []
    run = analysis_routes.analysis_job

    def noted(**kwargs: Any) -> Any:
        prepared.append(kwargs["keyed"].prepared is not None)
        return run(**kwargs)

    # The door binds the run job when the rig's client is built.
    monkeypatch.setattr(analysis_routes, "analysis_job", noted)
    rig = _Rig()
    pin = _pinned(rig, _COLUMNS)
    assert rig.run(_COLUMNS, group_by=("recipient",)).status_code == 200
    read: list[str] = []
    recorded = LiveVersionLister.read_frame_stat_vars

    def reading(self: Any, *args: Any, **kwargs: Any) -> Any:
        read.append("read")
        return recorded(self, *args, **kwargs)

    monkeypatch.setattr(LiveVersionLister, "read_frame_stat_vars", reading)
    prepared.clear()
    response = rig.run(_COLUMNS, pin=pin, group_by=("recipient",))

    assert response.status_code == 200, response.text
    assert prepared == [True]
    assert read == ["read"]


@pytest.mark.parametrize("moved", [False, True], ids=["unmoved", "restored"])
def test_a_file_restored_between_keying_and_the_run_is_judged_for_renewal_again(
    moved: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned request renews the file it reads once, at keying, unless the file's
    location changes before its run: one restored since, whose retention clock moved, is
    judged for renewal again."""
    queued = _between_keying_and_the_run(monkeypatch)
    rig = _Rig()
    assert rig.run(_SUMMED, group_by=("time_period",)).status_code == 200
    _, pin, _ = _recorded_sum(rig, _SUMMED)

    def restored() -> None:
        with rig.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
                (datetime.now(UTC) - timedelta(days=29), pin),
            )

    if moved:
        queued.append(restored)
    made = _writes(monkeypatch)

    response = rig.run(_SUMMED, pin=pin, group_by=("time_period",))

    assert response.status_code == 200, response.text
    assert made.count(f"renewed {pin}") == (2 if moved else 1)


def test_a_pin_checked_under_one_posted_id_is_checked_again_under_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two Spec roots posted under alias ids read one version and pin the file of its recorded
    sum, which is taken down under the second id alone once keying resolved both roots. The
    run's source checks each pin again under the id its root posts, so the second root
    refuses for its pin, since its id finds no servable sum, where the same root unpinned is
    rendered anew. The first root still reads."""
    captured: list[Any] = []
    deps_of = analysis_routes.definition_deps

    def capturing(*args: Any, **kwargs: Any) -> Any:
        captured.append(deps_of(*args, **kwargs))
        return captured[-1]

    monkeypatch.setattr(analysis_routes, "definition_deps", capturing)
    rig = _Rig()
    assert rig.run(_SUMMED).status_code == 200
    version, pin, _ = _recorded_sum(rig, _SUMMED)
    first, second = "spec_" + "a" * 32, "spec_" + "b" * 32
    monkeypatch.setattr(
        roots_planning, "served_spec", lambda **_: SimpleNamespace(spec_id=rig.spec_id)
    )
    monkeypatch.setattr(heads, "served_spec", lambda **_: SimpleNamespace(spec_id=rig.spec_id))
    monkeypatch.setattr(RequestHeads, "newest_version", lambda *_, **__: rig.content_version)

    def root(posted: str) -> SpecRoot:
        return SpecRoot.model_validate(
            {"spec_id": posted, "rendering": _SUMMED, "artifact_digest": pin}
        )

    def source(**carried: Any) -> LiveRootSource:
        return LiveRootSource(
            deps=captured[-1],
            recipes=LiveRecipeStore(store=rig.store),
            defer_renders=True,
            **carried,
        )

    keying = source()
    for posted in [first, second]:
        keying.resolve(root(posted), latest=False, trace_id=None)
    _revoke(rig, version, under=second)
    run = source(carried=keying.carried)

    with pytest.raises(PinnedFileReplaced):
        run.resolve(root(second), latest=False, trace_id=None)
    with pytest.raises(RenderNeeded):
        run.resolve(
            SpecRoot.model_validate({"spec_id": second, "rendering": _SUMMED}),
            latest=False,
            trace_id=None,
        )
    assert run.resolve(root(first), latest=False, trace_id=None).pinned is not None


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("request_kind", ["analysis", "anchor"])
def test_a_request_marks_each_read_once(
    request_kind: str, pinned: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stated sum over a version minted before traces counted observations is keyed while
    its StatVars wait on a count, and run on a source of its own, which reads the recorded sum
    in more than one pass: an analysis run, or an anchor's. Each read is one render ahead
    would mark, as one whose last mark aged is (`read_recently`), and the request marks it
    once."""
    old_traces(monkeypatch)
    monkeypatch.setattr(LiveVersionLister, "record_frame_stat_vars", lambda *_, **__: None)
    rig = _Rig()
    assert rig.run(_SUMMED, group_by=("time_period",)).status_code == 200
    _, pin, _ = _recorded_sum(rig, _SUMMED)
    monkeypatch.setattr(roots_recorded, "read_recently", lambda *_, **__: False)
    marked = _writes(monkeypatch)
    root = {
        "spec_id": rig.spec_id,
        "rendering": _SUMMED,
        **({"artifact_digest": pin} if pinned else {}),
    }

    response = (
        rig.client.post(
            "/api/datasets/analysis/anchor",
            json={"roots": [root], "populations": [{"spec_id": rig.spec_id, "bindings": {}}]},
        )
        if request_kind == "anchor"
        else rig.run(_SUMMED, pin=pin if pinned else None)
    )

    assert response.status_code == 200, response.text
    assert marked.count("mark_root_read") == 1
    _renewed_once(marked)


def test_a_request_marks_an_unserved_recorded_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two Spec roots read from the stored head, posted under two ids of one dataset, find
    the stated sum's recorded version serving neither its frame nor its file, so each renders
    it again at the head's version and marks the recorded read for render ahead
    (`ReadEffects.unserved_marked`). The request marks it once, and reads the one record
    both resolve to as one root (`analysis.merged_roots`), which renews no file."""
    rig = _Rig()
    assert rig.run(_SUMMED, group_by=("time_period",)).status_code == 200
    _, file, frame = _recorded_sum(rig, _SUMMED)
    rig.expire(file)
    rig.expire(frame)
    alias = "spec_" + "b" * 32
    served = roots_planning.served_spec
    monkeypatch.setattr(
        roots_planning,
        "served_spec",
        lambda *, spec_id, **kwargs: served(
            spec_id=rig.spec_id if spec_id == alias else spec_id, **kwargs
        ),
    )
    monkeypatch.setattr(
        heads,
        "served_spec",
        lambda *, spec_id, **kwargs: served(
            spec_id=rig.spec_id if spec_id == alias else spec_id, **kwargs
        ),
    )
    marked = _writes(monkeypatch)
    tree = {
        "verb": "sum_of",
        "arguments": {"on": ["recipient_type"]},
        "inputs": {
            "data": {"spec_id": rig.spec_id, "rendering": _SUMMED},
            "other": {"spec_id": alias, "rendering": _SUMMED},
        },
    }

    response = rig.client.post("/api/datasets/analysis", json={"tree": tree, "latest": "stored"})

    assert response.status_code == 200, response.text
    assert marked.count("mark_recorded_read") == 1
    assert not [write for write in marked if write.startswith("renewed ")]


@pytest.mark.parametrize("request_kind", ["analysis", "anchor"])
@pytest.mark.parametrize("keyed_again", ["head-unsettled", "head-frame-unreadable"])
def test_a_request_keyed_again_marks_each_read_once(
    keyed_again: str, request_kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An analysis or an anchor over two Spec roots that read one recorded sum is keyed
    again: once because the second root's head needs settling, so keying settles it and keys
    the request once more, or once because its run finds a stored frame unreadable, so the
    head is settled and the request keyed and run again. Each keying and run reads the
    recorded sum, and the request marks the read once."""
    job = "anchor_job" if request_kind == "anchor" else "analysis_job"
    ran = getattr(analysis_routes, job)
    runs: list[str] = []
    armed: list[bool] = []
    unreadable = HeadFrameUnreadable(
        spec_id="spec_" + "c" * 32,
        content_version="cv_" + "c" * 32,
        artifact_digest="sha256:" + "e" * 64,
        reason="its stored frame is gone",
    )

    def unreadable_once(**kwargs: Any) -> Any:
        answer = ran(**kwargs)
        if armed:
            runs.append("run")
        if armed and keyed_again == "head-frame-unreadable" and len(runs) == 1:
            raise unreadable
        return answer

    # The door binds the run job when the rig's client is built.
    monkeypatch.setattr(analysis_routes, job, unreadable_once)
    rig = _Rig()
    assert rig.run(_SUMMED, group_by=("time_period",)).status_code == 200
    armed.append(True)
    alias = "spec_" + "b" * 32
    served = roots_planning.served_spec
    monkeypatch.setattr(
        roots_planning,
        "served_spec",
        lambda *, spec_id, **kwargs: served(
            spec_id=rig.spec_id if spec_id == alias else spec_id, **kwargs
        ),
    )
    monkeypatch.setattr(
        heads,
        "served_spec",
        lambda *, spec_id, **kwargs: served(
            spec_id=rig.spec_id if spec_id == alias else spec_id, **kwargs
        ),
    )
    newest = RequestHeads.newest_version

    def unsettled_once(self: Any, served: Any, *, posted: str, trace_id: Any) -> str:
        if keyed_again == "head-unsettled" and posted == alias and alias not in self.versions:
            raise HeadsUnsettled({alias: alias})
        return newest(self, served, posted=posted, trace_id=trace_id)

    monkeypatch.setattr(RequestHeads, "newest_version", unsettled_once)

    async def settled(self: Any, **kwargs: Any) -> dict[str, str]:
        return {alias: rig.content_version}

    monkeypatch.setattr(analysis_routes.AnalysisRoutes, "_settle", settled)
    monkeypatch.setattr(roots_recorded, "read_recently", lambda *_, **__: False)
    key_job = "anchor_key_job" if request_kind == "anchor" else "key_job"
    keyed = getattr(analysis_routes, key_job)
    keyings: list[str] = []

    def counted(**kwargs: Any) -> Any:
        keyings.append("key")
        return keyed(**kwargs)

    monkeypatch.setattr(analysis_routes, key_job, counted)
    marked = _writes(monkeypatch)
    roots = [{"spec_id": posted, "rendering": _SUMMED} for posted in (rig.spec_id, alias)]

    if request_kind == "anchor":
        response = rig.client.post(
            "/api/datasets/analysis/anchor",
            json={"roots": roots, "populations": [{"spec_id": rig.spec_id, "bindings": {}}]},
        )
    else:
        tree = {
            "verb": "sum_of",
            "arguments": {"on": ["recipient_type"]},
            "inputs": {"data": roots[0], "other": roots[1]},
        }
        response = rig.client.post("/api/datasets/analysis", json={"tree": tree})

    assert response.status_code == 200, response.text
    assert len(keyings) > 1
    assert marked.count("mark_root_read") == 1
    _renewed_once(marked)


@pytest.mark.parametrize("pinned", [False, True])
def test_a_takedown_met_when_the_root_is_located_names_the_pin_s_fix(
    pinned: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root whose rendering is made when it is located (`LiveRootSource._rendered`) can meet
    its version taken down there, as the stub of the located read stands for. The pinned root
    refuses `snapshot_revoked` with the fetch of the newest version, as it does at resolve."""
    rig = _Rig()
    pin = _pinned(rig, _COLUMNS)
    located: list[str] = []

    def taken_down(self: Any, root: Any) -> Any:
        located.append(root.dataset.content_version)
        raise SnapshotRevoked(
            id=root.dataset.spec_id,
            content_version=root.dataset.content_version,
            reason="taken down",
        )

    monkeypatch.setattr(LiveRootSource, "_located", taken_down)

    refused = rig.run(_COLUMNS, pin=pin if pinned else None, group_by=("recipient",))

    assert (refused.status_code, refused.json()["code"]) == (410, "snapshot_revoked")
    fix = {
        "call": "fetch",
        "advice": "newest",
        "spec_id": rig.spec_id,
        "content_version": located[0],
    }
    assert refused.json().get("fix") == (fix if pinned else None)


def test_a_located_pinned_file_carries_its_pin_and_is_read_only_under_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pinned root that reads its file is located with a handle stamped with the pin. A
    handle whose file is not the pinned one is never fetched: the read asserts the digest
    first. An unpinned root's handle carries no pin."""
    captured: list[Any] = []
    deps_of = analysis_routes.definition_deps

    def capturing(*args: Any, **kwargs: Any) -> Any:
        captured.append(deps_of(*args, **kwargs))
        return captured[-1]

    monkeypatch.setattr(analysis_routes, "definition_deps", capturing)
    rig = _Rig()
    pin = _pinned(rig, _COLUMNS)
    source = LiveRootSource(deps=captured[-1], recipes=LiveRecipeStore(store=rig.store))

    def located(digest: str | None) -> Any:
        root = DatasetRoot.model_validate(
            {
                "spec_id": rig.spec_id,
                "content_version": rig.content_version,
                "rendering": _COLUMNS,
                **({} if digest is None else {"artifact_digest": digest}),
            }
        )
        return source.locate(source.resolve(root, latest=False, trace_id=None))

    pinned, unpinned = located(pin), located(None)
    fetched: list[str] = []
    get = rig.artifacts.get

    def fetching(*, artifact_digest: str, tier: Tier) -> bytes:
        fetched.append(artifact_digest)
        return get(artifact_digest=artifact_digest, tier=tier)

    monkeypatch.setattr(rig.artifacts, "get", fetching)
    other = pinned.source.artifact.model_copy(update={"artifact_digest": _OTHER})

    assert (pinned.source.pin, unpinned.source.pin) == (pin, None)
    assert source.read(pinned).num_rows > 0
    with pytest.raises(AssertionError):
        source.read(replace(pinned, source=replace(pinned.source, artifact=other)))
    assert fetched == [pin]


@pytest.mark.parametrize(
    ("rendering", "both", "first_alone"),
    [
        pytest.param(_PLAIN, 2025, None, id="as-stored"),
        pytest.param(_SUMMED, 2025, None, id="summed"),
        pytest.param(
            {
                "columns": [],
                "groupby": {
                    "op": "sum",
                    "by": ["testAxis", "time_period"],
                    "codes": {"testAxis": ["TestAxisA"]},
                },
            },
            2023,
            2023,
            id="summed-over-one-code",
        ),
    ],
)
def test_a_root_reads_the_newest_year_its_dataset_reports_past_the_years_it_holds(
    monkeypatch: pytest.MonkeyPatch,
    rendering: dict[str, Any],
    both: int,
    first_alone: int | None,
) -> None:
    """The version holds 2020 alone, and the release's coverage has its first variable to 2023
    and its second to 2025. A release whose coverage lacks a variable the root reads leaves the
    year unknown."""
    captured: list[Any] = []
    deps_of = analysis_routes.definition_deps

    def capturing(*args: Any, **kwargs: Any) -> Any:
        captured.append(deps_of(*args, **kwargs))
        return captured[-1]

    monkeypatch.setattr(analysis_routes, "definition_deps", capturing)
    rig = _Rig()
    assert rig.run(rendering).status_code == 200

    def newest(stat_vars: dict[str, int]) -> int | None:
        coverage = FakeCoverageService(
            build_coverage_index(
                [
                    (one, "facet1", ABSENT_ENTITY, "country/KEN", [2020, year])
                    for one, year in stat_vars.items()
                ],
                role_names={one: RoleNames(donor=None, recipient="recipient") for one in stat_vars},
                facet_metadata={"facet1": FacetMetadata(provenance_id="OECD_DAC2A")},
            )
        )
        source = LiveRootSource(
            deps=replace(captured[-1], coverage=coverage),
            recipes=LiveRecipeStore(store=rig.store),
        )
        root = DatasetRoot.model_validate(
            {
                "spec_id": rig.spec_id,
                "content_version": rig.content_version,
                "rendering": rendering,
            }
        )
        read = source.resolve(root, latest=False, trace_id=None).newest_year
        assert read is not None
        return read()

    assert newest({_MEMBER_A: 2023, _MEMBER_B: 2025}) == both
    assert newest({_MEMBER_A: 2023}) == first_alone


def _cut_rig() -> Any:
    """A rig over the version a party-totals cut minted, read by a rank whose sum reads the cut
    from the cut's base (`RootPlanner.cut_base`)."""
    store = FakeVersionRecordDatasetStore()
    artifacts = _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store))
    client = _client(
        graph=cut_sums._graph(),
        sdmx_transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                text=cut_sums._CSV,
                headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            )
        ),
        version_store=store,
        artifact_store=artifacts,
        code_index=cut_sums._code_index(),
        coverage=cut_sums._coverage_service(),
        head_writer=_FakeHeadStore(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id = recompute_identity(cut_sums._IDENTITY).spec_id
    sidecar = {"schema_version": 1, "spec_id": spec_id, "identity": cut_sums._IDENTITY}
    cut_options = {**_BARE, "without_party_totals": True}
    cut = cut_sums._mint(client, spec_id=spec_id, sidecar=sidecar, options=cut_options)
    return SimpleNamespace(
        store=store,
        artifacts=artifacts,
        client=client,
        spec_id=spec_id,
        content_version=cut["content_version"],
    )


def _interleaved_case(shape: str, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, str, str, Any]:
    """The rig of `shape`, the file its pinned root pins, that file's version, and the request
    the pinned root answers."""
    if shape in {"keyed-then-run", "verification"}:
        old_traces(monkeypatch)
        monkeypatch.setattr(LiveVersionLister, "record_frame_stat_vars", lambda *_, **__: None)
    if shape == "cut-from-base":
        rig = _cut_rig()
        with rig.store.transaction() as tx:
            (pin,) = [
                row["artifact_digest"]
                for row in tx.fetch_all(
                    "SELECT artifact_digest, rendering FROM datasets.version_artifact "
                    "WHERE content_version = %s",
                    (rig.content_version,),
                )
                if row["rendering"].get("without_party_totals") is True
            ]
        root = {
            "spec_id": rig.spec_id,
            "content_version": rig.content_version,
            "rendering": {"columns": [], "without_party_totals": True},
            "artifact_digest": pin,
        }
        tree = {
            "verb": "rank",
            "arguments": {"rank_by": ["provider"], "aggregation": "sum"},
            "inputs": {"data": root},
        }
        return (
            rig,
            pin,
            rig.content_version,
            lambda: rig.client.post("/api/datasets/analysis", json={"tree": tree}),
        )
    rig = _Rig(verifies=shape == "verification")
    if shape == "stored-frame-sum":
        assert rig.run(_SUMMED_FRAME, group_by=("time_period",)).status_code == 200
        version, pin, _ = _recorded_sum(rig, _SUMMED_FRAME)
        return rig, pin, version, lambda: rig.run(_SUMMED_FRAME, pin=pin)
    pin = _pinned(rig, _COLUMNS)
    if shape == "anchor":
        root = {"spec_id": rig.spec_id, "rendering": _COLUMNS, "artifact_digest": pin}
        return (
            rig,
            pin,
            rig.content_version,
            lambda: rig.client.post(
                "/api/datasets/analysis/anchor",
                json={"roots": [root], "populations": [{"spec_id": rig.spec_id, "bindings": {}}]},
            ),
        )
    group_by = ("recipient",) if shape == "implied-sum" else ("stat_var",)
    return (
        rig,
        pin,
        rig.content_version,
        lambda: rig.run(_COLUMNS, pin=pin, group_by=group_by, verify=shape == "verification"),
    )


def _disturbed(rig: Any, disturbance: str, pin: str, version: str) -> list[str]:
    """Apply `disturbance` to the pinned file `pin` of `version` and return the digests of any
    file it links in the pin's place."""
    if disturbance == "replace-link":
        return [_Rig.replace_in_place(rig, pin, content_version=version)]
    if disturbance == "revoke-version":
        _revoke(rig, version)
    elif disturbance == "age-file":
        _Rig.expire(rig, pin)
    else:
        with rig.store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT artifact_digest, rendering FROM datasets.version_artifact "
                "WHERE content_version = %s",
                (version,),
            )
        for row in rows:
            if row["rendering"] == {"format": "frame"}:
                _Rig.expire(rig, row["artifact_digest"])
    return []


# The points where a disturbance lands: the start of each plan of a root, of each look-up of
# the pin and of the version's records within a plan, of each source's location of a root,
# and of each read of a located root.
_DISTURBED_AT = (
    (LiveRootSource, "_planned"),
    (RootPlanner, "pinned_link"),
    (RecordedRenderings, "lookup"),
    (LiveRootSource, "_located"),
    (LiveRootSource, "read"),
)
# The shapes whose answer reads the pinned file. The others read a rendering derived from the
# pin's version, which the pin vouches for at resolution.
_READS_THE_PIN = {"file-read", "keyed-then-run", "anchor", "verification"}
_SHAPES = [
    "file-read",
    "implied-sum",
    "cut-from-base",
    "stored-frame-sum",
    "keyed-then-run",
    "anchor",
    "verification",
]
_DISTURBANCES = ["replace-link", "revoke-version", "age-file", "age-frame"]
# The points each shape's undisturbed request reaches, as resolution reaches them now. A
# refactor that renames or folds a method `_DISTURBED_AT` names reaches fewer, and the test
# would disturb fewer pass boundaries while it still passed.
_POINTS_AT_LEAST = {
    "file-read": 8,
    "implied-sum": 10,
    "cut-from-base": 8,
    "stored-frame-sum": 8,
    "keyed-then-run": 11,
    "anchor": 8,
    "verification": 15,
}


def _at_points(monkeypatch: pytest.MonkeyPatch, on_point: Callable[[int], None]) -> None:
    """Call `on_point` with each point's index, counted from zero, as it is reached."""
    reached = [0]
    for owner, name in _DISTURBED_AT:
        method = getattr(owner, name)

        def wrapped(self: Any, *args: Any, _method: Any = method, **kwargs: Any) -> Any:
            on_point(reached[0])
            reached[0] += 1
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(owner, name, wrapped)


def _disturbed_at(
    shape: str, disturbance: str, at: int | None, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, str, set[str], list[str], int]:
    """Answer the pinned root of `shape` with `disturbance` applied at point `at`, or nowhere,
    and return the response, the pin, the files other than it the pin's version links or linked
    for the pin's rendering, the digests every read fetched, and the points reached. A
    derived read reads files of its own version, which the pin does not name."""
    rig, pin, version, request = _interleaved_case(shape, monkeypatch)
    with rig.store.transaction() as tx:
        (pinned,) = [
            row["rendering"]
            for row in tx.fetch_all(
                "SELECT rendering FROM datasets.version_artifact "
                "WHERE content_version = %s AND artifact_digest = %s",
                (version, pin),
            )
        ]
    placed: list[str] = []
    reached: list[int] = []

    def on_point(index: int) -> None:
        reached.append(index)
        if index == at:
            # The change comes from outside the request, so it runs in a context that holds
            # none of the request's reservations.
            placed.extend(Context().run(_disturbed, rig, disturbance, pin, version))

    _at_points(monkeypatch, on_point)
    fetched: list[str] = []
    get = rig.artifacts.get

    def fetching(*, artifact_digest: str, tier: Tier) -> bytes:
        fetched.append(artifact_digest)
        return get(artifact_digest=artifact_digest, tier=tier)

    monkeypatch.setattr(rig.artifacts, "get", fetching)

    response = request()

    with rig.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest, rendering FROM datasets.version_artifact "
            "WHERE content_version = %s",
            (version,),
        )
    files = {row["artifact_digest"] for row in rows if row["rendering"] == pinned}
    return response, pin, (files | set(placed)) - {pin}, fetched, len(reached)


@pytest.mark.parametrize("disturbance", _DISTURBANCES)
@pytest.mark.parametrize("shape", _SHAPES)
def test_a_pinned_root_disturbed_between_any_two_passes_reads_its_file_or_refuses(
    shape: str, disturbance: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned root is resolved in each shape: a read of its file, a sum the planner implies,
    a cut summed from its base, a stated sum over a recorded version's stored frame, a request
    keyed and then run on a source of its own, an anchor, and a verification. The link is
    replaced, the version taken down, the file or the stored frame aged out at each point in
    turn where a pass, a location or a read starts, one point per request. Each answers or
    refuses with a code, and no read fetches another file of the pinned version and rendering.
    Slow: one fresh rig per point."""
    with monkeypatch.context() as undisturbed:
        response, _, _, _, points = _disturbed_at(shape, disturbance, None, undisturbed)
    assert response.status_code == 200, response.text
    assert points >= _POINTS_AT_LEAST[shape]
    for at in range(points):
        with monkeypatch.context() as patched:
            response, pin, others, fetched, _ = _disturbed_at(shape, disturbance, at, patched)
        failed = (at, points, response.status_code, response.text[:400])
        assert response.status_code < 500, failed
        assert response.status_code == 200 or "code" in response.json(), failed
        assert others.isdisjoint(fetched), failed
        # A verification names a root it could not read among its unavailable roots, each
        # with a code.
        unavailable = response.json().get("unavailable_roots", [])
        assert all("code" in root for root in unavailable), failed
        if response.status_code == 200 and not unavailable and shape in _READS_THE_PIN:
            assert pin in fetched, failed
