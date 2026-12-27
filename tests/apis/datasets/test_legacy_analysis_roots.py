"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission import ledger
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.analysis.roots import frame_refs
from dfo_apis.datasets.analysis.roots import rendering as roots_rendering
from dfo_apis.datasets.analysis.roots import source as analysis_roots
from dfo_apis.datasets.analysis.roots.frame_refs import (
    frame_ref_for,
)
from dfo_apis.datasets.analysis.roots.source import (
    LiveRootSource,
)
from dfo_apis.datasets.analysis.runner import verification
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.operations.task_create_pool import InlineTaskCreates
from dfo_apis.datasets.serving.reads import frame_rendering as current
from dfo_apis.datasets.versions.storage.version_lister import (
    LiveVersionLister,
)
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from tests.apis.datasets._deps_doubles import closable_ledgers, settings_with
from tests.apis.datasets._frame_doubles import (
    FRAME1_PAST_DECODE_CAP,
    link_frame1_only,
    spy_on_requests,
)
from tests.apis.datasets._groupby_doubles import (
    _coverage_service,
    _graph,
    _sdmx_transport,
    _spec_id_and_sidecar,
)
from tests.apis.datasets._groupby_index_doubles import _hierarchical_code_index
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.doors.minting.test_definition_door_groupby_collapse import (
    _RenderableArtifactStore,
)
from tests.apis.datasets.doors.minting.test_refresh_door import (
    _GROUPBY,
    _MEMBER_A_ROW,
    _MEMBER_B_ROW,
    _PLAIN_MINT,
    _SUMMED_MINT,
    _move_to,
    _one_contributor_rig,
)
from tests.apis.datasets.serving.reads.test_serve_groupby_collapse import _mint

_BARE = {"format": "parquet", "bundle": False, "layout": "frame"}


_STAT_VARS_SUM = {"by": ["time_period"], "op": "sum"}


_BREAKDOWN = {"by": ["time_period", "testAxis"], "op": "sum", "levels": {"testAxis": 0}}


@pytest.mark.parametrize(
    "groupby", [_STAT_VARS_SUM, _BREAKDOWN], ids=["stat_vars_sum", "breakdown"]
)
def test_a_root_read_with_a_groupby_is_the_summed_version_its_mint_names(groupby: dict) -> None:
    """A root of the raw version read with a groupby reads the version that groupby's mint
    names, as does a root of that version itself, and its recipe, normal form and manifest
    roots name the groupby."""
    store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    summed = _mint(client, spec_id=spec_id, sidecar=sidecar, options={**_BARE, "groupby": groupby})
    assert summed["content_version"] != raw

    def run(content_version: str, rendering: dict) -> dict:
        root = {"spec_id": spec_id, "content_version": content_version, "rendering": rendering}
        tree = {
            "verb": "aggregate",
            "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
            "inputs": {"data": root},
        }
        response = client.post("/api/datasets/analysis", json={"tree": tree})
        assert response.status_code == 200, response.text
        return response.json()["ref"]["members"][0]

    plain = run(raw, {"columns": []})
    from_raw = run(raw, {"columns": [], "groupby": groupby})
    from_summed = run(summed["content_version"], {"columns": [], "groupby": groupby})

    assert from_summed == from_raw
    # The roots read `by` sorted, whatever order the mint sent.
    rendering = {**_BARE, "groupby": {**groupby, "by": sorted(groupby["by"])}}
    assert from_raw["roots"] == [
        {"spec_id": spec_id, "content_version": summed["content_version"], "rendering": rendering}
    ]
    hashes = {member["spec"]["recipe"]["normal_form_hash"] for member in (plain, from_raw)}
    assert len(hashes) == 2
    derived = client.get(
        f"/api/datasets/derived/{from_raw['spec']['spec_id']}/{from_raw['content_version']}"
    ).json()
    assert derived["roots"] == from_raw["roots"]
    (record,) = derived["recipe"]["roots"]
    assert record["options"] == rendering
    assert (
        record["frame"]
        == frame_ref_for(
            spec_id=spec_id,
            content_version=summed["content_version"],
            columns=(),
            groupby=groupby,
            enrichment_stamp=None,
        ).model_dump()
    )


def test_verify_renders_a_root_whose_rendering_is_not_stored_in_memory_and_stores_nothing() -> None:
    """A root's groupby file is not stored, as after its 30 days in the working tier, while its
    version's stored frame is held. A verification renders the file in memory and computes the
    frame a run then stores, writing no row and no object. Task creates run inline, so the
    read the mint's listing records lands before the count the verification is held to."""
    store = FakeVersionRecordDatasetStore()
    artifact_store = _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store))
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        artifact_store=artifact_store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        settings=settings_with(
            DatasetsBuildSettings.from_env(), update={"verify_principal": "probe-secret"}
        ),
        task_creates=InlineTaskCreates(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    root = {
        "spec_id": spec_id,
        "content_version": raw,
        "rendering": {"columns": [], "groupby": _STAT_VARS_SUM},
    }
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": root},
    }
    probe = {"x-dfo-principal": "probe-secret"}
    changes, objects = store.total_changes, len(artifact_store._objects)
    verified = client.post(
        "/api/datasets/analysis", json={"tree": tree, "verify": True}, headers=probe
    )
    assert (store.total_changes, len(artifact_store._objects)) == (changes, objects)
    ran = client.post("/api/datasets/analysis", json={"tree": tree})
    again = client.post(
        "/api/datasets/analysis", json={"tree": tree, "verify": True}, headers=probe
    )

    assert verified.status_code == 200, verified.text
    body = verified.json()
    assert (body["outcome"], body["unavailable_roots"]) == ("not_stored", [])
    assert ran.status_code == 200, ran.text
    assert body["frame_content_version"] == ran.json()["frame_content_version"]
    assert again.json()["outcome"] == "same"


@pytest.mark.parametrize(("max_root_rows", "rendered"), [(2_000_000, 1), (1, 0)])
def test_verify_renders_no_root_in_memory_past_the_root_row_bound(
    monkeypatch: pytest.MonkeyPatch, max_root_rows: int, rendered: int
) -> None:
    """A root whose groupby file is not stored is rendered in memory only while its version's
    stored frame keeps the roots within `analysis_max_root_rows`; past it the verification
    refuses `over_ceiling` without rendering it."""
    renders: list[str] = []
    render_unstored = analysis_roots.render_unstored

    def counted(**kwargs):
        renders.append(kwargs["content_version"])
        return render_unstored(**kwargs)

    monkeypatch.setattr(analysis_roots, "render_unstored", counted)
    store = FakeVersionRecordDatasetStore()
    artifact_store = _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store))
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        artifact_store=artifact_store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        settings=settings_with(
            DatasetsBuildSettings.from_env(),
            update={"verify_principal": "probe-secret", "analysis_max_root_rows": max_root_rows},
        ),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    root = {
        "spec_id": spec_id,
        "content_version": raw,
        "rendering": {"columns": [], "groupby": _STAT_VARS_SUM},
    }
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": root},
    }
    verified = client.post(
        "/api/datasets/analysis",
        json={"tree": tree, "verify": True},
        headers={"x-dfo-principal": "probe-secret"},
    )

    assert verified.status_code == 200, verified.text
    assert len(renders) == rendered
    assert (verified.json()["refusal_code"] == "over_ceiling") is not rendered


def test_verify_reads_the_stored_frame_with_no_root_rendered_in_memory_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a verification reads the stored frame to compare the computed one with, no root it
    rendered in memory is reachable: the computed frame keeps no root's read handle."""
    alive: list[weakref.ref[object]] = []

    def tracked(cls: type) -> type:
        class Tracked(cls):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                alive.append(weakref.ref(self))

        Tracked.__name__ = cls.__name__
        return Tracked

    for name in ("UnstoredFrameLayout", "UnstoredFrame"):
        monkeypatch.setattr(analysis_roots, name, tracked(getattr(analysis_roots, name)))
    monkeypatch.setattr(current, "UnstoredRendering", tracked(current.UnstoredRendering))
    reachable_at_read: list[int] = []
    compared = verification.verified

    def recorded(*args: Any, **kwargs: Any) -> Any:
        gc.collect()
        reachable_at_read.append(sum(ref() is not None for ref in alive))
        return compared(*args, **kwargs)

    monkeypatch.setattr(verification, "verified", recorded)
    store = FakeVersionRecordDatasetStore()
    artifact_store = _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store))
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        artifact_store=artifact_store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        settings=settings_with(
            DatasetsBuildSettings.from_env(), update={"verify_principal": "probe-secret"}
        ),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    root = {
        "spec_id": spec_id,
        "content_version": raw,
        "rendering": {"columns": [], "groupby": _STAT_VARS_SUM},
    }
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": root},
    }
    alive.clear()
    verified = client.post(
        "/api/datasets/analysis",
        json={"tree": tree, "verify": True},
        headers={"x-dfo-principal": "probe-secret"},
    )

    assert verified.status_code == 200, verified.text
    assert alive
    assert reachable_at_read == [0]


def test_verify_reads_a_root_rendered_in_memory_under_the_reservation_it_was_rendered_under(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root whose groupby file is not stored is rendered in memory and read under the one
    reservation the verification holds, so its bytes are never held outside a reservation
    between the render and the read."""
    rendered_under: list[object] = []
    read_under: list[object] = []
    render = current.rendered_from_frame

    def recorded_render(*args: Any, **kwargs: Any) -> Any:
        rendered_under.append(ledger.held_reservation_var.get())
        return render(*args, **kwargs)

    def recorded_read(read: Any) -> Any:
        def reading(*args: Any, **kwargs: Any) -> Any:
            read_under.append(ledger.held_reservation_var.get())
            return read(*args, **kwargs)

        return reading

    monkeypatch.setattr(current, "rendered_from_frame", recorded_render)
    for name in ("frame_from_frame_layout", "read_stored_frame"):
        monkeypatch.setattr(analysis_roots, name, recorded_read(getattr(analysis_roots, name)))
    store = FakeVersionRecordDatasetStore()
    artifact_store = _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store))
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        artifact_store=artifact_store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        settings=settings_with(
            DatasetsBuildSettings.from_env(), update={"verify_principal": "probe-secret"}
        ),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    root = {
        "spec_id": spec_id,
        "content_version": raw,
        "rendering": {"columns": [], "groupby": _STAT_VARS_SUM},
    }
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": root},
    }
    rendered_under.clear()
    read_under.clear()
    verified = client.post(
        "/api/datasets/analysis",
        json={"tree": tree, "verify": True},
        headers={"x-dfo-principal": "probe-secret"},
    )

    assert verified.status_code == 200, verified.text
    assert len(rendered_under) == 1 and rendered_under[0] is not None
    assert read_under and all(held is rendered_under[0] for held in read_under), (
        rendered_under,
        read_under,
    )


def _store_latest_window(store: FakeVersionRecordDatasetStore, content_version: str) -> None:
    """Store `content_version`'s coverage window as a `latest` window from 2021 to 2023, as a
    group that held each StatVar at its own newest year stored it."""
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT coverage, immutable_body FROM datasets.version_record "
            "WHERE content_version = %s",
            (content_version,),
        )
        assert row is not None
        window = {"kind": "latest", "start_year": 2021, "end_year": 2023, "origin": "query"}
        coverage = {**row["coverage"], "window": window}
        tx.execute(
            "UPDATE datasets.version_record SET coverage = %s, immutable_body = %s "
            "WHERE content_version = %s",
            (coverage, {**row["immutable_body"], "coverage": coverage}, content_version),
        )


_KEPT_STAT_VARS = {"by": ["time_period", "stat_var"], "op": "sum"}


def _latest_spanning_versions() -> tuple[
    TestClient, str, dict[str, str], FakeVersionRecordDatasetStore
]:
    """A client over a dataset version (`raw`), the versions a StatVar sum recorded from it in
    Parquet (`summed`) and in CSV (`summed_csv`), and one a sum keeping `stat_var` recorded
    (`kept`), each storing a `latest` window spanning 2021 to 2023 after it was minted. Its
    two members decode to one StatVar on a summed axis, so every groupby adds them."""
    store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    versions = {
        name: _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)["content_version"]
        for name, options in (
            ("raw", _BARE),
            ("summed", {**_BARE, "groupby": _STAT_VARS_SUM}),
            ("summed_csv", {"format": "csv", "bundle": False, "groupby": _STAT_VARS_SUM}),
            ("kept", {**_BARE, "groupby": _KEPT_STAT_VARS}),
        )
    }
    for content_version in versions.values():
        _store_latest_window(store, content_version)
    return client, spec_id, versions, store


@pytest.mark.parametrize(
    ("named", "rendering", "refused"),
    [
        pytest.param(
            "raw", {"columns": [], "groupby": _STAT_VARS_SUM}, True, id="raw-with-groupby"
        ),
        pytest.param(
            "summed", {"columns": [], "groupby": _STAT_VARS_SUM}, True, id="summed-with-groupby"
        ),
        pytest.param("summed", {"columns": []}, True, id="summed-version-itself"),
        pytest.param("summed", {}, True, id="summed-version-without-columns"),
        pytest.param("summed_csv", {"columns": []}, True, id="summed-version-minted-as-csv"),
        pytest.param("kept", {"columns": []}, True, id="a-sum-keeping-stat-var"),
        pytest.param("raw", {"columns": []}, False, id="raw-unsummed"),
        pytest.param("unknown", {"columns": []}, True, id="a-sum-recording-no-frame-flag"),
        pytest.param("unknown_cut", {"columns": []}, False, id="a-cut-recording-no-frame-flag"),
        pytest.param(
            "unknown_ambiguous", {"columns": []}, True, id="a-cut-or-sum-recording-no-frame-flag"
        ),
    ],
)
def test_a_recorded_sum_of_a_latest_frame_spanning_several_years_is_refused(
    named: str, rendering: dict, refused: bool
) -> None:
    """A dataset version and the versions groupbys recorded from it store a `latest` window
    spanning 2021 to 2023. A root reading a groupby's sum, through the groupby or by naming
    the summed version in any rendering, refuses `rollup_not_summable` on `stat_var` before
    the recorded version is served, as a render of the sum refuses
    (`render._reshape_groupby_collapse`). A groupby keeping `stat_var` still adds the family's members
    the frame's StatVars decode to: here it records the very version the StatVar sum does.
    The dataset version unsummed serves.

    A derived version recorded before versions stated whether their frame is summed
    (`frame_summed` null) is told apart by the files linked under it: one linking only
    groupby files is a sum and refuses; one linking its party-totals cut's own file is a cut
    and serves; one linking only files of a groupby over a cut, which a cut version and a
    sum of a cut both link, cannot be told apart and refuses."""
    client, spec_id, versions, store = _latest_spanning_versions()
    if named.startswith("unknown"):
        summed = versions["summed"]
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.version_record SET frame_summed = NULL WHERE content_version = %s",
                (summed,),
            )
            linked, *others = tx.fetch_all(
                "SELECT * FROM datasets.version_artifact WHERE content_version = %s "
                "AND rendering LIKE %s",
                (summed, "%groupby%"),
            )
            if named == "unknown_cut":
                cut = {"format": "parquet", "bundle": False, "layout": "frame"}
                tx.execute(
                    "INSERT INTO datasets.version_artifact (subject_id, content_version, "
                    "artifact_digest, rendering_key, rendering, media_type) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    (
                        linked["subject_id"],
                        summed,
                        linked["artifact_digest"],
                        "cut-file",
                        {**cut, "without_party_totals": True},
                        linked["media_type"],
                    ),
                )
            if named == "unknown_ambiguous":
                for link in (linked, *others):
                    tx.execute(
                        "UPDATE datasets.version_artifact SET rendering = %s "
                        "WHERE content_version = %s AND rendering_key = %s",
                        (
                            {**link["rendering"], "without_party_totals": True},
                            summed,
                            link["rendering_key"],
                        ),
                    )
        named = "summed"
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {
            "data": {
                "spec_id": spec_id,
                "content_version": versions[named],
                "rendering": rendering,
            }
        },
    }

    response = client.post("/api/datasets/analysis", json={"tree": tree})

    if not refused:
        assert response.status_code == 200, response.text
        return
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["code"] == "rollup_not_summable"
    assert body["issues"] == [{"pointer": "/options/groupby", "axis": "stat_var"}]


def _summed_stat_vars(client, data: dict, *, latest: bool = False) -> dict:
    """The ref member of a sum over `data`'s StatVars, which must answer."""
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": data},
    }
    response = client.post("/api/datasets/analysis", json={"tree": tree, "latest": latest})
    assert response.status_code == 200, response.text
    return response.json()["ref"]["members"][0]


def _minted_without_party_roles():
    """A client over a dataset whose frame holds no party role, so the party-totals cut leaves
    nothing out, and the dataset's `{spec_id, content_version}`."""
    store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    return client, {"spec_id": spec_id, "content_version": raw}


def test_a_cut_that_leaves_nothing_out_names_a_frame_apart_and_replays_with_the_cut() -> None:
    """Over a dataset without party roles the cut serves the base version, and a root read
    with it and one read without it both answer, each under a pair of its own over the same
    bytes, and the cut frame replays with the cut its caller asked for."""
    client, root = _minted_without_party_roles()
    spec_id, raw = root["spec_id"], root["content_version"]

    def run(data: dict, *, latest: bool = False) -> dict:
        return _summed_stat_vars(client, data, latest=latest)

    plain = run({**root, "rendering": {"columns": []}})
    cut = run({**root, "rendering": {"columns": [], "without_party_totals": True}})

    assert cut["content_version"] != plain["content_version"]
    assert cut["output_digest"] == plain["output_digest"]
    assert cut["roots"] == [
        {
            "spec_id": spec_id,
            "content_version": raw,
            "rendering": {**_BARE, "without_party_totals": True},
        }
    ]
    derived = {"spec_id": cut["spec"]["spec_id"], "content_version": cut["content_version"]}
    replayed = client.get(
        f"/api/datasets/derived/{derived['spec_id']}/{derived['content_version']}"
    )
    (record,) = replayed.json()["recipe"]["roots"]
    assert record["options"] == {**_BARE, "without_party_totals": True}
    assert (
        record["frame"]
        == frame_ref_for(
            spec_id=spec_id,
            content_version=raw,
            columns=(),
            without_party_totals=True,
            enrichment_stamp=None,
        ).model_dump()
    )
    assert run(derived, latest=True)["roots"] == cut["roots"]
    assert run({**root, "rendering": {"columns": [], "party_totals": False}}) == cut


def test_a_frame_stored_before_its_root_pair_named_the_cut_answers_a_run_of_its_replay_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame computed while a cut root's pair left the cut out is stored under an output
    pair the run no longer computes. A run of the same tree misses the answer cache, since
    its root pair differs, and answers the stored frame its replay key names."""
    client, root = _minted_without_party_roles()
    data = {**root, "rendering": {"columns": [], "without_party_totals": True}}
    named = frame_refs.frame_ref_for

    def unnamed_cut(
        *,
        spec_id: str,
        content_version: str,
        columns: Sequence[str],
        groupby: Mapping[str, Any] | None = None,
        without_party_totals: bool = False,
        enrichment_stamp: str | None,
    ) -> FrameRef:
        return named(
            spec_id=spec_id,
            content_version=content_version,
            columns=columns,
            groupby=groupby,
            enrichment_stamp=enrichment_stamp,
        )

    monkeypatch.setattr(roots_rendering, "frame_ref_for", unnamed_cut)
    stored = _summed_stat_vars(client, data)
    monkeypatch.setattr(roots_rendering, "frame_ref_for", named)

    again = _summed_stat_vars(client, data)

    assert again == stored


def _route_call(route: str, root: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The path and body of a call reading `root` alone: a run summing it, or its anchor."""
    if route == "anchor":
        populations = [{"spec_id": root["spec_id"], "bindings": {}}]
        return "/api/datasets/analysis/anchor", {"roots": [root], "populations": populations}
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": root},
    }
    return "/api/datasets/analysis", {"tree": tree}


@pytest.mark.parametrize("route", ["analysis", "anchor"])
def test_a_live_root_s_recorded_rows_refuse_a_run_before_its_frame_is_located(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """A run and an anchor refuse on the rows the root's version records before they locate or
    read it."""
    store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        settings=DatasetsBuildSettings(analysis_max_root_rows=1),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    minted = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
    assert minted["coverage"]["rows"] > 1

    def unread(self, root):
        raise AssertionError("a root past the row bound was located or read")

    monkeypatch.setattr(LiveRootSource, "locate", unread)
    monkeypatch.setattr(LiveRootSource, "read", unread)
    root = {
        "spec_id": spec_id,
        "content_version": minted["content_version"],
        "rendering": {"columns": []},
    }
    path, body = _route_call(route, root)
    response = client.post(path, json=body)

    assert response.status_code == 422, response.text
    problem = response.json()
    assert problem["code"] == "over_ceiling"
    assert problem["fix"] == {
        "ceiling_kind": "analysis_root_rows",
        "count": minted["coverage"]["rows"],
        "cap": 1,
    }


@pytest.mark.parametrize("route", ["analysis", "anchor"])
def test_a_frame1_root_past_the_decode_bound_refuses_with_every_permit_held(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    """A root stored as a frame1 document recorded one byte past `frame1_decode_max_bytes` is
    past the bound of a read that decodes it. A run and an anchor locate the root's stored
    frame (`analysis.locate_roots`) before they take a materialise permit, so each refuses
    `over_ceiling` (`bytes`) with every permit held, where a wait for one would refuse a
    retryable 503, and never requests the document."""
    permits = closable_ledgers(monkeypatch)
    store = FakeVersionRecordDatasetStore()
    artifact_store = _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store))
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        artifact_store=artifact_store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    minted = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)
    digest = link_frame1_only(
        store, artifact_store, subject_id=spec_id, content_version=minted["content_version"]
    )
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_inventory SET size_bytes = %s WHERE artifact_digest = %s",
            (FRAME1_PAST_DECODE_CAP, digest),
        )
    requested = spy_on_requests(monkeypatch, artifact_store, digest=digest)
    for held in permits:
        held.closed = True
    root = {
        "spec_id": spec_id,
        "content_version": minted["content_version"],
        "rendering": {"columns": []},
    }
    path, body = _route_call(route, root)

    response = client.post(path, json=body)

    assert response.status_code == 422, response.text
    assert (response.json()["code"], response.json()["ceiling_kind"]) == ("over_ceiling", "bytes")
    assert requested == []


@pytest.mark.parametrize("change", ["oversized", "aged"])
def test_a_stored_answer_serves_whatever_has_become_of_its_root_s_stored_frame(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A run whose key holds a stored answer reads no root frame, so it answers the stored body
    once the root's stored frame is a frame1 document past the decode bound, or has aged out of
    retention. Only a run that computes locates its roots' frames (`analysis.locate_roots`)."""
    store = FakeVersionRecordDatasetStore()
    artifact_store = _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store))
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        artifact_store=artifact_store,
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    content_version = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)[
        "content_version"
    ]
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {
            "data": {
                "spec_id": spec_id,
                "content_version": content_version,
                "rendering": {"columns": []},
            }
        },
    }
    first = client.post("/api/datasets/analysis", json={"tree": tree})
    assert first.status_code == 200, first.text
    digest = link_frame1_only(
        store, artifact_store, subject_id=spec_id, content_version=content_version
    )
    with store.transaction() as tx:
        if change == "oversized":
            tx.execute(
                "UPDATE datasets.artifact_inventory SET size_bytes = %s WHERE artifact_digest = %s",
                (250_000_000, digest),
            )
        else:
            tx.execute(
                "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN "
                "(SELECT artifact_digest FROM datasets.version_artifact WHERE subject_id = %s)",
                (datetime.now(UTC) - timedelta(days=31), spec_id),
            )

    def unread(self, root):
        raise AssertionError("a run with a stored answer read a root")

    monkeypatch.setattr(LiveRootSource, "read", unread)
    again = client.post("/api/datasets/analysis", json={"tree": tree})

    assert again.status_code == 200, again.text
    assert again.json() == first.json()


@pytest.mark.parametrize(
    ("rendering", "summed"),
    [
        pytest.param({"columns": [], "groupby": _GROUPBY}, True, id="groupby"),
        pytest.param({"columns": []}, False, id="plain"),
    ],
)
def test_a_root_under_latest_follows_new_data_in_the_rendering_it_records(
    rendering: dict, summed: bool
) -> None:
    """A root version recording its plain and summed renderings, while the sum is the plain
    frame, follows new data that splits them in the rendering the root names."""
    shared = _one_contributor_rig(_PLAIN_MINT, _SUMMED_MINT)
    _move_to(shared, _MEMBER_A_ROW, _MEMBER_B_ROW)
    root = {
        "spec_id": shared.spec_id,
        "content_version": shared.base_content_version,
        "rendering": rendering,
    }
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": root},
    }

    resp = shared.rig.client.post("/api/datasets/analysis", json={"tree": tree, "latest": True})

    assert resp.status_code == 200, resp.text
    ((moved,),) = (member["roots"] for member in resp.json()["ref"]["members"])
    new_head = shared.rig.head_store.head_for(shared.spec_id).content_version
    assert new_head != shared.base_content_version
    if summed:
        assert shared.version_rows()[moved["content_version"]] == new_head
        assert moved["rendering"]["groupby"] == _GROUPBY
    else:
        assert moved["content_version"] == new_head
        assert "groupby" not in moved["rendering"]
