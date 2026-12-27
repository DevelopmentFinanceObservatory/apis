"""A full groupby collapse records raw and collapsed versions under one spec id through
`POST /api/datasets`.

The test uses real registry, materialisation, and SQLite-backed version storage. Its two
members differ on the synthetic summable `testAxis`.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Callable, Mapping, Sequence
from typing import cast

import httpx
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame
from pydantic import MISSING

import dfo_apis.datasets.serving.reads.serve as serve_module
from dfo_apis.datasets.serving.reads import stored_reads
from dfo_apis.datasets.versions.manifests.description_record import served_record
from dfo_apis.datasets.versions.storage.description_store import read_description
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.datasets.wire.warnings import reporters_combined_message, reporters_summed_message
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_data_tools.description.records.facts import SCHEMA_VERSION, CaveatFact
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.materialise.run import group_generation
from tests.apis.datasets._frame_doubles import _canonical_frame_row, _version_artifact_rows
from tests.apis.datasets._groupby_doubles import (
    _ALL_WITH_PARTIAL,
    _APART,
    _APART_SOLO,
    _LEDGER,
    _LEDGER_PUBLISHER,
    _MEMBER_A,
    _MEMBER_B,
    _MEMBERS,
    _NORTH,
    _ONE_MEMBER,
    _PROVENANCE,
    _RECIPIENT,
    _SECOND_RECIPIENT,
    _TWO_MEMBERS,
    _code_index,
    _code_index_no_summable_axis,
    _coverage_service,
    _Declared,
    _graph,
    _ledger_code_index,
    _ledger_coverage_service,
    _ledger_graph,
    _ledger_sdmx_transport,
    _ledger_spec,
    _sdmx_transport,
    _sole_member_sdmx_transport,
    _spec_id_and_sidecar,
    _spec_id_and_sidecar_sole_member,
)
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore
from tests.apis.datasets._release_doubles import IndexServingRelease
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    dev_provenance_nodes,
    documenting,
    provenance_row,
)

"""A window serving the partial periods a test's catalogue marks."""


def _mint(client, *, spec_id: str, sidecar: dict, options: dict) -> dict:
    resp = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": options,
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_a_full_collapse_mints_its_own_content_version_and_records_both():
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()

    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    assert collapsed["content_version"] != base["content_version"]
    assert collapsed["definition"]["spec_id"] == spec_id == base["definition"]["spec_id"]

    # The sum is a step of the collapsed version's description record, not a warning.
    assert "stat_vars_summed" not in {w["code"] for w in collapsed["warnings"]}

    # The collapse changes output identity. Materialisation resolves the same two members.
    assert len(collapsed["trace"]["resolved_stat_vars"]) == 2
    assert len(base["trace"]["resolved_stat_vars"]) == 2

    # Two distinct rows under this same identity's single `spec_id`: the raw
    # materialisation and the collapsed rendering both stay independently
    # resolvable.
    with version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s "
            "ORDER BY content_version",
            (spec_id,),
        )
    recorded_versions = {row["content_version"] for row in rows}
    assert recorded_versions == {base["content_version"], collapsed["content_version"]}


def test_a_repeat_collapsed_mint_answers_from_the_recorded_version(
    monkeypatch: pytest.MonkeyPatch,
):
    """The second mint finds the collapsed version on record and answers from its stored facts,
    with the warnings the first mint returned."""
    persisted_versions: list[str] = []
    persisted_response = stored_reads.persisted_response

    def _recording_persisted_response(**kwargs):
        persisted_versions.append(kwargs["persisted"].content_version)
        return persisted_response(**kwargs)

    monkeypatch.setattr(stored_reads, "persisted_response", _recording_persisted_response)
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    options = {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}}

    first = _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
    second = _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)

    assert persisted_versions == [first["content_version"]]
    assert second["warnings"] == first["warnings"]


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"format": "parquet", "bundle": False, "layout": "frame"}, id="plain"),
        pytest.param({"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}}, id="sum"),
    ],
)
@pytest.mark.parametrize("mixed", [False, True], ids=["one-year-head", "mixed-year-head"])
def test_a_repeat_latest_mint_rebuilds_a_head_serving_members_at_different_years(
    options: dict, mixed: bool
) -> None:
    """A `latest` mint's head is reused by a repeat mint inside the recheck window, with no
    SDMX read. A head whose fingerprint records its members served at 2019 and 2020, as one
    minted before a `latest` read served one year records, is not reused: the repeat mint
    reads SDMX again and rebuilds."""
    transport = _sdmx_transport()
    reads: list[httpx.Request] = []

    def counting(request: httpx.Request) -> httpx.Response:
        reads.append(request)
        return transport.handler(request)

    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=httpx.MockTransport(counting),
        version_store=version_store,
        head_writer=LiveHeadStore(store=version_store),
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar(window={"kind": "latest"})
    _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
    if mixed:
        with version_store.transaction() as tx:
            (head,) = tx.fetch_all("SELECT subject_id, dependencies FROM datasets.subject_head", ())
            latest_years = [
                {"stat_var": f"dcid:{member}", "elected": year, "served": year}
                | {"facet_ids": [], "omitted": []}
                for member, year in ((_MEMBER_A, 2019), (_MEMBER_B, 2020))
            ]
            tx.execute(
                "UPDATE datasets.subject_head SET dependencies = %s WHERE subject_id = %s",
                ({**head["dependencies"], "latest_years": latest_years}, head["subject_id"]),
            )
    read_before = len(reads)

    _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)

    assert (len(reads) > read_before) is mixed


_STORED_SUMMED = {
    "code": "stat_vars_summed",
    "severity": "info",
    "message": "The series sums observations from more than one StatVar.",
}


@pytest.mark.parametrize(
    "stored",
    [
        _STORED_SUMMED,
        {
            **_STORED_SUMMED,
            "contributing_member_count": 2,
            "stat_var_ref": "dcid:spec_recorded",
            "stat_var_label": "Label recorded before a code-index re-export",
        },
    ],
    ids=["without_structured_fields", "structured"],
)
def test_a_repeat_collapsed_mint_keeps_a_stored_summed_warning(stored: dict):
    """A collapsed version minted while collapses reported their sum as a warning stores a
    `stat_vars_summed` entry, with or without the structured fields. The re-mint returns it
    unchanged, once, and equals a snapshot read of the same version."""
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    options = {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}}

    first = _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
    content_version = first["content_version"]
    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT warnings FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
        assert row is not None
        tx.execute(
            "UPDATE datasets.version_record SET warnings = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (json.dumps([stored, *cast(list, row["warnings"])]), spec_id, content_version),
        )

    second = _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
    snapshot = client.get(f"/api/datasets/{spec_id}/{content_version}")
    assert snapshot.status_code == 200, snapshot.text

    assert second["content_version"] == content_version
    assert [w for w in second["warnings"] if w["code"] == "stat_vars_summed"] == [stored]
    assert second["warnings"] == snapshot.json()["warnings"]


def test_a_multi_chunk_group_mint_streams_the_canonical_frame_of_its_single_chunk_run(
    monkeypatch: pytest.MonkeyPatch,
):
    """One member per chunk gives the canonical frame writer two chunks; its stored frame has the
    digest the default single-chunk run stores."""
    chunk_counts: list[int] = []
    render_and_store_canonical_frame = serve_module.render_and_store_canonical_frame

    def _counting_render_and_store_canonical_frame(*, frame_chunks, **kwargs):
        chunks: list[Frame] = list(frame_chunks)
        chunk_counts.append(len(chunks))
        return render_and_store_canonical_frame(frame_chunks=chunks, **kwargs)

    monkeypatch.setattr(
        serve_module,
        "render_and_store_canonical_frame",
        _counting_render_and_store_canonical_frame,
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    frame_digests: list[str] = []
    for target_rows in (100_000, 1):
        monkeypatch.setattr(group_generation, "FRAME_CHUNK_TARGET_ROWS", target_rows)
        version_store = FakeVersionRecordDatasetStore()
        client = _client(
            graph=_graph(),
            sdmx_transport=_sdmx_transport(),
            version_store=version_store,
            code_index=_code_index(),
            coverage=_coverage_service(),
        )
        manifest = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
        rows = _version_artifact_rows(
            version_store, subject_id=spec_id, content_version=manifest["content_version"]
        )
        frame_digests.append(cast(str, _canonical_frame_row(rows)["artifact_digest"]))

    assert chunk_counts == [1, 2]
    assert frame_digests[0] == frame_digests[1]


def test_a_collapse_writes_the_canonical_frame_of_the_base_and_the_collapsed_version():
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()

    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    with version_store.transaction() as tx:
        versions = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s",
            (spec_id,),
        )
    (base_version,) = {row["content_version"] for row in versions} - {collapsed["content_version"]}
    for content_version in (base_version, collapsed["content_version"]):
        _canonical_frame_row(
            _version_artifact_rows(
                version_store, subject_id=spec_id, content_version=content_version
            )
        )


def test_a_full_collapse_reports_the_collapsed_coverage_not_the_raw_one():
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()

    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    # Two members, same recipient/period, sum to one row.
    assert base["coverage"]["rows"] == 2
    assert collapsed["coverage"]["rows"] == 1
    assert collapsed["series_count"] == 1


def test_a_sole_contributor_full_collapse_mints_the_identical_raw_content_version():
    """The single-contributor no-op case: a described-arm spec resolving exactly one member's own
    full collapse produces a frame byte-identical to the raw one, so the
    collapsed `content_version` equals the raw one and only one version
    record is written under this `spec_id` -- exercised end to end through
    `dfo_apis.datasets.serving.reads.serve` (`POST /api/datasets`), not a synthetic `_reshape`
    fixture.
    """
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sole_member_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(stat_vars=(_MEMBER_A,)),
    )
    spec_id, sidecar = _spec_id_and_sidecar_sole_member()

    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    assert collapsed["content_version"] == base["content_version"]
    assert "stat_vars_summed" not in {w["code"] for w in collapsed["warnings"]}

    with version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s",
            (spec_id,),
        )
    assert {row["content_version"] for row in rows} == {base["content_version"]}


def test_a_by_omitting_stat_var_refuses_when_this_deployment_declares_no_summable_axis():
    """Two described members have no summable axis in this index. Omitting `stat_var` raises
    `rollup_not_summable` because the request asks for one series.
    """
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index_no_summable_axis(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar()

    base = _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    assert base["coverage"]["rows"] == 2

    resp = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
        },
    )

    assert resp.status_code == 422, resp.text
    problem = resp.json()
    assert problem["code"] == "rollup_not_summable"
    assert problem["pointer"] == "/options/groupby"
    assert "no summable axis" in problem["detail"]


def test_a_sole_contributor_with_no_summable_axis_still_serves_unchanged():
    """With one resolved member, grouping preserves the row even when the index has no
    summable axes.
    """
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sole_member_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index_no_summable_axis(),
        coverage=_coverage_service(stat_vars=(_MEMBER_A,)),
    )
    spec_id, sidecar = _spec_id_and_sidecar_sole_member()

    resp = client.post(
        "/api/datasets",
        json={
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
        },
    )

    assert resp.status_code == 200, resp.text
    assert resp.json()["coverage"]["rows"] == 1


def _marking(serve_catalogue: Callable[[Catalogue], None], mark: str) -> None:
    """Serve a catalogue documenting `_PROVENANCE` with `mark` partial."""
    arcs = {**dev_provenance_nodes()["provenance/OECDDAC2A"], "partialObservationDate": (mark,)}
    serve_catalogue(documenting({_PROVENANCE: arcs}))


def _records(version_store: FakeVersionRecordDatasetStore) -> dict[str, dict[str, object]]:
    with version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT content_version, incomplete_after, frame_summed FROM datasets.version_record"
        )
    return {row["content_version"]: row for row in rows}


def _partial(stat_vars: list[str], mark: str) -> list[dict[str, object]]:
    return [
        {
            "provenance": _PROVENANCE,
            "stat_vars": stat_vars,
            "source": _PROVENANCE,
            "status": "partial",
            "partial_period": mark,
        }
    ]


def test_a_summed_version_stores_the_raw_judgement_of_its_rows(
    serve_catalogue: Callable[[Catalogue], None],
) -> None:
    """The source marks 2020 partial and the window opts in to it. The sum of both members
    names its row by the spec id under the members' provenance, so it is partial from the
    members' mark."""
    _marking(serve_catalogue, "2020")
    version_store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=version_store,
        code_index=_code_index(),
        coverage=_coverage_service(),
    )
    spec_id, sidecar = _spec_id_and_sidecar(window=_ALL_WITH_PARTIAL)

    collapsed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    recorded = _records(version_store)
    summed = recorded.pop(collapsed["content_version"])
    (raw,) = recorded.values()
    assert summed["frame_summed"]
    assert raw["incomplete_after"] == _partial([f"dcid:{_MEMBER_A}", f"dcid:{_MEMBER_B}"], "2020")
    assert summed["incomplete_after"] == _partial([f"dcid:{spec_id}"], "2020")


# A dataset of several member provenances: `dataset/Ledger` files member A's series under one
# provenance and member B's under another, as a register filed by publisher does.
# `dataset/Solo` is a declared Dataset whose one member provenance files both. `_SPLIT` files
# member A under North at Kenya and under South at Uganda, one StatVar at two series keys.


# `_APART` files member A under North at Kenya and member B under South at Uganda, so no
# recipient's total adds two reporters' rows; `_APART_SOLO` files both under Solo's one member.
# `_FOUR` files four reporters: North and South at Kenya, whose total by recipient adds both,
# East at Uganda and West at Tanzania, each a total of its own.


def _ledger_client(
    *,
    dataset_refreshed: str | None = None,
    declared: _Declared = _TWO_MEMBERS,
    version_store: FakeVersionRecordDatasetStore | None = None,
    artifact_store=None,
    absent_zero: bool = False,
    years: Mapping[str, Sequence[int]] | None = None,
    recipe_store=None,
    version_lister=None,
    settings=None,
    release: IndexServingRelease | None = None,
    description_store=None,
):
    """A client serving a release whose code index declares `declared`, as a production
    request reads its release's index, or `release` when given, storing Analysis recipes in
    `recipe_store` and reading descriptions from `description_store`, built with `settings`."""
    return _client(
        graph=_ledger_graph(dataset_refreshed=dataset_refreshed, declared=declared),
        sdmx_transport=_ledger_sdmx_transport(declared),
        version_store=version_store
        if version_store is not None
        else FakeVersionRecordDatasetStore(),
        artifact_store=artifact_store,
        release=release
        if release is not None
        else IndexServingRelease(_ledger_code_index(declared, absent_zero=absent_zero)),
        coverage=_ledger_coverage_service(declared, years=years),
        recipe_store=recipe_store,
        version_lister=version_lister,
        settings=settings,
        description_store=description_store,
    )


@pytest.mark.parametrize(
    "pin",
    [None, {"state": "value", "ref": _LEDGER}, {"state": "set", "refs": [_LEDGER]}],
    ids=["unpinned", "pinned", "pinned_set"],
)
def test_a_mint_of_a_dataset_of_two_member_provenances_serves_both_members(pin):
    """The read of an identity pinning the dataset is scoped to its member provenances
    (`adapter.provenance_pin`), so it serves what the unpinned identity serves."""
    spec_id, sidecar = _ledger_spec(pin)

    manifest = _mint(_ledger_client(), spec_id=spec_id, sidecar=sidecar, options={"bundle": False})

    counts = {
        entry["ref"]: entry["observation_count"]
        for entry in manifest["trace"]["resolved_stat_vars"]
    }
    assert counts == {f"dcid:{_MEMBER_A}": 1, f"dcid:{_MEMBER_B}": 1}
    assert [
        entry["ref"] for entry in manifest["trace"]["facets"] if entry["axis"] == "provenance"
    ] == [_LEDGER]
    assert "coverage_below_scope" not in {w["code"] for w in manifest["warnings"]}


@pytest.mark.parametrize(
    ("dataset_refreshed", "token"),
    [(None, "2026-05-01"), ("2026-06-01", "2026-06-01"), ("2026-04-01", "2026-05-01")],
    ids=["newest_member", "dataset_node", "member_newer_than_node"],
)
def test_a_dataset_of_two_member_provenances_cites_its_id_with_one_refresh_date(
    dataset_refreshed, token
):
    """The source token of a dataset of several members is the newest refresh date of its
    Dataset node and every member (`facets._probe_provenance_refresh`), so a member's new
    import moves it."""
    spec_id, sidecar = _ledger_spec()

    manifest = _mint(
        _ledger_client(dataset_refreshed=dataset_refreshed),
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False},
    )

    assert manifest["trace"]["source_revisions"] == [{"source": _LEDGER, "revision": token}]


@pytest.mark.parametrize("target_rows", [100_000, 1], ids=["one_chunk", "chunk_per_member"])
def test_a_sum_over_two_member_provenances_of_one_dataset_folds_to_one_total(
    target_rows, monkeypatch: pytest.MonkeyPatch
):
    """The members' rows carry different provenances of one dataset, which agree
    (`render._reshape_groupby_collapse`), so the sum is one row for the recipient."""
    monkeypatch.setattr(group_generation, "FRAME_CHUNK_TARGET_ROWS", target_rows)
    spec_id, sidecar = _ledger_spec()

    collapsed = _mint(
        _ledger_client(),
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    assert collapsed["coverage"]["rows"] == 1


@pytest.mark.parametrize(
    ("declared", "warned"),
    [
        pytest.param(_TWO_MEMBERS, True, id="two-members"),
        pytest.param(_ONE_MEMBER, False, id="one-member"),
    ],
)
def test_a_sum_over_two_reporting_organisations_warns_reporters_summed(
    declared: _Declared, warned: bool
):
    """Both datasets declare their members reporting organisations. The sum over the
    recipient of North's and South's rows warns `reporters_summed`, and the
    unsummed version does not; Solo's one member files both rows, so its sum does not. The
    summed version's description states it as a caveat on its `sum_variables` step, which
    holds `reporters_summed`."""
    spec_id, sidecar = _ledger_spec()
    store = FakeVersionRecordDatasetStore()
    client = _ledger_client(declared=declared, version_store=store)

    raw, summed = (
        _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
        for options in (
            {"bundle": False},
            {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
        )
    )

    assert "reporters_summed" not in {warning["code"] for warning in raw["warnings"]}
    assert [
        (w["message"], w.get("reporting_organisation_count"))
        for w in summed["warnings"]
        if w["code"] == "reporters_summed"
    ] == ([(reporters_summed_message(), 2)] if warned else [])
    assert "reporters_combined" not in {warning["code"] for warning in summed["warnings"]}
    with store.transaction() as tx:
        record = read_description(
            tx, id=summed["definition"]["spec_id"], content_version=summed["content_version"]
        )
    assert record is not None and record.steps is not None and record.caveats is not None
    (sum_step,) = [step for step in record.steps if step.op == "sum_variables"]
    assert sum_step.reporters_summed is (True if warned else MISSING)
    assert [caveat for caveat in record.caveats if caveat.kind == "reporters_summed"] == (
        [CaveatFact(kind="reporters_summed", step=sum_step.id)] if warned else []
    )
    assert "reporters_combined" not in {caveat.kind for caveat in record.caveats}


@pytest.mark.parametrize(
    ("declared", "warned"),
    [pytest.param(_APART, True, id="two-reporters"), pytest.param(_APART_SOLO, False, id="one")],
)
def test_a_frame_of_two_reporting_organisations_side_by_side_warns_reporters_combined(
    declared: _Declared, warned: bool
):
    """North files Kenya's row and South Uganda's, and each reads the other's member as zero
    where it is absent, so the sum by recipient adds no two reporters' rows and
    `reporters_summed` stays silent. The frame, raw or summed, still sets the figures of two
    reporting organisations side by side and warns `reporters_combined`, counting them, once.
    Its stored description holds no such caveat; a read states the count in a caveat naming
    nothing, from the stored warning (`served_record`). Solo's one member files
    both rows, so its frames warn nothing."""
    spec_id, sidecar = _ledger_spec(recipients=(_RECIPIENT, _SECOND_RECIPIENT))
    store = FakeVersionRecordDatasetStore()
    client = _ledger_client(declared=declared, absent_zero=True, version_store=store)

    raw, summed = (
        _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
        for options in (
            {"bundle": False},
            {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
        )
    )

    assert summed["coverage"]["rows"] == 2
    for manifest in (raw, summed):
        assert _reporter_warnings(manifest) == (
            [
                {
                    "code": "reporters_combined",
                    "severity": "warn",
                    "message": reporters_combined_message(2),
                    "reporting_organisation_count": 2,
                }
            ]
            if warned
            else []
        )
        snapshot = client.get(f"/api/datasets/{spec_id}/{manifest['content_version']}")
        assert snapshot.status_code == 200, snapshot.text
        assert _reporter_warnings(snapshot.json()) == _reporter_warnings(manifest)
        with store.transaction() as tx:
            record = read_description(tx, id=spec_id, content_version=manifest["content_version"])
        assert record is not None and record.caveats is not None
        assert "reporters_combined" not in {caveat.kind for caveat in record.caveats}
        served = served_record(record, warnings=manifest["warnings"])
        assert served.caveats is not None
        assert [caveat for caveat in served.caveats if caveat.kind == "reporters_combined"] == (
            [CaveatFact(kind="reporters_combined", count=2)] if warned else []
        )
        if warned:
            assert served.schema_version == SCHEMA_VERSION


def _reporter_warnings(manifest: dict) -> list[dict]:
    return [
        warning
        for warning in manifest["warnings"]
        if warning["code"] in ("reporters_summed", "reporters_combined")
    ]


@pytest.mark.parametrize(
    "pin",
    [{"state": "value", "ref": _NORTH}, {"state": "set", "refs": [_NORTH]}],
    ids=["value", "set"],
)
def test_a_pin_on_a_member_provenance_serves_that_member_alone(pin):
    """A member pin scopes the read to that member (`adapter.provenance_pin`) and binds the
    dataset's id on the provenance axis, so the mint serves North's member alone and cites
    the dataset."""
    spec_id, sidecar = _ledger_spec(pin)

    manifest = _mint(_ledger_client(), spec_id=spec_id, sidecar=sidecar, options={"bundle": False})

    counts = {
        entry["ref"]: entry["observation_count"]
        for entry in manifest["trace"]["resolved_stat_vars"]
    }
    assert counts == {f"dcid:{_MEMBER_A}": 1, f"dcid:{_MEMBER_B}": 0}
    assert [
        entry["ref"] for entry in manifest["trace"]["facets"] if entry["axis"] == "provenance"
    ] == [_LEDGER]


@pytest.mark.parametrize(
    "pin",
    [{"state": "value", "ref": _NORTH}, {"state": "set", "refs": [_NORTH]}],
    ids=["value", "set"],
)
def test_a_sum_pinned_to_a_member_leaves_out_the_series_other_members_file(pin):
    """The pin scopes the sum to North's accounts. South files member B's series and holds
    nothing in 2020, so B's absence from the pinned 2020 total would read unknown were South
    in scope. Outside it, the series adds nothing and the total is North's row."""
    spec_id, sidecar = _ledger_spec(pin)
    client = _ledger_client(absent_zero=True, years={_MEMBER_B: [2019]})

    summed = _mint(
        client,
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
    )

    assert summed["coverage"]["rows"] == 1


def _served_texts(data: bytes) -> list[str]:
    """`data` as text: each file of a zip, the rows of a Parquet file, else the bytes."""
    if data.startswith(b"PK"):
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            return [text for name in bundle.namelist() for text in _served_texts(bundle.read(name))]
    if data.startswith(b"PAR1"):
        return [json.dumps(pq.read_table(io.BytesIO(data)).to_pylist(), default=str)]
    return [data.decode("utf-8", errors="replace")]


@pytest.mark.parametrize("declared", [_TWO_MEMBERS, _ONE_MEMBER], ids=["two-members", "one-member"])
def test_a_mint_of_a_declared_dataset_names_its_members_only_as_reporters(
    declared: _Declared, serve_catalogue: Callable[[Catalogue], None]
):
    """Every row, ref and citation a mint serves or stores names the dataset: its manifests,
    traces and citations, and every file it writes (frame, CSV, bundle, summed version). The
    dataset's citation takes the source and Data Commons its members' catalogue rows share,
    as Search cites it. A member appears only in a file's `reporting_organisation` column:
    each unsummed row names the member that filed it, and the sum over the recipient keeps
    the member its rows share and names none where two members filed them."""
    serve_catalogue(
        FakeCatalogue(
            provenances={
                member: provenance_row(member, DFO, source=_LEDGER_PUBLISHER)
                for member in declared.members
            }
        )
    )
    version_store = FakeVersionRecordDatasetStore()
    artifacts = _InventoryRecordingArtifactStore(
        inventory=LiveArtifactInventory(store=version_store)
    )
    client = _ledger_client(
        declared=declared, version_store=version_store, artifact_store=artifacts
    )
    spec_id, sidecar = _ledger_spec()

    manifests = [
        _mint(client, spec_id=spec_id, sidecar=sidecar, options=options)
        for options in (
            {"bundle": False},
            {"bundle": True},
            {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}},
        )
    ]

    assert [manifest["coverage"]["rows"] for manifest in manifests] == [2, 2, 1]
    (cited,) = manifests[0]["citation"]["sources"]
    assert (cited["ref"], cited["source"]["ref"], cited["data_commons"]["id"]) == (
        declared.dataset,
        _LEDGER_PUBLISHER,
        "dfo",
    )
    texts = [json.dumps(manifest) for manifest in manifests]
    assert not [member for member in _MEMBERS if any(member in text for text in texts)]
    files = [text for data in artifacts._objects.values() for text in _served_texts(data)]
    assert any(declared.dataset in text for text in files)
    for text in files:
        if any(member in text for member in _MEMBERS):
            assert "reporting_organisation" in text
    # The canonical frames of the version and its sum, beside the series statistics tables.
    frames = [
        pq.read_table(io.BytesIO(data))
        for data in artifacts._objects.values()
        if data.startswith(b"PAR1")
    ]
    reported = {
        tuple(sorted(table.column("reporting_organisation").to_pylist(), key=str))
        for table in frames
        if "time_period" in table.column_names
    }
    filers = tuple(sorted(provenance for _, provenance, _, _ in declared.rows))
    shared = declared.members[0] if len(declared.members) == 1 else None
    assert reported == {filers, (shared,)}
