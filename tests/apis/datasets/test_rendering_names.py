"""Each artifact link names the frame read from its file in its own transaction, and a mint
records the name of each data artifact it lists before it answers, named as dfo-ai names the
frame it reads from that artifact.

`rendering_name_vectors.json` holds names dfo-ai's data-mcp gave (`frame_materialisation
._ref_or_refusal`, `common.materialisation.frame_name.frame_ref_for`): each vector lists a
manifest's artifacts, the options data-mcp minted with, the artifact it selected and the frame
pair it named. Its artifacts cover two recorded mint manifests, a served-from-store entry built
by `render.stored_artifact_entry`, an incomplete twin, a stamped and an unstamped kinds
rendering, a cut, a groupby with an unsorted `by`, and the version's own pair.

The door tests run the composed app over the SQLite version store and read
`datasets.rendering_name` back.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.versions.storage.rendering_names import rendering_name
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.models.manifest import ArtifactEntryModel
from dfo_apis.datasets.wire.records.versions import RenderingName
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.serving.reads.test_serve_bounds import _mint_body
from tests.apis.datasets.test_remint_returns_persisted_version import _arcs, _client

_VECTORS = json.loads(Path(__file__).with_name("rendering_name_vectors.json").read_text())[
    "vectors"
]


def _entry(artifact: dict) -> ArtifactEntryModel:
    return ArtifactEntryModel(
        bytes=1,
        media_type="application/vnd.apache.parquet",
        created_at="2026-11-17T16:07:02+00:00",
        tier="working",
        url="/api/datasets/spec_x/cv_x/files/sha256:x",
        **artifact,
    )


@pytest.mark.parametrize("vector", _VECTORS, ids=[vector["name"] for vector in _VECTORS])
def test_the_artifact_data_mcp_reads_is_named_as_data_mcp_names_its_frame(vector: dict):
    (selected,) = [
        artifact
        for artifact in vector["artifacts"]
        if artifact["artifact_digest"] == vector["selected_artifact_digest"]
    ]

    name = rendering_name(
        _entry(selected), spec_id=vector["spec_id"], content_version=vector["content_version"]
    )

    assert name is not None
    assert (name.spec_id, name.frame_version) == (
        vector["frame"]["spec_id"],
        vector["frame"]["content_version"],
    )
    assert name.content_version == vector["content_version"]


def test_the_series_statistics_name_no_frame():
    statistics = _entry({"artifact_digest": "sha256:s", "rendering": {"statistics": "series"}})

    assert rendering_name(statistics, spec_id="spec_x", content_version="cv_x") is None


def test_a_name_holds_only_the_inputs_it_was_computed_from():
    """A stamp on a file whose columns ask for no kinds is not in the name or the row, and a
    rendering named by the version's own pair holds no digest."""
    stamp = "e" * 64
    unkinded = rendering_name(
        _entry(
            {
                "artifact_digest": "sha256:a",
                "rendering": {"format": "parquet", "layout": "frame", "columns": ["unit"]},
                "enrichment_stamp": stamp,
            }
        ),
        spec_id="spec_x",
        content_version="cv_x",
    )
    plain = rendering_name(
        _entry(
            {
                "artifact_digest": "sha256:b",
                "rendering": {"format": "parquet", "layout": "frame"},
                "enrichment_stamp": stamp,
            }
        ),
        spec_id="spec_x",
        content_version="cv_x",
    )

    assert unkinded is not None and plain is not None
    assert (unkinded.rendering, unkinded.artifact_digest, unkinded.enrichment_stamp) == (
        {"columns": ["unit"]},
        "sha256:a",
        None,
    )
    assert (plain.frame_version, plain.rendering, plain.artifact_digest) == ("cv_x", {}, None)


_PLAIN = {"format": "parquet", "bundle": False, "layout": "frame"}
_SUMMED = {**_PLAIN, "groupby": {"by": ["time_period"], "op": "sum"}}


def _names(version_store) -> dict[str, dict]:
    with version_store.transaction() as tx:
        rows = tx.fetch_all("SELECT * FROM datasets.rendering_name")
    return {row["frame_version"]: row for row in rows}


def _expected(manifest: dict, options: dict) -> str:
    """The frame version of the artifact of `options` `manifest` lists."""
    (artifact,) = [a for a in manifest["artifacts"] if a["rendering"] == options]
    name = rendering_name(
        ArtifactEntryModel.model_validate(artifact),
        spec_id=manifest["definition"]["spec_id"],
        content_version=manifest["content_version"],
    )
    assert name is not None
    return name.frame_version


def test_a_mint_records_the_name_of_each_data_artifact_it_renders(version_store):
    """The first mint records the version and renders its file. A second rendering of the
    version on record renders and links another, and is named under the same version."""
    stat_vars = ["dcid:NamedRenders"]
    client, _ = _client(version_store=version_store, stat_vars=stat_vars, arcs=_arcs(stat_vars))

    plain = client.post("/api/datasets", json={**_mint_body(statvars=stat_vars), "options": _PLAIN})
    summed = client.post(
        "/api/datasets", json={**_mint_body(statvars=stat_vars), "options": _SUMMED}
    )

    assert plain.status_code == 200 and summed.status_code == 200
    plain_body, summed_body = plain.json(), summed.json()
    names = _names(version_store)
    content_version = plain_body["content_version"]
    (summed_artifact,) = [a for a in summed_body["artifacts"] if a["rendering"] == _SUMMED]
    assert set(names) == {content_version, _expected(summed_body, _SUMMED)}
    assert names[content_version]["content_version"] == content_version
    assert names[content_version]["rendering"] == {}
    summed_name = names[_expected(summed_body, _SUMMED)]
    assert summed_name["content_version"] == content_version
    assert summed_name["rendering"] == {"groupby": {"by": ["time_period"], "op": "sum"}}
    assert summed_name["artifact_digest"] == summed_artifact["artifact_digest"]


def test_a_mint_served_from_the_store_records_the_name_of_what_it_lists(version_store):
    """A repeat mint is a head hit: it answers from the stored link and renders nothing, and
    still records the name of the artifact it lists, so a link made before names were recorded
    gains its row (`rendering_names.named`, the one repair path)."""
    stat_vars = ["dcid:NamedServedFromStore"]
    client, _ = _client(version_store=version_store, stat_vars=stat_vars, arcs=_arcs(stat_vars))
    body = {**_mint_body(statvars=stat_vars), "options": _SUMMED}
    first = client.post("/api/datasets", json=body).json()
    with version_store.transaction() as tx:
        tx.execute("DELETE FROM datasets.rendering_name")

    again = client.post("/api/datasets", json=body)

    assert again.status_code == 200
    assert again.json()["artifacts"] == first["artifacts"]
    assert _expected(again.json(), _SUMMED) in _names(version_store)


def test_a_name_on_record_keeps_its_first_row(version_store):
    stat_vars = ["dcid:NamedKeepsFirst"]
    client, _ = _client(version_store=version_store, stat_vars=stat_vars, arcs=_arcs(stat_vars))
    body = {**_mint_body(statvars=stat_vars), "options": _SUMMED}
    first = client.post("/api/datasets", json=body).json()
    created = _names(version_store)[_expected(first, _SUMMED)]["created_at"]

    again = client.post("/api/datasets", json=body)

    assert again.status_code == 200
    assert _names(version_store)[_expected(first, _SUMMED)]["created_at"] == created


class _FailingNames(LiveVersionRecordWriter):
    def record_rendering_names(self, names) -> None:
        raise DatasetsStoreUnavailable("rendering names unavailable")


def test_a_mint_whose_names_cannot_be_recorded_refuses_retryable(version_store):
    """A manifest leaves the mint only once the names of what it lists are on record."""
    stat_vars = ["dcid:NamedUnrecorded"]
    client, _ = _client(
        version_store=version_store,
        stat_vars=stat_vars,
        arcs=_arcs(stat_vars),
        version_writer=_FailingNames(store=version_store),
    )

    resp = client.post("/api/datasets", json={**_mint_body(statvars=stat_vars), "options": _PLAIN})

    assert resp.status_code == 503
    assert resp.json()["retryable"] is True


def test_a_collapsed_version_minted_at_a_head_hit_names_its_rendering_under_its_own_version():
    """A groupby that sums away a member records a derived version of its own, and the name of
    its rendering points at that version."""
    from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as collapse

    version_store = FakeVersionRecordDatasetStore()
    client = collapse._client(
        graph=collapse._graph(),
        sdmx_transport=collapse._sdmx_transport(),
        version_store=version_store,
        code_index=collapse._code_index(),
        coverage=collapse._coverage_service(),
    )
    spec_id, sidecar = collapse._spec_id_and_sidecar()
    options = {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}}

    base = collapse._mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})
    collapsed = collapse._mint(client, spec_id=spec_id, sidecar=sidecar, options=options)

    assert collapsed["content_version"] != base["content_version"]
    (artifact,) = [a for a in collapsed["artifacts"] if a["rendering"].get("groupby") is not None]
    name = _names(version_store)[_expected(collapsed, artifact["rendering"])]
    assert name["spec_id"] == spec_id
    assert name["content_version"] == collapsed["content_version"]
    assert name["artifact_digest"] == artifact["artifact_digest"]


def _named_in(rig) -> set[str]:
    with rig.version_store.transaction() as tx:
        rows = tx.fetch_all("SELECT frame_version FROM datasets.rendering_name")
    return {row["frame_version"] for row in rows}


def _forget_names(rig) -> None:
    with rig.version_store.transaction() as tx:
        tx.execute("DELETE FROM datasets.rendering_name")


def _names_of(manifest: dict) -> set[str]:
    names = (
        rendering_name(
            ArtifactEntryModel.model_validate(artifact),
            spec_id=manifest["definition"]["spec_id"],
            content_version=manifest["content_version"],
        )
        for artifact in manifest["artifacts"]
    )
    return {name.frame_version for name in names if name is not None}


def _names_linked_under(rig, spec_id: str, content_version: str) -> set[str]:
    """The names of the files the snapshot of the version lists, the canonical frame file
    aside. A door links it beside the file it answers with and lists it to no caller."""
    resp = rig.client.get(f"/api/datasets/{spec_id}/{content_version}")
    assert resp.status_code == 200, resp.text
    snapshot = resp.json()
    snapshot["artifacts"] = [
        artifact
        for artifact in snapshot["artifacts"]
        if artifact["rendering"] != CANONICAL_FRAME_RENDERING
    ]
    return _names_of(snapshot)


def test_every_door_that_links_a_data_file_names_it_before_it_answers():
    """Each door that links a data file names it in the link's transaction, each starting from
    an empty table: the mint, GETs that render a file, the refresh's render of the collapse at a
    head no rendering of it was made from, and a refresh's rebuild. A GET answered from the head
    links nothing and names nothing, and the `/options` rebuild links no data file."""
    from tests.apis.datasets.doors.minting.test_refresh_door import (
        _GROUPBY,
        _PAST_MAX_AGE,
        _collapse_rig,
    )
    from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as collapse_fixture

    collapsed = _collapse_rig()
    rig, spec_id = collapsed.rig, collapsed.spec_id
    assert _names_linked_under(rig, spec_id, collapsed.collapsed_content_version) <= _named_in(rig)

    # The collapse and the first plain read are served on the work executor, which renders
    # each file.
    for query in ("bundle=false&groupby.by=recipient&groupby.op=sum", "bundle=false"):
        _forget_names(rig)
        got = rig.client.get(f"/api/datasets/{spec_id}?{query}")
        assert got.status_code == 200, got.text
        assert set() < _names_of(got.json()) <= _named_in(rig)

    # The second plain read is answered from the head on the read executor, which links
    # nothing and names nothing.
    _forget_names(rig)
    got = rig.client.get(f"/api/datasets/{spec_id}?bundle=false")
    assert got.status_code == 200, got.text
    assert _named_in(rig) == set()

    collapsed.move_data()
    _forget_names(rig)
    options = rig.client.get(f"/api/datasets/{spec_id}/options")
    assert options.status_code == 200, options.text
    rebuilt = options.json()["content_version"]
    assert rebuilt != collapsed.base_content_version
    # The rebuild links the canonical frame and the statistics alone.
    assert _names_linked_under(rig, spec_id, rebuilt) == set()

    # No collapse was made from the rebuilt head, so the refresh renders one from it.
    refreshed = rig.refresh(spec_id=spec_id, content_version=collapsed.collapsed_content_version)
    assert refreshed.status_code == 200, refreshed.text
    moved_to = refreshed.json()["frame"]["content_version"]
    assert rig.head_store.head_for(spec_id).content_version == rebuilt
    assert set() < _names_linked_under(rig, spec_id, moved_to) <= _named_in(rig)

    rig.body["text"] = collapse_fixture._CSV_BODY.replace(",1000,", ",7000,")
    rig.head_store.age_head(spec_id, age=_PAST_MAX_AGE)
    _forget_names(rig)
    refreshed = rig.refresh(spec_id=spec_id, content_version=collapsed.collapsed_content_version)
    assert refreshed.status_code == 200, refreshed.text
    moved_again = refreshed.json()["frame"]["content_version"]
    assert rig.head_store.head_for(spec_id).content_version != rebuilt
    assert collapsed.recorded_groupby(moved_again) == [_GROUPBY]
    assert set() < _names_linked_under(rig, spec_id, moved_again) <= _named_in(rig)


def test_a_refresh_names_the_plain_file_it_links_under_a_head_another_rendering_made():
    """A frame recorded under the plain and the summed rendering refreshes as the plain one.
    When a groupby mint moved the head, the head links no plain file, and the refresh links one
    there and names it."""
    from tests.apis.datasets.doors.minting.test_refresh_door import (
        _MEMBER_A_ROW,
        _PLAIN_MINT,
        _SUMMED_MINT,
        _move_to,
        _one_contributor_rig,
    )
    from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as collapse_fixture

    shared = _one_contributor_rig(_PLAIN_MINT, _SUMMED_MINT)
    rig, spec_id = shared.rig, shared.spec_id
    _move_to(shared, _MEMBER_A_ROW.replace(",1000,", ",3000,"))
    _spec_id, sidecar = collapse_fixture._spec_id_and_sidecar()
    collapse_fixture._mint(rig.client, spec_id=spec_id, sidecar=sidecar, options=_SUMMED_MINT)
    head = rig.head_store.head_for(spec_id).content_version
    assert head != shared.base_content_version
    _forget_names(rig)

    resp = rig.refresh(spec_id=spec_id, content_version=shared.base_content_version)

    assert resp.status_code == 200, resp.text
    assert resp.json()["frame"]["content_version"] == head
    assert head in _names_linked_under(rig, spec_id, head)
    assert head in _named_in(rig)


class _StatementRecordingStore(FakeVersionRecordDatasetStore):
    """The SQLite version store, recording each statement a transaction executes."""

    def __init__(self) -> None:
        super().__init__()
        self.executed: list[tuple[str, tuple[object, ...]]] = []

    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        with super().transaction() as tx:
            execute = tx.execute

            def recording(sql: str, params: tuple[object, ...] = ()) -> None:
                self.executed.append((sql, tuple(params)))
                execute(sql, params)

            tx.execute = recording
            yield tx


def _name(frame_version: str, *, content_version: str = "cv_x") -> RenderingName:
    return RenderingName(
        spec_id="spec_x",
        frame_version=frame_version,
        content_version=content_version,
        rendering={"groupby": {"by": ["recipient"], "op": "sum"}},
        artifact_digest=f"sha256:{frame_version}",
        enrichment_stamp=None,
    )


def test_names_are_inserted_in_one_statement_in_order_under_their_versions_link_locks():
    """A repair takes the link lock of every version it names, in version order, before one
    statement inserts the names in frame order, as a link write holds its version's lock while
    it names the link. Two writers of a name then meet on the version lock first, so they
    cannot deadlock (40P01)."""
    store = _StatementRecordingStore()
    writer = LiveVersionRecordWriter(store=store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC))

    writer.record_rendering_names(
        [
            _name("cv_c", content_version="cv_2"),
            _name("cv_a", content_version="cv_1"),
            _name("cv_b", content_version="cv_2"),
        ]
    )

    statements = [
        (sql, params)
        for sql, params in store.executed
        if "pg_advisory_xact_lock" in sql or "rendering_name" in sql
    ]
    *locks, (_sql, params) = statements
    assert [json.loads(str(lock_params[1])) for _sql, lock_params in locks] == [
        ["spec_x", "cv_1"],
        ["spec_x", "cv_2"],
    ]
    width = len(params) // 3
    assert [params[index * width + 1] for index in range(3)] == ["cv_a", "cv_b", "cv_c"]
    assert set(_names(store)) == {"cv_a", "cv_b", "cv_c"}


def _fail_the_next_name_insert(store) -> None:
    """Make the next `datasets.rendering_name` insert on `store` fail, once."""
    real = store.transaction
    armed = [True]

    @contextmanager
    def transaction(*, deadline: float | None = None):
        with real() as tx:
            execute = tx.execute

            def failing(sql: str, params: tuple[object, ...] = ()) -> None:
                if armed[0] and sql.startswith("INSERT INTO datasets.rendering_name"):
                    armed[0] = False
                    raise RuntimeError("rendering name insert failed")
                execute(sql, params)

            tx.execute = failing
            yield tx

    store.transaction = transaction


def _linked_digests(rig, spec_id: str) -> set[str]:
    with rig.version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest FROM datasets.version_artifact WHERE subject_id = %s",
            (spec_id,),
        )
    return {row["artifact_digest"] for row in rows}


@pytest.mark.parametrize("door", ["definition_get", "refresh"])
def test_a_link_whose_name_cannot_be_written_does_not_commit(door: str):
    """The name is written in the transaction that links the file, so a failed name insert
    leaves no link: the door refuses retryable, and the retry links the file and names it."""
    from tests.apis.datasets.doors.minting.test_refresh_door import _collapse_rig

    collapsed = _collapse_rig()
    rig, spec_id = collapsed.rig, collapsed.spec_id
    if door == "refresh":
        collapsed.move_data()

    def call():
        if door == "definition_get":
            return rig.client.get(f"/api/datasets/{spec_id}?bundle=false")
        return rig.refresh(spec_id=spec_id, content_version=collapsed.collapsed_content_version)

    linked = _linked_digests(rig, spec_id)
    named = _named_in(rig)
    _fail_the_next_name_insert(rig.version_store)

    refused = call()

    assert refused.status_code == 503, refused.text
    assert refused.json()["retryable"] is True
    assert (_linked_digests(rig, spec_id), _named_in(rig)) == (linked, named)

    answered = call()

    assert answered.status_code == 200, answered.text
    if door == "definition_get":
        version = answered.json()["content_version"]
    else:
        version = answered.json()["frame"]["content_version"]
    assert set() < _names_linked_under(rig, spec_id, version) <= _named_in(rig)
