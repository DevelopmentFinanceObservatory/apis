"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from dfo_apis.datasets.models.manifest import ArtifactEntryModel
from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage.rendering_names import rendering_name
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from tests.apis.datasets._bounds_doubles import _mint_body
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.test_remint_returns_persisted_version import _arcs, _client
from tests.apis.datasets.test_rendering_names import (
    _names,
)

_PLAIN = {"format": "parquet", "bundle": False, "layout": "frame"}


_SUMMED = {**_PLAIN, "groupby": {"by": ["time_period"], "op": "sum"}}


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
    from tests.apis.datasets import _groupby_doubles as collapse_fixtures
    from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as collapse

    version_store = FakeVersionRecordDatasetStore()
    client = collapse._client(
        graph=collapse_fixtures._graph(),
        sdmx_transport=collapse_fixtures._sdmx_transport(),
        version_store=version_store,
        code_index=collapse_fixtures._code_index(),
        coverage=collapse_fixtures._coverage_service(),
    )
    spec_id, sidecar = collapse_fixtures._spec_id_and_sidecar()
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
    from tests.apis.datasets import _groupby_doubles as collapse_fixture_fixtures
    from tests.apis.datasets.doors.minting.test_refresh_door import (
        _GROUPBY,
        _PAST_MAX_AGE,
        _collapse_rig,
    )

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

    rig.body["text"] = collapse_fixture_fixtures._CSV_BODY.replace(",1000,", ",7000,")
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
    from tests.apis.datasets import _groupby_doubles as collapse_fixture_fixtures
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
    _spec_id, sidecar = collapse_fixture_fixtures._spec_id_and_sidecar()
    collapse_fixture._mint(rig.client, spec_id=spec_id, sidecar=sidecar, options=_SUMMED_MINT)
    head = rig.head_store.head_for(spec_id).content_version
    assert head != shared.base_content_version
    _forget_names(rig)

    resp = rig.refresh(spec_id=spec_id, content_version=shared.base_content_version)

    assert resp.status_code == 200, resp.text
    assert resp.json()["frame"]["content_version"] == head
    assert head in _names_linked_under(rig, spec_id, head)
    assert head in _named_in(rig)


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
