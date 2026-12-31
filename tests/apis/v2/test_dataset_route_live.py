"""Route 6, the `308` of a moved dataset id on routes 6, 8 and 9, and versions read in place on
routes 10 and 11 (`dfo_apis.v2.datasets`, `dfo_apis.v2.known`), in process over a migrated
Postgres clone."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.serving.builds.build import release_read_time
from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.specs import runtime as identity_runtime
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.materialise.run import dependencies
from dfo_data_tools.release.format import SOURCE_REVISIONS_PART
from dfo_data_tools.release.serving.service import Release
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import schema_errors
from tests.apis.v2.test_versions_live import (
    _V2_DEFINITION,
    _built,
    _enable_v2_identity,
    _rig,
    _sql,
    _store_definition,
)
from tests.data_tools.release.support import release_with

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_JSON = {"Content-Type": "application/json"}
_MOVED_TO = "spec_" + "e" * 32
_SHORT = "public, max-age=0, must-revalidate, s-maxage=60"


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _map(
    store: LiveDatasetStore,
    old_id: str,
    new_id: str = _MOVED_TO,
    *,
    kind: v2.MappingKind = "spec_v1",
) -> None:
    with store.transaction() as tx:
        assert v2.insert_id_mapping(
            tx, v2.IdMapping(old_id=old_id, new_id=new_id, kind=kind, support="single")
        )


def _v2_dataset(
    store: LiveDatasetStore, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> tuple[str, bytes]:
    """Turn identity version 2 on and store the definition row of `_V2_DEFINITION`, as an answer
    naming it does. Return its id and canonical definition."""
    _enable_v2_identity(monkeypatch, request)
    dataset_id, canonical = prepare_definition(
        _V2_DEFINITION, rules=identity_runtime.enabled_rules()
    )
    _store_definition(store, dataset_id, _V2_DEFINITION)
    return dataset_id, canonical


# The 308


@pytest.mark.parametrize(
    ("method", "suffix"),
    [
        ("GET", ""),
        ("POST", "/versions?format=csv"),
        ("GET", "/versions?page_size=1"),
    ],
    ids=["route-6", "route-8", "route-9"],
)
def test_a_mapped_old_id_answers_308_to_the_same_path_on_its_new_id(
    store, tmp_path: Path, method, suffix
):
    rig = _rig(store, tmp_path)
    # The old id stays registered and has a version, as a version 1 dataset built through
    # route 8 before the map was loaded does.
    _built(rig)
    _map(store, rig.dataset)

    response = rig.client.request(
        method, f"/v2/datasets/{rig.dataset}{suffix}", content="{}", headers=_JSON
    )

    assert response.status_code == 308, response.text
    assert response.headers["location"] == f"/v2/datasets/{_MOVED_TO}{suffix}"
    assert response.headers["cache-control"] == _SHORT
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(1,)]


@pytest.mark.parametrize(
    ("suffix", "status"),
    [("", 200), ("/data?format=json&page_size=2", 200), ("/data?format=csv", 302)],
    ids=["route-10", "route-11-json", "route-11-file"],
)
def test_a_version_stored_under_a_moved_dataset_is_served_in_place(
    store, tmp_path: Path, suffix, status
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    url = f"/v2/datasets/{rig.dataset}/versions/{cv}{suffix}"
    before = rig.client.get(url)
    _map(store, rig.dataset)

    response = rig.client.get(url)

    assert response.status_code == status, response.text
    assert response.content == before.content
    assert response.headers.get("location") == before.headers.get("location")
    if status == 302:
        assert urlsplit(response.headers["location"]).path.startswith(f"/working/{cv}/")


def test_a_cited_version_url_answers_after_its_dataset_moves_to_a_version_2_id(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    url = f"/v2/datasets/{rig.dataset}/versions/{cv}"
    assert rig.client.get(url).status_code == 200
    dataset_id, _ = _v2_dataset(store, monkeypatch, request)
    assert rig.client.get(f"/v2/datasets/{dataset_id}").status_code == 200
    _map(store, rig.dataset, dataset_id)

    response = rig.client.get(url)

    assert response.status_code == 200, response.text
    assert rig.client.get(f"/v2/datasets/{rig.dataset}").headers["location"] == (
        f"/v2/datasets/{dataset_id}"
    )


_DRAWING = "/internal/presentation/datasets"
_REFRESH = {"x-dfo-principal": "refresh-secret"}


def _refresh_client(rig) -> TestClient:
    """A client of `rig`'s routes whose runtime admits `_REFRESH` with the `refresh` grant,
    as the first-party operations ask."""
    runtime = replace(
        rig.runtime,
        principals=Principals(
            header="x-dfo-principal", secrets=(("refresh-secret", Grant.refresh),)
        ),
    )
    app = build_v2_app([RouteGroup.DATASETS, RouteGroup.JOBS], datasets=runtime)
    return TestClient(app, follow_redirects=False, headers=_REFRESH)


@pytest.mark.parametrize(
    ("prefix", "suffix", "cache"),
    [
        ("/v2/datasets", "", _SHORT),
        ("/v2/datasets", "/data?format=json&page_size=2", _SHORT),
        (_DRAWING, "/drawing", "no-store"),
    ],
    ids=["route-10", "route-11-json", "drawing"],
)
def test_a_pinned_version_the_map_has_answers_308_to_its_kept_version_under_its_dataset(
    store, tmp_path: Path, prefix, suffix, cache
):
    rig = _rig(store, tmp_path)
    client = _refresh_client(rig)
    kept = _built(rig)["id"]
    old = "cv_" + "a" * 32
    with store.transaction() as tx:
        assert pinned_map.insert_pinned_mapping(
            tx, pinned_map.PinnedMapping(_MOVED_TO, old, rig.dataset, kept, "rows_equal")
        )
    location = f"{prefix}/{rig.dataset}/versions/{kept}{suffix}"

    # The v1 pair's dataset, and the dataset it moved to, both follow the pair.
    for path_dataset in (_MOVED_TO, rig.dataset):
        response = client.get(f"{prefix}/{path_dataset}/versions/{old}{suffix}")

        assert response.status_code == 308, response.text
        assert response.headers["location"] == location
        assert response.headers["cache-control"] == cache
    assert client.get(location).status_code == 200
    # Another dataset with the same old `cv_` is not redirected to this pair's version.
    assert client.get(f"{prefix}/{'spec_' + 'f' * 32}/versions/{old}{suffix}").status_code == 404


def test_a_pinned_version_whose_keep_is_unfinished_answers_its_own_route_refusal(
    store, tmp_path: Path
):
    """The map row precedes the keep (`pin_migration.map_pair`), so a keep that failed or is
    still running leaves a row naming a version its own route does not serve: a stored row
    that expired unkept, or no row yet. The old path answers that route's refusal, not a `308`
    to it, and the `308` comes back once the keep finishes."""
    rig = _rig(store, tmp_path)
    kept = _built(rig)["id"]
    old, unwritten = "cv_" + "a" * 32, "cv_" + "b" * 32
    with store.transaction() as tx:
        for old_version, new_version in ((old, kept), (unwritten, "cv_" + "c" * 32)):
            assert pinned_map.insert_pinned_mapping(
                tx,
                pinned_map.PinnedMapping(
                    _MOVED_TO, old_version, rig.dataset, new_version, "rows_equal"
                ),
            )
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' WHERE id = %s",
            (kept,),
        )

    expired = rig.client.get(f"/v2/datasets/{_MOVED_TO}/versions/{old}")
    target = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{kept}")
    missing = rig.client.get(f"/v2/datasets/{_MOVED_TO}/versions/{unwritten}")

    assert (expired.status_code, expired.json()["code"]) == (410, "version_expired")
    assert expired.json()["next"] == target.json()["next"]
    assert (missing.status_code, missing.json()["code"]) == (404, "version_unknown")
    with store.transaction() as tx:
        v2.insert_hold(tx, version_id=kept, holder_kind="pin", holder_id="migrated")
        v2.mark_kept(tx, kept)
    assert rig.client.get(f"/v2/datasets/{_MOVED_TO}/versions/{old}").status_code == 308


@pytest.mark.parametrize("kind", ["spec_v1", "ops"])
def test_a_version_of_a_moved_dataset_with_no_row_answers_404_naming_the_new_dataset(
    store, tmp_path: Path, kind
):
    rig = _rig(store, tmp_path)
    old = rig.dataset if kind == "spec_v1" else "ops_" + "1" * 32
    _map(store, old, kind=kind)

    response = rig.client.get(f"/v2/datasets/{old}/versions/cv_{'0' * 32}")

    assert response.status_code == 404
    problem = response.json()
    assert not schema_errors("Problem", problem), schema_errors("Problem", problem)
    assert problem["code"] == "version_unknown"
    assert problem["next"] == [{"method": "GET", "href": f"/v2/datasets/{_MOVED_TO}"}]


_OPS = "ops_" + "1" * 32
_OCV = "ocv_" + "2" * 32


@pytest.mark.parametrize(
    ("path", "location"),
    [
        ("", "/v2/datasets/{new}"),
        ("/versions?page_size=1", "/v2/datasets/{new}/versions?page_size=1"),
        (f"/versions/{_OCV}", "/v2/datasets/{new}"),
        (f"/versions/{_OCV}/data?format=csv", "/v2/datasets/{new}"),
    ],
    ids=["route-6", "route-9", "route-10-ocv", "route-11-ocv"],
)
def test_a_mapped_ops_id_answers_308_and_an_ocv_under_it_to_the_dataset_alone(
    store, tmp_path: Path, path, location
):
    rig = _rig(store, tmp_path)
    _map(store, _OPS, rig.dataset, kind="ops")

    response = rig.client.get(f"/v2/datasets/{_OPS}{path}")

    assert response.status_code == 308, response.text
    assert response.headers["location"] == location.format(new=rig.dataset)
    assert rig.client.get(response.headers["location"]).status_code == 200


def test_an_ocv_under_a_mapped_ops_id_has_no_drawing_and_names_the_new_dataset(
    store, tmp_path: Path
):
    rig = _rig(store, tmp_path)
    _map(store, _OPS, rig.dataset, kind="ops")

    response = _refresh_client(rig).get(f"{_DRAWING}/{_OPS}/versions/{_OCV}/drawing")

    assert response.status_code == 404, response.text
    problem = response.json()
    assert problem["code"] == "version_unknown"
    assert problem["next"] == [{"method": "GET", "href": f"/v2/datasets/{rig.dataset}"}]


@pytest.mark.parametrize(
    ("path", "code"),
    [
        pytest.param("", "not_found", id="route-6"),
        pytest.param(f"/versions/{_OCV}", "not_found", id="ocv"),
        pytest.param(f"/versions/cv_{'0' * 32}", "version_unknown", id="cv"),
    ],
)
def test_an_ops_id_the_map_does_not_have_answers_404(store, tmp_path: Path, path, code):
    rig = _rig(store, tmp_path)

    response = rig.client.get(f"/v2/datasets/{_OPS}{path}")

    assert response.status_code == 404
    assert response.json()["code"] == code


@pytest.mark.parametrize("path", ["", "/versions"], ids=["route-6", "route-9"])
def test_an_unregistered_mapped_old_id_answers_308(store, tmp_path: Path, path):
    rig = _rig(store, tmp_path)
    old = "spec_" + "f" * 32
    _map(store, old)

    response = rig.client.get(f"/v2/datasets/{old}{path}")

    assert response.status_code == 308
    assert response.headers["location"] == f"/v2/datasets/{_MOVED_TO}{path}"


def _hold(store: LiveDatasetStore, old_id: str) -> None:
    """Record that the importer set `old_id` aside."""
    with store.transaction() as tx:
        assert v2.put_held_id(tx, old_id, v2.HeldId("no_family", "0" * 64))


@pytest.mark.parametrize(
    ("old", "path"),
    [
        pytest.param("spec_" + "f" * 32, "", id="spec-route-6"),
        pytest.param("spec_" + "f" * 32, "/versions", id="spec-route-9"),
        pytest.param(_OPS, "", id="ops-route-6"),
        pytest.param(_OPS, "/versions", id="ops-route-9"),
        pytest.param(_OPS, f"/versions/{_OCV}", id="ops-ocv"),
    ],
)
def test_an_old_id_that_was_not_carried_over_answers_410(store, tmp_path: Path, path, old):
    rig = _rig(store, tmp_path)
    _hold(store, old)

    response = rig.client.get(f"/v2/datasets/{old}{path}")

    assert response.status_code == 410, response.text
    problem = response.json()
    assert (problem["code"], problem["action"]) == ("dataset_not_carried_over", "stop")


def test_a_registered_old_id_that_was_not_carried_over_answers_410(store, tmp_path: Path):
    """Its registry row stays, and a version it does not have answers `410` as well."""
    rig = _rig(store, tmp_path)
    _hold(store, rig.dataset)

    dataset = rig.client.get(f"/v2/datasets/{rig.dataset}")
    version = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/cv_{'0' * 32}")

    assert [(r.status_code, r.json()["code"]) for r in (dataset, version)] == [
        (410, "dataset_not_carried_over")
    ] * 2


def test_a_version_stored_under_an_old_id_that_was_not_carried_over_is_served(
    store, tmp_path: Path
):
    """The version and its rows answer as before, with the version's own address in place of the
    dataset's, and a new version is refused."""
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    dataset = f"/v2/datasets/{rig.dataset}"
    stored = [f"{dataset}/versions/{cv}", f"{dataset}/versions/{cv}/data?format=json"]
    before = [rig.client.get(url).content for url in stored]
    _hold(store, rig.dataset)

    after = [rig.client.get(url) for url in stored]
    build = rig.client.post(f"{dataset}/versions", content="{}", headers=_JSON)
    drawing = _refresh_client(rig).get(f"{_DRAWING}/{rig.dataset}/versions/cv_{'0' * 32}/drawing")

    assert [response.status_code for response in after] == [200, 200]
    body = json.loads(before[0])
    assert body["dataset"]["href"] == dataset
    assert after[0].json() == body | {"dataset": {"id": rig.dataset, "href": stored[0]}}
    assert after[1].content == before[1]
    assert [(r.status_code, r.json()["code"]) for r in (build, drawing)] == [
        (410, "dataset_not_carried_over")
    ] * 2


# Route 6


def test_route_6_serves_a_version_1_dataset_with_its_latest_version(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    empty = rig.client.get(f"/v2/datasets/{rig.dataset}")
    assert empty.status_code == 200, empty.text
    links = {"versions": f"/v2/datasets/{rig.dataset}/versions"}
    assert empty.json() == {
        "id": rig.dataset,
        "kind": "base",
        "as_input": _ONE_RECIPIENT,
        "latest_version": None,
        "links": links,
    }
    cv = _built(rig)["id"]
    # The fixture's build composes no title, so the version's facts get one here.
    _sql(
        "UPDATE datasets.v2_version SET facts = facts || %s::jsonb WHERE id = %s",
        json.dumps({"sentence": "Malaria grants to Kenya"}),
        cv,
    )

    response = rig.client.get(f"/v2/datasets/{rig.dataset}")

    assert response.status_code == 200
    body = response.json()
    assert not schema_errors("Dataset", body), schema_errors("Dataset", body)
    [listed] = rig.client.get(f"/v2/datasets/{rig.dataset}/versions").json()["items"]
    assert body["latest_version"] == {**listed, "stale": False}
    assert listed["id"] == cv
    assert body["sentence"] == "Malaria grants to Kenya"
    # An edit's base is not a member: two edits from different bases reach one dataset.
    assert "based_on" not in body
    assert (body["as_input"], body["variables"]) == (_ONE_RECIPIENT, 1)
    assert body["links"] == links
    assert "definition" not in body
    assert response.headers["cache-control"] == _SHORT
    assert response.headers["cache-tag"] == cv
    etag = response.headers["etag"]
    again = rig.client.get(f"/v2/datasets/{rig.dataset}", headers={"If-None-Match": etag})
    assert again.status_code == 304


# A flow to one recipient that says nothing of who gives it. It names its variable alone, so it does
# not say what its values are.
_ONE_RECIPIENT = {
    "columns": [
        {"name": "provider", "state": "unstated"},
        {"name": "recipient", "state": "single"},
    ],
    "kind": "points",
    "spans": False,
    "one_period": False,
    "depth": 0,
}
_STALE_MARK = "UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s"
# The head's observation and the sources it recorded age together.
_READ_DAYS_AGO = (
    "UPDATE datasets.v2_dataset SET head_read_at = now() - make_interval(days => %s), "
    "head_sources_read_at = now() - make_interval(days => %s), "
    "head_activation_read_at = now() - make_interval(days => %s) "
    "WHERE dataset_id = %s"
)


_SOURCE = "OECD_DAC2A"
# The `source_revisions` part of each release a test builds or serves under, by name. `None`
# is the release the tests bind, which has none, so it gives every source its `imported_data`.
_REVISIONS: dict[str, dict[str, str] | None] = {
    "bound": None,
    "recorded": {_SOURCE: "sha256:dac2a-1", "provenance/Other": "sha256:other-1"},
    "another-moved": {_SOURCE: "sha256:dac2a-1", "provenance/Other": "sha256:other-2"},
    "own-moved": {_SOURCE: "sha256:dac2a-2", "provenance/Other": "sha256:other-1"},
}


def _release(name: str, **manifest_changes: object) -> Release:
    """The bound release with `_REVISIONS[name]` as its `source_revisions` part."""
    revisions = _REVISIONS[name]
    if revisions is None:
        return release_with(**manifest_changes) if manifest_changes else current_release()
    document = json.dumps({"revisions": revisions}).encode()
    return release_with(blobs={SOURCE_REVISIONS_PART: document}, **manifest_changes)


@pytest.mark.parametrize(
    ("dfo", "days_ago", "marked", "built", "serving", "stale"),
    [
        pytest.param(False, 0, True, "bound", "bound", True, id="stale-mark"),
        pytest.param(True, 8, False, "bound", "bound", True, id="past-dfo-window"),
        pytest.param(False, 2, False, "bound", "bound", True, id="past-base-window"),
        pytest.param(True, 0, False, "bound", "later", False, id="later-release-same-import"),
        pytest.param(True, 0, False, "bound", "recorded", True, id="release-gains-revisions"),
        pytest.param(True, 0, False, "recorded", "another-moved", False, id="another-provenance"),
        pytest.param(True, 0, False, "recorded", "own-moved", True, id="this-provenance"),
        pytest.param(True, 2, False, "bound", "bound", False, id="fresh-dfo"),
        pytest.param(False, 0, False, "bound", "bound", False, id="fresh-base"),
    ],
)
def test_route_6_reports_stale_exactly_when_route_8_builds(
    store,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dfo,
    days_ago,
    marked,
    built,
    serving,
    stale,
):
    if dfo:
        # The build knows its one source by the bound release's import, as for a DFO source.
        monkeypatch.setattr(
            dependencies,
            "run_imported_data",
            lambda *, stat_vars, provenances: current_release().imported_data,
        )
    rig = _rig(store, tmp_path)
    first = _release(built)
    with bound_release(first):
        cv = _built(rig)["id"]
    known_by = "release" if dfo else "refresh_date"
    assert _sql(
        "SELECT source, known_by FROM datasets.version_source WHERE version_id = %s", cv
    ) == [(_SOURCE, known_by)]
    _sql(_READ_DAYS_AGO, days_ago, days_ago, days_ago, rig.dataset)
    if marked:
        _sql(_STALE_MARK, rig.dataset)
    # Every served release but the bound one read the graph a day after the build's, and a
    # later pointer named it.
    later = (release_read_time(first) + timedelta(days=1)).isoformat()
    assert first.activation is not None
    activation = first.activation + 1
    if serving == "later":
        served = _release(built, read_timestamp=later, activation=activation)
    elif serving == "bound":
        served = _release(serving)
    else:
        served = _release(serving, read_timestamp=later, activation=activation)

    with bound_release(served):
        dataset = rig.client.get(f"/v2/datasets/{rig.dataset}")
        version = rig.post()

    assert dataset.status_code == 200, dataset.text
    assert version.is_success, version.text
    reported = dataset.json()["latest_version"]["stale"]
    assert (reported, version.status_code != 200) == (stale, stale)


def test_routes_6_and_9_serve_a_definition_row_and_write_nothing(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
):
    rig = _rig(store, tmp_path)
    dataset_id, canonical = _v2_dataset(store, monkeypatch, request)

    response = rig.client.get(f"/v2/datasets/{dataset_id}")
    listed = rig.client.get(f"/v2/datasets/{dataset_id}/versions")

    assert response.status_code == 200, response.text
    body = response.json()
    assert not schema_errors("Dataset", body), schema_errors("Dataset", body)
    assert body == {
        "id": dataset_id,
        "kind": "base",
        "definition": json.loads(canonical),
        "as_input": _ONE_RECIPIENT,
        "latest_version": None,
        "links": {"versions": f"/v2/datasets/{dataset_id}/versions"},
    }
    assert "cache-tag" not in response.headers
    assert listed.status_code == 200, listed.text
    assert listed.json() == {"items": []}
    assert _sql("SELECT 1 FROM datasets.spec_registry WHERE spec_id = %s", dataset_id) == []
    assert _sql("SELECT 1 FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id) == []


@pytest.mark.parametrize("path", ["", "/versions"], ids=["route-6", "route-9"])
def test_an_expired_definition_row_answers_dataset_unknown(
    store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, path
):
    rig = _rig(store, tmp_path)
    dataset_id, _ = _v2_dataset(store, monkeypatch, request)
    _sql("UPDATE datasets.memo SET expires_at = now() - interval '1 second'")

    response = rig.client.get(f"/v2/datasets/{dataset_id}{path}")

    assert response.status_code == 404
    assert response.json()["code"] == "dataset_unknown"


def test_route_6_answers_an_unknown_dataset_as_dataset_unknown(store, tmp_path: Path):
    rig = _rig(store, tmp_path)

    response = rig.client.get(f"/v2/datasets/spec_{'0' * 32}")

    assert response.status_code == 404
    problem = response.json()
    assert problem["code"] == "dataset_unknown"
    assert problem["next"] == [
        {"method": "POST", "href": "/v2/datasets", "body_schema": "DatasetCreateRequest"}
    ]
    assert response.headers["cache-control"] == "no-store"


def test_route_6_answers_a_quarantined_dataset_as_identity_quarantined(store, tmp_path: Path):
    rig = _rig(store, tmp_path)
    _sql(
        "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, held_bytes, "
        "incoming_bytes) VALUES ('spec', %s, %s, %s)",
        rig.dataset,
        b"held",
        b"incoming",
    )

    response = rig.client.get(f"/v2/datasets/{rig.dataset}")

    assert response.status_code == 409
    assert response.json()["code"] == "identity_quarantined"
