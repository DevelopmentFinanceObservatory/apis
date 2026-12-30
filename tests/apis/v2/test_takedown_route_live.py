"""Route 8 after a takedown (`builds.takedown`, `dfo_apis.v2.builds`), in process over a
migrated Postgres clone: a dataset whose latest version was withdrawn is blocked, and answers
the `410` with no build; one the takedown left open builds once, and a build of the same bytes
answers the `410`, uploads nothing and ends the stale mark; and a version
withdrawn after route 8 read it answers the `410` in place of its facts."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.execution import v2_jobs
from dfo_apis.datasets.serving.builds.expiry import delete_unused_definitions
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.datasets.versions.storage import withheld_inputs
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import withheld_rows
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.v2 import datasets as datasets_routes
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from tests.apis.datasets.serving.builds._support import _STAT_VAR, DirectoryObjects, build_deps
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import (
    _SIGNED_IN,
    _built,
    _enable_v2_identity,
    _promotable,
    _rebuild,
    _rig,
    _sql,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_RUNTIME = os.environ.get("DATASET_STORE_RUNTIME_DB_USER")
_REPLACEMENT = "cv_" + "1" * 32


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.mark.parametrize(
    ("replaced_by", "own_code"), [(None, "version_withdrawn"), (_REPLACEMENT, "version_replaced")]
)
@pytest.mark.parametrize("source_corrected", [False, True])
def test_a_withdrawn_latest_answers_its_410_and_builds_once_at_most(
    store, tmp_path: Path, replaced_by, own_code, source_corrected
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, inputs) SELECT %s, dataset_id, built_at, "
        "read_at - interval '1 hour', release, release_read_at - interval '1 hour', facts, "
        "'{}', '{}' FROM datasets.v2_version WHERE id = %s",
        _REPLACEMENT,
        cv,
    )
    buckets = {
        Tier.working: DirectoryObjects(tmp_path / "bucket"),
        Tier.pinned: DirectoryObjects(tmp_path / "pinned", tier="pinned"),
    }
    outcome = take_down(
        store,
        buckets,
        version_id=cv,
        reason="licence withdrawn",
        withdrawn_by="ops",
        replaced_by=replaced_by,
        source_corrected=source_corrected,
    )
    assert outcome.stale == [rig.dataset]
    assert buckets[Tier.working].live_names() == []

    rebuilt = rig.post()
    again = rig.post()

    expected_next = (
        None
        if replaced_by is None or not source_corrected
        else [
            {
                "method": "GET",
                "href": f"/v2/datasets/{rig.dataset}/versions/{replaced_by}",
            }
        ]
    )
    # The block answers for itself, whatever the withdrawn version's own code.
    code = own_code if source_corrected else "version_withdrawn"
    for response in (rebuilt, again):
        assert response.status_code == 410, response.text
        assert response.json()["code"] == code
        assert response.json().get("next") == expected_next
    # Under the block neither request leaves a job. With the source corrected the first one built
    # the same bytes, refused them before uploading, and ended the stale mark.
    assert buckets[Tier.working].live_names() == []
    builds = 2 if source_corrected else 1
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind = 'build'") == [(builds,)]
    assert _sql(
        "SELECT stale_at IS NULL, checked_at IS NOT NULL, latest_version "
        "FROM datasets.v2_dataset WHERE dataset_id = %s",
        rig.dataset,
    ) == [(source_corrected, True, cv)]


def _name_rows(store: LiveDatasetStore, variable: str, first_period: str | None = None) -> None:
    """Name the rows of `variable` from `first_period` for `_REPLACEMENT`, a version of another
    dataset."""
    rows = WithheldRows(_REPLACEMENT, variable, first_period=first_period)
    with store.transaction() as tx:
        withheld_rows.replace_rows(tx, _REPLACEMENT, [rows], set_by="ops")


def _block_elsewhere() -> None:
    _sql(
        "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
        "VALUES (%s, %s, 'version_withdrawn', 'ops')",
        "spec_" + "7" * 32,
        _REPLACEMENT,
    )


def _lift_elsewhere() -> None:
    _sql(
        "UPDATE datasets.dataset_block SET lifted_at = now(), lifted_by = 'ops', "
        "lift_reason = 'corrected'"
    )


@pytest.mark.parametrize(
    "latest",
    [
        "withdrawn",
        "withdrawn-with-the-row",
        "freed",
        "has-the-row",
        "sound",
        "marked",
        "unreadable",
    ],
)
def test_a_build_refused_for_a_named_row_over_a_latest_version_reads_its_source_once(
    store, tmp_path: Path, monkeypatch, latest
):
    """The source gives 2016, whose row is named. Only a latest version that newer data alone make
    stale, and that a read of its file shows to have no such row, answers, to the caller that waited
    for the build too. A withdrawn one with the row is refused for the row alone, so the first
    request after that is lifted builds: one that a lift freed is issued again."""
    again = latest in ("has-the-row", "freed", "withdrawn-with-the-row")
    held = (2015, 2016) if again else (2015,)
    stored = _rig(store, tmp_path, deps=build_deps(store, years=held))
    cv = _built(stored)["id"]
    if latest in ("withdrawn", "withdrawn-with-the-row", "freed"):
        _withdraw(cv)
    if latest == "freed":
        _sql(
            "INSERT INTO datasets.takedown_cause (closed, root, why, set_by, freed_at, freed_by, "
            "free_reason) "
            "VALUES (%s, %s, 'rows', 'ops', now(), 'ops', 'issued again')",
            cv,
            cv,
        )
    _sql(
        "UPDATE datasets.v2_dataset SET head_read_at = t.at, head_sources_read_at = t.at, "
        "head_activation_read_at = t.at FROM (SELECT timestamptz '2026-01-02 12:00Z' AS at) AS t"
    )
    if latest == "marked":
        _sql("UPDATE datasets.v2_dataset SET stale_at = now()")
    if latest == "unreadable":

        def fails(*_: object) -> None:
            raise ConnectionError("the bucket is down")

        monkeypatch.setattr(withheld_inputs, "_stored_rows", fails)
    _block_elsewhere()
    _name_rows(store, _STAT_VAR, "2016")
    rig = _rig(store, tmp_path, dataset=stored.dataset)
    reads: list[str] = []
    build = v2_jobs.build_and_publish
    monkeypatch.setattr(
        v2_jobs,
        "build_and_publish",
        lambda **given: reads.append(given["job"].id) or build(**given),
    )

    answers = [rig.post() for _ in range(3)]

    assert len(reads) == 1
    if latest == "sound":
        assert [(each.is_success, each.json()["id"]) for each in answers] == [(True, cv)] * 3
        assert [
            "not_refreshed" in {warning["code"] for warning in each.json()["warnings"]}
            for each in answers
        ] == [True] * 3
        _sql("UPDATE datasets.v2_dataset SET head_kept_at = now() - interval '16 minutes'")
    else:
        assert [(each.status_code, each.json()["code"]) for each in answers] == [
            (410, "version_withdrawn")
        ] * 3
        assert all(_REPLACEMENT in each.json()["detail"] for each in answers)

    _lift_elsewhere()
    lifted = rig.post()
    assert len(reads) == 2
    if latest == "withdrawn-with-the-row":
        assert (lifted.status_code, cv in lifted.json()["detail"]) == (410, True)
    else:
        assert (lifted.status_code, lifted.json()["id"] == cv) == (201, again)


@pytest.mark.parametrize(
    ("refused_for", "ends", "status"),
    [
        ("rows", "lift", 201),
        ("rows", "other-rows", 201),
        ("withdrawal", "freed", 201),
        # The source can have changed, and here it has not.
        ("rows", "release", 410),
        ("withdrawal", "release", 410),
        ("rows", "window", 410),
    ],
)
def test_a_dataset_with_no_version_reads_its_source_once_while_its_refusal_stands(
    store, tmp_path: Path, monkeypatch, refused_for, ends, status
):
    rig = _rig(store, tmp_path)
    if refused_for == "withdrawal":
        cv = _built(rig)["id"]
        _sql("TRUNCATE datasets.v2_dataset, datasets.v2_version CASCADE")
        _withdraw(cv)
    else:
        _block_elsewhere()
        _name_rows(store, _STAT_VAR)
    reads: list[str] = []
    build = v2_jobs.build_and_publish
    monkeypatch.setattr(
        v2_jobs,
        "build_and_publish",
        lambda **given: reads.append(given["job"].id) or build(**given),
    )

    refused = [rig.post() for _ in range(3)]

    assert [(each.status_code, each.json()["code"]) for each in refused] == [
        (410, "version_withdrawn")
    ] * 3
    assert len(reads) == 1

    if ends == "lift":
        _lift_elsewhere()
    elif ends == "other-rows":
        _name_rows(store, "another_variable")
    elif ends == "freed":
        _sql("DELETE FROM datasets.withdrawal")
    elif ends == "release":
        _sql(
            "UPDATE datasets.operation SET resume_state = jsonb_set(resume_state, "
            "'{refused,activation}', to_jsonb((resume_state #>> '{refused,activation}')::bigint - 1)) "
            "WHERE state = 'failed'"
        )
    else:
        _sql("UPDATE datasets.operation SET updated_at = updated_at - interval '16 minutes'")
    assert (rig.post().status_code, len(reads)) == (status, 2)


def test_every_refusal_of_a_blocked_build_is_version_withdrawn(store, tmp_path: Path):
    """A replaced version's dataset answers `version_replaced` where a client names the version,
    and `version_withdrawn` wherever the block refuses a build: at once on route 8 for the
    latest and for a rebuild of another version, with the head stale or fresh, and on the read
    of a job queued before the takedown."""
    rig = _rig(store, tmp_path, sync_budget_rows=1)
    first = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"}).json()
    assert rig.run_worker(first["id"]).status == "succeeded"
    ((cv,),) = _sql("SELECT latest_version FROM datasets.v2_dataset")
    _sql(
        "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
        "release_read_at, facts, files, inputs, expires_at) SELECT %s, dataset_id, built_at, "
        "read_at - interval '1 hour', release, release_read_at - interval '1 hour', facts, "
        "'{}', '{}', expires_at FROM datasets.v2_version WHERE id = %s",
        _REPLACEMENT,
        cv,
    )
    _sql("UPDATE datasets.v2_dataset SET stale_at = now()")
    queued = rig.post(headers={**_SIGNED_IN, "Prefer": "wait=0"})
    assert queued.status_code == 202, queued.text
    take_down(
        store,
        {Tier.working: rig.files.objects, Tier.pinned: rig.files.pinned},
        version_id=cv,
        reason="licence withdrawn",
        withdrawn_by="ops",
        replaced_by=_REPLACEMENT,
    )

    assert rig.run_worker(queued.json()["id"]).status == "failed"
    job = rig.client.get(queued.headers["location"], headers={"Prefer": "wait=0"}).json()
    problems = [job["problem"]]
    for mark in ("now()", "NULL"):
        _sql(f"UPDATE datasets.v2_dataset SET stale_at = {mark}")
        for body in ("{}", _rebuild(_REPLACEMENT)):
            response = rig.post(headers=_SIGNED_IN, body=body)
            assert response.status_code == 410, response.text
            problems.append(response.json())

    assert [problem["code"] for problem in problems] == ["version_withdrawn"] * 5
    assert not any("next" in problem or "cause" in problem for problem in problems)
    named = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}")
    assert (named.status_code, named.json()["code"]) == (410, "version_replaced")


def _withdraw(version_id: str) -> None:
    _sql(
        "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
        "VALUES (%s, 'ops', 'licence withdrawn')",
        version_id,
    )


def test_a_takedown_prevents_serving_an_unbuilt_equivalent_version(store, tmp_path: Path):
    from dfo_apis.v2.problems import ProblemError
    from dfo_apis.v2.versions import version_states

    rig = _rig(store, tmp_path)
    _built(rig)
    _withdraw(_REPLACEMENT)
    named = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{_REPLACEMENT}")
    assert (named.status_code, named.json()["code"]) == (410, "version_withdrawn")
    with store.transaction() as tx:
        states = version_states(tx, [_REPLACEMENT])
        assert _REPLACEMENT not in states.versions
        with pytest.raises(ProblemError) as refused:
            states.available(dataset_id=rig.dataset, version_id=_REPLACEMENT)
        assert refused.value.code == "version_withdrawn"


@pytest.mark.parametrize("query", ["", "?format=csv"])
def test_a_waiter_whose_version_is_withdrawn_before_it_answers_gets_the_410(
    store, tmp_path: Path, monkeypatch, query
):
    rig = _rig(store, tmp_path)
    read = datasets_routes._stored_version

    def withdrawn_after_the_read(runtime, version_id):
        # The job succeeded and the waiter read its row; the takedown commits before the
        # response reads the facts.
        built = read(runtime, version_id)
        _withdraw(version_id)
        return built

    monkeypatch.setattr(datasets_routes, "_stored_version", withdrawn_after_the_read)

    response = rig.post(query)

    assert response.status_code == 410, response.text
    assert response.json()["code"] == "version_withdrawn"


def test_a_served_version_withdrawn_before_it_answers_gets_the_410(
    store, tmp_path: Path, monkeypatch
):
    rig = _rig(store, tmp_path)
    cv = _built(rig)["id"]
    request = datasets_routes.request_version

    async def withdrawn_after_the_read(runtime, **kwargs):
        served = await request(runtime, **kwargs)
        _withdraw(cv)
        return served

    monkeypatch.setattr(datasets_routes, "request_version", withdrawn_after_the_read)

    response = rig.post()

    assert response.status_code == 410, response.text
    assert response.json()["code"] == "version_withdrawn"


@pytest.mark.parametrize("withdrawn", [True, False], ids=["withdrawn", "expired"])
def test_a_rebuild_distinguishes_withdrawal_from_expiry(
    store, tmp_path, monkeypatch, request, withdrawn
):
    rig = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    rig.dataset, definition = _promotable()
    app = build_v2_app([RouteGroup.DATASETS], datasets=rig.runtime)
    with TestClient(app, follow_redirects=False) as client:
        saved = client.post("/v2/datasets", json={"definition": definition})
        assert saved.status_code == 201, saved.text
        cv = _built(rig)["id"]
        if not withdrawn:
            _sql(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
                cv,
            )
            rebuilt = rig.post(body=_rebuild(cv))
            assert rebuilt.status_code == 201, rebuilt.text
            assert rebuilt.json()["id"] == cv
            return

        working = DirectoryObjects(tmp_path / "bucket")
        take_down(
            store,
            {
                Tier.working: working,
                Tier.pinned: DirectoryObjects(tmp_path / "pinned", tier="pinned"),
            },
            version_id=cv,
            reason="licence withdrawn",
            withdrawn_by="ops",
        )
        # Simulate the end of the definition, operation and memo retention periods.
        _sql("DELETE FROM datasets.operation WHERE dataset = %s", rig.dataset)
        _sql("DELETE FROM datasets.memo WHERE key_hash = %s", rig.dataset)
        _sql(
            "UPDATE datasets.v2_dataset SET last_used_at = now() - interval '14 months' WHERE dataset_id = %s",
            rig.dataset,
        )
        delete_unused_definitions(store)
        # The row of a withdrawn version stays, and its dataset with it.
        assert _sql("SELECT id FROM datasets.v2_version WHERE id = %s", cv) == [(cv,)]
        restored = client.post(
            "/v2/datasets", json={"id": rig.dataset, "definition": saved.json()["definition"]}
        )
        assert restored.is_success, restored.text

    for body in (_rebuild(cv), "{}"):
        refused = rig.post(body=body)
        assert refused.status_code == 410, refused.text
        assert refused.json()["code"] == "version_withdrawn"
        assert working.live_names() == []
    # The block stands, so no request left a job.
    assert _sql("SELECT count(*) FROM datasets.operation WHERE dataset = %s", rig.dataset) == [(0,)]
