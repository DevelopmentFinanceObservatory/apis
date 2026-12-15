"""Route 8 builds of derived datasets, on a live database: the inputs built first inside the
job, the request the steps make, the derived version id and its publication."""

from __future__ import annotations

import dataclasses
import json
import os
import time
from collections.abc import Iterator
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from dfo_apis.datasets.doors.worker.v2_jobs import run_build_job
from dfo_apis.datasets.serving.builds.build import release_read_time
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.datasets.serving.builds.version_id import derived_version_id
from dfo_apis.datasets.serving.operations.dispatch import dispatch_job_if_due
from dfo_apis.datasets.serving.operations.jobs import JOB_MAX_ATTEMPTS
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.run import dependencies
from dfo_data_tools.release.format import SOURCE_REVISIONS_PART
from tests.apis.datasets.serving.builds._support import build_deps
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    connect_live_as,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import schema_errors
from tests.apis.v2.test_versions_live import (
    _JSON,
    _enable_v2_identity,
    _imported,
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


@pytest.fixture
def store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live_as(_RUNTIME) if _RUNTIME else connect_live, size=6)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def rig(store, tmp_path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """The versions rig, with identity version 2 on after its version 1 definition."""
    made = _rig(store, tmp_path)
    _enable_v2_identity(monkeypatch, request)
    # Route 5 is declared when identity version 2 is on as the app is built.
    app = build_v2_app([RouteGroup.DATASETS, RouteGroup.JOBS], datasets=made.runtime)
    made.client = TestClient(app, follow_redirects=False)
    return made


def _base(rig) -> str:
    """Store `_V2_DEFINITION` as the registry's version 2 row of the rig's version 1 query, so
    route 8 builds it."""
    _, dataset_id, definition = _imported(rig)
    _store_definition(rig.store, dataset_id, definition)
    return dataset_id


def _derived(rig, derive: dict) -> str:
    response = rig.client.post("/v2/datasets", json={"derive": derive})
    assert response.status_code in (200, 201), response.text
    return response.json()["id"]


def _build(rig, dataset_id: str, query: str = ""):
    return rig.client.post(
        f"/v2/datasets/{dataset_id}/versions{query}", content="{}", headers=_JSON
    )


def _rank(source: str, name: str = "top") -> dict:
    return {"as": name, "op": "rank", "input": source, "by": "value"}


def test_a_derived_build_builds_its_input_first_and_publishes_with_its_inputs(rig):
    base = _base(rig)
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})

    created = _build(rig, derived)

    assert created.status_code == 201, created.text
    facts = created.json()
    assert not schema_errors("VersionFacts", facts), schema_errors("VersionFacts", facts)
    [(input_cv, input_facts)] = _sql(
        "SELECT v.id, v.facts FROM datasets.v2_dataset d "
        "JOIN datasets.v2_version v ON v.id = d.latest_version WHERE d.dataset_id = %s",
        base,
    )
    assert facts["inputs"] == {"aid": input_cv}
    assert facts["resolved_periods"]["period"] == str(input_facts["coverage"]["to"])
    assert facts["resolved_periods"]["rule"] == "half1"
    [(inputs, resolved)] = _sql(
        "SELECT inputs, resolved_periods FROM datasets.v2_version WHERE id = %s", facts["id"]
    )
    assert inputs == {"aid": input_cv}
    assert facts["id"] == derived_version_id(
        dataset_id=derived,
        rows_sha256=facts["rows_sha256"],
        inputs=inputs,
        resolved_periods=resolved,
    )
    assert facts["coverage"]["rows"] == 1
    # The derived job built its input inside its own slot, as the input's own job.
    assert sorted(
        _sql("SELECT dataset, state FROM datasets.operation WHERE kind = 'build'")
    ) == sorted([(derived, "done"), (base, "done")])

    again = _build(rig, derived)

    assert again.status_code == 200, again.text
    assert again.json()["id"] == facts["id"]


def test_a_rebuild_of_a_derived_version_rebuilds_its_expired_recorded_input(rig):
    base = _base(rig)
    derived = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    facts = _build(rig, derived).json()
    input_cv = facts["inputs"]["aid"]
    [(parquet,)] = _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day', "
        "built_at = now() - interval '31 days' WHERE id = %s RETURNING files #>> '{parquet,object}'",
        input_cv,
    )
    (rig.files.objects.root / parquet).unlink()

    rebuilt = _build(rig, derived, f"?rebuild={facts['id']}")

    assert rebuilt.status_code == 201, rebuilt.text
    assert rebuilt.json()["id"] == facts["id"]
    [(refreshed,)] = _sql(
        "SELECT files #>> '{parquet,object}' FROM datasets.v2_version "
        "WHERE id = %s AND expires_at > now()",
        input_cv,
    )
    assert refreshed != parquet


_STALE_MARK = "UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s"


def _latest(rig, dataset_id: str) -> str:
    [(latest,)] = _sql(
        "SELECT latest_version FROM datasets.v2_dataset WHERE dataset_id = %s", dataset_id
    )
    return latest


def _stale(rig, dataset_id: str) -> bool:
    response = rig.client.get(f"/v2/datasets/{dataset_id}")
    assert response.status_code == 200, response.text
    return response.json()["latest_version"]["stale"]


def _known_by_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """The build knows its one source by the bound release's import, as for a DFO source."""
    monkeypatch.setattr(
        dependencies,
        "run_imported_data",
        lambda *, stat_vars, provenances: current_release().imported_data,
    )


def _later_release():
    """A release that read the graph a day after the bound one and gives the rig's source
    another revision."""
    later = release_read_time(current_release()) + timedelta(days=1)
    document = json.dumps({"revisions": {"OECD_DAC2A": "sha256:dac2a-later"}}).encode()
    return release_with(read_timestamp=later.isoformat(), blobs={SOURCE_REVISIONS_PART: document})


def _with_years(rig, years: tuple[int, ...]) -> None:
    """Serve the rig's source with `years` of rows from now on."""
    deps = build_deps(rig.store, years=years)
    rig.runtime = dataclasses.replace(rig.runtime, definition_deps=lambda: deps)
    rig.deps = deps
    app = build_v2_app([RouteGroup.DATASETS, RouteGroup.JOBS], datasets=rig.runtime)
    rig.client = TestClient(app, follow_redirects=False)


@pytest.mark.parametrize("levels", [1, 2], ids=["derived", "derived-of-derived"])
def test_an_input_refreshed_under_a_new_release_stales_its_follower_and_not_a_fixed_derive(
    rig, monkeypatch: pytest.MonkeyPatch, levels
):
    _known_by_release(monkeypatch)
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    fixed = _derived(
        rig, {"inputs": {"aid": {"dataset": base, "version": first}}, "steps": [_rank("aid")]}
    )
    for _ in range(levels - 1):
        following = _derived(rig, {"inputs": {"inner": following}, "steps": [_rank("inner")]})
        fixed = _derived(rig, {"inputs": {"inner": fixed}, "steps": [_rank("inner")]})
    for dataset_id in (following, fixed):
        assert _build(rig, dataset_id).status_code == 201
    assert (_stale(rig, following), _stale(rig, fixed)) == (False, False)
    # A new release serves the source with another year of rows, and the input rebuilds.
    _with_years(rig, (2015, 2016, 2017))
    with bound_release(_later_release()):
        assert _stale(rig, base) is True
        assert _build(rig, base).status_code == 201
        second = _latest(rig, base)

        stale = (_stale(rig, following), _stale(rig, fixed))
        builds = (_build(rig, following), _build(rig, fixed))

        assert second != first
        assert stale == (True, False)
        assert builds[0].status_code == 201, builds[0].text
        assert builds[1].status_code == 200, builds[1].text
        assert _stale(rig, following) is False
        assert _stale(rig, fixed) is False


def test_a_stale_input_makes_its_follower_stale_until_route_8_builds_it(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    assert _build(rig, following).status_code == 201
    _sql(_STALE_MARK, base)

    reported = _stale(rig, following)
    built = _build(rig, following)

    assert (reported, built.status_code != 200) == (True, True)
    assert _stale(rig, following) is False


def _take_down(rig, version_id: str):
    from dfo_apis.datasets.serving.builds.takedown import take_down
    from dfo_apis.stores.artifacts.store import Tier

    return take_down(
        rig.store,
        {Tier.working: rig.runtime.build_services.objects, Tier.pinned: rig.runtime.files.pinned},
        version_id=version_id,
        reason="test",
        withdrawn_by="test",
    )


def test_a_takedown_after_a_derived_build_withdraws_the_derived_version(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    derived_cv = _build(rig, following).json()["id"]

    outcome = _take_down(rig, _latest(rig, base))

    assert derived_cv in outcome.withdrawn
    assert rig.client.get(f"/v2/datasets/{following}/versions/{derived_cv}").status_code == 410


def test_a_derived_build_after_its_input_is_taken_down_publishes_nothing(rig):
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    _take_down(rig, _latest(rig, base))
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})

    built = _build(rig, following)

    assert built.status_code == 410, built.text
    assert built.json()["code"] == "version_withdrawn"
    assert _sql("SELECT count(*) FROM datasets.v2_version WHERE dataset_id = %s", following) == [
        (0,)
    ]


def test_a_derived_build_over_the_ceiling_in_sum_is_refused(rig, monkeypatch: pytest.MonkeyPatch):
    from dfo_apis.datasets.doors.worker.v2_jobs import build_estimate
    from dfo_apis.v2 import builds

    base = _base(rig)
    compare = {"as": "c", "op": "compare", "input": "a", "of": "b", "operation": "sum"}
    derived = _derived(rig, {"inputs": {"a": base, "b": base}, "steps": [compare]})
    one = build_estimate(base, deps=rig.deps)
    assert one.rows > 0
    monkeypatch.setattr(builds, "CEILING_ROWS", one.rows)

    refused = _build(rig, derived)

    assert refused.json()["code"] == "too_many_rows", refused.text
    assert build_estimate(derived, deps=rig.deps).rows == 2 * one.rows
    assert _build(rig, base).status_code == 201


def test_a_derived_job_frees_its_slot_while_another_callers_input_build_runs(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    # Another caller's worker build of the input is queued.
    input_job, inserted = rig.runtime.job_store.create_or_join(
        kind="build",
        dataset=base,
        mode="latest",
        build_rule=rig.runtime.build_rule,
        estimate=Estimate(rows=1, requests=1),
        inline=False,
        caller="user:" + "b" * 32,
    )
    assert inserted and input_job.state == "pending"

    accepted = rig.client.post(
        f"/v2/datasets/{following}/versions",
        content="{}",
        headers={**_JSON, "Prefer": "wait=1"},
    )

    assert accepted.status_code == 202, accepted.text
    job = accepted.json()
    assert job["status"] == "queued"
    _wait_until(lambda: rig.runtime.slots.busy == 0)
    [(state, submissions, claimed)] = _sql(
        "SELECT state, submission_count, claimed_at FROM datasets.operation WHERE id = %s",
        job["id"],
    )
    assert (state, submissions, claimed) == ("pending", 1, None)
    assert rig.runtime.job_store.get(input_job.id).state == "pending"


def _queued(rig, dataset_id: str, caller: str):
    """A worker build of `dataset_id` that `caller` queued."""
    job, inserted = rig.runtime.job_store.create_or_join(
        kind="build",
        dataset=dataset_id,
        mode="latest",
        build_rule=rig.runtime.build_rule,
        estimate=Estimate(rows=1, requests=1),
        inline=False,
        caller=caller,
    )
    assert inserted and job.state == "pending"
    return job


def _deliver(rig, job_id: str):
    """Claim the queued job as the worker's delivery would, run it, and return the job."""
    job = rig.runtime.job_store.get(job_id)
    claimed = rig.runtime.job_store.claim(job_id, submission_count=job.submission_count)
    assert claimed is not None
    run_build_job(
        job=claimed,
        job_store=rig.runtime.job_store,
        deps=rig.deps,
        services=rig.runtime.build_services,
    )
    return rig.runtime.job_store.get(job_id)


def test_a_derived_job_deferred_past_the_attempt_cap_still_retries_a_lapse_and_builds(rig):
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    input_job = _queued(rig, base, "user:" + "b" * 32)
    derived_job = _queued(rig, following, "user:" + "c" * 32)
    for _ in range(JOB_MAX_ATTEMPTS + 1):
        deferred = _deliver(rig, derived_job.id)
        assert (deferred.state, deferred.waiting_on) == ("pending", input_job.id)
    assert _deliver(rig, input_job.id).status == "succeeded"
    # The next attempt runs and stops: its lease lapses.
    queued = rig.runtime.job_store.get(derived_job.id)
    assert rig.runtime.job_store.claim(derived_job.id, submission_count=queued.submission_count)
    _sql(
        "UPDATE datasets.operation SET claimed_at = now() - interval '1 hour' WHERE id = %s",
        derived_job.id,
    )

    final = rig.run_worker(derived_job.id)

    assert final.status == "succeeded", final.problem
    assert (final.attempt_count, final.deferrals) == (JOB_MAX_ATTEMPTS + 3, JOB_MAX_ATTEMPTS + 1)


def test_the_input_jobs_finish_dispatches_the_derived_job_waiting_on_it(rig):
    services = dataclasses.replace(
        rig.runtime.build_services,
        dispatch=lambda job: dispatch_job_if_due(
            job, job_store=rig.runtime.job_store, task_client=rig.tasks
        ),
    )
    rig.runtime = dataclasses.replace(rig.runtime, build_services=services)
    base = _base(rig)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    input_job = _queued(rig, base, "user:" + "b" * 32)
    derived_job = _queued(rig, following, "user:" + "c" * 32)
    deferred = _deliver(rig, derived_job.id)
    assert (deferred.state, deferred.dispatched_at) == ("pending", None)

    assert _deliver(rig, input_job.id).status == "succeeded"

    assert (derived_job.id, deferred.submission_count) in rig.tasks.enqueued
    assert rig.runtime.job_store.get(derived_job.id).dispatched_at is not None
    assert _deliver(rig, derived_job.id).status == "succeeded"


def _wait_until(check, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "the condition did not hold in time"
        time.sleep(0.05)


def test_a_release_flip_during_a_derived_build_publishes_it_stale_and_the_next_request_rebuilds(
    rig, monkeypatch: pytest.MonkeyPatch
):
    from dfo_apis.datasets.analysis.builds import build as derived_build

    _known_by_release(monkeypatch)
    base = _base(rig)
    assert _build(rig, base).status_code == 201
    first = _latest(rig, base)
    following = _derived(rig, {"inputs": {"aid": base}, "steps": [_rank("aid")]})
    later = _later_release()
    publish = derived_build.publish_version

    def flipped(store, **kwargs):
        # The release flips after the build read its input and before it publishes: the
        # publishing process now serves the later release.
        serving = ServingRelease(read_at=release_read_time(later), revision=later.source_revision)
        return publish(store, **{**kwargs, "serving": serving})

    monkeypatch.setattr(derived_build, "publish_version", flipped)

    built = _build(rig, following)

    assert built.status_code == 201, built.text
    assert built.json()["inputs"] == {"aid": first}
    monkeypatch.setattr(derived_build, "publish_version", publish)
    _with_years(rig, (2015, 2016, 2017))
    with bound_release(later):
        assert _stale(rig, following) is True
        rebuilt = _build(rig, following)
        second = _latest(rig, base)

    assert rebuilt.status_code == 201, rebuilt.text
    assert second != first
    assert rebuilt.json()["inputs"] == {"aid": second}
    assert rebuilt.json()["id"] != built.json()["id"]
