# Step 4 regression probes

These ten tests isolate the failures in the [15 December review](../reviews/step-4.md). They use the step 4 code, fixtures, and fake upstream services. The storage doubles write to temporary directories. The tests need a disposable local Postgres database with migrations applied, the CI roles, and the environment used by the datasets job in `.github/workflows/migrations.yml`, including `DFO_DATASET_STORE_LIVE_DSN`. Each database test gets its own clone.

Save the Python block as `tests/apis/test_step4_review.py` in a separate checkout of the reviewed API tree. Run `uv run pytest -q --tb=short tests/apis/test_step4_review.py`. Each assertion describes the expected behaviour. All ten failed at `3b61eea6e` combined with `aca47c0e3`. These checks supplement the existing tests. The migration and rollback checks are described separately in the review.

```python
"""Regression probes for the step 4 design review. Use a disposable migrated test database."""

from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.datasets.serving.builds.facts import change_facts
from dfo_apis.datasets.serving.builds.publication import Published
from dfo_apis.datasets.serving.builds.takedown import take_down
from tests.apis.datasets.serving.builds.test_build_live import (
    _build,
    _built,
    _claimed,
    _dataset,
    build_deps,
    publish_version,
    register_definition,
)
from tests.apis.datasets.serving.builds.test_later_files_live import (
    Holder,
    Tier,
    _file_jobs,
    _published,
    _run_file,
    _sql,
    _version,
    keep,
    v2_jobs,
)
from tests.apis.v2 import test_dataset_route_live as routes

pytest_plugins = ["tests.apis.datasets.serving.builds.test_later_files_live"]
pytestmark = [pytest.mark.live, pytest.mark.usefixtures("live_database")]


def test_observation_order(store, jobs):
    ds = register_definition(build_deps(store))
    for i, letter in enumerate("aba"):
        cv = "cv_" + letter * 32
        built = _built(ds, version_id=cv, read_at=datetime.now(UTC) - timedelta(days=2 - i))
        result = publish_version(store, job=_claimed(jobs, ds), built=built, release_revision=None)
        assert isinstance(result, Published)
        assert result.job.result_version == cv
        assert _dataset(store, ds).latest_version == cv


def test_takedown_during_xlsx(store, jobs, objects, copies, services, monkeypatch):
    ds, cv = _published(store, jobs, services)
    keep(store, copies, version_id=cv, holder=Holder(kind="component", id="cmp_a"))
    original = v2_jobs.write_later_file

    def before_upload(*args, **kwargs):
        take_down(
            store,
            {Tier.working: objects, Tier.pinned: copies.target},
            version_id=cv,
            reason="test",
            withdrawn_by="test",
        )
        assert not objects.names() and not copies.target.names()
        return original(*args, **kwargs)

    monkeypatch.setattr(v2_jobs, "write_later_file", before_upload)
    final = _run_file(jobs, store, services, _file_jobs(ds, cv)["xlsx"][0])
    assert not copies.target.names() and not objects.names(), (
        final.status,
        objects.names(),
        copies.target.names(),
    )


def test_untouched_definition_expiry(store, tmp_path, monkeypatch, request):
    rig = routes._rig(store, tmp_path)
    routes._enable_v2_identity(monkeypatch, request)
    ds, _ = routes.prepare_definition(
        routes._V2_DEFINITION, rules=routes.identity_runtime.enabled_rules()
    )
    routes._store_definition(store, ds, routes._V2_DEFINITION)
    _sql("UPDATE datasets.memo SET expires_at=now()-interval '1 day' WHERE key_hash=%s", ds)
    response = rig.client.get(f"/v2/datasets/{ds}")
    assert response.status_code == 404, (
        response.status_code,
        _sql("SELECT count(*) FROM datasets.v2_dataset WHERE dataset_id=%s", ds),
    )


def test_read_only_route6(store, tmp_path, monkeypatch, request):
    rig = routes._rig(store, tmp_path)
    routes._enable_v2_identity(monkeypatch, request)
    ds, _ = routes.prepare_definition(
        routes._V2_DEFINITION, rules=routes.identity_runtime.enabled_rules()
    )
    routes._store_definition(store, ds, routes._V2_DEFINITION)

    def count():
        return _sql("SELECT count(*) FROM datasets.v2_dataset WHERE dataset_id=%s", ds)

    before = count()
    assert rig.client.get(f"/v2/datasets/{ds}").status_code == 200
    assert count() == before


def test_moved_version(store, tmp_path, monkeypatch, request):
    rig = routes._rig(store, tmp_path)
    cv = routes._built(rig)["id"]
    url = f"/v2/datasets/{rig.dataset}/versions/{cv}"
    assert rig.client.get(url).status_code == 200
    routes._enable_v2_identity(monkeypatch, request)
    ds, _ = routes.prepare_definition(
        routes._V2_DEFINITION, rules=routes.identity_runtime.enabled_rules()
    )
    routes._store_definition(store, ds, routes._V2_DEFINITION)
    assert rig.client.get(f"/v2/datasets/{ds}").status_code == 200
    routes._map(store, rig.dataset, ds)
    move = rig.client.get(url)
    reply = rig.client.get(move.headers["location"]) if move.status_code == 308 else move
    assert reply.status_code == 200, reply.text


def test_decimal():
    assert change_facts(first=1e-30, change_value=1.0)["change"] == 1e30


def test_expired_label(store, jobs, objects):
    ds = register_definition(build_deps(store))
    cv = _build(store, jobs, objects, _claimed(jobs, ds)).result_version
    assert cv is not None
    _sql(
        "UPDATE datasets.v2_version SET expires_at=now()-interval '1 day', "
        "built_at=now()-interval '31 days' WHERE id=%s",
        cv,
    )
    assert (
        _build(
            store,
            jobs,
            objects,
            _claimed(jobs, ds),
            labels={"country/KEN": "Kenya renamed", "OECD_DAC2A": "Another name"},
        ).result_version
        == cv
    )
    version = _version(store, cv)
    assert b"Kenya renamed" in objects.read(version.files["csv"].object_name)
    series = version.facts["series"]
    assert isinstance(series, list)
    assert series[0]["label"] == "Kenya renamed"


def test_copy_settlement(store, jobs, services, copies, monkeypatch):
    _, cv = _published(store, jobs, services)
    paid = []

    def spend():
        paid.append(1)

        def refund():
            paid.pop()

        return refund

    holder = Holder(kind="pin", id="p")
    original = copies.copy

    def pause(*a, **kw):
        monkeypatch.setattr(copies, "copy", original)
        retry = keep(store, copies, version_id=cv, holder=holder, spend=spend)
        assert retry.copied > 0
        return original(*a, **kw)

    monkeypatch.setattr(copies, "copy", pause)
    keep(store, copies, version_id=cv, holder=holder, spend=spend)
    assert copies.target.names()
    assert paid == [1]


def test_stale_after_eight_days(store, tmp_path):
    rig = routes._rig(store, tmp_path)
    routes._built(rig)
    _sql(
        "UPDATE datasets.v2_dataset SET checked_at=now()-interval '8 days' WHERE dataset_id=%s",
        rig.dataset,
    )
    assert rig.post().is_success
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind='build'") == [(2,)]


def test_route11_no_enqueue(store, tmp_path):
    rig = routes._rig(store, tmp_path)
    cv = routes._built(rig)["id"]
    _sql("DELETE FROM datasets.operation WHERE kind <> 'build'")
    answer = rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}/data?format=xlsx")
    assert answer.status_code == 503
    assert _sql("SELECT count(*) FROM datasets.operation WHERE kind='xlsx'") == [(0,)]
```
