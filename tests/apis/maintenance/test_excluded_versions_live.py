"""`datasets-maintenance admin list-excluded-versions` (`dfo_apis.maintenance.excluded_versions`)
over a migrated Postgres clone holding versions of both APIs."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest

from dfo_apis.datasets.versions.manifests import excluded_series
from dfo_apis.maintenance import excluded_versions
from dfo_apis.maintenance.cli import main
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import facts_of

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_SERIES, _OTHER = "worldBank/EXCLUDED", "worldBank/KEPT"
_SOURCE = "dc/base/WorldBankDatasets"
_KNOWN = [{"variable": _SERIES, "provenance": _SOURCE}]
_UNKNOWN = [{"variable": _SERIES, "provenance": None}]


def _spec(digit: str) -> str:
    return "spec_" + digit * 32


def _cv(digit: str) -> str:
    return "cv_" + digit * 32


def _trace(variable: str, provenance: str | None = _SOURCE) -> dict[str, object]:
    return {
        "resolved_stat_vars": [{"ref": f"dcid:{variable}", "observation_count": 3}],
        "facets": [] if provenance is None else [{"axis": "provenance", "ref": provenance}],
    }


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[LiveDatasetStore]:
    """The command's store, read two versions at a time, under a registry that excludes one
    series."""
    monkeypatch.setattr(
        excluded_series, "base_series_exclusions", lambda: {_SERIES: frozenset({_SOURCE})}
    )
    pool = ConnectionPool(connect=connect_live, size=2)
    monkeypatch.setattr(excluded_versions, "shared_pool", lambda: pool)
    monkeypatch.setattr(excluded_versions, "close_shared_pool", lambda: None)
    monkeypatch.setattr(excluded_versions, "PAGE_VERSIONS", 2)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _v2(
    store: LiveDatasetStore, dataset: str, version: str, trace: object, *inputs: str, newest=True
) -> None:
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
            "identity_digest) VALUES (%s, '2', %s, '') ON CONFLICT DO NOTHING",
            (dataset, b"{}"),
        )
        tx.execute(
            "INSERT INTO datasets.v2_dataset (dataset_id, identity_version) VALUES (%s, '2') "
            "ON CONFLICT DO NOTHING",
            (dataset,),
        )
        tx.execute(
            "INSERT INTO datasets.v2_version (id, dataset_id, built_at, read_at, release, "
            "release_read_at, facts, files, inputs, manifest) "
            "VALUES (%s, %s, now(), now(), 'r', now(), %s::jsonb, '{}', %s::jsonb, %s::jsonb)",
            (
                version,
                dataset,
                json.dumps(facts_of()),
                json.dumps({f"x{i}": each for i, each in enumerate(inputs)}),
                None if trace is None else json.dumps({"trace": trace}),
            ),
        )
        if newest:
            tx.execute(
                "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
                (version, dataset),
            )


def _v1(
    store: LiveDatasetStore, dataset: str, version: str, trace: object, *inputs: str, newest=True
) -> None:
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at, prepared_at, trace, "
            "input_content_versions) "
            "VALUES (%s, 'spec', %s, 1, '{}', now(), now(), %s::jsonb, %s::jsonb)",
            (
                dataset,
                version,
                None if trace is None else json.dumps(trace),
                json.dumps(list(inputs)) if inputs else None,
            ),
        )
        if newest:
            tx.execute(
                "INSERT INTO datasets.subject_head (subject_id, content_version, confirmed_at, "
                "materialised_at, signal) VALUES (%s, %s, now(), now(), '{}')",
                (dataset, version),
            )


def _contents(store: LiveDatasetStore) -> dict[str, object]:
    """Every row of every table of the store."""
    with store.transaction() as tx:
        tables = tx.fetch_all(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'datasets' ORDER BY tablename"
        )
        return {
            str(row["tablename"]): tx.fetch_all(
                f'SELECT t::text AS row FROM datasets."{row["tablename"]}" t ORDER BY 1'
            )
            for row in tables
        }


def _run(capsys: pytest.CaptureFixture[str]) -> tuple[int, list[dict], list[dict], dict]:
    """The exit code, the found and the unjudged lines by the fields a test compares, and the
    totals."""
    capsys.readouterr()
    status = main(["admin", "list-excluded-versions"])
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    by_event = {
        event: [line for line in lines if line.get("event") == event]
        for event in (
            "datasets_excluded_version_found",
            "datasets_version_not_judged",
            "datasets_excluded_versions_listed",
        )
    }
    found, unjudged, (totals,) = by_event.values()
    return status, found, unjudged, totals


def test_every_stored_version_is_listed_or_counted(store, capsys):
    _v2(store, _spec("1"), _cv("1"), _trace(_OTHER))
    _v2(store, _spec("2"), _cv("2"), _trace(_SERIES), newest=False)
    _v2(store, _spec("2"), _cv("3"), _trace(_SERIES))
    _v2(store, _spec("3"), _cv("4"), None)
    _v2(store, _spec("4"), _cv("5"), _trace(_SERIES, None))
    _v2(store, _spec("5"), _cv("6"), None, _cv("1"), _cv("3"))
    _v1(store, _spec("1"), _cv("a"), _trace(_OTHER))
    _v1(store, _spec("2"), _cv("b"), _trace(_SERIES), newest=False)
    _v1(store, _spec("2"), _cv("c"), _trace(_SERIES))
    _v1(store, _spec("3"), _cv("d"), None)
    _v1(store, _spec("4"), _cv("e"), _trace(_SERIES, None))
    _v1(store, "ops_" + "5" * 32, "ocv_" + "f" * 32, None, _cv("a"), _cv("c"))
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'test', 'test')",
            (_cv("2"),),
        )
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, revoked_at) "
            "VALUES (%s, %s, now())",
            (_spec("2"), _cv("b")),
        )
        tx.execute(
            "INSERT INTO datasets.pinned_version_map (old_dataset, old_version, dataset_id, "
            "new_version, support) VALUES (%s, %s, %s, %s, 'single')",
            (_spec("2"), _cv("c"), _spec("2"), _cv("3")),
        )
        for kind, holder in (("share", "s1:0"), ("share", "s2:0"), ("component", "comp_1")):
            tx.execute(
                "INSERT INTO datasets.hold (version_id, holder_kind, holder_id) "
                "VALUES (%s, %s, %s)",
                (_cv("3"), kind, holder),
            )
    before = _contents(store)

    status, found, unjudged, totals = _run(capsys)

    assert status == 0
    assert {
        line["version"]: (line["judgement"], line["pairs"], line["newest"], line["withdrawn"])
        for line in found
    } == {
        _cv("2"): ("excluded", _KNOWN, False, True),
        _cv("3"): ("excluded", _KNOWN, True, False),
        _cv("5"): ("provenance_unknown", _UNKNOWN, True, False),
        _cv("6"): ("excluded", _KNOWN, True, False),
        f"{_spec('2')}@{_cv('b')}": ("excluded", _KNOWN, False, True),
        f"{_spec('2')}@{_cv('c')}": ("excluded", _KNOWN, True, False),
        f"{_spec('4')}@{_cv('e')}": ("provenance_unknown", _UNKNOWN, True, False),
        f"ops_{'5' * 32}@ocv_{'f' * 32}": ("excluded", _KNOWN, True, False),
    }
    by_version = {line["version"]: line for line in found}
    assert by_version[_cv("3")]["live_holds"] == {"component": 1, "share": 2}
    assert by_version[f"{_spec('2')}@{_cv('c')}"]["kept_as"] == _cv("3")
    assert by_version[_cv("6")]["computed_from"] == [_cv("1"), _cv("3")]
    assert [(line["version"], line["reasons"]) for line in unjudged] == [
        (_cv("4"), ["no_trace"]),
        (f"{_spec('3')}@{_cv('d')}", ["no_trace"]),
    ]
    assert totals["complete"] is True
    assert totals["read"] == {"/v2": 6, "/api": 6}
    assert (totals["excluded"], totals["provenance_unknown"]) == (6, 2)
    assert totals["not_judged"] == {"no_trace": 2}

    assert _run(capsys)[1:3] == (found, unjudged)
    assert _contents(store) == before


@pytest.mark.parametrize("fault", ["trace", "table"])
def test_a_version_it_cannot_read_exits_1(store, capsys, fault):
    _v2(store, _spec("1"), _cv("1"), _trace(_SERIES))
    _v1(store, _spec("2"), _cv("2"), "not a trace")
    if fault == "table":
        with store.transaction() as tx:
            tx.execute("ALTER TABLE datasets.version_record RENAME TO gone")

    status, found, unjudged, totals = _run(capsys)

    assert status == 1
    assert [line["version"] for line in found] == [_cv("1")]
    assert [line["reasons"] for line in unjudged] == (
        [["unreadable_trace"]] if fault == "trace" else []
    )
    assert totals["complete"] is (fault == "trace")
