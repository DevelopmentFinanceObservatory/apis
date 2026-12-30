"""The selection and write of `reporter_verdicts`, and the writes of a version row that keep
warnings another writer commits meanwhile, against a real Postgres. Skipped unless
DFO_DATASET_STORE_LIVE_DSN is set, as `test_live.py` is."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest

from dfo_apis.datasets.render.reporter_counts import overlap_policy_key
from dfo_apis.datasets.versions.storage.version_store import (
    fill_year_coverage,
    refresh_rebuilt_warnings,
)
from dfo_apis.maintenance.reporter_verdicts import (
    ReportersCombinedOutcome,
    Transfer,
    backfill_reporters_combined_of,
    reporter_candidates,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    LiveSnapshotReader,
    ManifestFacts,
)
from tests.apis.stores.database.live_database import live_database  # noqa: F401  (a fixture)
from tests.apis.stores.database.test_live import (
    _DSN,
    _delete_versions,
    _insert_as_the_previous_image,
    _pool,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not _DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live dataset_store tests"
    ),
]


@pytest.fixture
def live_store():
    pool = _pool()
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


def _insert_reporter_row(
    live_store: LiveDatasetStore,
    subject_id: str,
    *,
    warnings: list | None,
    base: str | None = None,
    frame_summed: bool | None = None,
) -> None:
    """A dataset version row holding an output profile with no reporter column, `warnings` in
    its body and column (a NULL column and no body member when `None`), derived from `base`
    when given and recorded as a collapse or not by `frame_summed`, with no policy stamp."""
    body: dict = {"prepared_at": "2026-10-20T00:00:00Z"}
    if warnings is not None:
        body["warnings"] = warnings
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "trace_id, recorded_at, prepared_at, trace, warnings, output_profile, "
            "base_content_version, frame_summed) "
            "VALUES (%s, 'spec', 'cv1', 1, %s::jsonb, NULL, now(), now(), '{}'::jsonb, "
            "%s::jsonb, %s::jsonb, %s, %s)",
            (
                subject_id,
                json.dumps(body),
                None if warnings is None else json.dumps(warnings),
                json.dumps({"columns": []}),
                base,
                frame_summed,
            ),
        )


def test_the_reporters_combined_selection_passes_over_rows_no_count_can_judge(live_store):
    """The backfill's selection takes a raw row, one whose `warnings` column is NULL, a cut and
    a derived row recorded without `frame_summed`, and never a collapse or a row holding
    `reporters_summed`, so a later run reads neither again."""
    suffix = uuid4().hex
    names = ("plain", "null", "summed", "collapse", "cut", "unrecorded")
    plain, null, summed, collapse, cut, unrecorded = (f"spec_{n}_{suffix}" for n in names)
    _insert_reporter_row(live_store, plain, warnings=[])
    _insert_reporter_row(live_store, null, warnings=None)
    _insert_reporter_row(
        live_store,
        summed,
        warnings=[{"code": "reporters_summed", "severity": "warn", "message": "m"}],
    )
    _insert_reporter_row(live_store, collapse, warnings=[], base="cv0", frame_summed=True)
    _insert_reporter_row(live_store, cut, warnings=[], base="cv0", frame_summed=False)
    _insert_reporter_row(live_store, unrecorded, warnings=[], base="cv0")
    try:
        selected: set[str] = set()
        after: tuple[str, str] | None = ("", "")
        while after is not None:
            page, after = reporter_candidates(live_store, policy_key="p" * 64, after=after)
            selected |= {candidate.subject_id for candidate in page}

        assert selected & {plain, null, summed, collapse, cut, unrecorded} == {
            plain,
            null,
            cut,
            unrecorded,
        }
    finally:
        _delete_versions(live_store, [plain, null, summed, collapse, cut, unrecorded])


def test_the_reporters_combined_backfill_stamps_a_row_whose_warnings_column_is_null(live_store):
    """A NULL `warnings` column reads as no warning, and the write is held to it, so the row
    takes its stamp, and a second selection passes over it."""
    subject = f"spec_null_{uuid4().hex}"
    _insert_reporter_row(live_store, subject, warnings=None)
    overlapping = frozenset({"dc/north", "dc/south"})
    try:
        (candidate,) = [
            candidate
            for candidate in reporter_candidates(
                live_store, policy_key=overlap_policy_key(overlapping), after=("", "")
            )[0]
            if candidate.subject_id == subject
        ]

        outcome = backfill_reporters_combined_of(
            candidate,
            store=live_store,
            reader=LiveSnapshotReader(store=live_store, facts_stamp=EVERY_FACTS_ROW),
            artifact_store=cast("ArtifactStore", None),
            overlapping=overlapping,
            budget=1 << 30,
            dry_run=False,
            transfer=Transfer(),
        )

        assert outcome is ReportersCombinedOutcome.UNCHANGED
        with live_store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT reporter_policy_key, warnings FROM datasets.version_record "
                "WHERE subject_id = %s",
                (subject,),
            )
        assert row == {"reporter_policy_key": overlap_policy_key(overlapping), "warnings": None}
    finally:
        _delete_versions(live_store, [subject])


_PREPARED_AT = "2026-10-20T00:00:00Z"
_STORED = {"code": "withheld_by_registry", "severity": "warn", "message": "One place."}
_RESTATED = {**_STORED, "message": "One place, restated."}
_COMBINED_TWO = {
    "code": "reporters_combined",
    "severity": "warn",
    "message": "Two reporters side by side.",
    "reporting_organisation_count": 2,
}
_IN_ANOTHER_UNIT = {
    "code": "unit_not_as_stated",
    "severity": "degraded",
    "message": "Its figures are in purchasing-power dollars.",
}


def _facts(*, coverage: dict[str, object], warnings: list[dict[str, object]]) -> ManifestFacts:
    return ManifestFacts(
        prepared_at=datetime(2026, 10, 20, tzinfo=UTC),
        definition={},
        coverage=coverage,
        citation={},
        trace={},
        warnings=warnings,
    )


def _restate_warnings(tx, subject: str) -> None:
    """Write `_RESTATED` as the only warning of `subject`, in its column and its body, taking
    no link lock, as the reporter verdict backfill takes none."""
    restated = json.dumps([_RESTATED])
    tx.execute(
        "UPDATE datasets.version_record SET warnings = %s::jsonb, "
        "immutable_body = jsonb_set(immutable_body, '{warnings}', %s::jsonb) "
        "WHERE subject_id = %s",
        (restated, restated, subject),
    )


def _stored(live_store: LiveDatasetStore, subject: str) -> dict[str, object]:
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT warnings, coverage, immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s",
            (subject,),
        )
    assert row is not None
    return dict(row)


class _RestatedAfterRead:
    """A transaction in which another connection restates the warnings of `subject` once the
    coverage fill has read the stored coverage, before the fill writes."""

    def __init__(self, inner, *, other: LiveDatasetStore, subject: str) -> None:
        self._inner = inner
        self._other = other
        self._subject = subject
        self.restated = 0

    def execute(self, sql: str, params=()) -> None:
        self._inner.execute(sql, params)

    def fetch_one(self, sql: str, params=()):
        row = self._inner.fetch_one(sql, params)
        if sql.startswith("SELECT coverage"):
            with self._other.transaction() as tx:
                _restate_warnings(tx, self._subject)
            self.restated += 1
        return row


def test_a_coverage_fill_keeps_warnings_committed_after_its_read(live_store):
    """`fill_year_coverage` reads the stored coverage, then writes the counted one. Warnings
    another writer commits in between stay in the body as in the column: the fill sets the
    body's `coverage` alone."""
    subject = f"spec_fill_{uuid4().hex}"
    uncounted = {"rows": 2, "dimensions": [{"label": "provider"}]}
    counted = {"rows": 2, "dimensions": [{"label": "provider", "noun": "donors"}]}
    body = {"prepared_at": _PREPARED_AT, "coverage": uncounted, "warnings": [_STORED]}
    _insert_as_the_previous_image(live_store, subject_id=subject, content_version="cv1", body=body)
    record = SimpleNamespace(
        subject_id=subject, content_version="cv1", facts=_facts(coverage=counted, warnings=[])
    )
    pool = _pool(size=1)
    try:
        with live_store.transaction() as tx:
            filling = _RestatedAfterRead(
                tx, other=LiveDatasetStore(connections=pool), subject=subject
            )
            fill_year_coverage(filling, record)
    finally:
        pool.close_all()

    assert filling.restated == 1
    assert _stored(live_store, subject) == {
        "warnings": [_RESTATED],
        "coverage": counted,
        "immutable_body": {
            "prepared_at": _PREPARED_AT,
            "coverage": counted,
            "warnings": [_RESTATED],
        },
    }


def _wait_for_a_lock_wait(live_store: LiveDatasetStore, *, seconds: float = 30.0) -> None:
    """Return once a backend of this test's database waits on a lock, or fail after
    `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        with live_store.transaction() as tx:
            waiting = tx.fetch_one(
                "SELECT count(*) AS waiting FROM pg_stat_activity "
                "WHERE datname = current_database() AND wait_event_type = 'Lock'",
                (),
            )
        if waiting is not None and cast(int, waiting["waiting"]) > 0:
            return
        time.sleep(0.05)
    pytest.fail("no backend waited on a lock")


def test_a_reporter_verdict_refresh_keeps_warnings_committed_under_it(live_store):
    """Another writer holds the row while a mint's `refresh_rebuilt_warnings` reads it. The
    refresh waits for the commit and reads the restated warnings, so it writes its verdict, and
    the warning of the unit asked for, beside them in the column and the body."""
    subject = f"spec_verdict_{uuid4().hex}"
    body = {"prepared_at": _PREPARED_AT, "warnings": [_STORED]}
    _insert_as_the_previous_image(live_store, subject_id=subject, content_version="cv1", body=body)
    record = SimpleNamespace(
        subject_id=subject,
        content_version="cv1",
        reporter_policy_key="b" * 64,
        facts=_facts(coverage={}, warnings=[_COMBINED_TWO, _IN_ANOTHER_UNIT]),
    )
    failures: list[BaseException] = []

    def refresh() -> None:
        try:
            with live_store.transaction() as tx:
                refresh_rebuilt_warnings(tx, record)
        except BaseException as exc:  # Carried to the test thread, which asserts on it.
            failures.append(exc)

    pool = _pool(size=1)
    try:
        with LiveDatasetStore(connections=pool).transaction() as held:
            _restate_warnings(held, subject)
            refreshing = threading.Thread(target=refresh)
            refreshing.start()
            _wait_for_a_lock_wait(live_store)
        refreshing.join(timeout=30)
    finally:
        pool.close_all()

    assert not refreshing.is_alive() and failures == []
    stored = _stored(live_store, subject)
    assert stored["warnings"] == [_RESTATED, _COMBINED_TWO, _IN_ANOTHER_UNIT]
    assert cast(dict, stored["immutable_body"])["warnings"] == stored["warnings"]
