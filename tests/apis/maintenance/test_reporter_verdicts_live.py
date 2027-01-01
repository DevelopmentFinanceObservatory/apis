"""The selection and write of `reporter_verdicts` against a real Postgres. Skipped unless
DFO_DATASET_STORE_LIVE_DSN is set, as `test_live.py` is."""

from __future__ import annotations

import json
from typing import cast
from uuid import uuid4

import pytest

from dfo_apis.datasets.render.reporter_counts import overlap_policy_key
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
)
from tests.apis.stores.database.live_database import live_database  # noqa: F401  (a fixture)
from tests.apis.stores.database.test_live import (
    _DSN,
    _delete_versions,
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
