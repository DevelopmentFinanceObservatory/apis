"""`warning_backfill`'s selection and compare-and-set update against a real Postgres, with a fake
graph. Skipped unless DFO_DATASET_STORE_LIVE_DSN is set, as `test_live.py` is."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import cast
from uuid import uuid4

import pytest

from dfo_apis.datasets.render.reporter_counts import overlap_policy_key
from dfo_apis.maintenance.descriptions import (
    _clears_on_retry,
)
from dfo_apis.maintenance.frame_facts_backfills import (
    ReportersCombinedOutcome,
    _backfill_reporters_combined_of,
    _reporter_candidates,
    _Transfer,
)
from dfo_apis.maintenance.warning_backfill import Readers, run_backfill_warnings, select_rows
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from tests.apis.maintenance.test_warning_backfill import (
    _FACETS,
    _IN,
    _NOW,
    _OUT,
    _code_index,
    _row,
    _warning,
)
from tests.apis.stores.database.live_database import live_database  # noqa: F401  (a fixture)
from tests.apis.stores.database.test_live import _DSN, _delete_versions, _pool
from tests.data_tools.materialise._scope_availability import ScopeAvailability
from tests.data_tools.materialise.conftest import FakeGraphReader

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


def _insert(live_store: LiveDatasetStore, row: dict) -> None:
    with live_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "trace_id, recorded_at, prepared_at, definition, trace, warnings) "
            "VALUES (%s, 'spec', %s, 1, %s::jsonb, NULL, now(), now(), %s::jsonb, "
            "%s::jsonb, %s::jsonb)",
            (
                row["subject_id"],
                row["content_version"],
                json.dumps(row["immutable_body"]),
                json.dumps(row["definition"]),
                json.dumps(row["trace"]),
                json.dumps(row["warnings"]),
            ),
        )


def _warnings(live_store: LiveDatasetStore, subject_id: str) -> list:
    """The row's `warnings`, which its body holds too."""
    with live_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT warnings, immutable_body -> 'warnings' AS body_warnings "
            "FROM datasets.version_record WHERE subject_id = %s",
            (subject_id,),
        )
    assert row is not None
    assert row["body_warnings"] == row["warnings"]
    return cast(list, row["warnings"])


def _run(live_store: LiveDatasetStore, rows) -> int:
    return run_backfill_warnings(
        rows,
        store=live_store,
        readers=Readers(
            graph=FakeGraphReader(facets=_FACETS),
            availability=ScopeAvailability(data=()),
            code_index=_code_index(),
            coverage=None,
        ),
        dry_run=False,
        deadline=_NOW + timedelta(minutes=45),
        now=lambda: _NOW,
        clears_on_retry=_clears_on_retry,
    )


def test_the_selection_finds_old_sentences_and_the_update_holds_to_what_it_read(live_store):
    """The selection's pattern finds the old sentence in Postgres and the new-format clause the
    split rows, a page at a time as at once. The update rewrites a row as read, leaves a row
    changed after the read and a row holding a warning that is no object, and a second
    selection finds only the rows it left."""
    suffix = uuid4().hex
    rewritten, changed, split, malformed = (
        f"spec_{name}_{suffix}" for name in ("rewritten", "changed", "split", "malformed")
    )
    split_warning = {
        "code": "coverage_below_scope",
        "severity": "warn",
        "message": "The data covers less. 1 of 2 series hold no observations in the requested years.",
        "member_count": 2,
        "out_of_window_members": {"count": 1, "refs": ["dcid:Var_Out"]},
    }
    try:
        _insert(live_store, _row(_warning([_IN, _OUT]), zero=[_IN, _OUT], subject_id=rewritten))
        _insert(live_store, _row(_warning([_IN]), zero=[_IN], subject_id=changed))
        _insert(live_store, _row(split_warning, zero=[_OUT], subject_id=split))
        bad = _row(_warning([_IN]), zero=[_IN], subject_id=malformed)
        bad["warnings"] = ["not a warning", *bad["warnings"]]
        bad["immutable_body"] = {**bad["immutable_body"], "warnings": bad["warnings"]}
        _insert(live_store, bad)
        ours = {rewritten, changed, split, malformed}

        assert {row.subject_id for row in select_rows(live_store, new_format=False)} & ours == {
            rewritten,
            changed,
            malformed,
        }
        assert {row.subject_id for row in select_rows(live_store, new_format=True)} & ours == ours
        whole = select_rows(live_store, new_format=True)
        paged = select_rows(live_store, new_format=True, page_rows=1)
        assert len(paged) == len(whole) == len(list(whole)) >= len(ours)
        assert [row.subject_id for row in paged] == [row.subject_id for row in whole]

        rows = [row for row in select_rows(live_store, new_format=False) if row.subject_id in ours]
        concurrent = [{**_warning([_IN]), "message": f"{_warning([_IN])['message']} Again."}]
        with live_store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.version_record SET warnings = %s::jsonb, "
                "immutable_body = jsonb_set(immutable_body, '{warnings}', %s::jsonb) "
                "WHERE subject_id = %s",
                (json.dumps(concurrent), json.dumps(concurrent), changed),
            )

        assert _run(live_store, rows) == 1

        (written,) = _warnings(live_store, rewritten)
        assert written["off_cadence_members"] == {"count": 1, "refs": ["dcid:Var_In"]}
        assert written["out_of_window_members"] == {"count": 1, "refs": ["dcid:Var_Out"]}
        assert _warnings(live_store, changed) == concurrent
        assert {row.subject_id for row in select_rows(live_store, new_format=False)} & ours == {
            changed,
            malformed,
        }
    finally:
        _delete_versions(live_store, [rewritten, changed, split, malformed])


def test_a_sentence_held_in_the_body_alone_is_selected_and_rewritten_there(live_store, capsys):
    """A row whose body alone holds the old sentence, beside a column holding other warnings, is
    selected; the body's warnings are rewritten from their own value and the column is left as
    stored. The summary then counts no row in an old format."""
    subject = f"spec_body_only_{uuid4().hex}"
    other = {"code": "empty_result", "severity": "warn", "message": "No rows."}
    row = _row(_warning([_IN]), zero=[_IN], subject_id=subject)
    row["warnings"] = [other]
    row["immutable_body"] = {**row["immutable_body"], "warnings": [_warning([_IN]), other]}
    try:
        _insert(live_store, row)
        rows = [r for r in select_rows(live_store, new_format=False) if r.subject_id == subject]
        assert len(rows) == 1

        assert _run(live_store, rows) == 0

        with live_store.transaction() as tx:
            stored = tx.fetch_one(
                "SELECT warnings, immutable_body -> 'warnings' AS body_warnings "
                "FROM datasets.version_record WHERE subject_id = %s",
                (subject,),
            )
        assert stored is not None
        assert stored["warnings"] == [other]
        written, kept = cast(list, stored["body_warnings"])
        assert written["off_cadence_members"] == {"count": 1, "refs": ["dcid:Var_In"]}
        assert kept == other
        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        (summary,) = [line for line in lines if line["event"] == "datasets_warnings_backfilled"]
        assert (summary["rewritten"], summary["legacy_warning_refs"]) == (1, 0)
    finally:
        _delete_versions(live_store, [subject])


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
            page, after = _reporter_candidates(live_store, policy_key="p" * 64, after=after)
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
            for candidate in _reporter_candidates(
                live_store, policy_key=overlap_policy_key(overlapping), after=("", "")
            )[0]
            if candidate.subject_id == subject
        ]

        outcome = _backfill_reporters_combined_of(
            candidate,
            store=live_store,
            reader=LiveSnapshotReader(store=live_store, facts_stamp=EVERY_FACTS_ROW),
            artifact_store=cast("ArtifactStore", None),
            overlapping=overlapping,
            budget=1 << 30,
            dry_run=False,
            transfer=_Transfer(),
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
