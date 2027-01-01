"""Pins mint-to-writer calls and `LiveVersionRecordWriter` persistence against SQLite-backed stores."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.storage import version_store as version_store_module
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter, rendering_key
from dfo_apis.datasets.wire.records.versions import (
    DESCRIPTION_BUILD_FAILED_MARKER,
    ArtifactRecord,
    VersionDescriber,
    VersionRecord,
    VersionWrite,
)
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    FrameLineage,
    LiveSnapshotReader,
    ManifestFacts,
    VersionFactsMissing,
)
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.materialise.frames.frame_build import build_frame
from tests.apis.datasets._store_fault_doubles import (
    DriverExplodingFakeDatasetStore,
    SqlstateExplodingFakeDatasetStore,
)
from tests.apis.datasets._v1_runs import computed_description
from tests.apis.datasets._version_facts import facts_from_body, golden_cases
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore

# Keyed by the BARE stat_var. `_sdmx_transport`'s handler matches a key
# against the outgoing request's own `c[variableMeasured]` query value,
# which `sdmx.data` sends bare.

# Facts for records whose facts no assertion reads.
_FACTS = FrameLineage(input_content_versions=["cv_x"])


def _artifact_record(digest: str) -> ArtifactRecord:
    # Distinct rendering options avoid the `version_artifact` PK collision on `rendering_key`.
    return ArtifactRecord(
        artifact_digest=digest, rendering={"format": "csv", "digest": digest}, media_type="text/csv"
    )


@pytest.fixture
def version_store():
    store = FakeVersionRecordDatasetStore()
    try:
        yield store
    finally:
        store.close()


def test_live_writer_persists_the_record_and_its_artifact_links(version_store):
    writer = LiveVersionRecordWriter(
        store=version_store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )

    writer.record_version(
        VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version="cv1",
            schema_version=1,
            facts=_FACTS,
            artifacts=(_artifact_record("sha256:aaa"), _artifact_record("sha256:bbb")),
        ),
        trace_id="trace-1",
    )

    with version_store.transaction() as tx:
        record_row = tx.fetch_one(
            "SELECT * FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
            ("spec_a", "cv1"),
        )
        artifact_rows = tx.fetch_all(
            "SELECT artifact_digest FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s ORDER BY artifact_digest",
            ("spec_a", "cv1"),
        )
    assert record_row["subject_kind"] == "spec"
    assert record_row["schema_version"] == 1
    assert record_row["trace_id"] == "trace-1"
    assert record_row["recorded_at"] == datetime(2026, 1, 1, tzinfo=UTC)
    assert [row["artifact_digest"] for row in artifact_rows] == ["sha256:aaa", "sha256:bbb"]
    assert record_row["base_content_version"] is None


@pytest.mark.parametrize("frame_summed", [True, False], ids=["collapse", "cut"])
def test_live_writer_round_trips_base_content_version_and_frame_sha256_off_their_columns(
    version_store, frame_summed
):
    """`base_content_version`, `frame_sha256` and `frame_summed` persist in their own columns
    and read back from them, as does `reporter_policy_key`, which the backfill selects on. The
    body holds no `frame_sha256`."""
    writer = LiveVersionRecordWriter(
        store=version_store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )

    writer.record_version(
        VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version="cv_collapsed",
            schema_version=1,
            facts=_FACTS,
            base_content_version="cv_base",
            frame_sha256="a" * 64,
            frame_summed=frame_summed,
            reporter_policy_key="b" * 64,
        )
    )

    with version_store.transaction() as tx:
        record_row = tx.fetch_one(
            "SELECT * FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
            ("spec_a", "cv_collapsed"),
        )
    assert record_row["base_content_version"] == "cv_base"
    assert record_row["frame_sha256"] == "a" * 64
    assert record_row["reporter_policy_key"] == "b" * 64
    assert "frame_sha256" not in record_row["immutable_body"]

    stored = LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW).read_version(
        "spec_a", "cv_collapsed"
    )
    assert stored is not None
    assert stored.base_content_version == "cv_base"
    assert stored.frame_sha256 == "a" * 64
    assert stored.frame_summed is frame_summed


@pytest.mark.parametrize(
    ("base_content_version", "frame_summed"),
    [("cv_base", None), (None, True)],
    ids=["derived-without-it", "raw-with-it"],
)
def test_a_version_record_holds_frame_summed_exactly_when_it_names_a_base(
    base_content_version, frame_summed
):
    with pytest.raises(ValueError, match="frame_summed"):
        VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version="cv1",
            schema_version=1,
            facts=_FACTS,
            base_content_version=base_content_version,
            frame_summed=frame_summed,
        )


@pytest.mark.parametrize("name", ["definition", "collapsed", "conversions", "published"])
def test_live_writer_stores_facts_as_columns_and_the_body_they_encode(version_store, name):
    """A new version stores its facts in their own columns and, in `immutable_body`, the body
    the previous writer stored for them less the per-series conversion records, which only the
    `series_conversions` column holds. It reads back the facts it stored."""
    case = golden_cases()[name]
    facts = facts_from_body(case["body"])
    LiveVersionRecordWriter(store=version_store).record_version(
        VersionRecord(
            subject_id=case["subject_id"],
            subject_kind="spec",
            content_version=case["content_version"],
            schema_version=1,
            facts=facts,
            base_content_version=case["base_content_version"],
            frame_summed=None if case["base_content_version"] is None else True,
        )
    )

    with version_store.transaction() as tx:
        record_row = tx.fetch_one(
            "SELECT immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (case["subject_id"], case["content_version"]),
        )
    body = {key: value for key, value in case["body"].items() if key != "series_conversions"}
    assert record_row == {"immutable_body": body}
    stored = LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW).read_version(
        case["subject_id"], case["content_version"]
    )
    assert stored is not None
    assert stored.facts == facts


def test_a_version_row_holding_no_facts_refuses_to_read(version_store):
    """A row whose body names neither `prepared_at` nor `input_content_versions` holds no
    facts. Reading it refuses."""
    with version_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, 'spec', 'cv1', 1, %s, %s)",
            ("spec_a", {"revision": "first"}, datetime(2026, 1, 1, tzinfo=UTC)),
        )

    with pytest.raises(VersionFactsMissing) as refused:
        LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW).read_version(
            "spec_a", "cv1"
        )
    assert (refused.value.subject_id, refused.value.content_version) == ("spec_a", "cv1")


def test_record_version_returns_whether_its_own_insert_created_the_row(version_store):
    """The return value distinguishes a new insert from an existing version row."""
    writer = LiveVersionRecordWriter(
        store=version_store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )
    record = VersionRecord(
        subject_id="spec_a",
        subject_kind="spec",
        content_version="cv1",
        schema_version=1,
        facts=_FACTS,
        artifacts=(_artifact_record("sha256:aaa"),),
    )

    assert writer.record_version(record) is True
    assert writer.record_version(record) is False


class _CapturingDescriber:
    """Records the facts of each version it is asked to describe, and builds no record."""

    def __init__(self) -> None:
        self.described: list[object] = []

    def describe(self, version: VersionRecord, *, base: object) -> None:
        self.described.append(version.facts)

    def settle(self, stored: object, *, version: VersionRecord) -> None:
        return None


def test_live_writer_does_not_rewrite_an_already_recorded_versions_facts(version_store):
    """A repeated version insert with other facts returns `False`, preserves the stored
    timestamp and facts, and adds new artifact links. Its describer describes the stored facts,
    so a writer that lost the race records the winner's."""
    writer = LiveVersionRecordWriter(
        store=version_store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )
    writer.record_version(
        VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version="cv1",
            schema_version=1,
            facts=FrameLineage(input_content_versions=["cv_first"]),
            artifacts=(_artifact_record("sha256:aaa"),),
        )
    )

    later_writer = LiveVersionRecordWriter(
        store=version_store, now=lambda: datetime(2026, 6, 1, tzinfo=UTC)
    )
    describer = _CapturingDescriber()
    recorded = later_writer.record_version(
        VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version="cv1",
            schema_version=1,
            facts=FrameLineage(input_content_versions=["cv_second"]),
            artifacts=(_artifact_record("sha256:aaa"), _artifact_record("sha256:ccc")),
            describer=describer,
        )
    )

    with version_store.transaction() as tx:
        record_row = tx.fetch_one(
            "SELECT * FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
            ("spec_a", "cv1"),
        )
        artifact_rows = tx.fetch_all(
            "SELECT artifact_digest FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s ORDER BY artifact_digest",
            ("spec_a", "cv1"),
        )
    assert recorded is False
    assert record_row["recorded_at"] == datetime(2026, 1, 1, tzinfo=UTC)
    assert record_row["input_content_versions"] == ["cv_first"]
    assert [row["artifact_digest"] for row in artifact_rows] == ["sha256:aaa", "sha256:ccc"]
    assert describer.described == [FrameLineage(input_content_versions=["cv_first"])]


class _FailingDescriber(_CapturingDescriber):
    def describe(self, version: VersionRecord, *, base: object) -> None:
        raise RuntimeError("a defect in the record builder")


_DESCRIBED = {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32}


def _described_version(describer: VersionDescriber) -> VersionRecord:
    return VersionRecord(
        subject_id=_DESCRIBED["spec_id"],
        subject_kind="spec",
        content_version=_DESCRIBED["content_version"],
        schema_version=1,
        facts=_FACTS,
        describer=describer,
    )


def _described_rows(store: FakeVersionRecordDatasetStore) -> tuple[int, int]:
    """The version rows and the description records `store` holds."""
    with store.transaction() as tx:
        versions = tx.fetch_all("SELECT subject_id FROM datasets.version_record")
        records = tx.fetch_all("SELECT subject_id FROM datasets.description_record")
    return len(versions), len(records)


def test_a_describer_that_raises_leaves_the_version_stored_without_a_record(version_store, caplog):
    """The defect is logged once at error level."""
    writer = LiveVersionRecordWriter(store=version_store)

    with caplog.at_level(logging.ERROR):
        assert writer.record_version(_described_version(_FailingDescriber())) is True

    assert _described_rows(version_store) == (1, 0)
    (failure,) = [r for r in caplog.records if DESCRIPTION_BUILD_FAILED_MARKER in r.getMessage()]
    assert failure.levelno == logging.ERROR
    assert f"content_version={_DESCRIBED['content_version']}" in failure.getMessage()


class _StatedDescriber(_CapturingDescriber):
    """Describes a version as `record`."""

    def __init__(self, record: DescriptionRecord) -> None:
        super().__init__()
        self._record = record

    def describe(self, version: VersionRecord, *, base: object) -> DescriptionRecord:
        return self._record


def test_a_failed_record_insert_rolls_back_the_version_row(version_store, monkeypatch):
    """The version row and its description record are written in one transaction."""
    record = computed_description(
        build_frame(role_keys=(), rows=[{"stat_var": "dcid:A", "time_period": "2020", "value": 1}]),
        **_DESCRIBED,
        inputs=["cv_" + "0" * 32],
        steps=None,
    )
    writer = LiveVersionRecordWriter(store=version_store)

    def refused(*args: object, **kwargs: object) -> None:
        raise RuntimeError("record insert failed")

    with monkeypatch.context() as patched:
        patched.setattr(version_store_module, "insert_description", refused)
        with pytest.raises(DatasetsStoreUnavailable):
            writer.record_version(_described_version(_StatedDescriber(record)))
    assert _described_rows(version_store) == (0, 0)

    writer.record_version(_described_version(_StatedDescriber(record)))
    assert _described_rows(version_store) == (1, 1)


def _without_resolved_stat_vars(facts: ManifestFacts) -> ManifestFacts:
    return replace(
        facts,
        trace={key: value for key, value in facts.trace.items() if key != "resolved_stat_vars"},
    )


def _misstating_rows(facts: ManifestFacts) -> ManifestFacts:
    return replace(facts, coverage={**facts.coverage, "rows": 1_048_576})


@pytest.mark.parametrize(
    "stored_as", [_without_resolved_stat_vars, _misstating_rows], ids=["no_members", "rows"]
)
def test_a_rebuild_written_over_its_version_stores_the_reads_it_made_again(
    version_store, stored_as: Callable[[ManifestFacts], ManifestFacts]
):
    """A version on record whose trace states no `resolved_stat_vars`, or whose coverage
    misstates its rows, takes both from a rebuild of the same frame that judged its own record
    written over it, in its columns and in `immutable_body`, so it reads back as the rebuild
    wrote it."""
    case = golden_cases()["definition"]
    rebuilt = facts_from_body(case["body"])
    assert isinstance(rebuilt, ManifestFacts)
    writer = LiveVersionRecordWriter(store=version_store)

    def record(facts: ManifestFacts) -> VersionRecord:
        return VersionRecord(
            subject_id=case["subject_id"],
            subject_kind="spec",
            content_version=case["content_version"],
            schema_version=1,
            facts=facts,
        )

    writer.record_version(record(stored_as(rebuilt)))
    written = writer.write_version(
        VersionWrite(record=record(rebuilt), judged_built_at=datetime(2026, 11, 2, tzinfo=UTC))
    )

    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (case["subject_id"], case["content_version"]),
        )
    assert written.created is False
    assert written.state.version.facts == rebuilt
    assert row is not None
    assert (row["immutable_body"]["trace"], row["immutable_body"]["coverage"]) == (
        case["body"]["trace"],
        case["body"]["coverage"],
    )


@pytest.mark.parametrize("rebuilt_word", [False, None], ids=["outside", "unsaid"])
def test_a_rebuild_that_stores_its_members_stores_its_word_on_them(
    version_store, rebuilt_word: bool | None
):
    """A version on record whose profile said every StatVar of the frame was among members its
    trace no longer states takes, with a rebuild's members, the rebuild's word on them in its
    stored profile, column and `immutable_body` alike, and no word where the rebuild says none,
    so a groupby's groups are bound by members the word was said of
    (`groupby.recorded_fold_groups`)."""
    case = golden_cases()["definition"]
    rebuilt = facts_from_body(case["body"])
    assert isinstance(rebuilt, ManifestFacts) and rebuilt.output_profile is not None
    profile = {
        key: value
        for key, value in rebuilt.output_profile.items()
        if key != "stat_vars_within_trace"
    }
    if rebuilt_word is not None:
        profile["stat_vars_within_trace"] = rebuilt_word
    rebuilt = replace(rebuilt, output_profile=profile)
    stored = replace(
        _without_resolved_stat_vars(rebuilt),
        output_profile={**profile, "stat_vars_within_trace": True},
    )
    writer = LiveVersionRecordWriter(store=version_store)

    def record(facts: ManifestFacts) -> VersionRecord:
        return VersionRecord(
            subject_id=case["subject_id"],
            subject_kind="spec",
            content_version=case["content_version"],
            schema_version=1,
            facts=facts,
        )

    writer.record_version(record(stored))
    writer.write_version(
        VersionWrite(record=record(rebuilt), judged_built_at=datetime(2026, 11, 2, tzinfo=UTC))
    )

    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT output_profile, immutable_body FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (case["subject_id"], case["content_version"]),
        )
    assert row is not None
    assert row["output_profile"] == row["immutable_body"]["output_profile"] == profile


def test_a_rebuild_judged_by_an_older_build_leaves_the_stored_reads(version_store):
    """An instance still bound to the previous catalogue build during a rollout writes a row
    count over a version a newer build judged. The stored rows stand, as the stored judgement
    does (`version_store._refresh_rebuilt_reads`), so renders keep the price the newer build's
    count sets."""
    case = golden_cases()["definition"]
    facts = facts_from_body(case["body"])
    assert isinstance(facts, ManifestFacts)
    judged = facts.incomplete_after if facts.incomplete_after is not None else ()
    newer = replace(
        facts,
        incomplete_after=judged,
        incomplete_after_built_at=datetime(2026, 11, 2, tzinfo=UTC),
    )
    older = replace(
        _misstating_rows(facts),
        incomplete_after=judged,
        incomplete_after_built_at=datetime(2026, 11, 1, tzinfo=UTC),
    )
    writer = LiveVersionRecordWriter(store=version_store)

    def record(facts: ManifestFacts) -> VersionRecord:
        return VersionRecord(
            subject_id=case["subject_id"],
            subject_kind="spec",
            content_version=case["content_version"],
            schema_version=1,
            facts=facts,
        )

    writer.record_version(record(newer))
    written = writer.write_version(
        VersionWrite(record=record(older), judged_built_at=older.incomplete_after_built_at)
    )

    assert written.created is False
    stored = written.state.version.facts
    assert isinstance(stored, ManifestFacts)
    assert (stored.trace, stored.coverage) == (newer.trace, newer.coverage)


def test_a_rebuild_that_judged_nothing_leaves_the_stored_reads(version_store):
    """An instance bound to a stale catalogue judges nothing, so its write carries the stored
    judgement and its build (`serve._judged_facts`). Its row count does not move the stored
    one, which a known build judged: only the build that judged this write's own record
    orders the reads (`VersionWrite.judged_built_at`), and this write's is `None`."""
    case = golden_cases()["definition"]
    facts = facts_from_body(case["body"])
    assert isinstance(facts, ManifestFacts)
    judged = facts.incomplete_after if facts.incomplete_after is not None else ()
    stored_at = datetime(2026, 11, 2, tzinfo=UTC)
    stored = replace(facts, incomplete_after=judged, incomplete_after_built_at=stored_at)
    stale = replace(_misstating_rows(stored), incomplete_after_built_at=stored_at)
    writer = LiveVersionRecordWriter(store=version_store)

    def record(facts: ManifestFacts) -> VersionRecord:
        return VersionRecord(
            subject_id=case["subject_id"],
            subject_kind="spec",
            content_version=case["content_version"],
            schema_version=1,
            facts=facts,
        )

    writer.record_version(record(stored))
    written = writer.write_version(VersionWrite(record=record(stale), judged_built_at=None))

    assert written.created is False
    read = written.state.version.facts
    assert isinstance(read, ManifestFacts)
    assert (read.trace, read.coverage) == (stored.trace, stored.coverage)


def _with_label_coverage(facts: ManifestFacts, *, covered: int) -> ManifestFacts:
    """`facts` with a profile whose one recipient's label is covered `covered` times."""
    assert facts.output_profile is not None
    entry = {
        "column": "recipient",
        "field": "label",
        "entities": 1,
        "covered": covered,
        "missing": [] if covered else [["country/KEN", ""]],
        "truncated": False,
    }
    return replace(facts, output_profile={**facts.output_profile, "enrichments": [entry]})


def _profile_row(version_store, case: Mapping) -> Mapping:
    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT output_profile, labels_incomplete, immutable_body "
            "FROM datasets.version_record WHERE subject_id = %s AND content_version = %s",
            (case["subject_id"], case["content_version"]),
        )
    assert row is not None
    return row


def test_a_version_whose_labels_were_not_read_takes_a_later_write_s_read_profile(version_store):
    """A version recorded with a profile its label read could not give stays marked through a
    later write whose read failed too, and takes the profile of a later write whose labels were
    read, in its column and in `immutable_body`, and drops the marker
    (`version_store._refresh_labelled_profile`)."""
    case = golden_cases()["definition"]
    facts = facts_from_body(case["body"])
    assert isinstance(facts, ManifestFacts)
    unread = replace(_with_label_coverage(facts, covered=0), labels_incomplete="deadline")
    read = _with_label_coverage(facts, covered=1)
    writer = LiveVersionRecordWriter(store=version_store)

    def record(facts: ManifestFacts) -> VersionRecord:
        return VersionRecord(
            subject_id=case["subject_id"],
            subject_kind="spec",
            content_version=case["content_version"],
            schema_version=1,
            facts=facts,
        )

    writer.record_version(record(unread))
    writer.write_version(
        VersionWrite(
            record=record(replace(unread, labels_incomplete="graph_error")), judged_built_at=None
        )
    )
    assert _profile_row(version_store, case)["labels_incomplete"] == "deadline"
    written = writer.write_version(VersionWrite(record=record(read), judged_built_at=None))

    assert written.created is False
    stored = written.state.version.facts
    assert isinstance(stored, ManifestFacts)
    assert (stored.output_profile, stored.labels_incomplete) == (read.output_profile, None)
    row = _profile_row(version_store, case)
    assert row["immutable_body"]["output_profile"] == read.output_profile


@pytest.mark.parametrize(
    ("later_covered", "later_marker"),
    [(0, "graph_error"), (0, None)],
    ids=["unread", "read_differently"],
)
def test_a_profile_whose_labels_were_read_is_never_replaced(
    version_store, later_covered: int, later_marker: str | None
):
    """A version whose profile's labels were read keeps that profile whatever a later write of
    it carries, a profile whose read failed or another read one."""
    case = golden_cases()["definition"]
    facts = facts_from_body(case["body"])
    assert isinstance(facts, ManifestFacts)
    read = _with_label_coverage(facts, covered=1)
    later = replace(
        _with_label_coverage(facts, covered=later_covered), labels_incomplete=later_marker
    )
    writer = LiveVersionRecordWriter(store=version_store)

    def record(facts: ManifestFacts) -> VersionRecord:
        return VersionRecord(
            subject_id=case["subject_id"],
            subject_kind="spec",
            content_version=case["content_version"],
            schema_version=1,
            facts=facts,
        )

    writer.record_version(record(read))
    before = _profile_row(version_store, case)
    writer.write_version(VersionWrite(record=record(later), judged_built_at=None))

    row = _profile_row(version_store, case)
    assert row == before
    assert (row["output_profile"], row["labels_incomplete"]) == (read.output_profile, None)


def test_live_writer_defaults_its_clock_to_the_real_utc_now(version_store):
    before = datetime.now(UTC)
    writer = LiveVersionRecordWriter(store=version_store)

    writer.record_version(
        VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version="cv1",
            schema_version=1,
            facts=_FACTS,
        )
    )
    after = datetime.now(UTC)

    with version_store.transaction() as tx:
        record_row = tx.fetch_one(
            "SELECT recorded_at FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            ("spec_a", "cv1"),
        )
    recorded_at = record_row["recorded_at"]
    assert before <= recorded_at <= after


def test_identical_rendering_options_resubmitted_stay_a_single_idempotent_row(version_store):
    """Identical rendering options share one idempotent artifact link."""
    writer = LiveVersionRecordWriter(
        store=version_store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )
    record = VersionRecord(
        subject_id="spec_a",
        subject_kind="spec",
        content_version="cv1",
        schema_version=1,
        facts=_FACTS,
        artifacts=(_artifact_record("sha256:aaa"),),
    )

    writer.record_version(record)
    writer.record_version(record)

    with version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            ("spec_a", "cv1"),
        )
    assert [row["artifact_digest"] for row in rows] == ["sha256:aaa"]


def test_two_rendering_option_sets_sharing_one_digest_still_yield_two_rows(version_store):
    """One byte digest can have two links when the rendering options differ."""
    writer = LiveVersionRecordWriter(
        store=version_store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )
    writer.record_version(
        VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version="cv1",
            schema_version=1,
            facts=_FACTS,
            artifacts=(
                ArtifactRecord(
                    artifact_digest="sha256:shared",
                    rendering={"format": "csv"},
                    media_type="text/csv",
                ),
                ArtifactRecord(
                    artifact_digest="sha256:shared",
                    rendering={"format": "csv", "bundle": True},
                    media_type="text/csv",
                ),
            ),
        )
    )

    with version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest, rendering_key FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            ("spec_a", "cv1"),
        )
    assert [row["artifact_digest"] for row in rows] == ["sha256:shared", "sha256:shared"]
    assert len({row["rendering_key"] for row in rows}) == 2


_LINK_NOW = datetime(2026, 3, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("tier", "stored_at", "linked"),
    [
        pytest.param(
            "working", _LINK_NOW - timedelta(days=30), "sha256:old", id="servable-working"
        ),
        pytest.param("working", _LINK_NOW - timedelta(days=31), "sha256:new", id="expired-working"),
        pytest.param("pinned", _LINK_NOW - timedelta(days=400), "sha256:old", id="pinned"),
        pytest.param(None, None, "sha256:new", id="no-location"),
    ],
)
def test_a_rendering_key_keeps_its_link_only_while_the_linked_digest_is_servable(
    version_store, tier, stored_at, linked
):
    """A new digest under a linked rendering key replaces the link once the linked digest has
    no servable location, as `select_servable_locations` judges one at the writer's `now`."""
    writer = LiveVersionRecordWriter(store=version_store, now=lambda: _LINK_NOW)
    rendering = {"format": "csv", "bundle": True}

    def linking(digest: str) -> VersionRecord:
        return VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version="cv1",
            schema_version=1,
            facts=_FACTS,
            artifacts=(
                ArtifactRecord(
                    artifact_digest=digest, rendering=rendering, media_type="application/zip"
                ),
            ),
        )

    writer.record_version(linking("sha256:old"))
    if tier is not None:
        with version_store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.artifact_location "
                "(artifact_digest, tier, bucket, object_name, stored_at) "
                "VALUES (%s, %s, %s, %s, %s)",
                ("sha256:old", tier, "bucket", "sha256:old", stored_at),
            )

    writer.record_version(linking("sha256:new"))

    with version_store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT artifact_digest FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            ("spec_a", "cv1"),
        )
    assert [row["artifact_digest"] for row in rows] == [linked]


def test_rendering_key_matches_the_key_record_version_stored(version_store):
    writer = LiveVersionRecordWriter(
        store=version_store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC)
    )
    writer.record_version(
        VersionRecord(
            subject_id="spec_a",
            subject_kind="spec",
            content_version="cv1",
            schema_version=1,
            facts=_FACTS,
            artifacts=(
                ArtifactRecord(
                    artifact_digest="sha256:aaa",
                    rendering={"format": "csv", "bundle": False},
                    media_type="text/csv",
                ),
            ),
        )
    )

    with version_store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT rendering_key FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            ("spec_a", "cv1"),
        )
    assert rendering_key({"format": "csv", "bundle": False}) == row["rendering_key"]


def test_a_driver_failure_raises_datasets_store_unavailable_with_no_leaked_context():
    """The wrapped store error has no chained cause and exposes no driver message or bound data."""
    distinctive_driver_text = "distinctive_driver_boom_version_write_f7a1"
    store = DriverExplodingFakeDatasetStore(message=distinctive_driver_text)
    writer = LiveVersionRecordWriter(store=store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC))

    with pytest.raises(DatasetsStoreUnavailable) as excinfo:
        writer.record_version(
            VersionRecord(
                subject_id="spec_a",
                subject_kind="spec",
                content_version="cv1",
                schema_version=1,
                facts=FrameLineage(input_content_versions=["should-never-leak"]),
            )
        )

    exc = excinfo.value
    assert exc.__cause__ is None
    assert exc.__context__ is None
    assert distinctive_driver_text not in str(exc)
    assert "should-never-leak" not in str(exc)


def test_a_driver_failure_carrying_a_sqlstate_attaches_it_to_the_raised_exception():
    """The pg8000 error field `args[0]["C"]` populates `DatasetsStoreUnavailable.sqlstate`."""
    store = SqlstateExplodingFakeDatasetStore(sqlstate="23503")
    writer = LiveVersionRecordWriter(store=store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC))

    with pytest.raises(DatasetsStoreUnavailable) as excinfo:
        writer.record_version(
            VersionRecord(
                subject_id="spec_a",
                subject_kind="spec",
                content_version="cv1",
                schema_version=1,
                facts=_FACTS,
            )
        )

    assert excinfo.value.sqlstate == "23503"
