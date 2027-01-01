"""What `LiveSnapshotReader` reads of a version 1 row."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from dfo_apis.stores.database.version_facts import FrameLineage, VersionFactsMissing
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from tests.apis.datasets._v1_rows import V1Version, store_version
from tests.apis.datasets._version_facts import facts_from_body, golden_cases
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore


@pytest.fixture
def version_store():
    store = FakeVersionRecordDatasetStore()
    try:
        yield store
    finally:
        store.close()


@pytest.mark.parametrize("frame_summed", [True, False], ids=["collapse", "cut"])
def test_a_derived_version_reads_its_base_and_frame_digest_off_their_columns(
    version_store, frame_summed
):
    store_version(
        version_store,
        V1Version(
            subject_id="spec_a",
            content_version="cv_collapsed",
            facts=FrameLineage(input_content_versions=["cv_x"]),
            base_content_version="cv_base",
            frame_sha256="a" * 64,
            frame_summed=frame_summed,
        ),
    )

    stored = LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW).read_version(
        "spec_a", "cv_collapsed"
    )

    assert stored is not None
    assert stored.base_content_version == "cv_base"
    assert stored.frame_sha256 == "a" * 64
    assert stored.frame_summed is frame_summed


@pytest.mark.parametrize("name", ["definition", "collapsed", "conversions", "published"])
def test_a_version_reads_the_facts_its_columns_hold(version_store, name):
    case = golden_cases()[name]
    facts = facts_from_body(case["body"])
    store_version(
        version_store,
        V1Version(
            subject_id=case["subject_id"],
            content_version=case["content_version"],
            facts=facts,
            base_content_version=case["base_content_version"],
            frame_summed=None if case["base_content_version"] is None else True,
        ),
    )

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
